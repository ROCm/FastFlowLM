// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu_prefill.cpp
/// \brief the NPU prefill (bonsai_prefill.hpp): per layer, RMSNorm -> qkv (prefill_mm) -> q/k norm +
///        YaRN RoPE (host) -> K/V rows into the decode cache and its bfp16 chunks -> attention
///        (prefill_attn) -> o -> residual + RMSNorm -> gate+up SwiGLU -> down -> residual. A prompt runs
///        in pieces of at most `piece` rows; a piece after a prefix starts its attention at that row.
///        The matmul and the attention run from prefill_overlay.xclbin by default (bonsai_pf_overlay.hpp).
#include <omp.h>
#include <chrono>
#include <cstdlib>
#include <thread>
#include "bonsai_npu_detail.hpp"

namespace {

using namespace bonsai_pf_pack;
using clk = std::chrono::steady_clock;

double us_since(clk::time_point t) {
    return std::chrono::duration<double, std::micro>(clk::now() - t).count();
}

/// @brief the attention's decode-layout K/V BDs cover at most this many keys per round
constexpr int ATTN_MAX_KEYS = 16384;
constexpr int ATTN_ROW_GRAIN = 256;

int round_up(int v, int grain) { return (v + grain - 1) / grain * grain; }

/// @brief 1 / rms of one row, the same sum as bonsai_cpu::rms_norm_row
float inv_rms_row(const bf16* x, int n, float eps) {
    __m512 ss = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 v = bonsai_cpu::load_bf16x16(x + i);
        ss = _mm512_fmadd_ps(v, v, ss);
    }
    return 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / (float)n + eps);
}

/// @brief 1 / rms of rows [0, L) (a named function: MSVC rejects some omp loops inside lambdas)
void inv_rms_rows(float* out, const bf16* x, int L, int n, float eps) {
    #pragma omp parallel for schedule(static)
    for (int l = 0; l < L; l++) out[l] = inv_rms_row(x + (size_t)l * n, n, eps);
}

/// @brief columns [0, n) of bonsai_cpu::rms_norm_row with a given 1 / rms
void norm_cols(bf16* out, const bf16* x, const bf16* w, float inv, int n) {
    const __m512 inv_v = _mm512_set1_ps(inv);
    for (int i = 0; i < n; i += 16) {
        const __m256i normed = bonsai_cpu::rne_bf16x16(_mm512_mul_ps(bonsai_cpu::load_bf16x16(x + i), inv_v));
        const __m512 nf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(normed), 16));
        bonsai_cpu::store_bf16x16(out + i, _mm512_mul_ps(bonsai_cpu::load_bf16x16(w + i), nf));
    }
}

/// @brief BONSAI_PF_CHECK=1: NPU output vs a host reference of the same stage, same inputs
void check_print(const char* what, int layer, const bf16* npu, size_t npu_stride, const bf16* ref, size_t ref_stride,
                 int rows, int cols) {
    double dot = 0, nn = 0, rr = 0, ee = 0, bias = 0, abs_err = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            const double a = (float)npu[(size_t)r * npu_stride + c];
            const double b = (float)ref[(size_t)r * ref_stride + c];
            dot += a * b;
            nn += a * a;
            rr += b * b;
            ee += (a - b) * (a - b);
            bias += a - b;
            abs_err += std::fabs(a - b);
        }
    }
    const double n = (double)rows * cols;
    std::fprintf(stderr, "[pf check] layer %2d %-10s cos %.6f relL2 %.3e mean err %+.3e mean |err| %.3e\n", layer, what,
                 dot / std::sqrt(nn * rr + 1e-300), std::sqrt(ee / (rr + 1e-300)), bias / n, abs_err / n);
}

}  // namespace

bool bonsai_npu::Impl::_prefill_uses_npu() const {
    return on_npu && prefill_on_npu;
}

void bonsai_npu::Impl::_pf_setup() {
    if (pf) return;
    pf = std::make_unique<bonsai_prefill_state>();
    const int cap = prefill_piece;
    pf->cap = cap;
    const size_t widest = std::max({(size_t)desc.intermediate_size, (size_t)(desc.DK + desc.DV + desc.DQ), (size_t)desc.D});
    pf->x_tiles = npu->create_bo_buffer<u8>((size_t)cap * desc.intermediate_size / 8 * 9);
    pf->y = npu->create_bo_buffer<bf16>((size_t)cap * widest);
    pf->q_tiles = npu->create_bo_buffer<u8>((size_t)desc.num_heads * cap * desc.DH / 8 * 9);
    pf->o = npu->create_bo_buffer<bf16>((size_t)cap * desc.DQ);
    pf->hidden.resize((size_t)cap * desc.D);
    pf->qkv.resize((size_t)cap * (desc.DK + desc.DV + desc.DQ));
    pf->o_host.resize((size_t)cap * desc.DQ);
    pf->rope_tab.resize((size_t)cap * desc.DH);
    pf->inv_rms.resize(cap);
}

/// @brief register prefill_overlay.xclbin, or prefill_mm.xclbin + prefill_attn.xclbin, on first use
void bonsai_npu::Impl::_pf_open(bool overlay) {
    bonsai_pf_apps& a = overlay ? pf->ovl : pf->plain;
    if (a.ready) return;
    const std::string dir = utils::path_join(config.exec_path, "xclbins", config.model_name);
    npu_app_manager* mm_mgr = npu->register_xclbin(utils::path_join(dir, overlay ? "prefill_overlay.xclbin" : "prefill_mm.xclbin"));
    npu_app_manager* attn_mgr = overlay ? mm_mgr : npu->register_xclbin(utils::path_join(dir, "prefill_attn.xclbin"));
    for (auto& app : a.mm) app = mm_mgr->create_app();
    a.attn = attn_mgr->create_app();
    if (overlay) pf->ovl_mgr = mm_mgr;
    a.ready = true;
}

/// @brief BONSAI_PROFILE, once: the time of an overlay run that only writes one word, and of one that
///        only switches to the attention and back (the switch cost of one attention run)
void bonsai_npu::Impl::_pf_probe_overlay() {
    namespace ovl = bonsai_pf_overlay;
    pf->ovl_probed = true;
    npu_app empty = pf->ovl_mgr->create_app();
    npu_app pair = pf->ovl_mgr->create_app();
    empty.seq()->clear_cmds();
    empty.seq()->rtp_write(get_tile(2, 0), ovl::WORDS_ADDR + 8, 0);
    pair.seq()->clear_cmds();
    ovl::gen_switch(*pair.seq(), ovl::OP_ATTN);
    ovl::gen_switch(*pair.seq(), ovl::OP_MM);
    const int n = 50;
    double us[2] = {0.0, 0.0};
    npu_app* apps[2] = {&empty, &pair};
    for (int k = 0; k < 2; k++) {
        for (int r = 0; r < n + 1; r++) {
            const auto t = clk::now();
            if (apps[k]->run_for_state(pf->y, pf->x_tiles, proj_weights[0]) != ERT_CMD_STATE_COMPLETED) {
                throw std::runtime_error("bonsai_npu: overlay probe run failed");
            }
            if (r > 0) us[k] += us_since(t);
        }
    }
    std::fprintf(stderr, "[bonsai prefill overlay] probe: one-word run %.1f us, switch to the attention and back %.1f us "
                 "(%zu instruction words)\n", us[0] / n, us[1] / n, pair.seq()->size() / sizeof(uint32_t));
}

/// @note sequences depend on the row count (all matmuls) and on the start row (attention). On the overlay a
///       matmul run is [dispatcher words + go lock] + its sequence, and an attention run is [switch to the
///       attention + words + go] + its sequence + [switch back]: every run leaves the array as the xclbin loads.
void bonsai_npu::Impl::_pf_build(bonsai_pf_apps& a, bool overlay, int L, int L0) {
    using namespace bonsai_pf;
    namespace ovl = bonsai_pf_overlay;
    const bonsai::bonsai_desc& d = desc;
    if (a.mm_rows != L) {
        const uint32_t QKV = d.DK + d.DV + d.DQ;
        const uint32_t dout[bonsai_pf_apps::MM_KINDS] = {QKV, d.D, 2 * d.intermediate_size, d.D};
        gen_dequant_mm_rtm(a.mm[bonsai_pf_apps::MM_QKV].seq(), L, d.D, QKV, d.off_k, 0, 0);
        gen_dequant_mm_rtm(a.mm[bonsai_pf_apps::MM_O].seq(), L, d.DQ, d.D, d.off_o, 0, 0);
        gen_dequant_mm_rtm(a.mm[bonsai_pf_apps::MM_UPGATE].seq(), L, d.D, 2 * d.intermediate_size, d.off_upgate, 0, 3, 0,
                           bonsai::bonsai_desc::UP_GATE_SLAB);
        gen_dequant_mm_rtm(a.mm[bonsai_pf_apps::MM_DOWN].seq(), L, d.intermediate_size, d.D, d.off_down, 0, 0);
        for (int k = 0; overlay && k < bonsai_pf_apps::MM_KINDS; k++) {
            const uint32_t calls = rtm_pick_geometry(L).blocks * (dout[k] / 512);
            npu_sequence go(device_npu2);
            go.clear_cmds();
            ovl::gen_go(go, ovl::OP_MM, calls);
            ovl::join(*a.mm[k].seq(), &go, nullptr);
        }
        a.mm_rows = L;
    }
    const int Lp = round_up(L, ATTN_ROW_GRAIN);
    if (a.attn_begin != L0 || a.attn_rows != Lp) {
        gen_mha_engine_seq(a.attn.seq(), L0, Lp, (int)sequence->MAX_L, d.num_heads, d.num_kv_heads, d.DH, true);
        if (overlay) {
            npu_sequence pre(device_npu2), post(device_npu2);
            pre.clear_cmds();
            post.clear_cmds();
            ovl::gen_switch(pre, ovl::OP_ATTN);
            ovl::gen_go(pre, ovl::OP_ATTN, d.num_heads / 4);
            ovl::gen_switch(post, ovl::OP_MM);
            ovl::join(*a.attn.seq(), &pre, &post);
        }
        a.attn_begin = L0;
        a.attn_rows = Lp;
    }
}

buffer<bf16> bonsai_npu::Impl::_prefill_npu(std::vector<int>& ids) {
    _pf_setup();
    bonsai_prefill_profile& prof = pf->prof;
    const size_t total = ids.size();
    int last_row = 0;
    for (size_t start = 0; start < total; start += (size_t)pf->cap) {
        const int L = (int)std::min(total - start, (size_t)pf->cap);
        auto t = clk::now();
        for (int l = 0; l < L; l++) {
            const int id = ids[start + l];
            if (id < 0 || (uint32_t)id >= desc.vocab_size) {
                throw std::runtime_error("bonsai_npu: token id " + std::to_string(id) + " is out of range");
            }
        }
        #pragma omp parallel for schedule(static)
        for (int l = 0; l < L; l++) embed(ids[start + l], pf->hidden.data() + (size_t)l * desc.D);
        prof.us[bonsai_prefill_profile::EMBED] += us_since(t);
        _pf_piece(L, current_context_length);
        last_row = L - 1;
        prof.tokens += L;
    }
    prof.calls++;
    auto t = clk::now();
    buffer<bf16> out = get_logits(pf->hidden.data() + (size_t)last_row * desc.D);
    prof.us[bonsai_prefill_profile::LM_HEAD] += us_since(t);
    if (profile) {
        prof.print(prefill_overlay && !pf->ovl_failed ? "overlay" : "plain");
        prof.reset();
        if (prefill_overlay && !pf->ovl_failed && !pf->ovl_probed) _pf_probe_overlay();
    }
    return out;
}

void bonsai_npu::Impl::_pf_piece(int L, int L0) {
    using P = bonsai_prefill_profile;
    using S = bonsai_prefill_state;
    using A = bonsai_pf_apps;
    const bonsai::bonsai_desc& d = desc;
    bonsai_prefill_profile& prof = pf->prof;
    const int D = (int)d.D;
    const int DH = (int)d.DH;
    const int I = (int)d.intermediate_size;
    const int QKV = (int)(d.DK + d.DV + d.DQ);
    const int Lp = round_up(L, ATTN_ROW_GRAIN);
    const bonsai_pf::rtm_geometry g = bonsai_pf::rtm_pick_geometry(L);
    const int covered = (int)g.covered;
    const int m = (int)g.m;
    const bool attn_npu = !prefill_attn_host && L0 + Lp <= ATTN_MAX_KEYS;
    if ((size_t)L0 + Lp > sequence->MAX_L) {
        throw std::runtime_error("bonsai_npu: prefill rows past the KV cache");
    }
    bool use_ovl = prefill_overlay && !pf->ovl_failed;
    _pf_open(use_ovl);
    _pf_build(use_ovl ? pf->ovl : pf->plain, use_ovl, L, L0);

    bf16* hidden = pf->hidden.data();
    bf16* y = pf->y.data();
    bf16* qkv = pf->qkv.data();
    const float eps = d.rms_norm_eps;
    const float q_scale = (float)(1.4426950408889634 / std::sqrt((double)DH));
    auto t = clk::now();
    auto tick = [&](int stage) {
        const auto now = clk::now();
        prof.us[stage] += std::chrono::duration<double, std::micro>(now - t).count();
        t = now;
    };
    static const int repeat = std::getenv("BONSAI_PF_REPEAT") ? std::atoi(std::getenv("BONSAI_PF_REPEAT")) : 1;
    static const int gap_ms = std::getenv("BONSAI_PF_TEST_GAP_MS") ? std::atoi(std::getenv("BONSAI_PF_TEST_GAP_MS")) : 0;
    static const int gap_layer = std::getenv("BONSAI_PF_TEST_GAP_LAYER") ? std::atoi(std::getenv("BONSAI_PF_TEST_GAP_LAYER")) : 1;
    auto test_gap = [&](uint32_t layer) {
        if (gap_ms > 0 && (int)layer == gap_layer) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
    };
    // a BO the host read and the array rewrites: flush its first lines before the run, or line 0 may stay stale
    // after the next invalidate (memory note npu-bo-dirty-cache-lines, third trap)
    // an overlay run that does not complete hands this and every later prefill run to the two separate
    // xclbins (the run's inputs are still intact, and the array state of the overlay is unknown)
    auto run = [&](int kind, auto& out, auto&&... args) {
        bonsai_bfp16::flush_bytes(out, 0, std::min<size_t>(4096, out.size() * sizeof(out[0])));
        for (int k = 0; k < repeat; k++) {
            if (use_ovl) {
                npu_app& app = kind == S::ATTN ? pf->ovl.attn : pf->ovl.mm[kind];
                std::string why;
                try {
                    const ert_cmd_state st = app.run_for_state(out, args...);
                    if (st == ERT_CMD_STATE_COMPLETED) continue;
                    why = "state " + std::to_string((int)st);
                } catch (const std::exception& e) {
                    why = e.what();
                }
                std::fprintf(stderr, "[bonsai] prefill overlay run failed (%s): using the separate prefill xclbins from now on\n",
                             why.c_str());
                pf->ovl_failed = true;
                use_ovl = false;
                _pf_open(false);
                _pf_build(pf->plain, false, L, L0);
            }
            npu_app& app = kind == S::ATTN ? pf->plain.attn : pf->plain.mm[kind];
            const ert_cmd_state st = app.run_for_state(out, args...);
            if (st != ERT_CMD_STATE_COMPLETED) {
                throw std::runtime_error("bonsai_npu: prefill run ended with state " + std::to_string((int)st));
            }
        }
    };
    auto norm_pack = [&](const bf16* w) {
        inv_rms_rows(pf->inv_rms.data(), hidden, L, D, eps);
        pack_x_tiles(pf->x_tiles.data(), covered, m, D, L, [&](int r, int c0, bf16* out) {
            norm_cols(out, hidden + (size_t)r * D + c0, w + c0, pf->inv_rms[r], X_CHUNK);
        });
        bonsai_bfp16::flush_bytes(pf->x_tiles, 0, (size_t)covered * D / 8 * 9);
    };
    auto pack_rows = [&](const bf16* src, int Din) {
        pack_x_tiles(pf->x_tiles.data(), covered, m, Din, L, [&](int r, int c0, bf16* out) {
            std::memcpy(static_cast<void*>(out), src + (size_t)r * Din + c0, X_CHUNK * sizeof(bf16));
        });
        bonsai_bfp16::flush_bytes(pf->x_tiles, 0, (size_t)covered * Din / 8 * 9);
    };
    auto sync_y = [&](size_t elems) { bonsai_bfp16::invalidate_bytes(pf->y, 0, elems * sizeof(bf16)); };

    #pragma omp parallel for schedule(static)
    for (int l = 0; l < L; l++) {
        bf16* cs = pf->rope_tab.data() + (size_t)l * DH;
        d.rope_row(L0 + l, cs, cs + DH / 2);
    }
    tick(P::QKV_HOST);

    const size_t row = sequence->quadrant_row();
    const size_t quad[4] = {sequence->K03_offset, sequence->K47_offset, sequence->V03_offset, sequence->V47_offset};
    const size_t src[4] = {0, row, d.DK, d.DK + row};
    const int heads = (int)(d.num_kv_heads + d.num_heads);
    const int first_chunk = std::min(bfp16_chunks, L0 / bonsai_bfp16::CHUNK_KEYS);
    const int last_chunk = (L0 + Lp + bonsai_bfp16::CHUNK_KEYS - 1) / bonsai_bfp16::CHUNK_KEYS;
    const int q_groups = Lp / 16;

    for (uint32_t i = 0; i < d.num_hidden_layers; i++) {
        const bf16* rms = rms_weights[i].data();
        const bf16* norms = rope_rms_weights[i].data();
        buffer<bf16>& cache = kv_caches[i];

        norm_pack(rms);
        tick(P::NORM_PACK);
        test_gap(i);
        run(A::MM_QKV, pf->y, pf->x_tiles, proj_weights[i]);
        tick(P::MM_QKV);
        sync_y((size_t)L * QKV);
        tick(P::Y_SYNC);
        if (pf_check) {
            std::vector<bf16> xn((size_t)L * D), ref((size_t)L * QKV);
            bonsai_cpu::rms_norm(xn.data(), hidden, rms, D, L, eps);
            bonsai_cpu::q1_matmul(ref.data(), QKV, proj_weights[i].data() + d.off_k, xn.data(), L, D, QKV);
            check_print("qkv", (int)i, y, QKV, ref.data(), QKV, L, QKV);
            t = clk::now();
        }

        // y is the array's output: the host never writes it (a dirty line written back later would land
        // over the next call's output), so q / k / v move to host memory first
        const int64_t jobs = (int64_t)L * (heads + (int)d.num_kv_heads);
        #pragma omp parallel for schedule(static)
        for (int64_t j = 0; j < jobs; j++) {
            const int l = (int)(j / (heads + (int)d.num_kv_heads));
            const int h = (int)(j % (heads + (int)d.num_kv_heads));
            const bf16* cs = pf->rope_tab.data() + (size_t)l * DH;
            bf16* r = qkv + (size_t)l * QKV;
            if (h >= heads) {
                const size_t off = d.DK + (size_t)(h - heads) * DH;
                std::memcpy(static_cast<void*>(r + off), y + (size_t)l * QKV + off, DH * sizeof(bf16));
                continue;
            }
            const size_t off = h < (int)d.num_kv_heads ? (size_t)h * DH : d.DK + d.DV + (size_t)(h - d.num_kv_heads) * DH;
            std::memcpy(static_cast<void*>(r + off), y + (size_t)l * QKV + off, DH * sizeof(bf16));
            if (h < (int)d.num_kv_heads) {
                bonsai_cpu::norm_rope_head(r + (size_t)h * DH, norms + 2 * DH, cs, cs + DH / 2, DH, eps);
            } else {
                bonsai_cpu::norm_rope_head(r + d.DK + d.DV + (size_t)(h - d.num_kv_heads) * DH, norms + DH, cs, cs + DH / 2, DH, eps);
            }
        }
        for (int q = 0; q < 4; q++) {
            bf16* dst = cache.data() + quad[q] + (size_t)L0 * row;
            #pragma omp parallel for schedule(static)
            for (int l = 0; l < L; l++) {
                std::memcpy(static_cast<void*>(dst + (size_t)l * row), qkv + (size_t)l * QKV + src[q], row * sizeof(bf16));
            }
            bonsai_bfp16::flush_bytes(cache, (quad[q] + (size_t)L0 * row) * sizeof(bf16), (size_t)L * row * sizeof(bf16));
        }
        tick(P::QKV_HOST);

        if (attn_npu) {
            _update_bfp16_layer(i, first_chunk, last_chunk);
            tick(P::KV_PACK);
            const int64_t qjobs = (int64_t)d.num_heads * q_groups;
            #pragma omp parallel for schedule(static)
            for (int64_t j = 0; j < qjobs; j++) {
                const int h = (int)(j / q_groups);
                const int gq = (int)(j % q_groups);
                alignas(64) float rows[16 * 128];
                for (int r = 0; r < 16; r++) {
                    const int l = 16 * gq + r;
                    float* out = rows + r * DH;
                    if (l < L) {
                        const bf16* q = qkv + (size_t)l * QKV + d.DK + d.DV + (size_t)h * DH;
                        for (int e = 0; e < DH; e += 16) {
                            _mm512_store_ps(out + e, _mm512_mul_ps(bonsai_cpu::load_bf16x16(q + e), _mm512_set1_ps(q_scale)));
                        }
                    } else {
                        for (int e = 0; e < DH; e += 16) _mm512_store_ps(out + e, _mm512_setzero_ps());
                    }
                }
                bonsai_bfp16::_bfp16_rne_tile_group_f32(pf->q_tiles.data() + ((size_t)h * q_groups + gq) * X_CHUNK_BYTES, rows, DH, DH);
            }
            bonsai_bfp16::flush_bytes(pf->q_tiles, 0, (size_t)d.num_heads * Lp / 16 * X_CHUNK_BYTES);
            tick(P::Q_PACK);
            test_gap(i - 1);
            run(S::ATTN, pf->o, pf->q_tiles, bound_arg{&cache, sequence->Kb03_offset * sizeof(bf16)});
            tick(P::ATTN);
            bonsai_bfp16::invalidate_bytes(pf->o, 0, (size_t)L * d.DQ * sizeof(bf16));
            tick(P::Y_SYNC);
            if (pf_check) {
                std::vector<bf16> ref((size_t)L * d.DQ);
                if (L0 > 0) {
                    for (int q = 0; q < 4; q++) {
                        bonsai_bfp16::invalidate_bytes(cache, quad[q] * sizeof(bf16), (size_t)L0 * row * sizeof(bf16));
                    }
                }
                const int half_heads = (int)d.num_heads / 2;
                for (int c = 0; c < 2; c++) {
                    const size_t q_off = (size_t)c * half_heads * DH;
                    bonsai_cpu::attention(ref.data() + q_off, d.DQ, qkv + d.DK + d.DV + q_off, QKV, cache.data() + quad[c],
                                          cache.data() + quad[2 + c], L, L0, half_heads, (int)d.num_kv_heads / 2, DH, row,
                                          d.attn_scale);
                }
                check_print("attention", (int)i, pf->o.data(), d.DQ, ref.data(), d.DQ, L, (int)d.DQ);
                t = clk::now();
            }
        } else {
            if (L0 > 0) {
                for (int q = 0; q < 4; q++) {
                    bonsai_bfp16::invalidate_bytes(cache, quad[q] * sizeof(bf16), (size_t)L0 * row * sizeof(bf16));
                }
            }
            const int half_heads = (int)d.num_heads / 2;
            for (int c = 0; c < 2; c++) {
                const size_t q_off = (size_t)c * half_heads * DH;
                bonsai_cpu::attention(pf->o_host.data() + q_off, d.DQ, qkv + d.DK + d.DV + q_off, QKV, cache.data() + quad[c],
                                      cache.data() + quad[2 + c], L, L0, half_heads, (int)d.num_kv_heads / 2, DH, row,
                                      d.attn_scale);
            }
            tick(P::ATTN);
        }

        const bf16* o_rows = attn_npu ? pf->o.data() : pf->o_host.data();
        pack_rows(o_rows, (int)d.DQ);
        tick(P::O_PACK);
        run(A::MM_O, pf->y, pf->x_tiles, proj_weights[i]);
        tick(P::MM_O);
        sync_y((size_t)L * D);
        tick(P::Y_SYNC);
        if (pf_check) {
            std::vector<bf16> ref((size_t)L * D);
            bonsai_cpu::q1_matmul(ref.data(), D, proj_weights[i].data() + d.off_o, o_rows, L, (int)d.DQ, D);
            check_print("o", (int)i, y, D, ref.data(), D, L, D);
            t = clk::now();
        }
        bonsai_cpu::residual_add(hidden, hidden, y, (size_t)L * D);
        tick(P::RESIDUAL);

        norm_pack(rms + D);
        tick(P::NORM_PACK);
        run(A::MM_UPGATE, pf->y, pf->x_tiles, proj_weights[i]);
        tick(P::MM_UPGATE);
        sync_y((size_t)L * I);
        tick(P::Y_SYNC);
        std::vector<bf16> h_check;
        if (pf_check) {
            std::vector<bf16> xn((size_t)L * D), ug((size_t)L * 2 * I);
            h_check.resize((size_t)L * I);
            bonsai_cpu::rms_norm(xn.data(), hidden, rms + D, D, L, eps);
            bonsai_cpu::q1_matmul(ug.data(), 2 * (size_t)I, proj_weights[i].data() + d.off_upgate, xn.data(), L, D, 2 * I);
            bonsai_cpu::glu(h_check.data(), ug.data(), L, I, bonsai::bonsai_desc::UP_GATE_SLAB);
            check_print("gate+up", (int)i, y, I, h_check.data(), I, L, I);
            t = clk::now();
        }
        pack_rows(y, I);
        tick(P::H_PACK);
        if (pf_check) {
            h_check.assign(y, y + (size_t)L * I);
            t = clk::now();
        }
        run(A::MM_DOWN, pf->y, pf->x_tiles, proj_weights[i]);
        tick(P::MM_DOWN);
        sync_y((size_t)L * D);
        tick(P::Y_SYNC);
        if (pf_check) {
            std::vector<bf16> ref((size_t)L * D);
            bonsai_cpu::q1_matmul(ref.data(), D, proj_weights[i].data() + d.off_down, h_check.data(), L, I, D);
            check_print("down", (int)i, y, D, ref.data(), D, L, D);
            t = clk::now();
        }
        bonsai_cpu::residual_add(hidden, hidden, y, (size_t)L * D);
        tick(P::RESIDUAL);
    }
    set_context_length(L0 + L);
    if (attn_npu) {
        bfp16_chunks = (L0 + L) / bonsai_bfp16::CHUNK_KEYS;
    } else {
        _update_bfp16(current_context_length);
    }
}
