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
#include "npu_utils/runtime_wait.hpp"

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

/// @brief app.run_for_state, but a run whose wait failed or timed out goes to flm::npu::release_failed_run
///        (freeing a run that is still in flight aborts the process on XRT 2.25)
template <typename... Args>
ert_cmd_state run_state(npu_app& app, Args&&... args) {
    flm_rt::run r = app.create_run(std::forward<Args>(args)...);
    r.start();
    ert_cmd_state st = ERT_CMD_STATE_COMPLETED;
    try {
        st = r.wait();
    } catch (...) {
        flm::npu::release_failed_run(r);
        throw;
    }
    if (st != ERT_CMD_STATE_COMPLETED) flm::npu::release_failed_run(r);
    return st;
}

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
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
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

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}

/// @brief q | k | v of rows [r0, r1) from the qkv matmul output (y holds row r0 first, pitch QKV), then q/k norm
///        + RoPE in place (y is the array's output: the host never writes it)
void qkv_rows(bf16* qkv, const bf16* y, const bf16* rope_tab, const bf16* norms, int r0, int r1, int QKV, int DK, int DV,
              int DH, int kv_heads, int heads, float eps) {
    const int per_row = heads + kv_heads;
    const int64_t jobs = (int64_t)(r1 - r0) * per_row;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t j = 0; j < jobs; j++) {
        const int l = r0 + (int)(j / per_row);
        const int h = (int)(j % per_row);
        const bf16* cs = rope_tab + (size_t)l * DH;
        bf16* r = qkv + (size_t)l * QKV;
        const bf16* yr = y + (size_t)(l - r0) * QKV;
        if (h >= heads) {
            const size_t off = DK + (size_t)(h - heads) * DH;
            std::memcpy(static_cast<void*>(r + off), yr + off, DH * sizeof(bf16));
            continue;
        }
        const bool k_head = h < kv_heads;
        const size_t off = k_head ? (size_t)h * DH : DK + DV + (size_t)(h - kv_heads) * DH;
        std::memcpy(static_cast<void*>(r + off), yr + off, DH * sizeof(bf16));
        bonsai_cpu::norm_rope_head(r + off, k_head ? norms + 2 * DH : norms + DH, cs, cs + DH / 2, DH, eps);
    }
}

/// @brief rows [r0, r1) of one cache quadrant (dst = the piece's first row there) from the q | k | v rows
void copy_kv_rows(bf16* dst, const bf16* qkv, size_t src_off, size_t row, int QKV, int r0, int r1) {
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int l = r0; l < r1; l++) {
        std::memcpy(static_cast<void*>(dst + (size_t)l * row), qkv + (size_t)l * QKV + src_off, row * sizeof(bf16));
    }
}

/// @brief the attention's q tiles of 16-row groups [g0, g1): q * log2(e) / sqrt(DH) packed straight from fp32;
///        rows past L are zero. Group g goes to slot g - g_base of q_tiles' q_groups per head. DH = 128.
void pack_q_groups(u8* q_tiles, const bf16* qkv, int g0, int g1, int g_base, int q_groups, int heads, int L, int QKV,
                   size_t q_off, int DH, float q_scale) {
    const int ng = g1 - g0;
    const int64_t jobs = (int64_t)heads * ng;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t j = 0; j < jobs; j++) {
        const int h = (int)(j / ng);
        const int gq = g0 + (int)(j % ng);
        alignas(64) float rows[16 * 128];
        for (int r = 0; r < 16; r++) {
            const int l = 16 * gq + r;
            float* out = rows + r * DH;
            if (l < L) {
                const bf16* q = qkv + (size_t)l * QKV + q_off + (size_t)h * DH;
                for (int e = 0; e < DH; e += 16) {
                    _mm512_store_ps(out + e, _mm512_mul_ps(bonsai_cpu::load_bf16x16(q + e), _mm512_set1_ps(q_scale)));
                }
            } else {
                for (int e = 0; e < DH; e += 16) _mm512_store_ps(out + e, _mm512_setzero_ps());
            }
        }
        bonsai_bfp16::_bfp16_rne_tile_group_f32(q_tiles + ((size_t)h * q_groups + gq - g_base) * X_CHUNK_BYTES, rows, DH, DH);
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
    for (auto& set : a.part_mm) {
        for (auto& app : set) app = mm_mgr->create_app();
    }
    for (auto& app : a.part_attn) app = attn_mgr->create_app();
    a.attn = attn_mgr->create_app();
    if (overlay) pf->ovl_mgr = mm_mgr;
    a.ready = true;
}

/// @brief opens the overlay and builds the piece's sequences in it (build); if the overlay cannot load or
///        build, or a run on it failed before, the two separate xclbins instead
/// @return true: the overlay is ready
bool bonsai_npu::Impl::_pf_prepare(const std::function<void(bonsai_pf_apps&, bool)>& build) {
    if (prefill_overlay && !pf->ovl_failed) {
        try {
            _pf_open(true);
            build(pf->ovl, true);
            return true;
        } catch (const std::exception& e) {
            _pf_overlay_failed("could not load", e.what());
        }
    }
    _pf_open(false);
    build(pf->plain, false);
    return false;
}

/// @brief every later prefill run uses the two separate xclbins (logged once: the overlay is never tried again)
void bonsai_npu::Impl::_pf_overlay_failed(const char* what, const std::string& why) {
    std::fprintf(stderr, "[bonsai] prefill overlay %s (%s): using the separate prefill xclbins from now on\n", what,
                 why.c_str());
    pf->ovl_failed = true;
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
            if (run_state(*apps[k], pf->o, pf->q_tiles, proj_weights[0]) != ERT_CMD_STATE_COMPLETED) {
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
void bonsai_npu::Impl::_pf_build_mm(std::array<npu_app, bonsai_pf_apps::MM_KINDS>& apps, bool overlay, int rows) {
    using namespace bonsai_pf;
    namespace ovl = bonsai_pf_overlay;
    const bonsai::bonsai_desc& d = desc;
    const uint32_t QKV = d.DK + d.DV + d.DQ;
    const uint32_t dout[bonsai_pf_apps::MM_KINDS] = {QKV, d.D, 2 * d.intermediate_size, d.D};
    gen_dequant_mm_rtm(apps[bonsai_pf_apps::MM_QKV].seq(), rows, d.D, QKV, d.off_k, 0, 0);
    gen_dequant_mm_rtm(apps[bonsai_pf_apps::MM_O].seq(), rows, d.DQ, d.D, d.off_o, 0, 0);
    gen_dequant_mm_rtm(apps[bonsai_pf_apps::MM_UPGATE].seq(), rows, d.D, 2 * d.intermediate_size, d.off_upgate, 0, 3, 0,
                       bonsai::bonsai_desc::UP_GATE_SLAB);
    gen_dequant_mm_rtm(apps[bonsai_pf_apps::MM_DOWN].seq(), rows, d.intermediate_size, d.D, d.off_down, 0, 0);
    for (int k = 0; overlay && k < bonsai_pf_apps::MM_KINDS; k++) {
        const uint32_t calls = rtm_pick_geometry(rows).blocks * (dout[k] / 512);
        npu_sequence go(device_npu2);
        go.clear_cmds();
        ovl::gen_go(go, ovl::OP_MM, calls);
        ovl::join(*apps[k].seq(), &go, nullptr);
    }
}

/// @param attn the piece's attention runs on the array (else no attention sequence: past ATTN_MAX_KEYS it cannot be made)
void bonsai_npu::Impl::_pf_build(bonsai_pf_apps& a, bool overlay, int L, int L0, bool attn) {
    if (a.mm_rows != L) {
        _pf_build_mm(a.mm, overlay, L);
        a.mm_rows = L;
    }
    if (attn) _pf_build_attn(a, overlay, L, L0);
}

/// @param begin part p = piece rows [begin[p], begin[p + 1]); attn: also each part's attention (its query rows)
void bonsai_npu::Impl::_pf_build_parts(bonsai_pf_apps& a, bool overlay, const int* begin, int np, int L0, bool attn) {
    for (int p = 0; p < np; p++) {
        const int rows = begin[p + 1] - begin[p];
        if (a.part_rows[p] != rows) {
            _pf_build_mm(a.part_mm[p], overlay, rows);
            a.part_rows[p] = rows;
        }
        const int ab = L0 + begin[p];
        const int ar = round_up(rows, ATTN_ROW_GRAIN);
        if (attn && (a.part_attn_begin[p] != ab || a.part_attn_rows[p] != ar)) {
            _pf_build_attn_app(a.part_attn[p], overlay, ab, ar);
            a.part_attn_begin[p] = ab;
            a.part_attn_rows[p] = ar;
        }
    }
}

/// @brief query rows [begin, begin + rows) (rows a multiple of 256): rounds of 256 rows, each over keys
///        [0, its end rounded up to 128), so a part's rows get the same rounds as in one whole-piece run
void bonsai_npu::Impl::_pf_build_attn_app(npu_app& app, bool overlay, int begin, int rows) {
    using namespace bonsai_pf;
    namespace ovl = bonsai_pf_overlay;
    const bonsai::bonsai_desc& d = desc;
    gen_mha_engine_seq(app.seq(), begin, rows, (int)sequence->MAX_L, d.num_heads, d.num_kv_heads, d.DH, true);
    if (overlay) {
        npu_sequence pre(device_npu2), post(device_npu2);
        pre.clear_cmds();
        post.clear_cmds();
        ovl::gen_switch(pre, ovl::OP_ATTN);
        ovl::gen_go(pre, ovl::OP_ATTN, d.num_heads / 4);
        ovl::gen_switch(post, ovl::OP_MM);
        ovl::join(*app.seq(), &pre, &post);
    }
}

void bonsai_npu::Impl::_pf_build_attn(bonsai_pf_apps& a, bool overlay, int L, int L0) {
    const int Lp = round_up(L, ATTN_ROW_GRAIN);
    if (a.attn_begin != L0 || a.attn_rows != Lp) {
        _pf_build_attn_app(a.attn, overlay, L0, Lp);
        a.attn_begin = L0;
        a.attn_rows = Lp;
    }
}

buffer<bf16> bonsai_npu::Impl::_prefill_npu(std::vector<int>& ids) {
    _pf_setup();
    bonsai_prefill_profile& prof = pf->prof;
    const size_t total = ids.size();
    int last_row = 0;
    int most_parts = 1;
    // BONSAI_PF_REPEAT and BONSAI_PF_CHECK are tests of the serial path
    const bool overlap = pf_overlap && env_int("BONSAI_PF_REPEAT", 1) == 1 && !pf_check;
    for (size_t start = 0; start < total; start += (size_t)pf->cap) {
        const int L = (int)std::min(total - start, (size_t)pf->cap);
        auto t = clk::now();
        for (int l = 0; l < L; l++) {
            const int id = ids[start + l];
            if (id < 0 || (uint32_t)id >= desc.vocab_size) {
                throw std::runtime_error("bonsai_npu: token id " + std::to_string(id) + " is out of range");
            }
        }
        #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
        for (int l = 0; l < L; l++) embed(ids[start + l], pf->hidden.data() + (size_t)l * desc.D);
        prof.us[bonsai_prefill_profile::EMBED] += us_since(t);
        const int np = overlap ? std::min(pf_parts, (L + 511) / 512) : 1;
        if (np >= 2) {
            _pf_piece_overlap(L, current_context_length, np);
        } else {
            _pf_piece(L, current_context_length);
        }
        most_parts = std::max(most_parts, np);
        last_row = L - 1;
        prof.tokens += L;
    }
    prof.calls++;
    auto t = clk::now();
    buffer<bf16> out = get_logits(pf->hidden.data() + (size_t)last_row * desc.D);
    prof.us[bonsai_prefill_profile::LM_HEAD] += us_since(t);
    if (profile) {
        std::string tag = prefill_overlay && !pf->ovl_failed ? "overlay" : "plain";
        if (most_parts > 1) tag += ", overlapped in " + std::to_string(most_parts) + " parts (mm = exposed time)";
        prof.print(tag.c_str());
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
    auto build = [&](bonsai_pf_apps& a, bool overlay) { _pf_build(a, overlay, L, L0, attn_npu); };
    bool use_ovl = _pf_prepare(build);
    if (pf->y.size() == 0) {
        const size_t widest = std::max({(size_t)I, (size_t)QKV, (size_t)D});
        pf->x_tiles = npu->create_bo_buffer<u8>((size_t)pf->cap * I / 8 * 9);
        pf->y = npu->create_bo_buffer<bf16>((size_t)pf->cap * widest);
    }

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
    static const int repeat = env_int("BONSAI_PF_REPEAT", 1);
    static const int gap_ms = env_int("BONSAI_PF_TEST_GAP_MS", 0);
    static const int gap_layer = env_int("BONSAI_PF_TEST_GAP_LAYER", 1);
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
                    const ert_cmd_state st = run_state(app, out, args...);
                    if (st == ERT_CMD_STATE_COMPLETED) continue;
                    why = "state " + std::to_string((int)st);
                } catch (const std::exception& e) {
                    why = e.what();
                }
                _pf_overlay_failed("run failed", why);
                use_ovl = _pf_prepare(build);
            }
            npu_app& app = kind == S::ATTN ? pf->plain.attn : pf->plain.mm[kind];
            const ert_cmd_state st = run_state(app, out, args...);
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

    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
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

        qkv_rows(qkv, y, pf->rope_tab.data(), norms, 0, L, QKV, (int)d.DK, (int)d.DV, DH, (int)d.num_kv_heads, heads, eps);
        for (int q = 0; q < 4; q++) {
            copy_kv_rows(cache.data() + quad[q] + (size_t)L0 * row, qkv, src[q], row, QKV, 0, L);
            bonsai_bfp16::flush_bytes(cache, (quad[q] + (size_t)L0 * row) * sizeof(bf16), (size_t)L * row * sizeof(bf16));
        }
        tick(P::QKV_HOST);

        if (attn_npu) {
            _update_bfp16_layer(i, first_chunk, last_chunk);
            tick(P::KV_PACK);
            pack_q_groups(pf->q_tiles.data(), qkv, 0, q_groups, 0, q_groups, (int)d.num_heads, L, QKV, d.DK + d.DV, DH, q_scale);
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

/// @note The piece's rows are split into np parts at 512-row block edges (the matmul's own row blocks, so no
///       weight is read more often); each part has its own BOs. Per layer the runs go qkv(0..np-1),
///       attention(0..np-1) (each part's query rows), o(0..), gate+up(0..), down(0..). One run is on the array
///       at a time; while a run is in flight the host makes the input of the next run whose input does not
///       depend on it. Every row gets the same math as in _pf_piece; only the timing moves.
void bonsai_npu::Impl::_pf_piece_overlap(int L, int L0, int np) {
    using P = bonsai_prefill_profile;
    using S = bonsai_prefill_state;
    using A = bonsai_pf_apps;
    const bonsai::bonsai_desc& d = desc;
    bonsai_prefill_profile& prof = pf->prof;
    const int D = (int)d.D;
    const int DH = (int)d.DH;
    const int I = (int)d.intermediate_size;
    const int DQ = (int)d.DQ;
    const int QKV = (int)(d.DK + d.DV + d.DQ);
    const int Lp = round_up(L, ATTN_ROW_GRAIN);
    const bool attn_npu = !prefill_attn_host && L0 + Lp <= ATTN_MAX_KEYS;
    if ((size_t)L0 + Lp > sequence->MAX_L) {
        throw std::runtime_error("bonsai_npu: prefill rows past the KV cache");
    }
    // one attention run per part only if every part starts on a 128-key edge: then a part's rounds read only
    // keys of rows already written, and the same keys as in one whole-piece run (else: one whole-piece run)
    const bool split_attn = attn_npu && L0 % 128 == 0;

    const int blocks = (L + 511) / 512;
    int begin[A::MAX_PARTS + 1];
    int rows[A::MAX_PARTS];
    for (int p = 0; p < np; p++) begin[p] = 512 * (p * blocks / np);
    begin[np] = L;
    for (int p = 0; p < np; p++) rows[p] = begin[p + 1] - begin[p];

    if (pf->parts.empty()) {
        pf->part_cap = 512 * ((pf->cap / 512 + pf_parts - 1) / pf_parts);
        const size_t widest = std::max({(size_t)I, (size_t)QKV, (size_t)D});
        pf->parts.resize(pf_parts);
        for (S::part_bos& b : pf->parts) {
            b.x = npu->create_bo_buffer<u8>((size_t)pf->part_cap * I / 8 * 9);
            b.y = npu->create_bo_buffer<bf16>((size_t)pf->part_cap * widest);
            b.q_tiles = npu->create_bo_buffer<u8>((size_t)d.num_heads * pf->part_cap * DH / 8 * 9);
            b.o = npu->create_bo_buffer<bf16>((size_t)pf->part_cap * DQ);
        }
    }
    for (int p = 0; p < np; p++) {
        if (rows[p] > pf->part_cap) throw std::runtime_error("bonsai_npu: prefill part larger than its BOs");
    }

    auto build = [&](bonsai_pf_apps& a, bool overlay) {
        _pf_build_parts(a, overlay, begin, np, L0, split_attn);
        if (attn_npu && !split_attn) _pf_build_attn(a, overlay, L, L0);
    };
    bool use_ovl = _pf_prepare(build);
    // an overlay run that does not complete hands this and every later prefill run to the two separate xclbins
    auto fall_back = [&](const std::string& why) {
        _pf_overlay_failed("run failed", why);
        use_ovl = _pf_prepare(build);
    };

    bf16* hidden = pf->hidden.data();
    bf16* qkv = pf->qkv.data();
    const float eps = d.rms_norm_eps;
    const float q_scale = (float)(1.4426950408889634 / std::sqrt((double)DH));
    auto t = clk::now();
    auto tick = [&](int stage) {
        const auto now = clk::now();
        prof.us[stage] += std::chrono::duration<double, std::micro>(now - t).count();
        t = now;
    };
    static const int gap_ms = env_int("BONSAI_PF_TEST_GAP_MS", 0);
    static const int gap_layer = env_int("BONSAI_PF_TEST_GAP_LAYER", 1);
    auto test_gap = [&](uint32_t layer) {
        if (gap_ms > 0 && (int)layer == gap_layer) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
    };

    // the one run in flight (a matmul or an attention of one part); its output BO's first lines are flushed
    // first (the host read it before)
    flm_rt::run cur;
    int cur_kind = 0;
    int cur_part = 0;
    uint32_t cur_layer = 0;
    std::string cur_err;
    auto launch = [&](bool async) -> flm_rt::run {
        S::part_bos& b = pf->parts[cur_part];
        A& a = use_ovl ? pf->ovl : pf->plain;
        if (cur_kind == S::ATTN) {
            const bound_arg kv{&kv_caches[cur_layer], sequence->Kb03_offset * sizeof(bf16)};
            if (!async) {
                const ert_cmd_state st = run_state(a.part_attn[cur_part], b.o, b.q_tiles, kv);
                if (st != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("state " + std::to_string((int)st));
                return flm_rt::run();
            }
            return a.part_attn[cur_part].create_run(b.o, b.q_tiles, kv);
        }
        if (!async) {
            const ert_cmd_state st = run_state(a.part_mm[cur_part][cur_kind], b.y, b.x, proj_weights[cur_layer]);
            if (st != ERT_CMD_STATE_COMPLETED) throw std::runtime_error("state " + std::to_string((int)st));
            return flm_rt::run();
        }
        return a.part_mm[cur_part][cur_kind].create_run(b.y, b.x, proj_weights[cur_layer]);
    };
    auto start = [&](int kind, int p, uint32_t layer) {
        S::part_bos& b = pf->parts[p];
        if (kind == S::ATTN) {
            bonsai_bfp16::flush_bytes(b.o, 0, std::min<size_t>(4096, b.o.size() * sizeof(bf16)));
        } else {
            bonsai_bfp16::flush_bytes(b.y, 0, std::min<size_t>(4096, b.y.size() * sizeof(bf16)));
        }
        cur_kind = kind;
        cur_part = p;
        cur_layer = layer;
        cur_err.clear();
        try {
            cur = launch(true);
            cur.start();
        } catch (const std::exception& e) {
            cur_err = e.what();
        }
    };
    auto finish = [&]() {
        if (cur_err.empty()) {
            try {
                const ert_cmd_state st = cur.wait();
                if (st == ERT_CMD_STATE_COMPLETED) return;
                cur_err = "state " + std::to_string((int)st);
            } catch (const std::exception& e) {
                cur_err = e.what();
            }
            flm::npu::release_failed_run(cur);
        }
        if (!use_ovl) throw std::runtime_error("bonsai_npu: prefill run failed (" + cur_err + ")");
        fall_back(cur_err);
        try {
            launch(false);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("bonsai_npu: prefill run failed (") + e.what() + ")");
        }
    };

    // the whole-piece attention (split_attn false)
    auto attention = [&](buffer<bf16>& cache) {
        bonsai_bfp16::flush_bytes(pf->o, 0, std::min<size_t>(4096, pf->o.size() * sizeof(bf16)));
        const bound_arg kv{&cache, sequence->Kb03_offset * sizeof(bf16)};
        if (use_ovl) {
            std::string why;
            try {
                const ert_cmd_state st = run_state(pf->ovl.attn, pf->o, pf->q_tiles, kv);
                if (st == ERT_CMD_STATE_COMPLETED) return;
                why = "state " + std::to_string((int)st);
            } catch (const std::exception& e) {
                why = e.what();
            }
            fall_back(why);
        }
        const ert_cmd_state st = run_state(pf->plain.attn, pf->o, pf->q_tiles, kv);
        if (st != ERT_CMD_STATE_COMPLETED) {
            throw std::runtime_error("bonsai_npu: prefill run ended with state " + std::to_string((int)st));
        }
    };

    // host jobs of one part
    auto sync_y = [&](int p, int cols) {
        bonsai_bfp16::invalidate_bytes(pf->parts[p].y, 0, (size_t)rows[p] * cols * sizeof(bf16));
        tick(P::Y_SYNC);
    };
    auto residual = [&](int p) {
        sync_y(p, D);
        bf16* h = hidden + (size_t)begin[p] * D;
        bonsai_cpu::residual_add(h, h, pf->parts[p].y.data(), (size_t)rows[p] * D);
        tick(P::RESIDUAL);
    };
    auto norm_pack = [&](int p, const bf16* w) {
        const int r0 = begin[p];
        const bonsai_pf::rtm_geometry g = bonsai_pf::rtm_pick_geometry(rows[p]);
        inv_rms_rows(pf->inv_rms.data() + r0, hidden + (size_t)r0 * D, rows[p], D, eps);
        pack_x_tiles(pf->parts[p].x.data(), (int)g.covered, (int)g.m, D, rows[p], [&](int r, int c0, bf16* out) {
            norm_cols(out, hidden + (size_t)(r0 + r) * D + c0, w + c0, pf->inv_rms[r0 + r], X_CHUNK);
        });
        bonsai_bfp16::flush_bytes(pf->parts[p].x, 0, (size_t)g.covered * D / 8 * 9);
        tick(P::NORM_PACK);
    };
    auto pack_rows = [&](int p, const bf16* src, int Din, int stage) {
        const bonsai_pf::rtm_geometry g = bonsai_pf::rtm_pick_geometry(rows[p]);
        pack_x_tiles(pf->parts[p].x.data(), (int)g.covered, (int)g.m, Din, rows[p], [&](int r, int c0, bf16* out) {
            std::memcpy(static_cast<void*>(out), src + (size_t)r * Din + c0, X_CHUNK * sizeof(bf16));
        });
        bonsai_bfp16::flush_bytes(pf->parts[p].x, 0, (size_t)g.covered * Din / 8 * 9);
        tick(stage);
    };

    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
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

    // part p's q | k | v rows, its K/V rows in the cache, and (NPU attention) the bfp16 chunks it completes and
    // its own q tiles; the last part also takes the padding rows up to Lp
    std::array<bool, A::MAX_PARTS> qkv_done{};
    std::array<bool, A::MAX_PARTS> o_done{};
    auto qkv_part = [&](int p, uint32_t layer) {
        buffer<bf16>& cache = kv_caches[layer];
        sync_y(p, QKV);
        const int r0 = begin[p];
        const int r1 = begin[p + 1];
        qkv_rows(qkv, pf->parts[p].y.data(), pf->rope_tab.data(), rope_rms_weights[layer].data(), r0, r1, QKV, (int)d.DK,
                 (int)d.DV, DH, (int)d.num_kv_heads, heads, eps);
        for (int q = 0; q < 4; q++) {
            copy_kv_rows(cache.data() + quad[q] + (size_t)L0 * row, qkv, src[q], row, QKV, r0, r1);
            bonsai_bfp16::flush_bytes(cache, (quad[q] + (size_t)(L0 + r0) * row) * sizeof(bf16),
                                      (size_t)(r1 - r0) * row * sizeof(bf16));
        }
        tick(P::QKV_HOST);
        qkv_done[p] = true;
        if (!attn_npu) return;
        const bool last = p + 1 == np;
        const int c0 = p == 0 ? first_chunk : (L0 + r0) / bonsai_bfp16::CHUNK_KEYS;
        const int c1 = last ? last_chunk : (L0 + r1) / bonsai_bfp16::CHUNK_KEYS;
        _update_bfp16_layer(layer, c0, c1);
        tick(P::KV_PACK);
        const int g0 = r0 / 16;
        const int g1 = last ? q_groups : r1 / 16;
        if (split_attn) {
            S::part_bos& b = pf->parts[p];
            pack_q_groups(b.q_tiles.data(), qkv, g0, g1, g0, g1 - g0, (int)d.num_heads, L, QKV, d.DK + d.DV, DH, q_scale);
            bonsai_bfp16::flush_bytes(b.q_tiles, 0, (size_t)d.num_heads * (g1 - g0) * X_CHUNK_BYTES);
        } else {
            pack_q_groups(pf->q_tiles.data(), qkv, g0, g1, 0, q_groups, (int)d.num_heads, L, QKV, d.DK + d.DV, DH, q_scale);
            for (int h = 0; h < (int)d.num_heads; h++) {
                bonsai_bfp16::flush_bytes(pf->q_tiles, ((size_t)h * q_groups + g0) * X_CHUNK_BYTES,
                                          (size_t)(g1 - g0) * X_CHUNK_BYTES);
            }
        }
        tick(P::Q_PACK);
    };
    auto o_pack = [&](int p) {
        if (split_attn) {
            bonsai_bfp16::invalidate_bytes(pf->parts[p].o, 0, (size_t)rows[p] * DQ * sizeof(bf16));
            tick(P::Y_SYNC);
            pack_rows(p, pf->parts[p].o.data(), DQ, P::O_PACK);
        } else if (attn_npu) {
            bonsai_bfp16::invalidate_bytes(pf->o, (size_t)begin[p] * DQ * sizeof(bf16), (size_t)rows[p] * DQ * sizeof(bf16));
            tick(P::Y_SYNC);
            pack_rows(p, pf->o.data() + (size_t)begin[p] * DQ, DQ, P::O_PACK);
        } else {
            pack_rows(p, pf->o_host.data() + (size_t)begin[p] * DQ, DQ, P::O_PACK);
        }
        o_done[p] = true;
    };
    auto h_pack = [&](int p) {
        sync_y(p, I);
        pack_rows(p, pf->parts[p].y.data(), I, P::H_PACK);
    };

    norm_pack(0, rms_weights[0].data());
    for (uint32_t i = 0; i < d.num_hidden_layers; i++) {
        const bf16* rms = rms_weights[i].data();
        buffer<bf16>& cache = kv_caches[i];
        qkv_done.fill(false);
        o_done.fill(false);

        test_gap(i);
        for (int p = 0; p < np; p++) {
            start(A::MM_QKV, p, i);
            tick(P::MM_QKV);
            if (p + 1 < np) {
                if (i > 0) residual(p + 1);
                norm_pack(p + 1, rms);
            } else {
                for (int q = 0; q + 1 < np; q++) qkv_part(q, i);
            }
            finish();
            tick(P::MM_QKV);
        }

        if (split_attn) {
            test_gap(i - 1);
            for (int p = 0; p < np; p++) {
                if (!qkv_done[p]) qkv_part(p, i);
                start(S::ATTN, p, i);
                tick(P::ATTN);
                if (p + 1 < np && !qkv_done[p + 1]) qkv_part(p + 1, i);
                for (int q = 0; q < p; q++) {
                    if (!o_done[q]) o_pack(q);
                }
                finish();
                tick(P::ATTN);
            }
        } else if (attn_npu) {
            qkv_part(np - 1, i);
            test_gap(i - 1);
            attention(cache);
            tick(P::ATTN);
        } else {
            qkv_part(np - 1, i);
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

        for (int p = 0; p < np; p++) {
            if (!o_done[p]) o_pack(p);
            start(A::MM_O, p, i);
            tick(P::MM_O);
            if (p + 1 < np) {
                if (!o_done[p + 1]) o_pack(p + 1);
            } else {
                residual(0);
                norm_pack(0, rms + D);
            }
            finish();
            tick(P::MM_O);
        }
        for (int p = 0; p < np; p++) {
            start(A::MM_UPGATE, p, i);
            tick(P::MM_UPGATE);
            if (p + 1 < np) {
                residual(p + 1);
                norm_pack(p + 1, rms + D);
            } else {
                h_pack(0);
            }
            finish();
            tick(P::MM_UPGATE);
        }
        for (int p = 0; p < np; p++) {
            start(A::MM_DOWN, p, i);
            tick(P::MM_DOWN);
            if (p + 1 < np) {
                h_pack(p + 1);
            } else {
                residual(0);
                if (i + 1 < d.num_hidden_layers) norm_pack(0, rms_weights[i + 1].data());
            }
            finish();
            tick(P::MM_DOWN);
        }
    }
    for (int p = 1; p < np; p++) residual(p);
    set_context_length(L0 + L);
    if (attn_npu) {
        bfp16_chunks = (L0 + L) / bonsai_bfp16::CHUNK_KEYS;
    } else {
        _update_bfp16(current_context_length);
    }
}
