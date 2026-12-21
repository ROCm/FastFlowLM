// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_prefill.cpp
/// \brief Batched prefill of Muse-Glimmer-1.5-30B, see muse_glimmer_prefill.hpp
#include <chrono>
#include <cmath>
#include <iostream>
#include "muse_glimmer_prefill.hpp"

using namespace muse_cpu;

namespace {
const bool time_host = std::getenv("MUSE_TIME_HOST") != nullptr;
const bool mm_host = std::getenv("MUSE_MM_HOST") != nullptr;
const bool attn_host = std::getenv("MUSE_ATTN_HOST") != nullptr;
const bool mm_check = std::getenv("MUSE_MM_CHECK") != nullptr;
const int acc16_min_l = [] {
    const char* e = std::getenv("MUSE_ACC16_MIN_L");
    return e && *e ? std::atoi(e) : 0;
}();
using host_clock = std::chrono::steady_clock;

/// \brief adds the time since `t` to `acc` and moves `t` on
void lap(double& acc, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    acc += std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
}

const bf16* rms_weight(const muse_glimmer_layer_buffers& buf, const weight_desc_t& w) {
    return reinterpret_cast<const bf16*>((const u8*)buf.rms->data() + w.offset);
}

// ---- the host steps of the acc16 path, one row at a time, each ending in the pack of the next matmul's x ----
// The values are those of the unfused steps (rms_norm_row, add_rms_norm, sigmoid_gate up to the vector exp), the
// bf16 bits then packed as muse_acc16::pack16u packs them.

/// \brief 16 floats -> their bf16 bits into the x operand at d and one tile further
inline void pack16(uint8_t* d, __m512 v) {
    muse_acc16::pack16u(_mm512_slli_epi32(bf16_bits(v), 16), d, d + muse_acc16::TILE_BYTES);
}

/// \brief row l of the x operand (D columns) = w * bf16(x * rsqrt(mean(x^2) + eps)), rms_norm_row's values
void norm_pack_row(uint8_t* xop, size_t l, const bf16* xr, const bf16* w, int D, float eps) {
    const __m512 rv = _mm512_set1_ps(rms_scale(xr, D, eps));
    uint8_t* d = muse_acc16::row_dst(xop, l, (uint32_t)D);
    for (int i = 0; i < D; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(xr + i), rv));
        pack16(d, _mm512_mul_ps(n, load_bfloat16_to_m512(w + i)));
    }
}

/// \brief x += w * bf16(y * rsqrt(mean(y^2) + eps)), add_rms_norm's values, on one row
void add_norm_row(bf16* xr, const bf16* yr, const bf16* w, int D, float eps) {
    const __m512 rv = _mm512_set1_ps(rms_scale(yr, D, eps));
    for (int d = 0; d < D; d += 16) {
        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(yr + d), rv));
        const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(w + d)));
        store_bf16(xr + d, _mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
    }
}

/// \brief row l of the x operand (n columns) = bf16(bf16(sigmoid(g)) * o), sigmoid_gate's values
void gate_pack_row(uint8_t* xop, size_t l, const bf16* o, const bf16* g, int n) {
    const __m512 one = _mm512_set1_ps(1.0f);
    uint8_t* d = muse_acc16::row_dst(xop, l, (uint32_t)n);
    for (int i = 0; i < n; i += 16, d += 2 * muse_acc16::TILE_BYTES) {
        const __m512 gv = load_bfloat16_to_m512(g + i);
        const __m512 e = _mm512_exp_ps_corrected(_mm512_sub_ps(_mm512_setzero_ps(), gv));
        const __m512 sg = round_bf16(_mm512_div_ps(one, _mm512_add_ps(one, e)));
        pack16(d, _mm512_mul_ps(sg, load_bfloat16_to_m512(o + i)));
    }
}

/// \brief rope_store_kv reading the k|v|q|gate rows without writing them (an NPU output buffer: the host must not
///        dirty its lines), the K / V rows into the cache and the normed + roped q heads to q_out ([L][DQ])
void rope_store_kv_to(const bf16* kvqg, int L, const muse_glimmer_desc& desc, const rope_table& rope,
                      const kv_cache_view& kv, int pos0, const bf16* q_norm, const bf16* k_norm, bool rope_on,
                      bf16* q_out) {
    const int DH = desc.DH, half = desc.RoPE_DIM / 2;
    assert(half * 2 == DH && half % 16 == 0);
    const int stride = desc.kvqg_stride();
    const float eps = desc.rms_norm_eps;
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int l = (int)l0; l < (int)l1; l++) {
            const float* c = rope_on ? rope.cos_t.data() + (size_t)l * half : nullptr;
            const float* s = rope_on ? rope.sin_t.data() + (size_t)l * half : nullptr;
            const bf16* row = kvqg + (size_t)l * stride;
            for (uint32_t h = 0; h < desc.num_kv_heads; h++) {
                bf16* k = kv.row(0, h, pos0 + l);
                rms_norm_row(k, row + h * DH, k_norm, DH, eps);
                if (rope_on) head_rope(k, half, c, s);
                memcpy(kv.row(1, h, pos0 + l), row + desc.DK + h * DH, DH * sizeof(bf16));
            }
            bf16* qr = q_out + (size_t)l * desc.DQ;
            for (uint32_t h = 0; h < desc.num_heads; h++) {
                bf16* q = qr + h * DH;
                rms_norm_row(q, row + desc.DK + desc.DV + h * DH, q_norm, DH, eps);
                if (rope_on) head_rope(q, half, c, s);
            }
        }
    });
}
}  // namespace

// =============================================================================
// weight views: every block in the proj order (row blocks in pairs)
// =============================================================================
q4k_matrix muse_glimmer_prefill_context::kvqg(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.attn_k.offset;
    m.K = desc.D;
    m.N = desc.kvqg_stride();   // k, v, q, gate back to back, each reorder_cpy(.., 2) on its own
    return m;
}

q4k_matrix muse_glimmer_prefill_context::o(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.attn_output.offset;
    m.K = desc.DQ;
    m.N = desc.D;
    return m;
}

q4k_matrix muse_glimmer_prefill_context::up_gate(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.ffn_up.offset;
    m.K = desc.D;
    m.N = 2 * desc.ffn_width;   // [up SLAB | gate SLAB] per round
    return m;
}

q4k_matrix muse_glimmer_prefill_context::down(const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.layer.ffn_down.offset;
    m.K = desc.ffn_width;
    m.N = desc.D;
    return m;
}

// =============================================================================
// forward
// =============================================================================
void muse_glimmer_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D, F = desc.ffn_width;
    xn.resize((size_t)L * D);
    kvqg_out.resize((size_t)L * desc.kvqg_stride());
    attn_out.resize((size_t)L * desc.DQ);
    proj_out.resize((size_t)L * D);
    fused.resize((size_t)L * 2 * F);
    hid.resize((size_t)L * F);
}

void muse_glimmer_prefill_context::prewarm(int L) {
    _reserve(L);
    prefill_pool();   // its threads start here
}

void muse_glimmer_prefill_context::_mm(bf16* y, const q4k_matrix& w, buffer<u8>& proj, const bf16* x, int L,
                                       int glu_piece) {
    if (!npu_mm) {
        if (!glu_piece) {
            dequant_mm(y, w, x, L);
            return;
        }
        dequant_mm(fused.data(), w, x, L);
        silu_glu(y, fused.data(), L, w.N / 2, glu_piece);
        return;
    }
    muse_glimmer_prefill_overlay::dq_weight dw;
    dw.offset = (size_t)(w.base - proj.data());
    overlay->dequant_mm(y, x, L, proj, dw, w.K, w.N, glu_piece);
    if (mm_check) {
        const int Dy = glu_piece ? w.N / 2 : w.N;
        std::vector<bf16> ref((size_t)L * Dy);
        if (glu_piece) {
            dequant_mm(fused.data(), w, x, L);
            silu_glu(ref.data(), fused.data(), L, Dy, glu_piece);
        } else {
            dequant_mm(ref.data(), w, x, L);
        }
        double dot = 0, na = 0, nb = 0, nd = 0;
        for (size_t i = 0; i < ref.size(); i++) {
            const double a = (float)y[i], b = (float)ref[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            nd += (a - b) * (a - b);
        }
        std::cout << "[muse mm check] " << w.K << " -> " << w.N << (glu_piece ? " glu" : "") << " L " << L
                  << ": cos " << dot / std::sqrt(na * nb + 1e-30) << " rel-rms " << std::sqrt(nd / (nb + 1e-30))
                  << std::endl;
    }
}

void muse_glimmer_prefill_context::forward(bf16* x, int L, int pos0, std::vector<muse_glimmer_layer_buffers>& layers,
                                           uint32_t MAX_L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    const host_clock::time_point t0 = host_clock::now();
    rope.build(L, desc, pos0);

    npu_mm = overlay && !mm_host;
    npu_attn = overlay && !attn_host && L <= muse_glimmer_prefill_overlay::MAX_ROWS;
    use_acc16 = acc16 && npu_mm && npu_attn && !mm_check && L >= acc16_min_l;
    if (overlay) {
        overlay->invalidate();   // the decode layers / lm_head ran since the last forward()
        overlay->reset_timers();
        if (npu_attn) overlay->prepare_attention(L, pos0, MAX_L);
    }

    if (use_acc16) {
        acc16->reset_timers();
        acc16->prepare(L, pos0);
        host_clock::time_point t = host_clock::now();
        const int D = desc.D;
        const bf16* w = rms_weight(layers[0], desc.layer.input_norm);
        uint8_t* xd = acc16->x_d();
        const int off = acc16->row_off();
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) norm_pack_row(xd, off + l, x + (size_t)l * D, w, D, desc.rms_norm_eps);
        });
        lap(stage_us[S_NORM], t);
        for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
            const bf16* next =
                layer + 1 < desc.num_hidden_layers ? rms_weight(layers[layer + 1], desc.layer.input_norm) : nullptr;
            _acc16_layer(layer, x, L, pos0, layers[layer], next, MAX_L);
            if (on_layer) on_layer(layer, x, L, pos0);
        }
    } else {
        for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
            _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
            _mlp(layer, x, L, layers[layer]);
            if (on_layer) on_layer(layer, x, L, pos0);
        }
    }

    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|g, o", "q/k norm + rope + kv store",
                                             "attention", "dequant_mm mlp", "gate + glu + residual", "kv cache sync"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[muse prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), matmuls on "
                  << (use_acc16 ? "npu (acc16)" : npu_mm ? "npu (overlay)" : "host")
                  << ", attention on " << (npu_attn ? "npu" : "host") << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
        }
        if (overlay) {
            std::cout << "    overlay: dequant_mm runs " << overlay->mm_us / 1000.0 << " ms (" << overlay->mm_calls
                      << "), attention runs " << overlay->attn_us / 1000.0 << " ms (" << overlay->attn_calls
                      << "), BO syncs " << overlay->sync_us / 1000.0 << " ms, copies " << overlay->copy_us / 1000.0
                      << " ms" << std::endl;
        }
        if (use_acc16) {
            std::cout << "    acc16: runs " << acc16->run_us / 1000.0 << " ms (" << acc16->calls << "), BO syncs "
                      << acc16->sync_us / 1000.0 << " ms" << std::endl;
        }
    }
}

void muse_glimmer_prefill_context::_acc16_layer(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                                                const bf16* next_in_norm, uint32_t MAX_L) {
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D, DQ = desc.DQ, stride = desc.kvqg_stride();
    const int off = acc16->row_off();   // token pos0 + l is row off + l of the x operands
    host_clock::time_point t = host_clock::now();

    // k|v|q|gate of the packed input norm (x_d, written by the previous layer / forward())
    acc16->run_kvqg(*buf.proj);
    lap(stage_us[S_MM_ATTN], t);
    const bf16* y = acc16->y_kvqg();

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv_to(y, L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                     desc.has_rope(layer), overlay->q_rows());
    lap(stage_us[S_ROPE_KV], t);
    if (buf.kv_cache->has_bo()) {
        // only the rows written: pos0 .. pos0 + L - 1 of each column block
        const size_t row_bytes = desc.kv_col_row() * sizeof(bf16);
        const size_t blocks = (desc.DK + desc.DV) / desc.kv_col_row();
        for (size_t b = 0; b < blocks; b++) {
            buf.kv_cache->sync_range_to_device_exact((b * MAX_L + (size_t)pos0) * row_bytes, (size_t)L * row_bytes);
        }
    }
    lap(stage_us[S_SYNC], t);

    // the acc16 context ran since the overlay's last run: its configuration is gone
    overlay->invalidate();
    overlay->attention_in_place(*buf.kv_cache, layer, desc.is_sliding(layer));
    lap(stage_us[S_ATTN], t);

    // o's x = the gated attention output
    {
        const bf16* o = overlay->o_rows();
        const bf16* g = y + desc.DK + desc.DV + desc.DQ;
        uint8_t* xq = acc16->x_q();
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) gate_pack_row(xq, off + l, o + (size_t)l * DQ, g + (size_t)l * stride, DQ);
        });
    }
    lap(stage_us[S_GLU_ADD], t);
    acc16->run_o(*buf.proj);
    lap(stage_us[S_MM_ATTN], t);

    // x += post-attention norm(o); up|gate's x = the pre-ffn norm
    {
        const bf16* yo = acc16->y_out(0);
        const bf16* wp = rms_weight(buf, W.post_attention_norm);
        const bf16* wf = rms_weight(buf, W.pre_feedforward_norm);
        uint8_t* xd = acc16->x_d();
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) {
                bf16* xr = x + (size_t)l * D;
                add_norm_row(xr, yo + (size_t)l * D, wp, D, desc.post_norm_eps);
                norm_pack_row(xd, off + l, xr, wf, D, desc.rms_norm_eps);
            }
        });
    }
    lap(stage_us[S_GLU_ADD], t);
    acc16->run_mlp(*buf.proj);
    lap(stage_us[S_MM_MLP], t);

    // x += post-ffn norm(down); the next layer's x = its input norm
    {
        const bf16* y0 = acc16->y_out(0);
        const bf16* y1 = acc16->y_out(1);
        const bf16* wp = rms_weight(buf, W.post_feedforward_norm);
        uint8_t* xd = acc16->x_d();
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            std::vector<bf16> sum(D);
            for (int64_t l = l0; l < l1; l++) {
                // down's two k halves (each a bf16 output), added in fp32 and rounded once
                const bf16* a = y0 + (size_t)l * D;
                const bf16* b = y1 + (size_t)l * D;
                for (int d = 0; d < D; d += 16)
                    store_bf16(sum.data() + d,
                               _mm512_add_ps(load_bfloat16_to_m512(a + d), load_bfloat16_to_m512(b + d)));
                bf16* xr = x + (size_t)l * D;
                add_norm_row(xr, sum.data(), wp, D, desc.post_norm_eps);
                if (next_in_norm) norm_pack_row(xd, off + l, xr, next_in_norm, D, desc.rms_norm_eps);
            }
        });
    }
    lap(stage_us[S_GLU_ADD], t);
}

void muse_glimmer_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, muse_glimmer_layer_buffers& buf,
                                                    uint32_t MAX_L) {
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();

    rms_norm(xn.data(), x, rms_weight(buf, W.input_norm), L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);

    _mm(kvqg_out.data(), kvqg(*buf.proj), *buf.proj, xn.data(), L);
    lap(stage_us[S_MM_ATTN], t);

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    // host attention: rows before pos0 may have come from the NPU, see them before
    // writing ours. The NPU attention reads them on the device; the host never does.
    if (!npu_attn && pos0 > 0 && buf.kv_cache->has_bo()) buf.kv_cache->sync_from_device();
    lap(stage_us[S_SYNC], t);
    // the q / k norm weights sit behind the cos / sin table (muse_glimmer_model_def.cpp)
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv(kvqg_out.data(), L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                  desc.has_rope(layer));
    lap(stage_us[S_ROPE_KV], t);
    // the attention / decode read them next on the device
    if (buf.kv_cache->has_bo()) {
        if (npu_attn) {
            // only the rows written: pos0 .. pos0 + L - 1 of each column block
            const size_t row_bytes = desc.kv_col_row() * sizeof(bf16);
            const size_t blocks = (desc.DK + desc.DV) / desc.kv_col_row();
            for (size_t b = 0; b < blocks; b++) {
                buf.kv_cache->sync_range_to_device_exact((b * MAX_L + (size_t)pos0) * row_bytes, (size_t)L * row_bytes);
            }
        } else {
            buf.kv_cache->sync_to_device();
        }
    }
    lap(stage_us[S_SYNC], t);

    const int stride = desc.kvqg_stride();
    const bf16* q = kvqg_out.data() + desc.DK + desc.DV;
    const bf16* g = q + desc.DQ;
    if (npu_attn) {
        overlay->attention(attn_out.data(), q, stride, *buf.kv_cache, layer, desc.is_sliding(layer));
    } else {
        attention(attn_out.data(), q, stride, kv, L, pos0, desc.num_heads, desc.num_kv_heads,
                  desc.is_sliding(layer) ? (int)desc.sliding_window : 0);
    }
    lap(stage_us[S_ATTN], t);

    sigmoid_gate(attn_out.data(), g, stride, L, desc.DQ);
    lap(stage_us[S_GLU_ADD], t);
    _mm(proj_out.data(), o(*buf.proj), *buf.proj, attn_out.data(), L);
    lap(stage_us[S_MM_ATTN], t);
    add_rms_norm(x, proj_out.data(), rms_weight(buf, W.post_attention_norm), L, D, desc.post_norm_eps);
    lap(stage_us[S_GLU_ADD], t);
}

void muse_glimmer_prefill_context::_mlp(int layer, bf16* x, int L, muse_glimmer_layer_buffers& buf) {
    (void)layer;
    const muse_glimmer_layer_def& W = desc.layer;
    const int D = desc.D;
    host_clock::time_point t = host_clock::now();
    rms_norm(xn.data(), x, rms_weight(buf, W.pre_feedforward_norm), L, D, desc.rms_norm_eps);
    lap(stage_us[S_NORM], t);
    if (npu_mm && !mm_check) {
        // up|gate + GLU and down back to back on the NPU: the hidden rows stay there
        const q4k_matrix& ug = up_gate(*buf.proj);
        const q4k_matrix& dn = down(*buf.proj);
        muse_glimmer_prefill_overlay::dq_weight w1, w2;
        w1.offset = (size_t)(ug.base - buf.proj->data());
        w2.offset = (size_t)(dn.base - buf.proj->data());
        overlay->dequant_mm_glu(proj_out.data(), xn.data(), L, *buf.proj, w1, ug.K, ug.N,
                                muse_glimmer_desc::UP_GATE_SLAB, w2, dn.N);
        lap(stage_us[S_MM_MLP], t);
    } else {
        _mm(hid.data(), up_gate(*buf.proj), *buf.proj, xn.data(), L, muse_glimmer_desc::UP_GATE_SLAB);
        lap(stage_us[S_MM_MLP], t);
        _mm(proj_out.data(), down(*buf.proj), *buf.proj, hid.data(), L);
        lap(stage_us[S_MM_MLP], t);
    }
    add_rms_norm(x, proj_out.data(), rms_weight(buf, W.post_feedforward_norm), L, D, desc.post_norm_eps);
    lap(stage_us[S_GLU_ADD], t);
}
