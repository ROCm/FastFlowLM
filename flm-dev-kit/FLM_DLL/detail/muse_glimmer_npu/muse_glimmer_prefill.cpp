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
    if (overlay) {
        overlay->invalidate();   // the decode layers / lm_head ran since the last forward()
        overlay->reset_timers();
        if (npu_attn) overlay->prepare_attention(L, pos0, MAX_L);
    }

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
        _mlp(layer, x, L, layers[layer]);
    }

    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|g, o", "q/k norm + rope + kv store",
                                             "attention", "dequant_mm mlp", "gate + glu + residual", "kv cache sync"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[muse prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token), matmuls on " << (npu_mm ? "npu" : "host")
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
    }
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
