// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_prefill.cpp
/// \brief Batched prefill of Muse-Glimmer-1.5-30B, see muse_glimmer_prefill.hpp
#include <chrono>
#include <iostream>
#include "muse_glimmer_prefill.hpp"

using namespace muse_cpu;

namespace {
const bool time_host = std::getenv("MUSE_TIME_HOST") != nullptr;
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

void muse_glimmer_prefill_context::forward(bf16* x, int L, int pos0, std::vector<muse_glimmer_layer_buffers>& layers,
                                           uint32_t MAX_L) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    const host_clock::time_point t0 = host_clock::now();
    rope.build(L, desc, pos0);

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L);
        _mlp(layer, x, L, layers[layer]);
    }

    if (time_host) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm k|v|q|g, o", "q/k norm + rope + kv store",
                                             "attention", "dequant_mm mlp", "gate + glu + residual", "kv cache sync"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[muse prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token)" << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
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

    dequant_mm(kvqg_out.data(), kvqg(*buf.proj), xn.data(), L);
    lap(stage_us[S_MM_ATTN], t);

    kv_cache_view kv;
    kv.base = buf.kv_cache->data();
    kv.MAX_L = MAX_L;
    kv.DH = desc.DH;
    kv.heads_per_col = desc.num_kv_heads / muse_glimmer_desc::ATTN_COLS;
    // rows before pos0 may have come from the NPU: see them before writing ours
    if (pos0 > 0 && buf.kv_cache->has_bo()) buf.kv_cache->sync_from_device();
    lap(stage_us[S_SYNC], t);
    // the q / k norm weights sit behind the cos / sin table (muse_glimmer_model_def.cpp)
    const bf16* rr = buf.rope_rms->data();
    rope_store_kv(kvqg_out.data(), L, desc, rope, kv, pos0, rr + desc.RoPE_DIM, rr + desc.RoPE_DIM + desc.DH,
                  desc.has_rope(layer));
    lap(stage_us[S_ROPE_KV], t);
    if (buf.kv_cache->has_bo()) buf.kv_cache->sync_to_device();    // the decode overlay reads them next
    lap(stage_us[S_SYNC], t);

    const int stride = desc.kvqg_stride();
    const bf16* q = kvqg_out.data() + desc.DK + desc.DV;
    const bf16* g = q + desc.DQ;
    attention(attn_out.data(), q, stride, kv, L, pos0, desc.num_heads, desc.num_kv_heads,
              desc.is_sliding(layer) ? (int)desc.sliding_window : 0);
    lap(stage_us[S_ATTN], t);

    sigmoid_gate(attn_out.data(), g, stride, L, desc.DQ);
    lap(stage_us[S_GLU_ADD], t);
    dequant_mm(proj_out.data(), o(*buf.proj), attn_out.data(), L);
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
    dequant_mm(fused.data(), up_gate(*buf.proj), xn.data(), L);
    lap(stage_us[S_MM_MLP], t);
    silu_glu(hid.data(), fused.data(), L, desc.ffn_width, muse_glimmer_desc::UP_GATE_SLAB);
    lap(stage_us[S_GLU_ADD], t);
    dequant_mm(proj_out.data(), down(*buf.proj), hid.data(), L);
    lap(stage_us[S_MM_MLP], t);
    add_rms_norm(x, proj_out.data(), rms_weight(buf, W.post_feedforward_norm), L, D, desc.post_norm_eps);
    lap(stage_us[S_GLU_ADD], t);
}
