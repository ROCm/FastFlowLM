// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill.cpp
/// \brief Batched prefill of Gemma 4 MoE, see gemma4_moe_prefill.hpp
#include <chrono>
#include <iostream>
#include "gemma4_moe_prefill.hpp"

using namespace gemma4_moe_cpu;

namespace {
const bool time_prefill = std::getenv("GEMMA4_MOE_TIME_PREFILL") != nullptr;
using host_clock = std::chrono::steady_clock;

/// \brief adds the time since `t` to `acc` and moves `t` on
void lap(double& acc, host_clock::time_point& t) {
    const host_clock::time_point now = host_clock::now();
    acc += std::chrono::duration<double, std::micro>(now - t).count();
    t = now;
}
}  // namespace

// =============================================================================
// weight views
// =============================================================================
q4k_matrix gemma4_moe_prefill_context::qkv(int layer, const buffer<u8>& proj) const {
    const gemma4_moe_layer_type_t t = desc.layer_type(layer);
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[t].qkv;
    m.K = desc.D;
    m.N = desc.q_dim(t) + desc.k_dim(t) + desc.v_proj_dim(t);   // each reorder_cpy(.., 2) on its own
    return m;
}

q4k_matrix gemma4_moe_prefill_context::o(int layer, const buffer<u8>& proj) const {
    const gemma4_moe_layer_type_t t = desc.layer_type(layer);
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[t].o;
    m.K = desc.q_dim(t);
    m.N = desc.D_PAD;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::up_gate(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].up;
    m.K = desc.D;
    m.N = 2 * desc.dense_size;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::down(int layer, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].down;
    m.K = desc.dense_size;
    m.N = desc.D_PAD;
    return m;
}

q4k_matrix gemma4_moe_prefill_context::expert_up_gate(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m;
    m.base = proj.data() + desc.proj_layout[desc.layer_type(layer)].experts + (size_t)expert * desc.expert_bytes;
    m.K = desc.D;
    m.N = 2 * desc.expert_size;                     // [up 64 | gate 64] per round
    m.kind = q4k_matrix::expert_channels;
    m.channel_bytes = desc.expert_bytes / 2;
    m.part_offset = 0;                              // each stream starts with its up/gate blocks
    return m;
}

q4k_matrix gemma4_moe_prefill_context::expert_down(int layer, int expert, const buffer<u8>& proj) const {
    q4k_matrix m = expert_up_gate(layer, expert, proj);
    m.K = desc.expert_size;
    m.N = desc.D;
    m.part_offset = gemma4_moe_detail::q4k_bytes(2 * desc.expert_size, desc.D) / 2;   // ... then its down blocks
    return m;
}

// =============================================================================
// forward
// =============================================================================
void gemma4_moe_prefill_context::_reserve(int L) {
    if (L <= capacity) return;
    capacity = L;
    const size_t D = desc.D, D_PAD = desc.D_PAD;
    const size_t qkv_row = std::max(desc.SWA_DQ + 2 * desc.SWA_DK, desc.DQ + desc.DK);
    const size_t k_row = std::max(desc.SWA_DK, desc.DK);
    xn.resize((size_t)L * D);
    qkv_out.resize((size_t)L * qkv_row);
    k_new.resize((size_t)L * k_row);
    v_new.resize((size_t)L * k_row);
    attn_out.resize((size_t)L * std::max(desc.SWA_DQ, desc.DQ));
    proj_out.resize((size_t)L * D_PAD);
    fused.resize((size_t)L * 2 * std::max(desc.dense_size, desc.expert_size));
    hid.resize((size_t)L * std::max(desc.dense_size, desc.expert_size));
    dense_n.resize((size_t)L * D);
    logits.resize((size_t)L * desc.num_experts);
    moe_sum.resize((size_t)L * D);
}

void gemma4_moe_prefill_context::forward(bf16* x, int L, int pos0, std::vector<gemma4_moe_layer_buffers>& layers,
                                         uint32_t MAX_L, const int* blk) {
    _reserve(L);
    std::fill(std::begin(stage_us), std::end(stage_us), 0.0);
    const host_clock::time_point t0 = host_clock::now();

    for (uint32_t layer = 0; layer < desc.num_hidden_layers; layer++) {
        _attention_block(layer, x, L, pos0, layers[layer], MAX_L, blk);
        _ffn(layer, x, L, layers[layer]);
    }

    if (time_prefill) {
        static const char* names[S_COUNT] = {"rms norm", "dequant_mm q|k|v, o", "q/k/v norm + rope + kv store",
                                             "attention", "dequant_mm dense", "router",
                                             "dequant_mm experts", "glu + residual + gather"};
        const double total = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
        std::cout << "[gemma4_moe prefill] " << L << " tokens at " << pos0 << ": " << total / 1000.0 << " ms ("
                  << total / L / 1000.0 << " ms/token)" << std::endl;
        for (int s = 0; s < S_COUNT; s++) {
            std::cout << "    " << names[s] << ": " << stage_us[s] / 1000.0 << " ms" << std::endl;
        }
    }
}

void gemma4_moe_prefill_context::_mm(bf16* y, const q4k_matrix& w, const bf16* x, int L) {
    dequant_mm(y, w, x, L);
}

void gemma4_moe_prefill_context::_attention_block(int layer, bf16* x, int L, int pos0, gemma4_moe_layer_buffers& buf,
                                                  uint32_t MAX_L, const int* blk) {
    const gemma4_moe_layer_type_t type = desc.layer_type(layer);
    const bool global = desc.is_global_layer_idx(layer);
    const int D = desc.D, DH = desc.head_dim(type);
    const int H = desc.num_attention_heads, KVH = global ? desc.num_kv_heads : desc.swa_num_kv_heads;
    const int q_dim = desc.q_dim(type), k_dim = desc.k_dim(type);
    const bf16* norms = buf.rms->data();
    host_clock::time_point t = host_clock::now();

    rms_norm(xn.data(), D, x, D, norms + 0 * (size_t)D, L, D, desc.rms_norm_eps);   // input_layernorm
    lap(stage_us[S_NORM], t);

    const q4k_matrix w_qkv = qkv(layer, *buf.proj);
    _mm(qkv_out.data(), w_qkv, xn.data(), L);
    lap(stage_us[S_MM_ATTN], t);

    // rope/rms buffer: [cos DH/2 | sin DH/2 | q_norm DH | k_norm DH]
    const bf16* q_norm = buf.rope_rms->data() + DH;
    const bf16* k_norm = q_norm + DH;
    qkv_norm_rope(qkv_out.data(), k_new.data(), v_new.data(), L, pos0, H, KVH, DH, global,
                  desc.inv_freq(type), q_norm, k_norm, desc.rms_norm_eps);
    lap(stage_us[S_ROPE_KV], t);

    // the cache rows before pos0 may have come from the NPU: see them first
    const int rows = (int)desc.get_kv_rows(type, MAX_L);
    if (pos0 > 0) buf.kv_cache->sync_from_device();
    kv_source kv;
    kv.cache_k = buf.kv_cache->data();
    kv.cache_v = kv.cache_k + (size_t)rows * k_dim;
    kv.cache_rows = rows;
    kv.ring = !global;
    kv.k_new = k_new.data();
    kv.v_new = v_new.data();
    kv.row = k_dim;
    kv.pos0 = pos0;
    attention(attn_out.data(), qkv_out.data(), w_qkv.N, kv, L, pos0, H, KVH, DH,
              global ? 0 : (int)desc.sliding_window, global ? nullptr : blk);
    lap(stage_us[S_ATTN], t);

    // this chunk's K/V into the decode cache: every row on a global layer, the last
    // `rows` positions on a sliding one (each at its ring slot)
    {
        bf16* ck = buf.kv_cache->data();
        bf16* cv = ck + (size_t)rows * k_dim;
        const int first = global ? 0 : std::max(0, L - rows);
        #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
        for (int l = first; l < L; l++) {
            const size_t slot = global ? (size_t)(pos0 + l) : (size_t)((pos0 + l) % rows);
            memcpy(ck + slot * k_dim, k_new.data() + (size_t)l * k_dim, k_dim * sizeof(bf16));
            memcpy(cv + slot * k_dim, v_new.data() + (size_t)l * k_dim, k_dim * sizeof(bf16));
        }
        buf.kv_cache->sync_to_device();
    }
    lap(stage_us[S_ROPE_KV], t);

    _mm(proj_out.data(), o(layer, *buf.proj), attn_out.data(), L);
    lap(stage_us[S_MM_ATTN], t);
    // h1 = h + post_attention_layernorm(o), into x
    rms_norm(xn.data(), D, proj_out.data(), desc.D_PAD, norms + 1 * (size_t)D, L, D, desc.rms_norm_eps);
    add_rows(x, xn.data(), D, L, D);
    lap(stage_us[S_GLU_ADD], t);
}

void gemma4_moe_prefill_context::_ffn(int layer, bf16* x, int L, gemma4_moe_layer_buffers& buf) {
    const int D = desc.D, E = desc.num_experts, W = desc.expert_size;
    const bf16* norms = buf.rms->data();
    const float eps = desc.rms_norm_eps;
    host_clock::time_point t = host_clock::now();

    // dense MLP: pre_feedforward_layernorm, then post_feedforward_layernorm_1 into dense_n
    rms_norm(xn.data(), D, x, D, norms + 3 * (size_t)D, L, D, eps);
    lap(stage_us[S_NORM], t);
    _mm(fused.data(), up_gate(layer, *buf.proj), xn.data(), L);
    lap(stage_us[S_MM_DENSE], t);
    gelu_glu(hid.data(), fused.data(), L, desc.dense_size, gemma4_moe_desc::UP_GATE_ROWS_PER_ROUND);
    lap(stage_us[S_GLU_ADD], t);
    _mm(proj_out.data(), down(layer, *buf.proj), hid.data(), L);
    lap(stage_us[S_MM_DENSE], t);
    rms_norm(dense_n.data(), D, proj_out.data(), desc.D_PAD, norms + 4 * (size_t)D, L, D, eps);
    lap(stage_us[S_NORM], t);

    // MoE input: pre_feedforward_layernorm_2(h1); the router weight is folded for it
    rms_norm(xn.data(), D, x, D, norms + 2 * (size_t)D, L, D, eps);
    router_logits(logits.data(), xn.data(), norms + desc.router_w_offset[0], norms + desc.router_w_offset[1], L, D, E);
    std::vector<expert_task> tasks = route(logits.data(), *buf.expert_scale, L, E, desc.top_k_experts);
    std::fill(moe_sum.begin(), moe_sum.begin() + (size_t)L * D, 0.0f);
    lap(stage_us[S_ROUTER], t);

    // each expert on its own tokens, gathered into a dense block, then scattered back
    // with its weight into the fp32 sum
    std::vector<bf16> xe, fe, he, ye;
    for (const expert_task& task : tasks) {
        const int n = (int)task.tokens.size();
        xe.resize((size_t)n * D);
        fe.resize((size_t)n * 2 * W);
        he.resize((size_t)n * W);
        ye.resize((size_t)n * D);
        for (int i = 0; i < n; i++) {
            memcpy(xe.data() + (size_t)i * D, xn.data() + (size_t)task.tokens[i] * D, D * sizeof(bf16));
        }
        lap(stage_us[S_GLU_ADD], t);
        _mm(fe.data(), expert_up_gate(layer, task.expert, *buf.proj), xe.data(), n);
        lap(stage_us[S_MM_EXPERT], t);
        gelu_glu(he.data(), fe.data(), n, W, gemma4_moe_desc::EXPERT_ROWS_PER_ROUND);
        lap(stage_us[S_GLU_ADD], t);
        _mm(ye.data(), expert_down(layer, task.expert, *buf.proj), he.data(), n);
        lap(stage_us[S_MM_EXPERT], t);
        // a token appears once per expert, so rows never collide inside one task
        #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
        for (int i = 0; i < n; i++) {
            float* acc = moe_sum.data() + (size_t)task.tokens[i] * D;
            const bf16* y = ye.data() + (size_t)i * D;
            for (int d = 0; d < D; d++) acc[d] += task.weights[i] * (float)y[d];
        }
        lap(stage_us[S_GLU_ADD], t);
    }

    // h = (h1 + post_feedforward_layernorm(dense_n + post_feedforward_layernorm_2(moe))) * layer_scalar
    rms_norm(moe_sum.data(), D, moe_sum.data(), D, norms + 5 * (size_t)D, L, D, eps);
    const bf16* w_post = norms + 6 * (size_t)D;
    const float scalar = buf.layer_scalar;
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        float* f = dense_n.data() + (size_t)l * D;
        const float* m = moe_sum.data() + (size_t)l * D;
        double ss = 0.0;
        for (int d = 0; d < D; d++) {
            f[d] += m[d];
            ss += (double)f[d] * f[d];
        }
        const float r = 1.0f / std::sqrt((float)(ss / D) + eps);
        bf16* xr = x + (size_t)l * D;
        for (int d = 0; d < D; d++) {
            xr[d] = (bf16)(((float)xr[d] + f[d] * r * (float)w_post[d]) * scalar);
        }
    }
    lap(stage_us[S_GLU_ADD], t);
}
