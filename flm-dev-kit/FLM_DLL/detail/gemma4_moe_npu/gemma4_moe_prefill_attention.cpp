// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_attention.cpp
/// \brief Prefill attention on the NPU, see gemma4_moe_prefill_attention.hpp
/// \note Both kinds of layer run on the prefill overlay's attention ops; their
///       control sequences are gemma4_moe_prefill_overlay.cpp's gen_attn_seq (sliding)
///       and gen_attn_g_seq (global).
#include <algorithm>
#include <stdexcept>
#include "gemma4_moe_prefill_attention.hpp"

void gemma4_moe_prefill_attention::run_global(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                              buffer<bf16>& cache, int cache_rows, int pos0, int L, int heads,
                                              int kv_heads, int DH) {
    if (!global_fits(pos0, L, cache_rows)) throw std::runtime_error("gemma4_moe global prefill attention: cache too short");
    gemma4_moe_prefill_overlay::attn_shape a;
    a.L_begin = pos0;
    a.L = L;
    a.q_stride = q_stride;
    a.o_stride = o_stride;
    a.kv_row = kv_heads * DH;
    a.v_base = (size_t)cache_rows * a.kv_row;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.DH = DH;
    a.window = (cache_rows + ROUND - 1) / ROUND * ROUND;   // past every key: plain causal
    if (!gemma4_moe_prefill_overlay::attn_fits(heads, kv_heads, DH, a.window)) {
        throw std::runtime_error("gemma4_moe global prefill attention: shape the overlay does not take");
    }
    flm_rt::run run = overlay->start_attention(o, q, cache, a);
    overlay->wait_attention(run, o, q, cache, a);
}

void gemma4_moe_prefill_attention::reserve_window(int sliding_window, int L, int kv_row) {
    const int rows = sliding_window + attn_rows(L) + ROUND;
    if (rows <= swa_rows && kv_row == swa_row) return;
    swa_rows = std::max(rows, kv_row == swa_row ? swa_rows : 0);
    swa_row = kv_row;
    swa_kv = overlay->create_buffer((size_t)2 * swa_rows * swa_row);
    swa_kv.sync_to_device();
}

flm_rt::run gemma4_moe_prefill_attention::start_sliding(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                                        int L_begin, int L, int heads, int kv_heads, int DH,
                                                        int window) {
    if (window_read_end(L_begin, L) > swa_rows || kv_heads * DH != swa_row) {
        throw std::runtime_error("gemma4_moe sliding prefill attention: window buffer too small");
    }
    gemma4_moe_prefill_overlay::attn_shape a;
    a.L_begin = L_begin;
    a.L = L;
    a.q_stride = q_stride;
    a.o_stride = o_stride;
    a.kv_row = swa_row;
    a.v_base = (size_t)swa_rows * swa_row;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.DH = DH;
    a.window = window;
    sliding_shape = a;
    sliding_o = &o;
    sliding_q = &q;
    return overlay->start_attention(o, q, swa_kv, a);
}

void gemma4_moe_prefill_attention::wait_sliding(flm_rt::run& run) {
    overlay->wait_attention(run, *sliding_o, *sliding_q, swa_kv, sliding_shape);
}
