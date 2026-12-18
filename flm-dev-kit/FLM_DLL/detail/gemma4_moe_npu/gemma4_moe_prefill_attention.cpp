// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_attention.cpp
/// \brief Prefill attention on the NPU, see gemma4_moe_prefill_attention.hpp
/// \note Both kinds of layer run on the prefill overlay's attention ops; their
///       control sequences are gemma4_moe_prefill_overlay.cpp's gen_attn_seq (sliding)
///       and gen_attn_g_seq (global).
#include <algorithm>
#include <chrono>
#include <stdexcept>
#include "gemma4_moe_prefill_attention.hpp"
#include "gemma4_moe_kv_bfp16.hpp"

bool gemma4_moe_prefill_attention::_grow(packed_kv& p, int min_rows, int kv_heads, int DH) {
    min_rows = (min_rows + 15) / 16 * 16;
    if (p.kv_rows >= min_rows && p.kv_heads == kv_heads && p.DH == DH) return false;
    p.kv_rows = std::max(min_rows, p.kv_heads == kv_heads && p.DH == DH ? p.kv_rows : 0);
    p.kv_heads = kv_heads;
    p.DH = DH;
    p.v_base = gemma4_moe_kv_bfp16::bytes((size_t)kv_heads * p.kv_rows, DH) / sizeof(bf16);
    p.buf = overlay->create_buffer(2 * p.v_base);
    return true;
}

void gemma4_moe_prefill_attention::_pack(packed_kv& p, int min_rows, const bf16* k, const bf16* v, int kv_heads,
                                         int DH, int row_begin, int rows, int valid) {
    namespace kvb = gemma4_moe_kv_bfp16;
    const auto t0 = std::chrono::steady_clock::now();
    if (_grow(p, min_rows, kv_heads, DH)) row_begin = 0;   // a new buffer: all of it
    row_begin = row_begin / 16 * 16;
    const size_t v_bytes = p.v_base * sizeof(bf16);
    uint8_t* dst = reinterpret_cast<uint8_t*>(p.buf.data());
    kvb::pack(dst, v_bytes, p.kv_rows, k, v, (size_t)kv_heads * DH, kv_heads, DH, row_begin, rows, valid);
    // each head's rows row_begin .. rows - 1, K and V
    const size_t len = rows > row_begin ? kvb::bytes(rows - row_begin, DH) : 0;
    for (int h = 0; h < 2 * kv_heads && len; h++) {
        const size_t off =
            (h >= kv_heads ? v_bytes : 0) + kvb::bytes((size_t)(h % kv_heads) * p.kv_rows + row_begin, DH);
        gemma4_moe_cpu::sync_parallel(p.buf, true, off, len, [&] { p.buf.sync_range_to_device_exact(off, len); });
    }
    pack_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void gemma4_moe_prefill_attention::run_global(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                              const bf16* cache_k, const bf16* cache_v, int cache_rows, int pos0,
                                              int L, int heads, int kv_heads, int DH, int pack_from) {
    if (!global_fits(pos0, L, cache_rows)) throw std::runtime_error("gemma4_moe global prefill attention: cache too short");
    // the run reads rows up to the end of its last round's 128-row block: all of them
    // packed again each call (the cache's earlier rows may have changed since)
    const int read_end = (pos0 + attn_rows(L) + ROUND - 1) / ROUND * ROUND;
    _pack(global_packed, read_end, cache_k, cache_v, kv_heads, DH, pack_from, read_end, pos0 + L);
    gemma4_moe_prefill_overlay::attn_shape a;
    a.L_begin = pos0;
    a.L = L;
    a.q_stride = q_stride;
    a.o_stride = o_stride;
    a.kv_rows = global_packed.kv_rows;
    a.v_base = global_packed.v_base;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.DH = DH;
    a.window = (cache_rows + ROUND - 1) / ROUND * ROUND;   // past every key: plain causal
    if (!gemma4_moe_prefill_overlay::attn_fits(heads, kv_heads, DH, a.window)) {
        throw std::runtime_error("gemma4_moe global prefill attention: shape the overlay does not take");
    }
    flm_rt::run run = overlay->start_attention(o, q, global_packed.buf, a);
    overlay->wait_attention(run, o, q, global_packed.buf, a);
}

int gemma4_moe_prefill_attention::pack_global(const bf16* cache_k, const bf16* cache_v, int pos0, int L,
                                              int kv_heads, int DH, int rows) {
    const int read_end = (pos0 + attn_rows(L) + ROUND - 1) / ROUND * ROUND;   // as run_global
    rows = std::min(rows, read_end) / 16 * 16;
    _pack(global_packed, read_end, cache_k, cache_v, kv_heads, DH, 0, rows, pos0 + L);
    return rows;
}

void gemma4_moe_prefill_attention::reserve_global(int pos0, int L, int kv_heads, int DH) {
    _grow(global_packed, (pos0 + attn_rows(L) + ROUND - 1) / ROUND * ROUND, kv_heads, DH);   // run_global's read end
}

void gemma4_moe_prefill_attention::reserve_window(int sliding_window, int L, int kv_row) {
    const int rows = sliding_window + attn_rows(L) + ROUND;
    if (rows <= swa_rows && kv_row == swa_row) return;
    swa_rows = std::max(rows, kv_row == swa_row ? swa_rows : 0);
    swa_row = kv_row;
    swa_kv = overlay->create_buffer((size_t)2 * swa_rows * swa_row);
}

void gemma4_moe_prefill_attention::reserve_sliding(int sliding_window, int L, int kv_heads, int DH) {
    reserve_window(sliding_window, L, kv_heads * DH);
    _grow(swa_packed, swa_rows, kv_heads, DH);
}

flm_rt::run gemma4_moe_prefill_attention::start_sliding(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                                        int L_begin, int L, int heads, int kv_heads, int DH,
                                                        int window, int row0, int pack_from, flm_rt::run* prev) {
    if (window_read_end(L_begin, L) > swa_rows || kv_heads * DH != swa_row) {
        throw std::runtime_error("gemma4_moe sliding prefill attention: window buffer too small");
    }
    if (prev) {
        // the tiles the run in flight reads only after it is done (see the note in the header)
        const int read_end = (window_read_end(L_begin, L) + 15) / 16 * 16;
        const int held = std::clamp((window_read_end(sliding_shape.L_begin, sliding_shape.L) + 15) / 16 * 16,
                                    pack_from / 16 * 16, read_end);
        _pack(swa_packed, swa_rows, window_k(), window_v(), kv_heads, DH, held, read_end, L_begin + L);
        wait_sliding(*prev);
        prev = nullptr;
        _pack(swa_packed, swa_rows, window_k(), window_v(), kv_heads, DH, pack_from, held, L_begin + L);
    } else {
        pack_sliding(L_begin, L, kv_heads, DH, pack_from);
    }
    gemma4_moe_prefill_overlay::attn_shape a;
    a.L_begin = L_begin;
    a.L = L;
    a.q_stride = q_stride;
    a.o_stride = o_stride;
    a.kv_rows = swa_packed.kv_rows;
    a.v_base = swa_packed.v_base;
    a.heads = heads;
    a.kv_heads = kv_heads;
    a.DH = DH;
    a.window = window;
    a.row0 = row0;
    if (prev) wait_sliding(*prev);
    sliding_shape = a;
    sliding_o = &o;
    sliding_q = &q;
    return overlay->start_attention(o, q, swa_packed.buf, a);
}

int gemma4_moe_prefill_attention::pack_sliding(int L_begin, int L, int kv_heads, int DH, int pack_from) {
    if (window_read_end(L_begin, L) > swa_rows || kv_heads * DH != swa_row) {
        throw std::runtime_error("gemma4_moe sliding prefill attention: window buffer too small");
    }
    // the rows the run reads, in whole tiles (swa_rows is a multiple of 128)
    const int read_end = (window_read_end(L_begin, L) + 15) / 16 * 16;
    _pack(swa_packed, swa_rows, window_k(), window_v(), kv_heads, DH, pack_from, read_end, L_begin + L);
    return read_end;
}

void gemma4_moe_prefill_attention::wait_sliding(flm_rt::run& run) {
    overlay->wait_attention(run, *sliding_o, *sliding_q, swa_packed.buf, sliding_shape);
}
