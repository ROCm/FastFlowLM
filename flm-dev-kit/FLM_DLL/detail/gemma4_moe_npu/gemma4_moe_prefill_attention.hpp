// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_attention.hpp
/// \brief Prefill attention of Gemma 4 MoE on the NPU: the prefill overlay's two
///        attention ops (gemma4_moe_prefill_overlay::start_attention), which take any
///        q / o row pitch and kv row pitch through their control sequences.
/// \note Both ops apply no 1/sqrt(d) scale (Gemma 4's q and k are normed, scale 1.0)
///       and mask key `pos` of query `q` unless q - window < pos <= q, both counted in
///       the rows of the kv buffer they read. A run covers rounds of 128 query rows:
///       q and o must span attn_rows(L) rows; the rows past L are computed and dropped.
///
///       Sliding (16 q heads, 8 kv heads, DH 256): four units of two columns, two q heads
///       per kv head. It cannot read the decode ring (position % rows is not monotonic),
///       so it reads an unrolled window: row 0 is position win_begin, and positions are
///       passed relative to it (both mask terms are differences, so the shift cancels).
///
///       Global (16 q heads, 2 kv heads, DH 512): the 16 even-row cores, two q heads of
///       one kv head per call, one kv stream broadcast to all; it reads the decode cache
///       [rows][K] then [rows][V] as it is, with a window as tall as the cache (plain
///       causal).
///
///       Both run in the overlay's hw context, next to the layer's matmuls.
#pragma once
#include <cstdint>
#include "npu_utils/npu_utils.hpp"
#include "gemma4_moe_npu_def.hpp"
#include "gemma4_moe_prefill_overlay.hpp"

class gemma4_moe_prefill_attention {
public:
    explicit gemma4_moe_prefill_attention(gemma4_moe_prefill_overlay* overlay) : overlay(overlay) {}

    static constexpr int ROUND = 128;   ///< query rows per round, kv rows per block
    /// \brief query rows a run of L rows computes (q and o must span them)
    static int attn_rows(int L) { return (L + ROUND - 1) / ROUND * ROUND; }

    // ---- global layers ----
    /// \brief can a global layer of `cache_rows` rows run L query rows at pos0 (the last
    ///        round reads keys up to the end of its 128-row block, at most MAX_KV_BLOCKS
    ///        blocks: one shim descriptor dimension)?
    static constexpr int MAX_KV_BLOCKS = 1024;
    static bool global_fits(int pos0, int L, int cache_rows) {
        const int kv_blocks = (pos0 + attn_rows(L) + ROUND - 1) / ROUND;
        return kv_blocks * ROUND <= cache_rows && kv_blocks <= MAX_KV_BLOCKS;
    }
    /// \brief o = attention of query rows pos0 .. pos0 + L - 1 over cache rows 0 .. their
    ///        own position, on the overlay, waited on
    /// \param o     [attn_rows(L)][o_stride], q head h at column h * DH
    /// \param q     [attn_rows(L)][q_stride], q head h at column h * DH (flushed)
    /// \param cache the layer's decode cache: [cache_rows][kv_heads * DH] K, then V
    ///              (rows 0 .. pos0 + L - 1 flushed)
    void run_global(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride, buffer<bf16>& cache,
                    int cache_rows, int pos0, int L, int heads, int kv_heads, int DH);

    // ---- sliding layers ----
    /// \brief the unrolled window, at least `sliding_window + attn_rows(L) + 128` rows of
    ///        kv_row (the most a chunk of L rows reads), K rows then as many V rows
    /// \note Grown only: its row count stays put between calls.
    void reserve_window(int sliding_window, int L, int kv_row);
    bf16* window_k() { return swa_kv.data(); }
    bf16* window_v() { return swa_kv.data() + (size_t)swa_rows * swa_row; }
    int window_rows() const { return swa_rows; }
    buffer<bf16>& window() { return swa_kv; }
    /// \brief rows past which a run of L query rows from window row L_begin reads nothing
    static int window_read_end(int L_begin, int L) { return L_begin + attn_rows(L) + ROUND - 1; }
    /// \brief can the overlay run this sliding layer's attention?
    static bool sliding_fits(int heads, int kv_heads, int DH, int window) {
        return DH == 256 && gemma4_moe_prefill_overlay::attn_fits(heads, kv_heads, DH, window);
    }
    /// \brief starts the attention of window rows L_begin .. L_begin + L - 1 on the
    ///        overlay (o and q as in run_global, the window flushed up to
    ///        window_read_end); wait_sliding() on it before any other overlay run
    flm_rt::run start_sliding(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride, int L_begin, int L,
                              int heads, int kv_heads, int DH, int window);
    void wait_sliding(flm_rt::run& run);

private:
    gemma4_moe_prefill_overlay* overlay;
    // the sliding run in flight: what wait_sliding makes again if it did not complete
    gemma4_moe_prefill_overlay::attn_shape sliding_shape;
    buffer<bf16>* sliding_o = nullptr;
    buffer<bf16>* sliding_q = nullptr;
    buffer<bf16> swa_kv;
    int swa_rows = 0, swa_row = 0;
};
