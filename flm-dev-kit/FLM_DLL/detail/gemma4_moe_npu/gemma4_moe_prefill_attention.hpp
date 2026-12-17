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
///       one kv head per call, one kv stream broadcast to all; it reads the decode cache's
///       rows, with a window as tall as the cache (plain causal).
///
///       Both read K and V as bfp16 tiles of 16 keys (gemma4_moe_kv_bfp16.hpp), packed
///       here on the host from the bf16 rows before each run: about half the bytes of
///       bf16 through the one kv stream that bounds both ops. Both run in the overlay's
///       hw context, next to the layer's matmuls.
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
    /// \param cache_k, cache_v the layer's decode cache rows [cache_rows][kv_heads * DH] on the
    ///              host (rows 0 .. pos0 + L - 1 current there; the run reads them packed)
    /// \param pack_from the rows before it are packed already (pack_global of this call)
    void run_global(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride, const bf16* cache_k,
                    const bf16* cache_v, int cache_rows, int pos0, int L, int heads, int kv_heads, int DH,
                    int pack_from = 0);
    /// \brief ahead of run_global of the same pos0 / L: cache rows 0 .. rows - 1 (current on
    ///        the host) packed, in whole tiles
    /// \return the rows packed: run_global's pack_from
    int pack_global(const bf16* cache_k, const bf16* cache_v, int pos0, int L, int kv_heads, int DH, int rows);
    /// \brief the packed rows run_global of this pos0 / L reads, grown now
    /// \note Before the chunk's first run: pack_global goes while a q|k|v run is in flight,
    ///       and on HRX a buffer made then is ordered behind that run on the one stream (a
    ///       failed one leaves the stream unusable).
    void reserve_global(int pos0, int L, int kv_heads, int DH);

    // ---- sliding layers ----
    /// \brief the unrolled window, at least `sliding_window + attn_rows(L) + 128` rows of
    ///        kv_row (the most a chunk of L rows reads), K rows then as many V rows, bf16 on
    ///        the host (start_sliding packs what the run reads)
    /// \note Grown only: its row count stays put between calls.
    void reserve_window(int sliding_window, int L, int kv_row);
    /// \brief reserve_window and the packed tiles of it, grown now (as reserve_global)
    void reserve_sliding(int sliding_window, int L, int kv_heads, int DH);
    bf16* window_k() { return swa_kv.data(); }
    bf16* window_v() { return swa_kv.data() + (size_t)swa_rows * swa_row; }
    int window_rows() const { return swa_rows; }
    /// \brief rows past which a run of L query rows from window row L_begin reads nothing
    static int window_read_end(int L_begin, int L) { return L_begin + attn_rows(L) + ROUND - 1; }
    /// \brief can the overlay run this sliding layer's attention?
    static bool sliding_fits(int heads, int kv_heads, int DH, int window) {
        return DH == 256 && gemma4_moe_prefill_overlay::attn_fits(heads, kv_heads, DH, window);
    }
    /// \brief starts the attention of window rows L_begin .. L_begin + L - 1 on the
    ///        overlay (o and q as in run_global from their row row0; window rows
    ///        0 .. L_begin + L - 1 written, the rows past them read as zero); wait_sliding()
    ///        on it before any other overlay run
    /// \note A layer's query rows can go in parts, one run each: the host readies a part
    ///       (its q, K and V) while the NPU runs the one before. A run reads the window's
    ///       rows past its last query row as zero. The next part packs the tiles the run
    ///       does not read while it is in flight, and those it reads only after it: a V
    ///       block's 8 keys share an exponent, so a tile with the run's last keys and the
    ///       next part's first ones packs the run's keys differently once the next ones are
    ///       in it (the result would depend on when the NPU read the tile).
    /// \param pack_from the window rows before it are packed already, by the start_sliding
    ///        of an earlier part of the same layer
    /// \param prev     the earlier part's run if still in flight: waited on before the
    ///        packing of the tiles it reads
    flm_rt::run start_sliding(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride, int L_begin, int L,
                              int heads, int kv_heads, int DH, int window, int row0 = 0, int pack_from = 0,
                              flm_rt::run* prev = nullptr);
    /// \brief what start_sliding of the same L_begin / L packs (window rows pack_from up to
    ///        the run's read end, those from L_begin + L on as zero), ahead of it
    /// \return the run's read end: start_sliding's pack_from to pack nothing again
    int pack_sliding(int L_begin, int L, int kv_heads, int DH, int pack_from);
    void wait_sliding(flm_rt::run& run);

    double pack_us = 0.0;   ///< packing K / V and flushing them, both kinds of layer (the caller resets it)

private:
    gemma4_moe_prefill_overlay* overlay;
    // the sliding run in flight: what wait_sliding makes again if it did not complete
    gemma4_moe_prefill_overlay::attn_shape sliding_shape;
    buffer<bf16>* sliding_o = nullptr;
    buffer<bf16>* sliding_q = nullptr;
    buffer<bf16> swa_kv;                 // the bf16 window (host only)
    int swa_rows = 0, swa_row = 0;
    // what the runs read: bfp16 K then V tiles, kv_rows key rows per head (grown only)
    struct packed_kv {
        buffer<bf16> buf;
        int kv_rows = 0, kv_heads = 0, DH = 0;
        size_t v_base = 0;   // bf16 units
    };
    packed_kv swa_packed, global_packed;
    /// \brief p grown to at least min_rows key rows per head of kv_heads x DH
    /// \return a new buffer (nothing packed in it)
    bool _grow(packed_kv& p, int min_rows, int kv_heads, int DH);
    /// \brief rows [row_begin, rows) of k / v (row pitch kv_heads * DH, rows >= valid as zero)
    ///         into p (grown to at least min_rows key rows per head: then all from row 0) and
    ///         flushed; row_begin rounds down to a whole tile
    void _pack(packed_kv& p, int min_rows, const bf16* k, const bf16* v, int kv_heads, int DH, int row_begin, int rows,
               int valid);
};
