// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_prefill_overlay.hpp
/// \brief The prefill overlay: dequant_mm and attention in one xclbin
///        (FLM_Xclbin/MuseGlimmer/prefill_overlay, its README has the design).
///        dequant_mm is the bfp16 one: Q4_K weights dequantized to bfp16 in the core
///        (read in place from the decode weight buffers, plain block order), bf16
///        activations, 4 x m rows per block with m picked per call (dq_rows), and an
///        optional fused GLU (y = silu(gate) * up) on the output. Attention reads the
///        decode KV cache in place.
/// \note An xclbin fixes its stream routes, DMA BDs and lock values at load time,
///       and the two ops need different ones. So the overlay xclbin holds only what
///       both share (core programs, memory arenas), and the host writes the
///       active op's configuration into the array when the op changes: ~0.1 ms,
///       instead of a ~2 ms hw context switch between two xclbins.
///
///       Whenever another xclbin runs (decode layers, lm_head), the NPU reloads the
///       overlay on its next run and everything written into it is gone:
///       invalidate() then, and the next run writes the full configuration again.
///
///       HRX manages the hw contexts itself: it may destroy the overlay's context and
///       create a new one between two overlay runs, which loads the overlay again,
///       with nothing written into it. So on HRX every run writes the full
///       configuration (after()).
///
///       A run that does not complete (the driver ends it after its timeout and
///       resets the array) loses that configuration too: the run is made again from
///       a full switch, and only a second failure throws. Every run reads its inputs
///       and writes only its own output, so running it again gives the same result.
///       MUSE_FAKE_FAIL_AT=<n>[,<n>...] makes the n-th run (0-based) of the process
///       report a failure, to test that path.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "muse_glimmer_model_def.hpp"

class muse_glimmer_prefill_overlay {
public:
    /// ops of the overlay (iron/layout.py OPS); NONE = configuration unknown
    enum op_t { OP_NONE = 0, OP_DQ = 1, OP_ATTN = 2 };

    muse_glimmer_prefill_overlay(npu_xclbin_manager* npu, const std::string& xclbin, const muse_glimmer_desc& desc);

    /// \brief another xclbin ran: the next run writes the full configuration
    void invalidate() { configured = OP_NONE; }

    /// \brief the op the array is known to be in after a run of `op`: `op`, or OP_NONE
    ///        where the runtime may load the overlay again between two runs (HRX)
#if defined(FLM_USE_HRX)
    static constexpr int after(int) { return OP_NONE; }
#else
    static constexpr int after(int op) { return op; }
#endif

    /// \brief sets up the attention of a chunk of L tokens at pos0. The q rows are
    ///        zero-padded to a multiple of 128 (one attention round); the cache needs
    ///        muse_glimmer_desc::KV_TAIL_ROWS behind it.
    void prepare_attention(int L, int pos0, uint32_t MAX_L);

    /// \brief out[L][DQ] = attention of q over one layer's decode KV cache
    /// \param q        [L] rows of DQ (normed, roped), row stride q_stride
    /// \param kv_cache the layer's cache, rows 0 .. pos0 + L - 1 filled and on the device
    /// \param layer    the layer: each has its own run
    /// \param sliding  a sliding-window layer (muse_glimmer_desc::sliding_window), else causal
    /// \note No learned sinks: every head gets -max (adds nothing to the softmax).
    void attention(bf16* out, const bf16* q, int q_stride, buffer<bf16>& kv_cache, int layer, bool sliding);

    /// \brief the same with the q rows already in q_rows() (rows 0 .. L - 1, row stride DQ); the output
    ///        is left in o_rows() (rows 0 .. L - 1, row stride DQ, synced to the host)
    void attention_in_place(buffer<bf16>& kv_cache, int layer, bool sliding);
    bf16* q_rows() { return q_buf.data(); }
    const bf16* o_rows() const { return o_buf.data(); }

    /// \brief where a Q4_K matrix is in the weight buffer: row blocks in pairs
    ///        (muse_cpu::q4k_matrix), the 64-row chunks back to back
    struct dq_weight {
        size_t offset = 0;          // bytes into the layer's proj buffer
        bool operator<(const dq_weight& o) const { return offset < o.offset; }
    };

    /// \brief y[L][Dy] = x[L][Din] W^T, W the Q4_K matrix `w` in `weights`
    /// \param y   [L][Dy] bf16, row major; rows past L are not written. Dy = Dout, or
    ///            Dout / 2 with glu_piece (y = silu(gate) * up, W's up and gate rows
    ///            interleaved in pieces of glu_piece rows)
    /// \param x   [L][Din] bf16, row major
    /// \param weights the layer's projection buffer, on the device
    /// \note L is padded up to dq_rows(L) with zero rows, whose outputs are dropped.
    ///       fits() says which shapes the overlay takes.
    void dequant_mm(bf16* y, const bf16* x, int L, buffer<u8>& weights, const dq_weight& w, int Din, int Dout,
                    int glu_piece = 0);

    /// \brief y[L][Dout] = (silu(gate) * up)(x) W2^T: the GLU dequant_mm (w1, Din -> Dmid,
    ///        pieces of glu_piece rows) and then w2 (Dmid / 2 -> Dout) on its output, which
    ///        stays on the device (no copy or sync of the [L][Dmid / 2] hidden rows)
    void dequant_mm_glu(bf16* y, const bf16* x, int L, buffer<u8>& weights, const dq_weight& w1, int Din, int Dmid,
                        int glu_piece, const dq_weight& w2, int Dout);

    /// \brief how a dequant_mm runs `rows` rows: blocks of 4 core rows x m rows
    struct dq_geometry {
        uint32_t blocks, m, covered;   // covered = blocks * 4 * m >= rows
    };
    /// \brief rows a dequant_mm of `rows` rows computes (and its x / y must span)
    static int dq_rows(int rows);

    /// \brief every op's time, summed: BO syncs, host copies in / out of the BOs, the
    ///        dequant_mm and attention runs; and the number of each run
    double sync_us = 0.0, copy_us = 0.0, mm_us = 0.0, attn_us = 0.0;
    long mm_calls = 0, attn_calls = 0;
    void reset_timers() { sync_us = copy_us = mm_us = attn_us = 0.0; mm_calls = attn_calls = 0; }

    /// \brief can dequant_mm take this shape? (the host version takes any)
    static bool fits(int Din, int Dout) { return Din % 512 == 0 && Dout % 512 == 0; }

    /// \brief largest chunk the q / o buffers hold
    static constexpr int MAX_ROWS = 4096;

private:
    /// \brief x / y staging big enough for these element counts, kept across calls
    void _ensure_mm_buffers(size_t x_elems, size_t y_elems);
    /// \brief x into mm_x (padded with zero rows to dq_rows(L)), synced to the device
    void _stage_x(const bf16* x, int L, int L_pad, int Din);
    /// \brief one dequant_mm run, out = in W^T on the device ([L_pad] rows)
    void _dq_run(buffer<bf16>& out, buffer<bf16>& in, int L, int L_pad, buffer<u8>& weights, const dq_weight& w,
                 int Din, int Dout, int glu_piece);

    const muse_glimmer_desc& desc;
    npu_app_manager* mgr;
    int configured = OP_NONE;

    // attention: one app per layer, its sequence written again when the chunk or the
    // op the array comes from changes (the switch is part of the run's sequence)
    struct attn_slot {
        npu_app app;
        long chunk = -1;    // the prepare_attention() it was written for
        int from = OP_NONE;
    };
    std::vector<std::unique_ptr<attn_slot>> attn_slots;
    long attn_chunk = 0;
    int attn_L = 0, attn_L_pad = 0, attn_pos0 = 0;
    uint32_t attn_MAX_L = 0;
    npu_app buf_owner;    // the app the buffers below were created with
    buffer<bf16> q_buf;   // [MAX_ROWS][DQ]: q rows packed, padded to 128 rows
    buffer<bf16> o_buf;   // [MAX_ROWS][DQ]

    // dequant_mm: one run per (rows computed, shape, weight, op the array comes from).
    // The weight buffer is a call argument, so the layers share one run per matrix.
    struct dq_key {
        int L_pad, Din, Dout, from, glu_piece;
        dq_weight w;
        bool operator<(const dq_key& o) const {
            return std::tie(L_pad, Din, Dout, from, glu_piece, w)
                 < std::tie(o.L_pad, o.Din, o.Dout, o.from, o.glu_piece, o.w);
        }
    };
    std::map<dq_key, npu_app> dq_runs;
    /// past this many runs (prompt lengths x matrices x ops) the cache is dropped and rebuilt
    static constexpr size_t MAX_DQ_RUNS = 512;
    buffer<bf16> mm_x;    // [dq_rows(L)][Din] staging, grown as needed
    buffer<bf16> mm_y;    // [dq_rows(L)][Dy]
    buffer<bf16> mm_h;    // [dq_rows(L)][Dmid / 2]: dequant_mm_glu's hidden rows, device only
};
