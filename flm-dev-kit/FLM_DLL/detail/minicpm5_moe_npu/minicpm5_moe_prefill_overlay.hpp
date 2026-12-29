// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_prefill_overlay.hpp
/// \brief The prefill overlay: dequant_mm and attention in one xclbin
///        (FLM_Xclbin/MiniCPM5/prefill_overlay, its README has the design).
///        dequant_mm is the bfp16 one: Q4_K weights dequantized to bfp16 in the core,
///        bf16 activations, 4 x m rows per block with m picked per call (dq_rows), and
///        an optional fused GLU (y = silu(gate) * up) on the output.
/// \note An xclbin fixes its stream routes, DMA BDs and lock values at load time,
///       and the two ops need different ones. So the overlay xclbin holds only what
///       both share (core programs, memory arenas), and the host writes the
///       active op's configuration into the array when the op changes: ~0.12 ms,
///       instead of a ~2 ms hw context switch between two xclbins.
///
///       Whenever another xclbin runs (decode layers, lm_head), the NPU reloads the
///       overlay on its next run and everything written into it is gone:
///       invalidate() then, and the next run writes the full configuration again.
///
///       HRX manages the hw contexts itself: it may destroy the overlay's context and
///       create a new one between two overlay runs (seen when an executable it built
///       before is released), which loads the overlay again, with nothing written
///       into it. So on HRX every run writes the full configuration (after()); a
///       run that relied on the previous one's would wait forever on the cores.
///
///       A run that does not complete (the driver ends it after its timeout and
///       resets the array) loses that configuration too: the run is made again from
///       a full switch, and only a second failure throws. Every run reads its inputs
///       and writes only its own output, so running it again gives the same result.
///       MC5_FAKE_FAIL_AT=<n>[,<n>...] makes the n-th run (0-based) of the process
///       report a failure, to test that path.
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "minicpm5_moe_model_def.hpp"

class minicpm5_moe_prefill_overlay {
public:
    /// ops of the overlay (iron/layout.py OPS); NONE = configuration unknown
    enum op_t { OP_NONE = 0, OP_DQ = 1, OP_ATTN = 2 };

    minicpm5_moe_prefill_overlay(npu_xclbin_manager* npu, const std::string& xclbin, const minicpm5_moe_desc& desc);

    /// \brief another xclbin ran: the next run writes the full configuration
    void invalidate() { configured = OP_NONE; }

    /// \brief the op the array is known to be in after a run of `op`: `op`, or OP_NONE
    ///        where the runtime may load the overlay again between two runs (HRX), so
    ///        that every run writes the full configuration
#if defined(FLM_USE_HRX)
    static constexpr int after(int) { return OP_NONE; }
#else
    static constexpr int after(int op) { return op; }
#endif

    /// \brief builds the attention runs for a chunk of L tokens at pos0. Once per
    ///        chunk: every layer's attention is the same run on its own KV cache.
    ///        The q rows are zero-padded to a multiple of 128 (one attention
    ///        round); the cache needs minicpm5_moe_desc::KV_TAIL_ROWS behind it.
    void prepare_attention(int L, int pos0, uint32_t MAX_L);

    /// \brief out[L][DQ] = attention of q over one layer's decode KV cache, for the q
    ///        heads head_begin .. head_end - 1; the other heads' columns of out stay
    /// \param q        [L] rows of DQ (normed, roped), row stride q_stride
    /// \param kv_cache the layer's cache, rows 0 .. pos0 + L - 1 filled and on the device
    /// \param head_begin, head_end multiples of ATTN_HEAD_STEP
    void attention(bf16* out, const bf16* q, int q_stride, buffer<bf16>& kv_cache, int head_begin, int head_end);
    /// \brief q heads one pass over the array computes (one per CU)
    static constexpr int ATTN_HEAD_STEP = 4;

    /// \brief y[L][Dout] = x[L][Din] W^T, W the Q4_K matrix at `w_offset` bytes into
    ///        `weights`, in the overlay's block order (pairs, relaid blocks)
    /// \param y   [L][Dout] bf16, row major; rows past L are not written
    /// \param x   [L][Din] bf16, row major
    /// \param weights the layer's prefill projection buffer, on the device
    /// \note L is padded up to dq_rows(L) with zero rows, whose outputs are dropped.
    ///       Din % 512 and Dout % 512 must hold; fits() says so.
    /// \param channel_bytes 0 for a `pairs` matrix; a routed expert's channel stride
    ///        for an `expert_channels` one (minicpm5_moe_cpu::q4k_matrix)
    void dequant_mm(bf16* y, const bf16* x, int L, buffer<u8>& weights, size_t w_offset, int Din, int Dout,
                    size_t channel_bytes = 0);

    /// \brief one matrix of a batched run: rows row .. row + rows - 1 of the batch's
    ///        x / y buffers times the Q4_K matrix at w_offset (channel_bytes as in
    ///        dequant_mm). The run computes dq_rows(rows) rows from `row`: the job
    ///        owns them, the ones past `rows` only have to be finite in x.
    /// \param glu_piece a fused-GLU run's [up | gate] interleave, in rows (the
    ///        shared expert's SHARED_ROWS_PER_ROUND, a routed one's EXPERT_ROWS_PER_ROUND)
    struct dq_job {
        int row, rows;
        size_t w_offset, channel_bytes;
        int glu_piece = 0;
    };
    /// \brief how a dequant_mm runs `rows` rows: blocks of 4 core rows x m rows
    struct dq_geometry {
        uint32_t blocks, m, covered;   // covered = blocks * 4 * m >= rows
    };
    /// \brief rows a dequant_mm of `rows` rows computes (and its x / y must span)
    static int dq_rows(int rows);
    /// \brief staging buffer `index` of the batched runs, grown to at least `elems`
    ///        and kept (0 and 1 are also dequant_mm's own x / y staging)
    /// \note A new buffer is flushed once (its zero fill), so one that only the NPU
    ///       writes and reads never needs a sync again: no dirty host line is left
    ///       to be written back over it.
    buffer<bf16>& batch_buffer(int index, size_t elems);

    /// \brief every job's y rows = its x rows W^T, all in ONE overlay run (one
    ///        dispatch instead of one per matrix). Same Din / Dout for every job.
    /// \param y, x batch_buffer()s, rows [Din] / [Dout] (glu: [Dout / 2], y =
    ///        silu(gate) * up); x is synced to the device here and y back, up to the
    ///        last job's rows
    /// \note Every output row depends on its own input row only, so a row's result
    ///       is the same as in a dequant_mm of that matrix alone.
    void dequant_mm_batch(buffer<bf16>& y, buffer<bf16>& x, const std::vector<dq_job>& jobs, buffer<u8>& weights,
                          int Din, int Dout, bool glu = false);

    /// \brief dequant_mm_batch in two steps, so that runs can be written while
    ///        others are on the NPU
    /// \param slot 0 .. batch_slots(n) - 1; prepare_batch of one slot may run on
    ///        another thread during run_batch of another (runs themselves in turn); a
    ///        run_batch that has to run again writes its own slot again
    /// \param from the op the array will be in when the run starts (current_op(),
    ///        or after(OP_DQ) after another batch run)
    void prepare_batch(int slot, const std::vector<dq_job>& jobs, int Din, int Dout, int from, bool glu = false);
    /// \param sync which of x (to the device, before) and y (back, after) the run
    ///        syncs; the caller syncs the others itself, or the host never touches them
    enum : unsigned { SYNC_NONE = 0, SYNC_X = 1, SYNC_Y = 2, SYNC_XY = 3 };
    void run_batch(int slot, buffer<bf16>& y, buffer<bf16>& x, buffer<u8>& weights, unsigned sync = SYNC_XY);
    /// \brief at least n slots (not while any prepare / run is in flight)
    void batch_slots(int n);
    int current_op() const { return configured; }

    /// \brief batch time, summed: writing the sequences, building their kernels
    ///        (ELF), whether or not hidden behind a run, and the runs themselves
    double seq_us = 0.0, elf_us = 0.0, run_us = 0.0;
    /// \brief every op's time, summed: BO syncs, host copies in / out of the BOs, the
    ///        dequant_mm and attention runs (not the batched ones)
    double sync_us = 0.0, copy_us = 0.0, mm_us = 0.0, attn_us = 0.0;

    /// \brief can dequant_mm take this shape? (the host version takes any)
    static bool fits(int Din, int Dout) { return Din % 512 == 0 && Dout % 512 == 0; }

    /// \brief largest chunk the q / o buffers hold
    static constexpr int MAX_ROWS = 4096;
private:
    /// \brief x / y staging big enough for these element counts, kept across calls
    void _ensure_mm_buffers(size_t x_elems, size_t y_elems);

    const minicpm5_moe_desc& desc;
    npu_app_manager* mgr;
    int configured = OP_NONE;

    // attention of the prepared chunk, one app per op the array may come from
    // (the switch is part of the run's instruction sequence) and range of heads
    std::map<std::tuple<int, int, int>, npu_app> attn_runs;
    int attn_L = 0, attn_L_pad = 0, attn_pos0 = 0;
    uint32_t attn_MAX_L = 0;
    npu_app buf_owner;    // the app the buffers below were created with
    buffer<bf16> q_buf;   // [MAX_ROWS][DQ]: q rows packed, padded to 128 rows
    buffer<bf16> o_buf;   // [MAX_ROWS][DQ]

    // dequant_mm: one run per (rows computed, shape, weight offset, op the array comes
    // from). The weight buffer is a call argument, so all 28 layers share one run.
    struct dq_key {
        int L_pad, Din, Dout, from;
        size_t w_offset, channel_bytes;
        bool operator<(const dq_key& o) const {
            return std::tie(L_pad, Din, Dout, from, w_offset, channel_bytes)
                 < std::tie(o.L_pad, o.Din, o.Dout, o.from, o.w_offset, o.channel_bytes);
        }
    };
    std::map<dq_key, npu_app> dq_runs;
    /// The routed experts give every (expert, token count) its own run, so the cache
    /// can grow without bound over a long session; past this many it is dropped and
    /// rebuilt. Each entry is an npu_app (an XRT run plus its instruction buffer).
    static constexpr size_t MAX_DQ_RUNS = 2048;
    buffer<bf16> mm_x;    // [dq_rows(L)][Din] staging, grown as needed
    buffer<bf16> mm_y;    // [dq_rows(L)][Dout]
    std::vector<std::unique_ptr<buffer<bf16>>> batch_extra;   // batch_buffer(2 ..)
    // the batch runs, their sequences rewritten per call
    struct batch_slot {
        npu_app app;
        int from = OP_NONE;               // the op it was written for
        size_t x_elems = 0, y_elems = 0;  // what it reads / writes
        // what it was written from, to write it again from a full switch
        std::vector<dq_job> jobs;
        int Din = 0, Dout = 0;
        bool glu = false;
    };
    std::vector<std::unique_ptr<batch_slot>> slots;
    std::mutex prepare_mutex;   // one prepare_batch at a time
};
