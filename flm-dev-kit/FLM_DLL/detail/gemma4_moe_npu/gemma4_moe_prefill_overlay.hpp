// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_overlay.hpp
/// \brief The prefill overlay of Gemma 4 MoE: dequant_mm and the attention of both
///        layer kinds in one xclbin (FLM_Xclbin/Gemma4_26B_A4B/prefill_overlay, its
///        README has the design).
///        dequant_mm is the bfp16 one: Q4_K weights dequantized to bfp16 in the core,
///        bf16 activations, K in tiles of 256, 4 x m rows per block with m picked per
///        call (dq_rows), and an optional fused GLU (y = gelu_tanh(gate) * up) on the
///        output. The attention is one flash attention kernel as two ops: the sliding
///        layers' (dh 256, window 1024) and the global layers' (dh 512, 2 kv heads,
///        causal), so every layer's qkv -> attention -> o runs stay in this one xclbin.
/// \note An xclbin fixes its stream routes, DMA BDs and lock values at load time,
///       and the ops need different ones. So the overlay xclbin holds only what
///       they share (core programs, memory arenas), and the host writes the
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
///       GEMMA4_MOE_FAKE_FAIL_AT=<n>[,<n>...] makes the n-th run (0-based) of the
///       process report a failure, to test that path.
#pragma once
#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "gemma4_moe_npu_def.hpp"
#include "gemma4_moe_seq_writer.hpp"

class gemma4_moe_prefill_overlay {
public:
    /// \brief ops of the overlay (iron/layout.py OPS); NONE = configuration unknown
    enum op_t { OP_NONE = 0, OP_DQ = 1, OP_ATTN = 2, OP_ATTN_G = 3 };

    gemma4_moe_prefill_overlay(npu_xclbin_manager* npu, const std::string& xclbin);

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

    /// \brief y[L][..] = x[L][Din] W^T, W the Q4_K matrix at `w_offset` bytes into
    ///        `weights`, in the decode proj buffer's block order (pairs or
    ///        expert_channels, relaid blocks)
    /// \param y   [L][y_cols] bf16, row major, y_cols = Dout / 2 (glu), else w_rows
    ///            (0: Dout); rows past L are not written
    /// \param x   [L][Din] bf16, row major
    /// \param weights the layer's proj buffer, on the device
    /// \param channel_bytes 0 for a `pairs` matrix; a routed expert's channel stride
    ///        for an `expert_channels` one (gemma4_moe_cpu::q4k_matrix)
    /// \param glu_piece 0, or the fused GLU's [up | gate] interleave in rows: then
    ///        y = gelu_tanh(gate) * up, Dout / 2 columns
    /// \param w_rows 0, or the rows W really has when Dout is rounded up to the
    ///        overlay's 512 (a routed expert's down: D = 2816 rows run as 3072); the
    ///        extra outputs read earlier rows of W again and are dropped
    /// \param flags which BO syncs of an x / y in a staging buffer (in place) are not
    ///        needed (DQ_*); ignored for an x / y copied through one
    /// \note L is padded up to dq_rows(L) with zero rows, whose outputs are dropped.
    ///       fits(Din, Dout) must hold.
    void dequant_mm(bf16* y, const bf16* x, int L, buffer<u8>& weights, size_t w_offset, int Din, int Dout,
                    size_t channel_bytes = 0, int glu_piece = 0, int w_rows = 0, unsigned flags = 0);
    /// \brief dequant_mm flags, each a promise of the caller about a staging buffer:
    ///        DQ_X_CLEAN: the host wrote none of x's L rows since they were last flushed
    ///        (the NPU wrote them): no flush (the padding rows still are);
    ///        DQ_Y_CLEAN: the host wrote none of y's dq_rows(L) rows since they were last
    ///        flushed: no write-back before the run;
    ///        DQ_Y_UNREAD: the host reads none of y's rows before a later run's output sync
    ///        covers them (y only feeds another run): no invalidate after the run
    enum : unsigned { DQ_X_CLEAN = 1, DQ_Y_CLEAN = 2, DQ_Y_UNREAD = 4 };
    /// \brief dequant_mm of rows row0 .. row0 + L - 1 of the staging buffers in place (x
    ///        one of them at pitch Din, y the other at pitch Dout; no GLU / w_rows),
    ///        started: wait_dq_rows() on it before any other overlay run. A projection can
    ///        so go in parts while the host works on the rows of an earlier one.
    /// \note No BO sync of x's or y's rows: the caller flushed x's, has no dirty line over
    ///       y's, and sees the y rows it reads from the device itself. The run computes
    ///       dq_rows(L) rows from row0 (x and y must span them): x's rows from x_rows on
    ///       are zeroed and flushed here, the ones below must be finite; y's rows past
    ///       row0 + L are written too.
    flm_rt::run start_dq_rows(buffer<bf16>& y, buffer<bf16>& x, int row0, int L, int x_rows, buffer<u8>& weights,
                              size_t w_offset, int Din, int Dout);
    void wait_dq_rows(flm_rt::run& run);
    /// \brief start_dq_rows with x in the XB layout (DQ_XB_X) in any buffer: the job's
    ///        dq_rows(L) rows at byte row0 * Din * 9 / 8 of xb, all of them finite (the
    ///        caller's: no zero fill here); y at pitch Dout (glu_piece: Dout / 2, as in
    ///        dequant_mm) from row row0. No BO sync of xb or y; wait_dq_rows() on it.
    /// \param yxb (glu) y in the XB layout too (DQ_XB_Y): the x of a start_dq_xb of the same rows
    flm_rt::run start_dq_xb(buffer<bf16>& y, buffer<bf16>& xb, int row0, int L, buffer<u8>& weights,
                            size_t w_offset, int Din, int Dout, int glu_piece = 0, bool yxb = false);

    /// \brief one matrix of a batched run: rows row .. row + rows - 1 of the batch's
    ///        x / y buffers times the Q4_K matrix at w_offset (channel_bytes, glu_piece
    ///        and w_rows as in dequant_mm). The run computes dq_rows(rows) rows from
    ///        `row`: the job owns them, the ones past `rows` only have to be finite in x.
    struct dq_job {
        int row, rows;
        size_t w_offset, channel_bytes;
        int glu_piece = 0;
        int w_rows = 0;
    };
    /// \brief how a dequant_mm runs `rows` rows: blocks of 4 core rows x m rows
    struct dq_geometry {
        uint32_t blocks, m, covered;   // covered = blocks * 4 * m >= rows
    };
    /// \brief rows a dequant_mm of `rows` rows computes (and its x / y must span);
    ///        xb: in a batch run with DQ_XB_ROWS
    static int dq_rows(int rows, bool xb = false);

    // ---- XB: a batch run's x as bfp16 A tiles (bfp16ebs8, made on the host) ----------
    /// \brief prepare_batch's xb: DQ_XB_ROWS the XB geometry (m <= XB_M_MAX), DQ_XB_X x in
    ///        the XB layout (implies the geometry). A job's x rows, row .. row + covered,
    ///        are then at byte row * Din * 9 / 8 of x: [Din / 256 k slices][covered / 16
    ///        row tiles][32 k8][16 rows][exponent, 8 int8 mantissas] (xb_tile).
    ///        DQ_XB_Y (a GLU run): y leaves in the same layout (Dout / 2 wide), the
    ///        x of a DQ_XB_X run of the same jobs
    enum : unsigned { DQ_XB_ROWS = 1, DQ_XB_X = 3, DQ_XB_Y = 5 };
    static constexpr uint32_t XB_M_MAX = 128;   // the plain geometry since the XB buffers moved off y_acc
    /// \brief one row of bf16 x to bfp16ebs8, the core's own rounding bit for bit:
    ///        [Din / 8][exponent, 8 int8 mantissas], Din % 32 == 0 (AVX-512)
    static void to_bfp16(uint8_t* out, const bf16* x, int Din);
    /// \brief the XB group of 16 rows and k slice ks: rows[r] each one row's to_bfp16
    ///        output (nullptr: a zero row), into out (4608 bytes, 64-byte aligned;
    ///        streaming stores)
    static void xb_tile(uint8_t* out, const uint8_t* const rows[16], int ks);
    /// \brief rows 0 .. rows - 1 of a job's XB rows (at xb, covered rows, Din wide) back to
    ///        bf16 rows (exact: a bfp16 value is a bf16)
    static void from_xb(bf16* out, const uint8_t* xb, int covered, int Din, int rows);
    /// \brief staging buffer `index` of the batched runs, grown to at least `elems`
    ///        and kept (0 and 1 are also dequant_mm's own x / y staging)
    /// \note A new buffer is flushed once (its zero fill), so one that only the NPU
    ///       writes and reads never needs a sync again: no dirty host line is left
    ///       to be written back over it.
    buffer<bf16>& batch_buffer(int index, size_t elems);
    /// \brief dequant_mm's own staging buffer `index` (0 / 1), grown to at least
    ///        `elems`. A dequant_mm whose x and / or y is one of them (at pitch Din /
    ///        Dy, no w_rows) uses it in place instead of copying through it; x and y
    ///        must then be different ones. Growing either one invalidates its pointer.
    bf16* staging(int index, size_t elems);

    /// \brief dequant_mm of many matrices in two steps, ONE overlay run for all of
    ///        them, so that runs can be written while others are on the NPU. Same Din /
    ///        Dout for every job; y rows [Dout] (glu: [Dout / 2], y = gelu_tanh(gate) * up),
    ///        x rows [Din].
    /// \param slot 0 .. batch_slots(n) - 1; prepare_batch of one slot may run on
    ///        another thread during run_batch of another (runs themselves in turn); a
    ///        run_batch that has to run again writes its own slot again
    /// \param from the op the array will be in when the run starts (current_op(),
    ///        or after(OP_DQ) after another batch run)
    /// \note Every output row depends on its own input row only, so a row's result
    ///       is the same as in a dequant_mm of that matrix alone.
    void prepare_batch(int slot, const std::vector<dq_job>& jobs, int Din, int Dout, int from, bool glu = false,
                       unsigned xb = 0);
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
    /// \brief dequant_mm's time, summed: BO syncs, host copies in / out of the BOs,
    ///        the runs (not the batched ones)
    double sync_us = 0.0, copy_us = 0.0, mm_us = 0.0;
    /// \brief GEMMA4_MOE_NPU_TIMELINE=1: every run's span on the host clock (submit ..
    ///        its wait returned), for the prefill's NPU-idle report
    struct npu_span {
        std::chrono::steady_clock::time_point t0, t1;
        int kind, Din, Dout;   // kind: 0 dequant_mm, 1 batch, 2 attention
        int blocks = 0, rows = 0, jobs = 0;   // batch: 4 x m row blocks, rows computed, matrices
    };
    bool record_timeline = false;
    std::vector<npu_span> timeline;
    std::mutex timeline_mutex;
    void record(std::chrono::steady_clock::time_point t0, int kind, int Din, int Dout, int blocks = 0, int rows = 0,
                int jobs = 0) {
        if (!record_timeline) return;
        std::lock_guard<std::mutex> lock(timeline_mutex);
        timeline.push_back({t0, std::chrono::steady_clock::now(), kind, Din, Dout, blocks, rows, jobs});
    }

    // ---- attention: Gemma 4's sliding and global layers -----------------------------
    /// \brief one attention run: o = attention of q rows 0 .. L - 1, query row r
    ///        at kv row L_begin + r, key `pos` of query `p` kept iff p - window < pos <= p
    ///        (both in kv rows), no 1/sqrt(DH) scale (q and k are normed)
    /// \note The kernel computes attn_rows(L) = L rounded up to 128 query rows: q and o
    ///       must span them (the extra rows' outputs are dropped), and it reads kv rows up
    ///       to L_begin + attn_rows(L) + 127, which must exist (masked; finite).
    struct attn_shape {
        int L_begin = 0, L = 0;
        int q_stride = 0;    ///< q's row pitch in elements (q head h at column h * DH)
        int o_stride = 0;    ///< o's row pitch
        int kv_rows = 0;     ///< key rows per kv head in the kv buffer (a multiple of 16): K as
                             ///< bfp16 tiles of 16 keys, head-major (gemma4_moe_kv_bfp16.hpp)
        size_t v_base = 0;   ///< V's tiles from this bf16 element of the kv buffer
        int heads = 0, kv_heads = 0, DH = 0, window = 0;
        int row0 = 0;        ///< q's / o's row of query row 0 (a run over part of the rows)
    };
    /// \brief the shapes the overlay's attention ops take, window a multiple of 128:
    ///        OP_ATTN DH 256, two q heads per kv head, heads a multiple of 4;
    ///        OP_ATTN_G DH 512, an even number of q heads per kv head
    static bool attn_fits(int heads, int kv_heads, int DH, int window) {
        if (window <= 0 || window % 128 != 0 || kv_heads <= 0) return false;
        if (DH == 256) return heads == 2 * kv_heads && heads % 4 == 0;
        return DH == 512 && heads % kv_heads == 0 && (heads / kv_heads) % 2 == 0;
    }
    /// \brief the op that runs an attention of head dim DH
    static int attn_op(int DH) { return DH == 512 ? OP_ATTN_G : OP_ATTN; }
    /// \brief starts an attention run (o, q, kv flushed as far as it reads);
    ///        wait_attention() on it before any other overlay run
    flm_rt::run start_attention(buffer<bf16>& o, buffer<bf16>& q, buffer<bf16>& kv, const attn_shape& a);
    /// \brief waits on it; a run that did not complete is made again from a full switch
    void wait_attention(flm_rt::run& run, buffer<bf16>& o, buffer<bf16>& q, buffer<bf16>& kv, const attn_shape& a);
    /// \brief a device buffer of the overlay's (the attention's kv window)
    buffer<bf16> create_buffer(size_t elems) { return buf_owner.create_bo_buffer<bf16>(elems); }

    /// \brief can dequant_mm take this shape? (the host version takes any)
    static bool fits(int Din, int Dout) { return Din % 256 == 0 && Dout % 512 == 0; }
    /// \brief Dout the overlay runs a matrix of `rows` rows with
    static int padded_rows(int rows) { return (rows + 511) / 512 * 512; }

private:
    /// \brief x / y staging big enough for these element counts, kept across calls
    void _ensure_mm_buffers(size_t x_elems, size_t y_elems);

    npu_app_manager* mgr;
    int configured = OP_NONE;
    npu_app buf_owner;    // the app the buffers below were created with

    // dequant_mm: one run per (rows computed, shape, weight offset, op the array comes
    // from, first row). The weight buffer is a call argument, so all layers share one run.
    struct dq_key {
        int L_pad, Din, Dout, from;
        size_t w_offset, channel_bytes;
        int glu_piece, w_rows;
        int row0;
        unsigned xb = 0;   // gen_dq_seq's
        bool operator<(const dq_key& o) const {
            return std::tie(L_pad, Din, Dout, from, w_offset, channel_bytes, glu_piece, w_rows, row0, xb)
                 < std::tie(o.L_pad, o.Din, o.Dout, o.from, o.w_offset, o.channel_bytes, o.glu_piece, o.w_rows,
                            o.row0, o.xb);
        }
    };
    std::map<dq_key, npu_app> dq_runs;
    /// \brief the run of a key (made on its first use), of L rows from key.row0
    npu_app& _dq_app(const dq_key& key, int L);
    // the start_dq_rows run in flight: what wait_dq_rows makes again if it did not complete
    struct dq_pending {
        dq_key key;
        int L;
        buffer<bf16>* y;
        buffer<bf16>* x;
        buffer<u8>* w;
        std::chrono::steady_clock::time_point t0;
    } dq_rows_run;
    /// Past this many cached runs the cache is dropped and rebuilt. Each entry is an
    /// npu_app (an XRT run plus its instruction buffer).
    static constexpr size_t MAX_DQ_RUNS = 2048;
    // attention: one run per (shape, op the array comes from); a prompt's chunks differ
    // only in L_begin / L
    struct attn_key {
        int L_begin, q_rows, q_stride, o_stride, kv_rows, heads, kv_heads, DH, window, from;
        size_t v_base;
        int row0;
        bool operator<(const attn_key& o) const {
            return std::tie(L_begin, q_rows, q_stride, o_stride, kv_rows, heads, kv_heads, DH, window, from, v_base, row0)
                 < std::tie(o.L_begin, o.q_rows, o.q_stride, o.o_stride, o.kv_rows, o.heads, o.kv_heads, o.DH,
                            o.window, o.from, o.v_base, o.row0);
        }
    };
    std::map<attn_key, npu_app> attn_runs;
    static constexpr size_t MAX_ATTN_RUNS = 256;
    npu_app& _attn_app(const attn_shape& a, int from);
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
        unsigned xb = 0;
#if !defined(FLM_USE_HRX)
        std::unique_ptr<dq_seq_writer> words;   // its sequence and ELF text (prepare_batch)
#endif
    };
    std::vector<std::unique_ptr<batch_slot>> slots;
    std::mutex prepare_mutex;   // one prepare_batch at a time
    std::chrono::steady_clock::time_point attn_t0;   // the attention run's start (timeline)
};
