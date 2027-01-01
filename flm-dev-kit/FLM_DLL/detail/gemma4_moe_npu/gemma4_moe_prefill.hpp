// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill.hpp
/// \brief Batched prefill of Gemma 4 MoE: a chunk of prompt tokens through all layers
///        at once, writing the decode KV cache as it goes
/// \note Per layer (h = the residual stream, bf16):
///         xn = input_norm(h) -> dequant_mm(q|k|v) -> q/k norm + RoPE, v_norm
///           -> attention (sliding window or global) -> dequant_mm(o)
///         h1 = h + post_attn_norm(o)
///         dense = post_ff_norm_1(down(gelu_tanh(gate) * up)(pre_ff_norm(h1)))
///         moe   = post_ff_norm_2(sum over the top 8 experts of weight * expert(pre_ff_norm_2(h1)))
///         h = (h1 + post_ff_norm(dense + moe)) * layer_scalar
///       The K/V rows go into the decode cache after the layer's attention (a sliding
///       layer keeps a ring; see gemma4_moe_cpu::kv_source).
///
///       Every dequant_mm runs on the prefill overlay (gemma4_moe_prefill_overlay), the
///       GLUs fused into their up_gate runs, the routed experts of a layer batched into
///       a few runs (_moe_batched). GEMMA4_MOE_MM_HOST=1 puts them back on the host.
#pragma once
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "gemma4_moe_npu_def.hpp"
#include "gemma4_moe_prefill_ops.hpp"
#include "gemma4_moe_cpu_functions.hpp"
#include "gemma4_moe_prefill_overlay.hpp"
#include "gemma4_moe_prefill_attention.hpp"

/// \brief the decode buffers of one layer, which the prefill reads (weights) and
///        writes (KV cache) in place
struct gemma4_moe_layer_buffers {
    buffer<u8>* proj;
    buffer<bf16>* rms;
    buffer<bf16>* rope_rms;
    buffer<bf16>* kv_cache;
    float layer_scalar;
    const std::vector<float>* expert_scale;
};

class gemma4_moe_prefill_context {
public:
    explicit gemma4_moe_prefill_context(gemma4_moe_desc& desc) : desc(desc) {}

    /// \brief the prefill overlay the dequant_mm calls run on (nullptr: all on the host)
    void set_overlay(gemma4_moe_prefill_overlay* ovl) { overlay = ovl; }
    /// \brief the NPU attention (nullptr: on the host); used only with the overlay
    void set_attention(gemma4_moe_prefill_attention* a) { attn_npu = a; }

    /// \brief L tokens at positions pos0 .. pos0 + L - 1 through every layer
    /// \param x in: the embeddings [L][D]; out: the last layer's output [L][D]
    /// \param layers the decode buffers, one entry per layer
    /// \param MAX_L the KV cache length the caches were allocated with
    /// \param blk nullptr, or the image block of each row (-1: text), see gemma4_moe_cpu::attention
    void forward(bf16* x, int L, int pos0, std::vector<gemma4_moe_layer_buffers>& layers, uint32_t MAX_L,
                 const int* blk = nullptr);
    /// \brief at load: what the first forward() of up to L tokens would otherwise set up
    ///        itself (scratch, the host pool's threads, the overlay's staging and batch
    ///        buffers and slots), so that the first prompt runs as fast as the next ones
    /// \note Each layer's buffers also cost more on their first run on the prefill
    ///       xclbins; a short forward() at load (gemma4_moe_npu) pays that part.
    void prewarm(int L);

    // ---- where each weight is in a layer's proj buffer (gemma4_moe_desc::load_layer_weights) ----
    gemma4_moe_cpu::q4k_matrix qkv(int layer, const buffer<u8>& proj) const;      // [q | k (| v)]
    gemma4_moe_cpu::q4k_matrix o(int layer, const buffer<u8>& proj) const;        // D_PAD rows
    gemma4_moe_cpu::q4k_matrix up_gate(int layer, const buffer<u8>& proj) const;  // [up 256 | gate 256] per round
    gemma4_moe_cpu::q4k_matrix down(int layer, const buffer<u8>& proj) const;     // D_PAD rows
    gemma4_moe_cpu::q4k_matrix expert_up_gate(int layer, int expert, const buffer<u8>& proj) const;
    gemma4_moe_cpu::q4k_matrix expert_down(int layer, int expert, const buffer<u8>& proj) const;

private:
    gemma4_moe_desc& desc;
    gemma4_moe_prefill_overlay* overlay = nullptr;
    gemma4_moe_prefill_attention* attn_npu = nullptr;
    bool mm_on_npu = false;     // this forward()'s dequant_mm calls run on the overlay

    /// \brief y[L][w.N] = x[L][w.K] W^T, on the overlay when it can take it
    /// \note The overlay reads the weights straight from `buf.proj` at the view's
    ///       byte offset: the decode and prefill kernels take the same block order.
    ///       A W whose rows are not a multiple of 512 (a routed expert's down) runs
    ///       with Dout rounded up; the extra outputs are dropped.
    /// \param flags overlay_t::DQ_Y_UNREAD, if the host never reads y; the other syncs
    ///        are dropped by stage_dirty
    void _mm(bf16* y, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L, gemma4_moe_layer_buffers& buf,
             unsigned flags = 0);
    /// \brief hid[L][w.N / 2] = gelu_tanh(gate) * up of x W^T, W's up and gate rows
    ///        interleaved in pieces of `piece` rows: on the overlay the GLU is fused into
    ///        the run, on the host through `fused`
    void _mm_glu(bf16* hid, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L, int piece,
                 gemma4_moe_layer_buffers& buf, unsigned flags = 0);
    /// \brief the overlay call of _mm / _mm_glu, its x / y syncs picked by stage_dirty
    void _overlay_mm(bf16* y, const bf16* x, int L, gemma4_moe_layer_buffers& buf, const gemma4_moe_cpu::q4k_matrix& w,
                     int Dout, int Dy, int piece, int w_rows, unsigned flags);
    /// \brief lines of overlay staging buffer 0 / 1 the host wrote and nothing flushed
    ///        since: all inside its first stage_dirty[i] elements (SIZE_MAX: unknown).
    ///        A dequant_mm skips the flush of an x / the write-back of a y in a clean one.
    size_t stage_dirty[2] = {SIZE_MAX, SIZE_MAX};
    /// \brief 0 / 1 if p is in that staging buffer (offset into it in *at), else -1
    int _stage_index(const bf16* p, size_t* at = nullptr);
    /// \brief the host wrote elems elements at p (nothing if p is no staging buffer)
    void _host_wrote(const bf16* p, size_t elems);
    /// \brief a flush of staging buffer i's first elems elements
    void _flushed(int i, size_t elems) {
        if (i >= 0 && elems >= stage_dirty[i]) stage_dirty[i] = 0;
    }
    /// \brief the norms the previous block already wrote: the attention block's input
    ///        norm (into its s_xn, by _ffn), the FFN's two input norms (into its s_xn and
    ///        xn, by _attention_block)
    bool attn_input_normed = false, ffn_input_normed = false;
    /// \brief a dense projection's x in the XB layout (overlay DQ_XB_X), made by the host
    ///        norm that makes x (GEMMA4_MOE_DENSE_XB): the q|k|v's (xbq: the previous
    ///        layer's finish_row) and the dense up_gate's (xbf: _attention_block's FFN
    ///        input norm), in overlay batch buffer `index`. L rows in up to three jobs (a
    ///        projection in parts: its runs' rows); the jobs' padding rows zero.
    struct xb_input {
        int index = 0;
        int L = 0, D = 0;
        int jobs = 1, start[4] = {0, 0, 0, 0};   // job j: rows start[j] .. start[j + 1] - 1 (start[jobs] = L)
        bool ready = false;                       // made for the next run
        buffer<bf16>* b = nullptr;
        int split() const { return jobs > 1 ? start[1] : 0; }
        int job(int l) const {
            int j = 0;
            while (j + 1 < jobs && l >= start[j + 1]) j++;
            return j;
        }
    };
    xb_input xbq, xbf;
    /// \brief o's x (the attention output) as bfp16 (GEMMA4_MOE_DENSE_XB bit 4), the rows
    ///        converted so far
    xb_input xbo;
    int xbo_done = 0;
    /// \brief XB x for a projection of w (K, N) over L rows: the overlay takes it
    bool _dense_xb(const gemma4_moe_cpu::q4k_matrix& w) const;
    /// \brief the q|k|v split of `layer` the XB rows are laid out for (_attention_block's
    ///        first run's rows), 0: one job
    int _qkv_xb_split(int layer, int L) const;
    /// \brief in's layout for L rows of D (jobs from 0, split and split2 if inside), its buffer
    ///        grown; padding rows zeroed
    void _xb_begin(xb_input& in, int L, int D, int split, int split2 = 0);
    /// \brief the XB layout's jobs from 0, s1 and s2 (0: none) fit the staging rows of L
    static bool _xb_jobs_fit(int L, int s1, int s2);
    /// \brief row l (D bf16; nullptr: zero) to bfp16 into its place in in's layout
    static void _xb_row(const xb_input& in, int l, const bf16* row);
    /// \brief rows r0 .. r1 - 1 of in flushed (16-row tiles; r1 == L: through the padding)
    void _xb_sync(const xb_input& in, int r0, int r1);
    /// \brief rows r0 .. r1 - 1 of b (row pitch `pitch`, written by the NPU) seen, into in, flushed
    void _xb_from(const xb_input& in, buffer<bf16>& b, int pitch, int r0, int r1);
    /// \brief the run (started) of in's job of rows row0 .. row0 + L - 1, y into staging 1 (pitch w.N, glu: w.N / 2)
    flm_rt::run _xb_start(const xb_input& in, int row0, int L, const gemma4_moe_cpu::q4k_matrix& w,
                          gemma4_moe_layer_buffers& buf, int piece);
    /// \brief scratch for a matmul's x or y: overlay staging buffer `index` (0 / 1)
    ///        with room for dq_rows(L) rows of `row` (and the NPU attention's
    ///        attn_rows(L)) when the matmuls run on the NPU (then they need no copies),
    ///        else `host`
    /// \note Fetch it again in each block: the batched experts may grow the buffers.
    bf16* _stage(int index, std::vector<bf16>& host, size_t row, int L);
    /// \brief where a weight view starts in the layer's projection buffer
    size_t _w_offset(const gemma4_moe_cpu::q4k_matrix& w, const gemma4_moe_layer_buffers& buf) const;

    // scratch, grown to the largest chunk seen
    int capacity = 0;
    std::vector<bf16> xn, qkv_out, k_new, v_new, attn_out, proj_out, fused, hid;
    std::vector<bf16> global_kv_k, global_kv_v;  // transient BF16 scratch for global prefill attention (shared across layers)
    std::vector<float> dense_n, logits, moe_sum;
    std::vector<uint8_t> xn_xb;   // the batched experts' xn rows as bfp16 (overlay to_bfp16)
    std::vector<float> rope_cos[2], rope_sin[2];   // this forward()'s rope_table, [0] sliding, [1] global
    void _reserve(int L);

    void _attention_block(int layer, bf16* x, int L, int pos0, gemma4_moe_layer_buffers& buf, uint32_t MAX_L, const int* blk);
    /// \brief s_attn = attention of the chunk's q (s_qkv, row stride q_stride) on the
    ///        host, k_new / v_new then stored into the decode cache
    void _attention_host(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows, const int* blk,
                         int q_stride, bf16* s_attn, const bf16* s_qkv, std::chrono::steady_clock::time_point& t,
                         uint32_t MAX_L);
    /// \brief staging 0 = attention of staging 1's q on the NPU: the chunk's K / V already
    ///        in the global layer's cache, or in the sliding layer's unrolled window (row
    ///        0 = position win_begin), whose rows then go into the ring too
    /// \param rope norms and ropes q|k|v rows [r0, r1) (it calls it for every row first)
    /// \param split, qkv_rest 0, or q|k|v rows split .. L - 1 still computed by the run
    ///        *qkv_rest (_mm_in_parts): the rows before split readied while it runs
    void _attention_npu(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows, int win_begin,
                        int q_stride, const std::function<void(int, int)>& rope, uint32_t MAX_L, int split = 0,
                        flm_rt::run* qkv_rest = nullptr);
    /// \brief split if _mm_in_parts can run W at it (on the overlay, staging buffers big
    ///        enough), else 0: one run
    int _mm_split(const gemma4_moe_cpu::q4k_matrix& w, int L, int split);
    /// \brief y = x W^T, staging 1 = staging 0 W^T in place, in two runs: rows 0 .. split - 1
    ///        waited on, the rest started (returned: wait_dq_rows on it). y is not
    ///        invalidated (as DQ_Y_UNREAD).
    flm_rt::run _mm_in_parts(bf16* y, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L, int split,
                             gemma4_moe_layer_buffers& buf);
    /// \param next the next layer's buffers (nullptr: the last layer): its input norm is
    ///        written with the residual (on the overlay)
    void _ffn(int layer, bf16* x, int L, gemma4_moe_layer_buffers& buf, const gemma4_moe_layer_buffers* next);
    /// \brief moe_sum += every routed expert, a group of experts in one overlay run per
    ///        projection (the GLU fused into the up_gate run), pipelined against the
    ///        host's gather / weighted sum of the other groups
    /// \note moe_sum must be zero on entry; each token adds its experts in task order,
    ///       as the per-expert path does
    /// \param npu_free called before the first run, after the first gathers: waits for
    ///        what still runs on the NPU (the dense MLP)
    /// \param first_running called while the first run is on the NPU
    /// \param row_done row_done(l, m) for each row once its sum m (D floats) is complete
    ///        (in the last weighted sum, on the host pool; m valid during the call)
    void _moe_batched(int layer, int L, const std::vector<gemma4_moe_cpu::expert_task>& tasks,
                      gemma4_moe_layer_buffers& buf, const std::function<void()>& npu_free,
                      const std::function<void()>& first_running,
                      const std::function<void(int, const float*)>& row_done);
    /// \brief GEMMA4_MOE_NPU_TIMELINE: the NPU's busy / idle time since t0, by run
    void _timeline_report(std::chrono::steady_clock::time_point t0);
    /// \brief groups a layer's experts are split into, pipelined against each other
    ///        (GEMMA4_MOE_BATCH_GROUPS)
    int batch_groups = std::max(1, std::getenv("GEMMA4_MOE_BATCH_GROUPS") ? std::atoi(std::getenv("GEMMA4_MOE_BATCH_GROUPS")) : 2);
    /// \brief the last group's share of the rows in % (GEMMA4_MOE_BATCH_LAST, default
    ///        100 / (groups + 1), e.g. 33 of 2): its weighted sum is the one the NPU waits
    ///        for, so it is smaller than the others
    int _batch_last_pct() const {
        const char* e = std::getenv("GEMMA4_MOE_BATCH_LAST");
        const int pct = e ? std::atoi(e) : 100 / (std::max(1, batch_groups) + 1);
        return std::min(100, std::max(1, pct));
    }

    // GEMMA4_MOE_TIME_PREFILL=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_MM_O, S_ROPE_KV, S_ATTN, S_MM_DENSE, S_ROUTER, S_MM_EXPERT, S_GLU_ADD,
                   S_GATHER, S_SCATTER, S_COUNT };
    double stage_us[S_COUNT] = {};
    double attn_sliding_us = 0.0, attn_global_us = 0.0;   // of S_ATTN: start to end of the NPU runs
    long long moe_rows_real = 0, moe_rows_run = 0;          // batched experts' rows (timeline report)
    double moe_sync_us = 0.0;                              // of S_GATHER + S_SCATTER: the BO syncs
};
