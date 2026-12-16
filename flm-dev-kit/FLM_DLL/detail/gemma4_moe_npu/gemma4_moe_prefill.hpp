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
    void _mm(bf16* y, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L, gemma4_moe_layer_buffers& buf);
    /// \brief hid[L][w.N / 2] = gelu_tanh(gate) * up of x W^T, W's up and gate rows
    ///        interleaved in pieces of `piece` rows: on the overlay the GLU is fused into
    ///        the run, on the host through `fused`
    void _mm_glu(bf16* hid, const gemma4_moe_cpu::q4k_matrix& w, const bf16* x, int L, int piece,
                 gemma4_moe_layer_buffers& buf);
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
    std::vector<float> dense_n, logits, moe_sum;
    std::vector<float> rope_cos[2], rope_sin[2];   // this forward()'s rope_table, [0] sliding, [1] global
    void _reserve(int L);

    void _attention_block(int layer, bf16* x, int L, int pos0, gemma4_moe_layer_buffers& buf, uint32_t MAX_L, const int* blk);
    /// \brief s_attn = attention of the chunk's q (s_qkv, row stride q_stride) on the
    ///        host, k_new / v_new then stored into the decode cache
    void _attention_host(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows, const int* blk,
                         int q_stride, bf16* s_attn, const bf16* s_qkv, std::chrono::steady_clock::time_point& t);
    /// \brief staging 0 = attention of staging 1's q on the NPU: the chunk's K / V already
    ///        in the global layer's cache, or in the sliding layer's unrolled window (row
    ///        0 = position win_begin), whose rows then go into the ring too
    void _attention_npu(int layer, int L, int pos0, gemma4_moe_layer_buffers& buf, int rows, int win_begin,
                        int q_stride);
    void _ffn(int layer, bf16* x, int L, gemma4_moe_layer_buffers& buf);
    /// \brief moe_sum += every routed expert, a group of experts in one overlay run per
    ///        projection (the GLU fused into the up_gate run), pipelined against the
    ///        host's gather / weighted sum of the other groups
    /// \note moe_sum must be zero on entry; each token adds its experts in task order,
    ///       as the per-expert path does
    /// \param npu_free called before the first run, after the first gathers: waits for
    ///        what still runs on the NPU (the dense MLP)
    void _moe_batched(int layer, int L, const std::vector<gemma4_moe_cpu::expert_task>& tasks,
                      gemma4_moe_layer_buffers& buf, const std::function<void()>& npu_free);
    /// \brief groups a layer's experts are split into, pipelined against each other
    ///        (GEMMA4_MOE_BATCH_GROUPS)
    int batch_groups = std::max(1, std::getenv("GEMMA4_MOE_BATCH_GROUPS") ? std::atoi(std::getenv("GEMMA4_MOE_BATCH_GROUPS")) : 2);

    // GEMMA4_MOE_TIME_PREFILL=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_MM_O, S_ROPE_KV, S_ATTN, S_MM_DENSE, S_ROUTER, S_MM_EXPERT, S_GLU_ADD,
                   S_GATHER, S_SCATTER, S_COUNT };
    double stage_us[S_COUNT] = {};
    double attn_sliding_us = 0.0, attn_global_us = 0.0;   // of S_ATTN: start to end of the NPU runs
    double moe_sync_us = 0.0;                              // of S_GATHER + S_SCATTER: the BO syncs
};
