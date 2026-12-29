// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_prefill.hpp
/// \brief Batched prefill of MiniCPM5-15B-A2.5B: a chunk of prompt tokens through all
///        28 layers at once, writing the decode KV cache as it goes
/// \note Per layer:
///         x -> rms_norm -> dequant_mm(k|v|q|gate) -> rope -> store_kv
///           -> attention -> * sigmoid(gate) -> dequant_mm(o) -> +x
///           -> rms_norm -> layer 0: experts 0..15 on every token, weight 1 (its
///                                   8192-wide MLP, stored as 16 experts of 512)
///                          MoE:     router_logits -> route
///                                   shared expert (512 wide), every token
///                                   per used expert: its tokens only, same three steps,
///                                   times the routing weight, summed in fp32 -> +x
///       The heavy steps are dequant_mm and attention (minicpm5_moe_prefill_ops.hpp); the
///       switches below say where each runs. The NPU versions run on the prefill
///       overlay (minicpm5_moe_prefill_overlay.hpp), reading the same decode weight
///       buffers and KV cache.
///
///       The other prefill, PREFILL_WITH_MV (Makefile PREFILL_WITH_MV=1), feeds the
///       prompt through the decode overlays one token at a time instead.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include "minicpm5_moe_model_def.hpp"
#include "minicpm5_moe_prefill_ops.hpp"
#include "minicpm5_moe_cpu_functions.hpp"
#include "minicpm5_moe_prefill_overlay.hpp"
#include "minicpm5_moe_gpu_attention.hpp"

// Where the two heavy prefill stages run (1 = the prefill overlay, 0 = the host).
// A chunk is zero-padded to a whole number of rounds: 128 rows for the attention,
// 256 for dequant_mm. At run time MINICPM5_MOE_ATTN_HOST=1 / MINICPM5_MOE_MM_HOST=1 put either
// back on the host (for comparisons), and MINICPM5_MOE_MM_NPU_MIN (1024) is the shortest
// chunk whose routed experts are worth the overlay rather than the host.
//
// MINICPM5_MOE_GPU_HEADS lets the Radeon GPU compute some of the 32 attention heads while
// the NPU computes the others (minicpm5_moe_gpu_attention.hpp): 4, 8 .. 28 heads, or `auto`
// to measure at load how many are fastest. Unset or 0: none, the GPU is not touched. The
// NPU computes short chunks alone, with a fixed number too (GPU_MIN_PAIRS). If
// the GPU cannot be used or fails, one line in the log says so and the NPU computes all heads.
//
// With `auto`, two chunks go through the layers together (forward_pair()) if the GPU is fast enough
// for the largest share. MINICPM5_MOE_DUAL_CHUNK=0 turns that off, 1 turns it on for any share. It
// takes a prefill() of more than one chunk, so MiniCPM5::insert() then asks for 8192 tokens at a
// time. A cancelled request is noticed only after that many: the next one waits up to twice as long.
#ifndef MINICPM5_MOE_MM_ON_NPU
#define MINICPM5_MOE_MM_ON_NPU 1
#endif
#ifndef MINICPM5_MOE_ATTN_ON_NPU
#define MINICPM5_MOE_ATTN_ON_NPU 1
#endif

/// \brief the decode buffers of one layer, which the prefill reads (weights) and
///        writes (KV cache) in place
struct minicpm5_moe_layer_buffers {
    buffer<u8>* proj;
    buffer<bf16>* rms;
    buffer<bf16>* rope_rms;
    buffer<bf16>* kv_cache;
    const std::vector<float>* router_bias;   // MoE layers only
};

class minicpm5_moe_prefill_context {
public:
    explicit minicpm5_moe_prefill_context(minicpm5_moe_desc& desc) : desc(desc) {}

    /// \brief the prefill overlay the NPU stages run on (nullptr: all on the host)
    void set_overlay(minicpm5_moe_prefill_overlay* ovl) { overlay = ovl; }

    /// \brief L tokens at positions pos0 .. pos0 + L - 1 through every layer
    /// \param x in: the embeddings [L][D]; out: the last layer's output [L][D]
    /// \param layers the decode buffers, one entry per layer
    /// \param MAX_L the KV cache length the caches were allocated with
    void forward(bf16* x, int L, int pos0, std::vector<minicpm5_moe_layer_buffers>& layers, uint32_t MAX_L);

    /// \brief can forward_pair() take chunks of LA and LB tokens, the first at pos0?
    bool pairs(int LA, int LB, int pos0) const;
    /// \brief forward() of two consecutive chunks, A at pos0 and B right behind it: the GPU computes
    ///        all heads of one chunk's attention while the NPU and the host run the other's MLP
    /// \note  Per layer l, on this thread:
    ///          B: k|v|q|gate, K/V rows of layer l   (A's attention of layer l is done)
    ///          A: router of layer l;     B: start the GPU
    ///          A: experts of layer l;    B: wait for the GPU, gate, o
    ///          A: k|v|q|gate, K/V rows of layer l + 1
    ///          B: router of layer l;     A: start the GPU
    ///          B: experts of layer l;    A: wait for the GPU, gate, o
    ///        B's rows are written only after A's attention of that layer: the NPU, which computes
    ///        it if the GPU fails, does not mask the rows of a round past A's last one.
    ///        One set of scratch is enough: start() copies q, K and V, and the MLP leaves kvq_out alone.
    void forward_pair(bf16* xA, int LA, bf16* xB, int LB, int pos0, std::vector<minicpm5_moe_layer_buffers>& layers,
                      uint32_t MAX_L);

    /// \brief at load: what the first forward() of up to L tokens would otherwise
    ///        set up itself (scratch, the host pool's threads, the batch runs and
    ///        buffers), ~0.2 s of a cold 2K prefill. The batch buffers are sized for an
    ///        even routing; a skewed one grows them on the way, as without this.
    void prewarm(int L);

    /// \brief at load, after prewarm(): MINICPM5_MOE_GPU_HEADS. `auto` times attention runs
    ///        with 0, 4, 8 .. heads on the GPU, both devices at work, and keeps the fastest;
    ///        the share then stays the same, so that a prompt gives the same answer again. It
    ///        goes to 0 for good if the GPU fails, or holds a prompt up instead of helping.
    /// \param kv_cache a layer's cache (only read), of MAX_L rows
    void setup_gpu(buffer<bf16>& kv_cache, uint32_t MAX_L);

    // ---- where each weight is in a layer's proj buffer (see minicpm5_moe_model_def.cpp) ----
    // (every block is in the int8-mmul order; both layer kinds share the offsets
    // up to the routed region's size, so the views take the layer)
    minicpm5_moe_cpu::q4k_matrix kvqg(int layer, const buffer<u8>& proj) const;      // k | v | q | gate
    minicpm5_moe_cpu::q4k_matrix o(int layer, const buffer<u8>& proj) const;
    minicpm5_moe_cpu::q4k_matrix up_gate(int layer, const buffer<u8>& proj) const;   // shared expert
    minicpm5_moe_cpu::q4k_matrix down(int layer, const buffer<u8>& proj) const;      // shared expert
    minicpm5_moe_cpu::q4k_matrix expert_up_gate(int layer, int expert, const buffer<u8>& proj) const;
    minicpm5_moe_cpu::q4k_matrix expert_down(int layer, int expert, const buffer<u8>& proj) const;

    /// \brief MC5_CHECK_LAYOUT=1: every block the views above point at, compared byte
    ///        for byte (relayout undone) with the tensors in model.q4nx
    /// \return the number of blocks that differ (0 = the views are right)
    size_t check_layout(int layer, Q4NX& q4nx, const buffer<u8>& proj) const;

private:
    minicpm5_moe_desc& desc;
    minicpm5_moe_prefill_overlay* overlay = nullptr;
    bool attn_on_npu = false;   // this forward()'s attention runs on the overlay
    bool mm_on_npu = false;     // ... and so do its dequant_mm calls
    bool experts_on_npu = false;// ... including the routed experts (long chunks only)

    /// \brief y[L][w.N] = x[L][w.K] W^T, on the overlay when it can take it
    /// \note The overlay reads the weights straight from `buf.proj` at the view's
    ///       byte offset: the decode and prefill kernels take the same block order.
    void _mm(bf16* y, const minicpm5_moe_cpu::q4k_matrix& w, const bf16* x, int L, minicpm5_moe_layer_buffers& buf);

    /// \brief where a weight view starts in the layer's projection buffer
    size_t _w_offset(const minicpm5_moe_cpu::q4k_matrix& w, const minicpm5_moe_layer_buffers& buf) const;

    // the GPU's share of the attention: the last gpu_heads heads (0: the NPU computes all)
    std::unique_ptr<minicpm5_moe_gpu_attention> gpu;
    int gpu_heads = 0;
    bool dual_chunk = false;     // two chunks at a time; setup_gpu() decides
    bool gpu_measured = false;   // `auto` chose the share: it goes again if a prompt shows that it does not help
    double npu_us_per_pair = 0.0;   // with `auto`: a layer's attention on the NPU alone, per (q row, key) pair
    /// (q row, key) pairs of the shortest attention that is shared, about 1,450 tokens at the start of a
    /// context. From here on no CU count measured was slower with the GPU than without it.
    static constexpr int64_t GPU_MIN_PAIRS = 2 << 20;
    /// waiting for the GPU in one chunk, beyond the time the NPU would need for its heads, before `auto` gives up on it
    static constexpr double GPU_PATIENCE_US = 0.5e6;
    int _gpu_share(int L, int pos0) const { return (int64_t)L * (pos0 + L) >= GPU_MIN_PAIRS ? gpu_heads : 0; }
    /// \brief the overlay's attention, with the GPU's heads computed at the same time
    void _npu_attention(bf16* out, const bf16* q, int q_stride, const minicpm5_moe_cpu::kv_cache_view& kv,
                        buffer<bf16>& kv_cache, int L, int pos0);
    void _choose_gpu_heads(int fixed, buffer<bf16>& kv_cache, uint32_t MAX_L);
    /// \brief no more GPU in this engine: the NPU computes all heads from now on
    void _gpu_off(const std::string& why);
    minicpm5_moe_cpu::kv_cache_view _kv_view(buffer<bf16>& kv_cache, uint32_t MAX_L) const;

    // scratch, grown to the largest chunk seen
    int capacity = 0;
    std::vector<bf16> xn, kvq_out, attn_out, proj_out, fused, hid;
    std::vector<float> logits, moe_sum;
    minicpm5_moe_cpu::rope_table rope;   // this chunk's positions, every layer
    minicpm5_moe_cpu::rope_table rope_b; // forward_pair(): the second chunk's
    void _reserve(int L);
    /// \brief what every forward starts with: scratch, times to 0, where the stages run
    void _begin_forward(int L);
    /// \brief MC5_TIME_HOST: the times of a forward that took `total` us
    void _print_times(int L, int pos0, double total, int gpu_share) const;

    void _attention_block(int layer, bf16* x, int L, int pos0, minicpm5_moe_layer_buffers& buf, uint32_t MAX_L);
    /// \brief the attention block up to the attention: q and the gate into kvq_out, K and V into the cache
    void _attention_in(int layer, const bf16* x, int L, int pos0, const minicpm5_moe_cpu::rope_table& table,
                       minicpm5_moe_layer_buffers& buf, uint32_t MAX_L);
    /// \brief ... and from attn_out on: gate, o, residual
    void _attention_out(int layer, bf16* x, int L, minicpm5_moe_layer_buffers& buf);
    /// \brief the MLP of either layer kind, first half: norm (into xn) and router (layer 0: fixed experts)
    std::vector<minicpm5_moe_cpu::expert_task> _route(int layer, const bf16* x, int L, const minicpm5_moe_layer_buffers& buf);
    /// \brief ... second half: the shared expert (not in layer 0) and the routed ones, on the rows in xn
    void _experts(int layer, bf16* x, int L, const std::vector<minicpm5_moe_cpu::expert_task>& tasks, minicpm5_moe_layer_buffers& buf);
    /// \brief moe_sum += the shared expert (MoE layers; it starts the sum) and every
    ///        routed expert, all of a group of experts in one overlay run per
    ///        projection (the GLU fused into the up_gate run). With
    ///        MINICPM5_MOE_HOST_GLU=1 bit for bit the per-expert path's result
    /// \note moe_sum must be zero for a dense layer (it has no shared expert)
    void _moe_batched(int layer, int L, const std::vector<minicpm5_moe_cpu::expert_task>& tasks, bool dense,
                      minicpm5_moe_layer_buffers& buf);
    /// \brief groups a layer's experts are split into, pipelined against each other
    ///        (MC5_BATCH_GROUPS). 2K warm: 2 groups 1.50 s, 3: 1.50, 4: 1.49 (more
    ///        groups hide more of the gather / scatter but add dispatches, and short
    ///        chunks get small groups)
    int batch_groups = std::max(1, std::getenv("MC5_BATCH_GROUPS") ? std::atoi(std::getenv("MC5_BATCH_GROUPS")) : 2);

    // MC5_TIME_HOST=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_ROPE_KV, S_ATTN, S_MM_MLP, S_ROUTER, S_MM_EXPERT, S_GLU_ADD, S_SYNC,
                   S_GATHER, S_SCATTER, S_COUNT };
    double stage_us[S_COUNT] = {};
};
