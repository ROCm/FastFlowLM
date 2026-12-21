// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_prefill.hpp
/// \brief Batched prefill of Flint 1.1 (40B-A2.5B): a chunk of prompt tokens through
///        all 49 layers at once, writing the decode KV cache as it goes
/// \note Per layer:
///         x -> rms_norm -> dequant_mm(k|v|q) -> q/k norms -> rope (RoPE layers)
///           -> store_kv -> attention (sinks; full or a 513-token window)
///           -> dequant_mm(o) -> +x
///           -> rms_norm -> dense (layers 0, 1): up|gate -> silu glu -> down -> +x
///                          MoE:   router_logits -> route
///                                 shared expert (1024 wide, as two 512 halves), every token
///                                 per used expert: its tokens only, same three steps,
///                                 times the routing weight, summed in fp32 -> +x
///       The heavy steps are dequant_mm and attention (flint_prefill_ops.hpp); the
///       switches below say where each runs. The NPU versions run on the prefill
///       overlay (flint_prefill_overlay.hpp), reading the same weight buffers (a
///       dense layer's relaid copy) and the decode KV cache.
///
///       The other prefill, PREFILL_WITH_MV (Makefile PREFILL_WITH_MV=1), feeds the
///       prompt through the decode overlays one token at a time instead.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>
#include "flint_model_def.hpp"
#include "flint_prefill_ops.hpp"
#include "flint_cpu_functions.hpp"
#include "flint_prefill_overlay.hpp"

// Where the two heavy prefill stages run (1 = the prefill overlay, 0 = the host).
// A chunk is zero-padded to a whole number of rounds: 128 rows for the attention,
// 256 for dequant_mm. At run time FLINT_ATTN_HOST=1 / FLINT_MM_HOST=1 put either
// back on the host (for comparisons), and FLINT_MM_NPU_MIN is the shortest chunk
// whose experts go to the overlay rather than the host.
#ifndef FLINT_MM_ON_NPU
#define FLINT_MM_ON_NPU 1
#endif
#ifndef FLINT_ATTN_ON_NPU
#define FLINT_ATTN_ON_NPU 1
#endif

/// \brief the decode buffers of one layer, which the prefill reads (weights) and
///        writes (KV cache) in place
struct flint_layer_buffers {
    buffer<u8>* proj;                  // int8-mmul block order (a dense layer's relaid copy)
    buffer<bf16>* rms;
    buffer<bf16>* rope_rms;
    buffer<bf16>* kv_cache;
    const std::vector<float>* sinks;   // fp32, one per q head
};

class flint_prefill_context {
public:
    explicit flint_prefill_context(flint_desc& desc) : desc(desc) {}

    /// \brief the prefill overlay the NPU stages run on (nullptr: all on the host)
    void set_overlay(flint_prefill_overlay* ovl) { overlay = ovl; }

    /// \brief L tokens at positions pos0 .. pos0 + L - 1 through every layer
    /// \param x in: the embeddings [L][D]; out: the last layer's output [L][D]
    /// \param layers the decode buffers, one entry per layer
    /// \param MAX_L the KV cache length the caches were allocated with
    void forward(bf16* x, int L, int pos0, std::vector<flint_layer_buffers>& layers, uint32_t MAX_L);

    /// \brief at load: what the first forward() of up to L tokens would otherwise
    ///        set up itself (scratch, the host pool's threads, the batch runs and
    ///        buffers). The batch buffers are sized for an even routing; a skewed one
    ///        grows them on the way, as without this.
    void prewarm(int L);

    // ---- where each weight is in a layer's proj buffer (see flint_model_def.cpp) ----
    // (every block in the int8-mmul order)
    flint_cpu::q4k_matrix kvq(int layer, const buffer<u8>& proj) const;              // k | v | q
    flint_cpu::q4k_matrix o(int layer, const buffer<u8>& proj) const;
    flint_cpu::q4k_matrix dense_up_gate(int layer, const buffer<u8>& proj) const;    // [up 256 | gate 256] ...
    flint_cpu::q4k_matrix dense_down(int layer, const buffer<u8>& proj) const;
    /// \brief half h of the shared expert: hidden channels h * 512 .., the shape of a
    ///        routed expert, so both share the batched runs
    flint_cpu::q4k_matrix shared_up_gate(int layer, int half, const buffer<u8>& proj) const;
    flint_cpu::q4k_matrix shared_down(int layer, int half, const buffer<u8>& proj) const;
    /// \brief routed expert e: its two slots 2e, 2e + 1 (hidden 0 .. 255, 256 .. 511)
    flint_cpu::q4k_matrix expert_up_gate(int layer, int expert, const buffer<u8>& proj) const;
    flint_cpu::q4k_matrix expert_down(int layer, int expert, const buffer<u8>& proj) const;

    /// \brief FLINT_CHECK_LAYOUT=1: every block the views above point at, compared byte
    ///        for byte (relayout undone) with the tensors in model.q4nx
    /// \return the number of blocks that differ (0 = the views are right)
    size_t check_layout(int layer, Q4NX& q4nx, const buffer<u8>& proj) const;

private:
    flint_desc& desc;
    flint_prefill_overlay* overlay = nullptr;
    bool attn_on_npu = false;   // this forward()'s attention runs on the overlay
    bool mm_on_npu = false;     // ... and so do its dequant_mm calls
    bool experts_on_npu = false;// ... including the experts (FLINT_MM_NPU_MIN)

    /// \brief y[L][w.N] = x[L][w.K] W^T, on the overlay when it can take it
    /// \param ybo, xbo the device buffers y and x point into, when they are the
    ///        overlay's own: the run then binds them and no staging copy happens
    void _mm(bf16* y, const flint_cpu::q4k_matrix& w, const bf16* x, int L, flint_layer_buffers& buf,
             buffer<bf16>* ybo = nullptr, buffer<bf16>* xbo = nullptr, int ybit = 0, int xbit = 0,
             bool x_on_device = false);
    /// \brief hid[L][w.N / 2] = silu(gate) * up of x W^T, W [up | gate] in pieces of
    ///        `piece` rows: fused into the overlay run, or _mm + silu_glu
    void _mm_glu(bf16* hid, const flint_cpu::q4k_matrix& w, const bf16* x, int L, int piece, flint_layer_buffers& buf);

    /// \brief where a weight view is in the layer's projection buffer, for the overlay
    flint_prefill_overlay::dq_weight _w(const flint_cpu::q4k_matrix& w, const flint_layer_buffers& buf) const;

    // scratch, grown to the largest chunk seen
    int capacity = 0;
    std::vector<bf16> xn, kvq_out, attn_out, proj_out, fused, hid;
    std::vector<float> logits, moe_sum;
    // The four the overlay reads or writes directly also live in device buffers when
    // it is on, so a projection run binds them instead of staging through mm_x/mm_y.
    // Null on the host path; xn_p() and friends pick whichever is live.
    buffer<bf16>*xn_b = nullptr, *kvq_b = nullptr, *attn_b = nullptr, *proj_b = nullptr;
    bf16* xn_p() { return xn_b ? xn_b->data() : xn.data(); }
    bf16* kvq_p() { return kvq_b ? kvq_b->data() : kvq_out.data(); }
    bf16* attn_p() { return attn_b ? attn_b->data() : attn_out.data(); }
    bf16* proj_p() { return proj_b ? proj_b->data() : proj_out.data(); }
    flint_cpu::rope_table rope;   // this chunk's positions, every RoPE layer
    void _reserve(int L);

    void _attention_block(int layer, bf16* x, int L, int pos0, flint_layer_buffers& buf, uint32_t MAX_L);
    /// \brief the SwiGLU MLP of a dense layer
    void _mlp(int layer, bf16* x, int L, flint_layer_buffers& buf);
    /// \brief the MoE of a MoE layer
    void _moe(int layer, bf16* x, int L, flint_layer_buffers& buf);
    /// \brief moe_sum = the shared expert's two halves (every token) + every routed
    ///        expert, all of a group of matrices in one overlay run per projection
    ///        (the GLU fused into the up_gate run). With FLINT_HOST_GLU=1 bit for bit
    ///        the per-expert path's result
    void _moe_batched(int layer, int L, const std::vector<flint_cpu::expert_task>& tasks, flint_layer_buffers& buf);
    /// \brief groups a layer's experts are split into, pipelined against each other
    ///        (FLINT_BATCH_GROUPS): more groups hide more of the gather / scatter but
    ///        add dispatches, and short chunks get small groups.
    ///        Default 4. NOTE: G=1 currently measures FASTER (TTFT -3.6%/-4.7% at
    ///        970/1938 tok, npu_busy -13%) because each extra dispatch costs ~2.8 ms
    ///        of pure device overhead, which outweighs the gather/scatter it hides --
    ///        see perf_prof/FLINT_PREFILL_IDLE_ATTRIBUTION.md. We deliberately keep 4:
    ///        that per-dispatch tax is the thing being fixed in source HRX, and the
    ///        grouping is the structure that pays off once it is. Set
    ///        FLINT_BATCH_GROUPS=1 for the current fastest config.
    int batch_groups = std::max(1, std::getenv("FLINT_BATCH_GROUPS") ? std::atoi(std::getenv("FLINT_BATCH_GROUPS")) : 4);

    // FLINT_TIME_HOST=1: time per stage, summed over a forward() and printed at its end
    enum stage_t { S_NORM, S_MM_ATTN, S_ROPE_KV, S_ATTN, S_MM_MLP, S_ROUTER, S_MM_EXPERT, S_GLU_ADD, S_SYNC,
                   S_GATHER, S_SCATTER, S_COUNT };
    double stage_us[S_COUNT] = {};
    // Per-stage device-busy wall (us) that OVERLAPPED each stage, sampled from the
    // shared npu_busy accumulator (hrx::ph_accum().busy_now()) at each lap. The
    // stage's reclaimable npu_idle is stage_us[s] - stage_busy_us[s]. Only sampled
    // under FLINT_TIME_HOST (busy_now() takes a lock); `bt_` is the last sample.
    double stage_busy_us[S_COUNT] = {};
    double bt_ = 0.0;
    // Per-stage summed prefill_pool() part time (us): stage_part_us[s] / (stage_us[s]
    // * threads) is the fraction of the machine the stage kept busy. Tells a
    // core-saturated stage (overlap it; it will not get much cheaper) apart from a
    // width-bound one. Only filled under FLINT_POOL_STATS / FLINT_TRACE; `pt_` is
    // the last sample.
    bool sync_stats_once = true;   // FLINT_SYNC_STATS: report the batch buffers once
    double stage_part_us[S_COUNT] = {};
    long long pt_ = 0;
    /// \brief close the current stage: add host wall since `t` to stage_us[s] and the
    ///        device-busy that overlapped it to stage_busy_us[s]; advance `t`.
    void lap(int s, std::chrono::steady_clock::time_point& t);
    /// \brief a stage's name, for the FLINT_TIME_HOST report and the FLINT_TRACE timeline
    static const char* stage_name(int s);
};
