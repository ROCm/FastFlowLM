// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_decode.hpp
/// \brief the matrix products of one decode token on the NPU (decode.xclbin, FLM_Xclbin/Qwen4/decode_layer): an
///        mv_backend for model::set_backend
/// \note Every product is one run of the overlay: 16 stream cores, each fed one GEMV task (a header with x, then its
///       weight units) per run. Weights are reordered into the cores' units once, at construction, into per-layer
///       buffers: Q8_0 half blocks (16 rows x 256 columns) for every dense matrix, Q4_K blocks for the routed experts
///       (reached by the hub at absolute addresses), bf16 rows for the router. The MoE run is the shared expert's
///       gate | up + router + top-8 + experts + the shared expert's down projection; an mHC mixer is one run (down,
///       then up); the host does the rest (norms, gates, attention, the delta rule, the combines).
///       By default one resident run per token instead (Q4M_DECODE_PERSIST=0: off); each product is one to four
///       phases the hub reads from a command block in DDR (kernel/hub.cc persist).
#pragma once
#include <memory>
#include <string>

#include "qwen4_moe_host.hpp"

class npu_xclbin_manager;
template <typename T>
class buffer;

namespace q4m {

class npu_decode : public mv_backend {
public:
    /// \brief register decode.xclbin, build the sequences and copy every decode weight of w into device buffers
    npu_decode(npu_xclbin_manager& mgr, const std::string& xclbin, const weights& w);
    ~npu_decode() override;
    npu_decode(const npu_decode&) = delete;
    npu_decode& operator=(const npu_decode&) = delete;

    /// \brief one run (down, silu on the cores, up); Q4M_NPU_UNFUSED=1: two runs, silu on the host
    void hc(int il, int mixer, const float* xn, float* gate) override;
    void in_proj(int il, const float* x, float* y) override;
    void out_proj(int il, const float* o, float* out) override;
    void moe(int il, const float* x, float* out) override;
    void lm_head(const float* head, float* logits) override;
    /// \brief Q4M_DECODE_PERSIST: end the token's resident run (lm_head ends it too)
    void idle() override;

    /// \brief bytes of weights in device buffers
    size_t weight_bytes() const;
    /// \brief per product kind: calls, ms per token in the run alone and in total (host side included); then reset
    void print_profile(int tokens);

    // ---- the weights in place, for the prefill overlay (qwen4_moe_prefill.cpp)
    /// \brief the dense products of a layer
    enum product { HCD_A, HCU_A, HCD_F, HCU_F, SH_GU, SH_D, O_PROJ, IN_G, IN_A, LM };
    /// \brief where a dense product's Q8_0 half-block units sit in dense_buffer(): channel c of 16 at base + c w_ch,
    ///        G groups of nb units over nc column blocks ([g][cb][b]), its K in S splits; U units of 16 stacked rows
    struct dense_units {
        size_t base = 0, w_ch = 0;
        int U = 0, S = 1, nc = 0, nb = 0, G = 0;
    };
    dense_units units(product p) const;
    /// \brief an mHC down round planned with S column splits (the verify's: fewer x bytes per channel), base 0
    dense_units hc_down_split(int S) const;
    /// \brief layer il's mixer (0 attn, 1 ffn; il == NL: the head's) down weights as hc_down_split(S) at dst
    void pack_hc_down(int S, int il, int mixer, uint8_t* dst) const;
    /// \brief a round of q (Q8_0, N x K) with nb units per group, base 0, and its weights at dst (the prefill's own
    ///        matrices); dst null: the plan only
    static dense_units pack_dense(const qmat& q, int nb, uint8_t* dst);
    /// \brief bytes of a pack_dense round
    static size_t dense_bytes(const dense_units& u);
    /// \brief layer il's dense weights (il == NL: the head mixer's, at HCD_A and HCU_A; NL + 1: lm_head's, at LM)
    buffer<uint8_t>& dense_buffer(int il);
    /// \brief layer il's routed experts: expert e's gate | up units at e expert_gate_up_bytes(), [h 2][g 8][cb 8][gate,
    ///        up]; its down units at e expert_down_bytes(), [h 2][g 16][cb 2][2 row blocks]
    buffer<uint8_t>& experts_gate_up(int il);
    buffer<uint8_t>& experts_down(int il);
    const weights& host_weights() const;
    static size_t expert_gate_up_bytes();
    static size_t expert_down_bytes();

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
