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
///       then up); the host does the rest (norms, gates, attention, the delta rule, the combines). XRT only.
#pragma once
#include <memory>
#include <string>

#include "qwen4_moe_host.hpp"

class npu_xclbin_manager;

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

    /// \brief bytes of weights in device buffers
    size_t weight_bytes() const;
    /// \brief per product kind: calls, ms per token in the run alone and in total (host side included); then reset
    void print_profile(int tokens);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
