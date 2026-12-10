// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_verify.hpp
/// \brief the matrix products of a pass of up to 8 tokens (a speculative block's verify) on the NPU (verify.xclbin,
///        FLM_Xclbin/Qwen4/verify_layer): an mm_backend for model::set_verify_backend
/// \note The overlay's 16 stream cores take the decode's weights in place (npu_decode's buffers) and multiply them by
///       the 8 tokens' x at once: OP_PROJ8 for the dense products (the decode's rounds), OP_EXPERT8 for the routed
///       experts (one expert per column, its two halves on the column's two cores). One resident run per pass, as the
///       decode's persist: every product is one or more phases the hub reads from a command block in DDR; the host
///       does the glue between them (the mixers' and the shared expert's silu, the router, the combine).
#pragma once
#include <memory>
#include <string>

#include "qwen4_moe_host.hpp"

class npu_xclbin_manager;

namespace q4m {

class npu_decode;

class npu_verify8 : public mm_backend {
public:
    static constexpr int MAX_T = 8;
    /// \brief register verify.xclbin, build its runs on dec's weight buffers and capture their device addresses
    npu_verify8(npu_xclbin_manager& mgr, const std::string& xclbin, npu_decode& dec, const weights& w);
    ~npu_verify8() override;
    npu_verify8(const npu_verify8&) = delete;
    npu_verify8& operator=(const npu_verify8&) = delete;

    void hc(int il, int mixer, const float* xn, int T, float* gate) override;
    bool hc_begin(int il, int mixer, int T, hc_xmap& xm) override;
    void hc_run(int il, int mixer, int T, hc_ymap& ym) override;
    void in_proj(int il, const float* x, int T, float* y) override;
    void out_proj(int il, const float* o, int T, float* out) override;
    void moe(int il, const float* x, int T, const int* top, const float* topw, const float* sgate, float* out) override;
    void moe_begin(int il, const float* x, int T) override;
    bool lm_begin(const float* head, int T, std::vector<std::pair<int, int>>& host_rows) override;
    void lm_end(int T, float* logits) override;
    bool proj_begin(bool out, int il, const float* x, int T, std::vector<std::pair<int, int>>& host_rows) override;
    void proj_end(bool out, int il, int T, float* y) override;
    /// \brief end the resident run (before any other run on the NPU: a decode token, a prefill pass)
    void idle() override;

    /// \brief per product kind: phases, ms per pass in the phases and in total (host side included); then reset
    void print_profile(int passes);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
