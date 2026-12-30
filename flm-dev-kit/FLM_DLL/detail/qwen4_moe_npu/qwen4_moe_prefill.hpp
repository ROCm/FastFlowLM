// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_prefill.hpp
/// \brief the matrix products of a prefill pass on the NPU (prefill overlay, FLM_Xclbin/Qwen4/prefill_overlay): an
///        mm_backend for model::set_prefill_backend
/// \note Every product is a dequant_mm (bfp16, 32 cores) of the pass's rows, reading the weights in place from
///       npu_decode's buffers: Q8_0 half-block units of the dense rounds, Q4_K units of the routed experts. Per layer:
///       mHC down, mHC up (the silu between them on the host), in_proj, out_proj, mHC down / up again, the shared
///       expert's gate | up (fused GLU) and down, the routed experts' gate | up (fused GLU) and down (one run each for
///       all experts). The router and the combines stay on the host. XRT only.
#pragma once
#include <memory>
#include <string>

#include "qwen4_moe_host.hpp"

class npu_xclbin_manager;

namespace q4m {

class npu_decode;

class npu_prefill : public mm_backend {
public:
    /// \brief register the overlay xclbin; the weights are dec's (dec must outlive this)
    npu_prefill(npu_xclbin_manager& mgr, const std::string& xclbin, npu_decode& dec);
    ~npu_prefill() override;
    npu_prefill(const npu_prefill&) = delete;
    npu_prefill& operator=(const npu_prefill&) = delete;

    /// \brief the array lost the overlay's configuration (another xclbin ran): the next run switches in full. P0: the
    ///        pass's first row (head_pass)
    void begin(int P0) override;
    void chunk_position(int P0) override;
    void end() override;
    void hc(int il, int mixer, const float* xn, int T, float* gate) override;
    u16* hc_x(int T) override;
    u8* hc_xq(int T, uint32_t& nb, uint32_t& rg) override;
    u8* hc_xt(int T) override;
    const u16* hc_bf16(int il, int mixer, int T) override;
    void in_proj(int il, const float* x, int T, float* y) override;
    const u16* in_proj_bf16(int il, const float* x, int T, size_t& ld) override;
    void out_proj(int il, const float* o, int T, float* out) override;
    bool steps() const override { return true; }
    void in_put(int s, int il, const float* x, int T) override;
    void out_put(int s, int il, const float* o, int T) override;
    void start(int s, bool out, int il, int T) override;
    void start_pair(int s, bool out, int T, int s2, bool out2, int T2, int il) override;
    void wait() override;
    const u16* in_take(int s, int il, int T, size_t& ld) override;
    void out_take(int s, int il, int T, float* out) override;
    void moe_begin(int il, const float* x, int T) override;
    bool route_npu(int il, const float* x, int T, int* top, float* topw) override;
    void moe(int il, const float* x, int T, const int* top, const float* topw, const float* sgate, float* out) override;
    bool moe_shared(int il, const float* x, int T, const float* sgate, float* out) override;
    /// \brief the attention kernel (attn_bfp16c.xclbin beside the overlay; qwen4_moe_attn_npu.hpp), on another
    ///        hw_context: the next product switches in full
    bool attn(const float* qf, const u16* kc, const u16* vc, int P0, int T, float* o, int heads) override;
    /// \brief Q4M_ATTN_PRESW (default 1): the switch to the attention's hw_context starts now (a run of one register
    ///        write), during the host's steps before attn(); attn() starts the switch back the same way
    void attn_ahead(int T) override;
    /// \brief the PLE block's key | value products as one sx run of their Q8_0 copy (made at construction; the bf16
    ///        matrices rounded per 32 columns), from Q4M_PLE_NPU_MIN tokens (default 256). Q4M_PLE_NPU=0: on the host
    bool ple_on(int T) const override;
    void ple(const float* emb, int T, float* key, float* value) override;
    bool gdn_on(int T) const override;
    bool gdn(const layer_weights& L, int P0, int T, const u16* y, size_t ld,
             float* ring, float* ssm, float* o) override;
    bool gdn_layer(int il, const layer_weights& L, int P0, int T, const float* x,
                   float* ring, float* ssm, float* out) override;

    /// \brief per product kind: runs, NPU ms and TOPS, ms with the host side; per pass of `passes`; then reset
    void print_profile(int passes);

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
