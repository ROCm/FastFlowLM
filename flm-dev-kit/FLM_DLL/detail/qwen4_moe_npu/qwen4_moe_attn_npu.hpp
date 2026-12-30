// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_attn_npu.hpp
/// \brief a prefill pass's dense attention on the NPU: the chunked bfp16 causal attention kernel
///        (FLM_Xclbin/Qwen3_5/gated_attention_prefill_chunked, attn_bfp16c.xclbin; dh 256, scale 1/16, 4 q heads per
///        run of the array, 256 query rows per round), 16 q heads over 2 kv heads. The gate stays on the host.
///        Q4M_NPU_ATTN=0: the host's attention
#pragma once
#include <functional>
#include <memory>
#include <string>

#include "qwen4_moe_host.hpp"

class npu_app_manager;
class npu_xclbin_manager;

namespace q4m {

struct pf_launch;

class npu_attn {
public:
    /// \brief register xclbin (throws when it cannot)
    npu_attn(npu_xclbin_manager& mgr, const std::string& xclbin);
    /// \brief switch mode: run inside prefill_overlay's hardware context via launchlib control-packet switches
    npu_attn(pf_launch* ll, npu_app_manager* ovl_am);
    ~npu_attn();
    npu_attn(const npu_attn&) = delete;
    npu_attn& operator=(const npu_attn&) = delete;

    /// \brief o[t][QD] (t < T) = gate * softmax(q k^T / 16) v over keys 0 .. P0 + t of the bf16 caches kc, vc
    ///        ([P0 + T][KVD]); qf: [T][2 QD] (q normed and rotated | gate). false: not run (o untouched)
    ///        heads: stop at this head (a multiple of 4); only those output columns are written.
    ///        done (if set): called once the device's run completed, before the host reads its output
    bool run(const float* qf, const u16* kc, const u16* vc, int P0, int T, float* o, int heads,
             const std::function<void()>& done = {}, bool cold = true);
    /// \brief start a run of one register write (the next run rewrites it): the hw_context switch happens meanwhile;
    ///        run() waits for it
    void pre_switch();

    /// \brief env Q4M_NPU_ATTN (default on)
    static bool on();

    struct Impl;
private:
    std::unique_ptr<Impl> p_;
};

}  // namespace q4m
