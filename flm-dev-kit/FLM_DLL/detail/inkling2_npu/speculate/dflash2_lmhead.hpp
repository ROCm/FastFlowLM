// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file dflash2_lmhead.hpp
/// \brief the target's lm_head (Q8_0, VOCAB_PAD x D) for 8 token rows in one pass over the weights: the 8-token overlay
///        of FLM_Xclbin/Inkling2/lm_head8 (native 8x8x8 mmul, bfp16ebs8; the weights are streamed once for all rows)
#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "../inkling2_host.hpp"
#include <xrt/experimental/xrt_kernel.h>
#include "../inkling2_launch.hpp"
#include "npu_utils/npu_utils.hpp"

namespace dflash2 {

class npu_lm_head8 {
public:
    npu_lm_head8(npu_xclbin_manager* npu, const std::string& xclbin, const inkling2_host::qmat& lm_head);
    /// \brief as a warm-switch guest of the verify overlay's hardware context (the xclbin of the drafter's matrix products,
    ///        `switches` = inkling2_verify.switches): no context swap, ~0.3 ms per switch pair instead of ~3.5 ms
    npu_lm_head8(npu_xclbin_manager* npu, const std::string& verify_xclbin, const std::string& switches, const inkling2_host::qmat& lm_head);
    ~npu_lm_head8();
    /// \brief raw logits (no softcap) of T <= 8 rows hn[T][D]: logits[t][0 .. VOCAB) (rows ld logits apart)
    void run(const float* hn, int T, float* logits, size_t ld);
    double seconds() const;     //!< wall seconds in run()
    double seconds_dev() const; //!< ... of them on the NPU (start to wait)
    long long runs() const;
    double weight_bytes() const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace dflash2
