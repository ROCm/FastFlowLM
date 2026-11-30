// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_lmh8.hpp
/// \brief the target's lm_head (Q8_0, VOCAB_PAD x D) for the verifier's 8 rows in one pass over the weights: the overlay of
///        FLM_Xclbin/Inkling2/lm_head8 (native 8x8x8 mmul, bfp16ebs8; the weights stream once for all rows), a warm-switch
///        guest of the verify overlay's hardware context (inkling2_verify.switches: cold_dec, dec_then_lmh, lmh_then_dec)
#pragma once
#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstdint>
#include <memory>
#include <string>

#include "inkling2_host.hpp"
#include "npu_utils/npu_utils.hpp"

#if !defined(FLM_USE_HRX)
class inkling2_lmh8 {
public:
    inkling2_lmh8(npu_xclbin_manager* npu, const std::string& verify_xclbin, const std::string& switches, const inkling2_host::qmat& lm_head);
    ~inkling2_lmh8();
    /// \brief start the window for T <= 8 final-normed rows (bf16, D each, `ld` elements apart): x hi / lo tiles, the window's
    ///        runlist; does not wait
    void start(const uint16_t* x, int T, size_t ld);
    /// \brief wait for the window; logits[t][0 .. VOCAB) = softcap(lm_head . x_t) for the T rows (rows `ld` floats apart)
    void finish(float* logits, size_t ld);
    double t_x = 0, t_dev = 0, t_dec = 0;   //!< host seconds: x tiles; start to the window's end; y decode
    long long n = 0;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};
#else
class inkling2_lmh8 {};
#endif
