// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/muse_lm8.hpp
/// \brief muse-glimmer1.5-dflash2 verify: the Q4_K lm_head over the 8 verify rows in one pass over the
///        weights (FLM_Xclbin/MuseGlimmer/lm_head8, MODEL_TYPE=MUSE_GLIMMER_30B_Q4K), the app lm8 of the
///        verify hardware context.
///
/// The weights are the decode engine's own lm_head BO (load_lm_head with the NPU layout, the one
/// lm_head.xclbin streams), so nothing is copied. At hidden size 6656 eight tokens' x does not fit in a
/// core, so the kernel walks K in 3 passes of 9, 9 and 8 blocks: x is 3 chunks of XP bytes, each
/// [hi tiles][lo tiles][group-sum hi tiles][group-sum lo tiles] padded to 64 B, a tile =
/// [token 8][exponent byte + 8 int8]; hi = bfp(bf16(x)), lo = bfp(bf16(x - hi)).
/// y is fp32, one partial per pass, each [round][col][core][row tile 4][token 8][row 8]; the host sums
/// the 3 passes.
#pragma once

#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstddef>
#include <cstdint>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

namespace muse_verify {

#if !defined(FLM_USE_HRX)
class muse_lm8 {
public:
    static constexpr int TOK = 8;

    /// \param app     an app of the verify hardware context (its sequence becomes the lm_head pass)
    /// \param w       the decode engine's Q4_K lm_head weight BO
    /// \param d       the hidden size (6656)
    /// \param softcap final_logit_softcapping (logits = cap * tanh(z * mult / cap); 0: z * mult)
    /// \param mult    output_multiplier
    muse_lm8(npu_app app, buffer<u8>& w, int d, float softcap, float mult);

    /// \brief whether the kernel has hidden size d and the base lm_head BO holds the whole padded Q4_K head
    static bool fits(size_t weight_bytes, int d);

    /// \brief final-norm T <= 8 hidden rows (bf16, `ld` elements apart) with `norm_w` (the decode's host
    ///        norm), pack them as the kernel's x and sync it; rows past T are zero
    void pack(const bf16* h, int T, size_t ld, const bf16* norm_w);

    /// \brief the pass's run, to add to a window
    xrt::run& run() { return run_; }

    /// \brief read y back after the window
    void sync_y();
    /// \brief rows 0 .. T-1's greedy tokens over [0, vocab), by one-token decode's rule: the first maximum of
    ///        bf16(cap * tanh(bf16(z) * mult / cap)), so near-maxima tie as they do there
    void argmax(int T, int vocab, int* out);
    /// \brief row t's logits over [0, vocab), soft-capped
    void logits(int t, int vocab, float* out);

private:
    npu_app app_;
    int d_;
    float softcap_, mult_;
    buffer<float> y_;
    buffer<u8> xb_;
    xrt::run run_;
};
#else
class muse_lm8 {
public:
    static bool fits(size_t, int) { return false; }
};
#endif

} // namespace muse_verify
