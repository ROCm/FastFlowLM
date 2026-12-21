// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/lm8.hpp
/// \brief qwen3.5-dflash2 verify: the Q4_K lm_head over the 8 verify rows in one
///        pass over the weights (FLM_Xclbin/Qwen3_5/lm_head8, MODEL_TYPE=QWEN3_5_4B_Q4K / QWEN3_5_9B_Q4K),
///        an app of the verify hardware context.
///
/// The weights are the decode engine's own lm_head BO (lm_head_q4k.hpp reorders
/// the tied lm_head into exactly the layout this kernel streams), so nothing is
/// copied. x = [hi tiles][lo tiles][group-sum hi tiles][group-sum lo tiles], a
/// tile = [token 8][exponent byte + 8 int8]; hi = bfp(bf16(x)), lo = bfp(bf16(x - hi)). At hidden size 4096 x is
/// two 64 B-padded halves, [hi tiles][group-sum hi tiles] then [lo tiles][group-sum lo tiles].
/// y is bf16 [round][col][core][row tile 4][token 8][row 8].
#pragma once

#include <array>   // before npu_utils.hpp, which uses std::array
#include <cstddef>
#include <cstdint>

#include "buffer.hpp"
#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

namespace q35v {

#if !defined(FLM_USE_HRX)
class lm8 {
public:
    static constexpr int TOK = 8;

    /// \param app an app of the verify hardware context (its sequence becomes the lm_head pass)
    /// \param w   the decode engine's Q4_K lm_head weight BO
    /// \param d   the hidden size (2560 or 4096)
    lm8(npu_app app, buffer<u8>& w, int d);

    /// \brief whether the kernel has hidden size d and the base lm_head BO holds the whole padded Q4_K head it streams
    static bool fits(size_t weight_bytes, int d);

    /// \brief final-norm T <= 8 hidden rows (bf16, `ld` elements apart) with `norm_w`,
    ///        pack them as the kernel's x and sync it; rows past T are zero
    void pack(const bf16* h, int T, size_t ld, const bf16* norm_w);

    /// \brief the pass's run, to add to a window
    xrt::run& run() { return run_; }

    /// \brief read y back after the window
    void sync_y();
    /// \brief rows 0 .. T-1's first maxima over [0, vocab)
    void argmax(int T, int vocab, int* out);
    /// \brief row t's logits over [0, vocab) as floats
    void logits(int t, int vocab, float* out);

private:
    npu_app app_;
    int d_;
    buffer<u16> y_;
    buffer<u8> xb_;
    xrt::run run_;
};
#else
class lm8 {};
#endif

} // namespace q35v
