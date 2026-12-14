// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_blocks.hpp
/// \brief The interface of a backend that runs the encoder's Conformer blocks whole (the NPU's: cohere_asr_chain.hpp).
#pragma once
#include <vector>

class cohere_asr_blocks {
public:
    virtual ~cohere_asr_blocks() = default;
    /// blocks first..last in place on x [n][d_model] (bf16 values in fp32); kept[k]: the output of block keep[k]
    /// (first <= keep[k] <= last), before the final norm
    virtual void run(float* x, int n, int first, int last, const std::vector<int>& keep, std::vector<std::vector<float>>& kept) = 0;
    /// the most tokens a call takes
    virtual int max_tokens() const = 0;
};
