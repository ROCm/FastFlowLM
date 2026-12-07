// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_verify.hpp
/// \brief LFM3 DSpark verification state and the 8-row output head.
#pragma once

#include "../speculate/dspark_draft.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/hybrid_state.hpp"

namespace lfm3_dspark {

struct verify_workspace;

class block_verifier {
public:
    block_verifier(npu_xclbin_manager& manager, const std::string& xclbin);
    ~block_verifier();

    /// \brief Project 8 contiguous activation rows against a band of the base layer's Q4_0 BO.
    void run(buffer<u8>& weights, size_t weight_offset, int cols, int rows, const uint16_t* input, uint16_t* output);
    /// \brief Run up_gate, fused AVX-512 SwiGLU directly from y into x, and down_proj.
    void run_ffn_glu_down(buffer<u8>& weights, size_t upgate_offset, size_t down_offset,
                          const uint16_t* input, uint16_t* output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class output_head {
public:
    output_head(npu_xclbin_manager& npu, const std::string& xclbin, const uint8_t* weights, const bf16* norm);
    buffer<bf16> run(const bf16* hidden);
    void argmax(const bf16* hidden, int rows, std::array<int, kBlockSize>& out);

private:
    void run_raw(const bf16* hidden);

    npu_app app_;
    buffer<bf16> x_, y_;
    buffer<uint8_t> weights_;
    flm_rt::run run_;
};

struct saved_state : hybrid_engine_state {
    using hybrid_engine_state::hybrid_engine_state;
    std::vector<uint16_t> taps;    ///< rows [kv_from, context_length) when the target history was captured
};

struct speculation {
    explicit speculation(const std::string& package_dir);
    ~speculation();

    drafter draft;
    std::unique_ptr<output_head> lm8;
    std::unique_ptr<block_verifier> verify;
    std::unique_ptr<verify_workspace> workspace;
    std::vector<uint16_t> conv_candidate;
    bool capture_verify_taps = false;
    std::vector<uint16_t> taps;    ///< committed prefix, plus space for the current target pass
    int tap_length = 0;
    int max_draft = kMaxDraft;
    float min_confidence = 0;
};

}  // namespace lfm3_dspark
