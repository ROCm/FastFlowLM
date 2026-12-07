// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_verify.hpp
/// \brief LFM3 DSpark verification state and the 8-row output head.
#pragma once

#include "../speculate/dspark_draft.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/hybrid_state.hpp"

namespace lfm3_dspark {

class output_head {
public:
    output_head(npu_xclbin_manager& npu, const std::string& xclbin, const uint8_t* weights, const bf16* norm);
    buffer<bf16> run(const bf16* hidden);

private:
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

    drafter draft;
    std::unique_ptr<output_head> lm8;
    std::vector<uint16_t> taps;    ///< committed prefix, plus space for the current target pass
    int tap_length = 0;
    int max_draft = kMaxDraft;
    float min_confidence = 0;
};

}  // namespace lfm3_dspark
