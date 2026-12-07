// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file lfm3_speculate.hpp
/// \brief LFM3 DSpark tap storage shared by target decode and saved states.
#pragma once

#include "speculate/dspark_draft.hpp"
#include "utils/hybrid_state.hpp"

namespace lfm3_dspark {

struct saved_state : hybrid_engine_state {
    using hybrid_engine_state::hybrid_engine_state;
    std::vector<uint16_t> taps;    ///< rows [kv_from, context_length) when the target history was captured
};

struct speculation {
    explicit speculation(const std::string& package_dir);

    drafter draft;
    std::vector<uint16_t> taps;    ///< committed prefix, plus space for the current target pass
    int tap_length = 0;
    int max_draft = kMaxDraft;
    float min_confidence = 0;
};

}  // namespace lfm3_dspark
