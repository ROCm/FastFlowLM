// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/gdn_replay.hpp
/// \brief qwen3.5-dflash2 verify: commit the first n verified tokens into each
///        delta-net layer's decode state on the host.
///
/// The verify pass reads the decode state (conv window in, S) and never writes
/// it; per (head, token) it leaves k | alpha | v | beta in its aux BO's arena and
/// the conv windows for every accept length behind the weights. Once the accept
/// length n is known the host folds S over tokens 0 .. n-1 (the delta rule, f32,
/// the order the decode layer uses) and copies window n into the cache.
#pragma once

#include <cstddef>
#include <vector>

#include "gdn_sequence.hpp"

namespace q35v {

struct gdn_replay_layer {
    const bf16* aux;   ///< the layer's verify aux BO, host copy (arena and conv out current)
    bf16* kv;          ///< the layer's linear cache BO, host copy (S current)
};

/// \brief fold S and set the conv window of every layer for accept length n (1 .. t.L)
void gdn_replay(const gdn_layout& t, const std::vector<gdn_replay_layer>& layers, int n);

} // namespace q35v
