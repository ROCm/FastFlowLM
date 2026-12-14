// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file dspark_draft.hpp
/// \brief The LFM3 DSpark drafter on the host.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

class npu_xclbin_manager;

namespace lfm3_dspark {

inline constexpr int kHidden = 2048, kVocab = 128000;
inline constexpr int kBlockSize = 8, kMaxDraft = kBlockSize - 1, kMaxContext = 16384;
// HF hidden_states[3, 11, 19, 23] is the output of layers [2, 10, 18, 22].
inline constexpr std::array kTapLayers{2, 10, 18, 22};
inline constexpr int kTapWidth = kHidden * kTapLayers.size();

class drafter {
public:
    explicit drafter(const std::string& package_dir);
    ~drafter();
    void load_npu(npu_xclbin_manager& manager, const std::string& xclbin);

    void reset();
    int context_length() const;
    /// \brief Project consecutive target tap rows [rows][kTapWidth] into the context cache.
    void extend(const uint16_t* taps, int rows);
    /// \brief Draft the tokens after the anchor at context_length(). Return the number proposed.
    int draft(int anchor, const uint16_t* embeddings, int count, float min_confidence, int* out) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lfm3_dspark
