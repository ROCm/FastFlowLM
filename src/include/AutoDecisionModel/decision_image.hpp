// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file decision_image.hpp
/// \brief The image processor the decision models share (d3: Qwen2-VL's, d1: LFM3-VL's, the same steps): RGB
///        resized (bicubic, antialiased) to the grid smart_resize chose, rescaled by 1/255, normalized with
///        mean = std = 0.5, the frame repeated for the 2-frame temporal patch, and cut into 16 x 16 patches in
///        2 x 2 merge order.
#pragma once

#include <cstdint>
#include <vector>

#include "image/image_reader.hpp"
#include "typedef.hpp"

namespace flm::decision_image {

constexpr int PATCH_SIZE = 16;
constexpr int MERGE_SIZE = 2;
constexpr int TEMPORAL_PATCH_SIZE = 2;
constexpr int PATCH_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE;  ///< values a patch

/// Pillow's Image.resize((w, h), BICUBIC) of 8-bit RGB, which the processor's resize (torchvision, uint8, bicubic,
/// antialias) reproduces exactly: horizontal pass, then vertical, each rounded and clipped to 8 bits. In and out
/// are RGB, interleaved.
std::vector<uint8_t> pil_resize_bicubic(const uint8_t* src, int in_w, int in_h, int out_w, int out_h);

/// Append one decoded image's patches (RGB HWC) to `out`, resized to grid_h x grid_w patches: bf16
/// [grid_h x grid_w][PATCH_DIM] (channel, frame, row, column), 2 x 2 merge blocks block-major.
bool preprocess_image(const image_data_t& rgb, int grid_h, int grid_w, std::vector<bf16>& out);

}  // namespace flm::decision_image
