// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file decision_image.hpp
/// \brief The image processor the decision models share (d3: Qwen2-VL's, d1: LFM3-VL's, the same steps): RGB
///        resized (bicubic, antialiased) to the grid smart_resize chose, rescaled by 1/255, normalized with
///        mean = std = 0.5, the frame repeated for the 2-frame temporal patch, and cut into 16 x 16 patches in
///        2 x 2 merge order. d1-3B reads LFM2-VL's crops instead (lfm2vl_crops).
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

/// torchvision's resize of a uint8 RGB tensor (BICUBIC, antialias=True), bit for bit: Pillow's weights in aten's int16
/// fixed point (the precision chosen per axis), horizontal pass then vertical, an axis whose size stays skipped.
std::vector<uint8_t> torch_resize_bicubic(const uint8_t* src, int in_w, int in_h, int out_w, int out_h);

/// One crop of LFM2-VL's processor: ph x pw patches, bf16 [ph * pw][LFM2_PATCH_DIM] in (row, column, channel) order of
/// the patch, normalized to [-1, 1].
constexpr int LFM2_PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE;
struct Lfm2Crop {
    int ph = 0, pw = 0;
    std::vector<bf16> patches;
};

/// LFM2-VL's image processor (Lfm2VlImageProcessor, tile 512, 64..256 tokens, 2..10 tiles, thumbnail): an image larger
/// than 2 x 256 x 1024 px is split into rows x cols tiles of 512 px (row-major) followed by a thumbnail; a smaller one
/// is a single crop (rows = cols = 0). Each crop reads ph * pw / 4 image tokens.
struct Lfm2Crops {
    int rows = 0, cols = 0;
    std::vector<Lfm2Crop> crops;
};
Lfm2Crops lfm2vl_crops(const image_data_t& rgb);

}  // namespace flm::decision_image
