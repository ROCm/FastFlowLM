// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_vision_rope.hpp
/// \brief the image encoder's 2-D rotary tables (Gemma4VisionRotaryEmbedding), after
///        generate_gemma4_vision_rotary_pos_emb of gemma4e_npu/rot_pos_emb.cpp, in fp32
#pragma once
#include <vector>

namespace gemma4_moe_vision {

/// \brief cos / sin [seq_len_padded][head_dim] for the valid patches of every image
/// \param grid_pairs_per_image per image the flat (x, y) pairs; (-1, -1) pairs are padding and skipped
/// \param seq_len_per_image valid patches per image
/// \param start_per_image first encoder row of each image
/// \note Row layout [x x | y y]: spatial = head_dim / 2 channels per axis, inv_freq[j] =
///       theta^(-2j / spatial) for j < spatial / 2, each axis' angles twice. Padding rows stay 0.
void rope_tables(const std::vector<std::vector<int>>& grid_pairs_per_image, const std::vector<int>& seq_len_per_image,
                 const std::vector<int>& start_per_image, int seq_len_padded, int head_dim, float theta,
                 std::vector<float>& cos_emb, std::vector<float>& sin_emb);

}  // namespace gemma4_moe_vision
