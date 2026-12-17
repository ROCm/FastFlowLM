// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once

#include <vector>
#include "typedef.hpp"
#include "buffer.hpp"

namespace eg2_tower {

void create_sliding_window_attention_mask(
    int seq_len,
    int sliding_window_left,
    int sliding_window_right,
    std::vector<int> &mask

);

void convert_mask_to_blocked(
    std::vector<int> &input_mask, // [seq_len, seq_len]
    int chunk_size,
    int attention_context_left,
    int attention_context_right,
    std::vector<int> &blocked_mask, // [num_chunks, chunk_size, context_size],
    int &num_chunks,
    int &context_size
);

// The blocked attention of every clip, parallel over (clip, block, head) on `threads` threads, read in place from
// q / k / v [rows][hidden_size] (rows outside a clip read as zeros) into output. rel_keys [num_positions]
// [hidden_size] = position_embedding @ k_rel_weight^T, computed once per layer. The arithmetic of each element is
// that of the reference blocked attention (q / k / v unfolded into zero-padded [blocks][context] copies, the
// relative logits shifted per block). Only the output rows in [row_lo, row_hi) (rows of q / k / v) are written; rows
// from row_hi read as zeros (no row attends a later one, so the rows written are those of the whole call).
void audio_attention(
    const bf16* q,
    const bf16* k,
    const bf16* v,
    const bf16* rel_keys,
    const std::vector<std::vector<int>>& block_attention_mask_per_audio,
    const std::vector<int>& num_blocks_per_audio,
    const std::vector<int>& seq_len_per_audio,
    const std::vector<int>& start_per_audio,
    bf16* output,
    int chunk_size,
    int context_left,
    int context_right,
    int num_heads,
    int head_dim,
    int hidden_size,
    int num_positions,
    float softcap,
    float invalid_logits_value,
    int threads,
    int row_lo = 0,
    int row_hi = 1 << 30
);

} // namespace eg2_tower
