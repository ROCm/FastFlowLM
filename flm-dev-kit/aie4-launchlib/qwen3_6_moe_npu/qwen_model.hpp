// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file qwen_model.hpp
/// \brief The model's numbers (qwen3_5_spec.hpp) and the engine's layouts.
/// \note This engine keeps K/V in bf16 and reads 512 router rows.
#pragma once

#include "qwen3_5_spec.hpp"

// bf16 K/V rows (not MXINT8, not Q8_1); the router's rows padded to 512
#define QWEN_MX_KV_CACHE false
#define QWEN_Q8_KV_CACHE false
#define QWEN_ROUTER_ROWS 512

// -- the engine's layouts --
#include <cstddef>
#include <cstdint>
constexpr int CPU_THREADS = 8;
constexpr size_t ROW_BYTES = (size_t)D * 2;
constexpr int LAYERS = qwen3_5_spec::num_hidden_layers;
constexpr int MAX_CHUNK = 2048;
// + 192: decode wants a multiple of 64. attn_prefill_row reads whole groups of 256 rows: the last group ends at or
// before max_l when max_l is a multiple of 256 (forward_chunk() checks it)
constexpr int kv_cache_rows(int max_l) { return max_l + 192; }
constexpr size_t KV_ROW_BYTES =
    QWEN_Q8_KV_CACHE ? (size_t)HEAD_DIM / 256 * 288
                     : (QWEN_MX_KV_CACHE ? (size_t)HEAD_DIM / 32 * 33 : (size_t)HEAD_DIM * 2);
constexpr size_t kv_byte_at(int rows, int head, int row) { return ((size_t)head * rows + row) * KV_ROW_BYTES; }
constexpr size_t kv_at(int rows, int head, int row) {
  return (QWEN_MX_KV_CACHE || QWEN_Q8_KV_CACHE) ? kv_byte_at(rows, head, row) : ((size_t)head * rows + row) * HEAD_DIM;
}
constexpr size_t gdn_state_at(int head, int k, int v) {
    return (((size_t)head * (LIN_DV / 32) + v / 32) * LIN_DK + k) * 32 + v % 32;
}
constexpr int Q4_ROWS = 32, Q4_COLS = 256, Q4_GROUP = 32, Q4_GROUPS = 8;
constexpr int Q4_BLOCK = 4736;
constexpr int PAIR_N = 64;
constexpr int PAIR_BYTES = 9472;
constexpr int PAIR_SCALES_OFF = 0, PAIR_MINS_OFF = 512, PAIR_QS_OFF = 1024, PAIR_S_OFF = 9216, PAIR_M_OFF = 9344;
constexpr int MOE_A_PANELS = MOE_I / Q4_ROWS, MOE_A_CHUNKS = D / Q4_COLS;   // 16, 8
constexpr int MOE_B_PANELS = D / PAIR_N, MOE_B_CHUNKS = MOE_I / Q4_COLS;     // 32, 2
constexpr size_t EXPERT_BYTES = (size_t)(MOE_A_PANELS * MOE_A_CHUNKS + MOE_B_PANELS * MOE_B_CHUNKS) * PAIR_BYTES;
constexpr size_t EXPERT_DOWN_AT = (size_t)MOE_A_PANELS * MOE_A_CHUNKS * PAIR_BYTES;
constexpr int MOE_ROUTER_ROWS = QWEN_ROUTER_ROWS;
inline size_t q4_bytes(int rows, int cols) { return (size_t)rows / Q4_ROWS * (cols / Q4_COLS) * Q4_BLOCK; }
