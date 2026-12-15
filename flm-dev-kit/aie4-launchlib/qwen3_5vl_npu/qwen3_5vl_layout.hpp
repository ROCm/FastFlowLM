// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/// \file qwen3_5vl_layout.hpp
/// \brief The engine's layouts: what the host and the ops agree on that is not
///        a model number (those are in qwen3_5vl_spec.hpp).
#pragma once

#include "qwen3_5vl_spec.hpp"

#include <cstddef>
#include <cstdint>

constexpr size_t ROW_BYTES = (size_t)D * 2; // one bf16 hidden row
constexpr int MAX_CHUNK = 2048;             // the largest prefill chunk (activations are sized for it; gdn_prefill's L limit)
/// Rope table rows after kv_rows: a chunk's per-token M-RoPE rows (qk_norm_rope rope_per_chunk), or one
/// decode-path image token's row (at kv_rows).
constexpr int ROPE_SPARE_ROWS = MAX_CHUNK;
// + 192: attn_prefill reads up to ~126 rows past pos + L (masked), and decode wants a multiple of 64
constexpr int kv_cache_rows(int max_l) { return (max_l + 192 + 63) / 64 * 64; }
/// Element index of (head, row) in a K or V cache [KV_HEADS][rows][HEAD_DIM] bf16.
constexpr size_t kv_at(int rows, int head, int row) { return ((size_t)head * rows + row) * HEAD_DIM; }

// Embedding rows stay ggml Q6_K blocks on the host: 256 values a block of 210 bytes.
constexpr int Q6K_BLOCK = 256, Q6K_BLOCK_BYTES = 210;
constexpr size_t EMBED_ROW_BYTES = (size_t)D / Q6K_BLOCK * Q6K_BLOCK_BYTES; // 1680
