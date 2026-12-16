//===- qwen3_6_moe_context.hpp - the live context and saved states -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// How far the caches are filled, and the context saved and put back
// (FLM's checkpoint / restore and flm_state_api.h). A saved state has the old
// engine's layout: a linear layer's whole cache (conv | S), an attention
// layer's K and V rows kv_from .. length as [ATT_KV_HEADS][rows][HEAD_DIM].
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_6_moe_model.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

/// A saved context, flm_state_api.h's opaque flm_state.
struct qwen3_6_moe_saved_state {
  size_t fixed_bytes = 0, row_bytes = 0; // the recurrent state's; a row's K and V
  bool filled = false;
  int context_length = 0, kv_from = 0, rope_offset = 0;
  std::vector<std::vector<uint8_t>> recurrent; // [LAYERS]: a linear layer's cache
  std::vector<std::vector<uint8_t>> k, v;      // [LAYERS]: an attention layer's MXINT8 rows
};

class qwen3_6_moe_context {
public:
  explicit qwen3_6_moe_context(qwen3_6_moe_model &model) : model(model) {}

  qwen3_6_moe_model &model;
  int length = 0;      // tokens in the caches
  int kv_written = 0;  // K/V rows past max(kv_written, length) are zero
  int rope_offset = 0; // rope row - cache row (M-RoPE after an image)

  /// An empty context: every cache zero.
  void clear() {
    length = kv_written = rope_offset = 0;
    model.clear_caches();
  }

  /// A state sized for this model (no rows yet).
  std::unique_ptr<qwen3_6_moe_saved_state> new_state() const {
    auto state = std::make_unique<qwen3_6_moe_saved_state>();
    for (int layer = 0; layer < LAYERS; ++layer)
      if (is_attn_layer(layer))
        state->row_bytes += 2 * (size_t)ATT_KV_HEADS * KV_ROW_BYTES;
      else
        state->fixed_bytes += model.caches[layer].total();
    return state;
  }

  /// The live context into `state`, K and V rows from kv_from on; returns its length.
  int save(qwen3_6_moe_saved_state &state, int kv_from) {
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = (size_t)(length - kv_from);
    state.recurrent.assign(LAYERS, {});
    state.k.assign(LAYERS, {});
    state.v.assign(LAYERS, {});
    for (int layer = 0; layer < LAYERS; ++layer) {
      arena &cache = model.caches[layer];
      if (!is_attn_layer(layer)) {
        cache.sync_from_device("conv", cache.total());
        state.recurrent[layer].assign(cache.ptr("conv"), cache.ptr("conv") + cache.total());
        continue;
      }
      state.k[layer].resize(rows * ATT_KV_HEADS * KV_ROW_BYTES);
      state.v[layer].resize(rows * ATT_KV_HEADS * KV_ROW_BYTES);
      for (const char *part : {"k", "v"})
        for (int head = 0; head < ATT_KV_HEADS && rows; ++head) {
          const size_t at = kv_byte_at(model.kv_rows, head, kv_from);
          cache.sync_from_device(part, rows * KV_ROW_BYTES, at);
          std::memcpy((part[0] == 'k' ? state.k : state.v)[layer].data() + head * rows * KV_ROW_BYTES,
                      cache.ptr<uint8_t>(part) + at, rows * KV_ROW_BYTES);
        }
    }
    state.filled = true;
    state.context_length = length;
    state.kv_from = kv_from;
    state.rope_offset = rope_offset;
    return length;
  }

  /// Only the K and V rows `state` holds; -1 if it is not this model's.
  int restore_kv(const qwen3_6_moe_saved_state &state) {
    if (!state.filled || state.recurrent.size() != LAYERS || state.context_length > model.max_length)
      return -1;
    const size_t rows = (size_t)(state.context_length - state.kv_from);
    for (int layer = 0; layer < LAYERS; ++layer)
      if (is_attn_layer(layer) ? state.k[layer].size() != rows * ATT_KV_HEADS * KV_ROW_BYTES ||
                                     state.v[layer].size() != state.k[layer].size()
                               : state.recurrent[layer].size() != model.caches[layer].total())
        return -1;
    for (int layer = 0; layer < LAYERS; ++layer)
      for (const char *part : {"k", "v"})
        for (int head = 0; head < ATT_KV_HEADS && rows && is_attn_layer(layer); ++head) {
          arena &cache = model.caches[layer];
          const size_t at = kv_byte_at(model.kv_rows, head, state.kv_from);
          std::memcpy(cache.ptr<uint8_t>(part) + at,
                      (part[0] == 'k' ? state.k : state.v)[layer].data() + head * rows * KV_ROW_BYTES, rows * KV_ROW_BYTES);
          cache.sync_to_device(part, rows * KV_ROW_BYTES, at);
        }
    kv_written = std::max(kv_written, state.context_length);
    return state.context_length;
  }

  /// `state` back: the recurrent state, the length, its K and V rows, the rows
  /// past its length zeroed. -1 if it is not this model's.
  int restore(const qwen3_6_moe_saved_state &state) {
    if (restore_kv(state) < 0)
      return -1;
    const size_t clear_rows = (size_t)std::max(std::max(kv_written, length) - state.context_length, 0);
    for (int layer = 0; layer < LAYERS; ++layer) {
      arena &cache = model.caches[layer];
      if (!is_attn_layer(layer)) {
        std::memcpy(cache.ptr("conv"), state.recurrent[layer].data(), cache.total());
        cache.sync_to_device();
        continue;
      }
      for (const char *part : {"k", "v"})
        for (int head = 0; head < ATT_KV_HEADS && clear_rows; ++head) {
          const size_t at = kv_byte_at(model.kv_rows, head, state.context_length);
          std::memset(cache.ptr<uint8_t>(part) + at, 0, clear_rows * KV_ROW_BYTES);
          cache.sync_to_device(part, clear_rows * KV_ROW_BYTES, at);
        }
    }
    length = kv_written = state.context_length;
    rope_offset = state.rope_offset;
    return length;
  }

  /// Row `row` of an attention layer's `part` ("k" or "v") cache, kv head 0 then 1: [2 * HEAD_DIM] bf16.
  std::vector<uint16_t> cache_row(int layer, int row, const char *part) {
    std::vector<uint16_t> out((size_t)ATT_KV_HEADS * HEAD_DIM);
    arena &cache = model.caches[layer];
    for (int head = 0; head < ATT_KV_HEADS; ++head) {
      const size_t at = kv_byte_at(model.kv_rows, head, row);
      cache.sync_from_device(part, KV_ROW_BYTES, at);
      if constexpr (eng_cfg::kQ8KvCache) {
        const uint8_t *src = cache.ptr<uint8_t>(part) + at; // Q8_1: 256 int8 qs + 8 bf16 d + 8 bf16 s (288 B)
        for (int blk = 0; blk < HEAD_DIM / 256; ++blk, src += 288) {
          uint16_t d[8];
          std::memcpy(d, src + 256, 16);
          for (int s = 0; s < 8; ++s) {
            const float df = q4kc::bf16_to_float(d[s]);
            for (int i = 0; i < 32; ++i)
              out[head * HEAD_DIM + blk * 256 + s * 32 + i] = q4kc::float_to_bf16((float)(int8_t)src[s * 32 + i] * df);
          }
        }
      } else if constexpr (eng_cfg::kMxKvCache) {
        const uint8_t *src = cache.ptr<uint8_t>(part) + at; // MXINT8 [E][32 int8]: m * 2^(E - 133), exact in bf16
        for (int b = 0; b < HEAD_DIM / 32; ++b, src += 33)
          for (int i = 0; i < 32; ++i)
            out[head * HEAD_DIM + b * 32 + i] = q4kc::float_to_bf16(std::ldexp((float)(int8_t)src[1 + i], (int)src[0] - 133));
      } else {
        std::memcpy(out.data() + head * HEAD_DIM, cache.ptr<uint8_t>(part) + at, HEAD_DIM * 2);
      }
    }
    return out;
  }
};
