//===- qwen3_5vl_context.hpp - the live context and saved states -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// How far the caches are filled, the M-RoPE offset, and the context saved and
// put back (FLM's checkpoint / restore and flm_state_api.h, FLM's prefix
// cache). A saved state holds:
//   - the full layers' K and V rows kv_from .. length, [KV_HEADS][rows][HEAD_DIM] each (row_bytes a row);
//   - every linear layer's conv state and DeltaNet state S whole (fixed_bytes): the
//     recurrent part holds every token up to length and cannot be cut at kv_from.
// So a state goes back only whole: restore() to its length; there is no
// restore to a shorter length than the state's.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "qwen3_5vl_model.hpp"

#include <algorithm>
#include <memory>
#include <vector>

/// A saved context, flm_state_api.h's opaque flm_state.
struct qwen3_5vl_saved_state {
  size_t fixed_bytes = 0, row_bytes = 0; // the recurrent state; a row's K and V over the full layers
  bool filled = false;
  int context_length = 0, kv_from = 0, rope_offset = 0;
  std::vector<std::vector<uint16_t>> k, v;   // [LAYERS]: a full layer's rows (empty for linear layers)
  std::vector<std::vector<uint8_t>> recurrent; // [LAYERS]: a linear layer's conv_state | S (empty for full layers)
};

class qwen3_5vl_context {
public:
  explicit qwen3_5vl_context(qwen3_5vl_model &model) : model(model) {}

  qwen3_5vl_model &model;
  int length = 0;      // tokens in the caches
  int rope_offset = 0; // rope position - cache row of the next token (0 for plain text; M-RoPE after an image)

  /// An empty context: the recurrent state zero.
  void clear() {
    length = rope_offset = 0;
    model.clear_caches();
  }

  /// A state sized for this model (no rows yet).
  std::unique_ptr<qwen3_5vl_saved_state> new_state() const {
    auto state = std::make_unique<qwen3_5vl_saved_state>();
    state->row_bytes = (size_t)qwen3_5vl_spec::full_layers * 2 * DKV * 2;
    state->fixed_bytes = (size_t)qwen3_5vl_spec::linear_layers * (model.kConvStateBytes + model.kStateBytes);
    return state;
  }

  /// The live context into `state`, K and V rows from kv_from on, the recurrent
  /// state whole; returns its length.
  int save(qwen3_5vl_saved_state &state, int kv_from) {
    kv_from = std::clamp(kv_from, 0, length);
    const size_t rows = (size_t)(length - kv_from);
    state.k.assign(LAYERS, {});
    state.v.assign(LAYERS, {});
    state.recurrent.assign(LAYERS, {});
    for (int layer = 0; layer < LAYERS; ++layer) {
      arena &cache = model.caches[layer];
      if (!qwen3_5vl_spec::is_full(layer)) {
        cache.sync_from_device("conv_state", cache.total());
        state.recurrent[layer].assign(cache.ptr("conv_state"), cache.ptr("conv_state") + cache.total());
        continue;
      }
      state.k[layer].resize(rows * KV_HEADS * HEAD_DIM);
      state.v[layer].resize(rows * KV_HEADS * HEAD_DIM);
      for (const char *part : {"k", "v"})
        for (int head = 0; head < KV_HEADS && rows; ++head) {
          const size_t at = kv_at(model.kv_rows, head, kv_from);
          cache.sync_from_device(part, rows * HEAD_DIM * 2, at * 2);
          std::memcpy((part[0] == 'k' ? state.k : state.v)[layer].data() + head * rows * HEAD_DIM,
                      cache.ptr<uint16_t>(part) + at, rows * HEAD_DIM * 2);
        }
    }
    state.filled = true;
    state.context_length = length;
    state.kv_from = kv_from;
    state.rope_offset = rope_offset;
    return length;
  }

  /// Only the K and V rows `state` holds; -1 if it is not this model's.
  int restore_kv(const qwen3_5vl_saved_state &state) {
    if (!state.filled || state.k.size() != LAYERS || state.recurrent.size() != LAYERS ||
        state.context_length > model.max_length)
      return -1;
    const size_t rows = (size_t)(state.context_length - state.kv_from);
    for (int layer = 0; layer < LAYERS; ++layer)
      if (qwen3_5vl_spec::is_full(layer) &&
          (state.k[layer].size() != rows * KV_HEADS * HEAD_DIM || state.v[layer].size() != state.k[layer].size()))
        return -1;
    for (int layer = 0; layer < LAYERS; ++layer)
      if (qwen3_5vl_spec::is_full(layer))
        for (const char *part : {"k", "v"})
          for (int head = 0; head < KV_HEADS && rows; ++head) {
            arena &cache = model.caches[layer];
            const size_t at = kv_at(model.kv_rows, head, state.kv_from);
            std::memcpy(cache.ptr<uint16_t>(part) + at,
                        (part[0] == 'k' ? state.k : state.v)[layer].data() + head * rows * HEAD_DIM,
                        rows * HEAD_DIM * 2);
            cache.sync_to_device(part, rows * HEAD_DIM * 2, at * 2);
          }
    return state.context_length;
  }

  /// `state` back: its K and V rows, its recurrent state, its length and rope
  /// offset. -1 if it is not this model's.
  int restore(const qwen3_5vl_saved_state &state) {
    if (restore_kv(state) < 0)
      return -1;
    for (int layer = 0; layer < LAYERS; ++layer)
      if (!qwen3_5vl_spec::is_full(layer)) {
        arena &cache = model.caches[layer];
        if (state.recurrent[layer].size() != cache.total())
          return -1;
        std::memcpy(cache.ptr("conv_state"), state.recurrent[layer].data(), cache.total());
        cache.sync_to_device();
      }
    length = state.context_length;
    rope_offset = state.rope_offset;
    return length;
  }

  /// Row `row` of layer `layer`'s `part` ("k" or "v") cache, kv heads in order:
  /// [KV_HEADS * HEAD_DIM] bf16; zeros for a linear layer (it has none).
  std::vector<uint16_t> cache_row(int layer, int row, const char *part) {
    std::vector<uint16_t> out((size_t)KV_HEADS * HEAD_DIM);
    if (!qwen3_5vl_spec::is_full(layer))
      return out;
    arena &cache = model.caches[layer];
    for (int head = 0; head < KV_HEADS; ++head) {
      const size_t at = kv_at(model.kv_rows, head, row);
      cache.sync_from_device(part, HEAD_DIM * 2, at * 2);
      std::memcpy(out.data() + head * HEAD_DIM, cache.ptr<uint16_t>(part) + at, HEAD_DIM * 2);
    }
    return out;
  }
};
