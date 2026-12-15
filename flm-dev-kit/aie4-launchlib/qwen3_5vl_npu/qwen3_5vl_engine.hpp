// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/// \file qwen3_5vl_engine.hpp
/// \brief What qwen3_5vl_npu.cpp sees of one size's engine. qwen3_5vl_size.cpp is
///        compiled once a size (2B, 4B), each time in its own namespace against
///        that size's op packages: the ops of the two sizes share names, so they
///        must not meet in one namespace. Nothing here depends on a size.
#pragma once

#include "models/qwen3_5vl/flm/aie4/qwen3_5vl_npu.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/// A saved context, flm_state_api.h's opaque flm_state. A size's engine refuses another size's state.
struct qwen3_5vl_saved_state {
  size_t fixed_bytes = 0, row_bytes = 0; // the recurrent state; a row's K and V over the full layers
  bool filled = false;
  int context_length = 0, kv_from = 0, rope_offset = 0;
  std::vector<std::vector<uint16_t>> k, v;     // [layers]: a full layer's rows (empty for linear layers)
  std::vector<std::vector<uint8_t>> recurrent; // [layers]: a linear layer's conv_state | S (empty for full layers)
};

/// One size's engine: FLM's calls, after qwen3_5vl_npu checked the request's shape.
class qwen3_5vl_engine {
public:
  virtual ~qwen3_5vl_engine() = default;
  /// FLM's folder name of this size (images/<name> holds its op packages).
  virtual const char *images_name() const = 0;
  /// model.q4nx (and vision_weight.q4nx beside it) onto the device, the programs from `package`.
  virtual void load_weights(const std::string &model_path, const std::string &package) = 0;
  virtual bool loaded() const = 0;
  virtual buffer<bf16> forward(int token) = 0;
  virtual buffer<bf16> prefill(std::vector<int> &ids, const qwen3_5vl_image_payload_t *images) = 0;
  /// The caches for a context of `capacity` tokens, their rows kept.
  virtual void grow(int capacity) = 0;
  virtual int max_length() const = 0;
  virtual void clear() = 0;
  virtual int length() const = 0;
  virtual std::unique_ptr<qwen3_5vl_saved_state> new_state() const = 0;
  virtual int save(qwen3_5vl_saved_state &state, int kv_from) = 0;
  virtual int restore(const qwen3_5vl_saved_state &state) = 0;
  virtual int restore_kv(const qwen3_5vl_saved_state &state) = 0;
  /// Row `row` of layer `layer`'s "k" or "v" cache [kv heads * head_dim]; zeros out of range.
  virtual buffer<bf16> cache_row(int layer, int row, const char *part) = 0;
};

/// Each size's factory: nullptr when config.json's hidden_size is not its size; throws
/// when it is, but another number differs from the size's.
namespace qwen3_5vl_2b {
std::unique_ptr<qwen3_5vl_engine> create(const LM_Config &config, xrt::device &device, int max_length);
}
namespace qwen3_5vl_4b {
std::unique_ptr<qwen3_5vl_engine> create(const LM_Config &config, xrt::device &device, int max_length);
}
