//===- qwen3_5vl_size.cpp - one size's engine (compiled once a size) --------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The Makefile compiles this file once a size: QWEN3_5VL_SIZE (2, 4) picks the
// spec's numbers, QWEN3_5VL_NAMESPACE (qwen3_5vl_2b, qwen3_5vl_4b) the namespace,
// and the include path that size's op packages (ops/common + ops/<size>). The two
// sizes' ops share names and namespaces: each size's engine and ops live in its
// own namespace, so they never meet in the link.
// The engine's modules:
//   engine/qwen3_5vl_model.hpp    weights, caches, tables, the npu manager (what the others share)
//   engine/qwen3_5vl_decode.hpp   decoding:   build(), forward(token)
//   engine/qwen3_5vl_prefill.hpp  prefilling: build(), forward(prompt)
//   engine/qwen3_5vl_context.hpp  the context length, M-RoPE offset, checkpoints and saved states
//   engine/qwen3_5vl_vision.hpp   the vision tower: an image's tokens
// prefill() with an image payload runs the tower per image, puts its tokens'
// embeddings in place of the image-token rows and gives them M-RoPE positions
// (t, h, w); text after an image continues at the image's start + its larger
// merged side (HF get_rope_index), kept as the context's rope offset.
//
//===----------------------------------------------------------------------===//

// Everything not of this size first, at global scope: the namespace below must
// hold only the engine and its ops (a header included in it a second time is skipped).
#include "qwen3_5vl_engine.hpp"

#include "npu_utils/aie4/arena.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "npu_utils/aie4/quiet_output.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"
#include "q4nx/aie4/q4nx_file.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// the Makefile sets both; a lone compile (an editor, a syntax check) builds the 2B
#if !defined(QWEN3_5VL_SIZE) && !defined(QWEN3_5VL_NAMESPACE)
#define QWEN3_5VL_SIZE 2
#define QWEN3_5VL_NAMESPACE qwen3_5vl_2b
#elif !defined(QWEN3_5VL_SIZE) || !defined(QWEN3_5VL_NAMESPACE)
#error "QWEN3_5VL_SIZE and QWEN3_5VL_NAMESPACE go together"
#endif

namespace QWEN3_5VL_NAMESPACE {

#include "qwen3_5vl_context.hpp"
#include "qwen3_5vl_decode.hpp"
#include "qwen3_5vl_model.hpp"
#include "qwen3_5vl_prefill.hpp"
#include "qwen3_5vl_vision.hpp"

namespace {
// prompt chunk sizes (each its runlists in the ELF, graph.md section 5) and a chunk's ms, then a decoded token's:
// prefill's schedule. flm bench -c 4096, 2026-11-19: the sizes on one runlist a chunk, plus the measured cost of one
// runlist a layer (2B +16 ms a chunk, 4B +30)
#if QWEN3_5VL_SIZE == 2
const std::map<int, double> kChunkMs = {{2048, 359}, {1024, 196}, {512, 110}, {256, 75},
                                        {128, 62},   {64, 46},    {32, 47},   {16, 44}};
constexpr double kDecodeMs = 11.4;
#else
const std::map<int, double> kChunkMs = {{2048, 967}, {1024, 506}, {512, 279}, {256, 163},
                                        {128, 132},  {64, 95},    {32, 97},   {16, 92}};
constexpr double kDecodeMs = 23.5;
#endif

buffer<bf16> to_buffer(const uint16_t *logits) {
  buffer<bf16> out(VOCAB);
  std::memcpy(static_cast<void *>(out.data()), logits, (size_t)VOCAB * 2);
  return out;
}

class engine final : public qwen3_5vl_engine {
public:
  engine(xrt::device &device, int max_length) : device(device), capacity(max_length) {}

  ~engine() override {
    // the modules (their runlists in the model's npu manager) before the model
    vision.reset();
    prefilling.reset();
    decoding.reset();
    context.reset();
    model.reset();
  }

  const char *images_name() const override { return qwen3_5vl_spec::images_name; }

  void load_weights(const std::string &model_path, const std::string &package) override {
    const auto start = std::chrono::steady_clock::now();
    vision.reset();
    prefilling.reset();
    decoding.reset();
    context.reset();
    model.reset();
    model = std::make_unique<qwen3_5vl_model>(device, model_path, package, capacity);
    context = std::make_unique<qwen3_5vl_context>(*model);
    decoding = std::make_unique<qwen3_5vl_decoding>(*model);
    prefilling = std::make_unique<qwen3_5vl_prefilling>(*model, *decoding, kChunkMs, kDecodeMs);
    // the vision tower's weights sit beside model.q4nx
    const std::filesystem::path vision_path = std::filesystem::path(model_path).parent_path() / "vision_weight.q4nx";
    if (std::filesystem::exists(vision_path))
      vision = std::make_unique<qwen3_5vl_vision>(*model, vision_path.string());
    else
      header_print("FLM", "no vision_weight.q4nx: text only");
    build();
    header_print("FLM", "aie4 engine (" << qwen3_5vl_spec::images_name << "): weights " << std::fixed
                            << std::setprecision(1) << model->load_seconds << " s, " << model->npu->kernel_count()
                            << " kernels built in " << model->npu->build_ms() << " ms, context " << capacity
                            << ", total "
                            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s");
    context->clear();
  }

  bool loaded() const override { return model != nullptr; }

  buffer<bf16> forward(int token) override {
    check_request(&token, 1);
    const uint16_t *logits = decoding->forward(token, context->length, context->rope_offset);
    context->length++;
    return to_buffer(logits);
  }

  buffer<bf16> prefill(std::vector<int> &ids, const qwen3_5vl_image_payload_t *images) override {
    check_request(ids.data(), ids.size());
    const int count = (int)ids.size(), position = context->length;
    // the images' tokens: each image's embeddings [gh gw / 4][D], in prompt order
    std::vector<std::vector<uint16_t>> embeddings;
    int skip = 0; // image tokens of the payload already in the context (a prefix-cache hit inside an image)
    if (images && !images->images.empty()) {
      if (!vision)
        throw std::runtime_error("an image, but no vision_weight.q4nx");
      constexpr size_t patch_values = qwen3_5vl_spec::vision::patch_dim;
      size_t pixels_at = 0;
      int tokens = 0;
      for (const qwen3_5vl_image_t &image : images->images) {
        const size_t patches = (size_t)image.grid_h * image.grid_w;
        if ((pixels_at + patches) * patch_values > images->_data__processed.size())
          throw std::invalid_argument("image payload: fewer pixels than its grids");
        embeddings.emplace_back(patches / qwen3_5vl_spec::vision::merge_rows * D);
        vision->forward(reinterpret_cast<const uint16_t *>(images->_data__processed.data()) + pixels_at * patch_values,
                        image.grid_h, image.grid_w, embeddings.back().data());
        pixels_at += patches;
        tokens += (int)(patches / qwen3_5vl_spec::vision::merge_rows);
      }
      skip = tokens - (int)std::count(ids.begin(), ids.end(), qwen3_5vl_spec::image_token_id);
      if (skip < 0)
        throw std::invalid_argument("image payload: more image tokens than its images hold");
    }
    // every token's rope position and, for an image token, its embedding row
    std::vector<rope_position> rope(count);
    std::vector<const uint16_t *> rows(count, nullptr);
    int rope_offset = context->rope_offset, image = 0, at = skip, start = 0;
    while (image < (int)embeddings.size() && at >= (int)embeddings[image].size() / D)
      at -= (int)embeddings[image++].size() / D;
    for (int token = 0; token < count; ++token) {
      if (ids[token] != qwen3_5vl_spec::image_token_id || image >= (int)embeddings.size()) {
        const int p = position + token + rope_offset;
        rope[token] = {p, p, p};
        continue;
      }
      const int merge = qwen3_5vl_spec::vision::spatial_merge_size;
      const int gh = images->images[image].grid_h / merge, gw = images->images[image].grid_w / merge;
      if (token == 0 || ids[token - 1] != qwen3_5vl_spec::image_token_id || at == 0)
        start = position + token - at + rope_offset; // the image's first token: (s, s, s)
      rope[token] = {start, start + at / gw, start + at % gw};
      rows[token] = embeddings[image].data() + (size_t)at * D;
      if (++at == gh * gw) { // text after it continues at s + its larger merged side
        rope_offset = start + std::max(gh, gw) - (position + token + 1);
        ++image;
        at = 0;
      }
    }
    const uint16_t *logits = prefilling->forward(ids.data(), count, position, rope.data(), rows.data());
    context->length += count;
    context->rope_offset = rope_offset;
    return to_buffer(logits);
  }

  void grow(int new_capacity) override {
    capacity = new_capacity;
    if (!model)
      return; // the weights are not loaded yet: the caches are made for it then
    model->resize(capacity);
    build();
  }

  int max_length() const override { return capacity; }

  void clear() override {
    if (context)
      context->clear();
  }

  int length() const override { return context ? context->length : 0; }

  std::unique_ptr<qwen3_5vl_saved_state> new_state() const override {
    return context ? context->new_state() : nullptr;
  }

  int save(qwen3_5vl_saved_state &state, int kv_from) override { return context ? context->save(state, kv_from) : -1; }

  int restore(const qwen3_5vl_saved_state &state) override { return context ? context->restore(state) : -1; }

  int restore_kv(const qwen3_5vl_saved_state &state) override { return context ? context->restore_kv(state) : -1; }

  buffer<bf16> cache_row(int layer, int row, const char *part) override {
    buffer<bf16> out(DKV);
    if (context && layer >= 0 && layer < LAYERS && row >= 0 && row < capacity)
      std::memcpy(static_cast<void *>(out.data()), context->cache_row(layer, row, part).data(), DKV * 2);
    return out;
  }

private:
  xrt::device &device;
  int capacity; // the context the caches are sized for
  // destroyed bottom up (~engine): the modules before the model
  std::unique_ptr<qwen3_5vl_model> model;
  std::unique_ptr<qwen3_5vl_context> context;
  std::unique_ptr<qwen3_5vl_decoding> decoding;
  std::unique_ptr<qwen3_5vl_prefilling> prefilling;
  std::unique_ptr<qwen3_5vl_vision> vision; // none without vision_weight.q4nx

  /// Every module's runlists on the model's (new) npu manager, then its one ELF.
  void build() {
    decoding->build();
    prefilling->build();
    if (vision)
      vision->build();
    model->build();
  }

  /// `count` tokens fit after the context, and are in the vocabulary.
  void check_request(const int *ids, size_t count) const {
    if (!model)
      throw std::logic_error("qwen3_5vl_npu: weights not loaded");
    if (count == 0)
      throw std::invalid_argument("no tokens");
    if (context->length + count > (size_t)capacity)
      throw std::runtime_error("context longer than the KV cache");
    for (size_t index = 0; index < count; ++index)
      if (ids[index] < 0 || ids[index] >= VOCAB)
        throw std::out_of_range("token id out of range");
  }
};
} // namespace

std::unique_ptr<qwen3_5vl_engine> create(const LM_Config &config, xrt::device &device, int max_length) {
  // flm's config.json is flat; a key missing at the top is read from text_config.
  auto number = [&](const char *key) {
    const double value = config.get<double>(key, -1.0);
    return value != -1.0 ? value : cfg_get<double>(config.sub("text_config"), key, -1.0);
  };
  namespace spec = qwen3_5vl_spec;
  if ((int)number("hidden_size") != spec::hidden_size)
    return nullptr; // another size's
  // the packages were built for this size's numbers: refuse a checkpoint that differs
  auto expect = [&](const char *key, double value) {
    if ((float)number(key) != (float)value)
      throw std::runtime_error(std::string("config: unexpected ") + key + " for " + spec::images_name);
  };
  expect("num_hidden_layers", spec::num_hidden_layers);
  expect("vocab_size", spec::vocab_size);
  expect("intermediate_size", spec::intermediate_size);
  expect("head_dim", spec::head_dim);
  expect("num_attention_heads", spec::num_attention_heads);
  expect("num_key_value_heads", spec::num_key_value_heads);
  expect("full_attention_interval", spec::full_attention_interval);
  expect("linear_num_key_heads", spec::linear_num_key_heads);
  expect("linear_num_value_heads", spec::linear_num_value_heads);
  expect("linear_key_head_dim", spec::linear_key_head_dim);
  expect("linear_value_head_dim", spec::linear_value_head_dim);
  expect("linear_conv_kernel_dim", spec::linear_conv_kernel_dim);
  expect("rms_norm_eps", (double)spec::rms_norm_eps);
  expect("image_token_id", spec::image_token_id);
  const nlohmann::json &rope = config.sub("rope_parameters").empty() ? cfg_sub(config.sub("text_config"), "rope_parameters")
                                                                     : config.sub("rope_parameters");
  if (cfg_get<double>(rope, "rope_theta", -1) != spec::rope_theta ||
      cfg_get<double>(rope, "partial_rotary_factor", -1) != spec::partial_rotary_factor ||
      !cfg_get<bool>(rope, "mrope_interleaved", false))
    throw std::runtime_error("config: unexpected rope_parameters");
  const nlohmann::json &vision = config.sub("vision_config");
  if (!vision.empty() && (cfg_get<int>(vision, "hidden_size", -1) != spec::vision::hidden_size ||
                          cfg_get<int>(vision, "depth", -1) != spec::vision::depth ||
                          cfg_get<int>(vision, "num_heads", -1) != spec::vision::num_heads ||
                          cfg_get<int>(vision, "intermediate_size", -1) != spec::vision::intermediate_size ||
                          cfg_get<int>(vision, "patch_size", -1) != spec::vision::patch_size ||
                          cfg_get<int>(vision, "out_hidden_size", -1) != spec::vision::out_hidden_size))
    throw std::runtime_error("config: unexpected vision_config");
  return std::make_unique<engine>(device, max_length);
}

} // namespace QWEN3_5VL_NAMESPACE
