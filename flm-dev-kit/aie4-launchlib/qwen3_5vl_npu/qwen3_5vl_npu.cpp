//===- qwen3_5vl_npu.cpp - the engine as FLM's qwen3_5vl_npu ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// libqwen3_5vl_npu_aie_next.so for FastFlowLM: the class FLM's header declares
// (FLM_DLL/include/models/qwen3_5vl/aie_next/qwen3_5vl_npu.hpp), the saved-state table
// and FLM's entry point, on the engine's modules:
//   engine/qwen3_5vl_model.hpp    weights, caches, tables, the npu manager (what the others share)
//   engine/qwen3_5vl_decode.hpp   decoding:   build(), forward(token)
//   engine/qwen3_5vl_prefill.hpp  prefilling: build(), forward(prompt)
//   engine/qwen3_5vl_context.hpp  the context length, M-RoPE offset, checkpoints and saved states
//   engine/qwen3_5vl_vision.hpp   the vision tower: an image's tokens
// prefill() with an image payload runs the tower per image, puts its tokens'
// embeddings in place of the image-token rows and gives them M-RoPE positions
// (t, h, w); text after an image continues at the image's start + its larger
// merged side (HF get_rope_index), kept as the context's rope offset.
// The context is rounded to a power of 2 (4k..128k) and grown keeping the K/V
// rows. The ops' packages (the array programs) are read at run time from
// images/<kImagesName>/ in FLM's share directory, found as FLM finds its
// xclbins (next to the executable, then ../share/flm, then $FLM_XCLBIN_PATH),
// else next to this .so; $QWEN3_5VL_NPU_PACKAGE overrides them all.
//
//===----------------------------------------------------------------------===//

#include "qwen3_5vl_context.hpp"
#include "qwen3_5vl_decode.hpp"
#include "qwen3_5vl_model.hpp"
#include "qwen3_5vl_prefill.hpp"
#include "qwen3_5vl_vision.hpp"

#include "models/qwen3_5vl/aie_next/qwen3_5vl_npu.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <filesystem>
#include <iomanip>

namespace {
/// MODEL: FLM's folder name of the model (its xclbins/images/<name>); the Makefile's IMAGES_NAME.
constexpr const char *kImagesName = "Qwen3.5-2B-NPU2-dev04";
constexpr int kMinContext = 4096, kMaxContext = 131072;
// prompt chunk sizes (each its runlist in the ELF, graph.md section 5); the rest below the smallest is decoded.
const std::vector<int> kChunkSizes = {2048, 1024, 512, 256, 128, 64, 32, 16};

/// The context the caches are sized for, for a request of `length` tokens: a power of 2 from kMinContext to kMaxContext.
int context_capacity(int64_t length) {
  if (length > kMaxContext)
    header_print("WARNING", "a context of " << length << " tokens asked for; the engine takes up to " << kMaxContext);
  int capacity = kMinContext;
  while (capacity < length && capacity < kMaxContext)
    capacity *= 2;
  return capacity;
}

/// The ops' packages: $QWEN3_5VL_NPU_PACKAGE, else images/<kImagesName> where FLM finds its xclbins, else beside this .so.
std::string find_package() {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;
  if (const char *path = std::getenv("QWEN3_5VL_NPU_PACKAGE"); path && *path) {
    candidates.push_back(path);
  } else {
#ifdef _WIN32
    wchar_t module_path[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, module_path, MAX_PATH);
    const fs::path executable_dir = fs::path(module_path).parent_path();
#else
    std::error_code error;
    const fs::path executable_dir = fs::read_symlink("/proc/self/exe", error).parent_path();
#endif
    const fs::path images = fs::path("images") / kImagesName;
    candidates.push_back(executable_dir / images);
    candidates.push_back(executable_dir / "xclbins" / images); // a Windows tree: xclbins/ beside flm.exe
    candidates.push_back(executable_dir / ".." / "share" / "flm" / images);
    if (const char *xclbin_path = std::getenv("FLM_XCLBIN_PATH"); xclbin_path && *xclbin_path)
      candidates.push_back(fs::path(xclbin_path) / images);
#ifdef _WIN32
    HMODULE library = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&qwen3_5vl_state_api), &library);
    GetModuleFileNameW(library, module_path, MAX_PATH);
    candidates.push_back(fs::path(module_path).parent_path() / images);
#else
    Dl_info library{};
    dladdr(reinterpret_cast<void *>(&qwen3_5vl_state_api), &library);
    candidates.push_back(fs::path(library.dli_fname ? library.dli_fname : ".").parent_path() / images);
#endif
  }
  std::string tried;
  for (const fs::path &candidate : candidates) {
    if (fs::is_directory(candidate))
      return candidate.lexically_normal().string();
    tried += (tried.empty() ? "" : ", ") + candidate.lexically_normal().string();
  }
  throw std::runtime_error(std::string("qwen3_5vl_npu: no op packages (images/") + kImagesName + ") at " + tried +
                           " (set QWEN3_5VL_NPU_PACKAGE)");
}

buffer<bf16> to_buffer(const uint16_t *logits) {
  buffer<bf16> out(VOCAB);
  std::memcpy(static_cast<void *>(out.data()), logits, (size_t)VOCAB * 2);
  return out;
}
} // namespace

struct qwen3_5vl_npu::Impl {
  xrt::device *device;
  int max_length;
  // destroyed bottom up: the modules (their runlists in the model's npu manager) before the model
  std::unique_ptr<qwen3_5vl_model> model;
  std::unique_ptr<qwen3_5vl_context> context;
  std::unique_ptr<qwen3_5vl_decoding> decoding;
  std::unique_ptr<qwen3_5vl_prefilling> prefilling;
  std::unique_ptr<qwen3_5vl_vision> vision; // none without vision_weight.q4nx
  std::unique_ptr<qwen3_5vl_saved_state> checkpoint;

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
    if (context->length + count > (size_t)max_length)
      throw std::runtime_error("context longer than the KV cache");
    for (size_t index = 0; index < count; ++index)
      if (ids[index] < 0 || ids[index] >= VOCAB)
        throw std::out_of_range("token id out of range");
  }
};

// -- the FLM-facing class ----------------------------------------------------------

qwen3_5vl_npu::qwen3_5vl_npu(LM_Config config, xrt::device *device, int MAX_L) {
  if (!device)
    throw std::invalid_argument("qwen3_5vl_npu needs the frontend's device");
  // the packages were built for qwen3_5vl_spec's numbers: refuse a checkpoint that differs.
  // flm's config.json is flat; a key missing at the top is read from text_config.
  auto number = [&](const char *key) {
    const double value = config.get<double>(key, -1.0);
    return value != -1.0 ? value : cfg_get<double>(config.sub("text_config"), key, -1.0);
  };
  auto expect = [&](const char *key, double value) {
    if ((float)number(key) != (float)value)
      throw std::runtime_error(std::string("config: unexpected ") + key);
  };
  namespace spec = qwen3_5vl_spec;
  expect("hidden_size", spec::hidden_size);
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
  // the frontend's image preprocessing reads these fields
  load_vision_preprocess_parameters(config);
  if ((int)QWEN3_5_PATCH_SIZE != spec::vision::patch_size || (int)QWEN3_5_MERGE_SIZE != spec::vision::spatial_merge_size)
    header_print("WARNING", "config.json vision_config has no QWEN3_5_* preprocessing keys: images will not work");
  _impl = new Impl{device, context_capacity(MAX_L)};
}

qwen3_5vl_npu::~qwen3_5vl_npu() { delete _impl; }

void qwen3_5vl_npu::load_weights(Q4NX &q4nx) {
  Impl &engine = *_impl;
  const auto start = std::chrono::steady_clock::now();
  engine.vision.reset();
  engine.prefilling.reset();
  engine.decoding.reset();
  engine.context.reset();
  engine.model.reset();
  engine.model = std::make_unique<qwen3_5vl_model>(*engine.device, q4nx.path(), find_package(), engine.max_length);
  engine.context = std::make_unique<qwen3_5vl_context>(*engine.model);
  engine.decoding = std::make_unique<qwen3_5vl_decoding>(*engine.model);
  engine.prefilling = std::make_unique<qwen3_5vl_prefilling>(*engine.model, *engine.decoding, kChunkSizes);
  // the vision tower's weights sit beside model.q4nx
  const std::filesystem::path vision_path = std::filesystem::path(q4nx.path()).parent_path() / "vision_weight.q4nx";
  if (std::filesystem::exists(vision_path))
    engine.vision = std::make_unique<qwen3_5vl_vision>(*engine.model, vision_path.string());
  else
    header_print("FLM", "no vision_weight.q4nx: text only");
  engine.build();
  header_print("FLM", "aie_next engine: weights " << std::fixed << std::setprecision(1) << engine.model->load_seconds
                          << " s, " << engine.model->npu->kernel_count() << " kernels built in "
                          << engine.model->npu->build_ms() << " ms, context " << engine.max_length << ", total "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s");
  engine.context->clear();
}

buffer<bf16> qwen3_5vl_npu::forward(int token) {
  Impl &engine = *_impl;
  engine.check_request(&token, 1);
  const uint16_t *logits = engine.decoding->forward(token, engine.context->length, engine.context->rope_offset);
  engine.context->length++;
  return to_buffer(logits);
}

buffer<bf16> qwen3_5vl_npu::prefill(std::vector<int> &ids, void *payload) {
  Impl &engine = *_impl;
  try {
    engine.check_request(ids.data(), ids.size());
    const int count = (int)ids.size(), position = engine.context->length;
    // the images' tokens: each image's embeddings [gh gw / 4][D], in prompt order
    const auto *images = static_cast<const qwen3_5vl_image_payload_t *>(payload);
    std::vector<std::vector<uint16_t>> embeddings;
    int skip = 0; // image tokens of the payload already in the context (a prefix-cache hit inside an image)
    if (images && !images->images.empty()) {
      if (!engine.vision)
        throw std::runtime_error("an image, but no vision_weight.q4nx");
      constexpr size_t patch_values = qwen3_5vl_spec::vision::patch_dim;
      size_t pixels_at = 0;
      int tokens = 0;
      for (const qwen3_5vl_image_t &image : images->images) {
        const size_t patches = (size_t)image.grid_h * image.grid_w;
        if ((pixels_at + patches) * patch_values > images->_data__processed.size())
          throw std::invalid_argument("image payload: fewer pixels than its grids");
        embeddings.emplace_back(patches / qwen3_5vl_spec::vision::merge_rows * D);
        engine.vision->forward(reinterpret_cast<const uint16_t *>(images->_data__processed.data()) + pixels_at * patch_values,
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
    int rope_offset = engine.context->rope_offset, image = 0, at = skip, start = 0;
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
    const uint16_t *logits = engine.prefilling->forward(ids.data(), count, position, rope.data(), rows.data());
    engine.context->length += count;
    engine.context->rope_offset = rope_offset;
    return to_buffer(logits);
  } catch (const std::exception &error) {
    header_print("FLM", error.what());
    throw;
  }
}

// the position lives on the device (the pos block, written per call): nothing to regenerate
void qwen3_5vl_npu::set_context_length(int) {}

/// Grows the K and V caches to a longer context, keeping their rows: the
/// conversation goes on. A shorter context changes nothing.
void qwen3_5vl_npu::update_max_length(uint32_t MAX_L) {
  Impl &engine = *_impl;
  const int capacity = context_capacity(MAX_L);
  if (capacity <= engine.max_length) {
    header_print("FLM", "New length is shorter than the current length, no need to update!");
    return;
  }
  engine.max_length = capacity;
  if (!engine.model)
    return; // the weights are not loaded yet: the caches are made for it then
  engine.model->resize(capacity);
  engine.build();
  header_print("FLM", "Context grown to " << engine.max_length << " tokens; the KV caches keep their rows");
}

void qwen3_5vl_npu::clear_context() {
  if (_impl->context)
    _impl->context->clear();
}

int qwen3_5vl_npu::get_current_context_length() { return _impl->context ? _impl->context->length : 0; }

int qwen3_5vl_npu::checkpoint() {
  Impl &engine = *_impl;
  if (!engine.context)
    return -1;
  if (!engine.checkpoint)
    engine.checkpoint = engine.context->new_state();
  // no K and V rows (those past the checkpoint are overwritten later); the recurrent state whole
  return engine.context->save(*engine.checkpoint, engine.context->length);
}

int qwen3_5vl_npu::restore() {
  Impl &engine = *_impl;
  if (!engine.context || !engine.checkpoint)
    return -1;
  const int length = engine.context->restore(*engine.checkpoint);
  if (length < 0)
    header_print("FLM", "No valid state to write");
  return length;
}

buffer<bf16> qwen3_5vl_npu::get_k_cache(int layer_idx, int idx) {
  Impl &engine = *_impl;
  buffer<bf16> out(DKV);
  if (engine.context && layer_idx >= 0 && layer_idx < LAYERS && idx >= 0 && idx < engine.max_length)
    std::memcpy(static_cast<void *>(out.data()), engine.context->cache_row(layer_idx, idx, "k").data(), DKV * 2);
  return out;
}

buffer<bf16> qwen3_5vl_npu::get_v_cache(int layer_idx, int idx) {
  Impl &engine = *_impl;
  buffer<bf16> out(DKV);
  if (engine.context && layer_idx >= 0 && layer_idx < LAYERS && idx >= 0 && idx < engine.max_length)
    std::memcpy(static_cast<void *>(out.data()), engine.context->cache_row(layer_idx, idx, "v").data(), DKV * 2);
  return out;
}

// -- the saved-state table (flm_state_api.h) ---------------------------------------

extern "C" const flm_state_api *qwen3_5vl_state_api(void *engine) {
  // the frontend's causal_lm *: the context of this class's engine, once its weights are loaded
  static constexpr auto context_of = [](void *handle) -> qwen3_5vl_context * {
    auto *npu = dynamic_cast<qwen3_5vl_npu *>(static_cast<causal_lm *>(handle));
    return npu ? npu->_impl->context.get() : nullptr;
  };
  static constexpr auto state_of = [](const flm_state *state) {
    return reinterpret_cast<const qwen3_5vl_saved_state *>(state);
  };
  static const flm_state_api api = {
      FLM_STATE_API_VERSION,
      sizeof(flm_state_api),
      [](void *handle) -> flm_state * {
        qwen3_5vl_context *context = context_of(handle);
        return context ? reinterpret_cast<flm_state *>(context->new_state().release()) : nullptr;
      },
      [](flm_state *state) { delete reinterpret_cast<qwen3_5vl_saved_state *>(state); },
      [](void *handle, flm_state *state, int kv_from) -> int {
        qwen3_5vl_context *context = context_of(handle);
        return context && state ? context->save(*reinterpret_cast<qwen3_5vl_saved_state *>(state), kv_from) : -1;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_5vl_context *context = context_of(handle);
        if (!context || !state)
          return -1;
        const int length = context->restore(*state_of(state));
        if (length < 0)
          header_print("FLM", "No valid state to write");
        return length;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_5vl_context *context = context_of(handle);
        return context && state ? context->restore_kv(*state_of(state)) : -1;
      },
      [](const flm_state *state) -> int { return state_of(state)->context_length; },
      [](const flm_state *state) -> int { return state_of(state)->kv_from; },
      [](const flm_state *state, int length, int from) -> size_t {
        return state_of(state)->fixed_bytes + (length > from ? (size_t)(length - from) : 0) * state_of(state)->row_bytes;
      },
  };
  // flm asks at flm_engine_create, before load_weights: answer for the class; each entry checks the context
  return dynamic_cast<qwen3_5vl_npu *>(static_cast<causal_lm *>(engine)) ? &api : nullptr;
}

// -- FLM's entry point (flm_backend.hpp's create_next_engine) ----------------------

// One flm runs the aie2p engine it links, or on aie_next silicon this one, loaded
// at run time (dlopen lib<engine>_aie_next): the engine on the frontend's device,
// and its own saved-state table.
extern "C" causal_lm *flm_engine_create(const LM_Config *config, xrt::device *device, int max_length,
                                        const flm_state_api **state_api) {
  auto *engine = new qwen3_5vl_npu(*config, device, max_length);
  *state_api = qwen3_5vl_state_api(static_cast<causal_lm *>(engine));
  return engine;
}
