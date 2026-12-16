//===- qwen3_6_moe_npu.cpp - the engine as FLM's qwen3_6_moe_npu -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// libqwen3_6_moe_npu_aie4.so for FastFlowLM: the class FLM's header declares
// (aie4-launchlib/include/models/qwen3_6_moe/flm/aie4/qwen3_6_moe_npu.hpp), the
// saved-state table and the soft-register table, on the engine's modules:
//   engine/qwen3_6_moe_model.hpp    weights, caches, tables, the npu manager (what the others share)
//   engine/qwen3_6_moe_decode.hpp   decoding:   build(), forward(token)
//   engine/qwen3_6_moe_prefill.hpp  prefilling: build(), forward(prompt, images)
//   engine/qwen3_6_moe_vision.hpp   vision:     build(), forward(image)
//   engine/qwen3_6_moe_context.hpp  the context length, checkpoints and saved states
// The context is rounded to a power of 2 (4k..128k) and grown keeping the K/V
// rows. The apps' packages (the array programs) are read at run time from
// images/Qwen3.6-35B-A3B-dev04/ in FLM's share directory, found as FLM finds its
// xclbins (next to the executable, then ../share/flm, then $FLM_XCLBIN_PATH),
// else next to this .so; $QWEN3_6_MOE_NPU_PACKAGE overrides them all.
//
//===----------------------------------------------------------------------===//

#include "qwen3_6_moe_context.hpp"
#include "qwen3_6_moe_decode.hpp"
#include "qwen3_6_moe_model.hpp"
#include "qwen3_6_moe_prefill.hpp"
#include "qwen3_6_moe_vision.hpp"

#include "models/qwen3_6_moe/flm/aie4/qwen3_6_moe_npu.hpp"
#include "models/qwen3_6_moe/flm/aie4/qwen3_6_moe_registers.h"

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
#include <mutex>
#include <unordered_map>

namespace {
constexpr int kMinContext = 4096, kMaxContext = 131072;
// prompt chunk sizes (each its runlists in the ELF); the rest below 8 is decoded
// (a token ~18 ms; a chunk of 8 ~100 ms, 16 ~130, 32 ~180)
const std::vector<int> kChunkSizes = {2048, 1024, 512, 128, 32, 16, 8};
// the vision tower's row counts (multiples of 256): patches up to 4096, FLM's default 720-pixel-high images. The ops
// take any row count; each count costs build time and ELF size (its attention has one runlist for each key block count)
const std::vector<int> kVisionRows = {256, 512, 1024, 2048, 4096};

/// The context the caches are sized for, for a request of `length` tokens: a power of 2 from kMinContext to kMaxContext.
int context_capacity(int64_t length) {
  if (length > kMaxContext)
    header_print("WARNING", "a context of " << length << " tokens asked for; the engine takes up to " << kMaxContext);
  int capacity = kMinContext;
  while (capacity < length && capacity < kMaxContext)
    capacity *= 2;
  return capacity;
}

/// The apps' packages: $QWEN3_6_MOE_NPU_PACKAGE, else images/<eng_cfg::kImagesName> where FLM finds its xclbins, else beside this .so.
std::string find_package() {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;
  if (const char *path = std::getenv(eng_cfg::kPackageEnv); path && *path) {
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
    const fs::path images = fs::path("images") / eng_cfg::kImagesName;
    candidates.push_back(executable_dir / images);
    candidates.push_back(executable_dir / "xclbins" / images); // a Windows tree: xclbins/ beside flm.exe
    candidates.push_back(executable_dir / ".." / "share" / "flm" / images);
    if (const char *xclbin_path = std::getenv("FLM_XCLBIN_PATH"); xclbin_path && *xclbin_path)
      candidates.push_back(fs::path(xclbin_path) / images);
#ifdef _WIN32
    HMODULE library = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&qwen3_6_moe_state_api), &library);
    GetModuleFileNameW(library, module_path, MAX_PATH);
    candidates.push_back(fs::path(module_path).parent_path() / images);
#else
    Dl_info library{};
    dladdr(reinterpret_cast<void *>(&qwen3_6_moe_state_api), &library);
    candidates.push_back(fs::path(library.dli_fname ? library.dli_fname : ".").parent_path() / images);
#endif
  }
  std::string tried;
  for (const fs::path &candidate : candidates) {
    if (fs::is_directory(candidate))
      return candidate.lexically_normal().string();
    tried += (tried.empty() ? "" : ", ") + candidate.lexically_normal().string();
  }
  throw std::runtime_error(std::string("qwen3_6_moe_npu: no app packages (images/") + eng_cfg::kImagesName +
                           ") at " + tried + " (set " + eng_cfg::kPackageEnv + ")");
}

buffer<bf16> to_buffer(const uint16_t *logits) {
  buffer<bf16> out(VOCAB);
  std::memcpy(static_cast<void *>(out.data()), logits, (size_t)VOCAB * 2);
  return out;
}
} // namespace

/// The engine's state (the class's Impl, at namespace scope so qwen3_6_moe_register_api can name it).
struct qwen3_6_moe_impl {
  xrt::device *device;
  int max_length;
  std::string weights_path;       // <model folder>/model.q4nx, the file Q4NX opens
  std::string vision_weight_path; // empty: text only
  // destroyed bottom up: the modules (their runlists in the model's npu manager) before the model
  std::unique_ptr<qwen3_6_moe_model> model;
  std::unique_ptr<qwen3_6_moe_context> context;
  std::unique_ptr<qwen3_6_moe_decoding> decoding;
  std::unique_ptr<qwen3_6_moe_prefilling> prefilling;
  std::unique_ptr<qwen3_6_moe_vision> vision;
  std::unique_ptr<qwen3_6_moe_saved_state> checkpoint;
  /// soft registers (qwen3_6_moe_registers.h): all off until its table sets them; FLM's calls never do
  struct soft_registers {
    std::vector<uint16_t> table; // [count][D]: ids [base, base + count)
    int base = 0, count = 0;
    int capture_last = 0;        // prefill(): the last rows' h'
    bool prefill_skip = false, decode_capture = false, decode_skip = false;
    std::vector<uint16_t> hidden; // the captured rows [rows][D]
    std::unique_ptr<qwen3_6_moe_saved_state> snapshot; // reg_snapshot's, apart from checkpoint and FLM's states
  } registers;

  /// Every module's runlists on the model's (new) npu manager, then its one ELF.
  void build() {
    decoding->build();
    prefilling->build();
    if (vision)
      vision->build(*model->npu);
    model->build();
  }

  /// `count` tokens fit after the context, and are in the vocabulary.
  void check_request(const int *ids, size_t count) const {
    if (!model)
      throw std::logic_error("qwen3_6_moe_npu: weights not loaded");
    if (count == 0)
      throw std::invalid_argument("no tokens");
    if (context->length + count > (size_t)max_length)
      throw std::runtime_error("context longer than the KV cache");
    for (size_t index = 0; index < count; ++index)
      if (ids[index] < 0 || ids[index] >= VOCAB)
        throw std::out_of_range("token id out of range");
  }
};

struct qwen3_6_moe_npu::Impl : qwen3_6_moe_impl {};

namespace {
/// Every live engine's Impl, for qwen3_6_moe_register_api (the class header, shared with FLM, names no friend for it).
std::mutex engines_mutex;
std::unordered_map<const qwen3_6_moe_npu *, qwen3_6_moe_impl *> engines;
} // namespace

// -- the FLM-facing class ----------------------------------------------------------

qwen3_6_moe_npu::qwen3_6_moe_npu(LM_Config config, xrt::device *device, int MAX_L) {
  if (!device)
    throw std::invalid_argument("qwen3_6_moe_npu needs the frontend's device");
  auto expect = [&](const char *key, int value) {
    if ((int)config.get<int>(key, -1) != value)
      throw std::runtime_error(std::string("config: unexpected ") + key);
  };
  expect("hidden_size", qwen3_5_spec::hidden_size);
  expect("num_hidden_layers", qwen3_5_spec::num_hidden_layers);
  expect("vocab_size", qwen3_5_spec::vocab_size);
  expect("head_dim", qwen3_5_spec::head_dim);
  expect("num_attention_heads", qwen3_5_spec::num_attention_heads);
  expect("num_key_value_heads", qwen3_5_spec::num_key_value_heads);
  expect("linear_num_key_heads", qwen3_5_spec::linear_num_key_heads);
  expect("linear_num_value_heads", qwen3_5_spec::linear_num_value_heads);
  expect("linear_key_head_dim", qwen3_5_spec::linear_key_head_dim);
  expect("linear_value_head_dim", qwen3_5_spec::linear_value_head_dim);
  expect("linear_conv_kernel_dim", qwen3_5_spec::linear_conv_kernel_dim);
  expect("num_experts", qwen3_5_spec::num_experts);
  expect("num_experts_per_tok", qwen3_5_spec::num_experts_per_tok);
  expect("moe_intermediate_size", qwen3_5_spec::moe_intermediate_size);
  expect("full_attention_interval", qwen3_5_spec::full_attention_interval);
  load_vision_preprocess_parameters(config);
  _impl = new Impl{{device, context_capacity(MAX_L), config.model_path + "/model.q4nx"}};
  {
    const std::lock_guard<std::mutex> lock(engines_mutex);
    engines[this] = _impl;
  }
  if (config.get<bool>("is_vlm", false)) {
    // an absent or empty vision_weight.q4nx (a text-only download) runs text only
    const std::string path = config.get<std::string>("vision_model_weight", "");
    std::error_code error;
    if (std::filesystem::file_size(path, error) > 0 && !error)
      _impl->vision_weight_path = path;
    else
      header_print("FLM", "no vision weights at " << path << ": text only");
  }
}

qwen3_6_moe_npu::~qwen3_6_moe_npu() {
  {
    const std::lock_guard<std::mutex> lock(engines_mutex);
    engines.erase(this);
  }
  delete _impl;
}

// FastFlowLM's Q4NX has no path(): the weights come from the model folder config.json named
void qwen3_6_moe_npu::load_weights(Q4NX &) {
  Impl &engine = *_impl;
  const auto start = std::chrono::steady_clock::now();
  engine.vision.reset();
  engine.prefilling.reset();
  engine.decoding.reset();
  engine.context.reset();
  engine.model.reset();
  engine.model = std::make_unique<qwen3_6_moe_model>(*engine.device, engine.weights_path, find_package(), LAYERS,
                                                     engine.max_length);
  engine.context = std::make_unique<qwen3_6_moe_context>(*engine.model);
  engine.decoding = std::make_unique<qwen3_6_moe_decoding>(*engine.model);
  engine.prefilling = std::make_unique<qwen3_6_moe_prefilling>(*engine.model, *engine.decoding, kChunkSizes);
  if (!engine.vision_weight_path.empty())
    engine.vision = std::make_unique<qwen3_6_moe_vision>(*engine.device, engine.vision_weight_path, kVisionRows);
  engine.build();
  header_print("FLM", "aie4 engine: weights " << std::fixed << std::setprecision(1) << engine.model->load_seconds
                          << " s, " << engine.model->npu->kernel_count() << " kernels built in "
                          << engine.model->npu->build_ms() << " ms, context " << engine.max_length << ", total "
                          << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s");
  engine.context->clear();
}

buffer<bf16> qwen3_6_moe_npu::forward(int token) {
  Impl &engine = *_impl;
  engine.check_request(&token, 1);
  Impl::soft_registers &registers = engine.registers;
  const uint16_t *register_row = token >= registers.base && token < registers.base + registers.count
                                     ? registers.table.data() + (size_t)(token - registers.base) * D
                                     : nullptr;
  const uint16_t *logits = engine.decoding->forward(token, engine.context->length, engine.context->rope_offset,
                                                    register_row, !registers.decode_skip);
  engine.context->length++;
  if (registers.decode_capture) { // the token's h' = bf16(h + moe_out), as the final norm makes it
    arena &activations = engine.decoding->activations;
    activations.sync_from_device("post_attn_norm", ROW_BYTES, ROW_BYTES);
    activations.sync_from_device("moe_out", ROW_BYTES);
    const uint16_t *h = activations.ptr<uint16_t>("post_attn_norm") + D, *moe_out = activations.ptr<uint16_t>("moe_out");
    for (int i = 0; i < D; ++i)
      registers.hidden.push_back(q4kc::float_to_bf16(q4kc::bf16_to_float(h[i]) + q4kc::bf16_to_float(moe_out[i])));
  }
  if (registers.decode_skip)
    return buffer<bf16>();
  return to_buffer(logits);
}

buffer<bf16> qwen3_6_moe_npu::prefill(std::vector<int> &ids, void *payload) {
  Impl &engine = *_impl;
  try {
    engine.check_request(ids.data(), ids.size());
    // each image through the vision tower; prefill puts its tokens in the image tokens' places
    std::vector<qwen3_6_moe_vision::image> images;
    const auto *image_payload = static_cast<const qwen3_6_moe_image_payload_t *>(payload);
    if (image_payload && !image_payload->images.empty()) {
      if (!engine.vision)
        throw std::runtime_error("an image, but no vision tower (vision_model_weight)");
      const auto start = std::chrono::steady_clock::now();
      const uint16_t *pixels = reinterpret_cast<const uint16_t *>(image_payload->_data__processed.data());
      size_t patches = 0; // before this image, in _data__processed
      for (const qwen3_6_moe_image_t &image : image_payload->images) {
        if ((patches + (size_t)image.grid_h * image.grid_w) * qwen3_6_moe_vision::kPatchInput >
            image_payload->_data__processed.size())
          throw std::runtime_error("image payload smaller than its grids");
        images.push_back(engine.vision->forward(pixels + patches * qwen3_6_moe_vision::kPatchInput, image.grid_h,
                                                image.grid_w));
        patches += (size_t)image.grid_h * image.grid_w;
      }
      size_t image_tokens = 0;
      for (const qwen3_6_moe_vision::image &image : images)
        image_tokens += image.tokens;
      const double vision_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      header_print("FLM", "vision: " << images.size() << " image(s), " << image_tokens << " tokens, " << std::fixed
                                     << std::setprecision(1) << vision_ms << " ms");
    }
    // soft registers: table rows for its ids, the last rows' h', no lm_head; none of it unless set
    Impl::soft_registers &registers = engine.registers;
    reg_pass pass{registers.table.data(), registers.base, registers.count};
    if (registers.capture_last) {
      pass.capture = std::min(registers.capture_last, (int)ids.size());
      registers.hidden.assign((size_t)pass.capture * D, 0);
      pass.hidden = registers.hidden.data();
      pass.skip_final = registers.prefill_skip;
    }
    const uint16_t *logits =
        engine.prefilling->forward(ids.data(), (int)ids.size(), engine.context->length, engine.context->rope_offset,
                                   images, registers.count || registers.capture_last ? &pass : nullptr);
    engine.context->length += (int)ids.size();
    if (pass.skip_final)
      return buffer<bf16>();
    return to_buffer(logits);
  } catch (const std::exception &error) {
    header_print("FLM", error.what());
    throw;
  }
}

void qwen3_6_moe_npu::set_context_length(int) {}

/// Grows the K and V caches to a longer context, keeping their rows: the
/// conversation goes on. A shorter context changes nothing.
void qwen3_6_moe_npu::update_max_length(uint32_t MAX_L) {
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

void qwen3_6_moe_npu::clear_context() {
  if (_impl->context)
    _impl->context->clear();
}

int qwen3_6_moe_npu::get_current_context_length() { return _impl->context ? _impl->context->length : 0; }

int qwen3_6_moe_npu::checkpoint() {
  Impl &engine = *_impl;
  if (!engine.context)
    return -1;
  if (!engine.checkpoint)
    engine.checkpoint = engine.context->new_state();
  // no K and V rows: those past the checkpoint are simply overwritten later
  return engine.context->save(*engine.checkpoint, engine.context->length);
}

int qwen3_6_moe_npu::restore() {
  Impl &engine = *_impl;
  if (!engine.context || !engine.checkpoint)
    return -1;
  const int length = engine.context->restore(*engine.checkpoint);
  if (length < 0)
    header_print("FLM", "No valid state to write");
  return length;
}

buffer<bf16> qwen3_6_moe_npu::get_k_cache(int layer_idx, int idx) {
  Impl &engine = *_impl;
  buffer<bf16> out(DK);
  if (engine.context && layer_idx >= 0 && layer_idx < LAYERS && is_attn_layer(layer_idx) && idx >= 0 &&
      idx < engine.max_length)
    std::memcpy(static_cast<void *>(out.data()), engine.context->cache_row(layer_idx, idx, "k").data(), DK * 2);
  return out;
}

buffer<bf16> qwen3_6_moe_npu::get_v_cache(int layer_idx, int idx) {
  Impl &engine = *_impl;
  buffer<bf16> out(DV);
  if (engine.context && layer_idx >= 0 && layer_idx < LAYERS && is_attn_layer(layer_idx) && idx >= 0 &&
      idx < engine.max_length)
    std::memcpy(static_cast<void *>(out.data()), engine.context->cache_row(layer_idx, idx, "v").data(), DV * 2);
  return out;
}

// -- the saved-state table (flm_state_api.h) ---------------------------------------

extern "C" const flm_state_api *qwen3_6_moe_state_api(void *engine) {
  // the frontend's causal_lm *, answered only for this class's, once loaded
  static constexpr auto context_of = [](void *handle) -> qwen3_6_moe_context * {
    auto *npu = dynamic_cast<qwen3_6_moe_npu *>(static_cast<causal_lm *>(handle));
    return npu ? npu->_impl->context.get() : nullptr;
  };
  static constexpr auto state_of = [](const flm_state *state) {
    return reinterpret_cast<const qwen3_6_moe_saved_state *>(state);
  };
  static const flm_state_api api = {
      FLM_STATE_API_VERSION,
      sizeof(flm_state_api),
      [](void *handle) -> flm_state * {
        qwen3_6_moe_context *context = context_of(handle);
        return context ? reinterpret_cast<flm_state *>(context->new_state().release()) : nullptr;
      },
      [](flm_state *state) { delete reinterpret_cast<qwen3_6_moe_saved_state *>(state); },
      [](void *handle, flm_state *state, int kv_from) -> int {
        qwen3_6_moe_context *context = context_of(handle);
        return context && state ? context->save(*reinterpret_cast<qwen3_6_moe_saved_state *>(state), kv_from) : -1;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_6_moe_context *context = context_of(handle);
        if (!context || !state)
          return -1;
        const int length = context->restore(*state_of(state));
        if (length < 0)
          header_print("FLM", "No valid state to write");
        return length;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_6_moe_context *context = context_of(handle);
        return context && state ? context->restore_kv(*state_of(state)) : -1;
      },
      [](const flm_state *state) -> int { return state_of(state)->context_length; },
      [](const flm_state *state) -> int { return state_of(state)->kv_from; },
      [](const flm_state *state, int length, int from) -> size_t {
        return state_of(state)->fixed_bytes + (length > from ? (size_t)(length - from) : 0) * state_of(state)->row_bytes;
      },
  };
  // answered before load_weights too: flm_engine_create asks right after the constructor. A nullptr
  // there left flm on the linked aie2p table, whose dynamic_cast (MSVC compares class names) took
  // this engine and read it as the aie2p class: a random segfault on the first request (2026-11-09).
  return dynamic_cast<qwen3_6_moe_npu *>(static_cast<causal_lm *>(engine)) ? &api : nullptr;
}

// -- the soft-register table (qwen3_6_moe_registers.h) -----------------------------

extern "C" const qwen3_6_moe_register_table *qwen3_6_moe_register_api(void *engine) {
  // the engine's state, once its weights are loaded; nullptr for anything else
  static constexpr auto impl_of = [](void *handle) -> qwen3_6_moe_impl * {
    auto *npu = dynamic_cast<qwen3_6_moe_npu *>(static_cast<causal_lm *>(handle));
    const std::lock_guard<std::mutex> lock(engines_mutex);
    const auto found = npu ? engines.find(npu) : engines.end();
    return found != engines.end() && found->second->model ? found->second : nullptr;
  };
  static const qwen3_6_moe_register_table api = {
      QWEN3_6_MOE_REGISTER_API_VERSION,
      sizeof(qwen3_6_moe_register_table),
      [](void *handle) -> int { return impl_of(handle) ? D : -1; },
      [](void *handle, uint16_t *out) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || !out)
          return -1;
        std::memcpy(out, engine->model->final_norm.ptr("norm"), ROW_BYTES);
        return D;
      },
      [](void *handle, int id, uint16_t *out) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || !out || id < 0 || id >= VOCAB)
          return -1;
        engine->model->embed(id, out);
        return D;
      },
      [](void *handle, const uint16_t *rows, int n, int path, uint16_t *hidden) -> double {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || !rows || !hidden || n < 1 || path < QWEN3_6_MOE_PATH_AUTO || path > QWEN3_6_MOE_PATH_DECODE)
          return -1;
        try {
          const auto start = std::chrono::steady_clock::now();
          if (engine->context->length + n > engine->max_length)
            throw std::runtime_error("context longer than the KV cache");
          // a pass that may decode a row: decode_hidden (no lm_head), built once (a new ELF, as update_max_length)
          if ((path != QWEN3_6_MOE_PATH_PREFILL || n < qwen3_6_moe_prefilling::kConvRows) &&
              !engine->decoding->want_hidden) {
            engine->decoding->want_hidden = true;
            engine->model->resize(engine->max_length);
            engine->build();
          }
          const std::vector<int> ids(n, 0); // never embedded: the pass's rows stand in for every token
          reg_pass pass;
          pass.rows = rows;
          pass.capture = n;
          pass.hidden = hidden;
          pass.skip_final = true;
          pass.path = path;
          engine->prefilling->forward(ids.data(), n, engine->context->length, engine->context->rope_offset, {}, &pass);
          engine->context->length += n;
          return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } catch (const std::exception &error) {
          header_print("FLM", "forward_rows: " << error.what());
          return -1;
        }
      },
      [](void *handle, const uint16_t *rows, int n_rows, int base_id) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || n_rows < 0 || (n_rows && !rows) || base_id < 0 || base_id + n_rows > VOCAB ||
            (qwen3_5_spec::image_token_id >= base_id && qwen3_5_spec::image_token_id < base_id + n_rows))
          return -1;
        engine->registers.table.assign(rows, rows + (size_t)n_rows * D);
        engine->registers.base = base_id;
        engine->registers.count = n_rows;
        return n_rows;
      },
      [](void *handle, int last_n, int skip_lm_head) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || last_n < 0)
          return -1;
        engine->registers.capture_last = last_n;
        engine->registers.prefill_skip = last_n && skip_lm_head;
        engine->registers.hidden.clear();
        return 0;
      },
      [](void *handle, int on, int skip_lm_head) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine)
          return -1;
        try {
          if (on && skip_lm_head && !engine->decoding->want_hidden) { // decode_hidden, built once (forward_rows')
            engine->decoding->want_hidden = true;
            engine->model->resize(engine->max_length);
            engine->build();
          }
        } catch (const std::exception &error) {
          header_print("FLM", "set_decode_capture: " << error.what());
          return -1;
        }
        engine->registers.decode_capture = on;
        engine->registers.decode_skip = on && skip_lm_head;
        engine->registers.hidden.clear();
        return 0;
      },
      [](void *handle, uint16_t *out, int max_rows) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || (max_rows > 0 && !out))
          return -1;
        const int rows = std::min((int)(engine->registers.hidden.size() / D), std::max(max_rows, 0));
        std::memcpy(out, engine->registers.hidden.data(), (size_t)rows * ROW_BYTES);
        return rows;
      },
      [](void *handle) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine)
          return -1;
        if (!engine->registers.snapshot)
          engine->registers.snapshot = engine->context->new_state();
        // no K/V rows: the rows past it are only zeroed back by reg_rewind
        return engine->context->save(*engine->registers.snapshot, engine->context->length);
      },
      [](void *handle) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || !engine->registers.snapshot)
          return -1;
        return engine->context->restore(*engine->registers.snapshot);
      },
      [](void *handle, const uint16_t *row, uint16_t *logits) -> int {
        qwen3_6_moe_impl *engine = impl_of(handle);
        if (!engine || !row || !logits)
          return -1;
        try {
          // the smallest chunk's final program on its last row: rms_add(h = row, moe_out = 0), lm_head
          qwen3_6_moe_prefilling &prefilling = *engine->prefilling;
          const int length = prefilling.chunk_sizes.back();
          arena &activations = prefilling.activations;
          const size_t h_at = (size_t)(2 * length - 1) * ROW_BYTES, moe_at = (size_t)(length - 1) * ROW_BYTES;
          std::memcpy(activations.ptr("post_attn_norm") + h_at, row, ROW_BYTES);
          std::memset(activations.ptr("moe_out") + moe_at, 0, ROW_BYTES);
          activations.sync_to_device("post_attn_norm", ROW_BYTES, h_at);
          activations.sync_to_device("moe_out", ROW_BYTES, moe_at);
          prefilling.final_runlists.at(length)->run_ms();
          activations.sync_from_device("final_logits", (size_t)VOCAB * 2);
          std::memcpy(logits, activations.ptr("final_logits"), (size_t)VOCAB * 2);
          return VOCAB;
        } catch (const std::exception &error) {
          header_print("FLM", "logits_from_hidden: " << error.what());
          return -1;
        }
      },
  };
  return dynamic_cast<qwen3_6_moe_npu *>(static_cast<causal_lm *>(engine)) ? &api : nullptr;
}

// -- FLM's entry point (flm_backend.hpp's create_next_engine) ----------------------

// One flm runs the aie2p engine it links, or on npu3 silicon this one, loaded at
// run time: the engine on the frontend's device, and its own saved-state table.
extern "C" causal_lm *flm_engine_create(const LM_Config *config, xrt::device *device, int max_length,
                                        const flm_state_api **state_api) {
  auto *engine = new qwen3_6_moe_npu(*config, device, max_length);
  *state_api = qwen3_6_moe_state_api(static_cast<causal_lm *>(engine));
  return engine;
}
