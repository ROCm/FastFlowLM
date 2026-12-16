//===- qwen3_5vl_npu.cpp - the engine as FLM's qwen3_5vl_npu ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// libqwen3_5vl_npu_aie4.so for FastFlowLM: the class FLM's header declares
// (aie4-launchlib/include/models/qwen3_5vl/flm/aie4/qwen3_5vl_npu.hpp), the saved-state table
// and FLM's entry point. One library serves Qwen3.5-2B and -4B: the constructor picks
// the size whose hidden_size config.json has (qwen3_5vl_size.cpp, built once a size)
// and every call goes to it.
// The context is rounded to a power of 2 (4k..128k) and grown keeping the K/V
// rows. The size's op packages (the array programs) are read at run time from
// images/<its FLM folder name>/ in FLM's share directory, found as FLM finds its
// xclbins (next to the executable, then ../share/flm, then $FLM_XCLBIN_PATH),
// else next to this .so; $QWEN3_5VL_NPU_PACKAGE overrides them all.
//
//===----------------------------------------------------------------------===//

#include "qwen3_5vl_engine.hpp"
#include "qwen3_5vl_spec.hpp" // the numbers both sizes share

#include "npu_utils/aie4/npu_utils.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstring>
#include <filesystem>

namespace {
constexpr int kMinContext = 4096, kMaxContext = 131072;

/// The context the caches are sized for, for a request of `length` tokens: a power of 2 from kMinContext to kMaxContext.
int context_capacity(int64_t length) {
  if (length > kMaxContext)
    header_print("WARNING", "a context of " << length << " tokens asked for; the engine takes up to " << kMaxContext);
  int capacity = kMinContext;
  while (capacity < length && capacity < kMaxContext)
    capacity *= 2;
  return capacity;
}

/// A size's op packages: $QWEN3_5VL_NPU_PACKAGE, else images/<images_name> where FLM finds its xclbins, else beside this .so.
std::string find_package(const char *images_name) {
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
    const fs::path images = fs::path("images") / images_name;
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
  throw std::runtime_error(std::string("qwen3_5vl_npu: no op packages (images/") + images_name + ") at " + tried +
                           " (set QWEN3_5VL_NPU_PACKAGE)");
}

} // namespace

struct qwen3_5vl_npu::Impl {
  std::unique_ptr<qwen3_5vl_engine> engine; // the size config.json names
  std::unique_ptr<qwen3_5vl_saved_state> checkpoint;
  std::string weights_path; // <model folder>/model.q4nx, the file Q4NX opens
};

// -- the FLM-facing class ----------------------------------------------------------

qwen3_5vl_npu::qwen3_5vl_npu(LM_Config config, xrt::device *device, int MAX_L) {
  if (!device)
    throw std::invalid_argument("qwen3_5vl_npu needs the frontend's device");
  // the size whose hidden_size config.json has (each checks the other numbers)
  std::unique_ptr<qwen3_5vl_engine> engine = qwen3_5vl_2b::create(config, *device, context_capacity(MAX_L));
  if (!engine)
    engine = qwen3_5vl_4b::create(config, *device, context_capacity(MAX_L));
  if (!engine)
    throw std::runtime_error("config: hidden_size is not a size this engine serves (Qwen3.5-2B, -4B)");
  // the frontend's image preprocessing reads these fields
  load_vision_preprocess_parameters(config);
  if ((int)QWEN3_5_PATCH_SIZE != qwen3_5vl_spec::vision::patch_size ||
      (int)QWEN3_5_MERGE_SIZE != qwen3_5vl_spec::vision::spatial_merge_size)
    header_print("WARNING", "config.json vision_config has no QWEN3_5_* preprocessing keys: images will not work");
  _impl = new Impl{std::move(engine), nullptr, config.model_path + "/model.q4nx"};
}

qwen3_5vl_npu::~qwen3_5vl_npu() { delete _impl; }

// FastFlowLM's Q4NX has no path(): the weights come from the model folder config.json named
void qwen3_5vl_npu::load_weights(Q4NX &) {
  _impl->engine->load_weights(_impl->weights_path, find_package(_impl->engine->images_name()));
}

buffer<bf16> qwen3_5vl_npu::forward(int token) { return _impl->engine->forward(token); }

buffer<bf16> qwen3_5vl_npu::prefill(std::vector<int> &ids, void *payload) {
  try {
    return _impl->engine->prefill(ids, static_cast<const qwen3_5vl_image_payload_t *>(payload));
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
  const int capacity = context_capacity(MAX_L);
  if (capacity <= _impl->engine->max_length()) {
    header_print("FLM", "New length is shorter than the current length, no need to update!");
    return;
  }
  _impl->engine->grow(capacity);
  if (_impl->engine->loaded())
    header_print("FLM", "Context grown to " << capacity << " tokens; the KV caches keep their rows");
}

void qwen3_5vl_npu::clear_context() { _impl->engine->clear(); }

int qwen3_5vl_npu::get_current_context_length() { return _impl->engine->length(); }

int qwen3_5vl_npu::checkpoint() {
  Impl &npu = *_impl;
  if (!npu.engine->loaded())
    return -1;
  if (!npu.checkpoint)
    npu.checkpoint = npu.engine->new_state();
  // no K and V rows (those past the checkpoint are overwritten later); the recurrent state whole
  return npu.engine->save(*npu.checkpoint, npu.engine->length());
}

int qwen3_5vl_npu::restore() {
  Impl &npu = *_impl;
  if (!npu.engine->loaded() || !npu.checkpoint)
    return -1;
  const int length = npu.engine->restore(*npu.checkpoint);
  if (length < 0)
    header_print("FLM", "No valid state to write");
  return length;
}

buffer<bf16> qwen3_5vl_npu::get_k_cache(int layer_idx, int idx) { return _impl->engine->cache_row(layer_idx, idx, "k"); }

buffer<bf16> qwen3_5vl_npu::get_v_cache(int layer_idx, int idx) { return _impl->engine->cache_row(layer_idx, idx, "v"); }

// -- the saved-state table (flm_state_api.h) ---------------------------------------

extern "C" const flm_state_api *qwen3_5vl_state_api(void *engine) {
  // the frontend's causal_lm *: this class's size engine, once its weights are loaded
  static constexpr auto engine_of = [](void *handle) -> qwen3_5vl_engine * {
    auto *npu = dynamic_cast<qwen3_5vl_npu *>(static_cast<causal_lm *>(handle));
    return npu && npu->_impl->engine->loaded() ? npu->_impl->engine.get() : nullptr;
  };
  static constexpr auto state_of = [](const flm_state *state) {
    return reinterpret_cast<const qwen3_5vl_saved_state *>(state);
  };
  static const flm_state_api api = {
      FLM_STATE_API_VERSION,
      sizeof(flm_state_api),
      [](void *handle) -> flm_state * {
        qwen3_5vl_engine *size = engine_of(handle);
        return size ? reinterpret_cast<flm_state *>(size->new_state().release()) : nullptr;
      },
      [](flm_state *state) { delete reinterpret_cast<qwen3_5vl_saved_state *>(state); },
      [](void *handle, flm_state *state, int kv_from) -> int {
        qwen3_5vl_engine *size = engine_of(handle);
        return size && state ? size->save(*reinterpret_cast<qwen3_5vl_saved_state *>(state), kv_from) : -1;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_5vl_engine *size = engine_of(handle);
        if (!size || !state)
          return -1;
        const int length = size->restore(*state_of(state));
        if (length < 0)
          header_print("FLM", "No valid state to write");
        return length;
      },
      [](void *handle, const flm_state *state) -> int {
        qwen3_5vl_engine *size = engine_of(handle);
        return size && state ? size->restore_kv(*state_of(state)) : -1;
      },
      [](const flm_state *state) -> int { return state_of(state)->context_length; },
      [](const flm_state *state) -> int { return state_of(state)->kv_from; },
      [](const flm_state *state, int length, int from) -> size_t {
        return state_of(state)->fixed_bytes + (length > from ? (size_t)(length - from) : 0) * state_of(state)->row_bytes;
      },
  };
  // flm asks at flm_engine_create, before load_weights: answer for the class; each entry checks the engine
  return dynamic_cast<qwen3_5vl_npu *>(static_cast<causal_lm *>(engine)) ? &api : nullptr;
}

// -- FLM's entry point (flm_backend.hpp's create_next_engine) ----------------------

// One flm runs the aie2p engine it links, or on aie4 silicon this one, loaded
// at run time (dlopen lib<engine>_aie4): the engine on the frontend's device,
// and its own saved-state table.
extern "C" causal_lm *flm_engine_create(const LM_Config *config, xrt::device *device, int max_length,
                                        const flm_state_api **state_api) {
  auto *engine = new qwen3_5vl_npu(*config, device, max_length);
  *state_api = qwen3_5vl_state_api(static_cast<causal_lm *>(engine));
  return engine;
}
