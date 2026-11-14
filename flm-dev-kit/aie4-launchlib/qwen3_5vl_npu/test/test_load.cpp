//===- test_load.cpp - libqwen3_5vl_npu_aie_next.so loaded as flm loads it -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// flm loads the family's aie2p library first (RTLD_GLOBAL), then this one
// (RTLD_LOCAL) and calls its flm_engine_create. Both define qwen3_5vl_npu and
// qwen3_5vl_state_api: this library's engine and state table must still be its
// own (-Bsymbolic, exports.map).
//   test_load <aie2p lib> <this lib>    MODEL_DIR: config.json + model.q4nx; $PROMPT_IDS: ids
// Checks: the prompt's greedy tokens, state_estimate_bytes > 0, state_read's
// length, and a state_write round trip (the next token's logits bit-exact).
//
//===----------------------------------------------------------------------===//

#include "models/qwen3_5vl/aie_next/qwen3_5vl_npu.hpp"
#include "qwen3_5vl_spec.hpp"

#include <xrt/xrt_device.h>

#include <dlfcn.h>

#include <cstring>
#include <fstream>

using create_fn = causal_lm *(*)(const LM_Config *, xrt::device *, int, const flm_state_api **);

static int argmax(buffer<bf16> logits, std::vector<uint16_t> *copy = nullptr) {
  const uint16_t *bits = reinterpret_cast<const uint16_t *>(logits.data());
  if (copy)
    copy->assign(bits, bits + VOCAB);
  int best = 0;
  auto value = [&](int i) {
    const uint32_t u = (uint32_t)bits[i] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  for (int i = 1; i < VOCAB; ++i)
    if (value(i) > value(best))
      best = i;
  return best;
}

static int run(int argc, char **argv);
int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception &error) {
    std::printf("load: FAIL (%s)\n", error.what());
    return 1;
  }
}

static int run(int argc, char **argv) {
  if (argc < 3 || !std::getenv("MODEL_DIR"))
    throw std::runtime_error("usage: MODEL_DIR=... test_load <aie2p lib> <aie_next lib>");
  const std::string model_dir = std::getenv("MODEL_DIR");
  if (!dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL))
    std::printf("aie2p library not loaded (%s): the test still runs, without the clash\n", dlerror());
  void *library = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
  if (!library)
    throw std::runtime_error(dlerror());
  auto create = reinterpret_cast<create_fn>(dlsym(library, "flm_engine_create"));
  if (!create)
    throw std::runtime_error("no flm_engine_create");

  LM_Config config;
  config.model_path = model_dir;
  config.model_name = "qwen3_5vl";
  std::ifstream config_file(model_dir + "/config.json");
  config._json_config = nlohmann::json::parse(config_file);
  xrt::device device(0);
  const flm_state_api *api = nullptr;
  causal_lm *engine = create(&config, &device, 8192, &api);
  {
    Q4NX q4nx(model_dir);
    engine->load_weights(q4nx);
  }
  std::vector<int> ids;
  std::ifstream ids_file(std::getenv("PROMPT_IDS") ? std::getenv("PROMPT_IDS") : "prompt_ids.txt");
  for (int id; ids_file >> id;)
    ids.push_back(id);
  bool ok = api != nullptr && !ids.empty();
  if (!ok)
    throw std::runtime_error("no state table or no prompt ids");

  engine->clear_context();
  int next = argmax(engine->prefill(ids));
  std::printf("ids: %d", next);
  for (int t = 0; t < 15; ++t)
    std::printf(" %d", next = argmax(engine->forward(next)));
  std::printf("\n");

  // the prompt's state, other tokens over it, the state back: the next logits as before
  engine->clear_context();
  engine->prefill(ids);
  flm_state *state = api->state_new(engine);
  const size_t estimate = api->state_estimate_bytes(state, (int)ids.size(), 0);
  const int read = api->state_read(engine, state, 0);
  std::vector<uint16_t> want, got;
  argmax(engine->forward(1000), &want);
  for (int t = 0; t < 5; ++t)
    engine->forward(2000 + t);
  const int written = api->state_write(engine, state);
  argmax(engine->forward(1000), &got);
  api->state_free(state);
  const bool same = want == got;
  std::printf("state_estimate_bytes %zu, state_read %d (prompt %zu), state_write %d, next logits %s\n", estimate, read,
              ids.size(), written, same ? "bit-exact" : "differ");
  ok &= estimate > 0 && read == (int)ids.size() && written == read && same;
  delete engine;
  std::printf("load: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
