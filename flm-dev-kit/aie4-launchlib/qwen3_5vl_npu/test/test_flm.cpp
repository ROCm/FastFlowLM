//===- test_flm.cpp - libqwen3_5vl_npu_aie_next.so as FLM drives it ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Only through FLM's class and the saved-state table; no reference files:
//   test_flm gen     [--prompt 300 --tokens 20]  $PROMPT_IDS's first tokens (ids, whitespace separated), greedy, timings
//   test_flm prefill [--prompt 100]              prefill's logits against decoding the same tokens one by one
//   test_flm state   [--prompt 300 --tail 40]    read / write states as FLM's prefix cache does; checkpoint / restore
//   test_flm grow    [--prompt 4000 --tail 120]  update_max_length mid-conversation
//   test_flm multiturn [--prompt 300 --gen 8 --tail 60]  turn 1, checkpoint, forward() tokens, turn 2 on the live
//                                                         context, against one prefill of all of it (flm run's path)
//   test_flm image   $PROMPT_IDS (with the image pad ids), $PIXELS (bf16 [gh gw][1536]), $GRID "gh gw": greedy ids
// CONTEXT=N: the context (default 8192, grow 4096). MODEL_DIR: config.json and the aie_next model.q4nx.
// Numerics against the upstream model are a separate check (a CPU model of the ops, see CLAUDE.md).
//
//===----------------------------------------------------------------------===//

#include "models/qwen3_5vl/aie_next/qwen3_5vl_npu.hpp"
#include "qwen3_5vl_spec.hpp"

#include <xrt/xrt_device.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>

static std::string model_dir() {
  const char *env = std::getenv("MODEL_DIR");
  if (!env || !*env)
    throw std::runtime_error("set MODEL_DIR (config.json + model.q4nx)");
  return env;
}
static int arg(int argc, char **argv, const char *key, int dflt) {
  for (int i = 2; i + 1 < argc; ++i)
    if (std::string(argv[i]) == key)
      return std::atoi(argv[i + 1]);
  return dflt;
}
static float bf(bf16 v) {
  uint16_t h;
  std::memcpy(&h, &v, 2);
  const uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
using logits_t = std::vector<bf16>;
static logits_t copy(buffer<bf16> l) { return logits_t(l.data(), l.data() + VOCAB); }
static int argmax(const logits_t &l) {
  int b = 0;
  for (size_t i = 1; i < l.size(); ++i)
    if (bf(l[i]) > bf(l[b])) b = (int)i;
  return b;
}
/// cos of two logit rows and whether they are bit-exact
static bool report(const char *what, const logits_t &got, const logits_t &want) {
  double gw = 0, gg = 0, ww = 0;
  for (size_t i = 0; i < got.size(); ++i)
    gw += (double)bf(got[i]) * bf(want[i]), gg += (double)bf(got[i]) * bf(got[i]), ww += (double)bf(want[i]) * bf(want[i]);
  const bool same = std::memcmp(got.data(), want.data(), got.size() * 2) == 0;
  const double cos = gw / std::sqrt(gg * ww + 1e-30);
  std::printf("%-45s cos %.6f argmax %d / %d %s\n", what, cos, argmax(got), argmax(want), same ? "bit-exact" : "differ");
  return cos > 0.99 && argmax(got) == argmax(want);
}

int main(int argc, char **argv) {
  const std::string mode = argc > 1 ? argv[1] : "gen";
  LM_Config config;
  config.model_path = model_dir();
  config.model_name = "qwen3_5vl";
  std::ifstream config_file(model_dir() + "/config.json");
  config._json_config = nlohmann::json::parse(config_file);
  xrt::device device(0);
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  qwen3_5vl_npu model(config, &device, std::getenv("CONTEXT") ? std::atoi(std::getenv("CONTEXT")) : mode == "grow" ? 4096 : 8192);
  {
    Q4NX q4nx(model_dir());
    model.load_weights(q4nx);
  }
  std::printf("engine up: %.1f s\n", std::chrono::duration<double>(clk::now() - t0).count());
  bool ok = true;
  std::mt19937 random(17);
  auto tokens = [&](int n) {
    std::vector<int> v(n);
    for (int &t : v) t = (int)(random() % (VOCAB - 1000));
    return v;
  };

  if (mode == "gen") {
    const int n = arg(argc, argv, "--prompt", 300), steps = arg(argc, argv, "--tokens", 20);
    std::vector<int> ids;
    std::ifstream ids_file(std::getenv("PROMPT_IDS") ? std::getenv("PROMPT_IDS") : "prompt_ids.txt");
    for (int id; ids_file >> id && (int)ids.size() < n;)
      ids.push_back(id);
    if (ids.empty()) throw std::runtime_error("gen: no prompt ids ($PROMPT_IDS)");
    const int prompt_length = (int)ids.size();
    for (int rep = 0; rep < 2; ++rep) { // the second run is warm
      model.clear_context();
      t0 = clk::now();
      int next = argmax(copy(model.prefill(ids)));
      const double pre = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      std::vector<int> out = {next};
      t0 = clk::now();
      for (int t = 1; t < steps; ++t)
        out.push_back(next = argmax(copy(model.forward(next))));
      const double dec = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      std::printf("prefill %d: %.1f ms (%.0f tok/s); decode %d: %.2f ms a token; context %d\n", prompt_length, pre,
                  prompt_length / pre * 1e3, steps - 1, dec / (steps - 1), model.get_current_context_length());
      if (rep) {
        std::printf("ids:");
        for (int id : out) std::printf(" %d", id);
        std::printf("\n");
      }
    }
  } else if (mode == "prefill") {
    // one prefill (chunks + decoded tail) against every token decoded: the two graphs agree
    const std::vector<int> prompt = tokens(arg(argc, argv, "--prompt", 100));
    model.clear_context();
    std::vector<int> ids = prompt;
    const logits_t chunked = copy(model.prefill(ids)), chunked_next = copy(model.forward(6000));
    model.clear_context();
    logits_t decoded;
    for (int id : prompt) decoded = copy(model.forward(id));
    ok &= report("logits, prefill vs decode", chunked, decoded);
    ok &= report("logits, next decode", chunked_next, copy(model.forward(6000)));
  } else if (mode == "state") {
    const int pn = arg(argc, argv, "--prompt", 300), tn = arg(argc, argv, "--tail", 40);
    std::vector<int> prompt = tokens(pn), tail = tokens(tn), other = tokens(200);
    const flm_state_api *api = qwen3_5vl_state_api(static_cast<causal_lm *>(&model));
    if (!api) throw std::runtime_error("no state table");
    void *engine = static_cast<causal_lm *>(&model);
    // the reference: prompt, tail and two tokens from a cleared context
    model.clear_context();
    model.prefill(prompt);
    const logits_t want_tail = copy(model.prefill(tail)), want_next = copy(model.forward(6000)),
                   want_after = copy(model.forward(6001));
    // the prompt's state, other tokens over it (and past it), the state back
    model.clear_context();
    model.prefill(prompt);
    flm_state *head = api->state_new(engine);
    ok &= api->state_read(engine, head, 0) == pn;
    model.prefill(other);
    for (int t = 0; t < 4; ++t) model.forward(5000 + t);
    ok &= api->state_write(engine, head) == pn && model.get_current_context_length() == pn;
    ok &= report("logits, tail after write_state", copy(model.prefill(tail)), want_tail);
    ok &= report("logits, next token", copy(model.forward(6000)), want_next);
    // a state of the tail's rows only: back over a cleared context after the head's rows
    flm_state *rest = api->state_new(engine);
    const int length = pn + tn + 1;
    ok &= api->state_read(engine, rest, pn) == length && api->state_kv_from(rest) == pn;
    model.clear_context();
    ok &= api->state_write_kv(engine, head) == pn;
    ok &= api->state_write(engine, rest) == length;
    ok &= report("logits, after write_state_kv + write_state", copy(model.forward(6001)), want_after);
    api->state_free(head);
    api->state_free(rest);
    // checkpoint / restore as FLM's insert and generate use them
    model.clear_context();
    model.prefill(prompt);
    ok &= model.checkpoint() == pn;
    for (int t = 0; t < 5; ++t) model.forward(7000 + t);
    ok &= model.restore() == pn;
    ok &= report("logits, tail after checkpoint / restore", copy(model.prefill(tail)), want_tail);
  } else if (mode == "multiturn") {
    // flm run / serve: prefill turn 1, checkpoint, generate with forward(), then prefill turn 2 on the same context
    const int pn = arg(argc, argv, "--prompt", 300), gn = arg(argc, argv, "--gen", 8), tn = arg(argc, argv, "--tail", 60);
    const std::vector<int> turn1 = tokens(pn), turn2 = tokens(tn);
    model.clear_context();
    std::vector<int> ids = turn1;
    int next = argmax(copy(model.prefill(ids)));
    ok &= model.checkpoint() == pn;
    std::vector<int> all = turn1;
    for (int t = 0; t < gn; ++t) {
      all.push_back(next);
      next = argmax(copy(model.forward(next)));
    }
    ids = turn2;
    const logits_t live = copy(model.prefill(ids));
    all.insert(all.end(), turn2.begin(), turn2.end());
    model.clear_context();
    const logits_t once = copy(model.prefill(all));
    ok &= report("logits, turn 2 on the live context vs once", live, once);
  } else if (mode == "image") {
    std::vector<int> ids;
    std::ifstream ids_file(std::getenv("PROMPT_IDS") ? std::getenv("PROMPT_IDS") : "prompt_ids.txt");
    for (int id; ids_file >> id;)
      ids.push_back(id);
    int gh = 0, gw = 0;
    std::sscanf(std::getenv("GRID") ? std::getenv("GRID") : "", "%d %d", &gh, &gw);
    std::ifstream pixels_file(std::getenv("PIXELS") ? std::getenv("PIXELS") : "", std::ios::binary);
    qwen3_5vl_image_payload_t payload;
    payload.images.resize(1);
    payload.images[0].grid_h = gh;
    payload.images[0].grid_w = gw;
    payload.num_images = 1;
    payload._data__processed.resize((size_t)gh * gw * 1536);
    pixels_file.read(reinterpret_cast<char *>(payload._data__processed.data()), payload._data__processed.size() * 2);
    if (ids.empty() || !gh || !pixels_file) throw std::runtime_error("image: set PROMPT_IDS, PIXELS and GRID");
    const int steps = arg(argc, argv, "--tokens", 40);
    for (int rep = 0; rep < 2; ++rep) {
      model.clear_context();
      t0 = clk::now();
      int next = argmax(copy(model.prefill(ids, &payload)));
      const double pre = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      std::vector<int> out = {next};
      for (int t = 1; t < steps; ++t)
        out.push_back(next = argmax(copy(model.forward(next))));
      std::printf("image %d x %d patches, prompt %zu tokens: prefill (tower included) %.1f ms\n", gh, gw, ids.size(), pre);
      if (rep) {
        std::printf("ids:");
        for (int id : out) std::printf(" %d", id);
        std::printf("\n");
      }
    }
  } else if (mode == "grow") {
    const int pn = arg(argc, argv, "--prompt", 4000), tn = arg(argc, argv, "--tail", 120);
    std::vector<int> prompt = tokens(pn), tail = tokens(tn);
    // the prompt, 3 tokens, [grown], 3 tokens, the tail, 1 token: the logits of each step after the prompt
    auto steps = [&](bool grow) {
      std::vector<logits_t> out;
      model.clear_context();
      model.prefill(prompt);
      for (int t = 0; t < 3; ++t) out.push_back(copy(model.forward(5000 + t)));
      if (grow) model.update_max_length(8192);
      for (int t = 3; t < 6; ++t) out.push_back(copy(model.forward(5000 + t)));
      out.push_back(copy(model.prefill(tail)));
      out.push_back(copy(model.forward(6000)));
      return out;
    };
    const std::vector<logits_t> grown = steps(true);
    const std::vector<logits_t> fresh = steps(false);
    for (size_t i = 0; i < grown.size(); ++i)
      ok &= report(("logits, step " + std::to_string(i)).c_str(), grown[i], fresh[i]);
  }
  std::printf("%s: %s\n", mode.c_str(), ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
