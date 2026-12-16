//===- test_flm.cpp - libqwen3_6_moe_npu_aie4.so as FLM drives it ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Only through FLM's class and the saved-state table (the old engine's
// test/bench state / grow checks):
//   test_flm.exe gen   [--prompt 300 --tokens 20]  the prompt of $PROMPT_IDS (default prompt_ids.txt;
//                                                   test/tok.py makes one), greedy tokens, timings
//   test_flm.exe state [--prompt 300 --tail 40]    read / write states as FLM's prefix cache does
//   test_flm.exe grow  [--prompt 4000 --tail 120]  update_max_length mid-conversation
//   test_flm.exe vlm                                a random 32 x 40 image between text: in pieces
//                                                   (checkpoint / restore over it) against one prefill
//   test_flm.exe registers [--prompt 300 --tokens 48 --image 0|1]
//                                                   soft registers (qwen3_6_moe_registers.h): rows = embeddings
//                                                   give the tokens' h' bit for bit (auto, decode, id table);
//                                                   h' through lm_head = the engine's logits; greedy tokens after
//                                                   registers + rewind = without; ms for N = 1, 4, 16, 64
// MODEL_DIR: the model folder (config.json + the npu3 model.q4nx).
//
//===----------------------------------------------------------------------===//

#include "models/qwen3_6_moe/flm/aie4/qwen3_6_moe_npu.hpp"
#include "models/qwen3_6_moe/flm/aie4/qwen3_6_moe_registers.h"

#include <xrt/xrt_device.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <bit>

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
static logits_t copy(buffer<bf16> l) { return logits_t(l.data(), l.data() + 248320); }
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
  config.model_name = "qwen3.6-moe";
  std::ifstream config_file(model_dir() + "/config.json");
  config._json_config = nlohmann::json::parse(config_file);
  if (mode == "vlm" || (mode == "registers" && arg(argc, argv, "--image", 0))) {
    config._json_config["is_vlm"] = true;
    config._json_config["vision_model_weight"] = model_dir() + "/vision_weight.q4nx";
  }
  xrt::device device(0);
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  qwen3_6_moe_npu model(config, &device, mode == "grow" ? 4096 : 8192);
  {
    Q4NX q4nx(model_dir());
    model.load_weights(q4nx);
  }
  std::printf("engine up: %.1f s\n", std::chrono::duration<double>(clk::now() - t0).count());
  bool ok = true;
  std::mt19937 random(17);
  auto tokens = [&](int n) {
    std::vector<int> v(n);
    for (int &t : v) t = (int)(random() % 200000);
    return v;
  };

  if (mode == "gen") {
    const int n = arg(argc, argv, "--prompt", 300), steps = arg(argc, argv, "--tokens", 20);
    std::vector<int> ids;
    std::ifstream ids_file(std::getenv("PROMPT_IDS") ? std::getenv("PROMPT_IDS") : "prompt_ids.txt");
    for (int id; ids_file >> id && (int)ids.size() < n;)
      ids.push_back(id);
    if (ids.empty())
      throw std::runtime_error("gen: no prompt ids ($PROMPT_IDS)");
    for (int rep = 0; rep < 2; ++rep) {
      model.clear_context();
      t0 = clk::now();
      int next = argmax(copy(model.prefill(ids)));
      const double pre = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      std::vector<int> out = {next};
      t0 = clk::now();
      for (int t = 1; t < steps; ++t)
        out.push_back(next = argmax(copy(model.forward(next))));
      const double dec = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      const int prompt_length = (int)ids.size();
      std::printf("prefill %d: %.1f ms (%.0f tok/s); decode %d: %.2f ms a token; context %d\n", prompt_length, pre,
                  prompt_length / pre * 1e3,
                  steps - 1, dec / (steps - 1), model.get_current_context_length());
      if (rep) {
        std::printf("ids:");
        for (int id : out) std::printf(" %d", id);
        std::printf("\n");
      }
    }
    // k cache row 0 of layer 3 is non-zero, layer 0 has none
    const buffer<bf16> k3 = model.get_k_cache(3, 0), k0 = model.get_k_cache(0, 0);
    double s3 = 0, s0 = 0;
    for (int i = 0; i < 512; ++i) s3 += std::fabs(bf(k3[i])), s0 += std::fabs(bf(k0[i]));
    std::printf("get_k_cache: layer 3 row 0 |sum| %.1f, layer 0 %.1f\n", s3, s0);
    ok &= s3 > 0 && s0 == 0;
  } else if (mode == "state") {
    const int pn = arg(argc, argv, "--prompt", 300), tn = arg(argc, argv, "--tail", 40);
    std::vector<int> prompt = tokens(pn), tail = tokens(tn), other = tokens(200);
    const flm_state_api *api = qwen3_6_moe_state_api(static_cast<causal_lm *>(&model));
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
    std::printf("state bytes: head %.1f MB, rest %.1f MB\n", api->state_estimate_bytes(head, pn, 0) / 1e6,
                api->state_estimate_bytes(rest, length, pn) / 1e6);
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
    std::printf("context after the tail: %d tokens\n", model.get_current_context_length());
    const std::vector<logits_t> fresh = steps(false);
    for (size_t i = 0; i < grown.size(); ++i)
      ok &= report(("logits, step " + std::to_string(i)).c_str(), grown[i], fresh[i]);
  } else if (mode == "vlm") {
    // one 32 x 40 patch image (320 tokens) of random pixels between text tokens
    qwen3_6_moe_image_payload_t payload;
    qwen3_6_moe_image_t img{};
    img.grid_h = 32;
    img.grid_w = 40;
    payload.images.push_back(img);
    payload.num_images = 1;
    std::uniform_real_distribution<float> pixel(-1.0f, 1.0f);
    payload._data__processed.resize((size_t)32 * 40 * 1536);
    for (bf16 &v : payload._data__processed) v = (bf16)pixel(random);
    std::vector<int> a, b, answer;
    for (int i = 0; i < 12; ++i) a.push_back(1000 + 37 * i);
    a.push_back(248053); // <|vision_start|>
    for (int i = 0; i < 320; ++i) a.push_back(248056);
    a.push_back(248054); // <|vision_end|>
    for (int i = 0; i < 9; ++i) a.push_back(2000 + 41 * i);
    for (int i = 0; i < 6; ++i) answer.push_back(3000 + 13 * i);
    for (int i = 0; i < 25; ++i) b.push_back(4000 + 29 * i);
    std::vector<int> tail = answer;
    tail.insert(tail.end(), b.begin(), b.end());
    // in pieces: the prompt, a checkpoint, some decode, a restore, then the answer and the next turn as text
    model.clear_context();
    t0 = clk::now();
    model.prefill(a, &payload);
    std::printf("prefill with the image: %.1f ms\n", std::chrono::duration<double, std::milli>(clk::now() - t0).count());
    model.checkpoint();
    for (int t = 0; t < 4; ++t) model.forward(5000 + t);
    model.restore();
    const logits_t pieces = copy(model.prefill(tail)), pieces_next = copy(model.forward(6000));
    // in one prefill
    model.clear_context();
    std::vector<int> all = a;
    all.insert(all.end(), tail.begin(), tail.end());
    const logits_t whole = copy(model.prefill(all, &payload)), whole_next = copy(model.forward(6000));
    ok &= report("logits, prefill in pieces vs whole", pieces, whole);
    ok &= report("logits, next decode", pieces_next, whole_next);
  }
  else if (mode == "registers") {
    void *engine = static_cast<causal_lm *>(&model);
    const qwen3_6_moe_register_table *reg = qwen3_6_moe_register_api(engine);
    if (!reg || reg->struct_size < sizeof(qwen3_6_moe_register_table)) throw std::runtime_error("no register table");
    const int D = reg->hidden_size(engine), pn = arg(argc, argv, "--prompt", 300), steps = arg(argc, argv, "--tokens", 48);
    using rows_t = std::vector<uint16_t>;
    auto ms_since = [&](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    auto rcos = [&](const rows_t &a, const rows_t &b) {
      double ab = 0, aa = 0, bb = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        const float x = bf(std::bit_cast<bf16>(a[i])), y = bf(std::bit_cast<bf16>(b[i]));
        ab += (double)x * y, aa += (double)x * x, bb += (double)y * y;
      }
      return ab / std::sqrt(aa * bb + 1e-30);
    };
    auto check = [&](const std::string &what, const rows_t &got, const rows_t &want) {
      const bool same = got.size() == want.size() && std::memcmp(got.data(), want.data(), got.size() * 2) == 0;
      std::printf("%-52s cos %.6f %s\n", what.c_str(), got.size() == want.size() ? rcos(got, want) : 0.0,
                  same ? "bit-exact" : "DIFFER");
      ok &= same;
    };
    // the prompt (text, or text | a random 32 x 40 image | text with --image 1: registers after image tokens)
    std::vector<int> prompt = tokens(pn);
    qwen3_6_moe_image_payload_t payload;
    const bool image = arg(argc, argv, "--image", 0);
    if (image) {
      qwen3_6_moe_image_t img{};
      img.grid_h = 32;
      img.grid_w = 40;
      payload.images.push_back(img);
      payload.num_images = 1;
      std::uniform_real_distribution<float> pixel(-1.0f, 1.0f);
      payload._data__processed.resize((size_t)32 * 40 * 1536);
      for (bf16 &v : payload._data__processed) v = (bf16)pixel(random);
      std::vector<int> with = {prompt.begin(), prompt.begin() + pn / 2};
      with.push_back(248053); // <|vision_start|>
      with.insert(with.end(), 320, 248056);
      with.push_back(248054); // <|vision_end|>
      with.insert(with.end(), prompt.begin() + pn / 2, prompt.end());
      prompt = with;
    }
    auto start = [&]() -> logits_t {
      model.clear_context();
      return copy(model.prefill(prompt, image ? &payload : nullptr));
    };
    auto greedy = [&](int next) {
      std::vector<int> out = {next};
      for (int t = 1; t < steps; ++t) out.push_back(next = argmax(copy(model.forward(next))));
      return out;
    };
    auto embed = [&](const std::vector<int> &ids) {
      rows_t rows(ids.size() * D);
      for (size_t i = 0; i < ids.size(); ++i) reg->embed_row(engine, ids[i], rows.data() + i * D);
      return rows;
    };
    // (2) h' through the final norm and lm_head = the engine's logits: prefill (its last row) and decode
    model.clear_context();
    reg->set_hidden_capture(engine, 1, 0);
    const logits_t prompt_logits = copy(model.prefill(prompt, image ? &payload : nullptr));
    rows_t h(D);
    ok &= reg->captured_hidden(engine, h.data(), 1) == 1;
    reg->set_hidden_capture(engine, 0, 0);
    logits_t got(248320);
    ok &= reg->logits_from_hidden(engine, h.data(), reinterpret_cast<uint16_t *>(got.data())) == 248320;
    ok &= report("(2) prefill h' through lm_head vs prefill logits", got, prompt_logits);
    reg->set_decode_capture(engine, 1, 0);
    const logits_t decode_logits = copy(model.forward(argmax(prompt_logits)));
    ok &= reg->captured_hidden(engine, h.data(), 1) == 1;
    reg->set_decode_capture(engine, 0, 0);
    reg->logits_from_hidden(engine, h.data(), reinterpret_cast<uint16_t *>(got.data()));
    report("(2) decode h' through lm_head vs decode logits", got, decode_logits); // another final-norm kernel: printed
    // (1) rows = the tokens' embeddings: the tokens' own h', each path; (4) ms
    start();
    const int at = model.get_current_context_length();
    auto t = clk::now();
    ok &= reg->reg_snapshot(engine) == at;
    const double snapshot_ms = ms_since(t);
    for (int n : {1, 4, 16, 64}) {
      const std::vector<int> ids = tokens(n);
      const rows_t rows = embed(ids);
      rows_t want(n * D), got_rows(n * D), prefill_rows(n * D);
      // auto: FLM's prefill() of the tokens with capture, then forward_rows of their embeddings
      reg->set_hidden_capture(engine, n, 1);
      std::vector<int> copy_ids = ids;
      model.prefill(copy_ids);
      ok &= reg->captured_hidden(engine, want.data(), n) == n;
      reg->set_hidden_capture(engine, 0, 0);
      ok &= reg->reg_rewind(engine) == at;
      const double auto_ms = reg->forward_rows(engine, rows.data(), n, QWEN3_6_MOE_PATH_AUTO, got_rows.data());
      ok &= auto_ms >= 0 && model.get_current_context_length() == at + n;
      check("(1) N=" + std::to_string(n) + " auto: rows vs tokens", got_rows, want);
      t = clk::now();
      ok &= reg->reg_rewind(engine) == at && model.get_current_context_length() == at;
      const double rewind_ms = ms_since(t);
      // the id table: ids [248070, 248070 + n) of FLM's prefill() read the rows
      std::vector<int> table_ids(n);
      for (int i = 0; i < n; ++i) table_ids[i] = 248070 + i;
      ok &= reg->set_register_table(engine, rows.data(), n, 248070) == n;
      reg->set_hidden_capture(engine, n, 1);
      model.prefill(table_ids);
      ok &= reg->captured_hidden(engine, got_rows.data(), n) == n;
      reg->set_hidden_capture(engine, 0, 0);
      reg->set_register_table(engine, nullptr, 0, 0);
      check("(1) N=" + std::to_string(n) + " id table vs tokens", got_rows, want);
      ok &= reg->reg_rewind(engine) == at;
      // decode: forward() of each token with capture, then forward_rows on the decode path
      reg->set_decode_capture(engine, 1, 1);
      for (int id : ids) model.forward(id);
      ok &= reg->captured_hidden(engine, want.data(), n) == n;
      reg->set_decode_capture(engine, 0, 0);
      ok &= reg->reg_rewind(engine) == at;
      const double decode_ms = reg->forward_rows(engine, rows.data(), n, QWEN3_6_MOE_PATH_DECODE, got_rows.data());
      check("(1) N=" + std::to_string(n) + " decode: rows vs tokens", got_rows, want);
      ok &= reg->reg_rewind(engine) == at;
      // prefill chunks only (n >= 3): its numerics against decode's (R7)
      const double prefill_ms = reg->forward_rows(engine, rows.data(), n, QWEN3_6_MOE_PATH_PREFILL, prefill_rows.data());
      ok &= reg->reg_rewind(engine) == at;
      std::printf("(4) N=%-3d ms: auto %.1f  prefill %.1f  decode %.1f  rewind %.1f; cos prefill vs decode %.4f\n", n,
                  auto_ms, prefill_ms, decode_ms, rewind_ms, rcos(prefill_rows, got_rows));
    }
    std::printf("(4) snapshot %.1f ms\n", snapshot_ms);
    // (3) greedy tokens after registers + rewind = without them (both paths); FLM's checkpoint unaffected
    const std::vector<int> want_tokens = greedy(argmax(start()));
    const rows_t rows = embed(tokens(16));
    rows_t out(16 * D);
    for (int path : {QWEN3_6_MOE_PATH_PREFILL, QWEN3_6_MOE_PATH_DECODE}) {
      const int first = argmax(start());
      ok &= model.checkpoint() == at;
      ok &= reg->reg_snapshot(engine) == at;
      ok &= reg->forward_rows(engine, rows.data(), 16, path, out.data()) >= 0;
      ok &= reg->reg_rewind(engine) == at;
      const bool same = greedy(first) == want_tokens;
      std::printf("(3) %s path: %d greedy tokens after registers + rewind %s\n", path == 1 ? "prefill" : "decode",
                  steps, same ? "identical" : "DIFFER");
      ok &= same;
      ok &= model.restore() == at; // FLM's checkpoint, saved before the registers, still puts the prompt back
    }
  }
  std::printf("%s: %s\n", mode.c_str(), ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
