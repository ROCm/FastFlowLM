//===- test_mvm.cpp - the mvm app against the CPU ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random Q4_K chunks and x; y = W x on the NPU (all 12 cores) against the
// CPU (q4kc::dequant, fp64 sums). Each shape is one call alone (checked),
// then a runlist of 16 calls (timed; a warm kernel after the same app).
//
//   test_mvm.exe --package DIR [--shapes MxK,MxK...] [--iters N] [--model model.q4nx]
//   --model: real tensors instead (lm_head, layer 0's qkv and out projections)
//
//===----------------------------------------------------------------------===//

#include "mvm_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "q4nx/q4nx_file.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  std::string package, model, app = "mvm/mvm", shapes = "2048x2048,256x2048,2048x4096";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--model") model = argv[i + 1];
    else if (o == "--app") app = argv[i + 1]; // another build of the same floorplan (a probe)
  }
  const std::vector<std::string> tensors = {"lm_head.q4k.weight", "model.layer.0.linear_attn.qkv_proj.weight",
                                            "model.layer.0.linear_attn.ssm_out_proj.weight"};
  std::unique_ptr<q4nx_file> q4nx;
  if (!model.empty()) {
    q4nx = std::make_unique<q4nx_file>(model);
    shapes.clear();
    for (const std::string &t : tensors) {
      const auto &sh = q4nx->at(t).shape;
      shapes += std::format("{}{}x{}", shapes.empty() ? "" : ",", sh[0] * 64, sh[1] * 256);
    }
  }
  std::vector<std::pair<int, int>> MK;
  std::stringstream ss(shapes);
  for (std::string s; std::getline(ss, s, ',');)
    MK.push_back({std::stoi(s.substr(0, s.find('x'))), std::stoi(s.substr(s.find('x') + 1))});

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(11);
  struct Case {
    int M, K;
    xrt::bo w, x, y;
  };
  std::vector<Case> cases;
  for (auto [M, K] : MK) {
    const size_t wb = q4kc::chunk_bytes(M, K);
    Case c{M, K, xrt::ext::bo{device, wb}, xrt::ext::bo{device, (size_t)K * 2}, xrt::ext::bo{device, (size_t)M * 2}};
    uint8_t *w = c.w.map<uint8_t *>();
    std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
    if (q4nx)
      q4nx->read(tensors[cases.size()], w, wb);
    for (size_t i = 0; i < (q4nx ? 0 : wb); i += q4kc::kChunkBytes) {
      for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
      uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
      for (int n = 0; n < 64; ++n) {
        S[n] = q4kc::float_to_bf16(0.0004f * (1 + (byte(gen) & 15)));
        Mn[n] = q4kc::float_to_bf16(-0.002f * (1 + (byte(gen) & 15)));
      }
      for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
    }
    std::normal_distribution<float> nd(0, 1);
    for (int k = 0; k < K; ++k) c.x.map<uint16_t *>()[k] = q4kc::float_to_bf16(nd(gen));
    std::memset(c.y.map<char *>(), 0xff, (size_t)M * 2);
    for (xrt::bo *b : {&c.w, &c.x, &c.y}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = std::format("mvm_{}x{}", M, K);
    auto meta = std::make_unique<mvm::metadata>(K, Bind{0, 0}, std::vector<mvm::Segment>{{{1, 0}, {2, 0}, M}});
    meta->program = app;
    apps[key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + key).add(apps.at(key), {c.x, c.w, c.y});
    for (int i = 0; i < 16; ++i) npu.runlist("many_" + key).add(apps.at(key), {c.x, c.w, c.y});
    cases.push_back(std::move(c));
  }
  // Two segments in one call (cases 0 and 1, both on case 0's x) against the
  // same products as single calls: bit-identical.
  std::vector<xrt::bo> multi_y;
  const bool multi = cases.size() >= 2 && cases[0].K == cases[1].K;
  if (multi) {
    for (int i = 0; i < 4; ++i) multi_y.push_back(xrt::ext::bo{device, (size_t)cases[i % 2].M * 2});
    const int M0 = cases[0].M, M1 = cases[1].M, K = cases[0].K;
    const unsigned a = 0;
    auto multi = std::make_unique<mvm::metadata>(
        K, Bind{a, 0}, std::vector<mvm::Segment>{{{a + 1, 0}, {a + 3, 0}, M0}, {{a + 2, 0}, {a + 4, 0}, M1}});
    auto single = std::make_unique<mvm::metadata>(K, Bind{a, 0}, std::vector<mvm::Segment>{{{a + 1, 0}, {a + 2, 0}, M1}});
    multi->program = single->program = app;
    apps["multi"] = npu.create_app(std::move(multi));
    apps["single1"] = npu.create_app(std::move(single));
    npu.runlist("multi").add(apps.at("multi"), {cases[0].x, cases[0].w, cases[1].w, multi_y[0], multi_y[1]});
    npu.runlist("multi").add(apps.at("single1"), {cases[0].x, cases[1].w, multi_y[3]});
    npu.runlist("multi").add(apps.at(std::format("mvm_{}x{}", M0, K)), {cases[0].x, cases[0].w, multi_y[2]});
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", npu.kernel_count(),
              npu.elf_bytes(), npu.packet_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const std::string key = std::format("mvm_{}x{}", c.M, c.K);
    npu.runlist("one_" + key).run_ms();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    // CPU
    const uint8_t *w = c.w.map<uint8_t *>();
    const uint16_t *x = c.x.map<uint16_t *>(), *y = c.y.map<uint16_t *>();
    const int chunks = c.K / 256;
    double num = 0, den = 0;
    int bad_rows = 0;
#pragma omp parallel for reduction(+ : num, den, bad_rows) num_threads(8)
    for (int p = 0; p < c.M / 64; ++p) {
      std::vector<double> acc(64, 0);
      std::vector<float> wf(64 * 256);
      for (int ch = 0; ch < chunks; ++ch) {
        q4kc::dequant(w + ((size_t)p * chunks + ch) * q4kc::kChunkBytes, wf.data());
        for (int n = 0; n < 64; ++n)
          for (int k = 0; k < 256; ++k) acc[n] += (double)wf[n * 256 + k] * q4kc::bf16_to_float(x[ch * 256 + k]);
      }
      for (int n = 0; n < 64; ++n) {
        const double got = q4kc::bf16_to_float(y[p * 64 + n]);
        num += (got - acc[n]) * (got - acc[n]);
        den += acc[n] * acc[n];
        bad_rows += !std::isfinite(got);
      }
    }
    const double rel = std::sqrt(num / den);
    const bool ok = rel < 1e-2 && !bad_rows;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + key);
    many.run_ms();
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t);
      sum += t;
    }
    const double us = best * 1000 / 16;
    std::printf("%6d x %4d  rel L2 %.2e  %s   %7.1f us/call (best of %d, mean %.1f)  %6.1f GB/s\n", c.M, c.K, rel,
                ok ? "PASS" : "FAIL", us, iters, sum / iters * 1000 / 16, q4kc::chunk_bytes(c.M, c.K) / us / 1e3);
  }
  if (multi) {
    npu.runlist("multi").run_ms();
    for (xrt::bo &b : multi_y)
      b.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    int diff = std::memcmp(multi_y[0].map<char *>(), multi_y[2].map<char *>(), (size_t)cases[0].M * 2) != 0;
    diff += std::memcmp(multi_y[1].map<char *>(), multi_y[3].map<char *>(), (size_t)cases[1].M * 2) != 0;
    std::printf("two segments in one call vs two calls: %s\n", diff ? "FAIL" : "PASS (bit-identical)");
    fails += diff;
  }
  return fails ? 1 : 0;
}
