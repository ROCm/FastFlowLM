//===- test_vattn.cpp - the op vattn against the CPU, with random q | k | v -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per S: random bf16 q, k, v as head-major arrays [head][q | k | v][rows][HEAD_DIM] (rows S .. are NaN: the op must not
// use them). A runlist of 1 + --calls calls runs once untimed and once timed into a poisoned out. Checks: sampled rows
// against softmax(q k^T / sqrt(HEAD_DIM)) v in fp64 (rel L2 below 1e-2), every out of a row < S finite, the guard rows
// keep their poison. Prints us a call.
//
//   test_vattn.exe --package DIR [--S 64,264,1024,1056] [--calls 20]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "vattn_seq.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  std::string package, sizes_arg = "64,100,264,1024,1056";
  int calls = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string option = argv[i];
    if (option == "--package") package = argv[i + 1];
    else if (option == "--S") sizes_arg = argv[i + 1];
    else if (option == "--calls") calls = std::atoi(argv[i + 1]);
  }
  constexpr int kGuardRows = 4, HD = vattn::HEAD_DIM, VD = vattn::HEADS * HD;
  constexpr uint16_t kPoison = 0x7fc1, kNan = 0x7fc0;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);

  struct Case {
    int S, R, pitch; // pitch: bf16 of one [rows][HEAD_DIM] array
    xrt::bo qkv, param, out;
    std::string name;
  };
  std::vector<Case> cases;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::stringstream stream(sizes_arg);
  for (std::string text; std::getline(stream, text, ',');) {
    const int S = std::stoi(text), R = vattn::padded_rows(S), pitch = R * HD;
    Case c{S, R, pitch, xrt::ext::bo{device, (size_t)vattn::HEADS * 3 * pitch * 2}, xrt::ext::bo{device, 4096},
           xrt::ext::bo{device, (size_t)(R + kGuardRows) * VD * 2}, "S" + text};
    uint16_t *qkv = c.qkv.map<uint16_t *>();
    for (int head = 0; head < vattn::HEADS; ++head)
      for (int part = 0; part < 3; ++part)
        for (int row = 0; row < R; ++row)
          for (int d = 0; d < HD; ++d)
            qkv[((size_t)head * 3 + part) * pitch + (size_t)row * HD + d] = row < S ? cpux::to_bf16(normal(rng) * (part == 0 ? 2.0f : 1.0f)) : kNan;
    vattn::write_param(c.param.map<int32_t *>(), S);
    c.qkv.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.param.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const npu_utils::npu_app app = npu.create_app(std::make_unique<vattn::metadata>(vattn::key_blocks(S), HD, 0, pitch, 2 * pitch, 3 * pitch,
                                                                                   Bind{0, 0}, Bind{1, 0}, Bind{2, 0}, VD));
    for (int i = 0; i <= calls; ++i) npu.runlist(c.name).add(app, {c.qkv, c.param, c.out});
    cases.push_back(c);
  }
  npu.build();

  int fails = 0;
  for (Case &c : cases) {
    std::printf("%-6s R %4d blocks %2d ...", c.name.c_str(), c.R, vattn::key_blocks(c.S));
    std::fflush(stdout);
    npu_utils::npu_runlist &runlist = npu.runlist(c.name);
    runlist.run_ms();
    uint16_t *out = c.out.map<uint16_t *>();
    std::fill(out, out + (size_t)(c.R + kGuardRows) * VD, kPoison);
    c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const double us = runlist.run_ms() * 1000 / runlist.size();
    c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *qkv = c.qkv.map<uint16_t *>();
    std::vector<int> sample;
    for (int row = 0; row < c.S; ++row)
      if (row < 8 || row >= c.S - 8 || row % 61 == 0) sample.push_back(row);
    double error = 0, norm = 0;
#pragma omp parallel for collapse(2) reduction(+ : error, norm) num_threads(8)
    for (size_t i = 0; i < sample.size(); ++i)
      for (int head = 0; head < vattn::HEADS; ++head) {
        const int row = sample[i];
        const uint16_t *q = qkv + (size_t)head * 3 * c.pitch + (size_t)row * HD, *k = qkv + ((size_t)head * 3 + 1) * c.pitch,
                       *v = qkv + ((size_t)head * 3 + 2) * c.pitch;
        std::vector<double> score(c.S), want(HD, 0.0);
        double top = -1e300, sum = 0;
        for (int key = 0; key < c.S; ++key) {
          double dot = 0;
          for (int d = 0; d < HD; ++d) dot += (double)cpux::from_bf16(q[d]) * cpux::from_bf16(k[(size_t)key * HD + d]);
          score[key] = dot / std::sqrt((double)HD);
          top = std::max(top, score[key]);
        }
        for (int key = 0; key < c.S; ++key) {
          const double weight = std::exp(score[key] - top);
          sum += weight;
          for (int d = 0; d < HD; ++d) want[d] += weight * cpux::from_bf16(v[(size_t)key * HD + d]);
        }
        for (int d = 0; d < HD; ++d) {
          const double got = cpux::from_bf16(out[(size_t)row * VD + head * HD + d]), ref = want[d] / sum;
          error += (got - ref) * (got - ref), norm += ref * ref;
        }
      }
    long not_finite = 0, unwritten = 0, guard_bad = 0;
    for (int row = 0; row < c.R + kGuardRows; ++row)
      for (int n = 0; n < VD; ++n) {
        const uint16_t bits = out[(size_t)row * VD + n];
        if (row < c.S) not_finite += !std::isfinite(cpux::from_bf16(bits)), unwritten += bits == kPoison;
        if (row >= c.R) guard_bad += bits != kPoison;
      }
    const double rel = std::sqrt(error / norm);
    const bool ok = rel < 1e-2 && !not_finite && !unwritten && !guard_bad;
    fails += !ok;
    std::printf(" rel L2 %.2e  not finite %ld  unwritten %ld  guard %ld  %s  %8.1f us/call\n", rel, not_finite, unwritten, guard_bad,
                ok ? "PASS" : "FAIL", us);
    std::fflush(stdout);
    if (!ok) break; // stop at the first failure (a hang shows as a timeout above)
  }
  return fails ? 1 : 0;
}
