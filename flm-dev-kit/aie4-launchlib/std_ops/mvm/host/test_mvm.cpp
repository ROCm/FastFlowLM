//===- test_mvm.cpp - the mvm app against the CPU ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random Q4_K chunks and x; y = W x on the NPU (all 12 cores) against the
// CPU (q4kc::dequant, fp64 sums). Each shape is one runlist: 1 cold call and
// N reruns (only the runtime sequence). It runs once untimed, then once timed;
// the y of the timed run is checked. us/call = time / (N + 1).
//
//   test_mvm.exe --package DIR [--shapes MxK,MxK...] [--calls N] [--act 0|1|2] [--xscale F]
//
// --act: 0 none, 1 GELU (tanh form), 2 silu (the codes of mm; mvm::ACT_*): y = act(W x), checked against the CPU activation of the fp64 sums.
// --xscale: x is N(0, F^2) (default 1). A large F puts y in the range where the activations are not linear.
//
//===----------------------------------------------------------------------===//

#include "mvm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

/// The CPU activation: 0 none, 1 GELU (tanh form), 2 silu (mvm::ACT_*).
static double act_ref(double g, int act) {
  if (act == mvm::ACT_SIGMOID) return 1.0 / (1.0 + std::exp(-g));
  if (act == mvm::ACT_SILU) return g / (1 + std::exp(-g));
  if (act == mvm::ACT_GELU) return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
  return g;
}

int main(int argc, char **argv) {
  std::string package, shapes = "2048x2048,256x2048,2048x4096";
  int calls = 100, act = 0;
  float xscale = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--act") act = std::atoi(argv[i + 1]);
    else if (o == "--xscale") xscale = std::atof(argv[i + 1]);
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(11);
  struct Case {
    int M, K;
    xrt::bo w, x, y;
    std::string name;
  };
  std::vector<Case> cases;
  std::stringstream ss(shapes);
  for (std::string s; std::getline(ss, s, ',');) {
    const int M = std::stoi(s.substr(0, s.find('x'))), K = std::stoi(s.substr(s.find('x') + 1));
    const size_t wb = q4kc::chunk_bytes(M, K);
    Case c{M, K, xrt::ext::bo{device, wb}, xrt::ext::bo{device, (size_t)K * 2}, xrt::ext::bo{device, (size_t)M * 2}, s};
    uint8_t *w = c.w.map<uint8_t *>();
    std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
    for (size_t i = 0; i < wb; i += q4kc::kChunkBytes) {
      for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
      uint16_t *S = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
      for (int n = 0; n < 64; ++n) {
        S[n] = q4kc::float_to_bf16(0.0004f * (1 + (byte(gen) & 15)));
        Mn[n] = q4kc::float_to_bf16(-0.002f * (1 + (byte(gen) & 15)));
      }
      for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
    }
    std::normal_distribution<float> nd(0, 1);
    for (int k = 0; k < K; ++k) c.x.map<uint16_t *>()[k] = q4kc::float_to_bf16(xscale * nd(gen));
    for (xrt::bo *b : {&c.w, &c.x}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto meta = std::make_unique<mvm::metadata>(K, Bind{0, 0}, std::vector<mvm::Segment>{{{1, 0}, {2, 0}, M}}, act);
    meta->rerun = true;
    const npu_utils::npu_app app = npu.create_app(std::move(meta));
    for (int i = 0; i <= calls; ++i) npu.runlist(c.name).add(app, {c.x, c.w, c.y});
    cases.push_back(std::move(c));
  }
  npu.build();

  int fails = 0;
  for (Case &c : cases) {
    npu_utils::npu_runlist &runlist = npu.runlist(c.name);
    runlist.run_ms();
    std::memset(c.y.map<char *>(), 0xff, (size_t)c.M * 2); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const double us = runlist.run_ms() * 1000 / runlist.size();
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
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
        const double want = act_ref(acc[n], act);
        num += (got - want) * (got - want);
        den += want * want;
        bad_rows += !std::isfinite(got);
      }
    }
    const double rel = std::sqrt(num / den);
    const bool ok = rel < 1e-2 && !bad_rows;
    fails += !ok;
    uint32_t hash = 2166136261u; // FNV-1a of y: the same in each build that is bit-exact
    for (int m = 0; m < c.M; ++m) hash = (hash ^ y[m]) * 16777619u;
    std::printf("%6d x %4d  act %d  want rms %.3g  rel L2 %.2e  %s  %7.1f us/call (1 cold + %d rerun)  %6.1f GB/s  y %08x\n",
                c.M, c.K, act, std::sqrt(den / c.M), rel, ok ? "PASS" : "FAIL", us, calls,
                q4kc::chunk_bytes(c.M, c.K) / us / 1e3, hash);
  }
  return fails ? 1 : 0;
}
