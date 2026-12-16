//===- trace_moe_route.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// logits, out; one plain call of TRACE_L rows of TRACE_COLS logits) with
// plain XRT, and checks the out against the CPU (as test_moe_route.cpp: the
// same experts in the same order, the weights within 1e-4). The trace goes to
// trace.bin.
//
//   trace_moe_route.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "moe_route_params.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace moe_route;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: plain XRT does not restart the chains of the launch library.
  constexpr int TIMEOUT_MS = 5000, L = TRACE_L, COLS_IN = TRACE_COLS;
  constexpr int L_PAD = (L + BLOCK_ROWS - 1) / BLOCK_ROWS * BLOCK_ROWS;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::vector<xrt::bo> bo; // in the argument order of the sequence: logits, out
  for (size_t n : {(size_t)L_PAD * COLS_IN * 2, (size_t)L_PAD * OUT_WORDS * 4}) bo.push_back(xrt::ext::bo{device, n});
  uint16_t *lg = bo[0].map<uint16_t *>();
  uint32_t *out = bo[1].map<uint32_t *>();
  for (int t = 0; t < L_PAD; ++t)
    for (int e = 0; e < COLS_IN; ++e) lg[(size_t)t * COLS_IN + e] = cpux::to_bf16(nd(gen) * (t % 3 == 0 ? 2.0f : 1.0f));
  std::memset(out, 0xff, (size_t)L_PAD * OUT_WORDS * 4);
  for (xrt::bo &b : bo) b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  aie_trace::Buffer trace{device};
  xrt::run run(kernel);
  for (size_t i = 0; i < bo.size(); ++i) run.set_arg((int)i, bo[i]);
  if (trace) run.set_arg(trace.index(), trace.bo()); // buffer_index of trace.toml
  const auto t0 = std::chrono::steady_clock::now();
  run.start();
  const auto state = run.wait(std::chrono::milliseconds(TIMEOUT_MS));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  std::printf("launch: %.1f us (host, start to wait)\n", us);
  if (trace) trace.save("trace.bin", /*append=*/false); // also on a hang: it shows where it stopped
  if (state != ERT_CMD_STATE_COMPLETED) {
    std::fprintf(stderr, "launch: ert state %d\n", int(state));
    return 1;
  }
  bo[1].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference (as test_moe_route.cpp)
  long bad_ids = 0, nan = 0;
  double max_dw = 0;
  for (int t = 0; t < L; ++t) {
    float l[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) l[e] = cpux::from_bf16(lg[(size_t)t * COLS_IN + e]);
    int idx[EXPERTS];
    std::iota(idx, idx + EXPERTS, 0);
    std::partial_sort(idx, idx + TOP_K, idx + EXPERTS, [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
    double sum = 0;
    for (int k = 0; k < TOP_K; ++k) sum += std::exp((double)l[idx[k]] - l[idx[0]]);
    const uint32_t *row = out + (size_t)t * OUT_WORDS;
    for (int k = 0; k < TOP_K; ++k) {
      bad_ids += row[k] != (uint32_t)idx[k];
      float w;
      std::memcpy(&w, &row[TOP_K + k], 4);
      nan += !std::isfinite(w);
      max_dw = std::max(max_dw, std::fabs(w - std::exp((double)l[idx[k]] - l[idx[0]]) / sum));
    }
  }
  const bool ok = !bad_ids && !nan && max_dw < 1e-4;
  std::printf("trace L %d: wrong experts %ld  NaN %ld  max |dw| %.1e  %s\n", L, bad_ids, nan, max_dw, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
