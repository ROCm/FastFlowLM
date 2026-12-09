//===- trace_conv1d.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: x, w, state_in, y,
// state_out, one plain call of TRACE_L rows) with plain XRT. The CPU check is an fp64 reference:
// y cosine and rel L2 against it, state_out bit-exact. The trace goes to trace.bin.
//
//   trace_conv1d.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "conv1d_params.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using conv1d::D;
using conv1d::STATE_ROWS;
using conv1d::DILATION;
using conv1d::TAPS;

static uint16_t bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float f32(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: the w BD of the core S2MM chains runs only once (loop_from = 1). The launch
  // library restarts the chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 5000;
  constexpr int L = conv1d::TRACE_L;
  const size_t n = (size_t)L * D;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, w, state_in, y, state_out
  for (size_t bytes : {n * 2, (size_t)TAPS * D * 2, (size_t)STATE_ROWS * D * 2, n * 2, (size_t)STATE_ROWS * D * 2})
    bo.push_back(xrt::ext::bo{device, bytes});
  uint16_t *x = bo[0].map<uint16_t *>(), *w = bo[1].map<uint16_t *>(), *st = bo[2].map<uint16_t *>(),
           *y = bo[3].map<uint16_t *>(), *st_out = bo[4].map<uint16_t *>();
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (size_t i = 0; i < n; ++i) x[i] = bf16(nd(gen));
  for (size_t i = 0; i < (size_t)TAPS * D; ++i) w[i] = bf16(0.5f * nd(gen));
  for (size_t i = 0; i < (size_t)STATE_ROWS * D; ++i) st[i] = bf16(nd(gen));
  std::memset(y, 0xff, n * 2);
  std::memset(st_out, 0xff, (size_t)STATE_ROWS * D * 2);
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
  bo[3].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  bo[4].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the fp64 reference: xs = [state; x], y[t] = silu(sum_k w[k] xs[t + k]); state_out = the last rows of xs
  double dot = 0, gg = 0, ww = 0, d2 = 0;
  size_t bad = 0, st_bad = 0;
  for (int t = 0; t < L; ++t)
    for (int c = 0; c < D; ++c) {
      double s = 0;
      for (int k = 0; k < TAPS; ++k) {
        const int row = t + k * DILATION;
        s += (double)f32(w[(size_t)k * D + c]) *
             f32(row < STATE_ROWS ? st[(size_t)row * D + c] : x[(size_t)(row - STATE_ROWS) * D + c]);
      }
      const double ref = conv1d::ACT == conv1d::ACT_SILU ? s / (1.0 + std::exp(-s)) : s, got = f32(y[(size_t)t * D + c]);
      bad += !std::isfinite(got);
      dot += got * ref;
      gg += got * got;
      ww += ref * ref;
      d2 += (got - ref) * (got - ref);
    }
  for (int j = 0; j < STATE_ROWS; ++j)
    for (int c = 0; c < D; ++c) {
      const int row = L + j;
      st_bad += st_out[(size_t)j * D + c] !=
                (row < STATE_ROWS ? st[(size_t)row * D + c] : x[(size_t)(row - STATE_ROWS) * D + c]);
    }
  const double cosine = dot / std::sqrt(gg * ww), rel = std::sqrt(d2 / ww);
  const bool ok = cosine >= 0.99999 && rel <= 3.3e-3 && !bad && !st_bad;
  std::printf("trace L %d: cos %.7f  rel L2 (fp64 raw) %.2e  state off %zu  NaN %zu  %s\n", L, cosine, rel, st_bad,
              bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
