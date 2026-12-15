//===- trace_rms_gated.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: o, z, w, y,
// one plain call of TRACE_L rows) with plain XRT. The CPU check is that of
// test_rms_gated.cpp (fp64 reference, rounded to bf16). The trace goes to trace.bin.
//
//   trace_rms_gated.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "rms_gated_params.hpp"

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

using rms_gated::HEAD;
using rms_gated::HEADS;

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
  // One launch: the w BD of the mem tile and core S2MM chains runs only once
  // (loop_from = 1). The launch library restarts the chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 5000;
  constexpr int L = rms_gated::TRACE_L, ROW = HEADS * HEAD;
  const size_t n = (size_t)L * ROW;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // in the argument order of the sequence: o, z, w, y
  for (size_t bytes : {n * 2, n * 2, (size_t)HEAD * 2, n * 2}) bo.push_back(xrt::ext::bo{device, bytes});
  uint16_t *o = bo[0].map<uint16_t *>(), *z = bo[1].map<uint16_t *>(), *w = bo[2].map<uint16_t *>(),
           *y = bo[3].map<uint16_t *>();
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (size_t i = 0; i < n; ++i) {
    o[i] = bf16(nd(gen));
    z[i] = bf16(4 * nd(gen));
  }
  for (int i = 0; i < HEAD; ++i) w[i] = bf16(0.9f + 0.2f * nd(gen));
  std::memset(y, 0xff, n * 2);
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

  // the CPU reference
  double dot = 0, gg = 0, ww = 0, d2 = 0;
  size_t bad = 0;
  for (int t = 0; t < L; ++t)
    for (int hd = 0; hd < HEADS; ++hd) {
      const size_t at = (size_t)t * ROW + hd * HEAD;
      double sumsq = 0;
      for (int i = 0; i < HEAD; ++i) sumsq += (double)f32(o[at + i]) * f32(o[at + i]);
      const double s = 1.0 / std::sqrt(sumsq / HEAD + rms_gated::EPS);
      for (int i = 0; i < HEAD; ++i) {
        const double zv = f32(z[at + i]);
        const double ref = f32(bf16((float)(f32(o[at + i]) * (double)f32(w[i]) * s * (zv / (1.0 + std::exp(-zv))))));
        const double got = f32(y[at + i]);
        bad += !std::isfinite(got);
        dot += got * ref;
        gg += got * got;
        ww += ref * ref;
        d2 += (got - ref) * (got - ref);
      }
    }
  const double cosine = dot / std::sqrt(gg * ww), rel = std::sqrt(d2 / ww);
  const bool ok = cosine >= 0.99999 && rel <= 1e-3 && !bad;
  std::printf("trace L %d: cos %.7f  rel L2 %.2e  NaN %zu  %s\n", L, cosine, rel, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
