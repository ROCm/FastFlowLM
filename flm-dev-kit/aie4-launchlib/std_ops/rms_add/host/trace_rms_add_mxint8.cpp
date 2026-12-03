//===- trace_rms_add_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: x, r, w, out,
// one plain call of TRACE_L rows) with plain XRT. The CPU check is that of test_rms_add_mxint8.cpp:
// h bit-exact, y (MX33 rows from byte 0 of out) dequantized against the fp64 y (cos >= 0.999, rel L2 <= 3e-2).
// The trace goes to trace.bin.
//
//   trace_rms_add_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "mxint8_ref.hpp"
#include "rms_add_mxint8_params.hpp"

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

using rms_add_mxint8::D;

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
  // One launch (the design's own sequence: RTP row counts, w for each core, then the rows).
  constexpr int TIMEOUT_MS = 5000;
  constexpr int L = rms_add_mxint8::TRACE_L;
  const size_t n = (size_t)L * D;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, r, w, out
  for (size_t bytes : {n * 2, n * 2, (size_t)D * 2, n * 4}) bo.push_back(xrt::ext::bo{device, bytes});
  uint16_t *x = bo[0].map<uint16_t *>(), *r = bo[1].map<uint16_t *>(), *w = bo[2].map<uint16_t *>(),
           *out = bo[3].map<uint16_t *>();
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (size_t i = 0; i < n; ++i) {
    x[i] = bf16(3 * nd(gen));
    r[i] = bf16(nd(gen));
  }
  for (int i = 0; i < D; ++i) w[i] = bf16(1 + 0.5f * nd(gen));
  std::memset(out, 0xff, n * 4);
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

  // the CPU reference: out = [y rows (MX33, from byte 0) | h rows (bf16, from L D bf16)]
  std::vector<int8_t> m(n);
  std::vector<uint8_t> E(n / 32);
  std::vector<float> got(n);
  mxint8_ref::unpack33(reinterpret_cast<const uint8_t *>(out), n, m.data(), E.data());
  mxint8_ref::dequantize(m.data(), E.data(), n, got.data());
  double dot = 0, gg = 0, ww = 0, d2 = 0;
  size_t bad = 0, h_bad = 0;
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * D;
    std::vector<uint16_t> h(D);
    double sumsq = 0;
    for (int i = 0; i < D; ++i) {
      h[i] = bf16(f32(x[at + i]) + f32(r[at + i]));
      sumsq += (double)f32(h[i]) * f32(h[i]);
      h_bad += out[n + at + i] != h[i];
    }
    const double s = 1.0 / std::sqrt(sumsq / D + rms_add_mxint8::EPS);
    for (int i = 0; i < D; ++i) {
      const double ref = f32(h[i]) * (double)f32(w[i]) * s;
      const double g = got[at + i];
      bad += !std::isfinite(g);
      dot += g * ref;
      gg += g * g;
      ww += ref * ref;
      d2 += (g - ref) * (g - ref);
    }
  }
  const double cosine = dot / std::sqrt(gg * ww), rel = std::sqrt(d2 / ww);
  const bool ok = cosine >= 0.999 && rel <= 3e-2 && !bad && !h_bad;
  std::printf("trace L %d: cos %.7f  rel L2 %.2e  h off %zu  NaN %zu  %s\n", L, cosine, rel, h_bad, bad,
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
