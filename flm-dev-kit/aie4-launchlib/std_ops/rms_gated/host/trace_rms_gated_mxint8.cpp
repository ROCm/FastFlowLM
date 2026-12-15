//===- trace_rms_gated_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: x, z, w, y,
// one plain call of TRACE_L rows) with plain XRT. The CPU check is that of
// test_rms_gated_mxint8.cpp (fp64 reference from the MX33 inputs). The trace goes to trace.bin.
//
//   trace_rms_gated_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "mxint8_ref.hpp"
#include "rms_gated_mxint8_params.hpp"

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

using rms_gated_mxint8::HEAD;
using rms_gated_mxint8::HEADS;

constexpr int D = HEADS * HEAD;        // values of a row
constexpr int ROW_BYTES = D / 32 * 33; // MX33 bytes of a row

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

/// MX33 (n values) -> fp32
static std::vector<float> dequant33(const uint8_t *u, size_t n) {
  std::vector<int8_t> m(n);
  std::vector<uint8_t> E(n / 32);
  std::vector<float> v(n);
  mxint8_ref::unpack33(u, n, m.data(), E.data());
  mxint8_ref::dequantize(m.data(), E.data(), n, v.data());
  return v;
}

/// fp32 -> MX33 (n values)
static void quant33(const std::vector<float> &v, uint8_t *u) {
  std::vector<int8_t> m(v.size());
  std::vector<uint8_t> E(v.size() / 32);
  mxint8_ref::quantize(v.data(), v.size(), m.data(), E.data());
  mxint8_ref::pack33(m.data(), E.data(), v.size(), u);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: the w BD of the core S2MM chains runs only once (loop_from = 1).
  // The launch library restarts the chains; plain XRT does not.
  constexpr int TIMEOUT_MS = 5000;
  constexpr int L = rms_gated_mxint8::TRACE_L;
  const size_t n = (size_t)L * D, bytes = (size_t)L * ROW_BYTES;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, z, w, y
  for (size_t b : {bytes, bytes, (size_t)HEAD * 2, bytes}) bo.push_back(xrt::ext::bo{device, b});
  uint8_t *x = bo[0].map<uint8_t *>(), *z = bo[1].map<uint8_t *>(), *y = bo[3].map<uint8_t *>();
  uint16_t *w = bo[2].map<uint16_t *>();
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> xv(n), zv(n);
  for (size_t i = 0; i < n; ++i) {
    xv[i] = nd(gen);
    zv[i] = 4 * nd(gen);
  }
  quant33(xv, x);
  quant33(zv, z);
  for (int i = 0; i < HEAD; ++i) w[i] = bf16(0.9f + 0.2f * nd(gen));
  std::memset(y, 0xff, bytes);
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

  // the CPU reference (fp64 from the MX33 inputs)
  const std::vector<float> xf = dequant33(x, n), zf = dequant33(z, n), got = dequant33(y, n);
  double dot = 0, gg = 0, ww = 0, d2 = 0;
  size_t bad = 0;
  for (int t = 0; t < L; ++t)
    for (int hd = 0; hd < HEADS; ++hd) {
      const size_t at = (size_t)t * D + hd * HEAD;
      double sumsq = 0;
      for (int i = 0; i < HEAD; ++i) sumsq += (double)xf[at + i] * xf[at + i];
      const double s = 1.0 / std::sqrt(sumsq / HEAD + rms_gated_mxint8::EPS);
      for (int i = 0; i < HEAD; ++i) {
        const double zz = zf[at + i];
        const double ref = xf[at + i] * (double)f32(w[i]) * s * (zz / (1.0 + std::exp(-zz)));
        const double g = got[at + i];
        bad += !std::isfinite(g);
        dot += g * ref;
        gg += g * g;
        ww += ref * ref;
        d2 += (g - ref) * (g - ref);
      }
    }
  const double cosine = dot / std::sqrt(gg * ww), rel = std::sqrt(d2 / ww);
  const bool ok = cosine >= 0.999 && rel <= 3e-2 && !bad;
  std::printf("trace L %d: cos %.7f  rel L2 %.2e  NaN %zu  %s\n", L, cosine, rel, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
