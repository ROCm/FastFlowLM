//===- trace_conv1d_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: x, w, state_in, y,
// state_out, one plain call of TRACE_L rows) with plain XRT. x is MX33 (round_mx33). The CPU check is an
// fp64 reference on the MX33 x values: y (MX33) cosine and rel L2 against it, state_out bit-exact.
// The trace goes to trace.bin.
//
//   trace_conv1d_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "conv1d_mxint8_params.hpp"
#include "mxint8_ref.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cm = conv1d_mxint8;
using cm::D;
using cm::STATE_ROWS;
using cm::DILATION;
using cm::TAPS;

static float f32(uint16_t b) { return mxint8_ref::u2f((uint32_t)b << 16); }

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  constexpr int TIMEOUT_MS = 5000;
  constexpr int L = cm::TRACE_L;
  const size_t n = (size_t)L * D, ns = (size_t)STATE_ROWS * D;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::vector<xrt::bo> bo; // in the argument order of the sequence: x, w, state_in, y, state_out
  for (size_t bytes : {(size_t)L * cm::X_ROW_BYTES, (size_t)TAPS * D * 2, ns * 2, (size_t)L * cm::Y_ROW_BYTES, ns * 2})
    bo.push_back(xrt::ext::bo{device, bytes});
  uint8_t *x = bo[0].map<uint8_t *>(), *y = bo[3].map<uint8_t *>();
  uint16_t *w = bo[1].map<uint16_t *>(), *st = bo[2].map<uint16_t *>(), *st_out = bo[4].map<uint16_t *>();
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> xf(n), xd(n);
  for (float &v : xf) v = nd(gen);
  mxint8_ref::round_mx33(xf.data(), n, x, xd.data()); // the rows are D apart: the same as row by row
  for (size_t i = 0; i < (size_t)TAPS * D; ++i) w[i] = mxint8_ref::to_bf16(0.5f * nd(gen));
  for (size_t i = 0; i < ns; ++i) st[i] = mxint8_ref::to_bf16(nd(gen));
  std::memset(y, 0xff, (size_t)L * cm::Y_ROW_BYTES);
  std::memset(st_out, 0xff, ns * 2);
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
  // y MX33 blocks ([E][32 m]) -> fp32
  std::vector<float> got(n), ref(n);
  std::vector<int8_t> m(n);
  std::vector<uint8_t> E(n / 32);
  mxint8_ref::unpack33(y, n, m.data(), E.data());
  mxint8_ref::dequantize(m.data(), E.data(), n, got.data());
  // the fp64 reference: xs = [state; x], y[t] = silu(sum_k w[k] xs[t + k]); state_out = the last rows of xs
  auto xs = [&](int row, int c) {
    return row < STATE_ROWS ? (double)f32(st[(size_t)row * D + c]) : (double)xd[(size_t)(row - STATE_ROWS) * D + c];
  };
  for (int t = 0; t < L; ++t)
    for (int c = 0; c < D; ++c) {
      double s = 0;
      for (int k = 0; k < TAPS; ++k) s += (double)f32(w[(size_t)k * D + c]) * xs(t + k * DILATION, c);
      ref[(size_t)t * D + c] = (float)(cm::ACT == cm::ACT_SILU ? s / (1.0 + std::exp(-s)) : s);
    }
  size_t st_bad = 0;
  for (int j = 0; j < STATE_ROWS; ++j)
    for (int c = 0; c < D; ++c) st_bad += f32(st_out[(size_t)j * D + c]) != (float)xs(L + j, c);
  const mxint8_ref::Score sc = mxint8_ref::score(ref.data(), got.data(), n);
  const bool ok = sc.cos >= mxint8_ref::COS_MX && sc.rel_l2 <= mxint8_ref::L2_MX && !sc.nonfinite && !st_bad;
  std::printf("trace L %d: cos %.7f  rel L2 %.2e  state off %zu  NaN %zu  %s\n", L, sc.cos, sc.rel_l2, st_bad,
              sc.nonfinite, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
