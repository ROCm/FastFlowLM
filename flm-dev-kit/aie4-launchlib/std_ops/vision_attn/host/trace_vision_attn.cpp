//===- trace_vision_attn.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: q,
// kv, out; one image of TRACE_R tokens, out rows TRACE_O_ROW apart) with plain XRT. The inputs are packed
// as test_vision_attn_row.cpp does; the CPU check is a few rows (fp64). The trace
// goes to trace.bin.
//
//   trace_vision_attn.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "vision_attn_seq.hpp"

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
#include <random>
#include <vector>

using cpux::from_bf16;
using cpux::to_bf16;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  namespace vr = vision_attn_row;
  constexpr int TIMEOUT_MS = 20000;
  constexpr int H = vr::HEADS, HD = vr::HEAD_DIM, HID = H * HD;
  const int R = vr::TRACE_R, S = R;
  constexpr int O_ROW = vr::TRACE_O_ROW; // the design's trace sequence writes the out rows this far apart
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(11);
  std::normal_distribution<float> nd(0, 1);

  // in the argument order of the sequence: q, kv, out
  std::vector<xrt::bo> bo;
  for (size_t n : {vr::q_bytes(R), vr::kv_bytes(S), (size_t)R * O_ROW * 2})
    bo.push_back(xrt::ext::bo{device, n});
  uint8_t *q = bo[0].map<uint8_t *>(), *kv = bo[1].map<uint8_t *>();
  uint16_t *out = bo[2].map<uint16_t *>();
  std::vector<uint16_t> qkv((size_t)S * 3 * HID);
  for (uint16_t &v : qkv) v = to_bf16(1.5f * nd(gen));
  for (int h = 0; h < H; ++h)
    for (int b = 0; b < R / vr::QROWS; ++b)
      vr::pack_block(S, R, h, b, qkv.data(), 3 * HID, 0, HID, 2 * HID, nullptr, nullptr, q, kv);
  std::memset(out, 0xff, (size_t)R * O_ROW * 2);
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
  bo[2].sync(XCL_BO_SYNC_BO_FROM_DEVICE);

  // the CPU reference for a few rows, all heads (as test_vision_attn_row.cpp)
  double num = 0, den = 0, dot = 0, aa = 0;
  long bad = 0;
  for (int t = 0; t < R; ++t)
    for (int c = 0; c < HID; ++c) bad += !std::isfinite(from_bf16(out[(size_t)t * O_ROW + c]));
  for (int t : {0, 1, R / 3, R / 2, R - 2, R - 1})
    for (int h = 0; h < H; ++h) {
      std::vector<double> p(S);
      double m = -1e300, l = 0;
      for (int j = 0; j < S; ++j) {
        double s = 0;
        for (int d = 0; d < HD; ++d)
          s += (double)from_bf16(qkv[(size_t)t * 3 * HID + h * HD + d]) * from_bf16(qkv[(size_t)j * 3 * HID + HID + h * HD + d]);
        m = std::max(m, p[j] = s / std::sqrt((double)HD));
      }
      for (int j = 0; j < S; ++j) l += (p[j] = std::exp(p[j] - m));
      for (int d = 0; d < HD; ++d) {
        double y = 0;
        for (int j = 0; j < S; ++j) y += p[j] * from_bf16(qkv[(size_t)j * 3 * HID + 2 * HID + h * HD + d]);
        y /= l;
        const double got = from_bf16(out[(size_t)t * O_ROW + h * HD + d]);
        num += (got - y) * (got - y), den += y * y, dot += got * y, aa += got * got;
      }
    }
  if (bad) { // per head: rows that the launch did not write (0xffff) and rows that are NaN
    for (int h = 0; h < H; ++h) {
      int unwritten = 0, nan = 0, first = -1, last = -1;
      for (int t = 0; t < R; ++t) {
        const uint16_t v = out[(size_t)t * O_ROW + h * HD];
        if (v == 0xffff) first = first < 0 ? t : first, last = t;
        unwritten += v == 0xffff, nan += v != 0xffff && !std::isfinite(from_bf16(v));
      }
      if (unwritten || nan)
        std::printf("  head %d: %d rows not written (rows %d .. %d), %d rows NaN\n", h, unwritten, first, last, nan);
    }
  }
  const double rel = std::sqrt(num / den), cos = dot / std::sqrt(aa * den);
  const bool ok = rel < 3e-3 && cos >= 0.99999 && !bad;
  std::printf("trace %d tokens: out cos %.7f rel L2 %.2e  NaN %ld  %s\n", R, cos, rel, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
