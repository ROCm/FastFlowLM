//===- trace_gdn_prefill_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// qkv, ab, ab_w, S, o; one plain call of TRACE_L tokens) with plain XRT. The
// inputs and the CPU check are those of test_gdn_prefill_mxint8.cpp (against the
// fp32 scaled model, rel L2 < 1e-2). The trace goes to trace.bin.
//
//   trace_gdn_prefill_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_mxint8_params.hpp"
#include "qwen_model.hpp"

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

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <program>.elf\n", argv[0]);
    return 2;
  }
  // One launch: plain XRT does not restart the chains of the launch library.
  constexpr int TIMEOUT_MS = 20000, L = gdn_prefill_mxint8::TRACE_L, T = gdn_prefill_mxint8::T;
  constexpr int Lp = (L + T - 1) / T * T, H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV;
  constexpr size_t kStateFloats = (size_t)H * DKV;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  std::vector<xrt::bo> bo; // in the argument order of the sequence: qkv, ab, ab_w, S, o
  for (size_t n : {(size_t)Lp * LIN_QKV * 2, (size_t)Lp * 2 * H * 2, (size_t)H * gdn_decode::ABW_WORDS * 4,
                   kStateFloats * 4, (size_t)Lp * LIN_O * 2})
    bo.push_back(xrt::ext::bo{device, n});
  uint16_t *qkv = bo[0].map<uint16_t *>(), *ab = bo[1].map<uint16_t *>(), *o = bo[4].map<uint16_t *>();
  float *S = bo[3].map<float *>();
  std::vector<float> A(H), dt(H), S0(kStateFloats);
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.7f * nd(gen) - 0.5f);
    dt[h] = 0.5f * nd(gen);
  }
  std::vector<uint16_t> zero((size_t)D * H, 0);
  gdn_decode::pack_ab_w(bo[2].map<uint32_t *>(), zero.data(), zero.data(), A.data(), dt.data());
  for (size_t i = 0; i < (size_t)Lp * LIN_QKV; ++i) qkv[i] = cpux::to_bf16(nd(gen));
  for (int t = 0; t < Lp; ++t)
    for (int h = 0; h < H; ++h) {
      ab[t * 2 * H + h] = cpux::to_bf16(nd(gen) - 2.0f);
      ab[t * 2 * H + H + h] = cpux::to_bf16(1.5f * nd(gen));
    }
  for (int h = 0; h < H; ++h)
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) {
        const float s = 0.05f * nd(gen);
        S0[(size_t)h * DKV + k * LIN_DV + v] = s;
        S[gdn_state_at(h, k, v)] = s;
      }
  std::memset(o, 0xff, (size_t)Lp * LIN_O * 2);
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

  // the CPU reference (as test_gdn_prefill_mxint8.cpp)
  std::vector<float> a((size_t)L * H), b(a.size()), abf((size_t)L * H * 3);
  for (int t = 0; t < L; ++t)
    for (int h = 0; h < H; ++h) {
      a[(size_t)t * H + h] = cpux::from_bf16(ab[t * 2 * H + h]);
      b[(size_t)t * H + h] = cpux::from_bf16(ab[t * 2 * H + H + h]);
    }
  cpux::decay_beta(a.data(), b.data(), A.data(), dt.data(), L, abf.data());
  std::vector<uint16_t> o_ref((size_t)L * LIN_O);
  cpux::gdn_recurrence(qkv, abf.data(), L, true, S0.data(), o_ref.data());
  double on = 0, od = 0, sn = 0, sd = 0;
  size_t bad = 0;
  for (size_t i = 0; i < o_ref.size(); ++i) {
    const double g = cpux::from_bf16(o[i]), r = cpux::from_bf16(o_ref[i]);
    on += (g - r) * (g - r);
    od += r * r;
    bad += !std::isfinite(g);
  }
  for (int h = 0; h < H; ++h)
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) {
        const double g = S[gdn_state_at(h, k, v)], r = S0[(size_t)h * DKV + k * LIN_DV + v];
        sn += (g - r) * (g - r);
        sd += r * r;
        bad += !std::isfinite(g);
      }
  const double orel = std::sqrt(on / od), srel = std::sqrt(sn / sd);
  size_t o_nan = 0, o_poison = 0, o_zero = 0, s_nan = 0;
  for (size_t i = 0; i < (size_t)L * LIN_O; ++i) {
    o_nan += !std::isfinite(cpux::from_bf16(o[i]));
    o_poison += o[i] == 0xffff;
    o_zero += o[i] == 0;
  }
  for (size_t i = 0; i < kStateFloats; ++i) s_nan += !std::isfinite(S[i]);
  for (int h = 0; h < H; ++h) { // tokens of each v head that were written (column 0: heads 0..11)
    int rows = 0;
    for (int t = 0; t < L; ++t) rows += o[(size_t)t * LIN_O + h * LIN_DV] != 0xffff;
    std::printf(" h%d:%d", h, rows);
  }
  std::printf("\n");
  std::printf("o: NaN %zu (poison %zu), zero %zu of %d; S: NaN %zu of %zu\n", o_nan, o_poison, o_zero, L * LIN_O,
              s_nan, kStateFloats);
  const bool ok = orel < 1e-2 && srel < 1e-2 && !bad;
  std::printf("trace L %d: o rel L2 %.2e  S rel L2 %.2e  NaN %zu  %s\n", L, orel, srel, bad, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
