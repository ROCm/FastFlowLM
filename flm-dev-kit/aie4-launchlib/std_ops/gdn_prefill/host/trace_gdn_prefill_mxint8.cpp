//===- trace_gdn_prefill_mxint8.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence:
// qkv, ab, ab_w, S, o; one plain call of TRACE_L tokens) with plain XRT. The
// qkv rows are MXINT8 (common/mxint8_ref.hpp); the check is bit-exact against the
// CPU model gdn_prefill_mxint8_ref.hpp for the heads that ran. The trace goes to trace.bin.
//
//   trace_gdn_prefill_mxint8.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_mxint8_params.hpp"
#include "gdn_prefill_mxint8_ref.hpp"
struct _mx_hdr_guard {}
#define namespace ; namespace
#include "mxint8_ref.hpp"
#undef namespace
#include "qwen_model.hpp"

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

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
  constexpr int CV = gdn_prefill_mxint8_ref::CV, O_ROW = gdn_prefill_mxint8_ref::O_ROW;
  constexpr size_t ROWB = (size_t)gdn_prefill_mxint8::QKV_ROW_WORDS * 4;
  constexpr size_t OB = (size_t)gdn_prefill_mxint8::O_ROW_WORDS * 4, HB = LIN_DV / 32 * 33; // MX33 o row, a head
  constexpr int Lc = (L + gdn_prefill_mxint8::CHUNK - 1) / gdn_prefill_mxint8::CHUNK * gdn_prefill_mxint8::CHUNK;
  for (size_t n : {(size_t)Lp * ROWB, (size_t)Lp * 2 * H * 2, (size_t)H * gdn_decode::ABW_WORDS * 4,
                   kStateFloats * 4, (size_t)Lc * OB})
    bo.push_back(xrt::ext::bo{device, n});
  uint8_t *qmx = bo[0].map<uint8_t *>();
  uint16_t *ab = bo[1].map<uint16_t *>();
  uint8_t *o = bo[4].map<uint8_t *>();
  float *S = bo[3].map<float *>();
  std::vector<float> A(H), dt(H), S0(kStateFloats);
  std::vector<uint16_t> qbf((size_t)Lp * CV);
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.7f * nd(gen) - 0.5f);
    dt[h] = 0.5f * nd(gen);
  }
  std::vector<uint16_t> zero((size_t)D * H, 0);
  gdn_decode::pack_ab_w(bo[2].map<uint32_t *>(), zero.data(), zero.data(), A.data(), dt.data());
  {
    std::vector<float> x(CV), y(CV);
    std::vector<int8_t> m(CV);
    std::vector<uint8_t> E(CV / 32);
    for (int t = 0; t < Lp; ++t) {
      for (float &v : x) v = nd(gen);
      mxint8_ref::quantize(x.data(), CV, m.data(), E.data());
      mxint8_ref::pack33(m.data(), E.data(), CV, qmx + (size_t)t * ROWB);
      mxint8_ref::dequantize(m.data(), E.data(), CV, y.data());
      for (int i = 0; i < CV; ++i) qbf[(size_t)t * CV + i] = cpux::to_bf16(y[i]);
    }
  }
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
  std::memset(o, 0xff, (size_t)Lc * OB);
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

  // the CPU model of the kernel, bit for bit; only the heads that ran (o row 0 written) are compared
  std::vector<float> o_ref((size_t)L * O_ROW), S_ref(S0);
  gdn_prefill_mxint8_ref::run(qbf.data(), ab, A.data(), dt.data(), L, L, S_ref.data(), o_ref.data());
  std::vector<uint8_t> ob_ref((size_t)L * OB); // the model o rounded to MX33 (the HW conversion rule)
  for (int t = 0; t < L; ++t) mxint8_ref::round_mx33(o_ref.data() + (size_t)t * O_ROW, O_ROW, ob_ref.data() + t * OB, nullptr);
  size_t odiff = 0, sdiff = 0, nan = 0;
  int heads = 0;
  for (int h = 0; h < H; ++h) {
    if (o[h * HB] == 0xff && o[h * HB + 1] == 0xff) continue;
    ++heads;
    for (int t = 0; t < L; ++t)
      for (size_t b = 0; b < HB; ++b) odiff += o[t * OB + h * HB + b] != ob_ref[t * OB + h * HB + b];
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) {
        const float g = S[gdn_state_at(h, k, v)], r = S_ref[(size_t)h * DKV + k * LIN_DV + v];
        sdiff += std::memcmp(&g, &r, 4) != 0, nan += !std::isfinite(g);
      }
  }
  const bool ok = heads && !odiff && !sdiff && !nan;
  std::printf("trace L %d: %d heads ran; bit-exact vs CPU model (o: MX33 bytes): o diff %zu S diff %zu NaN %zu  %s\n", L, heads, odiff,
              sdiff, nan, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
