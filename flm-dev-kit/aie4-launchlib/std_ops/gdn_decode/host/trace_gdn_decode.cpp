//===- trace_gdn_decode.cpp - `make trace`: the traced ELF on the NPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Runs the ELF of the trace build (aiecc, the design's own runtime sequence: one
// buffer a tensor, as the Binds of sequence_fused) with plain XRT. The inputs and the
// CPU check are those of test_gdn_decode.cpp. Launch 0 is checked; the traces of all launches go to
// trace.bin (appended). AIE_TRACE_SIZE / AIE_TRACE_INDEX come from trace.mk.
//
//   trace_gdn_decode.exe <program>.elf
//
//===----------------------------------------------------------------------===//

#include "aie_trace.hpp" // NPU_Visualization/design/targets/aie4/host
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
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
  constexpr int LAUNCHES = 2, TIMEOUT_MS = 5000;
  constexpr int H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV;
  constexpr int DX = gdn_decode::D;
  static_assert(gdn_decode::V_HEADS == H && gdn_decode::DK == LIN_DK && gdn_decode::DV == LIN_DV);
  constexpr size_t kStateFloats = (size_t)H * DKV;
  xrt::device device(0);
  xrt::elf elf{argv[1]};
  xrt::hw_context context(device, elf);
  auto kernel = xrt::ext::kernel(context, "main:sequence");
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  // one buffer a tensor, in the argument order of the sequence (and of sequence_fused)
  const size_t bytes[] = {(gdn_decode::Z_OFFSET + LIN_O) * 2, 4 * LIN_QKV * 2, 3 * LIN_QKV * 2, DX * 2,
                          (size_t)H * gdn_decode::ABW_WORDS * 4, kStateFloats * 4, LIN_DV * 2, LIN_O * 2};
  std::vector<xrt::bo> bo;
  for (size_t n : bytes) bo.push_back(xrt::ext::bo{device, n});
  uint16_t *raw = bo[0].map<uint16_t *>(), *cw = bo[1].map<uint16_t *>(), *cst = bo[2].map<uint16_t *>(),
           *x = bo[3].map<uint16_t *>(), *z = raw + gdn_decode::Z_OFFSET, *nw = bo[6].map<uint16_t *>(),
           *y = bo[7].map<uint16_t *>();
  uint32_t *abw = bo[4].map<uint32_t *>();
  float *S = bo[5].map<float *>();
  std::vector<uint16_t> alpha((size_t)DX * H), beta(alpha.size()), cst0((size_t)3 * LIN_QKV);
  std::vector<float> A(H), dt(H), S0(kStateFloats);
  auto fill = [&](uint16_t *b, size_t n, float scale, float bias) {
    for (size_t i = 0; i < n; ++i) b[i] = cpux::to_bf16(bias + scale * nd(gen));
  };
  fill(raw, LIN_QKV, 1.0f, 0.0f);
  fill(cw, 4 * LIN_QKV, 0.5f, 0.0f);
  fill(cst, 3 * LIN_QKV, 1.0f, 0.0f);
  std::memcpy(cst0.data(), cst, cst0.size() * 2);
  fill(x, DX, 1.0f, 0.0f);
  fill(z, LIN_O, 1.0f, 0.0f);
  fill(nw, LIN_DV, 0.1f, 1.0f);
  for (auto &v : alpha) v = cpux::to_bf16(0.03f * nd(gen));
  for (auto &v : beta) v = cpux::to_bf16(0.03f * nd(gen));
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.5f * nd(gen));
    dt[h] = 0.5f * nd(gen);
  }
  for (int h = 0; h < H; ++h)
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) {
        const float s = 0.05f * nd(gen);
        S0[(size_t)h * DKV + k * LIN_DV + v] = s;
        S[gdn_state_at(h, k, v)] = s;
      }
  gdn_decode::pack_ab_w(abw, alpha.data(), beta.data(), A.data(), dt.data());
  std::memset(y, 0xff, (size_t)LIN_O * 2);
  for (xrt::bo &b : bo) b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  aie_trace::Buffer trace{device};
  std::vector<uint16_t> y0(LIN_O), cst1(cst0.size());
  std::vector<float> S1npu(kStateFloats);
  for (int t = 0; t < LAUNCHES; ++t) {
    xrt::run run(kernel);
    for (size_t i = 0; i < bo.size(); ++i) run.set_arg((int)i, bo[i]);
    if (trace) run.set_arg(trace.index(), trace.bo()); // buffer_index of trace.toml
    run.start();
    const auto state = run.wait(std::chrono::milliseconds(TIMEOUT_MS));
    if (trace) { // also on a hang: the trace shows where it stopped
      trace.save("trace.bin", /*append=*/t > 0);
      trace.clear();
    }
    if (state != ERT_CMD_STATE_COMPLETED) {
      std::fprintf(stderr, "launch %d: ert state %d\n", t, int(state));
      return 1;
    }
    if (t == 0) {
      for (int i : {2, 5, 7}) bo[i].sync(XCL_BO_SYNC_BO_FROM_DEVICE); // conv_state, S, y
      std::memcpy(y0.data(), y, y0.size() * 2);
      std::memcpy(cst1.data(), cst, cst1.size() * 2);
      for (int h = 0; h < H; ++h)
        for (int k = 0; k < LIN_DK; ++k)
          for (int v = 0; v < LIN_DV; ++v) S1npu[(size_t)h * DKV + k * LIN_DV + v] = S[gdn_state_at(h, k, v)];
    }
  }

  // the CPU reference of launch 0 (as test_gdn_decode.cpp)
  std::vector<uint16_t> conv(LIN_QKV), st = cst0, o_ref(LIN_O), y_ref(LIN_O);
  cpux::conv1d_silu(raw, cw, 1, st.data(), conv.data());
  std::vector<float> a(H), b(H), ab((size_t)H * 3);
  for (int k = 0; k < DX; ++k)
    for (int h = 0; h < H; ++h) {
      a[h] += cpux::from_bf16(x[k]) * cpux::from_bf16(alpha[(size_t)k * H + h]);
      b[h] += cpux::from_bf16(x[k]) * cpux::from_bf16(beta[(size_t)k * H + h]);
    }
  for (int h = 0; h < H; ++h) {
    a[h] = cpux::round_to_bf16(a[h]);
    b[h] = cpux::round_to_bf16(b[h]);
  }
  cpux::decay_beta(a.data(), b.data(), A.data(), dt.data(), 1, ab.data());
  std::vector<float> S1 = S0;
  cpux::gdn_recurrence(conv.data(), ab.data(), 1, false, S1.data(), o_ref.data());
  cpux::gated_norm(o_ref.data(), z, nw, 1, y_ref.data());

  double yn = 0, yd = 0, sn = 0, sd = 0;
  size_t bad = 0, st_diff = 0;
  for (int i = 0; i < LIN_O; ++i) {
    const double g = cpux::from_bf16(y0[i]), r = cpux::from_bf16(y_ref[i]);
    yn += (g - r) * (g - r);
    yd += r * r;
    bad += !std::isfinite(g);
  }
  for (size_t i = 0; i < kStateFloats; ++i) {
    const double g = S1npu[i], r = S1[i];
    sn += (g - r) * (g - r);
    sd += r * r;
    bad += !std::isfinite(g);
  }
  for (size_t i = 0; i < st.size(); ++i) st_diff += cst1[i] != st[i];
  const double yrel = std::sqrt(yn / yd), srel = std::sqrt(sn / sd);
  const bool ok = yrel < 1e-2 && srel < 1e-3 && !bad && !st_diff;
  std::printf("trace launch 0: y rel L2 %.2e  S rel L2 %.2e  conv state %zu diff  NaN %zu  %s (%d launches)\n", yrel,
              srel, st_diff, bad, ok ? "PASS" : "FAIL", LAUNCHES);
  return ok ? 0 : 1;
}
