//===- test_gdn_decode.cpp - the gdn_decode app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A linear layer's middle for one decode token on the NPU (12 cores) against
// cpux::conv1d_silu, decay_beta, gdn_recurrence (unscaled) and gated_norm, and
// the a | b projection in the test (cpux::alpha_beta has the 35B's D): random qkv row, conv w and state, x, alpha / beta weights,
// state S (slab-major), z, ssm_norm. Then a runlist of 16 calls (timed; the
// states are updated in place by each). The tensors sit in 3 BOs as the
// engine's arenas (a kernel takes at most 6 arguments). The conv1d app on the
// same inputs gives the conv the NPU computes: fed to the CPU rule, it
// separates the rule's error from the SiLU approximation's.
//
//   test_gdn_decode.exe --package DIR [--iters N]
//
//===----------------------------------------------------------------------===//

#include "conv1d_seq.hpp"
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen_model.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>

int main(int argc, char **argv) {
  std::string package;
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  constexpr int H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV;
  // x has the D of the package (the config); qwen_model.hpp's D is the 35B's.
  constexpr int DX = gdn_decode::D;
  static_assert(gdn_decode::V_HEADS == H && gdn_decode::DK == LIN_DK && gdn_decode::DV == LIN_DV);
  constexpr size_t kStateFloats = (size_t)H * DKV;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  // activations: raw | x | z | y; weights: conv_w | ab_w | ssm_norm; cache: conv state | S
  constexpr size_t kRaw = 0, kX = kRaw + LIN_QKV * 2, kZ = kX + DX * 2, kY = kZ + LIN_O * 2, kAct = kY + LIN_O * 2;
  constexpr size_t kCw = 0, kAbw = kCw + 4 * LIN_QKV * 2, kNw = kAbw + (size_t)H * gdn_decode::ABW_WORDS * 4,
                   kWts = kNw + LIN_DV * 2;
  constexpr size_t kCst = 0, kS = kCst + 3 * LIN_QKV * 2, kCache = kS + kStateFloats * 4;
  xrt::bo act = xrt::ext::bo{device, kAct}, wts = xrt::ext::bo{device, kWts}, cache = xrt::ext::bo{device, kCache};
  uint8_t *pa = act.map<uint8_t *>(), *pw = wts.map<uint8_t *>(), *pc = cache.map<uint8_t *>();
  uint16_t *raw = (uint16_t *)(pa + kRaw), *x = (uint16_t *)(pa + kX), *z = (uint16_t *)(pa + kZ),
           *y = (uint16_t *)(pa + kY), *cw = (uint16_t *)(pw + kCw), *nw = (uint16_t *)(pw + kNw),
           *cst = (uint16_t *)(pc + kCst);
  float *S = (float *)(pc + kS);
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
  gdn_decode::pack_ab_w((uint32_t *)(pw + kAbw), alpha.data(), beta.data(), A.data(), dt.data());
  std::memset(y, 0xff, (size_t)LIN_O * 2);
  for (xrt::bo *b : {&act, &wts, &cache}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  {
    constexpr unsigned A = 0, W = A + 1, C = A + 2;
    apps["gdn_decode"] = npu.create_app(std::make_unique<gdn_decode::metadata>(
        Bind{A, kRaw}, Bind{W, kCw}, Bind{C, kCst}, Bind{A, kX}, Bind{W, kAbw}, Bind{C, kS}, Bind{A, kZ}, Bind{W, kNw},
        Bind{A, kY}));
  }
  const std::vector<xrt::bo> args{act, wts, cache};
  npu.runlist("one").add(apps.at("gdn_decode"), args);
  // conv1d app: its own copy of the conv state, its output after it
  xrt::bo aux = xrt::ext::bo{device, (size_t)4 * LIN_QKV * 2};
  std::memcpy(aux.map<uint8_t *>(), cst0.data(), cst0.size() * 2);
  aux.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  {
    constexpr unsigned A = 0, W = A + 1, X = A + 2;
    apps["conv1d_1"] = npu.create_app(std::make_unique<conv1d::metadata>(1, Bind{A, kRaw}, Bind{W, kCw}, Bind{X, 0},
                                                                         Bind{X, 3 * LIN_QKV * 2}, Bind{X, 0}));
  }
  npu.runlist("conv").add(apps.at("conv1d_1"), {act, wts, aux});
  for (int i = 0; i < 16; ++i) npu.runlist("many").add(apps.at("gdn_decode"), args);
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  npu.runlist("conv").run_ms();
  aux.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  npu.runlist("one").run_ms();
  for (xrt::bo *b : {&act, &cache}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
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
  size_t bad = 0;
  for (int i = 0; i < LIN_O; ++i) {
    const double g = cpux::from_bf16(y[i]), r = cpux::from_bf16(y_ref[i]);
    yn += (g - r) * (g - r);
    yd += r * r;
    bad += !std::isfinite(g);
  }
  for (int h = 0; h < H; ++h)
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) {
        const double g = S[gdn_state_at(h, k, v)], r = S1[(size_t)h * DKV + k * LIN_DV + v];
        sn += (g - r) * (g - r);
        sd += r * r;
        bad += !std::isfinite(g);
      }
  size_t st_diff = 0;
  for (size_t i = 0; i < st.size(); ++i) st_diff += cst[i] != st[i];
  const double yrel = std::sqrt(yn / yd), srel = std::sqrt(sn / sd);
  // the CPU rule and norm on the NPU's conv (the conv1d app's arithmetic)
  {
    std::vector<float> S2 = S0;
    std::vector<uint16_t> o2(LIN_O), y2(LIN_O);
    cpux::gdn_recurrence((const uint16_t *)(aux.map<uint8_t *>() + 3 * LIN_QKV * 2), ab.data(), 1, false, S2.data(),
                         o2.data());
    cpux::gated_norm(o2.data(), z, nw, 1, y2.data());
    double n1 = 0, d1 = 0, n2 = 0, d2 = 0;
    for (int i = 0; i < LIN_O; ++i) {
      const double g = cpux::from_bf16(y[i]), r = cpux::from_bf16(y2[i]);
      n1 += (g - r) * (g - r);
      d1 += r * r;
    }
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < LIN_DK; ++k)
        for (int v = 0; v < LIN_DV; ++v) {
          const double g = S[gdn_state_at(h, k, v)], r = S2[(size_t)h * DKV + k * LIN_DV + v];
          n2 += (g - r) * (g - r);
          d2 += r * r;
        }
    std::printf("on the NPU's conv: y rel L2 %.2e  S rel L2 %.2e\n", std::sqrt(n1 / d1), std::sqrt(n2 / d2));
  }
  const bool ok = yrel < 1e-2 && srel < 1e-3 && !bad && !st_diff;
  npu_utils::npu_runlist &many = npu.runlist("many");
  many.run_ms();
  double best = 1e9, sum = 0;
  for (int i = 0; i < iters; ++i) {
    const double t = many.run_ms();
    best = std::min(best, t);
    sum += t;
  }
  std::printf("decode  y rel L2 %.2e  S rel L2 %.2e  conv state %zu diff  NaN %zu  %s   %7.1f us/call (best of %d, "
              "mean %.1f)\n",
              yrel, srel, st_diff, bad, ok ? "PASS" : "FAIL", best * 1000 / 16, iters, sum / iters * 1000 / 16);
  return ok ? 0 : 1;
}
