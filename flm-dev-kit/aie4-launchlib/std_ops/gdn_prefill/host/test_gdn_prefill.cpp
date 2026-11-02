//===- test_gdn_prefill.cpp - the gdn_prefill app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A random state (slab-major), conv output rows and raw a|b; the gated
// delta rule over L tokens on the NPU (12 cores) against cpux::decay_beta and
// gdn_recurrence (scaled, as prefill), then a runlist of 4 calls (timed; the
// state is updated in place by each).
//
//   test_gdn_prefill.exe --package DIR [--L 1,37,256,2048] [--iters N]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "gdn_prefill_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "qwen_model.hpp"

#include <cmath>
#include <map>
#include <cstdio>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  std::string package, Ls = "16,37,256";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  std::vector<int> lens;
  std::stringstream ss(Ls);
  for (std::string s; std::getline(ss, s, ',');) lens.push_back(std::stoi(s));
  constexpr int H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV;
  constexpr size_t kStateFloats = (size_t)H * DKV;
  constexpr int kMany = 4;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(9);
  std::normal_distribution<float> nd(0, 1);
  // A, dt_bias in ab_w's records (the projection weights are not read)
  xrt::bo abw = xrt::ext::bo{device, (size_t)H * gdn_decode::ABW_WORDS * 4};
  std::vector<float> A(H), dt(H);
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.7f * nd(gen) - 0.5f);
    dt[h] = 0.5f * nd(gen);
  }
  {
    std::vector<uint16_t> zero((size_t)D * H, 0);
    gdn_decode::pack_ab_w(abw.map<uint32_t *>(), zero.data(), zero.data(), A.data(), dt.data());
    abw.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  struct Case {
    int L, Lp;
    xrt::bo qkv, ab, S, o;
    std::vector<float> S0;
  };
  std::vector<Case> cases;
  for (int L : lens) {
    const int Lp = (L + 15) / 16 * 16;
    Case c{L, Lp, xrt::ext::bo{device, (size_t)Lp * LIN_QKV * 2}, xrt::ext::bo{device, (size_t)Lp * 2 * H * 2},
           xrt::ext::bo{device, kStateFloats * 4}, xrt::ext::bo{device, (size_t)Lp * LIN_O * 2}, {}};
    for (size_t i = 0; i < (size_t)Lp * LIN_QKV; ++i) c.qkv.map<uint16_t *>()[i] = cpux::to_bf16(nd(gen));
    for (int t = 0; t < Lp; ++t)
      for (int h = 0; h < H; ++h) {
        c.ab.map<uint16_t *>()[t * 2 * H + h] = cpux::to_bf16(nd(gen) - 2.0f);
        c.ab.map<uint16_t *>()[t * 2 * H + H + h] = cpux::to_bf16(1.5f * nd(gen));
      }
    c.S0.resize(kStateFloats);
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < LIN_DK; ++k)
        for (int v = 0; v < LIN_DV; ++v) {
          const float s = 0.05f * nd(gen);
          c.S0[(size_t)h * DKV + k * LIN_DV + v] = s;
          c.S.map<float *>()[gdn_state_at(h, k, v)] = s;
        }
    std::memset(c.o.map<char *>(), 0xff, (size_t)Lp * LIN_O * 2);
    for (xrt::bo *b : {&c.qkv, &c.ab, &c.S, &c.o}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const std::string key = std::format("gdn_prefill_{}", L);
    apps[key] = npu.create_app(std::make_unique<gdn_prefill::metadata>(L, 2 * LIN_V_HEADS, Bind{0, 0}, Bind{1, 0},
                                                                       Bind{2, 0}, Bind{3, 0}, Bind{4, 0}));
    npu.runlist("one_" + key).add(apps.at(key), {c.qkv, c.ab, abw, c.S, c.o});
    for (int i = 0; i < kMany; ++i) npu.runlist("many_" + key).add(apps.at(key), {c.qkv, c.ab, abw, c.S, c.o});
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(),
              npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const std::string key = std::format("gdn_prefill_{}", c.L);
    npu.runlist("one_" + key).run_ms();
    c.o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.S.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::vector<float> a((size_t)c.L * H), b(a.size()), ab((size_t)c.L * H * 3);
    for (int t = 0; t < c.L; ++t)
      for (int h = 0; h < H; ++h) {
        a[(size_t)t * H + h] = cpux::from_bf16(c.ab.map<uint16_t *>()[t * 2 * H + h]);
        b[(size_t)t * H + h] = cpux::from_bf16(c.ab.map<uint16_t *>()[t * 2 * H + H + h]);
      }
    cpux::decay_beta(a.data(), b.data(), A.data(), dt.data(), c.L, ab.data());
    std::vector<uint16_t> o_ref((size_t)c.L * LIN_O);
    std::vector<float> S1 = c.S0;
    cpux::gdn_recurrence(c.qkv.map<uint16_t *>(), ab.data(), c.L, true, S1.data(), o_ref.data());

    double on = 0, od = 0, sn = 0, sd = 0;
    size_t bad = 0;
    for (size_t i = 0; i < o_ref.size(); ++i) {
      const double g = cpux::from_bf16(c.o.map<uint16_t *>()[i]), r = cpux::from_bf16(o_ref[i]);
      on += (g - r) * (g - r);
      od += r * r;
      bad += !std::isfinite(g);
    }
    for (int h = 0; h < H; ++h)
      for (int k = 0; k < LIN_DK; ++k)
        for (int v = 0; v < LIN_DV; ++v) {
          const double g = c.S.map<float *>()[gdn_state_at(h, k, v)], r = S1[(size_t)h * DKV + k * LIN_DV + v];
          sn += (g - r) * (g - r);
          sd += r * r;
          bad += !std::isfinite(g);
        }
    const double orel = std::sqrt(on / od), srel = std::sqrt(sn / sd);
    const bool ok = orel < 1e-2 && srel < 1e-2 && !bad;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + key);
    many.run_ms();
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t);
      sum += t;
    }
    std::printf("L %5d  o rel L2 %.2e  S rel L2 %.2e  NaN %zu  %s   %9.1f us/call (best of %d, mean %.1f)  %.2f us/token\n",
                c.L, orel, srel, bad, ok ? "PASS" : "FAIL", best * 1000 / kMany, iters, sum / iters * 1000 / kMany,
                best * 1000 / kMany / c.L);
  }
  return fails ? 1 : 0;
}
