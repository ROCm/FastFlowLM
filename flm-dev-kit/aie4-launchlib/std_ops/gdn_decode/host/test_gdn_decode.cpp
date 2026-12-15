//===- test_gdn_decode.cpp - the gdn_decode app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A linear layer's middle for one decode token on the NPU (12 cores) against
// cpux::conv1d_silu, decay_beta, gdn_recurrence (unscaled) and gated_norm, and
// the a | b projection in the test (cpux::alpha_beta has the 35B's D): random
// qkv row, conv w and state, x, alpha / beta weights, state S (slab-major), z,
// ssm_norm. The tensors sit in 3 BOs as the engine's arenas (a kernel takes at
// most 6 arguments); z sits in the qkvz BO at Z_OFFSET. The conv1d app on the
// same inputs gives the conv the NPU computes: fed to the CPU rule, it
// separates the rule's error from the SiLU approximation's (35B shape only).
//
// Shapes: the CPU reference is the 35B's (LIN_V_HEADS v heads, LIN_QKV channels). A package with
// another V_HEADS (QK_HEADS = V_HEADS / QK_REP, QK_REP 2 or 1) gets the 35B data by head
// h -> h % LIN_V_HEADS (q, k head g -> the one of 35B v head g QK_REP % LIN_V_HEADS, i.e. g % 16 at
// QK_REP 2): the heads are independent, so the output of head h must equal the CPU's of head
// h % LIN_V_HEADS. This checks the edge shapes (V_HEADS 24, 36, ...; make test CONFIG=...).
//
// Checks (cosine and relative L2 of y and S, conv state bit for bit):
//   cold      one call (not a rerun) from the start state, against the CPU
//   chain     --calls + 1 calls without rerun from the start state (the states
//             change in place), against the CPU chain of as many steps. The
//             rel L2 of S grows to the steady state of the SiLU approximation's
//             bias, so its gate is looser.
//   timed     the runlist of 1 cold call + --calls reruns (only the runtime
//             sequence) from the start state, y poisoned (0xff): y, the conv
//             state and S must equal the chain's, bit for bit.
// Timing: that runlist runs once untimed, then --iters times timed: the median
// and the range of us / call. A runlist of 20 calls without rerun is the warm
// number (reset and state load in each call, as the engine).
//
//   test_gdn_decode.exe --package DIR [--iters N] [--calls N] [--save FILE] [--cmp FILE]
//
// --save writes y, the conv state and S of the cold call to FILE; --cmp
// compares them with a FILE of an earlier run, bit for bit.
//
//===----------------------------------------------------------------------===//

#include "conv1d_seq.hpp"
#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

namespace {

struct Err {
  double rel, cos;
};

/// Relative L2 error and cosine of got(i) against ref(i), i < n.
template <typename Got, typename Ref> Err compare(size_t n, Got got, Ref ref) {
  double dd = 0, rr = 0, gr = 0, gg = 0;
  for (size_t i = 0; i < n; ++i) {
    const double g = got(i), r = ref(i);
    dd += (g - r) * (g - r);
    rr += r * r;
    gr += g * r;
    gg += g * g;
  }
  return {std::sqrt(dd / rr), gr / std::sqrt(gg * rr)};
}

} // namespace

int main(int argc, char **argv) {
  std::string package, save, cmp;
  int iters = 5, calls = 100;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
  }
  namespace pk = gdn_decode;
  // H, DKV, LIN_QKV: the 35B's (the CPU reference). V, QKH, ROWV: the package's.
  constexpr int H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV;
  constexpr int V = pk::V_HEADS, QKH = pk::QK_HEADS, ROWV = pk::ROW_LEN, PO = V * LIN_DV;
  constexpr int BQK = (LIN_QKV - H * LIN_DV) / 2 / LIN_DK; // q (or k) heads of the 35B row
  constexpr int DX = pk::D;                                // x has the D of the package (the config)
  static_assert(pk::DK == LIN_DK && pk::DV == LIN_DV && QKH * pk::QK_REP == V);
  static_assert(H == 2 * BQK, "the 35B: 2 v heads a q, k head");
  // q, k head g of the package -> the 35B's q, k head of the 35B v head g QK_REP % H
  auto qk_src = [](size_t g) { return (g * pk::QK_REP % H) / 2; };
  constexpr bool kModel = V == H && ROWV == LIN_QKV; // the 35B's shape: the conv1d app runs too
  constexpr size_t kStateFloats = (size_t)V * DKV;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  // activations: qkvz (raw, z at Z_OFFSET) | x | y; weights: conv_w | ab_w | ssm_norm; cache: conv state | S
  constexpr size_t kRaw = 0, kZ = kRaw + pk::Z_OFFSET * 2, kX = kZ + PO * 2, kY = kX + DX * 2, kAct = kY + PO * 2;
  constexpr size_t kCw = 0, kAbw = kCw + 4 * ROWV * 2, kNw = kAbw + (size_t)V * pk::ABW_WORDS * 4,
                   kWts = kNw + LIN_DV * 2;
  constexpr size_t kCst = 0, kS = kCst + 3 * ROWV * 2, kCache = kS + kStateFloats * 4;
  xrt::bo act = xrt::ext::bo{device, kAct}, wts = xrt::ext::bo{device, kWts}, cache = xrt::ext::bo{device, kCache};
  uint8_t *pa = act.map<uint8_t *>(), *pw = wts.map<uint8_t *>(), *pc = cache.map<uint8_t *>();
  uint16_t *raw = (uint16_t *)(pa + kRaw), *x = (uint16_t *)(pa + kX), *z = (uint16_t *)(pa + kZ),
           *y = (uint16_t *)(pa + kY), *cw = (uint16_t *)(pw + kCw), *nw = (uint16_t *)(pw + kNw),
           *cst = (uint16_t *)(pc + kCst);
  float *S = (float *)(pc + kS);
  // The 35B's data (base_*) and the package's, by the channel map src: package channel -> 35B channel
  auto src = [&](size_t p) -> size_t {
    if (p < (size_t)QKH * LIN_DK) return qk_src(p / LIN_DK) * LIN_DK + p % LIN_DK;                         // q
    p -= (size_t)QKH * LIN_DK;
    if (p < (size_t)QKH * LIN_DK) return (size_t)BQK * LIN_DK + qk_src(p / LIN_DK) * LIN_DK + p % LIN_DK; // k
    p -= (size_t)QKH * LIN_DK;
    return (size_t)2 * BQK * LIN_DK + (p / LIN_DV % H) * LIN_DV + p % LIN_DV;                              // v
  };
  std::vector<uint16_t> b_raw(LIN_QKV), b_cw((size_t)4 * LIN_QKV), b_cst((size_t)3 * LIN_QKV), b_z(H * LIN_DV);
  std::vector<uint16_t> alpha((size_t)DX * H), beta(alpha.size());
  std::vector<float> A(H), dt(H), S0((size_t)H * DKV);
  auto fill = [&](uint16_t *b, size_t n, float scale, float bias) {
    for (size_t i = 0; i < n; ++i) b[i] = cpux::to_bf16(bias + scale * nd(gen));
  };
  fill(b_raw.data(), LIN_QKV, 1.0f, 0.0f);
  fill(b_cw.data(), 4 * LIN_QKV, 0.5f, 0.0f);
  fill(b_cst.data(), 3 * LIN_QKV, 1.0f, 0.0f);
  fill(x, DX, 1.0f, 0.0f);
  fill(b_z.data(), H * LIN_DV, 1.0f, 0.0f);
  fill(nw, LIN_DV, 0.1f, 1.0f);
  for (auto &v : alpha) v = cpux::to_bf16(0.03f * nd(gen));
  for (auto &v : beta) v = cpux::to_bf16(0.03f * nd(gen));
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.5f * nd(gen));
    dt[h] = 0.5f * nd(gen);
  }
  for (size_t i = 0; i < S0.size(); ++i) S0[i] = 0.05f * nd(gen);
  const std::vector<uint16_t> cst0 = b_cst;
  // the package's tensors: head h of the package has the data of head h % H
  for (int p = 0; p < ROWV; ++p) {
    raw[p] = b_raw[src(p)];
    for (int t = 0; t < 4; ++t) cw[(size_t)t * ROWV + p] = b_cw[(size_t)t * LIN_QKV + src(p)];
    for (int t = 0; t < 3; ++t) cst[(size_t)t * ROWV + p] = b_cst[(size_t)t * LIN_QKV + src(p)];
  }
  for (int i = 0; i < PO; ++i) z[i] = b_z[i % (H * LIN_DV)];
  std::vector<uint16_t> alpha_p((size_t)DX * V), beta_p(alpha_p.size());
  std::vector<float> A_p(V), dt_p(V);
  for (int h = 0; h < V; ++h) {
    A_p[h] = A[h % H];
    dt_p[h] = dt[h % H];
    for (int k = 0; k < DX; ++k) {
      alpha_p[(size_t)k * V + h] = alpha[(size_t)k * H + h % H];
      beta_p[(size_t)k * V + h] = beta[(size_t)k * H + h % H];
    }
  }
  for (int h = 0; h < V; ++h)
    for (int k = 0; k < LIN_DK; ++k)
      for (int v = 0; v < LIN_DV; ++v) S[gdn_state_at(h, k, v)] = S0[(size_t)(h % H) * DKV + k * LIN_DV + v];
  pk::pack_ab_w((uint32_t *)(pw + kAbw), alpha_p.data(), beta_p.data(), A_p.data(), dt_p.data());
  std::memset(y, 0xff, (size_t)PO * 2);
  for (xrt::bo *b : {&act, &wts, &cache}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  const std::vector<xrt::bo> args{act, wts, cache};
  {
    constexpr unsigned A = 0, W = A + 1, C = A + 2;
    auto make = [&](bool rerun) {
      auto meta = std::make_unique<pk::metadata>(Bind{A, kRaw}, Bind{W, kCw}, Bind{C, kCst}, Bind{A, kX},
                                                 Bind{W, kAbw}, Bind{C, kS}, Bind{W, kNw}, Bind{A, kY});
      meta->rerun = rerun;
      return npu.create_app(std::move(meta));
    };
    apps["gdn_decode"] = make(false);
    apps["gdn_decode_rerun"] = make(true);
  }
  npu.runlist("one").add(apps.at("gdn_decode"), args);
  // conv1d app (35B shape): its own copy of the conv state, its output after it
  xrt::bo aux = xrt::ext::bo{device, (size_t)4 * LIN_QKV * 2};
  if constexpr (kModel) {
    std::memcpy(aux.map<uint8_t *>(), cst0.data(), cst0.size() * 2);
    aux.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    constexpr unsigned A = 0, W = A + 1, X = A + 2;
    apps["conv1d_1"] = npu.create_app(std::make_unique<conv1d::metadata>(1, Bind{A, kRaw}, Bind{W, kCw}, Bind{X, 0},
                                                                         Bind{X, 3 * LIN_QKV * 2}, Bind{X, 0}));
    npu.runlist("conv").add(apps.at("conv1d_1"), {act, wts, aux});
  }
  const int warm_calls = 20;
  for (int i = 0; i <= calls; ++i) {
    npu.runlist("chain").add(apps.at("gdn_decode"), args);
    npu.runlist("time").add(apps.at("gdn_decode_rerun"), args);
  }
  for (int i = 0; i < warm_calls; ++i) npu.runlist("warm").add(apps.at("gdn_decode"), args);
  npu.build();
  std::printf("shape: %d v heads, %d q|k heads, D %d%s\n", V, QKH, DX, kModel ? " (35B)" : "");
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  // the start state of S (device layout), before any call: the chain and the timed runs begin here
  const std::vector<float> S_dev(S, S + kStateFloats);
  if constexpr (kModel) npu.runlist("conv").run_ms();
  if constexpr (kModel) aux.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  npu.runlist("one").run_ms();
  for (xrt::bo *b : {&act, &cache}) b->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  // y, conv state and S of the BOs (for --save / --cmp and the rerun check)
  auto outputs = [&]() {
    std::vector<uint8_t> o((size_t)PO * 2 + 3 * ROWV * 2 + kStateFloats * 4);
    std::memcpy(o.data(), y, (size_t)PO * 2);
    std::memcpy(o.data() + (size_t)PO * 2, cst, 3 * ROWV * 2);
    std::memcpy(o.data() + (size_t)PO * 2 + 3 * ROWV * 2, S, kStateFloats * 4);
    return o;
  };
  const std::vector<uint8_t> cold = outputs();
  // the start state again (S_dev, the package's conv state), y poisoned
  std::vector<uint16_t> cst_dev((size_t)3 * ROWV);
  for (int p = 0; p < ROWV; ++p)
    for (int t = 0; t < 3; ++t) cst_dev[(size_t)t * ROWV + p] = b_cst[(size_t)t * LIN_QKV + src(p)];
  auto reset_state = [&]() {
    std::memcpy(cst, cst_dev.data(), cst_dev.size() * 2);
    std::memcpy(S, S_dev.data(), kStateFloats * 4);
    std::memset(y, 0xff, (size_t)PO * 2);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    cache.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  auto sync_from = [&]() {
    for (xrt::bo *bo : {&act, &cache}) bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  };

  // The CPU chain (35B shape): one step is conv1d + SiLU (state in place), the a | b
  // decay / beta of x, the gated delta rule (S in place) and the gated norm.
  std::vector<uint16_t> conv(LIN_QKV), st = cst0, o_ref(H * LIN_DV), y_ref(H * LIN_DV);
  std::vector<float> a(H), b(H), ab((size_t)H * 3), S1 = S0;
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
  auto cpu_step = [&]() {
    cpux::conv1d_silu(b_raw.data(), b_cw.data(), 1, st.data(), conv.data());
    cpux::gdn_recurrence(conv.data(), ab.data(), 1, false, S1.data(), o_ref.data());
    cpux::gated_norm(o_ref.data(), b_z.data(), nw, 1, y_ref.data());
  };
  // the NPU's S of the package index i = [head][k][v] (gdn_state_at)
  auto s_npu = [&](size_t i) {
    const size_t h = i / DKV, k = i % DKV / LIN_DV, v = i % LIN_DV;
    return (double)S[gdn_state_at((int)h, (int)k, (int)v)];
  };
  // y, S and the conv state of the NPU against the CPU chain (the steps so far)
  int fails = 0;
  auto check = [&](const char *tag, double s_gate) {
    size_t bad = 0, st_diff = 0;
    for (int i = 0; i < PO; ++i) bad += !std::isfinite(cpux::from_bf16(y[i]));
    for (size_t i = 0; i < kStateFloats; ++i) bad += !std::isfinite(S[i]);
    for (int t = 0; t < 3; ++t)
      for (int p = 0; p < ROWV; ++p) st_diff += cst[(size_t)t * ROWV + p] != st[(size_t)t * LIN_QKV + src(p)];
    const Err ey = compare(PO, [&](size_t i) { return (double)cpux::from_bf16(y[i]); },
                           [&](size_t i) { return (double)cpux::from_bf16(y_ref[i % (H * LIN_DV)]); });
    const Err es = compare(kStateFloats, s_npu, [&](size_t i) { return (double)S1[i % ((size_t)H * DKV)]; });
    // cosine >= 0.99999; rel L2 within 2x of the kernel's own numerics (y 2.4e-3, S 5.0e-4 on the first call)
    const bool ok = ey.rel < 5e-3 && es.rel < s_gate && ey.cos >= 0.99999 && es.cos >= 0.99999 && !bad && !st_diff;
    fails += !ok;
    std::printf("%-6s y rel L2 %.2e cos %.7f  S rel L2 %.2e cos %.7f  conv state %zu diff  NaN %zu  %s\n", tag, ey.rel,
                ey.cos, es.rel, es.cos, st_diff, bad, ok ? "PASS" : "FAIL");
  };
  cpu_step();
  check("cold", 1e-3);
  // the CPU rule and norm on the NPU's conv (the conv1d app's arithmetic)
  if constexpr (kModel) {
    std::vector<float> S2 = S0;
    std::vector<uint16_t> o2(H * LIN_DV), y2(H * LIN_DV);
    cpux::gdn_recurrence((const uint16_t *)(aux.map<uint8_t *>() + 3 * LIN_QKV * 2), ab.data(), 1, false, S2.data(),
                         o2.data());
    cpux::gated_norm(o2.data(), b_z.data(), nw, 1, y2.data());
    const Err ey = compare(PO, [&](size_t i) { return (double)cpux::from_bf16(y[i]); },
                           [&](size_t i) { return (double)cpux::from_bf16(y2[i]); });
    const Err es = compare(kStateFloats, s_npu, [&](size_t i) { return (double)S2[i]; });
    std::printf("on the NPU's conv: y rel L2 %.2e  S rel L2 %.2e\n", ey.rel, es.rel);
  }
  if (!save.empty()) {
    FILE *f = std::fopen(save.c_str(), "wb");
    std::fwrite(cold.data(), 1, cold.size(), f);
    std::fclose(f);
    std::printf("saved %zu B to %s\n", cold.size(), save.c_str());
  }
  if (!cmp.empty()) {
    std::vector<uint8_t> ref(cold.size());
    FILE *f = std::fopen(cmp.c_str(), "rb");
    const size_t got = f ? std::fread(ref.data(), 1, ref.size(), f) : 0;
    if (f) std::fclose(f);
    size_t diff = 0;
    for (size_t i = 0; i < cold.size(); ++i) diff += got == ref.size() && cold[i] != ref[i];
    const bool ok = got == ref.size() && !diff;
    fails += !ok;
    std::printf("vs %s: %zu bytes differ  %s\n", cmp.c_str(), diff, ok ? "PASS (bit-exact)" : "FAIL");
  }

  // The chain: calls + 1 cold calls from the start state, against the CPU chain (the cold call was step 1).
  reset_state();
  npu.runlist("chain").run_ms();
  sync_from();
  for (int i = 0; i < calls; ++i) cpu_step();
  check("chain", 3e-3);
  const std::vector<uint8_t> chain = outputs();

  // Timing: untimed run, the start state and a poisoned y, the timed run; its outputs must equal the chain's.
  npu_utils::npu_runlist &time = npu.runlist("time");
  time.run_ms();
  reset_state();
  std::vector<double> t;
  t.push_back(time.run_ms());
  sync_from();
  {
    const std::vector<uint8_t> o = outputs();
    size_t diff = 0;
    for (size_t i = 0; i < o.size(); ++i) diff += o[i] != chain[i];
    fails += diff != 0;
    std::printf("timed  rerun outputs vs the chain: %zu bytes differ  %s\n", diff, diff ? "FAIL" : "PASS (bit-exact)");
  }
  for (int i = 1; i < iters; ++i) t.push_back(time.run_ms());
  std::sort(t.begin(), t.end());
  const double us = 1000.0 / (calls + 1);
  std::printf("rerun   %7.1f us/call  (median of %d runs of 1 + %d calls; min %.1f max %.1f)\n", t[t.size() / 2] * us,
              iters, calls, t.front() * us, t.back() * us);
  // warm calls (no rerun): reset and state load in each call, as the engine
  npu_utils::npu_runlist &warm = npu.runlist("warm");
  warm.run_ms();
  std::vector<double> tw;
  for (int i = 0; i < iters; ++i) tw.push_back(warm.run_ms());
  std::sort(tw.begin(), tw.end());
  const double usw = 1000.0 / warm_calls;
  std::printf("warm    %7.1f us/call  (median of %d runs of %d calls without rerun; min %.1f max %.1f)\n",
              tw[tw.size() / 2] * usw, iters, warm_calls, tw.front() * usw, tw.back() * usw);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
