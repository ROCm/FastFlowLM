//===- test_gdn_then_mvm.cpp - gdn_decode, then mvm on its y -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The test of ../gdn_decode/host/test_gdn_then_mvm.cpp for this op: gdn_decode, then at once the out projection
// (mvm, K = V_HEADS DV, M = D) on the y that gdn_decode wrote. The out of the NPU against the CPU mvm of that y:
//   one runlist    gdn_decode, mvm: the mvm is a warm program switch
//   two runlists   gdn_decode; then mvm in its own runlist (a cold start)
//   wait           two runlists with a host wait of --wait-us between them
//
// Regression test of the fault of 2026-11-12: a core stream that ends without TLAST leaves the switch ports from
// the cores to the mem tile inside a frame. mvm uses these ports for its y packets: the first packet of each core
// kept its header, so the y of each core was one 32-bit word late. The test names this pattern when it sees it.
// This op ended its core streams without TLAST until 2026-11-12 (final pass: the last word of the launch has it).
//
//   test_gdn_then_mvm.exe --package DIR [--tries N] [--wait-us U]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "gdn_decode_seq.hpp"
#include "mvm_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

int main(int argc, char **argv) {
  std::string package;
  int tries = 3, wait_us = 2000;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--tries") tries = std::atoi(argv[i + 1]);
    else if (o == "--wait-us") wait_us = std::atoi(argv[i + 1]);
  }
  namespace pk = gdn_decode;
  constexpr int H = LIN_V_HEADS, DKV = LIN_DK * LIN_DV, DX = pk::D, M = pk::D, K = LIN_O, ROWV = pk::ROW_LEN;
  static_assert(pk::V_HEADS == H && pk::DK == LIN_DK && pk::DV == LIN_DV && ROWV == LIN_QKV,
                "this test needs the shape of the 35B");
  static_assert(K <= mvm::X_K && K % mvm::CHUNK_K == 0 && M % mvm::ROUND_ROWS == 0);
  constexpr size_t kStateFloats = (size_t)H * DKV;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  // activations: qkvz (raw, z at Z_OFFSET) | x | y | out; weights: conv_w | ab_w | ssm_norm; cache: conv state | S;
  // wq: the Q4_K W of mvm
  constexpr size_t kRaw = 0, kZ = kRaw + pk::Z_OFFSET * 2, kX = kZ + LIN_O * 2, kY = kX + DX * 2, kOut = kY + LIN_O * 2,
                   kAct = kOut + M * 2;
  constexpr size_t kCw = 0, kAbw = kCw + 4 * ROWV * 2, kNw = kAbw + (size_t)H * pk::ABW_WORDS * 4,
                   kWts = kNw + LIN_DV * 2;
  constexpr size_t kCst = 0, kS = kCst + 3 * ROWV * 2, kCache = kS + kStateFloats * 4;
  const size_t wq_bytes = q4kc::chunk_bytes(M, K);
  xrt::bo act = xrt::ext::bo{device, kAct}, wts = xrt::ext::bo{device, kWts}, cache = xrt::ext::bo{device, kCache},
          wq = xrt::ext::bo{device, wq_bytes};
  uint8_t *pa = act.map<uint8_t *>(), *pw = wts.map<uint8_t *>(), *pc = cache.map<uint8_t *>(), *w = wq.map<uint8_t *>();
  uint16_t *y = (uint16_t *)(pa + kY), *out = (uint16_t *)(pa + kOut), *cst = (uint16_t *)(pc + kCst);
  float *S = (float *)(pc + kS);
  auto fill = [&](size_t at, uint8_t *base, size_t n, float scale, float bias) {
    uint16_t *b = (uint16_t *)(base + at);
    for (size_t i = 0; i < n; ++i) b[i] = cpux::to_bf16(bias + scale * nd(gen));
  };
  fill(kRaw, pa, ROWV, 1.0f, 0.0f);
  fill(kX, pa, DX, 1.0f, 0.0f);
  fill(kZ, pa, LIN_O, 1.0f, 0.0f);
  fill(kCw, pw, 4 * ROWV, 0.5f, 0.0f);
  fill(kNw, pw, LIN_DV, 0.1f, 1.0f);
  fill(kCst, pc, 3 * ROWV, 1.0f, 0.0f);
  std::vector<uint16_t> alpha((size_t)DX * H), beta(alpha.size()), cst0(cst, cst + 3 * ROWV);
  std::vector<float> A(H), dt(H);
  for (auto &v : alpha) v = cpux::to_bf16(0.03f * nd(gen));
  for (auto &v : beta) v = cpux::to_bf16(0.03f * nd(gen));
  for (int h = 0; h < H; ++h) {
    A[h] = -std::exp(0.5f * nd(gen));
    dt[h] = 0.5f * nd(gen);
  }
  for (size_t i = 0; i < kStateFloats; ++i) S[i] = 0.05f * nd(gen);
  const std::vector<float> S0(S, S + kStateFloats);
  pk::pack_ab_w((uint32_t *)(pw + kAbw), alpha.data(), beta.data(), A.data(), dt.data());
  std::uniform_int_distribution<int> byte(0, 255), sm(0, 63);
  for (size_t i = 0; i < wq_bytes; i += q4kc::kChunkBytes) { // random Q4_K chunks, as test_mvm
    for (int b = 0; b < q4kc::kSOff; ++b) w[i + b] = (uint8_t)sm(gen);
    uint16_t *Sc = (uint16_t *)(w + i + q4kc::kSOff), *Mn = (uint16_t *)(w + i + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      Sc[n] = q4kc::float_to_bf16(0.0004f * (1 + (byte(gen) & 15)));
      Mn[n] = q4kc::float_to_bf16(-0.002f * (1 + (byte(gen) & 15)));
    }
    for (int b = q4kc::kQOff; b < q4kc::kChunkBytes; ++b) w[i + b] = (uint8_t)byte(gen);
  }
  for (xrt::bo *b : {&wts, &wq}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);

  constexpr unsigned ACT = 0, WTS = 1, CACHE = 2, WQ = 1; // gdn_decode: act, wts, cache; mvm: act, wq
  const npu_utils::npu_app gdn = npu.create_app(std::make_unique<pk::metadata>(
      Bind{ACT, kRaw}, Bind{WTS, kCw}, Bind{CACHE, kCst}, Bind{ACT, kX}, Bind{WTS, kAbw}, Bind{CACHE, kS},
      Bind{WTS, kNw}, Bind{ACT, kY}));
  const npu_utils::npu_app proj = npu.create_app(
      std::make_unique<mvm::metadata>(K, Bind{ACT, kY}, std::vector<mvm::Segment>{{{WQ, 0}, {ACT, kOut}, M}}));
  npu_utils::npu_runlist &one = npu.runlist("one"), &first = npu.runlist("gdn"), &second = npu.runlist("out");
  one.add(gdn, {act, wts, cache});
  one.add(proj, {act, wq});
  first.add(gdn, {act, wts, cache});
  second.add(proj, {act, wq});
  npu.build();

  // the start state of gdn_decode; y and out poisoned
  auto start_state = [&]() {
    std::memcpy(cst, cst0.data(), cst0.size() * 2);
    std::memcpy(S, S0.data(), kStateFloats * 4);
    std::memset(y, 0xff, (size_t)LIN_O * 2);
    std::memset(out, 0xff, (size_t)M * 2);
    act.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    cache.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  int fails = 0;
  std::vector<uint16_t> ref(M);
  auto check = [&](const char *tag) {
    act.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    cpux::q4k_mvm(w, M, K, y, ref.data());
    double dd = 0, rr = 0;
    size_t bad = 0, late = 0;
    for (int m = 0; m < M; ++m) {
      const double g = cpux::from_bf16(out[m]), r = cpux::from_bf16(ref[m]);
      dd += (g - r) * (g - r), rr += r * r;
      bad += !std::isfinite(g);
    }
    for (int i = 0; i < LIN_O; ++i) bad += !std::isfinite(cpux::from_bf16(y[i]));
    // one 32-bit word late: out[m] = ref[m - 2] inside a panel (a y packet kept its header)
    for (int m = 0; m < M; ++m) late += m % 64 >= 2 && out[m] == ref[m - 2];
    const double rel = std::sqrt(dd / rr);
    const bool ok = rel < 1e-2 && !bad;
    fails += !ok;
    std::printf("%-22s out rel L2 %.2e vs the CPU mvm of y  NaN %zu  %s%s\n", tag, rel, bad, ok ? "PASS" : "FAIL",
                !ok && late > (size_t)M / 2
                    ? "  (the y of each core is one 32-bit word late: its first packet kept the header; the "
                      "program before left a stream without TLAST)"
                    : "");
  };
  for (int t = 0; t < tries; ++t) {
    start_state();
    one.run_ms();
    check("one runlist");
  }
  for (int t = 0; t < tries; ++t) {
    start_state();
    first.run_ms();
    second.run_ms();
    check("two runlists");
  }
  start_state();
  first.run_ms();
  const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(wait_us);
  while (std::chrono::steady_clock::now() < until) {
  }
  second.run_ms();
  char tag[64];
  std::snprintf(tag, sizeof tag, "wait %d us", wait_us);
  check(tag);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
