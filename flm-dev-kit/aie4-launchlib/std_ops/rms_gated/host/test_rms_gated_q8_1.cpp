//===- test_rms_gated_q8_1.cpp - the rms_gated_q8_1 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "q8_1_ref.hpp"
#include "rms_gated_q8_1_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_gated_q8_1::HEAD;
using rms_gated_q8_1::HEADS;

constexpr int D = HEADS * HEAD;
constexpr int ROW_BYTES = D / 256 * 288;

static uint16_t bf16(float f) { return q8_1_ref::to_bf16(f); }
static float f32(uint16_t b) { return q8_1_ref::from_bf16(b); }

static void reference(const uint8_t *x, const uint8_t *z, const uint16_t *w, int L, float *y) {
  std::vector<float> xf(D), zf(D);
  for (int t = 0; t < L; ++t) {
    q8_1_ref::unpack_to_fp32(x + (size_t)t * ROW_BYTES, D, xf.data());
    q8_1_ref::unpack_to_fp32(z + (size_t)t * ROW_BYTES, D, zf.data());
    for (int h = 0; h < HEADS; ++h) {
      const float *xh = xf.data() + h * HEAD, *zh = zf.data() + h * HEAD;
      double ss = 0;
      for (int i = 0; i < HEAD; ++i) ss += (double)xh[i] * xh[i];
      const double s = 1.0 / std::sqrt(ss / HEAD + rms_gated_q8_1::EPS);
      for (int i = 0; i < HEAD; ++i)
        y[(size_t)t * D + h * HEAD + i] =
            (float)((double)xh[i] * s * f32(w[i]) * zh[i] / (1.0 + std::exp(-(double)zh[i])));
    }
  }
}

int main(int argc, char **argv) {
  std::string package, Ls = "1,3,6,7,13,36,256,2048,4095,4096,4097,8192";
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L;
    size_t x_at, z_at, w_at, y_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<float> ref;
  };
  std::vector<Case> cases;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back({std::stoi(s)});
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * D, nb = (size_t)c.L * ROW_BYTES;
    c.x_at = 64;
    c.z_at = c.x_at + nb;
    c.w_at = c.z_at + nb;
    c.y_at = c.w_at + 2 * HEAD + 4;
    c.end = c.y_at + nb;
    c.arena = xrt::ext::bo{device, c.end};
    uint8_t *a = c.arena.map<uint8_t *>();
    static const float x_scale[] = {1.0f, 0.01f, 100.0f, 1.0f, 0.0f}, z_scale[] = {4.0f, 0.1f, 30.0f, 300.0f};
    std::vector<float> xv(n), zv(n);
    for (int t = 0; t < c.L; ++t)
      for (int i = 0; i < D; ++i) {
        xv[(size_t)t * D + i] = x_scale[t % 5] * nd(gen);
        zv[(size_t)t * D + i] = z_scale[t % 4] * nd(gen);
      }
    for (int t = 0; t < c.L; ++t) {
      q8_1_ref::round_q8_1(xv.data() + (size_t)t * D, D, a + c.x_at + (size_t)t * ROW_BYTES, nullptr);
      q8_1_ref::round_q8_1(zv.data() + (size_t)t * D, D, a + c.z_at + (size_t)t * ROW_BYTES, nullptr);
    }
    uint16_t *w = (uint16_t *)(a + c.w_at);
    for (int i = 0; i < HEAD; ++i) w[i] = bf16(0.9f + 0.2f * nd(gen));
    c.ref.resize(n);
    reference(a + c.x_at, a + c.z_at, w, c.L, c.ref.data());
    c.key = std::format("rms_gated_q8_1_{}", c.L);
    auto meta = std::make_unique<rms_gated_q8_1::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.z_at},
                                                           Bind{0, c.w_at}, Bind{0, c.y_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_gated_q8_1/rms_gated_q8_1"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("HEADS %d HEAD %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n",
              HEADS, HEAD, rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(), npu.elf_bytes(),
              npu.packet_bytes(), npu.build_ms());
  {
    npu_utils::npu_runlist &many = npu.runlist("many_empty");
    many.run_ms();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    std::printf("empty warm launch (no rerun)   %8.1f us/call (median of %d runs of %d calls)\n", t[t.size() / 2],
                iters, calls);
  }
  auto check = [](Case &c, const char *when) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *y = c.arena.map<uint8_t *>() + c.y_at;
    const size_t n = (size_t)c.L * D;
    std::vector<float> v(n);
    q8_1_ref::unpack_to_fp32(y, n, v.data());
    const std::string name = std::format("  L {} {}: y", c.L, when);
    return q8_1_ref::check(name.c_str(), c.ref.data(), v.data(), n, true);
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.y_at, 0xff, c.end - c.y_at);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  int fails = 0;
  for (Case &c : cases) {
    poison(c);
    npu.runlist("one_" + c.key).run_ms();
    const bool cold = check(c, "cold");
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms();
    poison(c);
    std::vector<double> t{many.run_ms() * 1000 / many.size()};
    const bool warm = check(c, "warm");
    for (int i = 1; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold && warm;
    fails += !ok;
    const double bytes = (size_t)c.L * 3.0 * ROW_BYTES;
    std::printf("L %5d  %s  %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", c.L, ok ? "PASS" : "FAIL",
                us, iters, t.front(), t.back(), rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
  }
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c, "mixed");
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
