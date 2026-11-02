//===- test_rms_add.cpp - the rms_add app against the CPU --------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows; rms_add on the NPU against a CPU reference (fp64; the
// arithmetic of cpux::rms_add, with the numbers of rms_add_params.hpp, so any
// config can be tested). The tensors sit at odd offsets of one arena BO, as
// in the engine. Each L is one call alone and a runlist of 16 calls (each
// checked: no element more than 1 bf16 ulp off, no NaN), then the runlist
// timed.
//
//   test_rms_add.exe --package DIR [--L L,L..] [--iters N]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/npu_utils.hpp"
#include "rms_add_seq.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_add::D;

static uint16_t bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float f32(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

/// h = bf16(x + r), y = bf16(h w / rms(h)) for L rows.
static void reference(const uint16_t *x, const uint16_t *r, const uint16_t *w, int L, uint16_t *y, uint16_t *h) {
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * D;
    double sumsq = 0;
    for (int i = 0; i < D; ++i) {
      h[at + i] = bf16(f32(x[at + i]) + f32(r[at + i]));
      sumsq += (double)f32(h[at + i]) * f32(h[at + i]);
    }
    const double s = 1.0 / std::sqrt(sumsq / D + rms_add::EPS);
    for (int i = 0; i < D; ++i) y[at + i] = bf16((float)(f32(h[at + i]) * (double)f32(w[i]) * s));
  }
}

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,36,256";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L;
    size_t x_at, r_at, w_at, out_at, out_n;
    xrt::bo arena;
  };
  std::vector<Case> cases;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back({std::stoi(s)});
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * D;
    // arena: [64 B pad][x][r][w][out], every part at a word offset
    c.x_at = 64;
    c.r_at = c.x_at + 2 * n;
    c.w_at = c.r_at + 2 * n;
    c.out_at = c.w_at + 2 * D + 4;
    c.out_n = 2 * n;
    c.arena = xrt::ext::bo{device, c.out_at + 2 * c.out_n};
    uint16_t *a = c.arena.map<uint16_t *>();
    for (size_t i = 0; i < n; ++i) {
      a[c.x_at / 2 + i] = bf16(3 * nd(gen));
      a[c.r_at / 2 + i] = bf16(nd(gen));
    }
    for (int i = 0; i < D; ++i) a[c.w_at / 2 + i] = bf16(1 + 0.5f * nd(gen));
    const std::string key = std::format("rms_add_{}", c.L);
    apps[key] = npu.create_app(std::make_unique<rms_add::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.r_at},
                                                                   Bind{0, c.w_at}, Bind{0, c.out_at}));
    npu.runlist("one_" + key).add(apps.at(key), {c.arena});
    npu.runlist("mixed").add(apps.at(key), {c.arena});
    for (int i = 0; i < 16; ++i) npu.runlist("many_" + key).add(apps.at(key), {c.arena});
  }
  // the launch alone: this app's warm kernels with an empty sequence
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_add/rms_add"));
  for (int i = 0; i < 16; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("D %d; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", D, npu.kernel_count(),
              npu.elf_bytes(), npu.packet_bytes(), npu.build_ms());

  {
    npu_utils::npu_runlist &many = npu.runlist("many_empty");
    many.run_ms();
    double best = 1e9;
    for (int i = 0; i < iters; ++i) best = std::min(best, many.run_ms());
    std::printf("empty sequence (launch floor)  %8.1f us/call\n", best * 1000 / 16);
  }
  // (elements 1 ulp off, elements worse or NaN) of a case's output against the reference
  auto check = [](Case &c) {
    const uint16_t *a = c.arena.map<uint16_t *>(), *got = a + c.out_at / 2;
    std::vector<uint16_t> want(c.out_n);
    reference(a + c.x_at / 2, a + c.r_at / 2, a + c.w_at / 2, c.L, want.data(), want.data() + c.out_n / 2);
    size_t off1 = 0, bad = 0;
    for (size_t i = 0; i < c.out_n; ++i) {
      // bf16 bits as an ordered integer: the ulp distance
      auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; };
      const int d = std::abs(ord(got[i]) - ord(want[i]));
      const bool nan = (got[i] & 0x7f80) == 0x7f80 && (got[i] & 0x7f);
      off1 += d == 1;
      bad += d > 1 || nan;
    }
    return std::pair{off1, bad};
  };
  int fails = 0;
  for (Case &c : cases) {
    const std::string key = std::format("rms_add_{}", c.L);
    // checked after the call alone (a chain_start kernel), then after a runlist
    // of 16 into poisoned outputs (warm kernels after the same app)
    size_t off1 = 0, bad = 0;
    for (const char *rl : {"one_", "many_"}) {
      std::memset(c.arena.map<char *>() + c.out_at, 0xff, 2 * c.out_n);
      c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist(rl + key).run_ms();
      c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const auto [o, b] = check(c);
      off1 = o;
      bad += b;
    }
    const bool ok = !bad;
    fails += !ok;
    npu_utils::npu_runlist &many = npu.runlist("many_" + key);
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = many.run_ms();
      best = std::min(best, t);
      sum += t;
    }
    const double us = best * 1000 / 16;
    const double bytes = 2.0 * 2 * c.out_n; // x, r in; y, h out
    std::printf("L %5d  %zu/%zu at 1 ulp, %zu worse  %s   %8.1f us/call (best of %d, mean %.1f)  %6.1f GB/s\n",
                c.L, off1, c.out_n, bad, ok ? "PASS" : "FAIL", us, iters, sum / iters * 1000 / 16,
                bytes / us / 1e3);
  }
  // every case once in one runlist: the calls warm after each other
  for (Case &c : cases) {
    std::memset(c.arena.map<char *>() + c.out_at, 0xff, 2 * c.out_n);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    bad += check(c).second;
  }
  std::printf("mixed runlist of every case: %zu elements worse than 1 ulp  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
