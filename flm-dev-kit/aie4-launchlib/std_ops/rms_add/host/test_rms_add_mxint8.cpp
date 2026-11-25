//===- test_rms_add_mxint8.cpp - the rms_add_mxint8 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows (the row scales of test_rms_add: x 3, 0.01, 100, 1000, 0; r 1, 0.01, 30, 0, 0), tensors at odd
// offsets of one arena BO. out is [2][L][D] bf16 places as rms_add: y (MX36 rows) from byte 0, h at L D bf16.
// Pass (mx tolerance rule, common/mxint8_ref.hpp check): h against bf16(x + r) (cos >= 0.9999, rel L2 <= 1e-2);
// y dequantized against the fp32 CPU y = (h w) / sqrt(mean(h h) + EPS) (cos >= 0.999, rel L2 <= 3e-2); the 4 E
// bytes of each 36 B unit are equal. Info: y bytes that differ from a model of the kernel fp32 order (model_s).
// Each L: a cold call alone (checked), then the runlist of 1 cold call + `--calls` reruns, `--iters` timed runs
// into a poisoned out; the output of the last timed run is checked (no CPU work between timed runs).
// `--save FILE` writes the out (y and h planes) of every case after the timed run, `--cmp FILE` compares them
// bit for bit with such a file (a kernel change that must stay bit-exact).
//
//   test_rms_add_mxint8.exe --package DIR [--L L,L..] [--calls N] [--iters N] [--rerun 0|1] [--save F] [--cmp F]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/npu_utils.hpp"
#include "mxint8_ref.hpp"
#include "rms_add_mxint8_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_add_mxint8::D;
using rms_add_mxint8::Y_ROW_BYTES;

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

/// s = 1 / rms(h) with the fp32 operations of the kernel, in its order.
static float model_s(const uint16_t *h) {
  float s0[32] = {}, s1[32] = {}, t[32], u[16];
  for (int i = 0; i < D / 64; ++i)
    for (int j = 0; j < 32; ++j) {
      const float a = f32(h[64 * i + j]), b = f32(h[64 * i + 32 + j]);
      s0[j] += a * a; // bf16 squares are exact in fp32
      s1[j] += b * b;
    }
  for (int j = 0; j < 32; ++j) t[j] = s0[j] + s1[j];
  for (int j = 0; j < 16; ++j) u[j] = t[j] + t[j + 16];
  for (int k = 8; k >= 1; k /= 2)
    for (int j = 0; j < k; ++j) u[j] = u[j] + u[j + k];
  volatile float m = u[0] * (1.0f / D);
  m = m + (float)rms_add_mxint8::EPS;
  const float half = m * 0.5f;
  float y = mxint8_ref::u2f(0x5f3759df - (int32_t)(mxint8_ref::f2u(m) >> 1));
  for (int k = 0; k < 3; ++k) {
    volatile float a = y * y;
    volatile float b = half * a;
    volatile float c = 1.5f - b;
    y = y * c;
  }
  return y;
}

/// h, the y bytes of the kernel order (model_s, info) and the fp32 CPU y of L rows.
static void reference(const uint16_t *x, const uint16_t *r, const uint16_t *w, int L, uint16_t *h, uint8_t *y,
                      float *y32) {
  std::vector<float> yf(D);
  std::vector<int8_t> m(D);
  std::vector<uint8_t> E(D / 32);
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * D;
    double sumsq = 0;
    for (int i = 0; i < D; ++i) {
      h[at + i] = bf16(f32(x[at + i]) + f32(r[at + i]));
      sumsq += (double)f32(h[at + i]) * f32(h[at + i]);
    }
    const float s = model_s(h + at);
    const float s32 = (float)(1.0 / std::sqrt(sumsq / D + rms_add_mxint8::EPS));
    for (int i = 0; i < D; ++i) {
      const float p = f32(h[at + i]) * f32(w[i]); // exact
      yf[i] = p * s;
      y32[at + i] = p * s32;
    }
    mxint8_ref::quantize(yf.data(), D, m.data(), E.data());
    mxint8_ref::pack36(m.data(), E.data(), D, y + (size_t)t * Y_ROW_BYTES);
  }
}

struct Error {
  size_t h_bad = 0, y_bad = 0, e_bad = 0; // h values off, y bytes off the kernel model (info), units with unequal E
  bool ok = false;
};

int main(int argc, char **argv) {
  std::string package, Ls = "1,2,3,5,6,7,8,12,13,16,32,36,37,64,100,256,2048,4095,4096,4097,8192,16384,65536", save, cmp;
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
  }
  struct Case {
    int L;
    size_t x_at, r_at, w_at, out_at, h_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<uint16_t> h;
    std::vector<uint8_t> y;
    std::vector<float> y32;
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
    const size_t n = (size_t)c.L * D;
    // arena: [64 B pad][x][r][w][out = [y plane | h plane]], every part at a word offset
    c.x_at = 64;
    c.r_at = c.x_at + 2 * n;
    c.w_at = c.r_at + 2 * n;
    c.out_at = c.w_at + 2 * D + 4;
    c.h_at = c.out_at + 2 * n;
    c.end = c.h_at + 2 * n;
    c.arena = xrt::ext::bo{device, c.end};
    uint16_t *a = c.arena.map<uint16_t *>();
    static const float x_scale[] = {3.0f, 0.01f, 100.0f, 1000.0f, 0.0f}, r_scale[] = {1.0f, 0.01f, 30.0f, 0.0f, 0.0f};
    for (int t = 0; t < c.L; ++t)
      for (int i = 0; i < D; ++i) {
        a[c.x_at / 2 + (size_t)t * D + i] = bf16(x_scale[t % 5] * nd(gen));
        a[c.r_at / 2 + (size_t)t * D + i] = bf16(r_scale[t % 5] * nd(gen));
      }
    for (int i = 0; i < D; ++i) a[c.w_at / 2 + i] = bf16(1 + 0.5f * nd(gen));
    c.h.resize(n);
    c.y.resize((size_t)c.L * Y_ROW_BYTES);
    c.y32.resize(n);
    reference(a + c.x_at / 2, a + c.r_at / 2, a + c.w_at / 2, c.L, c.h.data(), c.y.data(), c.y32.data());
    c.key = std::format("rms_add_mxint8_{}", c.L);
    auto meta = std::make_unique<rms_add_mxint8::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.r_at}, Bind{0, c.w_at},
                                                           Bind{0, c.out_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_add_mxint8/rms_add_mxint8"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("D %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", D,
              rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(), npu.elf_bytes(), npu.packet_bytes(),
              npu.build_ms());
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
    const uint8_t *a = c.arena.map<uint8_t *>();
    const uint16_t *h = (const uint16_t *)(a + c.h_at);
    const uint8_t *y = a + c.out_at;
    const size_t n = c.h.size();
    Error e;
    std::vector<float> hr(n), hg(n), yg(n);
    for (size_t i = 0; i < n; ++i) {
      e.h_bad += h[i] != c.h[i];
      hr[i] = f32(c.h[i]), hg[i] = f32(h[i]);
    }
    for (size_t i = 0; i < c.y.size(); ++i) e.y_bad += y[i] != c.y[i];
    for (size_t u = 0; u < c.y.size() / 36; ++u)
      e.e_bad += y[36 * u] != y[36 * u + 9] || y[36 * u] != y[36 * u + 18] || y[36 * u] != y[36 * u + 27];
    std::vector<int8_t> m(D);
    std::vector<uint8_t> E(D / 32);
    for (int t = 0; t < c.L; ++t) {
      mxint8_ref::unpack36(y + (size_t)t * Y_ROW_BYTES, D, m.data(), E.data());
      mxint8_ref::dequantize(m.data(), E.data(), D, yg.data() + (size_t)t * D);
    }
    const std::string name = std::format("L {:5d} {:4s}", c.L, when);
    const bool h_ok = mxint8_ref::check((name + " h").c_str(), hr.data(), hg.data(), n, false);
    const bool y_ok = mxint8_ref::check((name + " y").c_str(), c.y32.data(), yg.data(), n, true);
    e.ok = h_ok && y_ok && !e.e_bad;
    return e;
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.out_at, 0xa5, c.end - c.out_at);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  FILE *golden = cmp.empty() ? nullptr : std::fopen(cmp.c_str(), "rb");
  FILE *saved = save.empty() ? nullptr : std::fopen(save.c_str(), "wb");
  if (!cmp.empty() && !golden) {
    std::fprintf(stderr, "--cmp: cannot open %s\n", cmp.c_str());
    return 2;
  }
  int fails = 0;
  for (Case &c : cases) {
    poison(c);
    npu.runlist("one_" + c.key).run_ms();
    const Error cold = check(c, "cold");
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms();
    poison(c);
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    const Error warm = check(c, "warm");
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold.ok && warm.ok;
    fails += !ok;
    const double bytes = (size_t)c.L * (6.0 * D + Y_ROW_BYTES); // x, r in; h, y out
    std::printf("L %5d  %s  h off %zu, unequal E %zu, y bytes off the kernel model %zu (cold %zu, %zu, %zu)\n", c.L,
                ok ? "PASS" : "FAIL", warm.h_bad, warm.e_bad, warm.y_bad, cold.h_bad, cold.e_bad, cold.y_bad);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint8_t *got = c.arena.map<uint8_t *>() + c.out_at;
    const size_t out_n = c.end - c.out_at;
    if (saved) std::fwrite(got, 1, out_n, saved);
    if (golden) {
      std::vector<uint8_t> want(out_n);
      const size_t r = std::fread(want.data(), 1, out_n, golden);
      size_t diff = 0;
      for (size_t i = 0; i < r; ++i) diff += got[i] != want[i];
      std::printf("        vs %s: %zu of %zu bytes differ%s\n", cmp.c_str(), diff, out_n,
                  r != out_n ? " (file too short)" : "");
      fails += diff || r != out_n;
    }
  }
  if (saved) std::fclose(saved);
  if (golden) std::fclose(golden);
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c, "mix").ok;
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
