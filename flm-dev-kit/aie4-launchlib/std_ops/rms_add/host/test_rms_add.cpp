//===- test_rms_add.cpp - the rms_add app against the CPU --------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Tests rms_add (both out_h = "bf16" and out_h = "none") against an fp64 CPU reference:
//   - 5-arg legacy yh layout (cold, warm timed runlist, mixed-L runlist, --save/--cmp)
//   - 6-arg separate (y, h) Binds at non-adjacent offsets with 0xa5 canary bytes in between
//   - When FMT_OUT_H == FMT_NONE: verifies no bytes are written past y.
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "rms_add_seq.hpp"
#include "rms_add_grouped_test.hpp"

#include <algorithm>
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

static void reference(const uint16_t *x, const uint16_t *r, const uint16_t *w, int L, double *y, uint16_t *h) {
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * D;
    double sumsq = 0;
    for (int i = 0; i < D; ++i) {
      h[at + i] = bf16(f32(x[at + i]) + f32(r[at + i]));
      sumsq += (double)f32(h[at + i]) * f32(h[at + i]);
    }
    const double s = 1.0 / std::sqrt(sumsq / D + rms_add::EPS);
    for (int i = 0; i < D; ++i) y[at + i] = (double)f32(h[at + i]) * (double)f32(w[i]) * s;
  }
}

struct Error {
  double cosine = 0, rel_l2 = 0, rel_l2_raw = 0;
  size_t y_off1 = 0, y_worse = 0, h_bad = 0, nan = 0;
  int max_ulp = 0;
  bool pass() const {
    return cosine >= 0.99999 && rel_l2 <= 1e-3 && rel_l2_raw <= 3.3e-3 && !y_worse && !h_bad && !nan;
  }
};

static Error compare_yh(const uint16_t *y_got, const uint16_t *h_got, const std::vector<double> &y_want,
                        const std::vector<uint16_t> &h_want, int L) {
  Error e;
  const size_t n = (size_t)L * D;
  double dot = 0, gg = 0, ww = 0, d2 = 0, d2raw = 0;
  auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; };
  for (size_t i = 0; i < n; ++i) {
    if constexpr (rms_add::WRITE_H != 0)
      e.h_bad += h_got[i] != h_want[i];
    else
      e.h_bad += h_got[i] != 0xffff; // guard region after y must stay untouched when WRITE_H == 0
    if ((y_got[i] & 0x7f80) == 0x7f80 || (rms_add::WRITE_H != 0 && (h_got[i] & 0x7f80) == 0x7f80)) {
      ++e.nan;
      continue;
    }
    const uint16_t wb = bf16((float)y_want[i]);
    const double g = f32(y_got[i]), r = f32(wb);
    dot += g * r;
    gg += g * g;
    ww += r * r;
    d2 += (g - r) * (g - r);
    d2raw += (g - y_want[i]) * (g - y_want[i]);
    const int d = std::abs(ord(y_got[i]) - ord(wb));
    e.y_off1 += d == 1;
    e.y_worse += d > 1;
    e.max_ulp = std::max(e.max_ulp, d);
  }
  e.cosine = ww > 0 && gg > 0 ? dot / std::sqrt(gg * ww) : 0;
  e.rel_l2 = ww > 0 ? std::sqrt(d2 / ww) : 0;
  e.rel_l2_raw = ww > 0 ? std::sqrt(d2raw / ww) : 0;
  return e;
}

int main(int argc, char **argv) {
  if constexpr (rms_add::GROUPS > 1 || rms_add::HAS_R == 0 || rms_add::HAS_SCALE != 0) {
    return rms_add_grouped_test::run<false, rms_add::D, rms_add::GROUPS, rms_add::HAS_R, rms_add::HAS_SCALE,
                                     rms_add::WRITE_H, 0, 2 * rms_add::D, rms_add::Y_ROW_BYTES, rms_add::metadata>(
        argc, argv, rms_add::EPS, "rms_add (bf16)");
  }
  std::string package,
      Ls = "1,2,3,5,6,7,8,12,13,16,32,36,37,64,100,256,2048,4095,4096,4097,8192,16384,65536", save, cmp;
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
    size_t x_at, r_at, w_at, out_at, out_n;
    xrt::bo arena;
    std::string key;
  };
  struct SepCase {
    int L;
    size_t x_at, r_at, w_at, h_at, guard_at, y_at, end;
    xrt::bo arena;
    std::string key;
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
  static const float x_scale[] = {3.0f, 0.01f, 100.0f, 1000.0f, 0.0f}, r_scale[] = {1.0f, 0.01f, 30.0f, 0.0f, 0.0f};
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * D;
    c.x_at = 64;
    c.r_at = c.x_at + 2 * n;
    c.w_at = c.r_at + 2 * n;
    c.out_at = c.w_at + 2 * D + 4;
    c.out_n = 2 * n; // [y (n words) | h or guard (n words)]
    c.arena = xrt::ext::bo{device, c.out_at + 2 * c.out_n};
    uint16_t *a = c.arena.map<uint16_t *>();
    for (int t = 0; t < c.L; ++t)
      for (int i = 0; i < D; ++i) {
        a[c.x_at / 2 + (size_t)t * D + i] = bf16(x_scale[t % 5] * nd(gen));
        a[c.r_at / 2 + (size_t)t * D + i] = bf16(r_scale[t % 5] * nd(gen));
      }
    for (int i = 0; i < D; ++i) a[c.w_at / 2 + i] = bf16(1 + 0.5f * nd(gen));
    c.key = std::format("rms_add_{}", c.L);
    auto meta = std::make_unique<rms_add::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.r_at}, Bind{0, c.w_at},
                                                    Bind{0, c.out_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }

  // Separate (y, h) 6-arg Bind cases: place h BEFORE y with a 68-byte canary gap in between.
  std::vector<SepCase> sep_cases;
  for (int L : {1, 7, 13, 37, 256, 2048}) {
    SepCase sc{};
    sc.L = L;
    const size_t n = (size_t)L * D;
    sc.x_at = 64;
    sc.r_at = sc.x_at + 2 * n;
    sc.w_at = sc.r_at + 2 * n;
    sc.h_at = sc.w_at + 2 * D + 4;
    sc.guard_at = sc.h_at + 2 * n;
    sc.y_at = sc.guard_at + 68;
    sc.end = sc.y_at + 2 * n;
    sc.arena = xrt::ext::bo{device, sc.end};
    uint16_t *a = sc.arena.map<uint16_t *>();
    for (int t = 0; t < L; ++t)
      for (int i = 0; i < D; ++i) {
        a[sc.x_at / 2 + (size_t)t * D + i] = bf16(x_scale[t % 5] * nd(gen));
        a[sc.r_at / 2 + (size_t)t * D + i] = bf16(r_scale[t % 5] * nd(gen));
      }
    for (int i = 0; i < D; ++i) a[sc.w_at / 2 + i] = bf16(1 + 0.5f * nd(gen));
    sc.key = std::format("rms_add_sep_{}", L);
    auto meta = std::make_unique<rms_add::metadata>(L, Bind{0, sc.x_at}, Bind{0, sc.r_at}, Bind{0, sc.w_at},
                                                    Bind{0, sc.y_at}, Bind{0, sc.h_at});
    meta->rerun = rerun;
    apps[sc.key] = npu.create_app(std::move(meta));
    npu.runlist("sep").add(apps.at(sc.key), {sc.arena});
    sep_cases.push_back(std::move(sc));
  }

  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>(std::string(rms_add::PKG_NAME) + "/rms_add"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("D %d WRITE_H %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", D, rms_add::WRITE_H,
              rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(), npu.elf_bytes(), npu.packet_bytes(),
              npu.build_ms());

  {
    npu_utils::npu_runlist &many = npu.runlist("many_empty");
    many.run_ms();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    std::printf("empty warm launch (no rerun)   %8.1f us/call (median of %d runs of %d calls, %.1f..%.1f)\n",
                t[t.size() / 2], iters, calls, t.front(), t.back());
  }
  auto check = [](Case &c) {
    const uint16_t *a = c.arena.map<uint16_t *>();
    const size_t n = c.out_n / 2;
    std::vector<double> y(n);
    std::vector<uint16_t> h(n);
    reference(a + c.x_at / 2, a + c.r_at / 2, a + c.w_at / 2, c.L, y.data(), h.data());
    const uint16_t *got = a + c.out_at / 2;
    return compare_yh(got, got + n, y, h, c.L);
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.out_at, 0xff, 2 * c.out_n);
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
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const Error cold = check(c);
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms();
    poison(c);
    const double first = many.run_ms() * 1000 / many.size();
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const Error warm = check(c);
    std::vector<double> t{first};
    for (int i = 1; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold.pass() && warm.pass();
    fails += !ok;
    const double bytes = (double)c.L * D * 2.0 * (rms_add::WRITE_H ? 4 : 3);
    std::printf("L %5d  %s  cos %.7f  rel L2 %.2e (raw %.2e)  max %d ulp, %.2f%% at 1 ulp, %zu worse, h/guard off %zu, %zu NaN"
                "  (cold: cos %.7f L2 %.2e)\n",
                c.L, ok ? "PASS" : "FAIL", warm.cosine, warm.rel_l2, warm.rel_l2_raw, warm.max_ulp,
                100.0 * warm.y_off1 / (c.out_n / 2), warm.y_worse, warm.h_bad, warm.nan, cold.cosine, cold.rel_l2);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint16_t *got = c.arena.map<uint16_t *>() + c.out_at / 2;
    const size_t save_words = rms_add::WRITE_H ? c.out_n : c.out_n / 2;
    if (saved) std::fwrite(got, 2, save_words, saved);
    if (golden) {
      std::vector<uint16_t> want(save_words);
      const size_t r = std::fread(want.data(), 2, save_words, golden);
      size_t diff = 0;
      for (size_t i = 0; i < r; ++i) diff += got[i] != want[i];
      std::printf("        vs %s: %zu of %zu words differ%s\n", cmp.c_str(), diff, save_words,
                  r != save_words ? " (file too short)" : "");
      fails += diff || r != save_words;
    }
  }
  if (saved) std::fclose(saved);
  if (golden) std::fclose(golden);

  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    bad += !check(c).pass();
  }
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;

  auto poison_sep = [](SepCase &sc) {
    char *p = sc.arena.map<char *>();
    std::memset(p + sc.h_at, 0xff, sc.guard_at - sc.h_at);
    std::memset(p + sc.guard_at, 0xa5, sc.y_at - sc.guard_at);
    std::memset(p + sc.y_at, 0xff, sc.end - sc.y_at);
    sc.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  for (SepCase &sc : sep_cases) poison_sep(sc);
  npu.runlist("sep").run_ms();
  for (SepCase &sc : sep_cases) poison_sep(sc);
  npu.runlist("sep").run_ms();
  size_t sep_bad = 0;
  for (SepCase &sc : sep_cases) {
    sc.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *ab = sc.arena.map<uint8_t *>();
    const uint16_t *a = sc.arena.map<uint16_t *>();
    const size_t n = (size_t)sc.L * D;
    std::vector<double> y(n);
    std::vector<uint16_t> h(n);
    reference(a + sc.x_at / 2, a + sc.r_at / 2, a + sc.w_at / 2, sc.L, y.data(), h.data());
    const Error e = compare_yh(a + sc.y_at / 2, a + sc.h_at / 2, y, h, sc.L);
    size_t canary_bad = 0;
    for (size_t i = sc.guard_at; i < sc.y_at; ++i) canary_bad += ab[i] != 0xa5;
    sep_bad += !e.pass() || canary_bad != 0;
  }
  std::printf("separate (y, h) 6-arg Bind runlist (%zu cases): %zu failed  %s\n", sep_cases.size(), sep_bad,
              sep_bad ? "FAIL" : "PASS");
  fails += sep_bad != 0;
  return fails ? 1 : 0;
}
