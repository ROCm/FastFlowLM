//===- test_rms_add.cpp - the rms_add app against the CPU --------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows; rms_add on the NPU against a CPU reference (fp64; the
// arithmetic of cpux::rms_add, with the numbers of rms_add_params.hpp, so any
// config can be tested). The tensors sit at odd offsets of one arena BO, as
// in the engine. The rows differ in scale (x: 3, 0.01, 100, 1000, 0; r: 1,
// 0.01, 30, 0, 0), so the norm, a zero row and big rows are tested.
//
// Each L is checked after one call alone (a cold launch), then after a runlist
// of `--calls` warm calls into a poisoned out (the output of the timed run is
// checked). Pass: h bit-exact, y no element more than 1 bf16 ulp off, no NaN,
// cosine >= 0.99999 and rel L2 <= 1e-3 of y against the reference rounded to
// bf16, rel L2 <= 3.3e-3 against the unrounded fp64 reference (an exact bf16
// output has 1.65e-3). The L2 numbers are printed.
//
// Timing: the runlist is 1 cold call and `--calls` reruns (only the runtime
// sequence; `--rerun 0`: every call is a warm launch with the reset and reload
// of the cores, as before 2026-11-11). us/call is the median of `--iters` runs
// of the runlist, time / (calls + 1). The empty line is a warm launch with no
// sequence (never a rerun). The mixed runlist has every L once: with rerun the
// calls of different L follow each other with no reset.
//
// `--save FILE` writes the out of every case after the timed run, `--cmp FILE`
// compares them bit for bit with such a file (a kernel change that must stay
// bit-exact).
//
// L has no limit. The default list has L 1 .. 64 (small L), 2048, 4095, 4096, 4097, 8192, 16384 and 65536: the time
// must grow linearly with L (the y and h rows are one linear BD each). A call above 2048 rows times min(--calls, 20)
// reruns. The arena of L 65536 is 1.1 GB.
//
//   test_rms_add.exe --package DIR [--L L,L..] [--calls N] [--iters N] [--rerun 0|1] [--save FILE | --cmp FILE]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/npu_utils.hpp"
#include "rms_add_seq.hpp"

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

/// h = bf16(x + r) and y = h w / rms(h) (fp64, not rounded) for L rows.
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

/// The error of an output against the reference.
struct Error {
  double cosine = 0, rel_l2 = 0, rel_l2_raw = 0;      // y: against bf16(ref); against ref
  size_t y_off1 = 0, y_worse = 0, h_bad = 0, nan = 0; // y 1 ulp off; y more than 1 ulp off; h not exact; NaN or Inf
  int max_ulp = 0;
  bool pass() const {
    return cosine >= 0.99999 && rel_l2 <= 1e-3 && rel_l2_raw <= 3.3e-3 && !y_worse && !h_bad && !nan;
  }
};

/// got: out [2][L][D] (y rows, then h rows).
static Error compare(const uint16_t *got, const std::vector<double> &y_want, const std::vector<uint16_t> &h_want,
                     int L) {
  Error e;
  const size_t n = (size_t)L * D;
  double dot = 0, gg = 0, ww = 0, d2 = 0, d2raw = 0;
  auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; }; // ulp distance
  for (size_t i = 0; i < n; ++i) {
    e.h_bad += got[n + i] != h_want[i];
    if ((got[i] & 0x7f80) == 0x7f80 || (got[n + i] & 0x7f80) == 0x7f80) { // NaN or Inf
      ++e.nan;
      continue;
    }
    const uint16_t wb = bf16((float)y_want[i]);
    const double g = f32(got[i]), r = f32(wb);
    dot += g * r;
    gg += g * g;
    ww += r * r;
    d2 += (g - r) * (g - r);
    d2raw += (g - y_want[i]) * (g - y_want[i]);
    const int d = std::abs(ord(got[i]) - ord(wb));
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
  std::vector<Case> cases;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back({std::stoi(s)});
  }

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps; // by test key
  // reruns of the timed runlist: --calls, at most 20 above 2048 rows (a call is 0.37 ms and more there)
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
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
    // row scales: x 3, 0.01, 100, 1000, 0; r 1, 0.01, 30, 0, 0 (one row in 5 is zero: y and h must be 0)
    static const float x_scale[] = {3.0f, 0.01f, 100.0f, 1000.0f, 0.0f}, r_scale[] = {1.0f, 0.01f, 30.0f, 0.0f, 0.0f};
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
  // the launch alone: this app's warm kernels with an empty sequence
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_add/rms_add"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("D %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", D,
              rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(), npu.elf_bytes(), npu.packet_bytes(),
              npu.build_ms());

  double floor_us = 0;
  {
    npu_utils::npu_runlist &many = npu.runlist("many_empty");
    many.run_ms();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    floor_us = t[t.size() / 2];
    std::printf("empty warm launch (no rerun)   %8.1f us/call (median of %d runs of %d calls, %.1f..%.1f)\n", floor_us,
                iters, calls, t.front(), t.back());
  }
  auto check = [](Case &c) {
    const uint16_t *a = c.arena.map<uint16_t *>();
    std::vector<double> y(c.out_n / 2);
    std::vector<uint16_t> h(c.out_n / 2);
    reference(a + c.x_at / 2, a + c.r_at / 2, a + c.w_at / 2, c.L, y.data(), h.data());
    return compare(a + c.out_at / 2, y, h, c.L);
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
    // checked after the call alone (a chain_start kernel); then the runlist runs
    // once untimed, the output is poisoned, and the timed run is checked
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
    const double bytes = 2.0 * 2 * c.out_n; // x, r in; y, h out
    std::printf("L %5d  %s  cos %.7f  rel L2 %.2e (raw %.2e)  max %d ulp, %.2f%% at 1 ulp, %zu worse, h off %zu, %zu NaN"
                "  (cold: cos %.7f L2 %.2e)\n",
                c.L, ok ? "PASS" : "FAIL", warm.cosine, warm.rel_l2, warm.rel_l2_raw, warm.max_ulp,
                100.0 * warm.y_off1 / (c.out_n / 2), warm.y_worse, warm.h_bad, warm.nan, cold.cosine, cold.rel_l2);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint16_t *got = c.arena.map<uint16_t *>() + c.out_at / 2;
    if (saved) std::fwrite(got, 2, c.out_n, saved);
    if (golden) {
      std::vector<uint16_t> want(c.out_n);
      const size_t r = std::fread(want.data(), 2, c.out_n, golden);
      size_t diff = 0;
      for (size_t i = 0; i < r; ++i) diff += got[i] != want[i];
      std::printf("        vs %s: %zu of %zu words differ%s\n", cmp.c_str(), diff, c.out_n,
                  r != c.out_n ? " (file too short)" : "");
      fails += diff || r != c.out_n;
    }
  }
  if (saved) std::fclose(saved);
  if (golden) std::fclose(golden);
  // every case once in one runlist (with rerun: no reset between calls of different L); the second run is checked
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
  return fails ? 1 : 0;
}
