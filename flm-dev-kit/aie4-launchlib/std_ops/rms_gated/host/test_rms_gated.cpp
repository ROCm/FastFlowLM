//===- test_rms_gated.cpp - the rms_gated app against the CPU ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows; the gated norm on the NPU against a CPU reference (fp64, with the
// numbers of rms_gated_params.hpp, so any config can be tested). The tensors sit at
// odd offsets of one arena BO, as in the engine. The rows differ in scale (o: 1, 0.01,
// 100, 1, zero; z: 4, 0.1, 30, 300), so the norm and the clamps of silu are tested.
//
// Each L is checked after one call alone (a cold launch), then after a runlist of
// `--calls` warm calls into a poisoned y (the output of the timed run is checked).
// Pass: cosine >= 0.99999, rel L2 <= 1e-3 against the reference rounded to bf16
// (the output is bf16), rel L2 <= 3.3e-3 against the unrounded fp64 reference (a perfect
// bf16 output has 1.65e-3), no NaN. Also printed: max error in ulp, the share of
// elements 1 ulp off. The old kernel (exact exp, 2 Newton steps): rel L2 4e-6, raw 1.67e-3.
//
// Timing: the runlist is 1 cold call and `--calls` reruns (only the runtime sequence;
// `--rerun 0`: every call is a warm launch with the reset and reload of the cores, as
// before 2026-11-11). us/call is the median of `--iters` runs of the runlist,
// time / (calls + 1). The empty line is a warm launch with no sequence (never a rerun).
// The mixed runlist has every L once: with rerun the calls follow each other with no reset.
//
// `--save FILE` writes the y of every case after the timed run. `--cmp FILE` compares them
// with such a file (another kernel): words that differ, and elements more than 1 bf16 ulp apart.
//
// L has no limit. The default list has L 1 .. 36 (small L), 256, 2048, 4095, 4096, 4097, 8192, 16384 and 65536: the time
// must grow linearly with L (the x, z and y chunks of a column are one linear BD each). A call above 2048 rows times
// min(--calls, 20) reruns. The arena of L 65536 is 1.6 GB, the reference 2 GB.
//
//   test_rms_gated.exe --package DIR [--L L,L..] [--calls N] [--iters N] [--rerun 0|1] [--save FILE | --cmp FILE]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "rms_gated_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_gated::HEAD;
using rms_gated::HEADS;
inline constexpr int ROW = HEADS * HEAD; // bf16 in a row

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

/// y = o w silu(z) / rms(o) for each head of L rows, in fp64 (not rounded).
static void reference(const uint16_t *o, const uint16_t *z, const uint16_t *w, int L, double *y) {
  for (int t = 0; t < L; ++t)
    for (int hd = 0; hd < HEADS; ++hd) {
      const size_t at = (size_t)t * ROW + hd * HEAD;
      double sumsq = 0;
      for (int i = 0; i < HEAD; ++i) sumsq += (double)f32(o[at + i]) * f32(o[at + i]);
      const double s = 1.0 / std::sqrt(sumsq / HEAD + rms_gated::EPS);
      for (int i = 0; i < HEAD; ++i) {
        const double zv = f32(z[at + i]);
        const double g = zv / (1.0 + std::exp(-zv));
        y[at + i] = f32(o[at + i]) * (double)f32(w[i]) * s * g;
      }
    }
}

/// The error of an output against the reference.
struct Error {
  double cosine = 0, rel_l2 = 0, rel_l2_raw = 0; // rel L2: against bf16(ref); against ref
  size_t off1 = 0, worse = 0, nan = 0;           // elements 1 ulp off, more than 1 ulp off, NaN
  int max_ulp = 0;
  size_t first_bad = (size_t)-1;                 // index of the first element more than 1 ulp off
  float first_got = 0, first_want = 0;
  // raw: 2 x 1.65e-3, the error of the bf16 output of an exact kernel (user rule, 2026-11-09: not worse than 2 x the error of the old kernel)
  bool pass() const { return cosine >= 0.99999 && rel_l2 <= 1e-3 && rel_l2_raw <= 3.3e-3 && !nan; }
};

static Error compare(const uint16_t *got, const std::vector<double> &want, size_t n) {
  Error e;
  double dot = 0, gg = 0, ww = 0, d2 = 0, d2raw = 0;
  auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; }; // ulp distance
  for (size_t i = 0; i < n; ++i) {
    const uint16_t wb = bf16((float)want[i]);
    const double g = f32(got[i]), r = f32(wb);
    if ((got[i] & 0x7f80) == 0x7f80) { // NaN or Inf
      ++e.nan;
      continue;
    }
    dot += g * r;
    gg += g * g;
    ww += r * r;
    d2 += (g - r) * (g - r);
    d2raw += (g - want[i]) * (g - want[i]);
    const int d = std::abs(ord(got[i]) - ord(wb));
    e.off1 += d == 1;
    e.worse += d > 1;
    e.max_ulp = std::max(e.max_ulp, d);
    if (d > 1 && e.first_bad == (size_t)-1 && std::fabs(r) > 1e-3) { // a bad element of a size that counts
      e.first_bad = i;
      e.first_got = (float)g;
      e.first_want = (float)r;
    }
  }
  e.cosine = ww > 0 && gg > 0 ? dot / std::sqrt(gg * ww) : 0;
  e.rel_l2 = std::sqrt(d2 / ww);
  e.rel_l2_raw = std::sqrt(d2raw / ww);
  return e;
}

int main(int argc, char **argv) {
  std::string package, Ls = "1,3,6,7,13,36,256,2048,4095,4096,4097,8192,16384,65536", save, cmp;
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--package") package = argv[i + 1];
    else if (a == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (a == "--save") save = argv[i + 1];
    else if (a == "--cmp") cmp = argv[i + 1];
    else if (a == "--L") Ls = argv[i + 1];
    else if (a == "--calls") calls = std::atoi(argv[i + 1]);
    else if (a == "--iters") iters = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L;
    size_t o_at, z_at, w_at, y_at, n;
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
  // reruns of the timed runlist: --calls, at most 20 above 2048 rows (a call is 0.43 ms and more there)
  auto calls_of = [&](int L) { return L > 2048 ? std::min(calls, 20) : calls; };
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (Case &c : cases) {
    c.n = (size_t)c.L * ROW;
    // arena: [64 B pad][o][z][w][y], every part at a word offset
    c.o_at = 64;
    c.z_at = c.o_at + 2 * c.n;
    c.w_at = c.z_at + 2 * c.n;
    c.y_at = c.w_at + 2 * HEAD + 4;
    c.arena = xrt::ext::bo{device, c.y_at + 2 * c.n};
    uint16_t *a = c.arena.map<uint16_t *>();
    // row scales: o 1, 0.01, 100, 1, 0 (one row in 5 is zero: y must be 0); z 4, 0.1, 30, 300 (|z| up to 1200)
    static const float o_scale[] = {1.0f, 0.01f, 100.0f, 1.0f, 0.0f}, z_scale[] = {4.0f, 0.1f, 30.0f, 300.0f};
    for (int t = 0; t < c.L; ++t) {
      const float os = c.L == 1 ? 1.0f : o_scale[t % 5], zs = z_scale[t % 4];
      for (int i = 0; i < ROW; ++i) {
        a[c.o_at / 2 + (size_t)t * ROW + i] = bf16(os * nd(gen));
        a[c.z_at / 2 + (size_t)t * ROW + i] = bf16(zs * nd(gen));
      }
    }
    for (int i = 0; i < HEAD; ++i) a[c.w_at / 2 + i] = bf16(0.9f + 0.2f * nd(gen));
    c.key = std::format("rms_gated_{}", c.L);
    auto meta = std::make_unique<rms_gated::metadata>(c.L, Bind{0, c.o_at}, Bind{0, c.z_at}, Bind{0, c.w_at},
                                                      Bind{0, c.y_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }
  // the launch alone: this app's warm kernels with an empty sequence
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_gated/rms_gated"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("HEAD %d, HEADS %d, chunk %d heads; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", HEAD,
              HEADS, rms_gated::CHUNK_HEADS, rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(),
              npu.elf_bytes(), npu.packet_bytes(), npu.build_ms());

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
    std::vector<double> want(c.n);
    reference(a + c.o_at / 2, a + c.z_at / 2, a + c.w_at / 2, c.L, want.data());
    return compare(a + c.y_at / 2, want, c.n);
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.y_at, 0xff, 2 * c.n);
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
    const double bytes = 2.0 * 3 * c.n; // o, z in; y out
    std::printf("L %5d  %s  cos %.7f  rel L2 %.2e (raw %.2e)  max %d ulp, %.2f%% at 1 ulp, %zu worse, %zu NaN"
                "  (cold: cos %.7f L2 %.2e)\n",
                c.L, ok ? "PASS" : "FAIL", warm.cosine, warm.rel_l2, warm.rel_l2_raw, warm.max_ulp,
                100.0 * warm.off1 / c.n, warm.worse, warm.nan, cold.cosine, cold.rel_l2);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint16_t *got = c.arena.map<uint16_t *>() + c.y_at / 2;
    if (saved) std::fwrite(got, 2, c.n, saved);
    if (golden) { // against the y of another kernel: words that differ, elements more than 1 ulp apart
      std::vector<uint16_t> other(c.n);
      const size_t r = std::fread(other.data(), 2, c.n, golden);
      auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; };
      size_t diff = 0, far = 0;
      int max_d = 0;
      for (size_t i = 0; i < r; ++i) {
        const int d = std::abs(ord(got[i]) - ord(other[i]));
        diff += d != 0;
        far += d > 1;
        max_d = std::max(max_d, d);
      }
      std::printf("        vs %s: %zu of %zu words differ, %zu more than 1 ulp apart (max %d ulp)%s\n", cmp.c_str(), diff,
                  c.n, far, max_d, r != c.n ? " (file too short)" : "");
    }
    if (!ok && std::getenv("RG_DUMP")) { // debug: the first 96 outputs against the reference
      const uint16_t *a = c.arena.map<uint16_t *>();
      std::vector<double> want(c.n);
      reference(a + c.o_at / 2, a + c.z_at / 2, a + c.w_at / 2, c.L, want.data());
      for (int i = 0; i < 96; ++i)
        std::printf("        [%2d] got %12.5g want %12.5g  (o %9.4g z %9.4g)\n", i, f32(a[c.y_at / 2 + i]), want[i],
                    f32(a[c.o_at / 2 + i]), f32(a[c.z_at / 2 + i]));
    }
    if (!ok && warm.first_bad != (size_t)-1)
      std::printf("        first bad element %zu (row %zu, head %zu, lane %zu): got %g, want %g\n", warm.first_bad,
                  warm.first_bad / ROW, warm.first_bad % ROW / HEAD, warm.first_bad % HEAD, warm.first_got,
                  warm.first_want);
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
