//===- test_rms_gated_mxint8.cpp - the rms_gated_mxint8 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows (x row scales 1, 0.01, 100, 1, 0; z row scales 4, 0.1, 30, 300; w = 0.9 + 0.2 N), x and z
// quantized to MX36 (common/mxint8_ref), tensors at word offsets of one arena BO. The reference is
// rmsnorm(x) w silu(z) in fp64 of the dequantized x and z, made before any run (stored as fp32).
// Pass (user 2026-11-25, not bit-exact): the dequantized y against the reference, mxint8_ref::check (MX out),
// and every 36 B unit of y has the same E 4 times (the MX36 edge).
// Each L: a cold call alone (checked), then the runlist of 1 cold call + `--calls` reruns, `--iters` timed runs
// into a poisoned out; the output of the first timed run is checked (no CPU work between timed runs).
// `--save FILE` writes the y bytes of every case after the timed run. `--cmp FILE` compares them with a
// saved file (bytes that differ, largest value change).
//
//   test_rms_gated_mxint8.exe --package DIR [--L L,L..] [--calls N] [--iters N] [--rerun 0|1]
//                             [--save FILE | --cmp FILE]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/npu_utils.hpp"
#include "mxint8_ref.hpp"
#include "rms_gated_mxint8_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using rms_gated_mxint8::HEAD;
using rms_gated_mxint8::HEADS;

constexpr int D = HEADS * HEAD;        // values of a row
constexpr int ROW_BYTES = D / 32 * 36; // MX36 bytes of a row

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

/// MX36 rows (n values) -> fp32
static void dequant36(const uint8_t *u, size_t n, float *v) {
  std::vector<int8_t> m(n);
  std::vector<uint8_t> E(n / 32);
  mxint8_ref::unpack36(u, n, m.data(), E.data());
  mxint8_ref::dequantize(m.data(), E.data(), n, v);
}

/// The fp64 y of L rows (as fp32), from the MX36 x and z rows.
static void reference(const uint8_t *x, const uint8_t *z, const uint16_t *w, int L, float *y) {
  std::vector<float> xf(D), zf(D);
  for (int t = 0; t < L; ++t) {
    dequant36(x + (size_t)t * ROW_BYTES, D, xf.data());
    dequant36(z + (size_t)t * ROW_BYTES, D, zf.data());
    for (int h = 0; h < HEADS; ++h) {
      const float *xh = xf.data() + h * HEAD, *zh = zf.data() + h * HEAD;
      double ss = 0;
      for (int i = 0; i < HEAD; ++i) ss += (double)xh[i] * xh[i];
      const double s = 1.0 / std::sqrt(ss / HEAD + rms_gated_mxint8::EPS);
      for (int i = 0; i < HEAD; ++i)
        y[(size_t)t * D + h * HEAD + i] =
            (float)((double)xh[i] * s * f32(w[i]) * zh[i] / (1.0 + std::exp(-(double)zh[i])));
    }
  }
}

/// MX36 rows of v (L x D fp32) into out; returns the largest E gap of a non-zero block pair (64 values).
static int quantize_rows(const std::vector<float> &v, int L, uint8_t *out) {
  std::vector<int8_t> m(D);
  std::vector<uint8_t> E(D / 32);
  int gap = 0;
  for (int t = 0; t < L; ++t) {
    mxint8_ref::quantize(v.data() + (size_t)t * D, D, m.data(), E.data());
    mxint8_ref::pack36(m.data(), E.data(), D, out + (size_t)t * ROW_BYTES);
    for (int b = 0; b < D / 32; b += 2) {
      bool z0 = true, z1 = true;
      for (int i = 0; i < 32; ++i) z0 &= m[32 * b + i] == 0, z1 &= m[32 * b + 32 + i] == 0;
      if (!z0 && !z1) gap = std::max(gap, std::abs((int)E[b] - (int)E[b + 1]));
    }
  }
  return gap;
}

int main(int argc, char **argv) {
  std::string package, Ls = "1,3,6,7,13,36,256,2048,4095,4096,4097,8192,16384,65536";
  std::string save, cmp;
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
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
  int gap = 0;
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * D, nb = (size_t)c.L * ROW_BYTES;
    // arena: [64 B pad][x][z][w][y], every part at a word offset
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
    gap = std::max(gap, quantize_rows(xv, c.L, a + c.x_at));
    gap = std::max(gap, quantize_rows(zv, c.L, a + c.z_at));
    uint16_t *w = (uint16_t *)(a + c.w_at);
    for (int i = 0; i < HEAD; ++i) w[i] = bf16(0.9f + 0.2f * nd(gen));
    c.ref.resize(n);
    reference(a + c.x_at, a + c.z_at, w, c.L, c.ref.data());
    c.key = std::format("rms_gated_mxint8_{}", c.L);
    auto meta = std::make_unique<rms_gated_mxint8::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.z_at},
                                                             Bind{0, c.w_at}, Bind{0, c.y_at});
    meta->rerun = rerun; // the metadata sets it; --rerun 0 times warm launches
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls_of(c.L); ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }
  if (gap > 144) {
    std::printf("input has an E gap %d > 144 in a block pair (the dequant MMAC rounds there)\n", gap);
    return 1;
  }
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>("rms_gated_mxint8/rms_gated_mxint8"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("HEADS %d HEAD %d; largest E gap %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n",
              HEADS, HEAD, gap, rerun ? "1 cold call + reruns" : "no rerun", npu.kernel_count(), npu.elf_bytes(),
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
  struct Error {
    bool ok = false;
    size_t e_bad = 0;
  };
  auto check = [](Case &c, const char *when) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *y = c.arena.map<uint8_t *>() + c.y_at;
    const size_t n = (size_t)c.L * D;
    Error e;
    for (size_t u = 0; u < n / 32; ++u)
      for (int j = 1; j < 4; ++j) e.e_bad += y[u * 36 + 9 * j] != y[u * 36];
    std::vector<float> v(n);
    dequant36(y, n, v.data());
    const std::string name = std::format("  L {} {}: y", c.L, when);
    e.ok = mxint8_ref::check(name.c_str(), c.ref.data(), v.data(), n, true) && !e.e_bad;
    if (e.e_bad) std::printf("  L %d %s: %zu units with 4 different E\n", c.L, when, e.e_bad);
    return e;
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.y_at, 0xff, c.end - c.y_at);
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
    std::vector<double> t{many.run_ms() * 1000 / many.size()};
    const Error warm = check(c, "warm");
    for (int i = 1; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold.ok && warm.ok;
    fails += !ok;
    const double bytes = (size_t)c.L * 3.0 * ROW_BYTES; // x, z in; y out
    std::printf("L %5d  %s  %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", c.L, ok ? "PASS" : "FAIL",
                us, iters, t.front(), t.back(), rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
    const uint8_t *got = c.arena.map<uint8_t *>() + c.y_at;
    const size_t nb = (size_t)c.L * ROW_BYTES;
    if (saved) std::fwrite(got, 1, nb, saved);
    if (golden) { // against the y of another build: bytes that differ, largest change of a dequantized value
      std::vector<uint8_t> other(nb);
      const size_t r = std::fread(other.data(), 1, nb, golden);
      size_t diff = 0;
      for (size_t i = 0; i < r; ++i) diff += got[i] != other[i];
      std::vector<float> a((size_t)c.L * D), b((size_t)c.L * D);
      dequant36(got, a.size(), a.data());
      dequant36(other.data(), b.size(), b.data());
      double md = 0;
      for (size_t i = 0; i < a.size(); ++i) md = std::max(md, (double)std::fabs(a[i] - b[i]));
      std::printf("        vs %s: %zu of %zu bytes differ, largest value change %.3g%s\n", cmp.c_str(), diff, nb, md,
                  r != nb ? " (file too short)" : "");
    }
  }
  if (saved) std::fclose(saved);
  if (golden) std::fclose(golden);
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c, "mixed").ok;
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
