//===- test_rms_gated_mxint8.cpp - the rms_gated_mxint8 app against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random rows (x row scales 1, 0.01, 100, 1, 0; z row scales 4, 0.1, 30, 300; w = 0.9 + 0.2 N), x and z
// quantized to MXINT8 (common/mxint8_ref), tensors at word offsets of one arena BO. The reference is made
// before any run: the fp32 steps of kernel/rms_gated_mxint8.cc in its order (model_s, model_y; each step
// flushes denormals; exp2 by the VEXP2 table host/exp2_t12.hpp), then quantize + pack33.
// Pass: y bit-exact (every byte). Quality (printed): the y values against fp64 rmsnorm(x) w silu(z) of the
// dequantized x and z: cosine and rel L2.
// Each L: a cold call alone (checked), then the runlist of 1 cold call + `--calls` reruns, `--iters` timed runs
// into a poisoned out; the output of the last timed run is checked (no CPU work between timed runs).
//
//   test_rms_gated_mxint8.exe --package DIR [--L L,L..] [--calls N] [--iters N] [--rerun 0|1]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/npu_utils.hpp"
#include "exp2_t12.hpp"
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
using mxint8_ref::f2u;
using mxint8_ref::ftz;
using mxint8_ref::u2f;

constexpr int D = HEADS * HEAD;         // values of a row
constexpr int ROW_BYTES = D / 32 * 33; // MXINT8 bytes of a row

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

// fp32 steps of the kernel; volatile keeps each one a separate rounding
static float fmul(float a, float b) { volatile float r = ftz(a) * ftz(b); return ftz(r); }
static float fadd(float a, float b) { volatile float r = ftz(a) + ftz(b); return ftz(r); }
static float fsub(float a, float b) { volatile float r = ftz(a) - ftz(b); return ftz(r); }
/// vmac.f / vmsc.f: one rounding of a*b+c (fused; HW run 2026-11, a separate mul+add fails 1-2 bytes in 2^28)
static float ffma(float a, float b, float c) { volatile float r = std::fmaf(ftz(a), ftz(b), ftz(c)); return ftz(r); }

/// s = 1 / rms of one head (HEAD fp32), the kernel's lane sums, lane tree and Newton steps.
static float model_s(const float *x) {
  float s0[32] = {}, s1[32] = {}, t[32], u[16];
  for (int i = 0; i < HEAD / 64; ++i)
    for (int j = 0; j < 32; ++j) {
      s0[j] = fadd(s0[j], fmul(x[64 * i + j], x[64 * i + j])); // MX squares are exact in fp32
      s1[j] = fadd(s1[j], fmul(x[64 * i + 32 + j], x[64 * i + 32 + j]));
    }
  for (int j = 0; j < 32; ++j) t[j] = fadd(s0[j], s1[j]);
  for (int j = 0; j < 16; ++j) u[j] = fadd(t[j], t[j + 16]);
  for (int k = 8; k >= 1; k /= 2) // the kernel merge: adjacent pairs
    for (int j = 0; j < k; ++j) u[j] = fadd(u[2 * j], u[2 * j + 1]);
  float m = fmul(u[0], 1.0f / HEAD);
  m = fadd(m, (float)rms_gated_mxint8::EPS);
  const float half = fmul(m, 0.5f);
  float y = u2f(0x5f3759df - (int32_t)(f2u(m) >> 1));
  for (int k = 0; k < 3; ++k) y = fmul(y, fsub(1.5f, fmul(half, fmul(y, y))));
  return y;
}

/// The gate value of the kernel for one element: (((x w) s) z) r, r = 1 / (1 + exp2(-z log2e)).
static float model_y(float x, float w, float s, float z) {
  constexpr float BIAS = 895.001f, CLAMP = 64.0f, LOG2E = 1.44269504f;
  constexpr float HI = BIAS + CLAMP, LO = BIAS - CLAMP;
  float t = ffma(z, -LOG2E, BIAS);
  t = std::max(std::min(t, HI), LO);
  const int64_t k = (int64_t)std::floor(((double)t - 895.0) * 2048.0);
  const int64_t n = k >> 11, f = k & 2047;
  const float e = u2f((uint32_t)((n + 127) << 23) | ((uint32_t)EXP2_T12[f] << 11));
  const float d = fadd(e, 1.0f);
  const float r0 = u2f((uint32_t)(0x7EF311C7 - (int32_t)f2u(d)));
  const float c1 = ffma(-d, r0, 1.0f);
  const float c2 = fmul(c1, c1);
  const float r1 = ffma(r0, c1, r0);
  const float r = ffma(r1, c2, r1);
  const float q = fmul(fmul(fmul(x, w), s), z); // xs = (x w) s in a pass, then xs z
  return fmul(q, r);
}

/// y bytes and the fp64 y of L rows, from the MX x and z rows.
static void reference(const uint8_t *x, const uint8_t *z, const uint16_t *w, int L, uint8_t *y, double *y64) {
  std::vector<float> xf(D), zf(D), yf(D);
  std::vector<int8_t> m(D);
  std::vector<uint8_t> E(D / 32);
  for (int t = 0; t < L; ++t) {
    const size_t at = (size_t)t * ROW_BYTES;
    for (const uint8_t *src : {x + at, z + at}) {
      for (int b = 0; b < D / 32; ++b) {
        E[b] = src[33 * b];
        std::memcpy(&m[32 * b], src + 33 * b + 1, 32);
      }
      mxint8_ref::dequantize(m.data(), E.data(), D, src == x + at ? xf.data() : zf.data());
    }
    for (int h = 0; h < HEADS; ++h) {
      const float *xh = xf.data() + h * HEAD, *zh = zf.data() + h * HEAD;
      const float s = model_s(xh);
      double ss = 0;
      for (int i = 0; i < HEAD; ++i) ss += (double)xh[i] * xh[i];
      const double s64 = 1.0 / std::sqrt(ss / HEAD + rms_gated_mxint8::EPS);
      for (int i = 0; i < HEAD; ++i) {
        const float wi = f32(w[i]);
        yf[h * HEAD + i] = model_y(xh[i], wi, s, zh[i]);
        y64[(size_t)t * D + h * HEAD + i] = (double)xh[i] * s64 * wi * zh[i] / (1.0 + std::exp(-(double)zh[i]));
      }
    }
    mxint8_ref::quantize(yf.data(), D, m.data(), E.data());
    mxint8_ref::pack33(m.data(), E.data(), D, y + at);
  }
}

/// MX rows of v (L x D fp32) into out; returns the largest E gap of a non-zero block pair (64 values).
static int quantize_rows(const std::vector<float> &v, int L, uint8_t *out) {
  std::vector<int8_t> m(D);
  std::vector<uint8_t> E(D / 32);
  int gap = 0;
  for (int t = 0; t < L; ++t) {
    mxint8_ref::quantize(v.data() + (size_t)t * D, D, m.data(), E.data());
    mxint8_ref::pack33(m.data(), E.data(), D, out + (size_t)t * ROW_BYTES);
    for (int b = 0; b < D / 32; b += 2) {
      bool z0 = true, z1 = true;
      for (int i = 0; i < 32; ++i) z0 &= m[32 * b + i] == 0, z1 &= m[32 * b + 32 + i] == 0;
      if (!z0 && !z1) gap = std::max(gap, std::abs((int)E[b] - (int)E[b + 1]));
    }
  }
  return gap;
}

struct Error {
  size_t y_bad = 0;
  double cosine = 0, rel_l2 = 0;
  bool pass() const { return !y_bad; }
};

int main(int argc, char **argv) {
  std::string package, Ls = "1,3,6,7,13,36,256,2048,4095,4096,4097,8192,16384,65536";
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
    std::vector<uint8_t> y;
    std::vector<double> y64;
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
    c.y.resize(nb);
    c.y64.resize(n);
    reference(a + c.x_at, a + c.z_at, w, c.L, c.y.data(), c.y64.data());
    c.key = std::format("rms_gated_mxint8_{}", c.L);
    auto meta = std::make_unique<rms_gated_mxint8::metadata>(c.L, Bind{0, c.x_at}, Bind{0, c.z_at},
                                                             Bind{0, c.w_at}, Bind{0, c.y_at});
    meta->rerun = rerun;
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
  auto check = [](Case &c) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *y = c.arena.map<uint8_t *>() + c.y_at;
    Error e;
    for (size_t i = 0; i < c.y.size(); ++i)
      if (y[i] != c.y[i] && e.y_bad++ < 20 && std::getenv("RGM_DUMP"))
        std::printf("  y byte %zu (row %zu block %zu at %zu): got %02x want %02x\n", i, i / ROW_BYTES,
                    i % ROW_BYTES / 33, i % 33, y[i], c.y[i]);
    std::vector<int8_t> m(D);
    std::vector<uint8_t> E(D / 32);
    std::vector<float> v(D);
    double dot = 0, gg = 0, ww = 0, d2 = 0;
    for (int t = 0; t < c.L; ++t) {
      const uint8_t *row = y + (size_t)t * ROW_BYTES;
      for (int b = 0; b < D / 32; ++b) {
        E[b] = row[33 * b];
        std::memcpy(&m[32 * b], row + 33 * b + 1, 32);
      }
      mxint8_ref::dequantize(m.data(), E.data(), D, v.data());
      for (int i = 0; i < D; ++i) {
        const double g = v[i], r = c.y64[(size_t)t * D + i];
        dot += g * r, gg += g * g, ww += r * r, d2 += (g - r) * (g - r);
      }
    }
    e.cosine = gg > 0 && ww > 0 ? dot / std::sqrt(gg * ww) : 0;
    e.rel_l2 = ww > 0 ? std::sqrt(d2 / ww) : 0;
    return e;
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.y_at, 0xff, c.end - c.y_at);
    c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };
  int fails = 0;
  for (Case &c : cases) {
    poison(c);
    npu.runlist("one_" + c.key).run_ms();
    const Error cold = check(c);
    npu_utils::npu_runlist &many = npu.runlist("many_" + c.key);
    many.run_ms();
    poison(c);
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) t.push_back(many.run_ms() * 1000 / many.size());
    const Error warm = check(c);
    std::sort(t.begin(), t.end());
    const double us = t[t.size() / 2];
    const bool ok = cold.pass() && warm.pass();
    fails += !ok;
    const double bytes = (size_t)c.L * 3.0 * ROW_BYTES; // x, z in; y out
    std::printf("L %5d  %s  y bytes off %zu (cold %zu)  vs fp64: cos %.7f rel L2 %.2e\n", c.L, ok ? "PASS" : "FAIL",
                warm.y_bad, cold.y_bad, warm.cosine, warm.rel_l2);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
  }
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c).pass();
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
