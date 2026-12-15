//===- test_mm_dot_mxint8.cpp - mm_dot_mxint8 against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random x rows (row scales 1, 0.01, 3, 0) as MX33 rows (common/mxint8_ref round_mx33), W = 0.05 N(0, 1) bf16,
// at odd offsets of one arena BO. The references use the values that the MX33 rows hold (exact in bf16).
// Cases: each L of --L with act sigmoid, and L 64 with each act of --acts.
// Pass: each out word has a zero low half, and its bf16 y is within 1 bf16 ulp of the double reference
// act(sum x w), or within 1.2e-5 sum |x w| of it (cancellation in the dot). Info: words that differ from a model
// of the kernel fp32 order (model_word).
// Each case: a cold call alone (checked), then the runlist of 1 cold call + `--calls` reruns, `--iters` timed runs
// into a poisoned out; the output of the last timed run is checked (no CPU work between timed runs).
//
//   test_mm_dot_mxint8.exe --package DIR [--L L,L..] [--acts A,A..] [--calls N] [--iters N] [--rerun 0|1]
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "mxint8_ref.hpp"
#include "mm_dot_mxint8_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <sstream>

using mm_dot_mxint8::K;
using mm_dot_mxint8::N;
using mm_dot_mxint8::X_ROW_BYTES;

static uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

static float u2f(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static uint16_t bf16(float f) {
  const uint32_t u = f2u(f);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

static float f32(uint16_t b) { return u2f((uint32_t)b << 16); }

/// sigmoid with the fp32 operations of the kernel (sigmoid_f32), in its order.
static float model_sigmoid(float d) {
  const float a = std::min(u2f(f2u(d) & 0x7fffffffu), 87.0f);
  volatile float t = a * -1.44269504f;
  const float nm = t + 12582912.0f;
  const float n = nm - 12582912.0f;
  volatile float f = -a - (float)(volatile float)(n * 0.693359375f);
  volatile float g = n * -2.12194440e-4f;
  f = f - g;
  const float coef[6] = {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  float p = 1.0f / 720;
  for (int i = 0; i < 6; i++) {
    volatile float pf = p * f;
    p = pf + coef[i];
  }
  const float scale = u2f((uint32_t)((int32_t)(f2u(nm) - 0x4B400000u) + 127) << 23);
  volatile float e = p * scale;
  const float q = e + 1.0f;
  float r = u2f(0x7EF311C3u - f2u(q));
  for (int k = 0; k < 4; k++) {
    volatile float qr = q * r;
    volatile float s = 2.0f - qr;
    r = r * s;
  }
  volatile float er = e * r;
  return (f2u(d) >> 31) ? er : r;
}

/// The out word of one dot with the fp32 operations of the kernel (mm_dot_mxint8_row, act_word), in its order.
static uint32_t model_word(const uint16_t *x, const uint16_t *w, int act) {
  float d0[32] = {}, d1[32] = {}, t[32], u[16];
  for (int i = 0; i < K / 64; ++i)
    for (int j = 0; j < 32; ++j) {
      d0[j] += f32(x[64 * i + j]) * f32(w[64 * i + j]); // bf16 products are exact in fp32
      d1[j] += f32(x[64 * i + 32 + j]) * f32(w[64 * i + 32 + j]);
    }
  for (int j = 0; j < 32; ++j) t[j] = d0[j] + d1[j];
  for (int j = 0; j < 16; ++j) u[j] = t[j] + t[j + 16];
  for (int k = 8; k >= 1; k /= 2)
    for (int j = 0; j < k; ++j) u[j] = u[j] + u[j + k];
  const float d = u[0];
  volatile float s = d;
  if (act == mm_dot_mxint8::ACT_SIGMOID) {
    s = model_sigmoid(d);
  } else if (act == mm_dot_mxint8::ACT_SILU) {
    s = d * model_sigmoid(d);
  } else if (act == mm_dot_mxint8::ACT_GELU) {
    volatile float d2 = d * d;
    volatile float d3 = d2 * d;
    volatile float c = d3 * 0.044715f;
    volatile float v = d + c;
    volatile float z = v * 1.5957691216f;
    s = d * model_sigmoid(z);
  }
  return (uint32_t)bf16(s) << 16;
}

static double act_ref(double d, int act) {
  const double sig = 1 / (1 + std::exp(-d));
  if (act == mm_dot_mxint8::ACT_SIGMOID) return sig;
  if (act == mm_dot_mxint8::ACT_SILU) return d * sig;
  if (act == mm_dot_mxint8::ACT_GELU) return 0.5 * d * (1 + std::tanh(0.7978845608028654 * (d + 0.044715 * d * d * d)));
  return d;
}

struct Error {
  size_t bad = 0, low = 0, model_off = 0; // words off the tolerance, words with a low half, words off the model
  double worst_ulp = 0;
  bool ok = false;
};

int main(int argc, char **argv) {
  std::string package, Ls = "1,5,12,13,64,513,2048", acts = "0,1,2";
  int calls = 100, iters = 5;
  bool rerun = true;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--acts") acts = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L, act;
    size_t x_at, w_at, out_at, end;
    xrt::bo arena;
    std::string key;
    std::vector<double> ref, mag; // act(d) and sum |x w| of each word
    std::vector<uint32_t> model;
  };
  std::vector<Case> cases;
  {
    std::stringstream ss(Ls);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back({std::stoi(s), mm_dot_mxint8::ACT_SIGMOID});
    std::stringstream sa(acts);
    for (std::string s; std::getline(sa, s, ',');)
      if (!s.empty()) cases.push_back({64, std::stoi(s)});
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::map<std::string, npu_utils::npu_app> apps;
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (Case &c : cases) {
    const size_t n = (size_t)c.L * K, xn = (size_t)c.L * X_ROW_BYTES;
    // arena: [64 B pad][x][W][4 B][out], every part at a word offset
    c.x_at = 64;
    c.w_at = c.x_at + xn;
    c.out_at = c.w_at + 2 * (size_t)N * K + 4;
    c.end = c.out_at + 4 * (size_t)c.L * mm_dot_mxint8::OUT_WORDS_ROW;
    c.arena = xrt::ext::bo{device, c.end};
    uint16_t *a = c.arena.map<uint16_t *>();
    uint8_t *xq = c.arena.map<uint8_t *>() + c.x_at;
    uint16_t *w = a + c.w_at / 2;
    std::vector<uint16_t> xd(n);
    uint16_t *x = xd.data(); // the values of the MX33 rows, as bf16 (exact)
    std::vector<float> row(K), y(K);
    static const float x_scale[] = {1.0f, 0.01f, 3.0f, 0.0f};
    for (int t = 0; t < c.L; ++t) {
      for (int i = 0; i < K; ++i) row[i] = x_scale[t % 4] * nd(gen);
      mxint8_ref::round_mx33(row.data(), K, xq + (size_t)t * X_ROW_BYTES, y.data());
      for (int i = 0; i < K; ++i) x[(size_t)t * K + i] = bf16(y[i]);
    }
    for (int i = 0; i < N * K; ++i) w[i] = bf16(0.05f * nd(gen));
    for (int t = 0; t < c.L; ++t)
      for (int o = 0; o < N; ++o) {
        double d = 0, m = 0;
        for (int i = 0; i < K; ++i) {
          const double p = (double)f32(x[(size_t)t * K + i]) * f32(w[(size_t)o * K + i]);
          d += p, m += std::fabs(p);
        }
        c.ref.push_back(act_ref(d, c.act));
        c.mag.push_back(m);
        c.model.push_back(model_word(x + (size_t)t * K, w + (size_t)o * K, c.act));
      }
    c.key = std::format("mm_dot_mxint8_{}_{}", c.L, c.act);
    auto meta = std::make_unique<mm_dot_mxint8::metadata>(c.L, c.act, Bind{0, c.x_at}, Bind{0, c.w_at},
                                                         Bind{0, c.out_at});
    meta->rerun = rerun;
    apps[c.key] = npu.create_app(std::move(meta));
    npu.runlist("one_" + c.key).add(apps.at(c.key), {c.arena});
    npu.runlist("mixed").add(apps.at(c.key), {c.arena});
    for (int i = 0; i <= calls; ++i) npu.runlist("many_" + c.key).add(apps.at(c.key), {c.arena});
  }
  apps["empty"] = npu.create_app(std::make_unique<npu_utils::empty_metadata>(std::string(mm_dot_mxint8::PKG_NAME) + "/mm_dot_mxint8"));
  for (int i = 0; i < calls; ++i) npu.runlist("many_empty").add(apps.at("empty"), {});
  npu.build();
  std::printf("K %d N %d; %s; ELF: %zu kernels, %zu B; packets %zu B; build %.0f ms\n", K, N,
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
  auto check = [](Case &c) {
    c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint8_t *out_ptr = c.arena.map<uint8_t *>() + c.out_at;
    const uint32_t *got = (const uint32_t *)out_ptr;
    const uint16_t *got_bf = (const uint16_t *)out_ptr;
    Error e;
    for (size_t i = 0; i < c.ref.size(); ++i) {
      const uint32_t w32 = mm_dot_mxint8::OUT_BF16 ? ((uint32_t)got_bf[i] << 16) : got[i];
      if constexpr (!mm_dot_mxint8::OUT_BF16) e.low += (got[i] & 0xffff) != 0;
      e.model_off += w32 != c.model[i];
      const double y = u2f(w32 & 0xffff0000u), r = c.ref[i];
      int ex;
      std::frexp(r, &ex);
      const double ulp = r == 0 ? 0 : std::ldexp(1.0, ex - 8), err = std::fabs(y - r);
      if (ulp > 0) e.worst_ulp = std::max(e.worst_ulp, err / ulp);
      e.bad += !(err <= ulp || err <= 1.2e-5 * c.mag[i]) || std::isnan(y);
    }
    e.ok = !e.bad && !e.low;
    return e;
  };
  auto poison = [](Case &c) {
    std::memset(c.arena.map<char *>() + c.out_at, 0xa5, c.end - c.out_at);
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
    const bool ok = cold.ok && warm.ok;
    fails += !ok;
    const double bytes = 2.0 * N * K + (size_t)c.L * (1.0 * X_ROW_BYTES + 4.0 * mm_dot_mxint8::OUT_WORDS_ROW);
    std::printf("L %5d act %d  %s  off %zu, low half %zu, worst %.2f ulp, off the kernel model %zu (cold %zu, %zu)\n",
                c.L, c.act, ok ? "PASS" : "FAIL", warm.bad, warm.low, warm.worst_ulp, warm.model_off, cold.bad,
                cold.low);
    std::printf("        %8.1f us/call (median of %d, %.1f..%.1f; %s)  %6.1f GB/s\n", us, iters, t.front(), t.back(),
                rerun ? "1 cold + reruns" : "no rerun", bytes / us / 1e3);
  }
  npu.runlist("mixed").run_ms();
  for (Case &c : cases) poison(c);
  npu.runlist("mixed").run_ms();
  size_t bad = 0;
  for (Case &c : cases) bad += !check(c).ok;
  std::printf("mixed runlist of every case: %zu cases failed  %s\n", bad, bad ? "FAIL" : "PASS");
  fails += bad != 0;
  return fails ? 1 : 0;
}
