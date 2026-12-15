//===- test_mvm_bf16w.cpp - mvm design bf16w against the CPU and rms_add -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random bf16 W (mm's packed layout, [M/64][K/32][64 n][32 k]) and x; every case is one call of mvm_bf16w.
//   plain: y = act(W x) for each segment (one call for all segments of a case)
//   norm:  h' = h + r, x = rmsnorm(h') gamma made on the cores, [x | h'] out, then the segments against x.
//          "check" runs norm, then rms_add (L = 1) + a plain call on its x: [x | h'] and y must be bit-identical.
//   glu:   norm mode, program mvm_bf16w_glu: a panel is [32 gate | 32 up] rows, y = bf16(bf16(act(g)) u) (M / 2).
// y is checked against fp64 sums of the same bf16 W and x: rel L2 <= 2e-3. Each case is timed as 1 cold call + N
// reruns into a poisoned y, median of 5 runlists; then a mixed runlist of all cases (warm calls). The CPU reference
// runs after all runlists.
//
//   test_mvm_bf16w.exe --package DIR [--plain S,S..] [--norm S,S..] [--glu S,S..] [--calls N] [--act N] [--big-calls N]
//   S = M[+M..]xK (plain) or M[+M..] (norm, glu: K = D). Empty list: no case of that kind.
//   Defaults from the params header: plain "6144+2048xD,1024x2D,1024xX_K", norm "5120,248320", glu "7168" (act 2).
//   --big-calls: reruns for a case with more than 64 MB of W (default 20).
//
//===----------------------------------------------------------------------===//

#include "mvm_bf16w_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "rms_add_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

namespace mb = mvm_bf16w;

static float bf(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static uint16_t to_bf(float f) { // RNE
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
static double act_ref(double g, int act) {
  if (act == mb::ACT_SILU) return g / (1 + std::exp(-g));
  if (act == mb::ACT_GELU) return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
  return g;
}
/// W[m][k] in the packed layout of M x K: panel m / 64, step k / 32, row m % 64, k % 32.
static size_t packed_at(int m, int k, int K) {
  return ((size_t)(m / 64) * (K / 32) + k / 32) * 2048 + (m % 64) * 32 + k % 32;
}

struct Case {
  std::string kind; // plain, norm, glu
  std::vector<int> Ms;
  int K;
  std::string name;
  size_t wbytes = 0, ysum = 0;
  xrt::bo w, a; // a: arena [x or h | r | gamma | xh (norm) | xh (rms) | y (call) | y (check)]
  size_t r_at, g_at, xhn_at, xhr_at, y_at, yc_at;
  npu_utils::npu_app main, rms, plain;
  std::vector<double> us;
  uint32_t hash = 2166136261u;
  bool xh_same = true, rerun_same = true;
  size_t y_diff = 0;
  std::vector<uint16_t> y_timed; // y of the last timed runlist (reruns)
};

int main(int argc, char **argv) {
  const int D = mb::D, XK = mb::X_K;
  std::string package, plain_s = std::format("6144+2048x{},1024x{},1024x{}", D, std::min(2 * D, XK), XK),
                       norm_s = "5120,248320", glu_s = "7168";
  int calls = 100, big_calls = 20, act = -1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--plain") plain_s = argv[i + 1];
    else if (o == "--norm") norm_s = argv[i + 1];
    else if (o == "--glu") glu_s = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--big-calls") big_calls = std::atoi(argv[i + 1]);
    else if (o == "--act") act = std::atoi(argv[i + 1]);
  }
  static_assert(rms_add::D == mb::D, "the rms_add app makes the x of the check call");

  std::vector<Case> cases;
  auto parse = [&](const std::string &list, const std::string &kind) {
    std::stringstream ss(list);
    for (std::string s; std::getline(ss, s, ',');) {
      if (s.empty()) continue;
      Case c{kind, {}, D, kind + " " + s};
      const size_t xp = s.find('x');
      if (xp != std::string::npos) c.K = std::stoi(s.substr(xp + 1));
      std::stringstream ms(s.substr(0, xp));
      for (std::string m; std::getline(ms, m, '+');) c.Ms.push_back(std::stoi(m));
      cases.push_back(std::move(c));
    }
  };
  parse(plain_s, "plain");
  parse(norm_s, "norm");
  parse(glu_s, "glu");

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0, 1);
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    Case &c = cases[ci];
    const bool glu = c.kind == "glu", norm = c.kind != "plain";
    const int cact = act >= 0 ? act : (glu ? mb::ACT_SILU : mb::ACT_NONE);
    for (int M : c.Ms) c.wbytes += (size_t)M * c.K * 2, c.ysum += (size_t)(glu ? M / 2 : M) * 2;
    c.w = xrt::ext::bo{device, c.wbytes};
    uint16_t *w = c.w.map<uint16_t *>();
    // W = uniform(-1, 1) / sqrt(K), bf16; a hash per value so that big W fill in parallel
    const float ws = 1.0f / std::sqrt((float)c.K);
    const size_t nw = c.wbytes / 2;
#pragma omp parallel for num_threads(8)
    for (long long i = 0; i < (long long)nw; ++i) {
      uint64_t h = (uint64_t)i * 0x9E3779B97F4A7C15ull + ci * 0xD1B54A32D192ED03ull;
      h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
      w[i] = to_bf(ws * ((float)(h >> 40) / (float)(1 << 23) - 1.0f));
    }
    const size_t row = 2 * (size_t)D, xb = 2 * (size_t)c.K;
    c.r_at = xb, c.g_at = c.r_at + row, c.xhn_at = c.g_at + row, c.xhr_at = c.xhn_at + 2 * row;
    c.y_at = (c.xhr_at + 2 * row + 4095) / 4096 * 4096, c.yc_at = (c.y_at + c.ysum + 4095) / 4096 * 4096;
    c.a = xrt::ext::bo{device, c.yc_at + c.ysum};
    uint16_t *a = c.a.map<uint16_t *>();
    for (int i = 0; i < c.K; ++i) a[i] = to_bf((norm ? 3 : 1) * nd(gen));
    for (int i = 0; i < D; ++i) a[c.r_at / 2 + i] = to_bf(nd(gen)), a[c.g_at / 2 + i] = to_bf(1 + 0.5f * nd(gen));
    c.w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    // argument 0: the arena; 1: W (the segments one after the other)
    std::vector<mb::Segment> segs, segs_c;
    size_t wo = 0, yo = 0;
    for (int M : c.Ms) {
      segs.push_back({{1, wo}, {0, c.y_at + yo}, M});
      segs_c.push_back({{1, wo}, {0, c.yc_at + yo}, M});
      wo += (size_t)M * c.K * 2, yo += (size_t)(glu ? M / 2 : M) * 2;
    }
    if (norm) {
      c.main = npu.create_app(std::make_unique<mb::norm_metadata>(D, Bind{0, 0}, Bind{0, c.r_at}, Bind{0, c.g_at},
                                                                  Bind{0, c.xhn_at}, segs, glu, cact));
      c.rms = npu.create_app(std::make_unique<rms_add::metadata>(1, Bind{0, 0}, Bind{0, c.r_at}, Bind{0, c.g_at},
                                                                 Bind{0, c.xhr_at}));
      if (!glu) c.plain = npu.create_app(std::make_unique<mb::metadata>(D, Bind{0, c.xhr_at}, segs_c, cact));
    } else {
      c.main = npu.create_app(std::make_unique<mb::metadata>(c.K, Bind{0, 0}, segs, cact));
    }
    const int n = c.wbytes > (64u << 20) ? big_calls : calls;
    for (int i = 0; i <= n; ++i) npu.runlist(c.name).add(c.main, {c.a, c.w});
    if (norm) {
      npu.runlist("check " + c.name).add(c.main, {c.a, c.w});
      npu.runlist("check " + c.name).add(c.rms, {c.a, c.w});
      if (!glu) npu.runlist("check " + c.name).add(c.plain, {c.a, c.w});
    }
  }
  size_t mix_calls = 0;
  for (int i = 0; i < 10; ++i)
    for (Case &c : cases)
      if (c.wbytes <= (64u << 20)) npu.runlist("mix").add(c.main, {c.a, c.w}), ++mix_calls;
  npu.build();

  // Timed runlists first (poisoned y), the check runlists last; the CPU reference after all of them.
  for (Case &c : cases) {
    npu_utils::npu_runlist &rl = npu.runlist(c.name);
    rl.run_ms();
    for (int r = 0; r < 5; ++r) {
      std::memset(c.a.map<char *>() + c.y_at, 0xff, c.ysum);
      c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      c.us.push_back(rl.run_ms() * 1000 / rl.size());
    }
    std::sort(c.us.begin(), c.us.end());
  }
  double mix_us = 0;
  if (mix_calls) {
    npu.runlist("mix").run_ms();
    mix_us = npu.runlist("mix").run_ms() * 1000 / 10;
  }
  for (Case &c : cases) {
    c.a.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *yt = c.a.map<uint16_t *>() + c.y_at / 2;
    c.y_timed.assign(yt, yt + c.ysum / 2);
    for (uint16_t v : c.y_timed) c.hash = (c.hash ^ v) * 16777619u;
    if (c.kind == "plain") continue;
    char *a = c.a.map<char *>();
    std::memset(a + c.xhn_at, 0xff, 4 * (size_t)D);
    std::memset(a + c.xhr_at, 0xff, 4 * (size_t)D);
    std::memset(a + c.y_at, 0xff, c.ysum);
    std::memset(a + c.yc_at, 0xff, c.ysum);
    c.a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    npu.runlist("check " + c.name).run_ms();
    c.a.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    c.xh_same = !std::memcmp(a + c.xhn_at, a + c.xhr_at, 4 * (size_t)D);
    if (c.kind == "norm") c.y_diff = std::memcmp(a + c.y_at, a + c.yc_at, c.ysum) != 0;
    c.rerun_same = !std::memcmp(a + c.y_at, c.y_timed.data(), c.ysum); // the cold check call = the reruns
  }

  int fails = 0;
  for (Case &c : cases) {
    const bool glu = c.kind == "glu", norm = c.kind != "plain";
    const int cact = act >= 0 ? act : (glu ? mb::ACT_SILU : mb::ACT_NONE);
    const uint16_t *a = c.a.map<uint16_t *>(), *w = c.w.map<uint16_t *>();
    const uint16_t *x = norm ? a + c.xhn_at / 2 : a; // norm: the x the cores made (bit-checked against rms_add)
    double num = 0, den = 0;
    size_t wo = 0, yo = 0;
    for (int M : c.Ms) {
      const uint16_t *ws = w + wo, *y = a + c.y_at / 2 + yo;
#pragma omp parallel for reduction(+ : num, den) num_threads(8)
      for (int p = 0; p < M / 64; ++p) {
        double s[64];
        for (int n = 0; n < 64; ++n) {
          double acc = 0;
          for (int k = 0; k < c.K; ++k) acc += (double)bf(ws[packed_at(p * 64 + n, k, c.K)]) * bf(x[k]);
          s[n] = acc;
        }
        for (int n = 0; n < (glu ? 32 : 64); ++n) {
          const double e = glu ? (double)bf(to_bf(bf(to_bf((float)act_ref(s[n], cact))) * (float)s[n + 32]))
                               : act_ref(s[n], cact);
          const double g = bf(y[p * (glu ? 32 : 64) + n]);
          num += std::isfinite(g) ? (g - e) * (g - e) : 1e30;
          den += e * e;
        }
      }
      wo += (size_t)M * c.K, yo += glu ? M / 2 : M;
    }
    const double rel = std::sqrt(num / den);
    const bool ok = rel <= 2e-3 && c.xh_same && !c.y_diff && c.rerun_same;
    fails += !ok;
    const double med = c.us[c.us.size() / 2];
    std::printf("%-22s K %5d act %d  rel L2 %.2e", c.name.c_str(), c.K, cact, rel);
    if (norm) std::printf("  [x | h'] %s rms_add", c.xh_same ? "==" : "DIFFERS from");
    if (c.kind == "norm") std::printf("  y %s rms_add + plain", c.y_diff ? "DIFFERS from" : "==");
    if (!c.rerun_same) std::printf("  y of the reruns DIFFERS from the check call");
    std::printf("  %s  %8.1f us/call [%.1f-%.1f] (1 cold + %zu rerun, median of 5)  %6.1f GB/s W  y %08x\n",
                ok ? "PASS" : "FAIL", med, c.us.front(), c.us.back(), npu.runlist(c.name).size() - 1,
                c.wbytes / med / 1e3, c.hash);
  }
  if (mix_us > 0) std::printf("mix (all cases <= 64 MB of W, warm calls): %.1f us a round\n", mix_us);
  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
