//===- test_mvm_q8w.cpp - mvm design q8w against the CPU and rms_add -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Random W quantized to Q8_0 (llama.cpp block_q8_0 rows: d = amax / 127 as fp16, q = round(w / d)), packed by
// mvm_q8w::pack_rows / pack_glu_rows; random x. Every case is one call of mvm_q8w. Row 0 has an all-zero block,
// row 1 a block with one large value, row 2 tiny blocks (fp16 d subnormal): its y is checked alone (rel <= 1e-2).
//   plain: y = act(W x) for each segment (one call for all segments of a case)
//   norm:  h' = h + r, x = rmsnorm(h') gamma made on the cores, [x | h'] out, then the segments against x.
//          "check" runs norm, then rms_add (L = 1) + a plain call on its x: [x | h'] and y must be bit-identical.
//   glu:   norm mode, program mvm_q8w_glu: a panel is [32 gate | 32 up] rows, y = bf16(bf16(act(g)) u) (M / 2).
// y is checked against fp64 sums of the dequantized W (fp32(d) q) and x: rel L2 <= 3e-3. Each case is timed as 1 cold call + N
// reruns into a poisoned y, median of 5 runlists; then a mixed runlist of all cases (warm calls). The CPU reference
// runs after all runlists.
//
//   test_mvm_q8w.exe --package DIR [--plain S,S..] [--norm S,S..] [--glu S,S..] [--calls N] [--act N] [--big-calls N]
//   S = M[+M..]xK (plain) or M[+M..] (norm, glu: K = D). Empty list: no case of that kind.
//   Defaults from the params header: plain "6144+2048xD,1024x2D,1024xX_K,248320xD", norm "5120,248320", glu "7168"
//   (act 2).
//   --dump N: print y and the reference of the first N rows of the first segment.
//   --big-calls: reruns for a case with more than 64 MB of W (default 20).
//
//===----------------------------------------------------------------------===//

#include "mvm_q8w_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "rms_add_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>

namespace mb = mvm_q8w;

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
static float half_to_float(uint16_t h) { // exact (subnormals too)
  const int e = (h >> 10) & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp((float)m, -24) : std::ldexp((float)(m | 1024), e - 25);
  return h & 0x8000 ? -v : v;
}
static uint16_t float_to_half(float f) { // RNE, no inf / NaN input
  const uint16_t s = std::signbit(f) ? 0x8000 : 0;
  f = std::fabs(f);
  if (f == 0) return s;
  int e;
  std::frexp(f, &e); // f = m 2^e, m in [0.5, 1)
  const int ex = std::max(e - 11, -24);               // ulp exponent: 11 bits of significand, subnormal ulp 2^-24
  const double r = std::nearbyint(std::ldexp((double)f, -ex)); // significand in ulps (RNE)
  if (r == 0) return s;
  const double v = std::ldexp(r, ex);
  int he;
  std::frexp((float)v, &he);
  if (he - 1 < -14) return s | (uint16_t)std::ldexp(v, 24); // subnormal
  return s | (uint16_t)((he - 1 + 15) << 10 | ((uint32_t)std::ldexp(v, 11 - he) & 1023));
}
static double act_ref(double g, int act) {
  if (act == mb::ACT_SILU) return g / (1 + std::exp(-g));
  if (act == mb::ACT_GELU) return 0.5 * g * (1 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)));
  return g;
}
/// sum_k fp32(d) q x in fp64 over one source row (K / 32 blocks of block_q8_0).
static double row_dot(const uint8_t *row, const uint16_t *x, int K) {
  double acc = 0;
  for (int b = 0; b < K / 32; ++b) {
    const uint8_t *blk = row + (size_t)b * mb::Q8_BLOCK;
    double s = 0;
    for (int k = 0; k < 32; ++k) s += (double)(int8_t)blk[2 + k] * bf(x[32 * b + k]);
    acc += (double)half_to_float((uint16_t)(blk[0] | blk[1] << 8)) * s;
  }
  return acc;
}

struct Case {
  std::string kind; // plain, norm, glu
  std::vector<int> Ms;
  int K;
  std::string name;
  size_t wbytes = 0, ysum = 0;
  std::vector<uint8_t> src; // the block_q8_0 rows: per segment its M rows (GLU: M / 2 gate rows, then M / 2 up rows)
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
  std::string package, plain_s = std::format("6144+2048x{},1024x{},1024x{},248320x{}", D, std::min(2 * D, XK), XK, D),
                       norm_s = "5120,248320", glu_s = "7168";
  int calls = 100, big_calls = 20, act = -1, dump = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--plain") plain_s = argv[i + 1];
    else if (o == "--norm") norm_s = argv[i + 1];
    else if (o == "--glu") glu_s = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--big-calls") big_calls = std::atoi(argv[i + 1]);
    else if (o == "--act") act = std::atoi(argv[i + 1]);
    else if (o == "--dump") dump = std::atoi(argv[i + 1]);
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
    for (int M : c.Ms) c.wbytes += mb::weight_bytes(c.K, M), c.ysum += (size_t)(glu ? M / 2 : M) * 2;
    c.src.resize(c.wbytes);
    c.w = xrt::ext::bo{device, c.wbytes};
    // W = uniform(-1, 1) / sqrt(K) (a hash per value so that big W fill in parallel), quantized to Q8_0 per block
    const float ws = 1.0f / std::sqrt((float)c.K);
    const int nb = c.K / 32;
    const long long rows = (long long)(c.wbytes / ((size_t)nb * mb::Q8_BLOCK));
#pragma omp parallel for num_threads(8)
    for (long long r = 0; r < rows; ++r) {
      for (int b = 0; b < nb; ++b) {
        float v[32], amax = 0;
        for (int k = 0; k < 32; ++k) {
          uint64_t h = (uint64_t)(r * c.K + 32 * b + k) * 0x9E3779B97F4A7C15ull + ci * 0xD1B54A32D192ED03ull;
          h ^= h >> 29, h *= 0xBF58476D1CE4E5B9ull, h ^= h >> 32;
          v[k] = ws * ((float)(h >> 40) / (float)(1 << 23) - 1.0f);
          const int rr = (int)(r % 64);
          if (rr == 0 && b == 0) v[k] = 0;                       // an all-zero block
          if (rr == 1 && b == 1 && k == 5) v[k] = 40 * ws;       // one large value
          if (rr == 2) v[k] *= 1e-4f;                            // fp16 d subnormal
          amax = std::max(amax, std::fabs(v[k]));
        }
        uint8_t *blk = c.src.data() + ((size_t)r * nb + b) * mb::Q8_BLOCK;
        const float d = amax / 127, id = d ? 1 / d : 0;
        const uint16_t dh = float_to_half(d);
        blk[0] = dh & 255, blk[1] = dh >> 8;
        for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t)(int8_t)std::lround(v[k] * id);
      }
    }
    {
      uint8_t *w = c.w.map<uint8_t *>();
      size_t wo = 0;
      for (int M : c.Ms) {
        const size_t sb = (size_t)M * nb * mb::Q8_BLOCK;
        if (glu) mb::pack_glu_rows(c.K, w + wo, c.src.data() + wo, c.src.data() + wo + sb / 2, M / 2);
        else mb::pack_rows(c.K, w + wo, c.src.data() + wo, M);
        wo += sb;
      }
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
      wo += mb::weight_bytes(c.K, M), yo += (size_t)(glu ? M / 2 : M) * 2;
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
    const uint16_t *a = c.a.map<uint16_t *>();
    const uint16_t *x = norm ? a + c.xhn_at / 2 : a; // norm: the x the cores made (bit-checked against rms_add)
    double num = 0, den = 0, tiny = 0;
    size_t so = 0, yo = 0;
    const size_t row_bytes = (size_t)(c.K / 32) * mb::Q8_BLOCK;
    for (int M : c.Ms) {
      const uint8_t *src = c.src.data() + so;
      const uint16_t *y = a + c.y_at / 2 + yo;
      const int n_out = glu ? M / 2 : M;
#pragma omp parallel for reduction(+ : num, den) num_threads(8)
      for (int i = 0; i < n_out; ++i) {
        const double s = row_dot(src + (size_t)i * row_bytes, x, c.K);
        const double e = glu ? (double)bf(to_bf(bf(to_bf((float)act_ref(s, cact))) *
                                               (float)row_dot(src + (size_t)(n_out + i) * row_bytes, x, c.K)))
                             : act_ref(s, cact);
        const double g = bf(y[i]);
        num += std::isfinite(g) ? (g - e) * (g - e) : 1e30;
        den += e * e;
        if (i == 2 && !glu) tiny = std::fabs(g - e) / std::max(std::fabs(e), 1e-30);
        if (i < dump && so == 0) std::printf("  %s y[%d] %.6g  ref %.6g\n", c.name.c_str(), i, g, e);
      }
      so += (size_t)M * row_bytes, yo += n_out;
    }
    const double rel = std::sqrt(num / den);
    const bool ok = rel <= 3e-3 && tiny <= 1e-2 && c.xh_same && !c.y_diff && c.rerun_same;
    fails += !ok;
    const double med = c.us[c.us.size() / 2];
    std::printf("%-22s K %5d act %d  rel L2 %.2e  tiny-d row %.1e", c.name.c_str(), c.K, cact, rel, tiny);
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
