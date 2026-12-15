//===- test_dqmm_q8w.cpp - design q8w of dqmm (packed Q8_0 W) against an fp64 CPU reference -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per shape (K, N, GLU), L and program (plan() or forced): random W through llama.cpp Q8_0 quantization (blocks of 32: d = fp16(amax / 127),
// q = round(w / d)), with an all-zero block, a block with one large value and a row whose d are fp16 subnormals; packed by
// dqmm_q8w::pack_rows / pack_glu_rows. y = x W^T on the NPU (dqmm_q8w::linear_metadata) against fp64 on the dequantized W (w = d q, GLU
// h = bf16(bf16(silu(g)) u)). A case is one runlist of 1 cold call and --calls reruns: it runs once untimed, then y is poisoned (NaN) and it
// runs --repeat times timed (median us per call). Checked: every y value of the rows < L is finite; on the sampled rows (the first 24, the last
// 8, every 61st) rel L2 against fp64 W <= 3e-3 (GLU 6e-3: g and u round to bf16 before silu, as design bf16); the column of the subnormal row
// (plain) and all of h (GLU) against the op's W, bf16(d q), <= 3e-3.
//
//   test_dqmm_q8w.exe --package DIR [--shapes qkv,z,...] [--K 1024,2048 --N 1024 [--glu 0|1|2]] [--L 1,64,...]
//                     [--path auto|image|stream|all] [--calls 20] [--repeat 3]
//
// --shapes: names of the MiniCPM-V-4.7 projections (qkv 1024 x 6144, z 1024 x 2048, attn_qkv 1024 x 5120, out 2048 x 1024,
// glu 1024 x 7168, down 3584 x 1024); K above X_K of the package's config are skipped. --path all: each program that takes the case.
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_q8w_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <tuple>

namespace {

struct Proj {
  const char *name;
  int K, N;
  bool glu = false;
};
constexpr Proj kProjs[] = {
    {"qkv", 1024, 6144}, {"z", 1024, 2048}, {"attn_qkv", 1024, 5120}, {"out", 2048, 1024}, {"glu", 1024, 7168, true}, {"down", 3584, 1024},
};

constexpr double kMaxRel = 3e-3, kMaxRelGlu = 6e-3;
constexpr int kBlock = 32, kBlockBytes = 34;

float half_to_float(uint16_t h) {
  const int e = (h >> 10) & 31, m = h & 1023;
  const float s = (h >> 15) ? -1.0f : 1.0f;
  if (e == 0) return s * std::ldexp((float)m, -24);
  if (e == 31) return m ? NAN : s * INFINITY;
  return s * std::ldexp((float)(1024 + m), e - 25);
}
uint16_t float_to_half(float f) { // round to nearest even, normal and subnormal (|f| < 65504)
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint16_t sign = (uint16_t)((b >> 16) & 0x8000);
  const float a = std::fabs(f);
  if (a == 0) return sign;
  if (a < 6.103515625e-05f) return sign | (uint16_t)std::nearbyint(a * 16777216.0f); // subnormal: m 2^-24
  int e;
  const float fr = std::frexp(a, &e); // a = fr 2^e, fr in [0.5, 1)
  int m = (int)std::nearbyint(fr * 2048.0f) - 1024;
  if (m == 1024) m = 0, ++e;
  return sign | (uint16_t)((e + 14) << 10) | (uint16_t)m;
}

/// rows llama.cpp Q8_0 rows of K: w ~ N(0, scale); row 0 block 1 all zero; row 1 block 0 one large value; row `tiny` all subnormal d.
std::vector<uint8_t> random_q8_rows(int rows, int K, uint64_t seed, float scale, int tiny) {
  const int nb = K / kBlock;
  std::vector<uint8_t> out((size_t)rows * nb * kBlockBytes);
#pragma omp parallel for num_threads(8) schedule(static)
  for (int r = 0; r < rows; ++r) {
    std::mt19937_64 g(seed * 1000003u + (uint64_t)r);
    std::normal_distribution<float> nd(0.0f, r == tiny ? 1e-4f : scale);
    float w[kBlock];
    for (int b = 0; b < nb; ++b) {
      for (float &v : w) v = nd(g);
      if (r == 0 && b == 1) std::fill(w, w + kBlock, 0.0f);
      if (r == 1 && b == 0) w[5] = 40 * scale;
      float amax = 0;
      for (float v : w) amax = std::max(amax, std::fabs(v));
      const uint16_t dh = float_to_half(amax / 127.0f);
      const float d = half_to_float(dh), id = d ? 1.0f / d : 0.0f;
      uint8_t *blk = &out[((size_t)r * nb + b) * kBlockBytes];
      std::memcpy(blk, &dh, 2);
      for (int i = 0; i < kBlock; ++i) blk[2 + i] = (uint8_t)(int8_t)std::clamp((int)std::nearbyint(w[i] * id), -127, 127);
    }
  }
  return out;
}

/// fp64 of x[row] . w(row n of the llama.cpp rows), w = d q (round_w: w = bf16(d q), the op's W).
double dot_q8(const uint16_t *x, const uint8_t *row, int K, bool round_w = false) {
  double s = 0;
  for (int b = 0; b < K / kBlock; ++b) {
    const uint8_t *blk = row + (size_t)b * kBlockBytes;
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    const double d = half_to_float(dh);
    if (d == 0) continue; // the all-zero block (and no 0 / 0 below)
    double t = 0;
    for (int i = 0; i < kBlock; ++i)
      t += (double)cpux::from_bf16(x[b * kBlock + i]) * (round_w ? cpux::round_to_bf16((float)(d * (int8_t)blk[2 + i])) / d : (int8_t)blk[2 + i]);
    s += d * t;
  }
  return s;
}

std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) v.push_back(t);
  return v;
}

} // namespace

int main(int argc, char **argv) {
  std::string package, shapes, ks, ns, lens = "1,64,65,256,1024", paths = "auto";
  int calls = 20, repeat = 3, glu_mode = 2;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--K") ks = argv[i + 1];
    else if (o == "--N") ns = argv[i + 1];
    else if (o == "--glu") glu_mode = std::atoi(argv[i + 1]);
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--path") paths = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--repeat") repeat = std::atoi(argv[i + 1]);
  }
  std::vector<Proj> projs;
  static std::vector<std::string> names;
  names.reserve(512);
  if (!ks.empty() || !ns.empty()) {
    for (const std::string &k : split(ks.empty() ? "1024" : ks))
      for (const std::string &n : split(ns.empty() ? "1024" : ns))
        for (int g = 0; g < 2; ++g) {
          if (glu_mode != 2 && glu_mode != g) continue;
          names.push_back(std::format("{}k{}n{}", g ? "glu_" : "", k, n));
          projs.push_back({names.back().c_str(), std::stoi(k), std::stoi(n), g != 0});
        }
  } else {
    for (const std::string &name : split(shapes.empty() ? "qkv,z,attn_qkv,out,glu,down" : shapes)) {
      const Proj *p = std::find_if(std::begin(kProjs), std::end(kProjs), [&](const Proj &q) { return name == q.name; });
      if (p == std::end(kProjs)) throw std::invalid_argument("no shape " + name);
      if (p->K > dqmm_q8w::X_K) {
        std::printf("%s: K %d above X_K %d of the config: skipped\n", p->name, p->K, (int)dqmm_q8w::X_K);
        continue;
      }
      projs.push_back(*p);
    }
  }
  using dqmm_q8w::Path;
  std::vector<Path> path_list;
  for (const std::string &p : split(paths == "all" ? "image,stream" : paths))
    path_list.push_back(p == "image" ? Path::kImage : p == "stream" ? Path::kStream : Path::kAuto);

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  struct Case {
    const Proj *p;
    int L, rows, tiny;
    dqmm_q8w::Plan plan;
    std::shared_ptr<std::vector<uint8_t>> src; // the llama.cpp rows (GLU: gate rows, then up rows)
    xrt::bo w, x, y;
    std::string key;
  };
  std::vector<Case> cases;
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  for (const Proj &pr : projs) {
    const int K = pr.K, N = pr.N, tiny = 2 * 64 + 7; // the subnormal row: in panel 2
    auto src = std::make_shared<std::vector<uint8_t>>(random_q8_rows(N, K, 17 + N + K, 0.03f, tiny));
    xrt::bo w = xrt::ext::bo{device, dqmm_q8w::weight_bytes(K, N)};
    const size_t row_bytes = (size_t)K / kBlock * kBlockBytes;
    if (pr.glu) // gate = rows 0 .. N / 2, up = rows N / 2 .. N
      dqmm_q8w::pack_glu_rows(K, w.map<uint8_t *>(), src->data(), src->data() + (size_t)(N / 2) * row_bytes, N / 2);
    else
      dqmm_q8w::pack_rows(K, w.map<uint8_t *>(), src->data(), N);
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const int y_cols = pr.glu ? N / 2 : N;
    for (const std::string &ls : split(lens))
      for (Path path : path_list) {
        const int L = std::stoi(ls);
        dqmm_q8w::Plan plan;
        try {
          plan = dqmm_q8w::plan(K, L, N, pr.glu, path);
        } catch (const std::invalid_argument &e) {
          std::printf("%s L %d: %s (skipped)\n", pr.name, L, e.what());
          continue;
        }
        const int rows = dqmm_q8w::linear_rows(K, L, N, pr.glu, path);
        Case c{&pr, L, rows, tiny, plan, src, w, xrt::ext::bo{device, (size_t)rows * K * 2}, xrt::ext::bo{device, (size_t)rows * y_cols * 2},
               std::format("{}_{}_{}", pr.name, L, plan.app)};
        uint16_t *x = c.x.map<uint16_t *>();
        cpux::normal_fill((size_t)rows * K, L + K, [x](size_t i, float v) { x[i] = cpux::to_bf16(v); });
        std::memset(c.y.map<char *>(), 0xff, c.y.size());
        for (xrt::bo *b : {&c.x, &c.y}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        const npu_utils::npu_app a = npu.create_app(std::make_unique<dqmm_q8w::linear_metadata>(K, L, N, pr.glu, bx, bw, by, path));
        npu_utils::npu_runlist &rl = npu.runlist(c.key);
        for (int i = 0; i <= calls; ++i) rl.add(a, {c.x, c.w, c.y});
        cases.push_back(std::move(c));
      }
  }
  if (cases.empty()) return 0;
  npu.build();

  int fails = 0, passes = 0;
  for (Case &c : cases) {
    const int K = c.p->K, NW = c.p->N, N = c.p->glu ? NW / 2 : NW;
    const size_t row_bytes = (size_t)K / kBlock * kBlockBytes;
    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 24 || t >= c.L - 8 || t % 61 == 0) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<double> want((size_t)R * N), want_dev(c.p->glu ? (size_t)R * N : 0);
#pragma omp parallel for num_threads(8) schedule(static)
    for (int i = 0; i < R; ++i) {
      const uint16_t *xr = c.x.map<uint16_t *>() + (size_t)rows[i] * K;
      for (int n = 0; n < N; ++n) {
        if (c.p->glu) {
          // the GLU of dqmm (design bf16, mm): g and u are the bf16 sums, h = bf16(bf16(silu(g)) u)
          // want: on fp64 W; want_dev: on the op's W (bf16(d q)), where g and u round to the same bf16 as on the NPU
          for (int dev = 0; dev < 2; ++dev) {
            const float g = cpux::round_to_bf16((float)dot_q8(xr, c.src->data() + (size_t)n * row_bytes, K, dev));
            const float u = cpux::round_to_bf16((float)dot_q8(xr, c.src->data() + (size_t)(N + n) * row_bytes, K, dev));
            (dev ? want_dev : want)[(size_t)i * N + n] = cpux::round_to_bf16(cpux::round_to_bf16(g / (1.0f + std::exp(-g))) * u);
          }
        } else {
          want[(size_t)i * N + n] = dot_q8(xr, c.src->data() + (size_t)n * row_bytes, K);
        }
      }
    }
    // the column of the subnormal-d row against w = bf16(d q) (its y is small: against fp64 W one sample can be off by the w rounding)
    const int tiny_col = c.p->glu ? -1 : c.tiny; // GLU: the subnormal row is a gate row, mixed into h
    std::vector<double> want_tiny(R);
    for (int i = 0; tiny_col >= 0 && i < R; ++i)
      want_tiny[i] = dot_q8(c.x.map<uint16_t *>() + (size_t)rows[i] * K, c.src->data() + (size_t)tiny_col * row_bytes, K, true);
    auto check = [&](xrt::bo &bo) {
      const uint16_t *y = bo.map<uint16_t *>();
      size_t bad = 0;
      for (int row = 0; row < c.L; ++row)
        for (int n = 0; n < N; ++n) bad += !std::isfinite(cpux::from_bf16(y[(size_t)row * N + n]));
      double num = 0, den = 0, tn = 0, td = 0, dn = 0, dd = 0;
      for (int i = 0; i < R; ++i)
        for (int n = 0; n < N; ++n) {
          const double got = cpux::from_bf16(y[(size_t)rows[i] * N + n]), w = want[(size_t)i * N + n];
          num += (got - w) * (got - w), den += w * w;
          if (c.p->glu) {
            const double v = want_dev[(size_t)i * N + n];
            dn += (got - v) * (got - v), dd += v * v;
          }
          if (n == tiny_col) tn += (got - want_tiny[i]) * (got - want_tiny[i]), td += want_tiny[i] * want_tiny[i];
        }
      // second: the subnormal-d column (plain) or all of h against the op's W (GLU)
      return std::tuple{std::sqrt(num / den), c.p->glu ? std::sqrt(dn / dd) : std::sqrt(tn / td), bad};
    };
    npu_utils::npu_runlist &many = npu.runlist(c.key);
    many.run_ms(); // cold, untimed
    std::vector<double> times;
    bool ok = true;
    double rel = 0, rel_tiny = 0;
    size_t bad = 0;
    for (int rep = 0; rep < std::max(1, repeat); ++rep) {
      std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
      c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      times.push_back(many.run_ms() * 1000 / many.size());
      c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::tie(rel, rel_tiny, bad) = check(c.y);
      // GLU: g and u round to bf16 before silu (as design bf16 and mm), so against fp64 W the error is about 4.5e-3: kMaxRelGlu
      ok = ok && !bad && rel <= (c.p->glu ? kMaxRelGlu : kMaxRel) && rel_tiny <= kMaxRel;
    }
    fails += !ok, passes += ok;
    std::sort(times.begin(), times.end());
    const double us = times[times.size() / 2];
    std::printf("%-9s %-10s N %5d K %4d L %5d (rows %5d)  rel L2 %.2e (%s %.2e) nonfinite %zu  %s  %8.1f us/call (min %.1f, "
                "model %.1f)  %5.1f TFLOP/s\n",
                c.p->name, c.plan.app, NW, K, c.L, c.rows, rel, c.p->glu ? "vs bf16(d q) W" : "subnormal-d column", rel_tiny, bad, ok ? "PASS" : "FAIL", us, times.front(), c.plan.cost_us,
                2.0 * c.L * NW * K / us / 1e6);
    std::fflush(stdout);
  }
  std::printf("dqmm_q8w: %d PASS, %d FAIL\n", passes, fails);
  return fails ? 1 : 0;
}
