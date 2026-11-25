//===- test_dqmm_mxint8.cpp - dqmm_mxint8 on the NPU against the CPU MXINT8 reference -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per case (K, L, N, GLU): 1 cold call + --calls reruns (y poisoned before the timed runs), warm median of 3 runlist runs.
// Bit-exact check (plain y): the reference converts each Q4_K chunk as the core does (a = bf16(S s), c = bf16(M m),
// w = fp32((128 + q) a + fp32(c - 128 a)), HW quantize per 32 k), then mxint8_ref::mx_matmul over the whole K in k order
// (the core keeps one fp32 sum over all chunks), y = bf16 RNE. GLU: h from the bit-exact g, u with the CPU silu (tolerance
// as dqmm: the core sigmoid is an approximation). Quality: y against the bf16 op's reference (bf16 x, Q4_K -> bf16 W).
// Then one mixed runlist of all cases: its y must equal the single runs. All references are made before any NPU run.
//
//   test_dqmm_mxint8.exe --package DIR [--calls 20] [--set mx|img] [--cases K:L:N:glu,...]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_mxint8_seq.hpp"
#include "mxint8_ref.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>

namespace {

void random_chunks(uint8_t *w, size_t bytes, uint64_t seed, float scale) {
  for (size_t i = 0; i < bytes / q4kc::kChunkBytes; ++i) {
    uint8_t *ch = w + i * q4kc::kChunkBytes;
    uint64_t s = seed ^ (i * 0x9E3779B97F4A7C15ull) ^ 0xD1B54A32D192ED03ull;
    for (int b = 0; b < q4kc::kChunkBytes; b += 8) {
      s ^= s << 13, s ^= s >> 7, s ^= s << 17;
      std::memcpy(ch + b, &s, 8);
    }
    for (int b = 0; b < q4kc::kSOff; ++b) ch[b] &= 63;
    uint16_t *S = (uint16_t *)(ch + q4kc::kSOff), *M = (uint16_t *)(ch + q4kc::kMOff);
    for (int n = 0; n < 64; ++n) {
      S[n] = q4kc::float_to_bf16(scale * 0.0004f * (1 + (S[n] & 15)));
      M[n] = q4kc::float_to_bf16(-scale * 0.002f * (1 + (M[n] & 15)));
    }
  }
}

/// The core's convert of all chunks: W [N][K] -> Bm [N][K], Be [N][K / 32].
void convert_w(const uint8_t *w, int N, int K, std::vector<int8_t> &Bm, std::vector<uint8_t> &Be) {
  const int kcs = K / q4kc::kK;
  Bm.assign((size_t)N * K, 0), Be.assign((size_t)N * K / 32, 0);
#pragma omp parallel for
  for (int p = 0; p < N / 64; ++p)
    for (int kc = 0; kc < kcs; ++kc) {
      const uint8_t *ch = w + ((size_t)p * kcs + kc) * q4kc::kChunkBytes;
      const uint16_t *S = (const uint16_t *)(ch + q4kc::kSOff), *Mn = (const uint16_t *)(ch + q4kc::kMOff);
      for (int n = 0; n < 64; ++n)
        for (int j = 0; j < q4kc::kGroups; ++j) {
          const float a = cpux::round_to_bf16(q4kc::bf16_to_float(S[n]) * (float)ch[q4kc::meta_at(n, j)]);
          const float c = cpux::round_to_bf16(q4kc::bf16_to_float(Mn[n]) * (float)ch[q4kc::meta_at(n, 8 + j)]);
          const float c2 = (float)((double)c - 128.0 * (double)a);
          float v[32];
          for (int i = 0; i < 32; ++i) {
            int sh;
            const int q = (ch[q4kc::q_at(n, 32 * j + i, &sh)] >> sh) & 15;
            v[i] = (float)((double)(128 + q) * (double)a + (double)c2);
          }
          const size_t row = (size_t)p * 64 + n, k0 = (size_t)kc * 256 + 32 * j;
          mxint8_ref::quantize(v, 32, &Bm[row * K + k0], &Be[row * (K / 32) + k0 / 32]);
        }
    }
}

constexpr double kMaxRel = 1e-3, kMinCos = 0.99999; // GLU against the CPU silu (as dqmm)
float silu(float g) { return g / (1.0f + std::exp(-g)); }

struct Case {
  int K, L, N;
  bool glu;
  int rows;
  std::string key;
  xrt::bo w, x, y;
  std::vector<int> check;     // the rows that are checked
  std::vector<float> ref;      // MX reference fp32 [check][N]
  std::vector<uint16_t> bref;  // bf16 op reference [check][N]
  uint64_t h = 0;
};

uint64_t hash_rows(xrt::bo &bo, size_t halves) {
  uint64_t h = 1469598103934665603ull;
  const uint16_t *p = bo.map<uint16_t *>();
  for (size_t i = 0; i < halves; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20;
  std::string set = "mx";
  std::string cases_arg; // --cases K:L:N:glu,... (overrides --set)
  std::string prog = "mx"; // --prog mx | mxs: the program dqmm_mx or dqmm_mxs
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--set") set = argv[i + 1];
    else if (o == "--cases") cases_arg = argv[i + 1];
    else if (o == "--prog") prog = argv[i + 1];
  }
  if (!std::filesystem::exists(package + "/dqmm_mxint8/dqmm_mx")) {
    std::printf("skipped: no program dqmm_mx in the package\n");
    return 0;
  }
  struct Spec {
    int K, L, N;
    bool glu;
  };
  // --set img: the cases of dqmm/host/test_dqmm_img.cpp, for a like-for-like mixed runlist against bf16 dqmm.
  const std::vector<Spec> img = {{2048, 100, 2048, false}, {2048, 128, 2048, false}, {2048, 192, 2048, false},
                                 {2048, 64, 2048, false},  {2048, 33, 2048, false},  {512, 100, 2048, false},
                                 {512, 128, 2048, false},  {512, 64, 2048, false},   {4096, 100, 2048, false},
                                 {4096, 64, 2048, false},  {1536, 100, 2048, false}, {1024, 33, 2048, false},
                                 {2048, 1, 1024, true},    {2048, 33, 1024, true},   {2048, 64, 1024, true},
                                 {2048, 64, 2304, true},   {2048, 100, 1024, false}};
  const std::vector<Spec> mx = {{2048, 128, 2048, false}, {2048, 100, 2048, false}, {2048, 64, 2048, false}, {2048, 33, 2048, false},
                        {2048, 1, 512, false},    {512, 128, 2048, false},  {512, 64, 2048, false},  {4096, 100, 2048, false},
                        {4096, 64, 2048, false},  {1536, 192, 2048, false}, {2048, 256, 2048, false}, {2048, 64, 1024, true},
                        {2048, 1, 1024, true},    {2048, 200, 2304, true}};
  std::vector<Spec> given;
  for (size_t at = 0; at < cases_arg.size();) {
    size_t end = cases_arg.find(',', at);
    if (end == std::string::npos) end = cases_arg.size();
    Spec sp{};
    int g = 0;
    std::sscanf(cases_arg.substr(at, end - at).c_str(), "%d:%d:%d:%d", &sp.K, &sp.L, &sp.N, &g);
    sp.glu = g != 0;
    given.push_back(sp);
    at = end + 1;
  }
  const std::vector<Spec> &specs = !given.empty() ? given : set == "img" ? img : mx;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  std::vector<Case> cases;
  std::map<std::pair<int, int>, xrt::bo> weights;
  std::map<std::pair<int, int>, std::pair<std::vector<int8_t>, std::vector<uint8_t>>> wmx;
  for (const Spec &sp : specs) {
    if (sp.K > (prog == "mxs" ? dqmm_mxs::X_K : dqmm_mx::X_K)) continue;
    Case c;
    c.K = sp.K, c.L = sp.L, c.N = sp.N, c.glu = sp.glu;
    c.rows = prog == "mxs" ? dqmm_mxs::linear_rows(sp.K, sp.L, sp.glu) : dqmm_mx::linear_rows(sp.K, sp.L, sp.glu);
    c.key = std::format("{}K{}_L{}_N{}", sp.glu ? "glu_" : "", sp.K, sp.L, sp.N);
    if (!weights.count({sp.K, sp.N})) {
      const size_t wb = q4kc::chunk_bytes(sp.N, sp.K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 17 + sp.N + sp.K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{sp.K, sp.N}] = w;
      convert_w(w.map<uint8_t *>(), sp.N, sp.K, wmx[{sp.K, sp.N}].first, wmx[{sp.K, sp.N}].second);
    }
    c.w = weights[{sp.K, sp.N}];
    const int K = sp.K, KB = K / 32, y_cols = sp.glu ? sp.N / 2 : sp.N;
    std::vector<float> xf((size_t)c.rows * K);
    cpux::normal_fill(xf.size(), sp.L + sp.K, [&](size_t i, float v) { xf[i] = v; });
    std::vector<int8_t> Am(xf.size());
    std::vector<uint8_t> Ae(xf.size() / 32);
    mxint8_ref::quantize(xf.data(), xf.size(), Am.data(), Ae.data());
    c.x = xrt::ext::bo{device, (size_t)c.rows * KB * 33};
    mxint8_ref::pack33(Am.data(), Ae.data(), xf.size(), c.x.map<uint8_t *>());
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.y = xrt::ext::bo{device, (size_t)c.rows * y_cols * 2};
    for (int t = 0; t < sp.L; ++t)
      if (t < 24 || t >= sp.L - 8) c.check.push_back(t);
    const int R = (int)c.check.size(), N = sp.N;
    const auto &[Bm, Be] = wmx[{sp.K, sp.N}];
    c.ref.resize((size_t)R * N);
#pragma omp parallel for
    for (int i = 0; i < R; ++i) {
      const size_t r = c.check[i];
      mxint8_ref::mx_matmul(&Am[r * K], &Ae[r * KB], Bm.data(), Be.data(), 1, N, K, &c.ref[(size_t)i * N]);
    }
    std::vector<uint16_t> xs((size_t)R * K);
    for (int i = 0; i < R; ++i)
      for (int k = 0; k < K; ++k) xs[(size_t)i * K + k] = cpux::to_bf16(xf[(size_t)c.check[i] * K + k]);
    c.bref.resize((size_t)R * N);
    cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, xs.data(), R, c.bref.data());
    cases.push_back(std::move(c));
  }
  std::vector<npu_utils::npu_app> mixed_apps;
  for (Case &c : cases) {
    std::unique_ptr<npu_utils::npu_metadata> a;
    if (prog == "mxs") a = std::make_unique<dqmm_mxs::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by);
    else a = std::make_unique<dqmm_mx::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by);
    a->rerun = true;
    const npu_utils::npu_app ia = npu.create_app(std::move(a));
    for (int i = 0; i <= calls; ++i) npu.runlist("one_" + c.key).add(ia, {c.x, c.w, c.y});
    std::unique_ptr<npu_utils::npu_metadata> m;
    if (prog == "mxs") m = std::make_unique<dqmm_mxs::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by);
    else m = std::make_unique<dqmm_mx::linear_metadata>(c.K, c.L, c.N, c.glu, bx, bw, by);
    m->rerun = true;
    mixed_apps.push_back(npu.create_app(std::move(m)));
  }
  for (int round = 0; round < 3; ++round)
    for (size_t i = 0; i < cases.size(); ++i) npu.runlist("mixed").add(mixed_apps[i], {cases[i].x, cases[i].w, cases[i].y});
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  for (Case &c : cases) {
    const int N = c.N, y_cols = c.glu ? N / 2 : N, R = (int)c.check.size();
    npu_utils::npu_runlist &one = npu.runlist("one_" + c.key);
    one.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> t;
    const char *re = std::getenv("DQMM_ROUNDS"); // test only: more timed runlist runs, all times printed
    const int rounds = re && *re ? std::max(3, std::atoi(re)) : 3;
    for (int round = 0; round < rounds; ++round) t.push_back(one.run_ms() * 1000 / one.size());
    if (rounds > 3) {
      std::vector<double> ts = t;
      std::sort(ts.begin(), ts.end());
      std::printf("times:");
      for (double v : ts) std::printf(" %.0f", v);
      std::printf("\n");
    }
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *y = c.y.map<uint16_t *>();
    size_t diff = 0, bad = 0;
    double max_abs = 0, num = 0, den = 0, dot = 0, nn = 0, qn = 0, qd = 0, qdot = 0, qg = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < y_cols; ++n) {
        const float got = cpux::from_bf16(y[(size_t)c.check[i] * y_cols + n]);
        bad += !std::isfinite(got);
        double want, bwant;
        if (c.glu) {
          const size_t g = (size_t)i * N + 64 * (n / 32) + n % 32, u = g + 32;
          want = cpux::round_to_bf16(cpux::round_to_bf16(silu(cpux::round_to_bf16(c.ref[g]))) * cpux::round_to_bf16(c.ref[u]));
          bwant = cpux::round_to_bf16(cpux::round_to_bf16(silu(cpux::from_bf16(c.bref[g]))) * cpux::from_bf16(c.bref[u]));
          num += (got - want) * (got - want), den += want * want, dot += got * want, nn += (double)got * got;
        } else {
          want = cpux::round_to_bf16(c.ref[(size_t)i * N + n]);
          bwant = cpux::from_bf16(c.bref[(size_t)i * N + n]);
          diff += cpux::to_bf16((float)want) != y[(size_t)c.check[i] * y_cols + n];
          max_abs = std::max(max_abs, std::fabs(got - want));
        }
        qn += (got - bwant) * (got - bwant), qd += bwant * bwant, qdot += got * bwant, qg += (double)got * got;
      }
    const double qrel = std::sqrt(qn / qd), qcos = qdot / std::sqrt(qg * qd);
    bool ok;
    if (c.glu) {
      const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
      ok = !bad && rel <= kMaxRel && cosine >= kMinCos;
      std::printf("%-22s rows %3d  GLU vs MX ref: rel L2 %.2e cos %.7f %s", c.key.c_str(), c.rows, rel, cosine, ok ? "PASS" : "FAIL");
    } else {
      ok = !bad && !diff;
      std::printf("%-22s rows %3d  bit-exact: %zu of %d differ, max abs %.3g %s", c.key.c_str(), c.rows, diff, R * y_cols, max_abs,
                  ok ? "PASS" : "FAIL");
    }
    std::printf("  | vs bf16 op: rel L2 %.2e cos %.6f | %7.1f us\n", qrel, qcos, med(t));
    std::fflush(stdout);
    c.h = hash_rows(c.y, (size_t)c.L * y_cols);
    fails += !ok;
  }
  npu_utils::npu_runlist &mixed = npu.runlist("mixed");
  for (Case &c : cases) {
    std::memset(c.y.map<char *>(), 0xff, c.y.size());
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  const double us_mixed = mixed.run_ms() * 1000 / mixed.size();
  int mixed_bad = 0;
  for (Case &c : cases) {
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const bool same = hash_rows(c.y, (size_t)c.L * (c.glu ? c.N / 2 : c.N)) == c.h;
    mixed_bad += !same;
    if (!same) std::printf("mixed %s: y DIFFERENT from the single runs\n", c.key.c_str());
  }
  fails += mixed_bad;
  std::printf("mixed runlist (%zu calls): %.1f us/call, %d of %zu y differ  %s\n", mixed.size(), us_mixed, mixed_bad, cases.size(),
              mixed_bad ? "FAIL" : "PASS");
  std::printf("dqmm_mxint8: %zu cases, %d FAIL\n", cases.size(), fails);
  return fails ? 1 : 0;
}
