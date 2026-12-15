//===- test_dqmm_img.cpp - the run-time image dqmm: M tiles, K and GLU of the call ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The program dqmm is the run-time image: built for K = X_K and X_ROWS rows of x (config: 4096 and 128 = 4 M tiles). A call sets K, the M tiles (1, 2, 4) and GLU (the RTP
// word, the mem tile x BD words, the next-BD words of the y chain; GLU: the shim y BD). Per case (K, L, N, GLU): 1 cold call
// + --calls reruns of the image (y poisoned before the timed runs) against the CPU reference (rel L2 and cosine as the other tests).
// Then one mixed runlist of all cases: K, M tiles, GLU, L and N change at every call, 3 rounds; its y must equal the single runs.
// The version that also ran each case on the program the image replaced (y bit-equal in all 17 cases, 2026-11-13) is
// deprecated/dqmm/before_stage_c/host/test_dqmm_img.cpp (removed in 01b1d046a, git history).
//
//   test_dqmm_img.exe --package DIR [--calls 20]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>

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

constexpr double kMaxRel = 1e-3, kMinCos = 0.99999; // against the CPU (user, 2026-11-09)
float silu(float g) { return g / (1.0f + std::exp(-g)); }

struct Case {
  int K, L, N;
  bool glu;
  int mt; // M tiles of the image call
  std::string key;
  xrt::bo w, x, y;
  dqmm::Shape img;
  uint64_t h = 0;
};

uint64_t hash_rows(xrt::bo &bo, size_t words) {
  uint64_t h = 1469598103934665603ull;
  const uint16_t *p = bo.map<uint16_t *>();
  for (size_t i = 0; i < words; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
  }
  if (!std::filesystem::exists(package + "/dqmm/dqmm")) {
    std::printf("skipped: no program dqmm in the package\n");
    return 0;
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  // (K, L, N, glu): the 4 M tile cases at L 65 to 192 (192: a 128-row block and a 64-row one that reads its rows twice), the 2 M tile cases,
  // other K, GLU at L <= 64 with N 1024 (the shared gate | up) and 2304 (9 rounds: a column with 3 items and two with 3)
  struct Spec {
    int K, L, N;
    bool glu;
  };
  const Spec specs[] = {{2048, 100, 2048, false}, {2048, 128, 2048, false}, {2048, 192, 2048, false}, {2048, 64, 2048, false},
                        {2048, 33, 2048, false},  {512, 100, 2048, false},  {512, 128, 2048, false},  {512, 64, 2048, false},
                        {4096, 100, 2048, false}, {4096, 64, 2048, false},  {1536, 100, 2048, false}, {1024, 33, 2048, false},
                        {2048, 1, 1024, true},    {2048, 33, 1024, true},   {2048, 64, 1024, true},   {2048, 64, 2304, true},
                        {2048, 100, 1024, false}};
  // A K above X_K of the config is not run. If no case has K = X_K, one more case runs it (a config with a larger X_K: the whole image).
  std::vector<Spec> run;
  for (const Spec &sp : specs)
    if (sp.K <= dqmm::kRtMax) run.push_back(sp);
  if (std::none_of(run.begin(), run.end(), [](const Spec &sp) { return sp.K == dqmm::kRtMax; })) run.push_back({dqmm::kRtMax, 64, 2048, false});
  std::vector<Case> cases;
  std::map<std::pair<int, int>, xrt::bo> weights; // by (K, N)
  for (const Spec &sp : run) {
    Case c;
    c.K = sp.K, c.L = sp.L, c.N = sp.N, c.glu = sp.glu;
    c.key = std::format("{}K{}_L{}_N{}", sp.glu ? "glu_" : "", sp.K, sp.L, sp.N);
    const int Lp = dqmm::padded_rows(sp.L);
    c.mt = dqmm::img_tiles(sp.glu ? 2 : (Lp > 64 ? 4 : 2)); // X_ROWS 64: 2 M tiles at most
    c.img = dqmm::img_shape(sp.K, c.mt, sp.glu);
    if (!weights.count({sp.K, sp.N})) {
      const size_t wb = q4kc::chunk_bytes(sp.N, sp.K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 17 + sp.N + sp.K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{sp.K, sp.N}] = w;
    }
    c.w = weights[{sp.K, sp.N}];
    const int y_cols = sp.glu ? sp.N / 2 : sp.N;
    c.x = xrt::ext::bo{device, (size_t)Lp * sp.K * 2};
    c.y = xrt::ext::bo{device, (size_t)Lp * y_cols * 2};
    uint16_t *x = c.x.map<uint16_t *>();
    cpux::normal_fill((size_t)Lp * sp.K, sp.L + sp.K, [x](size_t i, float v) { x[i] = cpux::to_bf16(v); });
    c.x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    cases.push_back(std::move(c));
  }
  std::vector<npu_utils::npu_app> mixed_apps;
  for (Case &c : cases) {
    auto a = std::make_unique<dqmm::metadata>(c.img, c.L, c.N, bx, bw, by);
    a->rerun = true;
    const npu_utils::npu_app ia = npu.create_app(std::move(a));
    for (int i = 0; i <= calls; ++i) npu.runlist("img_" + c.key).add(ia, {c.x, c.w, c.y});
    auto m = std::make_unique<dqmm::metadata>(c.img, c.L, c.N, bx, bw, by);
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
    const int K = c.K, L = c.L, N = c.N, NW = c.N, y_cols = c.glu ? N / 2 : N;
    std::vector<int> rows;
    for (int t = 0; t < L; ++t)
      if (t < 24 || t >= L - 8) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * NW);
    for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], c.x.map<uint16_t *>() + (size_t)rows[i] * K, K * 2);
    cpux::q4_matmul(c.w.map<uint8_t *>(), NW, K, xs.data(), R, ref.data());
    npu_utils::npu_runlist &img = npu.runlist("img_" + c.key);
    img.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> t_img;
    for (int round = 0; round < 3; ++round) t_img.push_back(img.run_ms() * 1000 / img.size());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *y = c.y.map<uint16_t *>();
    double num = 0, den = 0, dot = 0, nn = 0;
    size_t bad = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < y_cols; ++n) {
        double w;
        if (c.glu) {
          const float g = cpux::from_bf16(ref[(size_t)i * NW + 64 * (n / 32) + n % 32]);
          const float u = cpux::from_bf16(ref[(size_t)i * NW + 64 * (n / 32) + 32 + n % 32]);
          w = cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * u);
        } else {
          w = cpux::from_bf16(ref[(size_t)i * NW + n]);
        }
        const double got = cpux::from_bf16(y[(size_t)rows[i] * y_cols + n]);
        num += (got - w) * (got - w), den += w * w, dot += got * w, nn += got * got;
        bad += !std::isfinite(got);
      }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
    const bool ok = !bad && rel <= kMaxRel && cosine >= kMinCos;
    c.h = hash_rows(c.y, (size_t)L * y_cols);
    fails += !ok;
    std::printf("%-22s %d M tiles  rel L2 %.2e cos %.7f %s  %7.1f us\n", c.key.c_str(), c.mt, rel, cosine, ok ? "PASS" : "FAIL",
                med(t_img));
    std::fflush(stdout);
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
  std::printf("mixed runlist (%zu calls: K, M tiles, GLU, L and N change at each call): %.1f us/call, %d of %zu y differ  %s\n",
              mixed.size(), us_mixed, mixed_bad, cases.size(), mixed_bad ? "FAIL" : "PASS");
  std::printf("dqmm image: %zu cases, %d FAIL\n", cases.size(), fails);
  return fails ? 1 : 0;
}
