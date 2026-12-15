//===- test_dqmm_k.cpp - the image dqmm_k (streamed K): any K, L, N and GLU of the call ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per case (K, L, N, GLU): 1 cold call + --calls reruns of dqmm_k (y poisoned before the timed runs) against the CPU reference (rel L2,
// cosine, and the count of bf16 values that differ). At K <= X_K the same case also runs on the resident image dqmm: y must be bit-equal.
// Then one mixed runlist of the small cases (K, M tiles, GLU, L and N change at each call): y must equal the single runs.
// Then the A/B timing: dqmm_k against what plan() picks among the resident images (dqmm, dqmm_s). --ab 1: K 2048 and 4096, L 1..4096;
// --ab 2: the projection shapes of the engine at L 1..128 (checks the rule kKSmallRows of plan()).
//
//   test_dqmm_k.exe --package DIR [--calls 20] [--ab 0|1|2] [--only <spec index>]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "q4nx/aie4/q4k_chunk.hpp"

#include <algorithm>
#include <array>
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

struct Spec {
  int K, L, N;
  bool glu;
};

uint64_t hash_rows(xrt::bo &bo, size_t words) {
  uint64_t h = 1469598103934665603ull;
  const uint16_t *p = bo.map<uint16_t *>();
  for (size_t i = 0; i < words; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

} // namespace

int main(int argc, char **argv) {
  std::string package;
  int calls = 20, ab = 1, only = -1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--ab") ab = std::atoi(argv[i + 1]);
    else if (o == "--only") only = std::atoi(argv[i + 1]);
  }
  if (!std::filesystem::exists(package + "/dqmm/dqmm_k")) {
    std::printf("skipped: no program dqmm_k in the package\n");
    return 0;
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  const Bind bx{0, 0}, bw{1, 0}, by{2, 0};
  // K 2048 .. 16384, N 256 .. 4096 (320, 576: not a multiple of the round), L 1 .. 4096, GLU on and off; K with odd chunks (2304: parts of
  // 3 chunks, 1280: of 1 chunk) and the smallest K (512)
  const Spec specs[] = {
      {2048, 1, 256, false},     {2048, 64, 2048, false},  {2048, 300, 1024, true},  {2048, 1024, 4096, false},
      {4096, 1, 4096, false},    {4096, 64, 1024, true},   {4096, 300, 2048, false}, {4096, 4096, 512, false},
      {8192, 1, 2048, true},     {8192, 64, 4096, false},  {8192, 300, 320, false},  {8192, 1024, 1024, true},
      {12288, 1, 1024, false},   {12288, 64, 2048, true},  {12288, 300, 4096, false}, {12288, 4096, 256, true},
      {16384, 1, 4096, false},   {16384, 64, 576, false},  {16384, 300, 2048, true}, {16384, 1024, 2048, false},
      {16384, 4096, 1024, false}, {2304, 100, 1024, false}, {1280, 33, 768, true},    {512, 128, 256, false},
      {6144, 4096, 4352, true}};
  std::map<std::pair<int, int>, xrt::bo> weights; // by (K, N)
  auto weight = [&](int K, int N) {
    if (!weights.count({K, N})) {
      const size_t wb = q4kc::chunk_bytes(N, K);
      xrt::bo w = xrt::ext::bo{device, wb};
      random_chunks(w.map<uint8_t *>(), wb, 17 + N + K, 0.25f);
      w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      weights[{K, N}] = w;
    }
    return weights[{K, N}];
  };
  auto make_x = [&](int K, int rows, int seed) {
    xrt::bo x = xrt::ext::bo{device, (size_t)rows * K * 2};
    uint16_t *p = x.map<uint16_t *>();
    cpux::normal_fill((size_t)rows * K, seed, [p](size_t i, float v) { p[i] = cpux::to_bf16(v); });
    x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    return x;
  };

  struct Case {
    Spec sp;
    std::string key;
    xrt::bo w, x, y, y_img;
    bool img = false; // the resident image dqmm runs the same case (K <= X_K, N a multiple of 512)
    uint64_t h = 0;
  };
  std::vector<Case> cases;
  std::vector<npu_utils::npu_app> mixed_apps;
  std::vector<size_t> mixed_cases;
  for (const Spec &sp : specs) {
    if (only >= 0 && &sp != &specs[only]) continue;
    Case c;
    c.sp = sp;
    c.key = std::format("{}K{}_L{}_N{}", sp.glu ? "glu_" : "", sp.K, sp.L, sp.N);
    c.img = sp.K <= dqmm::kRtMax && sp.K % dqmm::K_PAD == 0 && sp.N % 512 == 0;
    const int rows = std::max(dqmm::k_rows(sp.L), dqmm::padded_rows(sp.L)), y_cols = sp.glu ? sp.N / 2 : sp.N;
    c.w = weight(sp.K, sp.N);
    c.x = make_x(sp.K, rows, sp.L + sp.K);
    c.y = xrt::ext::bo{device, (size_t)rows * y_cols * 2};
    const npu_utils::npu_app a = npu.create_app(std::make_unique<dqmm::k_metadata>(sp.K, sp.L, sp.N, bx, bw, by, sp.glu));
    for (int i = 0; i <= calls; ++i) npu.runlist("k_" + c.key).add(a, {c.x, c.w, c.y});
    if (c.img) {
      c.y_img = xrt::ext::bo{device, (size_t)rows * y_cols * 2};
      const int t = sp.glu ? dqmm::img_tiles(2) : dqmm::img_tiles(dqmm::k_tiles(sp.L));
      auto m = std::make_unique<dqmm::metadata>(dqmm::img_shape(sp.K, t, sp.glu), sp.L, sp.N, bx, bw, by);
      m->rerun = true;
      npu.runlist("img_" + c.key).add(npu.create_app(std::move(m)), {c.x, c.w, c.y_img});
    }
    if ((int64_t)sp.L * sp.K * sp.N <= (int64_t)300 * 8192 * 1024) {
      mixed_apps.push_back(npu.create_app(std::make_unique<dqmm::k_metadata>(sp.K, sp.L, sp.N, bx, bw, by, sp.glu)));
      mixed_cases.push_back(cases.size());
    }
    cases.push_back(std::move(c));
  }
  for (int round = 0; round < 3; ++round)
    for (size_t i = 0; i < mixed_apps.size(); ++i) {
      Case &c = cases[mixed_cases[i]];
      npu.runlist("mixed").add(mixed_apps[i], {c.x, c.w, c.y});
    }

  // A/B: K 2048 and 4096, dqmm_k against plan() (the resident images)
  struct Ab {
    int K, L, N;
    xrt::bo x, y;
  };
  std::vector<Ab> abs;
  // --ab 1: K 2048 and 4096, N 1024 and 4096, L 1..4096; --ab 2: the projection shapes of the engine at small L (the plan() rule kKSmallRows)
  std::vector<std::array<int, 3>> grid;
  if (ab == 1)
    for (int K : {2048, 4096})
      for (int N : {1024, 4096})
        for (int L : {1, 64, 300, 1024, 4096}) grid.push_back({K, L, N});
  if (ab == 2)
    for (auto [K, N] : {std::pair{2048, 512}, {2048, 1024}, {2048, 2048}, {512, 2048}, {4096, 2048}, {2048, 4096}, {2048, 8192}})
      for (int L : {1, 8, 32, 64, 100, 128}) grid.push_back({K, L, N});
  for (auto [K, L, N] : grid) {
    if (K > dqmm::kRtMax) continue;
    const dqmm::Plan pr = dqmm::plan(K, L, N, false, true);
    const int rows = std::max(dqmm::k_rows(L), pr.stream ? dqmm::stream_padded_rows(K, L, N, false) : dqmm::padded_rows(L));
    Ab a{K, L, N, make_x(K, rows, L * 7 + K), xrt::ext::bo{device, (size_t)rows * N * 2}};
    const xrt::bo w = weight(K, N);
    const npu_utils::npu_app ak = npu.create_app(std::make_unique<dqmm::k_metadata>(K, L, N, bx, bw, by));
    const npu_utils::npu_app ar = npu.create_app(std::make_unique<dqmm::linear_metadata>(K, L, N, false, bx, bw, by, true));
    const std::string key = std::format("K{}_L{}_N{}", K, L, N);
    for (int i = 0; i <= calls; ++i) npu.runlist("abk_" + key).add(ak, {a.x, w, a.y});
    for (int i = 0; i <= calls; ++i) npu.runlist("abr_" + key).add(ar, {a.x, w, a.y});
    abs.push_back(std::move(a));
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const int K = c.sp.K, L = c.sp.L, N = c.sp.N, y_cols = c.sp.glu ? N / 2 : N;
    std::vector<int> rows;
    for (int t = 0; t < L; ++t)
      if (t < 24 || t >= L - 8) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * N);
    for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], c.x.map<uint16_t *>() + (size_t)rows[i] * K, K * 2);
    cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, xs.data(), R, ref.data());
    npu_utils::npu_runlist &rl = npu.runlist("k_" + c.key);
    rl.run_ms(); // cold, untimed
    std::memset(c.y.map<char *>(), 0xff, c.y.size()); // a timed run that writes nothing fails
    c.y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> t;
    for (int round = 0; round < 3; ++round) t.push_back(rl.run_ms() * 1000 / rl.size());
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *y = c.y.map<uint16_t *>();
    double num = 0, den = 0, dot = 0, nn = 0;
    size_t bad = 0, diff = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < y_cols; ++n) {
        uint16_t want;
        if (c.sp.glu) {
          const float g = cpux::from_bf16(ref[(size_t)i * N + 64 * (n / 32) + n % 32]);
          const float u = cpux::from_bf16(ref[(size_t)i * N + 64 * (n / 32) + 32 + n % 32]);
          want = cpux::to_bf16(cpux::round_to_bf16(cpux::round_to_bf16(silu(g)) * u));
        } else {
          want = ref[(size_t)i * N + n];
        }
        const uint16_t gb = y[(size_t)rows[i] * y_cols + n];
        const double w = cpux::from_bf16(want), got = cpux::from_bf16(gb);
        num += (got - w) * (got - w), den += w * w, dot += got * w, nn += got * got;
        bad += !std::isfinite(got);
        diff += gb != want;
      }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(nn * den);
    bool ok = !bad && rel <= kMaxRel && cosine >= kMinCos;
    c.h = hash_rows(c.y, (size_t)L * y_cols);
    std::string same = "-";
    if (c.img) {
      npu_utils::npu_runlist &im = npu.runlist("img_" + c.key);
      std::memset(c.y_img.map<char *>(), 0xff, c.y_img.size());
      c.y_img.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      im.run_ms();
      c.y_img.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      const bool eq = hash_rows(c.y_img, (size_t)L * y_cols) == c.h;
      same = eq ? "bit-equal" : "DIFFERENT";
      ok = ok && eq;
    }
    fails += !ok;
    std::printf("%-24s %d M tiles  rel L2 %.2e cos %.7f  %zu of %zu bf16 differ from the CPU  dqmm: %-9s %s  %9.1f us\n", c.key.c_str(),
                dqmm::k_tiles(L), rel, cosine, diff, (size_t)R * y_cols, same.c_str(), ok ? "PASS" : "FAIL", med(t));
    std::fflush(stdout);
  }
  npu_utils::npu_runlist &mixed = npu.runlist("mixed");
  for (size_t i : mixed_cases) {
    std::memset(cases[i].y.map<char *>(), 0xff, cases[i].y.size());
    cases[i].y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  const double us_mixed = mixed.run_ms() * 1000 / mixed.size();
  int mixed_bad = 0;
  for (size_t i : mixed_cases) {
    Case &c = cases[i];
    c.y.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const bool same = hash_rows(c.y, (size_t)c.sp.L * (c.sp.glu ? c.sp.N / 2 : c.sp.N)) == c.h;
    mixed_bad += !same;
    if (!same) std::printf("mixed %s: y DIFFERENT from the single runs\n", c.key.c_str());
  }
  fails += mixed_bad;
  std::printf("mixed runlist (%zu calls): %.1f us/call, %d of %zu y differ  %s\n", mixed.size(), us_mixed, mixed_bad, mixed_cases.size(),
              mixed_bad ? "FAIL" : "PASS");

  if (!abs.empty()) std::printf("A/B (us, median of 3 runlists of 1 + %d calls): K L N | dqmm_k | plan() program | k / plan\n", calls);
  for (Ab &a : abs) {
    const std::string key = std::format("K{}_L{}_N{}", a.K, a.L, a.N);
    auto time = [&](const std::string &name) {
      npu_utils::npu_runlist &rl = npu.runlist(name);
      rl.run_ms();
      std::vector<double> t;
      for (int round = 0; round < 3; ++round) t.push_back(rl.run_ms() * 1000 / rl.size());
      return med(t);
    };
    const double tk = time("abk_" + key), tr = time("abr_" + key);
    const dqmm::Plan p = dqmm::plan(a.K, a.L, a.N, false, true), q = dqmm::plan(a.K, a.L, a.N);
    std::printf("AB %5d %5d %5d | %9.1f | %9.1f %-8s | %.3f  model k %.1f resident %.1f; plan() now %s\n", a.K, a.L, a.N, tk, tr, p.app, tk / tr,
                dqmm::cost_k_us(a.K, a.L, a.N, false), p.cost_us, q.app);
    std::fflush(stdout);
  }
  std::printf("dqmm_k: %zu cases, %d FAIL\n", cases.size(), fails);
  return fails ? 1 : 0;
}
