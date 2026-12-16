//===- test_moe_route.cpp - the moe_route app against the CPU ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Router logits [L][512] (bf16); each row's top 8 and softmax on the NPU (all
// 12 cores) against the CPU: the same experts in the same order (of equal
// logits the lower expert first), weights against the fp64 softmax. The rows
// have different shapes (index = row % 6): normal, all negative, a constant
// (all ties), a 0.5 grid (many ties), a row of +0 / -0 / tiny values, a large
// scale. The out buffer has a guard block past L_pad: it must stay unchanged.
//
// Each L is one runlist: 1 cold call and N reruns (only the runtime
// sequence; the op has no once-only BD). It runs once untimed, then the out
// is poisoned (0xff), then it runs timed and that out is checked. us/call =
// time / (N + 1), the median of --runs runs.
//
// L has no limit. The default list has L 1 .. 64 (small L), 4097, 8192, 16384, 65536, 800000 and 1700000. A column
// has more than 4095 rounds from L 1.57 million: the rounds are the D3 dimension of the in BD (no size field), the
// old 12-bit limit of the round count is gone. A call above 4096 rows has min(--calls, 5) reruns (1.7 GB of logits).
//
//   test_moe_route.exe --package DIR [--L 1,37,256,...] [--calls N] [--runs R] [--save F | --cmp F]
//
// --save F writes the out of all cases; --cmp F compares the experts bit for
// bit with such a file (the weights are printed as max |dw|).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "moe_route_seq.hpp"
#include "npu_utils/aie4/npu_utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>

int main(int argc, char **argv) {
  // L: 1 row; 1 block (31..33); 2 / 3 blocks of the 4 cores of column 0, spares (37, 64, 96); 4 blocks (100, 128);
  // 13 blocks: column 2 has 1 real block and 3 spares (385); 12 blocks: one round in each column (384); larger shapes
  // (1000: a block with 8 real rows; 4096: 128 blocks, 11 rounds: 4 / 4 / 3 for the columns)
  std::string package,
      lens = "1,2,8,16,31,32,33,37,64,96,100,128,129,256,384,385,1000,1024,2048,4096,4097,8192,16384,65536,800000,1700000",
      save, cmp;
  int calls = 100, runs = 5, cols = 512;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--cols") cols = std::atoi(argv[i + 1]); // bf16 in a logits row (the router's 512)
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--runs") runs = std::atoi(argv[i + 1]);
    else if (o == "--save") save = argv[i + 1];
    else if (o == "--cmp") cmp = argv[i + 1];
  }
  std::vector<int> Ls;
  std::stringstream ss(lens);
  for (std::string s; std::getline(ss, s, ',');) Ls.push_back(std::stoi(s));

  const int kCols = cols;
  auto calls_of = [&](int L) { return L > 4096 ? std::min(calls, 5) : calls; }; // reruns of the timed runlist
  constexpr int kOut = moe_route::OUT_WORDS, kBlock = moe_route::BLOCK_ROWS;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  struct Case {
    int L, Lp;
    xrt::bo logits, out;
  };
  std::vector<Case> cases;
  std::normal_distribution<float> nd(0, 1);
  for (int L : Ls) {
    const int Lp = (L + kBlock - 1) / kBlock * kBlock;
    Case c{L, Lp, xrt::ext::bo{device, (size_t)Lp * kCols * 2}, xrt::ext::bo{device, (size_t)(Lp + kBlock) * kOut * 4}};
    uint16_t *lg = c.logits.map<uint16_t *>();
    for (int t = 0; t < Lp; ++t) {
      uint16_t *row = lg + (size_t)t * kCols;
      for (int e = 0; e < kCols; ++e) {
        float v = nd(gen);
        switch (t % 6) {
        case 0: v *= 2; break;                                   // normal
        case 1: v = -1 - std::fabs(v) * 2; break;                // all negative
        case 2: v = 0.5f; break;                                 // constant: every expert ties
        case 3: v = std::round(v * 2) * 0.5f; break;             // 0.5 grid: many ties
        case 4: v = (e % 3 == 0) ? 0.0f : (e % 3 == 1) ? -0.0f : v * 1e-3f; break; // +0, -0, tiny
        default: v *= 40; break;                                 // large scale
        }
        row[e] = cpux::to_bf16(v);
      }
      // past the first EXPERTS of a row the router has other logits: they must not be read
      for (int e = moe_route::EXPERTS; e < kCols; ++e) row[e] = cpux::to_bf16(1e4f);
    }
    std::memset(c.out.map<char *>(), 0xff, (size_t)(Lp + kBlock) * kOut * 4);
    c.logits.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto meta = std::make_unique<moe_route::metadata>(L, kCols, Bind{0, 0}, Bind{1, 0});
    meta->rerun = true;
    const npu_utils::npu_app app = npu.create_app(std::move(meta));
    const std::string name = std::to_string(L);
    for (int i = 0; i <= calls_of(L); ++i) npu.runlist(name).add(app, {c.logits, c.out});
    cases.push_back(std::move(c));
  }
  npu.build();
  std::printf("ELF: %zu kernels; build %.0f ms\n", npu.kernel_count(), npu.build_ms());

  FILE *fsave = save.empty() ? nullptr : std::fopen(save.c_str(), "wb");
  FILE *fcmp = cmp.empty() ? nullptr : std::fopen(cmp.c_str(), "rb");
  int fails = 0;
  for (Case &c : cases) {
    npu_utils::npu_runlist &runlist = npu.runlist(std::to_string(c.L));
    runlist.run_ms();
    std::memset(c.out.map<char *>(), 0xff, (size_t)(c.Lp + kBlock) * kOut * 4); // a timed run that writes nothing fails
    c.out.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    std::vector<double> us;
    for (int r = 0; r < runs; ++r) us.push_back(runlist.run_ms() * 1000 / runlist.size());
    c.out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::sort(us.begin(), us.end());
    const uint16_t *lg = c.logits.map<uint16_t *>();
    const uint32_t *out = c.out.map<uint32_t *>();
    if (std::getenv("MOE_ROUTE_CHECK_COPY")) { // debug kernel: out words 0..15 of a row = the first 16 words of the logits row
      int bad = 0;
      for (int t = 0; t < std::min(c.L, 64); ++t)
        for (int k = 0; k < 16; ++k) {
          const uint32_t want = lg[(size_t)t * kCols + 2 * k] | ((uint32_t)lg[(size_t)t * kCols + 2 * k + 1] << 16);
          bad += out[(size_t)t * kOut + k] != want;
          if (t < 3 && k % 6 == 0) { // which row r and word p of the input holds the got word (random rows: k % 6 == 0)
            int r = -1, p = -1;
            for (int rr = 0; rr < std::min(c.L, 64) && r < 0; ++rr)
              for (int pp = 0; pp < 128 && r < 0; ++pp)
                if ((uint32_t)(lg[(size_t)rr * kCols + 2 * pp] | ((uint32_t)lg[(size_t)rr * kCols + 2 * pp + 1] << 16)) ==
                    out[(size_t)t * kOut + k])
                  r = rr, p = pp;
            std::printf("  out[%d][%d] = %08x: input row %d word %d\n", t, k, out[(size_t)t * kOut + k], r, p);
          }
        }
      std::printf("L %d: copy check, %d words differ\n", c.L, bad);
      continue;
    }
    long bad_ids = 0, bad_guard = 0, nan = 0;
    double max_dw = 0, num = 0, den = 0, dot = 0, na = 0;
    for (int t = 0; t < c.L; ++t) {
      float l[moe_route::EXPERTS];
      for (int e = 0; e < moe_route::EXPERTS; ++e) l[e] = cpux::from_bf16(lg[(size_t)t * kCols + e]);
      int idx[moe_route::EXPERTS];
      std::iota(idx, idx + moe_route::EXPERTS, 0);
      std::partial_sort(idx, idx + moe_route::TOP_K, idx + moe_route::EXPERTS,
                        [&](int a, int b) { return l[a] > l[b] || (l[a] == l[b] && a < b); });
      double sum = 0;
      for (int k = 0; k < moe_route::TOP_K; ++k) sum += std::exp((double)l[idx[k]] - l[idx[0]]);
      const uint32_t *row = out + (size_t)t * kOut;
      static int shown = 0;
      bool row_bad = false;
      for (int k = 0; k < moe_route::TOP_K; ++k) row_bad |= row[k] != (uint32_t)idx[k];
      if (row_bad && shown++ < 3) { // the first wrong rows: expected | got
        std::printf("  row %d (kind %d): expected", t, t % 6);
        for (int k = 0; k < moe_route::TOP_K; ++k) std::printf(" %d(%g)", idx[k], l[idx[k]]);
        std::printf(" | got");
        for (int k = 0; k < moe_route::TOP_K; ++k) std::printf(" %u(%g)", row[k], row[k] < moe_route::EXPERTS ? l[row[k]] : -1.0f);
        std::printf("\n");
      }
      for (int k = 0; k < moe_route::TOP_K; ++k) {
        bad_ids += row[k] != (uint32_t)idx[k];
        float w;
        std::memcpy(&w, &row[moe_route::TOP_K + k], 4);
        const double ref = std::exp((double)l[idx[k]] - l[idx[0]]) / sum;
        nan += !std::isfinite(w);
        max_dw = std::max(max_dw, std::fabs(w - ref));
        num += (w - ref) * (w - ref), den += ref * ref, dot += (double)w * ref, na += (double)w * w;
      }
    }
    // the guard block past L_pad must be untouched
    for (size_t i = (size_t)c.Lp * kOut; i < (size_t)(c.Lp + kBlock) * kOut; ++i) bad_guard += out[i] != 0xffffffffu;
    int cmp_diff = -1;
    double cmp_dw = 0;
    if (fsave) std::fwrite(out, 4, (size_t)c.L * kOut, fsave);
    if (fcmp) {
      std::vector<uint32_t> g((size_t)c.L * kOut);
      if (std::fread(g.data(), 4, g.size(), fcmp) != g.size()) {
        std::printf("--cmp: file too short\n");
        return 2;
      }
      cmp_diff = 0;
      for (int t = 0; t < c.L; ++t)
        for (int k = 0; k < moe_route::TOP_K; ++k) {
          cmp_diff += g[(size_t)t * kOut + k] != out[(size_t)t * kOut + k];
          float a, b;
          std::memcpy(&a, &g[(size_t)t * kOut + moe_route::TOP_K + k], 4);
          std::memcpy(&b, &out[(size_t)t * kOut + moe_route::TOP_K + k], 4);
          cmp_dw = std::max(cmp_dw, (double)std::fabs(a - b));
        }
    }
    const double rel = std::sqrt(num / den), cosine = dot / std::sqrt(na * den);
    const bool ok = !bad_ids && !bad_guard && !nan && max_dw < 1e-4 && cosine >= 0.99999 && rel <= 1e-3;
    fails += !ok;
    std::printf("L %5d  wrong experts %ld  guard %ld  NaN %ld  max |dw| %.1e  cos %.8f  relL2 %.2e  %s  %7.1f us/call "
                "(median of %d, %.1f-%.1f; 1 cold + %d rerun)",
                c.L, bad_ids, bad_guard, nan, max_dw, cosine, rel, ok ? "PASS" : "FAIL", us[us.size() / 2], runs,
                us.front(), us.back(), calls_of(c.L));
    if (cmp_diff >= 0) std::printf("  vs file: experts differ %d, max |dw| %.1e", cmp_diff, cmp_dw);
    std::printf("\n");
  }
  if (fsave) std::fclose(fsave);
  if (fcmp) std::fclose(fcmp);
  return fails ? 1 : 0;
}
