//===- test_moe_combine.cpp - moe_combine on the NPU against the host sum -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   test_moe_combine.exe --package DIR [--L 3,32,1024,2048] [--rounds 1,2,4] [--iters 10]
// A case is (L, R rounds). Each (token, slot) goes to a random round and a random row of
// that round's pool (each pool row once); random y rows, weights, sw (a bf16 value) and
// sy. R calls: the first starts from bf16(sw sy), the last writes bf16 moe_out, the
// others go through the fp32 acc. Checked bit for bit against the host sum in the same
// order (round by round, a round's rows of a token in slot order), twice; then timed.
// swdev: the same case again, with sw from a device buffer (mm_dot's y: word t = bf16 bits << 16) and
// garbage in the first table's sw words; the sequence copies sw into the table (kSwDev). A canary follows sw.
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "moe_combine_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>

using moe_combine::COLS;
using moe_combine::D;
using moe_combine::TAB_WORDS;
using moe_combine::TOPK;
static constexpr int kCanary = 64; // bytes after the sw buffer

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

static std::vector<int> parse(const std::string &list) {
  std::vector<int> v;
  std::stringstream ss(list);
  for (std::string s; std::getline(ss, s, ',');)
    if (!s.empty()) v.push_back(std::stoi(s));
  return v;
}

int main(int argc, char **argv) {
  std::string package, Ls = "3,32,1024,2048", Rs = "1,2,4";
  int iters = 10;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--L") Ls = argv[i + 1];
    else if (o == "--rounds") Rs = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  struct Case {
    int L, R;
    bool dev; // kSwDev
    std::vector<int> rows; // [round]: its pool rows
    size_t sy_at, acc_at, out_at, scratch_at, tab_at, y_at, sw_at;
    std::vector<size_t> y_round; // [round]: its pool's byte offset
    std::vector<uint16_t> want;
    std::vector<float> sw;
    xrt::bo arena;
    std::string runlist;
  };
  std::vector<Case> cases;
  for (int L : parse(Ls))
    for (int R : parse(Rs))
      for (bool dev : {false, true})
        cases.push_back({L, R, dev});
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.01f, 0.3f);
  const size_t row_bytes = D * 2, tab_bytes_row = TAB_WORDS * 4;
  for (Case &c : cases) {
    const int L = c.L, R = c.R;
    // each (token, slot): its round and its row in that round's pool
    std::vector<int> round_of((size_t)L * TOPK), row_of((size_t)L * TOPK);
    c.rows.assign(R, 0);
    for (size_t p = 0; p < round_of.size(); ++p)
      round_of[p] = (int)(gen() % R);
    for (size_t p = 0; p < round_of.size(); ++p)
      row_of[p] = c.rows[round_of[p]]++;
    for (int r = 0; r < R; ++r) { // shuffle each round's rows (a pool row is any pair's)
      std::vector<int> perm(c.rows[r]);
      std::iota(perm.begin(), perm.end(), 0);
      std::shuffle(perm.begin(), perm.end(), gen);
      for (size_t p = 0; p < round_of.size(); ++p)
        if (round_of[p] == r) row_of[p] = perm[row_of[p]];
    }
    const size_t tab_bytes = (size_t)(L + COLS) * tab_bytes_row;
    c.sy_at = 4096;
    c.acc_at = c.sy_at + (size_t)L * row_bytes;
    c.out_at = c.acc_at + (size_t)L * D * 4;
    c.scratch_at = c.out_at + (size_t)L * row_bytes;
    c.tab_at = c.scratch_at + moe_combine::OUT_WORDS * 4;
    c.y_at = (c.tab_at + R * tab_bytes + 4095) / 4096 * 4096;
    size_t at = c.y_at;
    for (int r = 0; r < R; ++r) {
      c.y_round.push_back(at);
      at += (size_t)std::max(c.rows[r], 1) * row_bytes;
    }
    c.sw_at = at;
    at += (size_t)L * 4 + kCanary;
    c.arena = xrt::ext::bo{device, at};
    char *base = c.arena.map<char *>();
    uint16_t *sy = (uint16_t *)(base + c.sy_at);
    for (size_t i = 0; i < (size_t)L * D; ++i) sy[i] = bf16(0.5f * nd(gen));
    for (int r = 0; r < R; ++r) {
      uint16_t *y = (uint16_t *)(base + c.y_round[r]);
      for (size_t i = 0; i < (size_t)c.rows[r] * D; ++i) y[i] = bf16(nd(gen));
    }
    std::memset(base + c.tab_at, 0, R * tab_bytes);
    std::vector<float> w((size_t)L * TOPK), sw(L);
    for (float &v : w) v = ud(gen);
    for (float &v : sw) v = f32(bf16(1.0f / (1.0f + std::exp(-nd(gen)))));
    for (int r = 0; r < R; ++r)
      for (int t = 0; t < L; ++t) {
        int32_t *row = (int32_t *)(base + c.tab_at + r * tab_bytes) + (size_t)moe_combine::table_row(L, t) * TAB_WORDS;
        int n = 0;
        for (int s = 0; s < TOPK; ++s)
          if (round_of[t * TOPK + s] == r) {
            row[moe_combine::TAB_IDX_ROW + n] = row_of[t * TOPK + s];
            std::memcpy(&row[moe_combine::TAB_IDX_W + n], &w[t * TOPK + s], 4);
            ++n;
          }
        row[moe_combine::TAB_IDX_N] = n;
        std::memcpy(&row[moe_combine::TAB_IDX_SW], &sw[t], 4);
      }
    for (int t = 0; t < L; ++t) // the sw buffer: fp32 bits of the bf16 value
      std::memcpy(base + c.sw_at + 4 * (size_t)t, &sw[t], 4);
    c.sw = sw;
    // the host sum in the NPU's order: round by round, a round's rows in slot order
    c.want.resize((size_t)L * D);
    for (int t = 0; t < L; ++t)
      for (int i = 0; i < D; ++i) {
        float sum = f32(bf16(f32(sy[(size_t)t * D + i]) * sw[t]));
        for (int r = 0; r < R; ++r)
          for (int s = 0; s < TOPK; ++s)
            if (round_of[t * TOPK + s] == r) {
              const uint16_t *y = (const uint16_t *)(base + c.y_round[r]) + (size_t)row_of[t * TOPK + s] * D;
              sum += f32(bf16(f32(y[i]) * w[t * TOPK + s]));
            }
        c.want[(size_t)t * D + i] = bf16(sum);
      }
    c.runlist = std::format("L{}_R{}", L, R);
    npu_utils::npu_runlist &rl = npu.runlist(c.runlist);
    for (int r = 0; r < R; ++r) {
      const int mode = (r == 0 ? moe_combine::kShared | (c.dev ? moe_combine::kSwDev : 0) : 0) |
                       (r == R - 1 ? moe_combine::kBf16 : 0);
      const Bind start{0, r == 0 ? c.sy_at : c.acc_at}, out{0, r == R - 1 ? c.out_at : c.acc_at};
      rl.add(npu.create_app(std::make_unique<moe_combine::metadata>(L, mode, Bind{0, c.y_round[r]}, start,
                                                                    Bind{0, c.tab_at + r * tab_bytes}, out,
                                                                    Bind{0, c.scratch_at}, Bind{0, c.sw_at})),
             {c.arena});
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels; build %.0f ms\n", npu.kernel_count(), npu.build_ms());
  int fails = 0;
  for (Case &c : cases) {
    size_t worse = 0, off = 0, sw_bad = 0;
    int max_ulp = 0;
    for (int pass = 0; pass < 2; ++pass) {
      std::memset(c.arena.map<char *>() + c.out_at, 0xff, (size_t)c.L * row_bytes);
      std::memset(c.arena.map<char *>() + c.acc_at, 0xff, (size_t)c.L * D * 4);
      char *base = c.arena.map<char *>();
      if (c.dev) { // garbage sw words in the first table, a canary after the sw buffer
        for (int t = 0; t < c.L; ++t)
          ((int32_t *)(base + c.tab_at))[(size_t)moe_combine::table_row(c.L, t) * TAB_WORDS + moe_combine::TAB_IDX_SW] =
              0x7f80dead;
        std::memset(base + c.sw_at + 4 * (size_t)c.L, 0xa5, kCanary);
      }
      c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist(c.runlist).run_ms();
      c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      if (c.dev) {
        for (int t = 0; t < c.L; ++t)
          sw_bad += std::memcmp((const int32_t *)(base + c.tab_at) +
                                    (size_t)moe_combine::table_row(c.L, t) * TAB_WORDS + moe_combine::TAB_IDX_SW,
                                &c.sw[t], 4) != 0;
        for (int i = 0; i < kCanary; ++i)
          sw_bad += (uint8_t)base[c.sw_at + 4 * (size_t)c.L + i] != 0xa5;
      }
      const uint16_t *got = (const uint16_t *)(c.arena.map<char *>() + c.out_at);
      auto ord = [](uint16_t b) { return b & 0x8000 ? -(int)(b & 0x7fff) : (int)b; };
      for (size_t i = 0; i < (size_t)c.L * D; ++i) {
        const int d = std::abs(ord(got[i]) - ord(c.want[i]));
        off += d != 0;
        worse += d > 1;
        max_ulp = std::max(max_ulp, d);
      }
    }
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = npu.runlist(c.runlist).run_ms();
      best = std::min(best, t);
      sum += t;
    }
    const bool ok = off == 0 && sw_bad == 0;
    fails += !ok;
    std::printf("L %5d R %d%s (sw bad %zu): %zu of %zu differ, %zu by > 1 ulp (max %d)  %s   %8.1f us a call of R (best of %d, mean "
                "%.1f), %.1f us a round\n",
                c.L, c.R, c.dev ? " swdev" : "      ", sw_bad, off, 2 * (size_t)c.L * D, worse, max_ulp, ok ? "PASS" : "FAIL", best * 1000, iters,
                sum / iters * 1000, best * 1000 / c.R);
  }
  return fails ? 1 : 0;
}
