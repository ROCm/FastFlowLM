//===- test_moe_combine_mxint8.cpp - moe_combine_mxint8 on the NPU against the host sum -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   test_moe_combine_mxint8.exe --package DIR [--L 3,32,1024,2048] [--rounds 1,2,4] [--iters 10]
// A case is (L, R rounds). Each (token, slot) goes to a random round and a random row of
// that round's pool (each pool row once); random y rows, weights, sw (a bf16 value) and
// sy. R calls: the first starts from bf16(sw deq(sy)), the last writes bf16 moe_out, the
// others go through the fp32 acc. Checked bit for bit against the host sum in the same
// order (round by round, a round's rows of a token in slot order), twice; then timed.
// y and sy rows are MX33 (common/mxint8_ref.hpp quantize + pack33 of random fp32, the dqmm_mxint8 y);
// the host dequantizes them as the NPU's identity MMAC does (mx_matmul with the identity). Quality:
// mxint8_ref::check of the out rows against the fp32 sum of the fp32 values (cos >= 0.9999, rel L2
// <= 1e-2), and against the bf16 op's sum of the same values rounded to bf16 (printed).
// kSwDev: the same case again, with sw from a device buffer (rms_add_mxint8's layout) and garbage in the table's
// sw words. It must give the same bits. The table words that the loopback must not write and a canary are checked.
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "moe_combine_mxint8_seq.hpp"
#include "mxint8_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>

using moe_combine_mxint8::COLS;
using moe_combine_mxint8::D;
using moe_combine_mxint8::TAB_WORDS;
using moe_combine_mxint8::TOPK;
static constexpr int kCanary = 64; // bytes after the kSwDev table and the sw buffer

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
    std::vector<int> rows; // [round]: its pool rows
    size_t sy_at, acc_at, out_at, scratch_at, tab_at, y_at, tabsw_at, sw_at, end_at;
    std::vector<size_t> y_round; // [round]: its pool's byte offset
    std::vector<uint16_t> want, want_bf16;
    std::vector<float> want_f32;
    xrt::bo arena;
    std::string runlist, runlist_sw;
    std::vector<int32_t> tab0; // round 0's table, with the garbage sw words
  };
  std::vector<Case> cases;
  for (int L : parse(Ls))
    for (int R : parse(Rs))
      cases.push_back({L, R});
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(5);
  std::normal_distribution<float> nd(0, 1);
  std::uniform_real_distribution<float> ud(0.01f, 0.3f);
  const size_t row_bytes = D * 2, y_row_bytes = moe_combine_mxint8::Y_ROW_BYTES, tab_bytes_row = TAB_WORDS * 4;
  // the identity of the dequantizing MMAC: [64 columns][64 k], E per (column, block)
  std::vector<int8_t> Im(64 * 64, 0);
  std::vector<uint8_t> Ie(64 * 2, 0);
  for (int j = 0; j < 64; ++j) {
    Im[j * 64 + j] = 64;
    Ie[j * 2 + j / 32] = 127;
  }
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
    c.acc_at = c.sy_at + (size_t)L * y_row_bytes;
    c.out_at = c.acc_at + (size_t)L * D * 4;
    c.scratch_at = c.out_at + (size_t)L * row_bytes;
    c.tab_at = c.scratch_at + moe_combine_mxint8::OUT_WORDS * 4;
    c.y_at = (c.tab_at + R * tab_bytes + 4095) / 4096 * 4096;
    size_t at = c.y_at;
    for (int r = 0; r < R; ++r) {
      c.y_round.push_back(at);
      at += (size_t)std::max(c.rows[r], 1) * y_row_bytes;
    }
    c.tabsw_at = (at + 63) / 64 * 64;
    c.sw_at = c.tabsw_at + tab_bytes + kCanary;
    c.end_at = c.sw_at + (size_t)L * 4 + kCanary;
    at = c.end_at;
    c.arena = xrt::ext::bo{device, at};
    char *base = c.arena.map<char *>();
    // sy: fp32 -> MX33 rows; syd its dequantized values, syf the fp32 values
    std::vector<float> syf((size_t)L * D), syd((size_t)L * D);
    {
      for (float &v : syf) v = 0.5f * nd(gen);
      std::vector<int8_t> m(syf.size());
      std::vector<uint8_t> e(syf.size() / 32);
      mxint8_ref::quantize(syf.data(), syf.size(), m.data(), e.data());
      mxint8_ref::pack33(m.data(), e.data(), syf.size(), (uint8_t *)(base + c.sy_at));
      for (size_t q = 0; q < syf.size() / 64; ++q)
        mxint8_ref::mx_matmul(&m[q * 64], &e[q * 2], Im.data(), Ie.data(), 1, 64, 64, &syd[q * 64]);
    }
    // y: fp32 -> MX33 rows; yd: the NPU's dequantized values; yb: the fp32 values as bf16 (the bf16 op); yf: fp32
    std::vector<std::vector<float>> yd(R), yb(R), yf(R);
    for (int r = 0; r < R; ++r) {
      const size_t n = (size_t)c.rows[r] * D;
      std::vector<float> f(n);
      for (float &v : f) v = nd(gen);
      std::vector<int8_t> m(n);
      std::vector<uint8_t> e(n / 32);
      mxint8_ref::quantize(f.data(), n, m.data(), e.data());
      mxint8_ref::pack33(m.data(), e.data(), n, (uint8_t *)(base + c.y_round[r]));
      yd[r].resize(n);
      yb[r].resize(n);
      for (size_t q = 0; q < n / 64; ++q)
        mxint8_ref::mx_matmul(&m[q * 64], &e[q * 2], Im.data(), Ie.data(), 1, 64, 64, &yd[r][q * 64]);
      for (size_t i = 0; i < n; ++i) yb[r][i] = f32(bf16(f[i]));
      yf[r] = std::move(f);
    }
    std::memset(base + c.tab_at, 0, R * tab_bytes);
    std::vector<float> w((size_t)L * TOPK), sw(L);
    for (float &v : w) v = ud(gen);
    for (float &v : sw) v = f32(bf16(1.0f / (1.0f + std::exp(-nd(gen)))));
    for (int r = 0; r < R; ++r)
      for (int t = 0; t < L; ++t) {
        int32_t *row = (int32_t *)(base + c.tab_at + r * tab_bytes) + (size_t)moe_combine_mxint8::table_row(L, t) * TAB_WORDS;
        int n = 0;
        for (int s = 0; s < TOPK; ++s)
          if (round_of[t * TOPK + s] == r) {
            row[moe_combine_mxint8::TAB_IDX_ROW + n] = row_of[t * TOPK + s];
            std::memcpy(&row[moe_combine_mxint8::TAB_IDX_W + n], &w[t * TOPK + s], 4);
            ++n;
          }
        row[moe_combine_mxint8::TAB_IDX_N] = n;
        std::memcpy(&row[moe_combine_mxint8::TAB_IDX_SW], &sw[t], 4);
      }
    // kSwDev: round 0's table with garbage sw words, and the sw buffer (word t = bf16 bits << 16), canaries after both
    c.tab0.assign((int32_t *)(base + c.tab_at), (int32_t *)(base + c.tab_at) + tab_bytes / 4);
    for (int r = 0; r < L + COLS; ++r)
      c.tab0[(size_t)r * TAB_WORDS + moe_combine_mxint8::TAB_IDX_SW] = (int32_t)(0x7fa00000u + r);
    for (int t = 0; t < L; ++t)
      std::memcpy(base + c.sw_at + 4 * (size_t)t, &sw[t], 4);
    // the host sum in the NPU's order: round by round, a round's rows in slot order
    c.want.resize((size_t)L * D);
    c.want_bf16.resize((size_t)L * D);
    c.want_f32.resize((size_t)L * D);
    for (int t = 0; t < L; ++t)
      for (int i = 0; i < D; ++i) {
        float sum = f32(bf16(syd[(size_t)t * D + i] * sw[t])), sumb = f32(bf16(f32(bf16(syf[(size_t)t * D + i])) * sw[t]));
        float sumf = syf[(size_t)t * D + i] * sw[t];
        for (int r = 0; r < R; ++r)
          for (int s = 0; s < TOPK; ++s)
            if (round_of[t * TOPK + s] == r) {
              const size_t at = (size_t)row_of[t * TOPK + s] * D + i;
              sum += f32(bf16(yd[r][at] * w[t * TOPK + s]));
              sumb += f32(bf16(yb[r][at] * w[t * TOPK + s]));
              sumf += yf[r][at] * w[t * TOPK + s];
            }
        c.want_f32[(size_t)t * D + i] = sumf;
        c.want[(size_t)t * D + i] = bf16(sum);
        c.want_bf16[(size_t)t * D + i] = bf16(sumb);
      }
    c.runlist = std::format("L{}_R{}", L, R);
    c.runlist_sw = c.runlist + "_sw";
    for (int dev = 0; dev < 2; ++dev) {
      npu_utils::npu_runlist &rl = npu.runlist(dev ? c.runlist_sw : c.runlist);
      for (int r = 0; r < R; ++r) {
        const int mode = (r == 0 ? moe_combine_mxint8::kShared | (dev ? moe_combine_mxint8::kSwDev : 0) : 0) |
                         (r == R - 1 ? moe_combine_mxint8::kBf16 : 0);
        const Bind start{0, r == 0 ? c.sy_at : c.acc_at}, out{0, r == R - 1 ? c.out_at : c.acc_at};
        const Bind tab{0, dev && r == 0 ? c.tabsw_at : c.tab_at + r * tab_bytes};
        rl.add(npu.create_app(std::make_unique<moe_combine_mxint8::metadata>(
                   L, mode, Bind{0, c.y_round[r]}, start, tab, out, Bind{0, c.scratch_at}, Bind{0, c.sw_at})),
               {c.arena});
      }
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels; build %.0f ms\n", npu.kernel_count(), npu.build_ms());
  int fails = 0;
  for (Case &c : cases) {
   for (int dev = 0; dev < 2; ++dev) {
    const std::string &list = dev ? c.runlist_sw : c.runlist;
    size_t worse = 0, off = 0, sw_bad = 0;
    int max_ulp = 0;
    char *base = c.arena.map<char *>();
    const size_t tab_bytes = c.tab0.size() * 4;
    for (int pass = 0; pass < 2; ++pass) {
      std::memset(base + c.out_at, 0xff, (size_t)c.L * row_bytes);
      std::memset(base + c.acc_at, 0xff, (size_t)c.L * D * 4);
      std::memcpy(base + c.tabsw_at, c.tab0.data(), tab_bytes);
      std::memset(base + c.tabsw_at + tab_bytes, 0xa5, kCanary);
      std::memset(base + c.sw_at + 4 * (size_t)c.L, 0xa5, kCanary);
      c.arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist(list).run_ms();
      c.arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      if (dev) { // the loopback writes word TAB_IDX_SW of each token's row only (the real sw), nothing else
        const int32_t *got = (const int32_t *)(base + c.tabsw_at), *ref = (const int32_t *)(base + c.tab_at);
        std::vector<bool> real((size_t)c.L + COLS, false);
        for (int t = 0; t < c.L; ++t) real[moe_combine_mxint8::table_row(c.L, t)] = true;
        for (size_t i = 0; i < c.tab0.size(); ++i) {
          const bool sw_word = i % TAB_WORDS == moe_combine_mxint8::TAB_IDX_SW && real[i / TAB_WORDS];
          sw_bad += got[i] != (sw_word ? ref[i] : c.tab0[i]);
        }
        for (int i = 0; i < kCanary; ++i)
          sw_bad += (uint8_t)base[c.tabsw_at + tab_bytes + i] != 0xa5 || (uint8_t)base[c.sw_at + 4 * c.L + i] != 0xa5;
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
    double dot = 0, ga = 0, wb = 0, d2 = 0;
    bool tol = true;
    {
      const uint16_t *got = (const uint16_t *)(c.arena.map<char *>() + c.out_at);
      std::vector<float> gf((size_t)c.L * D);
      for (size_t i = 0; i < gf.size(); ++i) gf[i] = f32(got[i]);
      tol = mxint8_ref::check(std::format("L {} R {} vs fp32", c.L, c.R).c_str(), c.want_f32.data(), gf.data(),
                              gf.size(), false);
      for (size_t i = 0; i < (size_t)c.L * D; ++i) {
        const double a = f32(got[i]), b = f32(c.want_bf16[i]);
        dot += a * b, ga += a * a, wb += b * b, d2 += (a - b) * (a - b);
      }
    }
    double best = 1e9, sum = 0;
    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
      const double t = npu.runlist(list).run_ms();
      best = std::min(best, t);
      sum += t;
      ts.push_back(t);
    }
    std::sort(ts.begin(), ts.end());
    const bool ok = off == 0 && tol && sw_bad == 0;

    fails += !ok;
    std::printf("L %5d R %d%s: table/canary bad %zu; %zu of %zu differ, %zu by > 1 ulp (max %d)  %s   %8.1f us a call of R (best of %d, median "
                "%.1f, mean %.1f), %.1f us a round; vs bf16 op: cosine %.6f rel L2 %.2e\n",
                c.L, c.R, dev ? " swdev" : "      ", sw_bad, off, 2 * (size_t)c.L * D, worse, max_ulp, ok ? "PASS" : "FAIL", best * 1000, iters,
                ts[ts.size() / 2] * 1000, sum / iters * 1000, best * 1000 / c.R, dot / std::sqrt(ga * wb),
                std::sqrt(d2 / wb));
   }
  }
  return fails ? 1 : 0;
}
