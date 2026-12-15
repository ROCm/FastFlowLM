//===- test_vision_attn_row.cpp - vision_attn_row against the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The vision tower's attention with the row program (vision_attn/vision_attn_row): one image of S tokens, random
// q, k, v, against fp64 softmax on the CPU (up to 256 rows a head, the first and the last row always in).
// Each S is one runlist: 1 cold call and N reruns. The cold call is checked (cosine, rel L2, NaN, the
// out row padding must stay untouched, the rows after S finite); then the runlist runs once untimed and --iters
// times timed, the output poisoned (0xff) before each: it must equal the cold call bit for bit.
// us/call = time / (N + 1), the median.
//
//   test_vision_attn_row.exe --package DIR [--attn S,..] [--calls N] [--iters N] [--rerun 0|1]
//
// Gate: cosine >= 0.99999 and the excess sqrt(rel^2 - floor^2) <= 2e-3 (floor: the bf16 rounding of the out, so
// rel L2 alone cannot be below it). The error source is the bf16 P. The old program (a unit = 64 q rows against all
// key blocks) and the A/B of the two are in deprecated/vision_attn (removed in 01b1d046a, git history).
// Softmax range cases, the same gate: "<S>m": scores of later keys up to about 100 log2 units above those of block
// 0. "<S>s": up to about 300 log2 units above. "<S>a" (adversarial): for every q row the last key has the largest
// score, and each key 256 before it is 141 log2 units (98 in the natural-log score) lower: S 1024: 566 log2 units
// above key 0. A unit of the row program that is all NaN (its range flag) is a failure. From S 4097 on the key
// of an "a" case that is 141 log2 units above the one before is 16 keys (S / 16 apart), not S / 256: the range over a
// call stays at 2256 log2 units, below the 2775 of the rescale steps.
// "<S>p<N>": the out of the sequence in pieces of N rounds (1 token each, a ring of COL_SEGS out BDs; the default is
// about 100 ms of work a piece: vision_attn_row::piece_rounds). Small N run the ring at small S.
// Time limit: one uC wait for a token must not last more than about 0.36 s (firmware); see NOTES.md section 7.
// Each line of the row program has TFLOP/s (4 HEADS S S HEAD_DIM flop) and the GB/s of the K / V reads (each round of
// a head reads the K / V of the head once: HEADS R / GROUP_ROWS key_blocks(S) BLOCK_WORDS 4 B).
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "npu_utils/aie4/arena.hpp"
#include "npu_utils/aie4/npu_utils.hpp"
#include "qwen_model.hpp" // CPU_THREADS
#include "vision_attn_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <random>
#include <sstream>

namespace vr = vision_attn_row;
constexpr int kHeads = vr::HEADS, kHeadDim = vr::HEAD_DIM;
constexpr int kHidden = kHeads * kHeadDim, kOutRow = kHidden + 128; // 128 bf16 of padding: tests the o_row stride

static float bf(uint16_t h) { return cpux::from_bf16(h); }
static uint16_t tobf(float f) { return cpux::to_bf16(f); }

static std::vector<std::string> strs(const std::string &list) {
  std::vector<std::string> v;
  std::stringstream ss(list);
  for (std::string s; std::getline(ss, s, ',');)
    if (!s.empty())
      v.push_back(s);
  return v;
}

/// a against b over n values: rel L2, cosine, values that are not finite.
struct err {
  double rel = 0, cos = 1;
  size_t nan = 0;
};
static err compare(const uint16_t *a, const double *b, size_t n) {
  double num = 0, den = 0, dot = 0, aa = 0;
  err e;
  for (size_t i = 0; i < n; ++i) {
    const double x = bf(a[i]), y = b[i];
    if (!std::isfinite(x)) {
      e.nan++;
      continue;
    }
    num += (x - y) * (x - y), den += y * y, dot += x * y, aa += x * x;
  }
  e.rel = std::sqrt(num / std::max(den, 1e-30));
  e.cos = dot / std::max(std::sqrt(aa * den), 1e-30);
  return e;
}

/// out[i][HD h + d] = softmax(q k^T / sqrt(HD)) v per head, fp64, for token rows[i]; row r of `qkv` is q | k | v.
static void cpu_attn(const uint16_t *qkv, size_t stride, int S, double *out, const std::vector<int> &rows) {
  constexpr int VD = kHidden, HD = kHeadDim;
  const int R = (int)rows.size();
#pragma omp parallel for num_threads(CPU_THREADS) schedule(dynamic, 1) collapse(2)
  for (int h = 0; h < kHeads; ++h)
    for (int i = 0; i < R; ++i) {
      const int t = rows[i];
      std::vector<double> p(S);
      double m = -1e300, l = 0;
      for (int j = 0; j < S; ++j) {
        double s = 0;
        for (int d = 0; d < HD; ++d)
          s += (double)bf(qkv[(size_t)t * stride + h * HD + d]) * bf(qkv[(size_t)j * stride + VD + h * HD + d]);
        p[j] = s / std::sqrt((double)HD);
        m = std::max(m, p[j]);
      }
      for (int j = 0; j < S; ++j)
        l += (p[j] = std::exp(p[j] - m));
      for (int d = 0; d < HD; ++d) {
        double y = 0;
        for (int j = 0; j < S; ++j)
          y += p[j] * bf(qkv[(size_t)j * stride + 2 * VD + h * HD + d]);
        out[(size_t)i * kHidden + h * HD + d] = y / l;
      }
    }
}

int main(int argc, char **argv) {
  // "<S>m", "<S>s", "<S>a": softmax range cases (the scores of later keys are much larger than those of block 0)
  std::string package, attn_list = "1,2,63,64,65,127,129,160,192,255,256,257,511,513,1000,1024,2304,4095,4096,"
                                   "4352,8192,16001,16384,300m,1024m,300s,1024s,300a,1024a,2304a,8192a,16384s,1024p1,4352p5";
  int calls = 0, iters = 5; // calls 0: by size (100 up to 1024 rows, 20 up to 4096, else 10)
  bool rerun = true;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--attn") attn_list = argv[i + 1];
    else if (o == "--calls") calls = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
    else if (o == "--rerun") rerun = std::atoi(argv[i + 1]);
  }
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  std::mt19937 gen(11);
  std::normal_distribution<float> nd(0, 1);
  constexpr unsigned A = 0;
  int fails = 0;

  struct attn_run {
    int S, R, calls;
    char stress; // ' ', 'm', 's' or 'a'
    int piece;   // rounds of an out piece of the sequence (0: the default of vision_attn_row::piece_rounds)
    std::string tag; // "p<N>" or ""
    arena a;
    std::vector<uint16_t> qkv; // [S][3 kHidden]: q | k | v
  };
  std::vector<std::unique_ptr<attn_run>> attns;
  for (const std::string &item_p : strs(attn_list)) {
    // "<S>[m|s|a][p<N>]": p<N>: the out of the sequence in pieces of N rounds (small pieces run the ring of out BDs at small S)
    const size_t pat = item_p.find('p');
    const std::string item = item_p.substr(0, pat);
    const char stress = item.back() == 's' || item.back() == 'm' || item.back() == 'a' ? item.back() : ' ';
    const int S = std::stoi(item);
    auto r = std::make_unique<attn_run>();
    r->S = S, r->R = vr::padded_rows(S), r->stress = stress;
    r->piece = pat == std::string::npos ? 0 : std::stoi(item_p.substr(pat + 1));
    r->tag = pat == std::string::npos ? "" : item_p.substr(pat);
    r->calls = calls ? calls : (r->R <= 1024 ? 100 : r->R <= 4096 ? 20 : 10);
    r->a.reserve("q_row", vr::q_bytes(r->R));
    r->a.reserve("kv_row", vr::kv_bytes(S));
    r->a.reserve("out_row", (size_t)r->R * kOutRow * 2);
    r->a.allocate(device);
    r->qkv.resize((size_t)S * 3 * kHidden);
    for (uint16_t &v : r->qkv)
      v = tobf(1.5f * nd(gen));
    if (stress == 'a') { // d 0 of each head: q is 4, k of a top key is 208 x (1, 2, ..): the last key is the largest
      const int tops = std::min((S + 255) / 256, 16), gap = std::max(256, S / tops); // keys apart: 256 up to S 4096
      for (int h = 0; h < kHeads; ++h) {
        for (int t = 0; t < S; ++t)
          r->qkv[(size_t)t * 3 * kHidden + h * kHeadDim] = tobf(4.0f);
        for (int j = 0; j < tops; ++j)
          r->qkv[(size_t)(S - 1 - gap * j) * 3 * kHidden + kHidden + h * kHeadDim] = tobf(208.0f * (tops - j));
      }
    } else if (stress != ' ') // 's': q x 3, k grows with the key index (x1 .. x6); 'm': q x 2, k x1 .. x3. The max is in a late block
      for (int t = 0; t < S; ++t)
        for (int c = 0; c < kHidden; ++c) {
          uint16_t &q = r->qkv[(size_t)t * 3 * kHidden + c], &k = r->qkv[(size_t)t * 3 * kHidden + kHidden + c];
          q = tobf((stress == 's' ? 3.0f : 2.0f) * bf(q));
          k = tobf((1.0f + (stress == 's' ? 5.0f : 2.0f) * t / S) * bf(k));
        }
    std::memset(r->a.ptr("kv_row"), 0xff, r->a.bytes("kv_row")); // pack_block must write every byte that the op reads
    for (int h = 0; h < kHeads; ++h)
      for (int b = 0; b < r->R / vr::QROWS; ++b) {
        vr::pack_block(S, r->R, h, b, r->qkv.data(), 3 * kHidden, 0, kHidden, 2 * kHidden, nullptr, nullptr,
                       r->a.ptr("q_row"), r->a.ptr("kv_row"));
      }
    r->a.sync_to_device();
    const std::string key = std::format("{}{}{}", S, stress == ' ' ? "" : std::string(1, stress), r->tag);
    {
      const Bind bq{A, r->a.offset("q_row")}, bkv{A, r->a.offset("kv_row")}, bo{A, r->a.offset("out_row")};
      auto meta = std::make_unique<vr::metadata>(S, r->R, bq, bkv, bo, kOutRow, r->piece);
      meta->rerun = rerun;
      const npu_utils::npu_app app = npu.create_app(std::move(meta));
      npu.runlist(std::format("cold_{}", key)).add(app, {r->a.bo()});
      for (int i = 0; i <= r->calls; ++i)
        npu.runlist(std::format("time_{}", key)).add(app, {r->a.bo()});
    }
    attns.push_back(std::move(r));
  }

  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  for (auto &r : attns) {
    const std::string key = std::format("{}{}{}", r->S, r->stress == ' ' ? "" : std::string(1, r->stress), r->tag);
    std::vector<int> rows; // up to 256 rows, the first and the last always in
    const int n = std::min(r->S, 256);
    for (int i = 0; i < n; ++i)
      rows.push_back((int)((long long)i * (r->S - 1) / std::max(n - 1, 1)));
    std::vector<double> want((size_t)rows.size() * kHidden);
    cpu_attn(r->qkv.data(), 3 * kHidden, r->S, want.data(), rows);
    std::vector<uint16_t> rounded(want.size()); // the reference as bf16: the floor of any bf16 out
    for (size_t i = 0; i < want.size(); ++i)
      rounded[i] = tobf((float)want[i]);
    const double quant = compare(rounded.data(), want.data(), want.size()).rel;

    struct result {
      err e;
      size_t pad_bad = 0, tail_bad = 0, diff = 0, flag_units = 0, flag_bad = 0;
      std::vector<uint8_t> cold;
      std::vector<double> us;
    } x;
    auto poison = [&](const std::string &o) {
      std::memset(r->a.ptr(o), 0xff, r->a.bytes(o));
      r->a.sync_to_device(o, r->a.bytes(o));
    };
    {
      const std::string o = "out_row"; // the cold call: checked
      poison(o);
      npu.runlist(std::format("cold_{}", key)).run_ms();
      r->a.sync_from_device(o, r->a.bytes(o));
      const uint16_t *out = r->a.ptr<uint16_t>(o);
      // a unit (64 rows of a head) out of its range is all NaN; its first value shows it
      auto flagged = [&](int t, int h) {
        return std::isnan(bf(out[(size_t)(t / vr::QROWS * vr::QROWS) * kOutRow + h * kHeadDim]));
      };
      for (int h = 0; h < kHeads; ++h)
        for (int t = 0; t < r->R; ++t)
          if (flagged(t, h)) {
            x.flag_units += t % vr::QROWS == 0;
            for (int d = 0; d < kHeadDim; ++d)
              x.flag_bad += !std::isnan(bf(out[(size_t)t * kOutRow + h * kHeadDim + d]));
          }
      std::vector<uint16_t> got;
      std::vector<double> ref;
      for (size_t i = 0; i < rows.size(); ++i)
        for (int c = 0; c < kHidden; ++c)
          if (!flagged(rows[i], c / kHeadDim)) {
            got.push_back(out[(size_t)rows[i] * kOutRow + c]);
            ref.push_back(want[i * kHidden + c]);
          }
      x.e = compare(got.data(), ref.data(), got.size());
      for (int t = 0; t < r->R; ++t) {
        for (int c = kHidden; c < kOutRow; ++c)
          x.pad_bad += out[(size_t)t * kOutRow + c] != 0xffff;
        if (t >= r->S)
          for (int c = 0; c < kHidden; ++c)
            x.tail_bad += !flagged(t, c / kHeadDim) && !std::isfinite(bf(out[(size_t)t * kOutRow + c]));
      }
      x.cold.assign(r->a.ptr<uint8_t>(o), r->a.ptr<uint8_t>(o) + r->a.bytes(o));
      npu.runlist(std::format("time_{}", key)).run_ms(); // once untimed
    }
    for (int i = 0; i < iters; ++i) { // timed
      const std::string o = "out_row";
      npu_utils::npu_runlist &rl = npu.runlist(std::format("time_{}", key));
      poison(o);
      x.us.push_back(rl.run_ms() * 1000 / rl.size());
      r->a.sync_from_device(o, r->a.bytes(o));
      if (i == 0) // a poisoned out that the timed run does not write differs from the cold output
        x.diff = std::memcmp(x.cold.data(), r->a.ptr(o), x.cold.size()) != 0;
    }
    {
      std::sort(x.us.begin(), x.us.end());
      const double excess = std::sqrt(std::max(x.e.rel * x.e.rel - quant * quant, 0.0));
      const bool ok = x.e.cos >= 0.99999 && excess <= 2e-3 && !x.e.nan && !x.pad_bad && !x.tail_bad && !x.diff &&
                      !x.flag_bad && !x.flag_units;
      fails += !ok;
      std::printf("attn row S %5d%c%s (rows %5d): cos %.7f rel L2 %.2e (floor %.2e, excess %.2e)  %s  %9.1f us/call "
                  "(median of %d, %.1f-%.1f; 1 cold + %d rerun)%s%s%s%s%s\n",
                  r->S, r->stress, r->tag.c_str(), r->R, x.e.cos, x.e.rel, quant, excess, ok ? "PASS" : "FAIL",
                  x.us[x.us.size() / 2], iters, x.us.front(), x.us.back(), r->calls,
                  x.pad_bad ? "  OUT PADDING WRITTEN" : "", x.tail_bad ? "  ROWS AFTER S NOT FINITE" : "",
                  x.diff ? "  RERUN OUTPUT DIFFERS FROM COLD" : "", x.e.nan ? "  NOT FINITE VALUES" : "",
                  x.flag_bad ? "  FLAGGED UNIT NOT ALL NAN" : "");
      if (x.flag_units)
        std::printf("     S %5d%c%s: FAIL: %zu of %d units out of range (NaN)\n", r->S, r->stress, r->tag.c_str(), x.flag_units,
                    kHeads * r->R / vr::QROWS);
    }
    const double row_us = x.us[x.us.size() / 2];
    std::printf("     S %5d%c%s: %.2f TFLOP/s, K / V reads %.1f GB/s\n", r->S, r->stress, r->tag.c_str(),
                4.0 * kHeads * r->S * (double)r->S * kHeadDim / (row_us * 1e6),
                (double)(r->R / vr::GROUP_ROWS) * vr::kv_bytes(r->S) / (row_us * 1e3));
  }

  std::printf("%s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
