//===- test_mm.cpp - the mm apps (after dequant) against dqmm and the CPU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Per shape (K 2048) and L: random Q4_K chunks and x; the dequant app makes
// the bf16 W (its own test checks it). Checked: y of mm and of mm_cols against
// dqmm's (bit-exact: the same W, the same MMAC order) on every row < L, and
// against cpux::q4_matmul on a sample of rows. Timed (best of --iters, a
// runlist of 8 each, us per op): dqmm alone; dequant + mm alternating (each
// call a PM switch, as an engine layer runs them); mm alone; mm_cols alone.
//
//   test_mm.exe --package DIR [--shapes qkv,qkv_attn,z,router] [--L 512,1024,2048] [--iters 5]
//
//===----------------------------------------------------------------------===//

#include "cpu_ref.hpp"
#include "dqmm_seq.hpp"
#include "dequant_seq.hpp"
#include "mm_seq.hpp"
#include "npu_utils/npu_utils.hpp"
#include "q4nx/q4k_chunk.hpp"
#include "qwen_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <sstream>

namespace {

struct Proj {
  const char *name;
  int N;
};
constexpr Proj kProjs[] = {{"qkv", LIN_QKV}, {"qkv_attn", ATT_QKV}, {"z", LIN_O}, {"router", MOE_ROUTER_ROWS}};

/// Random Q4_K chunks: s, m < 64, S and M bf16 scaled so w stays O(scale) (test_dqmm's).
void random_chunks(uint8_t *w, size_t bytes, uint64_t seed, float scale) {
#pragma omp parallel for num_threads(8) schedule(static)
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

} // namespace

int main(int argc, char **argv) {
  std::string package, shapes = "qkv,qkv_attn,z,router", lens = "512,1024,2048";
  int iters = 5;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--shapes") shapes = argv[i + 1];
    else if (o == "--L") lens = argv[i + 1];
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  auto split = [](const std::string &s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    for (std::string t; std::getline(ss, t, ',');)
      if (!t.empty()) v.push_back(t);
    return v;
  };
  constexpr int kCalls = 8, K = mm::kK;

  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  struct Case {
    const Proj *p;
    int L;
    xrt::bo w, wb, x, y_fused, y_split;
    std::string key;
  };
  std::vector<Case> cases;
  const Bind b0{0, 0}, b1{1, 0}, b2{2, 0};
  for (const std::string &name : split(shapes)) {
    const Proj *p = std::find_if(std::begin(kProjs), std::end(kProjs), [&](const Proj &q) { return name == q.name; });
    if (p == std::end(kProjs)) throw std::invalid_argument("no shape " + name);
    xrt::bo w = xrt::ext::bo{device, q4kc::chunk_bytes(p->N, K)}, wb = xrt::ext::bo{device, dequant::wb_bytes(p->N, K)};
    random_chunks(w.map<uint8_t *>(), q4kc::chunk_bytes(p->N, K), 17 + p->N + K, 0.25f);
    std::memset(wb.map<char *>(), 0xff, dequant::wb_bytes(p->N, K));
    w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    wb.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const npu_utils::npu_app dq = npu.create_app(std::make_unique<dequant::metadata>(p->N, K, b0, b1));
    npu.runlist(std::format("dq_{}", p->name)).add(dq, {w, wb});
    for (const std::string &ls : split(lens)) {
      const int L = std::stoi(ls), Lp = mm::padded_rows(L);
      Case c{p, L, w, wb, xrt::ext::bo{device, (size_t)Lp * K * 2}, xrt::ext::bo{device, (size_t)Lp * p->N * 2},
             xrt::ext::bo{device, (size_t)Lp * p->N * 2}, std::format("{}_{}", p->name, L)};
      std::mt19937 gen(L + K);
      std::normal_distribution<float> nd(0, 1);
      uint16_t *x = c.x.map<uint16_t *>();
      for (size_t i = 0; i < (size_t)Lp * K; ++i) x[i] = cpux::to_bf16(nd(gen));
      std::memset(c.y_fused.map<char *>(), 0xff, (size_t)Lp * p->N * 2);
      std::memset(c.y_split.map<char *>(), 0xfe, (size_t)Lp * p->N * 2);
      for (xrt::bo *b : {&c.x, &c.y_fused, &c.y_split}) b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const npu_utils::npu_app fused =
          npu.create_app(std::make_unique<dqmm::metadata>(dqmm::kK2048, L, p->N, b0, b1, b2));
      const npu_utils::npu_app matmul = npu.create_app(std::make_unique<mm::metadata>(L, p->N, b0, b1, b2, true));
      const npu_utils::npu_app matmul_cols =
          npu.create_app(std::make_unique<mm::metadata>(L, p->N, b0, b1, b2, false));
      npu.runlist("one_fused_" + c.key).add(fused, {c.x, w, c.y_fused});
      npu.runlist("one_mm_" + c.key).add(matmul, {c.x, wb, c.y_split});
      npu.runlist("one_mmcols_" + c.key).add(matmul_cols, {c.x, wb, c.y_split});
      for (int i = 0; i < kCalls; ++i) {
        npu.runlist("many_fused_" + c.key).add(fused, {c.x, w, c.y_fused});
        npu.runlist("many_split_" + c.key).add(dq, {w, wb});
        npu.runlist("many_split_" + c.key).add(matmul, {c.x, wb, c.y_split});
        npu.runlist("many_mm_" + c.key).add(matmul, {c.x, wb, c.y_split});
        npu.runlist("many_mmcols_" + c.key).add(matmul_cols, {c.x, wb, c.y_split});
      }
      cases.push_back(std::move(c));
    }
  }
  npu.build();
  std::printf("ELF: %zu kernels, %zu B; build %.0f ms\n", npu.kernel_count(), npu.elf_bytes(), npu.build_ms());

  int fails = 0;
  for (Case &c : cases) {
    const int N = c.p->N;
    // mm_cols and mm against dqmm, every row < L; against the CPU on sampled rows
    npu.runlist(std::format("dq_{}", c.p->name)).run_ms();
    npu.runlist("one_fused_" + c.key).run_ms();
    c.y_fused.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    const uint16_t *yf = c.y_fused.map<uint16_t *>(), *ys = c.y_split.map<uint16_t *>();
    // each from a poisoned y
    size_t differ = 0;
    for (const char *list : {"one_mmcols_", "one_mm_"}) {
      std::memset(c.y_split.map<char *>(), 0xfe, (size_t)c.L * N * 2);
      c.y_split.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist(list + c.key).run_ms();
      c.y_split.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      for (size_t i = 0; i < (size_t)c.L * N; ++i) differ += yf[i] != ys[i];
    }
    std::vector<int> rows;
    for (int t = 0; t < c.L; ++t)
      if (t < 16 || t >= c.L - 8) rows.push_back(t);
    const int R = (int)rows.size();
    std::vector<uint16_t> xs((size_t)R * K), ref((size_t)R * N);
    for (int i = 0; i < R; ++i) std::memcpy(&xs[(size_t)i * K], c.x.map<uint16_t *>() + (size_t)rows[i] * K, K * 2);
    cpux::q4_matmul(c.w.map<uint8_t *>(), N, K, xs.data(), R, ref.data());
    double num = 0, den = 0;
    for (int i = 0; i < R; ++i)
      for (int n = 0; n < N; ++n) {
        const double got = cpux::from_bf16(ys[(size_t)rows[i] * N + n]), want = cpux::from_bf16(ref[(size_t)i * N + n]);
        num += (got - want) * (got - want);
        den += want * want;
      }
    const double rel = std::sqrt(num / den);
    const bool ok = differ == 0 && rel < 1e-2;
    fails += !ok;
    double best[4] = {1e9, 1e9, 1e9, 1e9};
    const char *lists[4] = {"many_fused_", "many_split_", "many_mm_", "many_mmcols_"};
    for (int l = 0; l < 4; ++l) {
      npu_utils::npu_runlist &many = npu.runlist(lists[l] + c.key);
      many.run_ms();
      for (int i = 0; i < iters; ++i) best[l] = std::min(best[l], many.run_ms());
    }
    const double flop = 2.0 * c.L * N * K;
    std::printf("%-9s L %5d N %5d: mm, mm_cols vs dqmm %zu of %zu differ, rel L2 vs CPU %.2e  %s | us: fused %7.1f  "
                "dequant+mm %7.1f  mm %7.1f  mm_cols %7.1f  (%.2fx; mm %.1f TFLOP/s)\n",
                c.p->name, c.L, N, differ, 2 * (size_t)c.L * N, rel, ok ? "PASS" : "FAIL", best[0] * 1000 / kCalls,
                best[1] * 1000 / kCalls, best[2] * 1000 / kCalls, best[3] * 1000 / kCalls, best[0] / best[1],
                flop / (best[2] * 1e9 / kCalls));
  }
  return fails ? 1 : 0;
}
