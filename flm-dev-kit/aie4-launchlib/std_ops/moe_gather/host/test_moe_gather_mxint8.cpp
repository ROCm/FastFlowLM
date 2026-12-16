//===- test_moe_gather_mxint8.cpp - moe_gather_mxint8 on the NPU against the host copy -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   test_moe_gather_mxint8.exe --package DIR [--sets 3,100,1056] [--tokens 2048] [--iters 20]
// A case is a number of sets in a call: random MXINT8 x rows [tokens][D] (common/mxint8_ref.hpp quantize
// of random fp32, MX33 blocks of 33 B), each set a random
// pool set (each at most once) of SET_ROWS random tokens, the sets dealt to the
// columns unevenly (column 0 the most); the pool is poisoned. Checked: every
// named pool set holds its x rows, every other pool set (but the scratch set) is
// still poison; after one call and after a runlist of 4 calls of new tables. Then timed.
//
//===----------------------------------------------------------------------===//

#include "npu_utils/aie4/npu_utils.hpp"
#include "moe_gather_mxint8_seq.hpp"
#include "mxint8_ref.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>

using moe_gather_mxint8::COLS;
using moe_gather_mxint8::SET_ROWS;
using moe_gather_mxint8::SET_WORDS;
using moe_gather_mxint8::TAB_COL_WORDS;

int main(int argc, char **argv) {
  std::string package, list = "3,4,100,1056";
  int tokens = 2048, iters = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string o = argv[i];
    if (o == "--package") package = argv[i + 1];
    else if (o == "--sets") list = argv[i + 1];
    else if (o == "--tokens") tokens = std::atoi(argv[i + 1]);
    else if (o == "--iters") iters = std::atoi(argv[i + 1]);
  }
  std::vector<int> cases;
  {
    std::stringstream ss(list);
    for (std::string s; std::getline(ss, s, ',');)
      if (!s.empty()) cases.push_back(std::stoi(s));
  }
  const size_t row_bytes = moe_gather_mxint8::ROW_BYTES, set_bytes = SET_ROWS * row_bytes;
  const int pool_sets = COLS * moe_gather_mxint8::SETS + 1; // the last is the scratch set
  const size_t x_at = 4096, tab_at = x_at + (size_t)tokens * row_bytes;
  const size_t tab_bytes = (size_t)COLS * TAB_COL_WORDS * 4, pool_at = (tab_at + 4 * tab_bytes + 4095) / 4096 * 4096;
  xrt::device device(0);
  npu_utils::npu_app_manager npu(device, package);
  xrt::bo arena = xrt::ext::bo{device, pool_at + (size_t)pool_sets * set_bytes};
  char *base = arena.map<char *>();
  std::mt19937 gen(7);
  uint8_t *x = (uint8_t *)(base + x_at);
  {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> f((size_t)tokens * moe_gather_mxint8::D);
    for (size_t i = 0; i < f.size(); ++i) f[i] = nd(gen) * std::ldexp(1.f, (int)(gen() % 9) - 4);
    std::vector<int8_t> m(f.size());
    std::vector<uint8_t> e(f.size() / 32);
    mxint8_ref::quantize(f.data(), f.size(), m.data(), e.data());
    mxint8_ref::pack33(m.data(), e.data(), f.size(), x);

  }
  // four table copies: the runlist of 4 calls has its own table each
  npu_utils::npu_app app[4];
  for (int k = 0; k < 4; ++k)
    app[k] = npu.create_app(std::make_unique<moe_gather_mxint8::metadata>(Bind{0, x_at}, Bind{0, tab_at + k * tab_bytes},
                                                                   Bind{0, pool_at}));
  npu.runlist("one").add(app[0], {arena});
  for (int k = 0; k < 4; ++k) npu.runlist("four").add(app[k], {arena});
  npu.build();
  std::printf("ELF: %zu kernels; build %.0f ms\n", npu.kernel_count(), npu.build_ms());
  int fails = 0;
  for (int total : cases) {
    if (total < COLS || total > COLS * moe_gather_mxint8::SETS) {
      std::printf("sets %d: out of range %d .. %d\n", total, COLS, COLS * (int)moe_gather_mxint8::SETS);
      return 1;
    }
    // the sets of each column: column 0 the most (uneven), each at least 1
    int per[COLS];
    {
      int left = total;
      for (int c = COLS - 1; c > 0; --c) {
        per[c] = std::max(1, std::min(left - c, total / (COLS + c)));
        left -= per[c];
      }
      per[0] = left;
      if (per[0] > moe_gather_mxint8::SETS) { // too many for column 0: even
        for (int c = 0; c < COLS; ++c) per[c] = total / COLS + (c < total % COLS);
      }
    }
    // want[q]: the tokens of pool set q (-1: not named); one table a call
    std::vector<std::vector<int>> want(4, std::vector<int>((size_t)pool_sets * SET_ROWS, -1));
    for (int k = 0; k < 4; ++k) {
      std::vector<int> order(pool_sets - 1);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), gen);
      int32_t *tab = (int32_t *)(base + tab_at + k * tab_bytes);
      std::memset(tab, 0, tab_bytes);
      int next = 0;
      for (int c = 0; c < COLS; ++c) {
        int32_t *sets = moe_gather_mxint8::table_column(tab, c, per[c], pool_sets - 1);
        for (int s = 0; s < per[c]; ++s) {
          const int q = order[next++];
          sets[s * SET_WORDS] = q;
          for (int r = 0; r < SET_ROWS; ++r) {
            const int t = (int)(gen() % tokens);
            sets[s * SET_WORDS + 1 + r] = t;
            want[k][(size_t)q * SET_ROWS + r] = t;
          }
        }
      }
    }
    for (const char *rl : {"one", "four"}) {
      std::memset(base + pool_at, 0xa5, (size_t)pool_sets * set_bytes);
      arena.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      npu.runlist(rl).run_ms();
      arena.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      // after "four" the pool holds every call's sets, the later ones over the earlier ones
      std::vector<int> expect = want[0];
      if (rl[0] == 'f')
        for (int k = 1; k < 4; ++k)
          for (size_t i = 0; i < expect.size(); ++i)
            if (want[k][i] >= 0) expect[i] = want[k][i];
      size_t wrong = 0, touched = 0;
      for (int q = 0; q + 1 < pool_sets; ++q)
        for (int r = 0; r < SET_ROWS; ++r) {
          const size_t row = (size_t)q * SET_ROWS + r;
          const uint8_t *got = (const uint8_t *)(base + pool_at + row * row_bytes);
          if (expect[row] >= 0) {
            wrong += std::memcmp(got, x + (size_t)expect[row] * row_bytes, row_bytes) != 0;
          } else {
            for (size_t i = 0; i < row_bytes; ++i)
              if (got[i] != 0xa5) {
                ++touched;
                break;
              }
          }
        }
      const bool ok = wrong == 0 && touched == 0;
      fails += !ok;
      std::printf("sets %4d (%d|%d|%d) %-4s: %zu wrong rows, %zu rows written past the sets  %s\n", total, per[0], per[1],
                  per[2], rl, wrong, touched, ok ? "PASS" : "FAIL");
    }
    double best = 1e9, sum = 0;
    for (int i = 0; i < iters; ++i) {
      const double t = npu.runlist("four").run_ms() / 4;
      best = std::min(best, t);
      sum += t;
    }
    std::printf("sets %4d: %8.1f us/call (best of %d, mean %.1f), %.1f M rows/s\n", total, best * 1000, iters,
                sum / iters * 1000, total * SET_ROWS / best / 1000);
  }
  return fails ? 1 : 0;
}
