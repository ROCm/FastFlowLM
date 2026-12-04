//===- test_dqmm_plan.cpp - dqmm::plan: the path of each projection from K, L, N and GLU (no NPU) --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// dqmm::plan is a pure function of K, L, N and GLU (stage D, 2026-11-13: no model number in the op). It picks the stream image dqmm_s or the
// L1-fed image dqmm (with M tiles) or, for a plain call of L <= kKSmallRows (and any K above X_K), dqmm_k, by a modelled time (cost_us, kCost fitted to the times measured on the NPU). This test holds the choice
// for the projections of the model (the K, N of each are the model's: this file names them) and the chunk lengths the engine builds (8, 16, 32,
// 128, 512, 2048) and some in between: `now` is the path the plan takes. `before` is what the engine took before stage D (six static stream
// programs and one image, thresholds by K; dqmm/NOTES.md section 1); a row where the two paths differ is printed as "changed" (not a
// failure). The jobs: dqmm::job_shape. The test runs no program; it takes and ignores the options of the other tests.
//
//   test_dqmm_plan.exe [--print]     --print: the table of `now` as the plan gives it (to paste into kRows), no check
//
//===----------------------------------------------------------------------===//

#include "dqmm_seq.hpp"
#include "qwen_model.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

struct At {
  int L;
  const char *before; // the program before stage D ("dqmm" is the L1-fed image, "dqmm_s*" a static stream program)
  const char *now;    // "dqmm" (image), "dqmm_s" (stream image) or "dqmm_k" (streamed K: a plain call of L <= 128); nullptr: not set yet
};
struct Row {
  const char *name;
  int k, n;
  bool glu;
  At at[16];
};

// name, K, N, GLU, then (L, before, now) until L 0. N: qkv 8192 (linear) and 9216 (attention), z 4096, router 512, out 2048, shared gate | up 1024
// (GLU), down 2048.
Row kRows[] = {
    {"qkv", D, LIN_QKV, false,
     {{1, "dqmm", "dqmm_k"}, {8, "dqmm", "dqmm_k"}, {16, "dqmm", "dqmm_k"}, {32, "dqmm", "dqmm_k"}, {64, "dqmm", "dqmm_k"}, {65, "dqmm", "dqmm_k"},
      {100, "dqmm", "dqmm_k"}, {128, "dqmm", "dqmm_k"}, {129, "dqmm_s_l256", "dqmm_s"}, {256, "dqmm_s_l256", "dqmm_s"}, {512, "dqmm_s", "dqmm_s"},
      {1024, "dqmm_s", "dqmm_s"}, {2048, "dqmm_s", "dqmm_s"}, {0, nullptr, nullptr}}},
    {"qkv_attn", D, ATT_QKV, false,
     {{8, "dqmm", "dqmm_k"}, {32, "dqmm", "dqmm_k"}, {128, "dqmm", "dqmm_k"}, {129, "dqmm_s_l256", "dqmm_s"}, {512, "dqmm_s", "dqmm_s"},
      {2048, "dqmm_s", "dqmm_s"}, {0, nullptr, nullptr}}},
    {"z", D, LIN_O, false,
     {{8, "dqmm", "dqmm_k"}, {64, "dqmm", "dqmm_k"}, {128, "dqmm", "dqmm_k"}, {129, "dqmm_s_l256", "dqmm_s"}, {512, "dqmm_s", "dqmm_s"},
      {0, nullptr, nullptr}}},
    {"router", D, MOE_ROUTER_ROWS, false,
     {{1, "dqmm_s_l256", "dqmm_k"}, {8, "dqmm_s_l256", "dqmm_k"}, {32, "dqmm_s_l256", "dqmm_k"}, {128, "dqmm_s_l256", "dqmm_k"},
      {256, "dqmm_s_l256", "dqmm"}, {257, "dqmm_s_l256", "dqmm"}, {384, "dqmm_s_l256", "dqmm"}, {512, "dqmm_s", "dqmm_s"},
      {513, "dqmm_s", "dqmm"}, {640, "dqmm_s", "dqmm"}, {1024, "dqmm_s", "dqmm_s"}, {2048, "dqmm_s", "dqmm_s"}, {0, nullptr, nullptr}}},
    {"out", LIN_O, D, false,
     {{8, "dqmm", "dqmm_k"}, {16, "dqmm", "dqmm_k"}, {32, "dqmm", "dqmm_k"}, {64, "dqmm", "dqmm_k"}, {65, "dqmm_s_k4096", "dqmm_k"},
      {128, "dqmm_s_k4096", "dqmm_k"}, {512, "dqmm_s_k4096", "dqmm_s"}, {2048, "dqmm_s_k4096", "dqmm_s"}, {0, nullptr, nullptr}}},
    {"shared_gu", D, 2 * MOE_I, true,
     {{8, "dqmm", "dqmm"}, {32, "dqmm", "dqmm"}, {64, "dqmm", "dqmm"}, {65, "dqmm_s_glu_l256", "dqmm"}, {128, "dqmm_s_glu_l256", "dqmm"},
      {256, "dqmm_s_glu_l256", "dqmm_s"}, {512, "dqmm_s_glu", "dqmm_s"}, {2048, "dqmm_s_glu", "dqmm_s"}, {0, nullptr, nullptr}}},
    {"down", MOE_I, D, false,
     {{8, "dqmm", "dqmm_k"}, {16, "dqmm", "dqmm_k"}, {32, "dqmm", "dqmm_k"}, {64, "dqmm", "dqmm_k"}, {65, "dqmm", "dqmm_k"}, {128, "dqmm", "dqmm_k"},
      {256, "dqmm", "dqmm"}, {257, "dqmm", "dqmm_s"}, {511, "dqmm", "dqmm_s"}, {512, "dqmm_s_k512", "dqmm_s"},
      {513, "dqmm_s_k512", "dqmm_s"}, {640, "dqmm_s_k512", "dqmm_s"}, {2048, "dqmm_s_k512", "dqmm_s"}, {0, nullptr, nullptr}}},
};

int fails = 0;

void check(bool ok, const char *what, int a = 0, int b = 0) {
  if (ok) return;
  ++fails;
  std::printf("FAIL %s %d %d\n", what, a, b);
}

} // namespace

int main(int argc, char **argv) {
  const bool print = argc > 1 && !std::strcmp(argv[1], "--print");
  int cases = 0, changed = 0;
  for (Row &r : kRows)
    for (At &a : r.at) {
      if (!a.L) break;
      ++cases;
      const dqmm::Plan p = dqmm::plan(r.k, a.L, r.n, r.glu);
      if (print) {
        std::printf("%-9s L %5d now %-8s %s\n", r.name, a.L, p.app, p.stream ? "(stream)" : "");
        continue;
      }
      const char *before_class = std::strcmp(a.before, "dqmm") ? "dqmm_s" : "dqmm";
      const bool ok = a.now && !std::strcmp(p.app, a.now);
      if (!ok) std::printf("FAIL %-9s K %4d N %5d L %5d: plan says %s, the table says %s\n", r.name, r.k, r.n, a.L, p.app, a.now ? a.now : "(unset)");
      fails += !ok;
      if (std::strcmp(before_class, p.app)) {
        ++changed;
        std::printf("changed %-9s K %4d N %5d L %5d: before %s, now %s\n", r.name, r.k, r.n, a.L, a.before, p.app);
      }
      // the rows of x and y: L rounded up to 64 (L1-fed) or to the group of the stream image (>= L, a multiple of 64)
      const int rows = dqmm::linear_rows(r.k, a.L, r.n, r.glu);
      check(rows >= a.L && rows % 64 == 0, "linear_rows", a.L, rows);
      // the metadata names the same program and sets rerun for the stream image only
      dqmm::linear_metadata m(r.k, a.L, r.n, r.glu, Bind{0, 0}, Bind{1, 0}, Bind{2, 0});
      check(m.rerun, "rerun", a.L, (int)m.rerun);
    }
  // the expert jobs: gate | up with GLU and down; 64 and 32 rows
  const struct {
    int k;
    bool glu;
    int rows;
    const char *app;
  } jobs[] = {{D, true, 64, "dqmm"}, {D, true, 32, "dqmm"}, {MOE_I, false, 64, "dqmm"}, {MOE_I, false, 32, "dqmm"}, {4096, false, 64, "dqmm"},
              {1536, true, 32, "dqmm"}};
  for (const auto &j : jobs) {
    ++cases;
    const bool ok = !std::strcmp(dqmm::app_name(dqmm::job_shape(j.k, j.glu, j.rows)), j.app);
    if (!ok) std::printf("FAIL jobs K %d glu %d rows %d: not %s\n", j.k, (int)j.glu, j.rows, j.app);
    fails += !ok;
  }
  // wrong calls must throw, not pick some program
  auto throws = [&](auto f) {
    try {
      f();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  check(throws([] { dqmm::plan(1000, 64, 1024); }), "a K that is not a multiple of K_PAD throws");
  check(!throws([] { dqmm::plan(dqmm::S::X_K + dqmm::K_PAD, 64, 1024); }) && dqmm::plan(dqmm::S::X_K + dqmm::K_PAD, 64, 1024).k_img &&
            !std::strcmp(dqmm::plan(dqmm::S::X_K + dqmm::K_PAD, 64, 1024).app, "dqmm_k"),
        "a K above X_K goes to dqmm_k");
  check(dqmm::plan(16384, 4096, 4096, true).k_img && dqmm::linear_rows(16384, 300, 2048) == 384, "K 16384 L 300: dqmm_k, 384 rows");
  check(!dqmm::plan(dqmm::S::X_K, 64, 1024, false, true).k_img, "K = X_K, resident: not dqmm_k");
  check(!dqmm::plan(dqmm::S::X_K, 1024, 4096).k_img, "K = X_K, a large call stays on the resident images");
  check(dqmm::plan(2048, 8, 1024).k_img && !dqmm::plan(2048, 8, 1024, false, true).k_img, "a small plain call (L <= kKSmallRows) goes to dqmm_k");
  check(throws([] { dqmm::plan(dqmm::S::X_K + 100, 64, 1024); }), "a K above X_K that is not a multiple of 256 throws");
  check(throws([] { dqmm::plan(dqmm::S::X_K + 256, 64, 192); }), "dqmm_k with N below 256 throws");
  check(throws([] { dqmm::plan(2048, 0, 1024); }), "L 0 throws");
  check(throws([] { dqmm::plan(2048, 64, 100); }), "N that is not a multiple of 64 throws");
  check(throws([] { dqmm::job_shape(2048, true, 48); }), "a job of 48 rows throws");
  check(throws([] { dqmm::job_shape(1000, false, 64); }), "a job with K 1000 throws");
  if (!print) std::printf("dqmm::plan: %d cases, %d changed against the rule before stage D (listed above), %d FAIL\n", cases, changed, fails);
  return fails ? 1 : 0;
}
