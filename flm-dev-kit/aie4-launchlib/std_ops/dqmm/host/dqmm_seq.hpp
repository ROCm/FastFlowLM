//===- dqmm_seq.hpp - the dqmm apps' runtime sequences -----------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = x[L x K] W^T on all 12 cores (kernels/dqmm_design.h). Buffers:
//
//   x  [L_pad][K] bf16, L_pad = L rounded up to 64; rows past L are read
//   w  [N / 64][K / 256][9472 B] Q4_K chunks (bf16w: [K / 256][8][64][32] bf16, one panel)
//   y  [L_pad][N n_out / 64] bf16 (glu: h, 32 per 64-row panel); rows past L are written
//
// The work is items: one 64-row L block against R rounds, a round being one
// 64-wide panel on each of a column's 4 cores (core r of round j takes panel
// 4j + r of the item). Items go to the columns in turn, kSlots in flight per
// column (3 shim BDs each: x, W, y). When N / 256 is not a multiple of R the
// last item of an L block starts early and recomputes a round of the one
// before it: the same bytes to the same place.
//
// An app per kernel binary (the knobs): app_name(shape) names it.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "bind.hpp"
#include "dqmm_design.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <vector>

namespace dqmm {

using launch::DmaDir;
constexpr int kRoundCols = DQ_N * DQ_ROWS; // output features per round
constexpr uint32_t kChunkWords = DQ_CHUNK_BYTES / 4;

/// One app's knobs (its kernel binary): K, GLU, bf16 weights.
struct Shape {
  int k = 2048;
  bool glu = false;
  bool bf16w = false;
  int m_tiles = 2;                                       // 1: 32-row L blocks (jobs)
  int l_block() const { return DQ_M * m_tiles; }
  int replays() const { return bf16w ? 1 : 2; }
  int k_chunks() const { return k / DQ_K_CHUNK; }
  int n_out() const { return glu ? DQ_N / 2 : DQ_N; } // y columns per panel
  uint32_t chunk_words() const { return bf16w ? DQ_N * DQ_K_CHUNK / 2 : kChunkWords; }
};
constexpr Shape kK2048{}, kK4096{.k = 4096}, kK512{.k = 512}, kGlu{.glu = true}, kAb{.bf16w = true};
constexpr Shape kK512M1{.k = 512, .m_tiles = 1}, kGluM1{.glu = true, .m_tiles = 1};

/// The app built with `s`'s knobs.
inline const char *app_name(const Shape &s) {
  if (s.m_tiles == 1 && s.glu && !s.bf16w && s.k == 2048) return "dqmm_glu_m1";
  if (s.m_tiles == 1 && !s.glu && !s.bf16w && s.k == 512) return "dqmm_k512_m1";
  if (s.m_tiles != 2) throw std::invalid_argument("dqmm: m_tiles 1 is glu K 2048 or K 512 only");
  if (s.bf16w && s.k == 2048) return "dqmm_ab";
  if (s.glu && s.k == 2048) return "dqmm_glu";
  if (!s.glu && !s.bf16w && s.k == 2048) return "dqmm";
  if (!s.glu && !s.bf16w && s.k == 4096) return "dqmm_k4096";
  if (!s.glu && !s.bf16w && s.k == 512) return "dqmm_k512";
  throw std::invalid_argument(std::format("dqmm: no app for K {} glu {} bf16w {}", s.k, s.glu, s.bf16w));
}

/// L rounded up to the 64-row L block of the projections
inline int padded_rows(int L) { return (L + 63) / 64 * 64; }

/// One item: L block `lb` of x and y (job `lb`'s rows) against rounds
/// [round, round + R), its weights `w`.
struct Item {
  int lb, round;
  Bind w;
};

inline void check(const Shape &s, int L, int N) {
  if (L <= 0 || N <= 0 || N % kRoundCols || N / kRoundCols < s.replays())
    throw std::invalid_argument(std::format("dqmm: L {} > 0, N {} a multiple of {}, at least {}", L, N, kRoundCols,
                                            kRoundCols * s.replays()));
}

/// The items of every L block of [L x N] (or of every job), in hand-out order.
inline std::vector<Item> items(const Shape &s, int blocks, int N, Bind w, bool job_args) {
  const int rounds = N / kRoundCols, R = s.replays();
  std::vector<Item> v;
  for (int lb = 0; lb < blocks; ++lb)
    for (int r = 0; r < rounds; r += R)
      v.push_back({lb, std::min(r, rounds - R), job_args ? Bind{w.arg + (unsigned)lb, w.byte_offset} : w});
  return v;
}

/// The transfers and waits of `work`. `one_panel`: every core of every
/// round takes the weights' first panel (bf16w's alpha | beta).
inline void send_items(launch::Rt &rt, const Shape &s, const std::vector<Item> &work, int N, Bind x, Bind y,
                       bool one_panel) {
  const uint32_t cw = s.chunk_words(), kc = s.k_chunks(), R = s.replays();
  const uint32_t lb_rows = s.l_block(), x_block = lb_rows * s.k / 2, y_row = (uint32_t)(N / DQ_N * s.n_out() / 2);
  const uint32_t round_w = DQ_ROWS * kc * cw, half_out = (uint32_t)s.n_out() / 2;
  std::vector<int> issued(DQ_COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) {
    const int c = (int)(i % DQ_COLS);
    const Item &it = work[i];
    const uint32_t bd = (uint32_t)(issued[c] % DQ_SLOTS) * 3;
    // the slot's last item (kSlots back on this column) is done when its y is
    if (issued[c]++ >= DQ_SLOTS)
      rt.npu_dma_wait({c, DmaDir::s2mm, DQ_SHIM_Y});
    shim_linear(rt, {c, DmaDir::mm2s, DQ_SHIM_X}, bd, x, (uint32_t)it.lb * x_block, x_block);
    // [round][K chunk][core]: the order the mem tile deals them out in; one_panel:
    // a chunk to every core in 2048-word pieces (D0 is 12 bits)
    if (one_panel)
      shim_copy(rt, {c, DmaDir::mm2s, DQ_SHIM_W}, bd + 1, it.w, 0, {kc, DQ_ROWS, cw / 2048, 2048}, {cw, 0, 2048, 1});
    else
      shim_copy(rt, {c, DmaDir::mm2s, DQ_SHIM_W}, bd + 1, it.w, (uint32_t)it.round * round_w, {R, kc, DQ_ROWS, cw},
                {round_w, cw, kc * cw, 1});
    // stream order: round and core (= panel), 64 rows, the panel's n_out columns
    shim_copy(rt, {c, DmaDir::s2mm, DQ_SHIM_Y}, bd + 2, y,
              (uint32_t)it.lb * lb_rows * y_row + (uint32_t)it.round * DQ_ROWS * half_out,
              {1, R * DQ_ROWS, lb_rows, half_out}, {0, half_out, y_row, 1}, true);
  }
  for (int c = 0; c < DQ_COLS; ++c)
    for (int i = std::max(0, issued[c] - DQ_SLOTS); i < issued[c]; ++i)
      rt.npu_dma_wait({c, DmaDir::s2mm, DQ_SHIM_Y});
}

/// y = x W^T: the projections (qkv, z, out, router, the shared expert).
inline void sequence(launch::Rt &rt, const Shape &s, int L, int N, Bind x, Bind w, Bind y) {
  check(s, L, N);
  if (s.m_tiles != 2)
    throw std::invalid_argument("dqmm::sequence: 64-row L blocks only");
  if (s.bf16w)
    throw std::invalid_argument("dqmm::sequence: bf16w is shared_panel");
  send_items(rt, s, items(s, padded_rows(L) / s.l_block(), N, w, false), N, x, y, false);
}

/// bf16w: y = x W^T for one 64-wide panel (alpha | beta), on every core:
/// y [L_pad][256] holds the panel once per core; its first 64 columns are y.
inline void shared_panel(launch::Rt &rt, int L, Bind x, Bind w, Bind y) {
  check(kAb, L, kRoundCols);
  send_items(rt, kAb, items(kAb, padded_rows(L) / kAb.l_block(), kRoundCols, w, false), kRoundCols, x, y, true);
}

/// The MoE's grouped work: job j is rows [l j, l j + l) of x and y (l = s.l_block(), 64 or 32) against
/// its own weights, kernel argument w.arg + j from byte w.byte_offset (an
/// expert: gate|up at 0, down at EXPERT_DOWN_AT). The engine points each job's
/// argument at its expert per run (npu_runlist::run(i).set_arg).
inline void jobs(launch::Rt &rt, const Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y) {
  check(s, s.l_block(), N);
  send_items(rt, s, items(s, n_jobs, N, w, true), N, x, y, false);
}

} // namespace dqmm
