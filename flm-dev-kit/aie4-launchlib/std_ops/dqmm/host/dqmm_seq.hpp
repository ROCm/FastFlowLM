//===- dqmm_seq.hpp - the dqmm apps' runtime sequences -----------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[L x N] = x[L x K] W^T on all 12 cores (iron/dqmm_design.py). Buffers:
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
// An app per kernel binary (the knobs): app_name(shape) names it. The
// generated headers (gen/<app>_params.hpp) give the numbers; the numbers
// that all apps share come from namespace dqmm.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "dqmm_params.hpp"
#include "dqmm_ab_params.hpp"
#include "dqmm_glu_params.hpp"
#include "dqmm_glu_m1_params.hpp"
#include "dqmm_k4096_params.hpp"
#include "dqmm_k512_params.hpp"
#include "dqmm_k512_m1_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <vector>

namespace dqmm {

using npu_utils::dma_dir;
constexpr int kRoundCols = ROUND_COLS; // output features per round

/// One app's knobs (its kernel binary): K, GLU, bf16 weights.
struct Shape {
  int k = K_TOTAL;
  bool glu = false;
  bool bf16w = false;
  int m_tiles = M_TILES;                                 // 1: 32-row L blocks (jobs)
  const char *app = PROGRAM;
  int l_block() const { return M * m_tiles; }
  int replays() const { return bf16w ? 1 : 2; }
  int k_chunks() const { return k / K_CHUNK; }
  int n_out() const { return glu ? N_TILE / 2 : N_TILE; } // y columns per panel
  uint32_t chunk_words() const { return bf16w ? N_TILE * K_CHUNK / 2 : CHUNK_WORDS; }
};

/// The knobs of the app with the numbers of namespace P.
#define DQMM_SHAPE(P) Shape{P::K_TOTAL, P::GLU != 0, P::BF16W != 0, P::M_TILES, P::PROGRAM}
constexpr Shape kK2048 = DQMM_SHAPE(dqmm), kK4096 = DQMM_SHAPE(dqmm_k4096), kK512 = DQMM_SHAPE(dqmm_k512);
constexpr Shape kGlu = DQMM_SHAPE(dqmm_glu), kAb = DQMM_SHAPE(dqmm_ab);
constexpr Shape kK512M1 = DQMM_SHAPE(dqmm_k512_m1), kGluM1 = DQMM_SHAPE(dqmm_glu_m1);
#undef DQMM_SHAPE

/// The app built with `s`'s knobs.
inline const char *app_name(const Shape &s) {
  for (const Shape &a : {kK2048, kK4096, kK512, kGlu, kAb, kK512M1, kGluM1})
    if (a.k == s.k && a.glu == s.glu && a.bf16w == s.bf16w && a.m_tiles == s.m_tiles)
      return a.app;
  throw std::invalid_argument(
      std::format("dqmm: no app for K {} glu {} bf16w {} m_tiles {}", s.k, s.glu, s.bf16w, s.m_tiles));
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
inline void send_items(npu_utils::npu_sequence &seq, const Shape &s, const std::vector<Item> &work, int N, Bind x, Bind y,
                       bool one_panel) {
  const uint32_t cw = s.chunk_words(), kc = s.k_chunks(), R = s.replays();
  const uint32_t lb_rows = s.l_block(), x_block = lb_rows * s.k / 2, y_row = (uint32_t)(N / N_TILE * s.n_out() / 2);
  const uint32_t round_w = ROWS * kc * cw, half_out = (uint32_t)s.n_out() / 2;
  std::vector<int> issued(COLS, 0);
  for (size_t i = 0; i < work.size(); ++i) {
    const int c = (int)(i % COLS);
    const Item &it = work[i];
    const uint32_t bd = (uint32_t)(issued[c] % SLOTS) * 3;
    // the slot's last item (SLOTS back on this column) is done when its y is
    if (issued[c]++ >= SLOTS)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
    shim_linear(seq, {c, dma_dir::mm2s, SHIM_X}, bd, x, (uint32_t)it.lb * x_block, x_block);
    // [round][K chunk][core]: the order the mem tile deals them out in; one_panel:
    // a chunk to every core in 2048-word pieces (D0 is 12 bits)
    if (one_panel)
      shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, it.w, 0, {kc, ROWS, cw / 2048, 2048}, {cw, 0, 2048, 1});
    else
      shim_copy(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, it.w, (uint32_t)it.round * round_w, {R, kc, ROWS, cw},
                {round_w, cw, kc * cw, 1});
    // stream order: round and core (= panel), 64 rows, the panel's n_out columns
    shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y,
              (uint32_t)it.lb * lb_rows * y_row + (uint32_t)it.round * ROWS * half_out,
              {1, R * ROWS, lb_rows, half_out}, {0, half_out, y_row, 1}, true);
  }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

/// y = x W^T: the projections (qkv, z, out, router, the shared expert).
inline void sequence(npu_utils::npu_sequence &seq, const Shape &s, int L, int N, Bind x, Bind w, Bind y) {
  check(s, L, N);
  if (s.m_tiles != 2)
    throw std::invalid_argument("dqmm::sequence: 64-row L blocks only");
  if (s.bf16w)
    throw std::invalid_argument("dqmm::sequence: bf16w is shared_panel");
  send_items(seq, s, items(s, padded_rows(L) / s.l_block(), N, w, false), N, x, y, false);
}

/// bf16w: y = x W^T for one 64-wide panel (alpha | beta), on every core:
/// y [L_pad][256] holds the panel once per core; its first 64 columns are y.
inline void shared_panel(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind y) {
  check(kAb, L, kRoundCols);
  send_items(seq, kAb, items(kAb, padded_rows(L) / kAb.l_block(), kRoundCols, w, false), kRoundCols, x, y, true);
}

/// The MoE's grouped work: job j is rows [l j, l j + l) of x and y (l = s.l_block(), 64 or 32) against
/// its own weights, buffer w.arg + j of the call from byte w.byte_offset (an
/// expert: gate|up at 0, down at EXPERT_DOWN_AT). The engine passes each job's
/// expert as that buffer (npu_dynamic_list::add).
inline void jobs(npu_utils::npu_sequence &seq, const Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y) {
  check(s, s.l_block(), N);
  send_items(seq, s, items(s, n_jobs, N, w, true), N, x, y, false);
}

/// sequence as an app's op (program dqmm/app_name(s)).
struct metadata : npu_utils::npu_metadata {
  metadata(const Shape &s, int L, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm/") + app_name(s), seq_gen), s(s), L(L), N(N), x(x), w(w), y(y) {}
  Shape s;
  int L, N;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.s, op.L, op.N, op.x, op.w, op.y);
  }
};

/// shared_panel as an app's op (program dqmm/dqmm_ab).
struct panel_metadata : npu_utils::npu_metadata {
  panel_metadata(int L, Bind x, Bind w, Bind y) : npu_metadata(std::string("dqmm/") + app_name(kAb), seq_gen), L(L), x(x), w(w), y(y) {}
  int L;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const panel_metadata &op = npu_utils::metadata_cast<panel_metadata>(meta);
    shared_panel(seq, op.L, op.x, op.w, op.y);
  }
};

/// jobs as an app's op (program dqmm/app_name(s)): a dynamic app of the batched MoE.
struct jobs_metadata : npu_utils::npu_metadata {
  jobs_metadata(const Shape &s, int n_jobs, int N, Bind x, Bind w, Bind y)
      : npu_metadata(std::string("dqmm/") + app_name(s), seq_gen), s(s), n_jobs(n_jobs), N(N), x(x), w(w), y(y) {}
  Shape s;
  int n_jobs, N;
  Bind x, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const jobs_metadata &op = npu_utils::metadata_cast<jobs_metadata>(meta);
    jobs(seq, op.s, op.n_jobs, op.N, op.x, op.w, op.y);
  }
};

} // namespace dqmm
