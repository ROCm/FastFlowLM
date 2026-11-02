//===- mm_seq.hpp - the mm apps' runtime sequences ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = x W^T on all 12 cores (iron/mm_design.py). K and GLU are the knobs of a
// program (Shape); app_name(shape, shared) names the program. Buffers:
//
//   x   [L_pad][K] bf16, L_pad = L rounded up to GROUP_ROWS; rows past L are read
//   wb  [N / 64][K / 256][8][64][32] bf16 (the output of dequant: [panel][K chunk][MMAC order])
//   y   [L_pad][N n_out / 64] bf16 (glu: h, 32 per 64-row panel); rows past L are written
//
// Items are (round, L group): the 4 panels of a round against W_REPLAYS L
// blocks. The shim sends x in the order of the cores ([L block][K chunk][64
// rows][256]). Shared (mm, mm_k4096, mm_glu, mm_k512): x goes only through the
// shim of column 0; its mem tile feeds all 12 cores. An item is then 3 rounds:
// column c takes round 3 t + c (the last round again when past the end), so
// the columns move in step. *_cols: the items go to the columns in turn, each
// with its own x. SLOTS items in flight per column (3 shim BDs each: x, W,
// y). When L_pad / 64 is not a multiple of W_REPLAYS, the last group of a
// round starts early and recomputes L blocks of the one before it: the same
// bytes to the same place.
//
// The generated headers (gen/<app>_params.hpp) give the numbers; the numbers
// that all apps share come from namespace mm.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mm_params.hpp"
#include "mm_cols_params.hpp"
#include "mm_glu_params.hpp"
#include "mm_glu_cols_params.hpp"
#include "mm_k4096_params.hpp"
#include "mm_k512_params.hpp"
#include "mm_k512_cols_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

using npu_utils::dma_dir;
constexpr int kRoundCols = ROUND_COLS; // output features per round
constexpr int kGroupRows = GROUP_ROWS; // L rows per W fill

/// One program's knobs: K, GLU.
struct Shape {
  int k = K_TOTAL;
  bool glu = false;
  int n_out() const { return glu ? N_TILE / 2 : N_TILE; } // y columns per panel
};
constexpr Shape kK2048{mm::K_TOTAL}, kK4096{mm_k4096::K_TOTAL}, kK512{mm_k512::K_TOTAL},
    kGlu{mm_glu::K_TOTAL, true};

/// A program: its knobs and its name.
struct Program {
  int k;
  bool glu, shared;
  const char *name;
};
#define MM_PROGRAM(P) Program{P::K_TOTAL, P::GLU != 0, P::SHARED != 0, P::PROGRAM}
constexpr Program kPrograms[] = {MM_PROGRAM(mm),          MM_PROGRAM(mm_cols), MM_PROGRAM(mm_k4096),
                                 MM_PROGRAM(mm_glu),      MM_PROGRAM(mm_glu_cols), MM_PROGRAM(mm_k512),
                                 MM_PROGRAM(mm_k512_cols)};
#undef MM_PROGRAM

/// The program built with `s`'s knobs; `shared` false: x through every column
/// (better when N has few rounds: shared x runs rounds 3 at a time, one a column).
inline std::string app_name(const Shape &s, bool shared = true) {
  for (const Program &p : kPrograms)
    if (p.k == s.k && p.glu == s.glu && p.shared == shared)
      return p.name;
  throw std::invalid_argument(std::format("mm: no program for K {} glu {} shared {}", s.k, s.glu, shared));
}

/// L rounded up to an L group
inline int padded_rows(int L) { return (L + kGroupRows - 1) / kGroupRows * kGroupRows; }

/// y = x wb^T; `shared`: x through column 0 for every column (else *_cols).
inline void sequence(npu_utils::npu_sequence &seq, const Shape &s, int L, int N, Bind x, Bind wb, Bind y,
                     bool shared) {
  if (L <= 0 || N <= 0 || N % kRoundCols)
    throw std::invalid_argument(std::format("mm: L {} > 0, N {} a multiple of {}", L, N, kRoundCols));
  const int blocks = padded_rows(L) / L_BLOCK, rounds = N / kRoundCols;
  const uint32_t k_chunks = (uint32_t)s.k / K_CHUNK, x_row = (uint32_t)s.k / 2, x_chunk = K_CHUNK / 2;
  const uint32_t lb_rows = L_BLOCK, panel = k_chunks * WB_CHUNK_WORDS;
  const uint32_t half_out = (uint32_t)s.n_out() / 2, y_row = (uint32_t)(N / N_TILE) * half_out;
  std::vector<int> issued(COLS, 0);
  const int round_step = shared ? COLS : 1;
  int item = 0;
  for (int first_round = 0; first_round < rounds; first_round += round_step)
    for (int group = 0; group < blocks; group += W_REPLAYS, ++item) {
      const int lb = std::min(group, blocks - W_REPLAYS);
      for (int c = shared ? 0 : item % COLS; c < (shared ? COLS : item % COLS + 1); ++c) {
        const int round = std::min(first_round + (shared ? c : 0), rounds - 1);
        const uint32_t bd = (uint32_t)(issued[c] % SLOTS) * 3;
        // the last item of the slot (SLOTS back on this column) is done when its y is
        if (issued[c]++ >= SLOTS)
          seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
        // x in the order of the cores: L block, K chunk, 64 rows of 256
        if (!shared || c == 0)
          shim_copy(seq, {c, dma_dir::mm2s, SHIM_X}, bd, x, (uint32_t)lb * lb_rows * x_row,
                    {W_REPLAYS, k_chunks, lb_rows, x_chunk}, {lb_rows * x_row, x_chunk, x_row, 1});
        shim_linear(seq, {c, dma_dir::mm2s, SHIM_W}, bd + 1, wb, (uint32_t)round * ROWS * panel, ROWS * panel);
        // stream order: L block, core (= panel), 64 rows, the n_out columns of the panel
        shim_copy(seq, {c, dma_dir::s2mm, SHIM_Y}, bd + 2, y,
                  (uint32_t)lb * lb_rows * y_row + (uint32_t)round * ROWS * half_out,
                  {W_REPLAYS, ROWS, lb_rows, half_out}, {lb_rows * y_row, half_out, y_row, 1}, true);
      }
    }
  for (int c = 0; c < COLS; ++c)
    for (int i = std::max(0, issued[c] - SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
}

/// sequence as an app's op (program mm/app_name(s, shared)).
struct metadata : npu_utils::npu_metadata {
  metadata(const Shape &s, int L, int N, Bind x, Bind wb, Bind y, bool shared = true)
      : npu_metadata("mm/" + app_name(s, shared), seq_gen), s(s), L(L), N(N), x(x), wb(wb), y(y), shared(shared) {}
  Shape s;
  int L, N;
  Bind x, wb, y;
  bool shared;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.s, op.L, op.N, op.x, op.wb, op.y, op.shared);
  }
};

} // namespace mm
