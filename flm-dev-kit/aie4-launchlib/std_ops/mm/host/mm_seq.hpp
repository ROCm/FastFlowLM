//===- mm_seq.hpp - the mm apps' runtime sequences ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = x W^T on all 12 cores (kernel/mm_design.h), K and GLU a program's knobs
// (Shape; app_name(shape) names the program). Buffers:
//
//   x   [L_pad][K] bf16, L_pad = L rounded up to 64 MM_W_REPLAYS rows; rows past L are read
//   wb  [N / 64][K / 256][8][64][32] bf16 (the dequant app's output: [panel][K chunk][MMAC order])
//   y   [L_pad][N n_out / 64] bf16 (glu: h, 32 per 64-row panel); rows past L are written
//
// Items are (round, L group): a round's 4 panels against MM_W_REPLAYS 64-row L
// blocks; the shim sends x in the order the cores eat it ([L block][K chunk][64
// rows][256]). Shared (mm, mm_k4096, mm_glu, mm_k512): x only on column 0's shim, its
// mem tile feeding all 12 cores; an item is 3 rounds, column c taking round 3 t + c
// (the last round again when past the end), so the columns move in step. *_cols:
// items go to the columns in turn, each with its own x. kSlots items in flight per
// column (3 shim BDs each: x, W, y). When L_pad / 64 is not a multiple of
// MM_W_REPLAYS, the last group of a round starts early and recomputes L blocks of
// the one before it: the same bytes to the same place.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "dqmm_design.h"
#include "mm_design.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm {

using npu_utils::dma_dir;
constexpr int kRoundCols = DQ_N * DQ_ROWS;                // output features per round
constexpr int kGroupRows = DQ_M * 2 * MM_W_REPLAYS;       // L rows per W fill
constexpr uint32_t kWbChunkWords = DQ_N * DQ_K_CHUNK / 2; // a bf16 W chunk

/// One program's knobs: K, GLU.
struct Shape {
  int k = 2048;
  bool glu = false;
  int n_out() const { return glu ? DQ_N / 2 : DQ_N; } // y columns per panel
};
constexpr Shape kK2048{}, kK4096{.k = 4096}, kK512{.k = 512}, kGlu{.glu = true};

/// The program built with `s`'s knobs; `shared` false: x through every column
/// (better when N has few rounds: shared x runs rounds 3 at a time, one a column).
inline std::string app_name(const Shape &s, bool shared = true) {
  std::string name;
  if (!s.glu && s.k == 2048) name = "mm";
  else if (s.glu && s.k == 2048) name = "mm_glu";
  else if (!s.glu && s.k == 4096 && shared) name = "mm_k4096";
  else if (!s.glu && s.k == 512) name = "mm_k512";
  else throw std::invalid_argument(std::format("mm: no program for K {} glu {} shared {}", s.k, s.glu, shared));
  return shared ? name : name + "_cols";
}

/// L rounded up to an L group
inline int padded_rows(int L) { return (L + kGroupRows - 1) / kGroupRows * kGroupRows; }

/// y = x wb^T; `shared`: x through column 0 for every column (else mm_cols).
inline void sequence(npu_utils::npu_sequence &seq, const Shape &s, int L, int N, Bind x, Bind wb, Bind y,
                     bool shared) {
  if (L <= 0 || N <= 0 || N % kRoundCols)
    throw std::invalid_argument(std::format("mm: L {} > 0, N {} a multiple of {}", L, N, kRoundCols));
  const int blocks = padded_rows(L) / (DQ_M * 2), rounds = N / kRoundCols;
  const uint32_t k_chunks = (uint32_t)s.k / DQ_K_CHUNK, x_row = (uint32_t)s.k / 2, x_chunk = DQ_K_CHUNK / 2;
  const uint32_t lb_rows = DQ_M * 2, panel = k_chunks * kWbChunkWords;
  const uint32_t half_out = (uint32_t)s.n_out() / 2, y_row = (uint32_t)(N / DQ_N) * half_out;
  std::vector<int> issued(DQ_COLS, 0);
  const int round_step = shared ? DQ_COLS : 1;
  int item = 0;
  for (int first_round = 0; first_round < rounds; first_round += round_step)
    for (int group = 0; group < blocks; group += MM_W_REPLAYS, ++item) {
      const int lb = std::min(group, blocks - MM_W_REPLAYS);
      for (int c = shared ? 0 : item % DQ_COLS; c < (shared ? DQ_COLS : item % DQ_COLS + 1); ++c) {
        const int round = std::min(first_round + (shared ? c : 0), rounds - 1);
        const uint32_t bd = (uint32_t)(issued[c] % MM_SLOTS) * 3;
        // the slot's last item (kSlots back on this column) is done when its y is
        if (issued[c]++ >= MM_SLOTS)
          seq.npu_dma_wait({c, dma_dir::s2mm, DQ_SHIM_Y});
        // x in core order: L block, K chunk, 64 rows of 256
        if (!shared || c == 0)
          shim_copy(seq, {c, dma_dir::mm2s, DQ_SHIM_X}, bd, x, (uint32_t)lb * lb_rows * x_row,
                    {MM_W_REPLAYS, k_chunks, lb_rows, x_chunk}, {lb_rows * x_row, x_chunk, x_row, 1});
        shim_linear(seq, {c, dma_dir::mm2s, DQ_SHIM_W}, bd + 1, wb, (uint32_t)round * DQ_ROWS * panel,
                    DQ_ROWS * panel);
        // stream order: L block, core (= panel), 64 rows, the panel's n_out columns
        shim_copy(seq, {c, dma_dir::s2mm, DQ_SHIM_Y}, bd + 2, y,
                  (uint32_t)lb * lb_rows * y_row + (uint32_t)round * DQ_ROWS * half_out,
                  {MM_W_REPLAYS, DQ_ROWS, lb_rows, half_out}, {lb_rows * y_row, half_out, y_row, 1}, true);
      }
    }
  for (int c = 0; c < DQ_COLS; ++c)
    for (int i = std::max(0, issued[c] - MM_SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, DQ_SHIM_Y});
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
