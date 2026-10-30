//===- mm_seq.hpp - the mm apps' runtime sequences ---------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = x W^T, K 2048, on all 12 cores (kernel/mm_design.h). Buffers:
//
//   x   [L_pad][2048] bf16, L_pad = L rounded up to 64 MM_W_REPLAYS rows; rows past L are read
//   wb  [N / 64][8][8][64][32] bf16 (the dequant app's output: [panel][K chunk][MMAC order])
//   y   [L_pad][N] bf16; rows past L are written
//
// Items are (round, L group): a round's 4 panels (1 MB of W) against
// MM_W_REPLAYS 64-row L blocks. mm_cols: items go to the columns in turn, each
// with its own x. mm (shared): x only on column 0's shim, its mem tile feeding
// all 12 cores; an item is 3 rounds, column c taking round 3 t + c (the last
// round again when past the end), so the columns move in step. kSlots items in
// flight per column (3 shim BDs each: x, W, y). When L_pad / 64 is not a
// multiple of MM_W_REPLAYS, the last group of a round starts early and
// recomputes L blocks of the one before it: the same bytes to the same place.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "dqmm_design.h"
#include "mm_design.h"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <vector>

namespace mm {

using npu_utils::dma_dir;
constexpr int kRoundCols = DQ_N * DQ_ROWS;                // output features per round
constexpr int kK = 2048;                                  // mm's K
constexpr int kGroupRows = DQ_M * 2 * MM_W_REPLAYS;       // L rows per W fill
constexpr uint32_t kWbChunkWords = DQ_N * DQ_K_CHUNK / 2; // a bf16 W chunk

/// L rounded up to an L group
inline int padded_rows(int L) { return (L + kGroupRows - 1) / kGroupRows * kGroupRows; }

/// y = x wb^T, x [L_pad][2048]; `shared`: program mm (else mm_cols).
inline void sequence(npu_utils::npu_sequence &seq, int L, int N, Bind x, Bind wb, Bind y, bool shared) {
  if (L <= 0 || N <= 0 || N % kRoundCols)
    throw std::invalid_argument(std::format("mm: L {} > 0, N {} a multiple of {}", L, N, kRoundCols));
  const int blocks = padded_rows(L) / (DQ_M * 2), rounds = N / kRoundCols;
  const uint32_t x_block = DQ_M * 2 * kK / 2, panel = kK / DQ_K_CHUNK * kWbChunkWords, y_row = (uint32_t)N / 2;
  const uint32_t half_out = DQ_N / 2;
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
        if (!shared || c == 0)
          shim_linear(seq, {c, dma_dir::mm2s, DQ_SHIM_X}, bd, x, (uint32_t)lb * x_block, MM_W_REPLAYS * x_block);
        shim_linear(seq, {c, dma_dir::mm2s, DQ_SHIM_W}, bd + 1, wb, (uint32_t)round * DQ_ROWS * panel,
                    DQ_ROWS * panel);
        // stream order: L block, core (= panel), 64 rows, the panel's 64 columns
        shim_copy(seq, {c, dma_dir::s2mm, DQ_SHIM_Y}, bd + 2, y,
                  (uint32_t)lb * DQ_M * 2 * y_row + (uint32_t)round * DQ_ROWS * half_out,
                  {MM_W_REPLAYS, DQ_ROWS, DQ_M * 2, half_out}, {DQ_M * 2 * y_row, half_out, y_row, 1}, true);
      }
    }
  for (int c = 0; c < DQ_COLS; ++c)
    for (int i = std::max(0, issued[c] - MM_SLOTS); i < issued[c]; ++i)
      seq.npu_dma_wait({c, dma_dir::s2mm, DQ_SHIM_Y});
}

/// sequence as an app's op (program mm/mm, not shared: mm/mm_cols).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int N, Bind x, Bind wb, Bind y, bool shared = true)
      : npu_metadata(shared ? "mm/mm" : "mm/mm_cols", seq_gen), L(L), N(N), x(x), wb(wb), y(y),
        shared(shared) {}
  int L, N;
  Bind x, wb, y;
  bool shared;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.N, op.x, op.wb, op.y, op.shared);
  }
};

} // namespace mm
