//===- conv1d_seq.hpp - the runtime sequence of the conv1d app --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = silu(conv1d([state; x])) over D channels on all the cores
// (iron/conv1d_design.py). The last STATE_ROWS rows of [state; x] go back as
// the new state. x, y [L][D] bf16 (q | k | v), w [TAPS][D] bf16 (w[TAPS - 1]
// takes the newest row), state [STATE_ROWS][D] bf16. state_in can be
// state_out. The numbers come from conv1d_params.hpp.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "conv1d_params.hpp"

#include <format>
#include <string>

namespace conv1d {

using npu_utils::dma_dir;

// Shim BD ids. BDs 0..15 report on Control32 channel 0, BDs 16..31 on
// channel 1: MM2S 0, 1 and S2MM 0 use bank 0, MM2S 2, 3 and S2MM 1 bank 1.
inline constexpr uint32_t BD_BANK = 16;
inline constexpr uint32_t BD_W = 0, BD_STATE_IN = 1, BD_X = 2, BDS_MM2S = 3; // + BDS_MM2S for the 2nd channel
inline constexpr uint32_t BD_Y = 2 * BDS_MM2S, BD_STATE_OUT = BD_Y + 1;

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  if (L <= 0 || L > MAX_ROWS)
    throw std::invalid_argument(std::format("conv1d: L {} is not 1..{}", L, MAX_ROWS));
  const uint32_t n = (uint32_t)L;
  for (int c = 0; c < COLS; ++c) {
    const uint32_t W = (uint32_t)COL_WIDTH[c];
    for (int k = 0; k < CORES; ++k) {
      const uint32_t bd = (k / 2) * BD_BANK + (k % 2) * BDS_MM2S, at = (uint32_t)(COL_BASE[c] + k * COL_WIDTH[c]);
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_CORE0 + k};
      shim_copy(seq, ch, bd + BD_W, Dtype::bf16, w, at, {1, 1, TAPS, W}, {0, 0, D, 1});
      shim_copy(seq, ch, bd + BD_STATE_IN, Dtype::bf16, state_in, at, {1, 1, STATE_ROWS, W}, {0, 0, D, 1});
      shim_copy(seq, ch, bd + BD_X, Dtype::bf16, x, at, {1, 1, n, W}, {0, 0, D, 1});
    }
    // The rows of a pair side by side: 2 W channels of each row
    for (int p = 0; p < CORES / 2; ++p) {
      const uint32_t bd = p * BD_BANK, at = (uint32_t)(COL_BASE[c] + 2 * p * COL_WIDTH[c]);
      const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_PAIR0 + p};
      shim_copy(seq, ch, bd + BD_Y, Dtype::bf16, y, at, {1, 1, n, 2 * W}, {0, 0, D, 1});
      shim_copy(seq, ch, bd + BD_STATE_OUT, Dtype::bf16, state_out, at, {1, 1, STATE_ROWS, 2 * W}, {0, 0, D, 1},
                true);
    }
  }
  // The RTPs after the data BDs: the DDR latency overlaps these writes.
  for (int c = 0; c < COLS; ++c)
    for (int k = 0; k < CORES; ++k) {
      seq.npu_rtp_write(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_ROW_COUNT, L);
      seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);
    }
  for (int c = 0; c < COLS; ++c)
    for (int p = 0; p < CORES / 2; ++p)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_PAIR0 + p});
}

/// sequence as an op of an app (program conv1d/conv1d).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out)
      : npu_metadata("conv1d/conv1d", seq_gen), L(L), x(x), w(w), state_in(state_in), y(y), state_out(state_out) {}
  int L;
  Bind x, w, state_in, y, state_out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.w, self.state_in, self.y, self.state_out);
  }
};

} // namespace conv1d
