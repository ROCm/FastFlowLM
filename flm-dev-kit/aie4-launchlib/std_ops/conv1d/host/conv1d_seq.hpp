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
// The program has no once-only BD (w goes through the ring of a core in each
// launch): metadata::rerun can be true. Each launch is the same sequence.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/bind.hpp"
#include "conv1d_params.hpp"

#include <array>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace conv1d {

using npu_utils::dma_dir;

using ::std_ops::BdBatch;

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  // L has no limit of its own. The x and y BDs count the rows in dimension D3, which has no size field
  // (the 12-bit size fields are D0 .. D2): the BD ends when its buffer length (32 bits) is done.
  if (L <= 0)
    throw std::invalid_argument(std::format("conv1d: L {} is not 1 or more", L));
  const uint32_t n = (uint32_t)L;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (conv1d_design.py).
  // The RTP words come before the first push (BdBatch): a core reads its word when its w rows are there.
  // One emit a column: column 0 starts early. One emit for all columns: L 2048 +5..10 us (2026-11-18 A/B).
  BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c)
    for (int k = 0; k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_ROW_COUNT), n);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t W = (uint32_t)COL_WIDTH[c];
    for (int k = 0; k < CORES; ++k) {
      const uint32_t bd = SHIM_BD_BANK * (k / 2) + SHIM_BDS_MM2S * (k % 2), at = (uint32_t)(COL_BASE[c] + k * COL_WIDTH[c]);
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_CORE0 + k};
      // w goes in first, as [W / VEC][TAPS][VEC]: TAPS rows of the ring (the kernel copies them)
      batch.copy(ch, bd + SHIM_BD_W, Dtype::bf16, w, at, {1, W / VEC, TAPS, VEC}, {0, VEC, D, 1});
      batch.copy(ch, bd + SHIM_BD_STATE_IN, Dtype::bf16, state_in, at, {1, 1, STATE_ROWS, W}, {0, 0, D, 1});
      batch.copy(ch, bd + SHIM_BD_X, Dtype::bf16, x, at, {n, 1, 1, W}, {D, 0, 0, 1});
    }
    // The rows of the 4 cores side by side: one run of CORES W channels a row
    const uint32_t at = (uint32_t)COL_BASE[c];
    const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_Y};
    batch.copy(ch, SHIM_BD_Y, Dtype::bf16, y, at, {n, 1, 1, CORES * W}, {D, 0, 0, 1});
    batch.copy(ch, SHIM_BD_STATE_OUT, Dtype::bf16, state_out, at, {1, 1, STATE_ROWS, CORES * W}, {0, 0, D, 1}, true);
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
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
