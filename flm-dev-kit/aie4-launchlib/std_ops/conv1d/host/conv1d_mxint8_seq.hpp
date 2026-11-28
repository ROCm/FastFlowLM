//===- conv1d_mxint8_seq.hpp - the runtime sequence of the conv1d_mxint8 app --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = MXINT8(silu(conv1d([state; x]))) over D channels on all the cores
// (iron/conv1d_mxint8_design.py). The last STATE_ROWS rows of [state; x] go back as
// the new state (bf16). x [L][X_ROW_BYTES] bytes (q | k | v): a row is D / 32 MX36 units
// (4 x [E][8 int8], the same E; the y of dqmm_mxint8); y [L][Y_ROW_BYTES] bytes: a row is
// D / 32 OCP MXINT8 blocks [E8M0][32 int8] along the channels (the qkv row of
// gdn_prefill_mxint8); w [TAPS][D] bf16 (w[TAPS - 1] takes the newest row), state
// [STATE_ROWS][D] bf16. state_in can be state_out. The numbers come from
// conv1d_mxint8_params.hpp. The x and y offsets of a Bind count 32-bit words.
//
// The program has no once-only BD (w and st go to a core in each launch):
// metadata::rerun is true. Each launch is the same sequence.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/bind.hpp"
#include "conv1d_mxint8_params.hpp"

#include <array>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace conv1d_mxint8 {

using npu_utils::dma_dir;

using ::std_ops::BdBatch;

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  // L has no limit of its own. The x and y BDs count the rows in dimension D3, which has no size field
  // (the 12-bit size fields are D0 .. D2): the BD ends when its buffer length (32 bits) is done.
  if (L <= 0)
    throw std::invalid_argument(std::format("conv1d_mxint8: L {} is not 1 or more", L));
  const uint32_t n = (uint32_t)L;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (conv1d_mxint8_design.py).
  // The RTP words come before the first push (BdBatch): a core reads its word when its w and st are there.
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
      // One channel, two packet streams: w as [W / VEC][TAPS][VEC] and st (PKT_HDR), then the x rows (PKT_X).
      // An x band of a core is W / 32 units of 36 B = 9 W / 32 words.
      batch.copy(ch, bd + SHIM_BD_W, Dtype::bf16, w, at, {1, W / VEC, TAPS, VEC}, {0, VEC, D, 1}, false, true,
                 PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_STATE_IN, Dtype::bf16, state_in, at, {1, 1, STATE_ROWS, W}, {0, 0, D, 1}, false,
                 true, PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_X, Dtype::word, x, at / 32 * X_UNIT_BYTES / 4, {n, 1, 1, W / 32 * X_UNIT_BYTES / 4},
                 {X_ROW_BYTES / 4, 0, 0, 1}, false, true, PKT_X[k]);
    }
    // The units of the 4 cores in turn. y: one run of CORES bands a row (U words a band).
    // state_out: [row][piece][core][U words]; piece 0 = words [0, U) of the row of a core, piece 1 = [W / 2 - U, W / 2).
    const uint32_t U = (uint32_t)COL_Y_WORDS[c];
    const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_Y};
    batch.copy(ch, SHIM_BD_Y, Dtype::word, y, (uint32_t)COL_BASE[c] / 32 * MX_BLOCK_BYTES / 4, {n, 1, 1, CORES * U},
               {Y_ROW_BYTES / 4, 0, 0, 1});
    batch.copy(ch, SHIM_BD_STATE_OUT, Dtype::word, state_out, (uint32_t)COL_BASE[c] / 2, {STATE_ROWS, 2, CORES, U},
               {D / 2, W / 2 - U, W / 2, 1}, true);
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
}

/// sequence as an op of an app (program conv1d_mxint8/conv1d_mxint8).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out)
      : npu_metadata("conv1d_mxint8/conv1d_mxint8", seq_gen), L(L), x(x), w(w), state_in(state_in), y(y), state_out(state_out) { rerun = true; }
  int L;
  Bind x, w, state_in, y, state_out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.w, self.state_in, self.y, self.state_out);
  }
};

} // namespace conv1d_mxint8
