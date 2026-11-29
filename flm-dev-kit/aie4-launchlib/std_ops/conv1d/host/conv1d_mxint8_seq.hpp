//===- conv1d_mxint8_seq.hpp - the runtime sequence of the conv1d_mxint8 app --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = MXINT8(silu(conv1d([state; x]))) over D channels on all the cores
// (iron/conv1d_mxint8_design.py). When valid == 0 (or valid == L), all L rows run and
// the last STATE_ROWS rows of [state; x] go out as state_out (bf16). When 0 < valid < L,
// min(L, ceil(valid / 32) * 32) rows of y are produced (for 32-row GDN chunks)
// and state_out is captured at row valid of [state; x] directly on the NPU.
// Static runlists built once for a fixed chunk length keep valid = 0 (all 4 shim
// MM2S channels feed the 4 cores); dynamic runlists can pass runtime valid.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/bind.hpp"
#include "conv1d_mxint8_params.hpp"

#include <algorithm>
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

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out,
                     int valid = 0) {
  if (L <= 0)
    throw std::invalid_argument(std::format("conv1d_mxint8: L {} is not 1 or more", L));
  const int v = valid ? valid : L;
  if (v <= 0 || v > L)
    throw std::invalid_argument(std::format("conv1d_mxint8: valid {} out of range 1..{}", valid, L));
  const uint32_t n = (uint32_t)(v < L ? std::min(L, (v + 31) / 32 * 32) : L);
  BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c)
    for (int k = 0; k < CORES; ++k) {
      const std::string rtp_name = std::format("{}_{}_{}", RTP_BUF_NAME, c, k);
      batch.write(seq.buffer_addr(rtp_name, RTP_IDX_ROW_COUNT), n);
      batch.write(seq.buffer_addr(rtp_name, RTP_IDX_VALID), (uint32_t)v);
    }
  for (int c = 0; c < COLS; ++c) {
    const uint32_t W = (uint32_t)COL_WIDTH[c];
    for (int k = 0; k < CORES; ++k) {
      const uint32_t bd = SHIM_BD_BANK * (k / 2) + SHIM_BDS_MM2S * (k % 2),
                     at = (uint32_t)(COL_BASE[c] + k * COL_WIDTH[c]);
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_CORE0 + k};
      batch.copy(ch, bd + SHIM_BD_W, Dtype::bf16, w, at, {1, W / VEC, TAPS, VEC}, {0, VEC, D, 1}, false, true,
                 PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_STATE_IN, Dtype::bf16, state_in, at, {1, 1, STATE_ROWS, W}, {0, 0, D, 1}, false,
                 true, PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_X, Dtype::word, x, at / 32 * X_UNIT_BYTES / 4, {n, 1, 1, W / 32 * X_UNIT_BYTES / 4},
                 {X_ROW_BYTES / 4, 0, 0, 1}, false, true, PKT_X[k]);
    }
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

struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out, int valid = 0)
      : npu_metadata(std::string(PKG_NAME) + "/conv1d_mxint8", seq_gen), L(L), valid(valid), x(x), w(w),
        state_in(state_in), y(y), state_out(state_out) {
    rerun = true;
  }
  int L, valid;
  Bind x, w, state_in, y, state_out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.w, self.state_in, self.y, self.state_out, self.valid);
  }
};

} // namespace conv1d_mxint8
