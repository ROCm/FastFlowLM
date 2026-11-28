//===- rms_add_seq.hpp - the runtime sequence of rms_add ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// rms_add over L rows on up to COLS * CORES cores (iron/rms_add_design.py).
// All bf16, rows packed:
//   x [L][D], r [L][D], w [D]
//   out [2][L][D]: out[0] = y = rmsnorm(x + r) w, out[1] = h = x + r
//   (L = 1: the y row, then the h row; the final norm is L = 1)
// The rows go in groups of CORES, one row per core of a column. The groups
// are split over the columns as equally as possible.
//
// L has no limit of its own. Each column has 5 BDs of one run each (w, x, r, y rows, h rows): the x, r, y and h
// BDs are linear (a 32-bit buffer length, no 12-bit size field, no step). The y rows and the h rows go on two shim
// S2MM channels, so no BD has the step of L rows between y and h (a step has 22 bits of words: L 4095 at D 2048).
// The only hardware limit: the byte offset of a BD is 32 bits (the h plane of the last column starts at
// (L + first row) D 2 bytes: L about 628000 at D 2048).
//
// All offsets, sizes and strides count bf16 elements. The numbers come from
// rms_add_params.hpp (made by iron/rms_add_design.py, read-only).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "rms_add_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace rms_add {

using npu_utils::dma_dir;

/// The rows [first, first + count) of a column.
struct Range {
  int first = 0, count = 0;
};

/// The rows of column c, of L rows.
inline Range column_rows(int L, int c) {
  const int groups = (L + CORES - 1) / CORES;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(L, g0 * CORES);
  return {first, std::min(L, (g0 + gn) * CORES) - first};
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind out) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_add: L {} out of range", L));
  // The byte offset of a BD is 32 bits: the h plane of the last column (the largest offset) starts 2 (L + first) D bytes in.
  if (2 * ((uint64_t)L + column_rows(L, COLS - 1).first) * D > 0xffffffffull)
    throw std::invalid_argument(std::format("rms_add: L {} is too large (32-bit BD byte offset: {} rows at most)", L,
                                            0x7fffffffull / D * 3 / 5));
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0
  // (rms_add_design.py). A launch is the same sequence each time (no once-only BD), so an app can set `rerun`.
  // The row count of each core, in one uC DMA chain before the BDs: a core reads it after its w came.
  std::vector<npu_utils::uc_write32> rtp;
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = (uint32_t)column_rows(L, c).count;
    for (int k = 0; n && k < CORES; ++k)
      rtp.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_ROW_COUNT),
                     (n + CORES - 1) / CORES});
  }
  seq.npu_write32_chain(rtp);
  for (int c = 0; c < COLS; ++c) {
    const Range rows = column_rows(L, c);
    if (!rows.count)
      continue;
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X}, rch{c, dma_dir::mm2s, SHIM_MM2S_R},
        ych{c, dma_dir::s2mm, SHIM_S2MM_OUT_Y}, hch{c, dma_dir::s2mm, SHIM_S2MM_OUT_H};
    const uint32_t n = (uint32_t)rows.count, at = (uint32_t)rows.first * D, h_at = (uint32_t)L * D + at;
    // The mem tile deals in turn and must end at core 0: `pad` rows first (x: w again, r: row
    // `first` again, y and h: to the place of row `first` of their plane, which the real row then overwrites).
    const uint32_t pad = (CORES - n % CORES) % CORES;
    shim_copy(seq, xch, SHIM_BD_W, Dtype::bf16, w, 0, {1, 1, CORES + pad, D}, {0, 0, 0, 1});
    if (pad) {
      shim_copy(seq, rch, SHIM_BD_R_PAD, Dtype::bf16, r, at, {1, 1, pad, D}, {0, 0, 0, 1});
      shim_copy(seq, ych, SHIM_BD_OUT_Y_PAD, Dtype::bf16, out, at, {1, 1, pad, D}, {0, 0, 0, 1});
      shim_copy(seq, hch, SHIM_BD_OUT_H_PAD, Dtype::bf16, out, h_at, {1, 1, pad, D}, {0, 0, 0, 1});
    }
    // x, r, y and h: each is one run of n rows, a linear BD
    shim_linear(seq, xch, SHIM_BD_X, Dtype::bf16, x, at, n * D);
    shim_linear(seq, rch, SHIM_BD_R, Dtype::bf16, r, at, n * D);
    // out of a row is [y | h]: y to out[0], h to out[1] (L rows later)
    shim_linear(seq, ych, SHIM_BD_OUT_Y, Dtype::bf16, out, at, n * D, true);
    shim_linear(seq, hch, SHIM_BD_OUT_H, Dtype::bf16, out, h_at, n * D, true);
  }
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count) { // one wait for each S2MM BD that has a token
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_Y});
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_H});
    }
}

/// sequence as an op of an app (program rms_add/rms_add).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind w, Bind out)
      : npu_metadata("rms_add/rms_add", seq_gen), L(L), x(x), r(r), w(w), out(out) {
    rerun = true;
  }
  int L;
  Bind x, r, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.w, self.out);
  }
};

} // namespace rms_add
