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

namespace rms_add {

using npu_utils::dma_dir;

// Shim BD ids of a column
inline constexpr uint32_t BD_W = 0, BD_X = 1, BD_R = 2, BD_OUT = 3;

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

/// The rows of core k of a column of n rows (the mem tile deals them in
/// turn: row i goes to core i % CORES).
inline int core_rows(int n, int k) { return (n - k + CORES - 1) / CORES; }

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind out) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_add: L {} out of range", L));
  for (int c = 0; c < COLS; ++c) {
    const Range rows = column_rows(L, c);
    if (!rows.count)
      continue;
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X}, rch{c, dma_dir::mm2s, SHIM_MM2S_R},
        outch{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    const uint32_t n = (uint32_t)rows.count, at = (uint32_t)rows.first * D;
    shim_linear(seq, xch, BD_W, Dtype::bf16, w, 0, D);
    shim_copy(seq, xch, BD_X, Dtype::bf16, x, at, {1, n, 1, D}, {0, D, 0, 1});
    shim_copy(seq, rch, BD_R, Dtype::bf16, r, at, {1, n, 1, D}, {0, D, 0, 1});
    // out of a row is [y | h]: y to out[0], h to out[1] (L rows later)
    shim_copy(seq, outch, BD_OUT, Dtype::bf16, out, at, {1, n, OUT_LEN / D, D}, {0, D, (uint32_t)L * D, 1}, true);
  }
  // The RTPs after the data BDs: the DDR latency overlaps these writes.
  for (int c = 0; c < COLS; ++c) {
    const int n = column_rows(L, c).count;
    for (int k = 0; k < std::min(n, CORES); ++k) {
      seq.npu_rtp_write(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_ROW_COUNT, core_rows(n, k));
      seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);
    }
  }
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

/// sequence as an op of an app (program rms_add/rms_add).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind w, Bind out)
      : npu_metadata("rms_add/rms_add", seq_gen), L(L), x(x), r(r), w(w), out(out) {}
  int L;
  Bind x, r, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.w, self.out);
  }
};

} // namespace rms_add
