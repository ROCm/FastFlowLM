//===- rms_add_mxint8_seq.hpp - the runtime sequence of rms_add_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// rms_add_mxint8 over L rows on up to COLS * CORES cores (iron/rms_add_mxint8_design.py). Rows packed:
//   x [L][D] bf16, r [L][D] bf16, w [D] bf16
//   out [2][L][D] bf16 places, as rms_add: out[0] = y, out[1] = h = x + r (h at L D bf16 from out)
//   y = rmsnorm(h) w as [L][Y_ROW_BYTES] bytes from byte 0 of out[0]: each row D / 32 MX36 units of 36 B,
//   4 x [E8M0 E][8 int8] (the same E 4 times). y fills 9 / 16 of out[0]; the rest is not written.
// The interface (config keys, sequence and metadata arguments) is that of rms_add: a drop-in for its call.
// The row split, pad rows and BD rules are those of rms_add (host/rms_add_seq.hpp there).
// The x, r and h offsets count bf16; the y offsets count 32-bit words (Y_ROW_BYTES % 4 == 0).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "rms_add_mxint8_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace rms_add_mxint8 {

using npu_utils::dma_dir;

struct Range {
  int first = 0, count = 0;
};

inline Range column_rows(int L, int c) {
  const int groups = (L + CORES - 1) / CORES;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(L, g0 * CORES);
  return {first, std::min(L, (g0 + gn) * CORES) - first};
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind out) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_add_mxint8: L {} out of range", L));
  if (2 * ((uint64_t)L + column_rows(L, COLS - 1).first) * D > 0xffffffffull) // a BD byte offset is 32 bits
    throw std::invalid_argument(std::format("rms_add_mxint8: L {} is too large (32-bit BD byte offset)", L));
  constexpr uint32_t Y_WORDS = Y_ROW_BYTES / 4;
  // All actions run on uC 0. The row count of each core, in one write chain before the BDs.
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
    const uint32_t n = (uint32_t)rows.count, at = (uint32_t)rows.first * D,
                   h_at = (uint32_t)L * D + at, y_at = (uint32_t)rows.first * Y_WORDS;
    // pad rows first (x: w again, r: row `first` again, h and y: to the place of row `first`)
    const uint32_t pad = (CORES - n % CORES) % CORES;
    shim_copy(seq, xch, SHIM_BD_W, Dtype::bf16, w, 0, {1, 1, CORES + pad, D}, {0, 0, 0, 1});
    if (pad) {
      shim_copy(seq, rch, SHIM_BD_R_PAD, Dtype::bf16, r, at, {1, 1, pad, D}, {0, 0, 0, 1});
      shim_copy(seq, ych, SHIM_BD_OUT_Y_PAD, Dtype::word, out, y_at, {1, 1, pad, Y_WORDS}, {0, 0, 0, 1});
      shim_copy(seq, hch, SHIM_BD_OUT_H_PAD, Dtype::bf16, out, h_at, {1, 1, pad, D}, {0, 0, 0, 1});
    }
    shim_linear(seq, xch, SHIM_BD_X, Dtype::bf16, x, at, n * D);
    shim_linear(seq, rch, SHIM_BD_R, Dtype::bf16, r, at, n * D);
    shim_linear(seq, ych, SHIM_BD_OUT_Y, Dtype::word, out, y_at, n * Y_WORDS, true);
    shim_linear(seq, hch, SHIM_BD_OUT_H, Dtype::bf16, out, h_at, n * D, true);
  }
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_Y});
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_H});
    }
}

/// sequence as an op of an app (program rms_add_mxint8/rms_add_mxint8).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind w, Bind out)
      : npu_metadata("rms_add_mxint8/rms_add_mxint8", seq_gen), L(L), x(x), r(r), w(w), out(out) {
    rerun = true; // the same sequence each launch (HW run 2026-11-25: rerun test and mixed runlist pass)
  }
  int L;
  Bind x, r, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.w, self.out);
  }
};

} // namespace rms_add_mxint8
