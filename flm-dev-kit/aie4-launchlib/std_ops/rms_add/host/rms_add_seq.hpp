//===- rms_add_seq.hpp - the runtime sequence of rms_add ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// rms_add over L rows on up to COLS * CORES cores (iron/rms_add_design.py).
// All bf16, rows packed:
//   x [L][D], r [L][D], w [D], y [L][D], and (when FMT_OUT_H != FMT_NONE) h [L][D].
// 6-argument sequence/metadata takes separate (y, h) Binds; 5-argument sequence/metadata
// keeps backwards compatibility with yh = [y | h] (h at yh + L * D * 2 bytes), or takes y
// alone when FMT_OUT_H == FMT_NONE.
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

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind y, Bind h) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_add: L {} out of range", L));
  const uint64_t last_first = (uint64_t)column_rows(L, COLS - 1).first;
  if (x.byte_offset + last_first * 2 * D > 0xffffffffull ||
      r.byte_offset + last_first * 2 * D > 0xffffffffull ||
      y.byte_offset + last_first * 2 * D > 0xffffffffull ||
      (FMT_OUT_H != FMT_NONE && h.byte_offset + last_first * 2 * D > 0xffffffffull))
    throw std::invalid_argument(std::format("rms_add: L {} is too large (32-bit BD byte offset)", L));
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
    const uint32_t n = (uint32_t)rows.count, at = (uint32_t)rows.first * D;
    const uint32_t pad = (CORES - n % CORES) % CORES;
    shim_copy(seq, xch, SHIM_BD_W, Dtype::bf16, w, 0, {1, 1, CORES + pad, D}, {0, 0, 0, 1});
    if (pad) {
      shim_copy(seq, rch, SHIM_BD_R_PAD, Dtype::bf16, r, at, {1, 1, pad, D}, {0, 0, 0, 1});
      shim_copy(seq, ych, SHIM_BD_OUT_Y_PAD, Dtype::bf16, y, at, {1, 1, pad, D}, {0, 0, 0, 1});
      if constexpr (FMT_OUT_H != FMT_NONE)
        shim_copy(seq, hch, SHIM_BD_OUT_H_PAD, Dtype::bf16, h, at, {1, 1, pad, D}, {0, 0, 0, 1});
    }
    shim_linear(seq, xch, SHIM_BD_X, Dtype::bf16, x, at, n * D);
    shim_linear(seq, rch, SHIM_BD_R, Dtype::bf16, r, at, n * D);
    shim_linear(seq, ych, SHIM_BD_OUT_Y, Dtype::bf16, y, at, n * D, true);
    if constexpr (FMT_OUT_H != FMT_NONE)
      shim_linear(seq, hch, SHIM_BD_OUT_H, Dtype::bf16, h, at, n * D, true);
  }
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_Y});
      if constexpr (FMT_OUT_H != FMT_NONE)
        seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_H});
    }
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind yh) {
  sequence(seq, L, x, r, w, yh, FMT_OUT_H == FMT_NONE ? Bind{} : yh.at((size_t)L * D * 2));
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind w, Bind y, Bind h)
      : npu_metadata(std::string(PKG_NAME) + "/rms_add", seq_gen), L(L), x(x), r(r), w(w), y(y), h(h) {
    rerun = true;
  }
  metadata(int L, Bind x, Bind r, Bind w, Bind yh)
      : metadata(L, x, r, w, yh, FMT_OUT_H == FMT_NONE ? Bind{} : yh.at((size_t)L * D * 2)) {}
  int L;
  Bind x, r, w, y, h;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.w, self.y, self.h);
  }
};

} // namespace rms_add
