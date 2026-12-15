//===- rms_add_mxint8_seq.hpp - runtime sequence of rms_add_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// rms_add_mxint8 over L tokens x GROUPS groups on up to COLS * CORES cores.
//   - r = bf16|mx33, scale = none     : x [L][GROUPS][D], r [L][GROUPS][R_ROW_BYTES], w [GROUPS][D], y [L][GROUPS][Y_ROW_BYTES], optional h [L][GROUPS][D]
//   - r = none                        : x [L][GROUPS][D], w [GROUPS][D], y [L][GROUPS][Y_ROW_BYTES]
//   - r = bf16|mx33, scale = bf16_word: x [L][GROUPS][D], r [L][R_ROW_BYTES], scale [L][GROUPS] int32, w [GROUPS][D], y [L][GROUPS][Y_ROW_BYTES], optional h [L][GROUPS][D], scale_mult (fp32)
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "rms_add_mxint8_params.hpp"
#include "seq_common.hpp"

#include <algorithm>
#include <bit>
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

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind scale, Bind w, Bind y, Bind h,
                     float scale_mult = 1.0f) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_add_mxint8: L {} out of range", L));
  const uint64_t last_first = (uint64_t)column_rows(L, COLS - 1).first;
  const uint64_t tok_elems = (uint64_t)GROUPS * D;
  const uint64_t r_tok_bytes = HAS_SCALE ? (uint64_t)R_ROW_BYTES : (uint64_t)GROUPS * R_ROW_BYTES;
  const uint64_t y_tok_bytes = (uint64_t)GROUPS * Y_ROW_BYTES;
  if (x.byte_offset + last_first * 2 * tok_elems > 0xffffffffull ||
      (HAS_R && r.byte_offset + last_first * r_tok_bytes > 0xffffffffull) ||
      (HAS_SCALE && scale.byte_offset + last_first * 4 * (uint64_t)GROUPS > 0xffffffffull) ||
      y.byte_offset + last_first * y_tok_bytes > 0xffffffffull ||
      (WRITE_H && h.byte_offset + last_first * 2 * tok_elems > 0xffffffffull))
    throw std::invalid_argument(std::format("rms_add_mxint8: L {} is too large (32-bit BD byte offset)", L));

  constexpr uint32_t Y_WORDS = Y_ROW_BYTES / 4;
  constexpr uint32_t R_WORDS = R_ROW_BYTES / 4;
  const uint32_t mult_bits = std::bit_cast<uint32_t>(scale_mult);
  std_ops::BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = (uint32_t)column_rows(L, c).count;
    for (int k = 0; n && k < CORES; ++k) {
      const std::string buf = std::format("{}_{}_{}", RTP_BUF_NAME, c, k);
      batch.write(seq.buffer_addr(buf, RTP_IDX_ROW_COUNT), (n + CORES - 1) / CORES);
      if constexpr (HAS_SCALE != 0)
        batch.write(seq.buffer_addr(buf, RTP_IDX_SCALE_MULT), mult_bits);
    }
  }
  for (int c = 0; c < COLS; ++c) {
    const Range rows = column_rows(L, c);
    if (!rows.count)
      continue;
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X}, rch{c, dma_dir::mm2s, SHIM_MM2S_R},
        sch{c, dma_dir::mm2s, SHIM_MM2S_S}, ych{c, dma_dir::s2mm, SHIM_S2MM_OUT_Y},
        hch{c, dma_dir::s2mm, SHIM_S2MM_OUT_H};
    const uint32_t n = (uint32_t)rows.count;
    const uint32_t pad = (CORES - n % CORES) % CORES;
    const uint32_t x_at = (uint32_t)rows.first * (uint32_t)GROUPS * D;
    const uint32_t r_g = HAS_SCALE ? 1u : (uint32_t)GROUPS;
    const uint32_t r_at_bf = (uint32_t)rows.first * r_g * D;
    const uint32_t r_at_w = (uint32_t)rows.first * r_g * R_WORDS;
    const uint32_t s_at = (uint32_t)rows.first * (uint32_t)GROUPS;
    const uint32_t y_at = (uint32_t)rows.first * (uint32_t)GROUPS * Y_WORDS;

    if constexpr (GROUPS == 1)
      batch.copy(xch, SHIM_BD_W, Dtype::bf16, w, 0, {1, 1, CORES + pad, D}, {0, 0, 0, 1});
    else
      batch.copy(xch, SHIM_BD_W, Dtype::bf16, w, 0, {1, CORES + pad, (uint32_t)GROUPS, D}, {0, 0, D, 1});

    if (pad) {
      if constexpr (HAS_R != 0) {
        if constexpr (FMT_R == FMT_MX33) {
          if constexpr (HAS_SCALE != 0 || GROUPS == 1)
            batch.copy(rch, SHIM_BD_R_PAD, Dtype::word, r, r_at_w, {1, 1, pad, R_WORDS}, {0, 0, 0, 1});
          else
            batch.copy(rch, SHIM_BD_R_PAD, Dtype::word, r, r_at_w, {1, pad, (uint32_t)GROUPS, R_WORDS}, {0, 0, R_WORDS, 1});
        } else {
          if constexpr (HAS_SCALE != 0 || GROUPS == 1)
            batch.copy(rch, SHIM_BD_R_PAD, Dtype::bf16, r, r_at_bf, {1, 1, pad, D}, {0, 0, 0, 1});
          else
            batch.copy(rch, SHIM_BD_R_PAD, Dtype::bf16, r, r_at_bf, {1, pad, (uint32_t)GROUPS, D}, {0, 0, D, 1});
        }
      }
      if constexpr (HAS_SCALE != 0)
        batch.copy(sch, SHIM_BD_S_PAD, Dtype::word, scale, s_at, {1, 1, pad, (uint32_t)GROUPS}, {0, 0, 0, 1});
      if constexpr (GROUPS == 1)
        batch.copy(ych, SHIM_BD_OUT_Y_PAD, Dtype::word, y, y_at, {1, 1, pad, Y_WORDS}, {0, 0, 0, 1});
      else
        batch.copy(ych, SHIM_BD_OUT_Y_PAD, Dtype::word, y, y_at, {1, pad, (uint32_t)GROUPS, Y_WORDS}, {0, 0, Y_WORDS, 1});
      if constexpr (WRITE_H != 0) {
        if constexpr (GROUPS == 1)
          batch.copy(hch, SHIM_BD_OUT_H_PAD, Dtype::bf16, h, x_at, {1, 1, pad, D}, {0, 0, 0, 1});
        else
          batch.copy(hch, SHIM_BD_OUT_H_PAD, Dtype::bf16, h, x_at, {1, pad, (uint32_t)GROUPS, D}, {0, 0, D, 1});
      }
    }
    batch.linear(xch, SHIM_BD_X, Dtype::bf16, x, x_at, n * (uint32_t)GROUPS * D);
    if constexpr (HAS_R != 0) {
      if constexpr (FMT_R == FMT_MX33)
        batch.linear(rch, SHIM_BD_R, Dtype::word, r, r_at_w, n * r_g * R_WORDS);
      else
        batch.linear(rch, SHIM_BD_R, Dtype::bf16, r, r_at_bf, n * r_g * D);
    }
    if constexpr (HAS_SCALE != 0)
      batch.linear(sch, SHIM_BD_S, Dtype::word, scale, s_at, n * (uint32_t)GROUPS);
    batch.linear(ych, SHIM_BD_OUT_Y, Dtype::word, y, y_at, n * (uint32_t)GROUPS * Y_WORDS, true);
    if constexpr (WRITE_H != 0)
      batch.linear(hch, SHIM_BD_OUT_H, Dtype::bf16, h, x_at, n * (uint32_t)GROUPS * D, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_Y});
      if constexpr (WRITE_H != 0)
        seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT_H});
    }
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind y, Bind h) {
  sequence(seq, L, x, r, Bind{}, w, y, h, 1.0f);
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind r, Bind w, Bind yh) {
  sequence(seq, L, x, r, Bind{}, w, yh, WRITE_H == 0 ? Bind{} : yh.at((size_t)L * GROUPS * D * 2), 1.0f);
}

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind y) {
  if constexpr (HAS_R != 0)
    throw std::invalid_argument("rms_add_mxint8: 4-arg sequence requires [io] r = none");
  sequence(seq, L, x, Bind{}, Bind{}, w, y, Bind{}, 1.0f);
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind r, Bind scale, Bind w, Bind y, Bind h, float scale_mult = 1.0f)
      : npu_metadata(std::string(PKG_NAME) + "/rms_add_mxint8", seq_gen),
        L(L), x(x), r(r), scale(scale), w(w), y(y), h(h), scale_mult(scale_mult) {
    rerun = true;
  }
  metadata(int L, Bind x, Bind r, Bind w, Bind y, Bind h)
      : metadata(L, x, r, Bind{}, w, y, h, 1.0f) {}
  metadata(int L, Bind x, Bind r, Bind w, Bind yh)
      : metadata(L, x, r, Bind{}, w, yh, WRITE_H == 0 ? Bind{} : yh.at((size_t)L * GROUPS * D * 2), 1.0f) {}
  metadata(int L, Bind x, Bind w, Bind y)
      : metadata(L, x, Bind{}, Bind{}, w, y, Bind{}, 1.0f) {}
  int L;
  Bind x, r, scale, w, y, h;
  float scale_mult;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.r, self.scale, self.w, self.y, self.h, self.scale_mult);
  }
};

} // namespace rms_add_mxint8
