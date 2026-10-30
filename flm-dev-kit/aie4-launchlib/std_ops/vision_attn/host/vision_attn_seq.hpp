//===- vision_attn_seq.hpp - the vision_attn app's runtime sequence -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// out = softmax(q k^T / sqrt(72)) v for one image of S tokens and 16 heads
// (kernel/vision_attn_design.h). A sequence is built for a row count R (a
// multiple of 256, R >= S): R / 256 units a head, R / 64 K/V blocks; keys
// past S are masked in the data (pack_head), q rows past S give finite rows.
//
//   q    [16 heads][R / 64 q items][64][96] bf16 (pack_block)
//   kv   [16 heads][R / 64 blocks][K 64 x 96 | V^T 2 x 73 x 32] bf16 (pack_block)
//   out  [R][o_row] bf16: head h at columns 72 h .. 72 h + 71
//
// A unit (head, 256 rows) goes to the columns in turn, VA_SLOTS in flight per
// column (3 shim BDs each: the head's K/V blocks, the 4 q items, the out).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "vision_attn_design.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <stdexcept>
#include <vector>

namespace vision_attn {

using npu_utils::dma_dir;
constexpr int kGroupRows = VA_QROWS * VA_ROWS; // q rows a unit (a column's 4 cores)
constexpr uint32_t kQWords = VA_Q_BYTES / 4, kKWords = VA_K_BYTES / 4, kVWords = VA_V_BYTES / 4;
constexpr uint32_t kBlockWords = kKWords + kVWords;

inline int padded_rows(int S) { return (S + kGroupRows - 1) / kGroupRows * kGroupRows; }
inline size_t q_bytes(int R) { return (size_t)VA_HEADS * (R / VA_QROWS) * VA_Q_BYTES; }
inline size_t kv_bytes(int R) { return (size_t)VA_HEADS * (R / VA_BLK) * kBlockWords * 4; }

/// Head h, block b (keys and q rows 64 b .. 64 b + 63) of an image of S tokens
/// into its q item and K/V block for a sequence of R rows (layouts: the design
/// header). `qkv`: bf16 bits, row stride `stride`, the head's q, k, v at
/// q_col, k_col, v_col + 72 h. With cs, sn ([S][36] cos, sin) q and k are
/// roped on the way: rotate-half over the head's 72, bf16 out.
inline void pack_block(int S, int R, int h, int b, const uint16_t *qkv, size_t stride, int q_col, int k_col, int v_col,
                       const float *cs, const float *sn, uint8_t *q_buf, uint8_t *kv_buf) {
  const uint16_t one = 0x3f80, masked = 0xf14a; // bf16 -1.0e30
  const int blocks = R / VA_BLK;
  uint16_t *q = (uint16_t *)(q_buf + ((size_t)h * blocks + b) * VA_Q_BYTES);
  uint16_t *K = (uint16_t *)(kv_buf + ((size_t)h * blocks + b) * kBlockWords * 4), *V = K + kKWords * 2;
  auto rope = [&](const uint16_t *x, int t, uint16_t *o) {
    if (!cs) {
      std::memcpy(o, x, VA_D * 2);
      return;
    }
    const float *c = cs + (size_t)t * (VA_D / 2), *s = sn + (size_t)t * (VA_D / 2);
    for (int d = 0; d < VA_D / 2; d++) {
      const float x1 = std::bit_cast<float>((uint32_t)x[d] << 16), x2 = std::bit_cast<float>((uint32_t)x[d + VA_D / 2] << 16);
      const float y1 = x1 * c[d] - x2 * s[d], y2 = x2 * c[d] + x1 * s[d];
      const uint32_t u1 = std::bit_cast<uint32_t>(y1), u2 = std::bit_cast<uint32_t>(y2);
      o[d] = (uint16_t)((u1 + 0x7fff + ((u1 >> 16) & 1)) >> 16);
      o[d + VA_D / 2] = (uint16_t)((u2 + 0x7fff + ((u2 >> 16) & 1)) >> 16);
    }
  };
  std::memset(q, 0, VA_Q_BYTES);
  std::memset(K, 0, kBlockWords * 4);
  for (int r = 0; r < VA_QROWS; r++) {
    const int t = b * VA_QROWS + r;
    if (t < S)
      rope(qkv + (size_t)t * stride + q_col + VA_D * h, t, q + r * VA_DQ);
    q[r * VA_DQ + VA_MASK_D] = one;
  }
  q[VA_Q_BLOCKS_D] = (uint16_t)blocks;
  for (int j = 0; j < VA_BLK; j++) {
    const int t = b * VA_BLK + j;
    if (t >= S) {
      K[(2 * VA_BLK + j) * 32 + VA_MASK_D - 64] = masked;
      continue;
    }
    uint16_t kr[VA_D];
    rope(qkv + (size_t)t * stride + k_col + VA_D * h, t, kr);
    for (int db = 0; db < 3; db++)
      std::memcpy(K + (db * VA_BLK + j) * 32, kr + 32 * db, (db < 2 ? 32 : VA_D - 64) * 2);
  }
  for (int kh = 0; kh < 2; kh++)
    for (int kk = 0; kk < 32; kk++) {
      const int t = b * VA_BLK + kh * 32 + kk;
      if (t >= S)
        continue;
      const uint16_t *vr = qkv + (size_t)t * stride + v_col + VA_D * h;
      for (int d = 0; d < VA_D; d++)
        V[(kh * VA_VT_ROWS + d) * 32 + kk] = vr[d];
      V[(kh * VA_VT_ROWS + VA_L_D) * 32 + kk] = one;
    }
}

/// The attention of one image packed for R rows (pack_block, every head and block); out's row stride o_row bf16.
inline void sequence(npu_utils::npu_sequence &seq, int R, Bind q, Bind kv, Bind out, int o_row) {
  if (R <= 0 || R % kGroupRows || o_row % 2 || o_row < VA_HEADS * VA_D)
    throw std::invalid_argument(std::format("vision_attn: R {} a multiple of {}, o_row {}", R, kGroupRows, o_row));
  const int groups = R / kGroupRows, blocks = R / VA_BLK, items = R / VA_QROWS;
  std::vector<int> issued(VA_COLS, 0);
  int i = 0;
  for (int h = 0; h < VA_HEADS; h++)
    for (int g = 0; g < groups; g++, i++) {
      const int c = i % VA_COLS;
      const uint32_t bd = (uint32_t)(issued[c] % VA_SLOTS) * 3;
      if (issued[c]++ >= VA_SLOTS)
        seq.npu_dma_wait({c, dma_dir::s2mm, VA_SHIM_O});
      shim_linear(seq, {c, dma_dir::mm2s, VA_SHIM_KV}, bd, kv, (uint32_t)h * blocks * kBlockWords,
                  (uint32_t)blocks * kBlockWords);
      shim_linear(seq, {c, dma_dir::mm2s, VA_SHIM_Q}, bd + 1, q, ((uint32_t)h * items + g * VA_ROWS) * kQWords,
                  VA_ROWS * kQWords);
      shim_copy(seq, {c, dma_dir::s2mm, VA_SHIM_O}, bd + 2, out, ((uint32_t)g * kGroupRows * o_row + VA_D * h) / 2,
                {1, 1, kGroupRows, VA_D / 2}, {0, 0, (uint32_t)o_row / 2, 1}, true);
    }
  for (int c = 0; c < VA_COLS; ++c)
    for (int k = std::max(0, issued[c] - VA_SLOTS); k < issued[c]; ++k)
      seq.npu_dma_wait({c, dma_dir::s2mm, VA_SHIM_O});
}

/// sequence as an app's op (program vision_attn/vision_attn).
struct metadata : npu_utils::npu_metadata {
  metadata(int R, Bind q, Bind kv, Bind out, int o_row)
      : npu_metadata("vision_attn/vision_attn", seq_gen), R(R), q(q), kv(kv), out(out), o_row(o_row) {}
  int R;
  Bind q, kv, out;
  int o_row;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.R, op.q, op.kv, op.out, op.o_row);
  }
};

} // namespace vision_attn
