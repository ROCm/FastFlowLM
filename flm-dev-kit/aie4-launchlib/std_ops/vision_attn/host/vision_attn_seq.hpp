//===- vision_attn_seq.hpp - the runtime sequence of vision_attn -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// out = softmax(q k^T / sqrt(HEAD_DIM)) v for one image of S tokens and HEADS
// heads. A sequence is for a row count R (a multiple of GROUP_ROWS, R >= S):
// R / GROUP_ROWS units for each head, R / BLK K / V blocks. The keys after S
// are masked in the data (pack_block). The q rows after S give finite rows.
//
//   q    [HEADS][R / QROWS q items][QROWS][DQ] bf16 (pack_block)
//   kv   [HEADS][R / BLK blocks][K | V^T] bf16 (pack_block)
//   out  [R][o_row] bf16: head h at columns HEAD_DIM h ..
//
// A unit (head, GROUP_ROWS rows) goes to the columns in turn, SLOTS in flight
// on each column (SLOT_BDS shim BDs each: the K / V blocks of the head, the q
// items, the out).
// The numbers are in vision_attn_params.hpp (vision_attn/iron/vision_attn_design.py).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "vision_attn_params.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <stdexcept>
#include <vector>

namespace vision_attn {

using npu_utils::dma_dir;

/// fp32 to bf16 bits, round to nearest even.
constexpr uint16_t bf16_bits(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

inline int padded_rows(int S) { return (S + GROUP_ROWS - 1) / GROUP_ROWS * GROUP_ROWS; }
inline size_t q_bytes(int R) { return (size_t)HEADS * (R / QROWS) * Q_WORDS * 4; }
inline size_t kv_bytes(int R) { return (size_t)HEADS * (R / BLK) * BLOCK_WORDS * 4; }

/// Head h, block b (keys and q rows BLK b ..) of an image of S tokens into its
/// q item and K / V block for a sequence of R rows. `qkv`: bf16 bits, row
/// stride `stride`, the q, k, v of the head at q_col, k_col, v_col + HEAD_DIM h.
/// With cs, sn ([S][HEAD_DIM / 2] cos, sin), q and k get rope: rotate-half
/// over the HEAD_DIM of the head, bf16 out.
/// Layouts: q item [QROWS][DQ] (1 at MASK_D, the block count at row 0,
/// Q_BLOCKS_D). K: DQ / 32 images [BLK][32]. V^T: two key halves [VT_ROWS][32]
/// (row L_D is ones).
inline void pack_block(int S, int R, int h, int b, const uint16_t *qkv, size_t stride, int q_col, int k_col, int v_col,
                       const float *cs, const float *sn, uint8_t *q_buf, uint8_t *kv_buf) {
  constexpr uint16_t one = bf16_bits(1.0f), masked = bf16_bits(MASKED);
  const int blocks = R / BLK;
  uint16_t *q = (uint16_t *)(q_buf + ((size_t)h * blocks + b) * Q_WORDS * 4);
  uint16_t *K = (uint16_t *)(kv_buf + ((size_t)h * blocks + b) * BLOCK_WORDS * 4), *V = K + K_WORDS * 2;
  auto rope = [&](const uint16_t *x, int t, uint16_t *o) {
    if (!cs) {
      std::memcpy(o, x, HEAD_DIM * 2);
      return;
    }
    const float *c = cs + (size_t)t * (HEAD_DIM / 2), *s = sn + (size_t)t * (HEAD_DIM / 2);
    for (int d = 0; d < HEAD_DIM / 2; d++) {
      const float x1 = std::bit_cast<float>((uint32_t)x[d] << 16);
      const float x2 = std::bit_cast<float>((uint32_t)x[d + HEAD_DIM / 2] << 16);
      o[d] = bf16_bits(x1 * c[d] - x2 * s[d]);
      o[d + HEAD_DIM / 2] = bf16_bits(x2 * c[d] + x1 * s[d]);
    }
  };
  std::memset(q, 0, Q_WORDS * 4);
  std::memset(K, 0, BLOCK_WORDS * 4);
  for (int r = 0; r < QROWS; r++) {
    const int t = b * QROWS + r;
    if (t < S)
      rope(qkv + (size_t)t * stride + q_col + HEAD_DIM * h, t, q + r * DQ);
    q[r * DQ + MASK_D] = one;
  }
  q[Q_BLOCKS_D] = (uint16_t)blocks;
  for (int j = 0; j < BLK; j++) {
    const int t = b * BLK + j;
    if (t >= S) {
      K[((MASK_D / 32) * BLK + j) * 32 + MASK_D % 32] = masked;
      continue;
    }
    uint16_t kr[HEAD_DIM];
    rope(qkv + (size_t)t * stride + k_col + HEAD_DIM * h, t, kr);
    for (int db = 0; db * 32 < HEAD_DIM; db++)
      std::memcpy(K + (db * BLK + j) * 32, kr + 32 * db, std::min(32, HEAD_DIM - 32 * db) * 2);
  }
  for (int kh = 0; kh < 2; kh++)
    for (int kk = 0; kk < 32; kk++) {
      const int t = b * BLK + kh * 32 + kk;
      if (t >= S)
        continue;
      const uint16_t *vr = qkv + (size_t)t * stride + v_col + HEAD_DIM * h;
      for (int d = 0; d < HEAD_DIM; d++)
        V[(kh * VT_ROWS + d) * 32 + kk] = vr[d];
      V[(kh * VT_ROWS + L_D) * 32 + kk] = one;
    }
}

/// The attention of one image packed for R rows (pack_block, all heads and
/// blocks). o_row: the row stride of out in bf16.
inline void sequence(npu_utils::npu_sequence &seq, int R, Bind q, Bind kv, Bind out, int o_row) {
  if (R <= 0 || R % GROUP_ROWS || o_row % 2 || o_row < HEADS * HEAD_DIM)
    throw std::invalid_argument(std::format("vision_attn: R {} a multiple of {}, o_row {}", R, GROUP_ROWS, o_row));
  const int groups = R / GROUP_ROWS, blocks = R / BLK, items = R / QROWS;
  std::vector<int> issued(COLS, 0);
  int i = 0;
  for (int h = 0; h < HEADS; h++)
    for (int g = 0; g < groups; g++, i++) {
      const int c = i % COLS;
      const uint32_t bd = (uint32_t)(issued[c] % SLOTS) * SLOT_BDS;
      if (issued[c]++ >= SLOTS)
        seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_O});
      shim_linear(seq, {c, dma_dir::mm2s, SHIM_KV}, bd + BD_KV, kv, (uint32_t)h * blocks * BLOCK_WORDS,
                  (uint32_t)blocks * BLOCK_WORDS);
      shim_linear(seq, {c, dma_dir::mm2s, SHIM_Q}, bd + BD_Q, q, ((uint32_t)h * items + g * ROWS) * Q_WORDS,
                  ROWS * Q_WORDS);
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_O}, bd + BD_O, out,
                ((uint32_t)g * GROUP_ROWS * o_row + HEAD_DIM * h) / 2, {1, 1, GROUP_ROWS, HEAD_DIM / 2},
                {0, 0, (uint32_t)o_row / 2, 1}, true);
    }
  for (int c = 0; c < COLS; ++c)
    for (int k = std::max(0, issued[c] - SLOTS); k < issued[c]; ++k)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_O});
}

/// sequence as an op of an app (program vision_attn/vision_attn).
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
