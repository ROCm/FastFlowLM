//===- attn_prefill_seq.hpp - the sequence of attn_prefill -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows (tokens at pos .. pos + L - 1, pos read on the device) of causal
// gated attention against the cache rows 0 .. pos + L - 1. These rows must
// already hold the k and v of this chunk. The sequence is for one L and does
// not change with pos (attn_prefill/iron/attn_prefill_design.py):
//   - q, gate and out are one strided transfer for each column (its items in
//     order);
//   - the K / V prefix of each item is BD A (blocks [0, P), the same for each
//     item) and one of SLOTS B BDs of its head (blocks [P, P + m_n)). Core
//     (0, 0) changes pos into the A length and the B starts. The controller
//     copies them into the A and B BDs of each column one time. For each item,
//     the controller writes the fixed B length and pushes A and B. B sends a
//     token. Before the controller writes a B BD again, it waits for the
//     token of the item that used it last (KV_HEADS SLOTS items back).
//
// Buffers: pos   int32 pos at word PARAM_IDX_POS (PARAM_WORDS words are read)
//          q     [L4][Q_HEADS][HEAD_DIM] bf16 (normed, roped; L4 = L rounded up to TOKENS)
//          gate  [L4] rows of `gate_stride` bf16, the Q_HEADS x HEAD_DIM gate at the start
//          k, v  caches [KV_HEADS][kv_rows][HEAD_DIM] bf16, rows 0 .. pos + L - 1 are valid
//          out   [L4][Q_HEADS][HEAD_DIM] bf16 (rows after L: garbage)
// The last items read up to 2 BLK - 2 rows after pos + L4 (full blocks,
// masked): pos + L4 + 2 BLK - 2 <= kv_rows keeps the reads in the head.
// The numbers are in attn_prefill_params.hpp.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "attn_prefill_params.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

namespace attn_prefill {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// Shim BD of A of head h on K (v false) or V (v true).
inline uint32_t bd_a(bool v, int h) { return SHIM_BD_KV[v] + h; }
/// Shim BD of B slot s of head h on K (v false) or V (v true).
inline uint32_t bd_b(bool v, int h, int s) { return SHIM_BD_KV[v] + KV_HEADS + SLOTS * h + s; }

/// The groups of column c: n = c, c + COLS, .. < groups.
inline int col_groups(int L, int c) {
  const int groups = (L + TOKENS - 1) / TOKENS;
  return groups > c ? (groups - c + COLS - 1) / COLS : 0;
}

/// The blocks of B of group n.
inline int new_blocks(int n) { return (TOKENS * n + NEW_BLOCKS_BIAS) / BLK + 1; }

inline void prefill(npu_utils::npu_sequence &seq, int L, int kv_rows, int gate_stride, Bind pos, Bind q, Bind gate,
                    Bind k, Bind v, Bind out) {
  if (L < 1 || L > TOKENS * 4095 || kv_rows % BLK || gate_stride % 2)
    throw std::invalid_argument(std::format("attn_prefill: L {}, kv_rows {}, gate_stride {}", L, kv_rows, gate_stride));
  const uint32_t head_words = (uint32_t)kv_rows * ROW_WORDS, row_words = KV_HEADS * Q_WORDS;
  const uint32_t gate_words = (uint32_t)gate_stride / 2, step = COLS * TOKENS;
  auto ch = [](int c, bool is_v) { return shim_channel{c, dma_dir::mm2s, is_v ? SHIM_V : SHIM_K}; };
  const std::string core0 = std::format("_{}_{}", 0, 0);

  // A and B BDs of each column, not pushed: the A length and the B start come later
  for (int c = 0; c < COLS; ++c)
    for (int t = 0; t < 2; ++t)
      for (int h = 0; h < KV_HEADS; ++h) {
        const Bind &b = t ? v : k;
        const uint32_t at = b.word() + h * head_words;
        seq.npu_dma_memcpy_nd({.metadata = ch(c, t), .bd_id = bd_a(t, h), .mem = b.mem(), .offsets = {0, 0, 0, at},
                               .sizes = {1, 1, 1, BLOCK_WORDS}, .strides = {0, 0, 0, 1}, .push = false});
        for (int s = 0; s < SLOTS; ++s)
          seq.npu_dma_memcpy_nd({.metadata = ch(c, t), .bd_id = bd_b(t, h, s), .mem = b.mem(),
                                 .offsets = {0, 0, 0, at}, .sizes = {1, 1, 1, BLOCK_WORDS},
                                 .strides = {0, 0, 0, 1}, .push = false});
      }
  seq.rtp_write_bd_address(RTP_BUF_NAME + core0, RTP_IDX_K_BD, ch(0, false), bd_a(false, 0));
  seq.rtp_write_bd_address(RTP_BUF_NAME + core0, RTP_IDX_V_BD, ch(0, true), bd_a(true, 0));
  seq.npu_rtp_write(RTP_BUF_NAME + core0, RTP_IDX_KV_ROWS, kv_rows);
  for (int c = 0; c < COLS; ++c)
    for (int r = 0; r < ROWS; ++r) {
      const std::string id = std::format("_{}_{}", c, r);
      seq.npu_rtp_write(RTP_BUF_NAME + id, RTP_IDX_L, L);
      seq.set_lock_value(RTP_LOCK_NAME + id, 1);
    }

  // q, gate and out of each column: [its groups][KV_HEADS][TOKENS][Q_WORDS]
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = col_groups(L, c);
    if (!n)
      continue;
    shim_linear(seq, {c, dma_dir::mm2s, SHIM_Q}, SHIM_BD_PARAM, pos, 0, PARAM_WORDS);
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_Q}, SHIM_BD_Q, q, c * TOKENS * row_words,
              {n, KV_HEADS, TOKENS, Q_WORDS}, {step * row_words, Q_WORDS, row_words, 1});
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_G}, SHIM_BD_GATE, gate, c * TOKENS * gate_words,
              {n, KV_HEADS, TOKENS, Q_WORDS}, {step * gate_words, Q_WORDS, gate_words, 1});
    shim_copy(seq, {c, dma_dir::s2mm, SHIM_OUT}, SHIM_BD_OUT, out, c * TOKENS * row_words,
              {n, KV_HEADS, TOKENS, Q_WORDS}, {step * row_words, Q_WORDS, row_words, 1}, true);
  }

  // The BDW words of core (0, 0) into the A (length) and B (start) BDs of each column
  seq.lock_acquire(BDW_LOCK_NAME + core0, 1);
  {
    std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr(BDW_BUF_NAME + core0, BDW_IDX_LEN)}};
    for (int c = 0; c < COLS; ++c)
      for (int t = 0; t < 2; ++t)
        for (int h = 0; h < KV_HEADS; ++h)
          ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_a(t, h), 2), 0});
    seq.npu_uc_bundle(ops);
  }
  for (int t = 0; t < 2; ++t)
    for (int h = 0; h < KV_HEADS; ++h) {
      const uint32_t src = seq.buffer_addr(BDW_BUF_NAME + core0, BDW_IDX_B + 2 * (KV_HEADS * t + h), 2);
      std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, src}, npu_utils::uc_read32{1, src + 4}};
      for (int c = 0; c < COLS; ++c)
        for (int s = 0; s < SLOTS; ++s)
          for (uint32_t w = 0; w < 2; ++w)
            ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_b(t, h, s), w), w});
      seq.npu_uc_bundle(ops);
    }

  // The items, columns in turn: item j of column c is group c + COLS (j / KV_HEADS), head j % KV_HEADS
  int most = 0;
  for (int c = 0; c < COLS; ++c)
    most = std::max(most, KV_HEADS * col_groups(L, c));
  for (int j = 0; j < most; ++j)
    for (int c = 0; c < COLS; ++c) {
      if (j >= KV_HEADS * col_groups(L, c))
        continue;
      const int h = j % KV_HEADS, s = (j / KV_HEADS) % SLOTS, n = c + COLS * (j / KV_HEADS);
      for (int t = 0; t < 2; ++t) {
        if (j >= KV_HEADS * SLOTS)
          seq.npu_dma_wait(ch(c, t)); // the B of item j - KV_HEADS SLOTS: B BD (h, s) is free
        seq.npu_uc_bundle({npu_utils::uc_write32{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_b(t, h, s), 2),
                                                 (uint32_t)new_blocks(n) * BLOCK_WORDS}});
        seq.npu_push_bd(ch(c, t), bd_a(t, h));
        seq.npu_push_bd(ch(c, t), bd_b(t, h, s), true);
      }
    }
  for (int c = 0; c < COLS; ++c) {
    const int items = KV_HEADS * col_groups(L, c);
    for (int i = std::max(0, items - KV_HEADS * SLOTS); i < items; ++i)
      for (int t = 0; t < 2; ++t)
        seq.npu_dma_wait(ch(c, t));
    if (items)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_OUT});
  }
}

/// prefill as an op of an app (program attn_prefill/attn_prefill).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, int gate_stride, Bind pos, Bind q, Bind gate, Bind k, Bind v, Bind out)
      : npu_metadata("attn_prefill/attn_prefill", seq_gen), L(L), kv_rows(kv_rows), gate_stride(gate_stride),
        pos(pos), q(q), gate(gate), k(k), v(v), out(out) {}
  int L, kv_rows, gate_stride;
  Bind pos, q, gate, k, v, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    prefill(seq, op.L, op.kv_rows, op.gate_stride, op.pos, op.q, op.gate, op.k, op.v, op.out);
  }
};

} // namespace attn_prefill
