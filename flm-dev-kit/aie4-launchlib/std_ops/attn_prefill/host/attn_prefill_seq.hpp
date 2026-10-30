//===- attn_prefill_seq.hpp - the attn_prefill app's sequence ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows (tokens at pos .. pos + L - 1, pos read on the device) of causal
// gated attention against the cache rows 0 .. pos + L - 1, which must already
// hold this chunk's k and v (kernel/attn_prefill_design.h). Built per L,
// position-independent:
//   - q, gate and out are one strided transfer per column (its items in order);
//   - each item's K / V prefix is BD A (blocks [0, P), the same every item)
//     and one of AP_SLOTS B-BDs of its head (blocks [P, P + m_n)): core (0, 0)
//     turns pos into A's length and B's start, the uC copies them into every
//     column's A and B BDs once; per item the uC writes B's (static) length
//     and pushes A and B. B carries a token; before rewriting a B-BD the uC
//     waits for the token of the item that used it last (2 AP_SLOTS items back).
//
// Buffers: pos   int32 pos at word 0 (AP_PARAM_WORDS words are read)
//          q     [L4][16][256] bf16 (normed, roped; L4 = L rounded up to 4)
//          gate  [L4] rows of `gate_stride` bf16, the 16 x 256 gate at its start
//          k, v  caches [2][kv_rows][256] bf16, rows 0 .. pos + L - 1 valid
//          out   [L4][16][256] bf16 (rows past L: garbage)
// The last items read up to 126 rows past pos + L4 (whole blocks, masked):
// pos + L4 + 126 <= kv_rows keeps that inside each head.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "attn_prefill_design.h"
#include "npu_utils/bind.hpp"

#include <algorithm>
#include <format>

namespace attn_prefill {

constexpr int kCols = 3, kRows = 4, kD = AP_SLOTS;
using npu_utils::dma_dir;
using npu_utils::shim_channel;

// shim BD ids: K (MM2S 0) and V (MM2S 1) own 0..15: A of head g, then B of (g, slot)
inline uint32_t bd_a(bool v, int g) { return (v ? 8 : 0) + g; }
inline uint32_t bd_b(bool v, int g, int s) { return (v ? 8 : 0) + 2 + kD * g + s; }
enum : uint32_t { kBdOut = 16, kBdParam = 17, kBdQ = 18, kBdGate = 19 };

/// Column c's groups: n = c, c + 3, .. < groups.
inline int col_groups(int L, int c) {
  const int groups = (L + AP_GROUP - 1) / AP_GROUP;
  return groups > c ? (groups - c + kCols - 1) / kCols : 0;
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, int gate_stride, Bind pos, Bind q, Bind gate, Bind k,
                     Bind v, Bind out) {
  if (L < 1 || L > 4 * 4095 || kv_rows % AP_BLK || gate_stride % 2)
    throw std::invalid_argument(std::format("attn_prefill: L {}, kv_rows {}, gate_stride {}", L, kv_rows, gate_stride));
  const uint32_t head_words = (uint32_t)kv_rows * AP_ROW_WORDS, row_words = 2 * AP_ITEM_WORDS / AP_GROUP;
  const uint32_t gate_words = (uint32_t)gate_stride / 2, step = kCols * AP_GROUP;
  auto ch = [](int c, bool is_v) { return shim_channel{c, dma_dir::mm2s, is_v ? AP_SH_V : AP_SH_K}; };

  // A and B BDs of every column, unpushed: A's length and B's start come later
  for (int c = 0; c < kCols; ++c)
    for (int t = 0; t < 2; ++t)
      for (int g = 0; g < 2; ++g) {
        const Bind &b = t ? v : k;
        const uint32_t at = b.word() + g * head_words;
        seq.npu_dma_memcpy_nd({.metadata = ch(c, t), .bd_id = bd_a(t, g), .mem = b.mem(), .offsets = {0, 0, 0, at},
                              .sizes = {1, 1, 1, AP_BLOCK_WORDS}, .strides = {0, 0, 0, 1}, .push = false});
        for (int s = 0; s < kD; ++s)
          seq.npu_dma_memcpy_nd({.metadata = ch(c, t), .bd_id = bd_b(t, g, s), .mem = b.mem(), .offsets = {0, 0, 0, at},
                                .sizes = {1, 1, 1, AP_BLOCK_WORDS}, .strides = {0, 0, 0, 1}, .push = false});
      }
  seq.rtp_write_bd_address("ap_rtp_0_0", AP_RTP_K, ch(0, false), bd_a(false, 0));
  seq.rtp_write_bd_address("ap_rtp_0_0", AP_RTP_V, ch(0, true), bd_a(true, 0));
  seq.npu_rtp_write("ap_rtp_0_0", AP_RTP_KV_ROWS, kv_rows);
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < kRows; ++r) {
      const std::string id = std::format("{}_{}", c, r);
      seq.npu_rtp_write("ap_rtp_" + id, AP_RTP_L, L);
      seq.set_lock_value("ap_rtp_lock_" + id, 1);
    }

  // q, gate and out: per column [its groups][2 heads][4 tokens][8 heads x 256]
  for (int c = 0; c < kCols; ++c) {
    const uint32_t n = col_groups(L, c);
    if (!n)
      continue;
    shim_linear(seq, {c, dma_dir::mm2s, AP_SH_Q}, kBdParam, pos, 0, AP_PARAM_WORDS);
    shim_copy(seq, {c, dma_dir::mm2s, AP_SH_Q}, kBdQ, q, c * AP_GROUP * row_words, {n, 2, AP_GROUP, AP_Q_WORDS},
              {step * row_words, AP_Q_WORDS, row_words, 1});
    shim_copy(seq, {c, dma_dir::mm2s, AP_SH_G}, kBdGate, gate, c * AP_GROUP * gate_words, {n, 2, AP_GROUP, AP_Q_WORDS},
              {step * gate_words, AP_Q_WORDS, gate_words, 1});
    shim_copy(seq, {c, dma_dir::s2mm, AP_SH_OUT}, kBdOut, out, c * AP_GROUP * row_words, {n, 2, AP_GROUP, AP_Q_WORDS},
              {step * row_words, AP_Q_WORDS, row_words, 1}, true);
  }

  // core (0, 0)'s words into every column's A (length) and B (start) BDs
  seq.lock_acquire("ap_bdw_lock_0_0", 1);
  {
    std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr("ap_bdw_0_0", AP_BDW_LEN)}};
    for (int c = 0; c < kCols; ++c)
      for (int t = 0; t < 2; ++t)
        for (int g = 0; g < 2; ++g)
          ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_a(t, g), 2), 0});
    seq.npu_uc_bundle(ops);
  }
  for (int t = 0; t < 2; ++t)
    for (int g = 0; g < 2; ++g) {
      const uint32_t src = seq.buffer_addr("ap_bdw_0_0", AP_BDW_B + 2 * (2 * t + g), 2);
      std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, src}, npu_utils::uc_read32{1, src + 4}};
      for (int c = 0; c < kCols; ++c)
        for (int s = 0; s < kD; ++s)
          for (uint32_t w = 0; w < 2; ++w)
            ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_b(t, g, s), w), w});
      seq.npu_uc_bundle(ops);
    }

  // the items, columns interleaved: item j of column c is group c + 3 (j / 2), head j % 2
  int most = 0;
  for (int c = 0; c < kCols; ++c)
    most = std::max(most, 2 * col_groups(L, c));
  for (int j = 0; j < most; ++j)
    for (int c = 0; c < kCols; ++c) {
      if (j >= 2 * col_groups(L, c))
        continue;
      const int g = j & 1, s = (j >> 1) % kD, n = c + kCols * (j >> 1);
      for (int t = 0; t < 2; ++t) {
        if (j >= 2 * kD)
          seq.npu_dma_wait(ch(c, t));   // item j - 2 D's B: done with B-BD (g, s)
        seq.npu_uc_bundle({npu_utils::uc_write32{npu_utils::npu_sequence::shim_bd_addr(ch(c, t), bd_b(t, g, s), 2),
                                        (uint32_t)ap_new_blocks(n) * AP_BLOCK_WORDS}});
        seq.npu_push_bd(ch(c, t), bd_a(t, g));
        seq.npu_push_bd(ch(c, t), bd_b(t, g, s), true);
      }
    }
  for (int c = 0; c < kCols; ++c) {
    const int items = 2 * col_groups(L, c);
    for (int i = std::max(0, items - 2 * kD); i < items; ++i)
      for (int t = 0; t < 2; ++t)
        seq.npu_dma_wait(ch(c, t));
    if (items)
      seq.npu_dma_wait({c, dma_dir::s2mm, AP_SH_OUT});
  }
}

/// sequence as an app's op (program attn_prefill/attn_prefill).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, int gate_stride, Bind pos, Bind q, Bind gate, Bind k, Bind v, Bind out)
      : npu_metadata("attn_prefill/attn_prefill", seq_gen), L(L), kv_rows(kv_rows), gate_stride(gate_stride), pos(pos), q(q),
        gate(gate), k(k), v(v), out(out) {}
  int L, kv_rows, gate_stride;
  Bind pos, q, gate, k, v, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.kv_rows, op.gate_stride, op.pos, op.q, op.gate, op.k, op.v, op.out);
  }
};

} // namespace attn_prefill
