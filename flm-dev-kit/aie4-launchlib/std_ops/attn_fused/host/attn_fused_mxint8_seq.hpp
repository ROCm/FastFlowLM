//===- attn_fused_mx_seq.hpp - the runtime sequence of attn_fused_mx -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Decode attention of one token at position pos (read on the device), in one call
// (program attn_fused_mxint8/attn_fused_mx). Runs on uC 0 with BdBatch: starts headers on all active columns first,
// pre-writes KV BDs and pushes KV streams as soon as LEN_LOCK is ready, then overlaps ROW/OUT BD
// and RTP setup with KV streaming before waiting on BDW_LOCK.
//===----------------------------------------------------------------------===//

#pragma once

#include "attn_fused_mx_params.hpp"
#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

namespace attn_fused_mx {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

inline void decode(npu_utils::npu_sequence &seq, int kv_rows, Bind pos, Bind qkv, [[maybe_unused]] Bind norm, Bind k,
                   Bind v, Bind out) {
  if (kv_rows < 2 * BLK || kv_rows % BLK)
    throw std::invalid_argument(std::format("attn_fused_mx: kv_rows {} must be a multiple of {} and at least {}",
                                            kv_rows, BLK, 2 * BLK));
  const uint32_t head_words = (uint32_t)kv_rows * MX_ROW_WORDS, every = UNITS * BLOCK_WORDS;
  const uint32_t n_max = (uint32_t)kv_rows / (UNITS * BLK) + 2;
  auto mm2s = [](int c, int ch) { return shim_channel{c, dma_dir::mm2s, ch}; };
  auto o_ch = [](int c, int h) { return shim_channel{c, dma_dir::s2mm, h}; };
  auto bd_word = [](const shim_channel &ch, uint32_t bd, uint32_t word) {
    return npu_utils::npu_sequence::shim_bd_addr(ch, bd, word);
  };

  // 1. Start header DMAs on all active columns immediately.
  std_ops::BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c])
      continue;
    batch.linear(mm2s(c, 0), SHIM_BD_PARAM, Dtype::word, pos, 0, POS_WORDS);
    batch.linear(mm2s(c, 0), SHIM_BD_HDR, Dtype::word, qkv, 0, QKV_WORDS);
    if constexpr (HAS_QK_NORM)
      batch.linear(mm2s(c, 0), SHIM_BD_HDR + 1, Dtype::word, norm, 0, 2 * ROW_WORDS);
  }
  batch.emit();

  // 2. Pre-write KV shim BDs while pos/qkv headers stream into the columns.
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c])
      continue;
    for (int t = 0; t < 2 * COL_HEADS; ++t) {
      const Bind &b = t & 1 ? v : k;
      batch.copy(mm2s(c, t), (uint32_t)SHIM_BD_KV[t], Dtype::word, b,
                 (COL_HEAD0[c] + (t >> 1)) * head_words + COL_UNIT0[c] * BLOCK_WORDS,
                 {n_max, 1, (uint32_t)(COL_UNITS[c] * BLK), MX_ROW_WORDS},
                 {every, 0, MX_ROW_WORDS, 1}, false, false);
    }
  }
  batch.emit();

  // 3. Patch KV BD lengths and push KV streams immediately as each column's LEN_LOCK arrives.
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c])
      continue;
    const std::string len = std::format("_{}_0", c);
    seq.lock_acquire(LEN_LOCK_NAME + len, 1);
    std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr(LEN_BUF_NAME + len, LEN_IDX_WORDS)}};
    for (int t = 0; t < 2 * COL_HEADS; ++t)
      ops.push_back(npu_utils::uc_write32_d{bd_word(mm2s(c, t), SHIM_BD_KV[t], 2), 0});
    for (int t = 0; t < 2 * COL_HEADS; ++t)
      ops.push_back(npu_utils::uc_write32{launch::ShimTile(c).chan(dma_dir::mm2s, t).queue,
                                          (uint32_t)SHIM_BD_KV[t] & 0xfu});
    seq.npu_uc_bundle(ops);
  }

  // 4. Overlap ROW/OUT shim BD setup and RTP signaling with active KV streaming + attention compute.
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c] || COL_UNIT0[c] != 0)
      continue;
    for (int h = 0; h < COL_HEADS; ++h) {
      batch.linear(o_ch(c, h), (uint32_t)SHIM_BD_ROW[h], Dtype::word, k, COL_HEAD0[c] * head_words, MX_ROW_WORDS,
                   false, false);
      batch.linear(o_ch(c, h), (uint32_t)SHIM_BD_ROW[h] + 1, Dtype::word, v, COL_HEAD0[c] * head_words,
                   MX_ROW_WORDS, false, false);
      batch.linear(o_ch(c, h), SHIM_BD_OUT[h], Dtype::word, out, (COL_HEAD0[c] + h) * Q_WORDS, Q_WORDS, false, false);
    }
  }
  batch.emit();

  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c] || COL_UNIT0[c] != 0)
      continue;
    const std::string core = std::format("_{}_{}", c, BDW_ROW);
    const std::string rtp = RTP_BUF_NAME + core;
    std::vector<npu_utils::uc_op> ops;
    for (int t = 0; t < 2; ++t) {
      ops.push_back(npu_utils::uc_read32{(uint32_t)(2 * t), bd_word(o_ch(c, 0), SHIM_BD_ROW[0] + t, 1)});
      ops.push_back(npu_utils::uc_read32{(uint32_t)(2 * t + 1), bd_word(o_ch(c, 0), SHIM_BD_ROW[0] + t, 0)});
    }
    for (int t = 0; t < 2; ++t) {
      const uint32_t at = seq.buffer_addr(rtp, t ? RTP_IDX_V_BD : RTP_IDX_K_BD, 2);
      ops.push_back(npu_utils::uc_write32_d{at, (uint32_t)(2 * t)});
      ops.push_back(npu_utils::uc_write32_d{at + 4, (uint32_t)(2 * t + 1)});
    }
    ops.push_back(npu_utils::uc_write32{seq.buffer_addr(rtp, RTP_IDX_KV_ROWS), (uint32_t)kv_rows});
    seq.npu_uc_bundle(ops);
    seq.set_lock_value(RTP_LOCK_NAME + core, 1);

    // 5. Patch cache row BDs at pos and push ROW + OUT S2MM BDs.
    const std::string bdw = BDW_BUF_NAME + core;
    seq.lock_acquire(BDW_LOCK_NAME + core, 1);
    ops.clear();
    uint32_t reg = 0;
    for (int h = 0; h < COL_HEADS; ++h)
      for (int t = 0; t < 2; ++t)
        for (uint32_t w = 0; w < 2; ++w)
          ops.push_back(npu_utils::uc_read32{reg++, seq.buffer_addr(bdw, BDW_IDX_ROW + 2 * (2 * h + t) + w)});
    reg = 0;
    for (int h = 0; h < COL_HEADS; ++h)
      for (int t = 0; t < 2; ++t)
        for (uint32_t w = 0; w < 2; ++w)
          ops.push_back(npu_utils::uc_write32_d{bd_word(o_ch(c, h), SHIM_BD_ROW[h] + t, w), reg++});
    for (int h = 0; h < COL_HEADS; ++h) {
      const uint32_t q = launch::ShimTile(c).chan(dma_dir::s2mm, h).queue;
      ops.push_back(npu_utils::uc_write32{q, (uint32_t)SHIM_BD_ROW[h] & 0xfu});
      ops.push_back(npu_utils::uc_write32{q, ((uint32_t)SHIM_BD_ROW[h] + 1) & 0xfu});
    }
    seq.npu_uc_bundle(ops);
    for (int h = 0; h < COL_HEADS; ++h)
      seq.npu_push_bd(o_ch(c, h), SHIM_BD_OUT[h], true);
  }

  for (int c = 0; c < COLS; ++c)
    if (COL_UNITS[c] && COL_UNIT0[c] == 0)
      for (int h = 0; h < COL_HEADS; ++h)
        seq.npu_dma_wait(o_ch(c, h));
}

/// decode as an op of an app (program attn_fused_mxint8/attn_fused_mx).
struct metadata : npu_utils::npu_metadata {
  metadata(int kv_rows, Bind pos, Bind qkv, Bind norm, Bind k, Bind v, Bind out)
      : npu_metadata("attn_fused_mxint8/attn_fused_mx", seq_gen), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm), k(k),
        v(v), out(out) {}
  int kv_rows;
  Bind pos, qkv, norm, k, v, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    decode(seq, op.kv_rows, op.pos, op.qkv, op.norm, op.k, op.v, op.out);
  }
};

} // namespace attn_fused_mx
