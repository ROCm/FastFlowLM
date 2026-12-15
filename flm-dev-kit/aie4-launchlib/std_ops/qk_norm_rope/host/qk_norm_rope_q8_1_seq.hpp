//===- qk_norm_rope_q8_1_seq.hpp - the sequence of qk_norm_rope_q8_1 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "qk_norm_rope_q8_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qk_norm_rope_q8 {

using npu_utils::dma_dir;
using npu_utils::shim_channel;
using std_ops::BdBatch;

inline int used_cols(int L, int cols = 0) {
  return cols > 0 ? std::min(cols, (int)COLS) : L <= ONE_COL_ROWS ? 1 : L <= TWO_COL_ROWS ? 2 : RUN_COLS;
}

inline uint32_t col_rows(int L, int c, int cols = 0) {
  cols = used_cols(L, cols);
  return c < cols ? (uint32_t)(L / cols + (c < L % cols)) : 0;
}
inline uint32_t col_row0(int L, int c, int cols = 0) {
  cols = used_cols(L, cols);
  return (uint32_t)(c * (L / cols) + std::min(c, L % cols));
}

inline void sequence_pass(npu_utils::npu_sequence &seq, int Lp, int p0, int cols, int kv_rows, Bind pos, Bind qkv,
                          Bind norm, Bind rope, Bind q, Bind k, Bind v, bool rope_per_chunk) {
  using npu_utils::npu_sequence;
  using npu_utils::uc_read32;
  using npu_utils::uc_write32_d;
  auto rope_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_Q_AUX}; };
  auto ropek_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_K_AUX}; };
  auto out_ch = [](int c) { return shim_channel{c, dma_dir::s2mm, SHIM_S2MM_KV}; };
  const uint32_t head_rows = (uint32_t)kv_rows * Q8_ROW_WORDS;
  const bool one_bd = head_rows <= 0x3fffff;
  const uint32_t out_bds = one_bd ? 2 : 2 * KV_HEADS, out_step = one_bd ? KV_HEADS : 1;

  BdBatch batch(seq);
  std::vector<npu_utils::uc_op> base;
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = col_rows(Lp, c, cols), r0 = (uint32_t)p0 + col_row0(Lp, c, cols);
    if (!n)
      continue;
    const std::string rtp = RTP_BUF_NAME + std::format("_{}_{}", c, K_CORE);

    std::vector<npu_utils::uc_op> reads, writes;
    uint32_t regs = 0;
    auto base_words = [&](shim_channel ch, uint32_t bd, uint32_t rtp_index) {
      const uint32_t at = seq.buffer_addr(rtp, rtp_index, 2);
      reads.push_back(uc_read32{regs, npu_sequence::shim_bd_addr(ch, bd, 1)});
      reads.push_back(uc_read32{regs + 1, npu_sequence::shim_bd_addr(ch, bd, 0)});
      writes.push_back(uc_write32_d{at, regs});
      writes.push_back(uc_write32_d{at + 4, regs + 1});
      regs += 2;
    };
    if (!rope_per_chunk) {
      batch.linear(rope_ch(c), BD_ROPE_Q, Dtype::bf16, rope, 0, n * ROPE_DIM, false, false);
      batch.copy(ropek_ch(c), BD_ROPE_K, Dtype::bf16, rope, 0, {1, KV_HEADS, n, ROPE_DIM}, {0, 0, ROPE_DIM, 1}, false,
                 false);
      base_words(rope_ch(c), BD_ROPE_Q, RTP_IDX_ROPE_BD);
    }
    for (uint32_t j = 0; j < out_bds; ++j) {
      const Bind &t = j < out_bds / 2 ? k : v;
      const uint32_t head = one_bd ? 0 : j % KV_HEADS;
      batch.copy(out_ch(c), BD_OUT + out_step * j, Dtype::word, t, head * head_rows,
                 {1, one_bd ? (uint32_t)KV_HEADS : 1u, one_bd ? n : 1u, one_bd ? (uint32_t)Q8_ROW_WORDS : n * Q8_ROW_WORDS},
                 {0, one_bd ? head_rows : 0u, one_bd ? (uint32_t)Q8_ROW_WORDS : 0u, 1}, false, false);
    }
    base_words(out_ch(c), BD_OUT, RTP_IDX_K_BD);
    base_words(out_ch(c), BD_OUT + KV_HEADS, RTP_IDX_V_BD);
    base.insert(base.end(), reads.begin(), reads.end());
    base.insert(base.end(), writes.begin(), writes.end());

    for (int r = 0; r < Q_CORES; ++r)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), RTP_IDX_ROW_COUNT), n);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_ROW_COUNT), n);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_KV_ROWS), (uint32_t)kv_rows);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_ROW0), r0);
    batch.linear(ropek_ch(c), BD_PARAM, Dtype::i32, pos, 0, PARAM_LEN);
    batch.linear(ropek_ch(c), BD_K_NORM, Dtype::bf16, norm, HEAD_DIM - K_HDR_PAD_LEN, K_HDR_PAD_LEN + HEAD_DIM);
    batch.copy({c, dma_dir::mm2s, SHIM_MM2S_K}, BD_KV, Dtype::word, qkv, r0 * QKV_ROW_WORDS + K_AT_WORDS,
               {1, 2 * KV_HEADS, n, HEAD_Q8_WORDS}, {0, HEAD_Q8_WORDS, QKV_ROW_WORDS, 1});
    batch.copy(rope_ch(c), BD_Q_NORM, Dtype::bf16, norm, 0, {1, W_PIECES, Q_CORES, ROPE_DIM}, {0, ROPE_DIM, 0, 1});
    batch.copy({c, dma_dir::mm2s, SHIM_MM2S_Q}, BD_Q, Dtype::word, qkv, r0 * QKV_ROW_WORDS, {1, 1, n, QQ8_ROW_WORDS},
               {0, 0, QKV_ROW_WORDS, 1});
    if (rope_per_chunk) {
      batch.linear(rope_ch(c), BD_ROPE_Q, Dtype::bf16, rope, r0 * ROPE_DIM, n * ROPE_DIM);
      batch.copy(ropek_ch(c), BD_ROPE_K, Dtype::bf16, rope, r0 * ROPE_DIM, {1, KV_HEADS, n, ROPE_DIM},
                 {0, 0, ROPE_DIM, 1});
    }
    batch.linear({c, dma_dir::s2mm, SHIM_S2MM_Q}, BD_Q_OUT, Dtype::word, q, r0 * QQ8_ROW_WORDS, n * QQ8_ROW_WORDS, true);
  }
  batch.emit(base);

  for (int c = 0; c < COLS; ++c) {
    if (!col_rows(Lp, c, cols))
      continue;
    const std::string tag = std::format("_{}_{}", c, K_CORE), bdw = BDW_BUF_NAME + tag;
    seq.lock_acquire(BDW_LOCK_NAME + tag, 1);
    std::vector<npu_utils::uc_op> rd, wr;
    uint32_t regs = 0;
    auto flush = [&] {
      rd.insert(rd.end(), wr.begin(), wr.end());
      if (!rd.empty())
        seq.npu_uc_bundle(rd);
      rd.clear(), wr.clear(), regs = 0;
    };
    auto copy_words = [&](uint32_t src, const std::vector<std::pair<shim_channel, uint32_t>> &to) {
      if (regs + 2 > 8)
        flush();
      rd.push_back(uc_read32{regs, src});
      rd.push_back(uc_read32{regs + 1, src + 4});
      for (const auto &[ch, bd] : to) {
        wr.push_back(uc_write32_d{npu_sequence::shim_bd_addr(ch, bd, 0), regs});
        wr.push_back(uc_write32_d{npu_sequence::shim_bd_addr(ch, bd, 0) + 4, regs + 1});
      }
      regs += 2;
    };
    auto push = [&](shim_channel ch, uint32_t bd) {
      wr.push_back(npu_utils::uc_write32{launch::ShimTile(ch.col).chan(ch.dir, ch.channel).queue, bd & 0xf});
    };
    if (!rope_per_chunk) {
      copy_words(seq.buffer_addr(bdw, BDW_IDX_ROPE, 2), {{rope_ch(c), (uint32_t)BD_ROPE_Q}, {ropek_ch(c), (uint32_t)BD_ROPE_K}});
      push(rope_ch(c), BD_ROPE_Q);
      push(ropek_ch(c), BD_ROPE_K);
    }
    for (uint32_t j = 0; j < out_bds; ++j) {
      copy_words(seq.buffer_addr(bdw, BDW_IDX_OUT + 2 * out_step * j, 2), {{out_ch(c), BD_OUT + out_step * j}});
      if (j + 1 < out_bds)
        push(out_ch(c), BD_OUT + out_step * j);
    }
    flush();
    seq.npu_push_bd(out_ch(c), BD_OUT + out_step * (out_bds - 1), true);
  }
  for (int c = 0; c < COLS; ++c)
    if (col_rows(Lp, c, cols)) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Q});
      seq.npu_dma_wait(out_ch(c));
    }
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope,
                     Bind q, Bind k, Bind v, bool rope_per_chunk = false, int cols = 0) {
  if (L < 1 || kv_rows < L)
    throw std::invalid_argument(std::format("qk_norm_rope_q8_1: L {} is less than 1, or kv_rows {} is less than L", L, kv_rows));
  if ((uint64_t)L * QKV_ROW_WORDS * 4 + qkv.byte_offset > UINT32_MAX ||
      (uint64_t)L * QQ8_ROW_BYTES + q.byte_offset > UINT32_MAX)
    throw std::invalid_argument(std::format("qk_norm_rope_q8_1: L {}: the qkv or q rows are past 4 GiB", L));
  const int ncols = used_cols(L, cols);
  const int most = ncols * BD_ROWS_MAX;
  const int passes = (L + most - 1) / most;
  for (int p = 0; p < passes; ++p)
    sequence_pass(seq, L / passes + (p < L % passes), p * (L / passes) + std::min(p, L % passes), ncols, kv_rows, pos,
                  qkv, norm, rope, q, k, v, rope_per_chunk);
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k, Bind v,
           bool rope_per_chunk = false, int cols = 0)
      : npu_metadata("qk_norm_rope_q8_1/qk_norm_rope_q8", seq_gen), L(L), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm),
        rope(rope), q(q), k(k), v(v), rope_per_chunk(rope_per_chunk), cols(cols) {}
  int L, kv_rows;
  Bind pos, qkv, norm, rope, q, k, v;
  bool rope_per_chunk;
  int cols;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.kv_rows, self.pos, self.qkv, self.norm, self.rope, self.q, self.k, self.v,
             self.rope_per_chunk, self.cols);
  }
};

} // namespace qk_norm_rope_q8
