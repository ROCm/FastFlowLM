//===- attn_prefill_q8_1_seq.hpp - host sequence for attn_prefill_q8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Q8_1 GQA causal prefill on npu3 (3 columns x 4 cores):
//   q:       [L][Q_HEADS][288 B] (Q8_1)
//   gate:    [L][gate_stride / 256 * 288 B] (Q8_1 view of qkv rows)
//   k, v:    [KV_HEADS][kv_rows][288 B] (Q8_1 KV cache)
//   scratch: [KV_HEADS][cap/2][2][2 * SBLOCK_WORDS * 4 B] + DUMP_WORDS * 4 B (bf16 scratch)
//   out:     [L][Q_HEADS][288 B] (Q8_1)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "attn_prefill_q8_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace attn_prefill_q8 {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

inline int key_blocks(int pos, int L) { return std::max(ROWS, ((pos + L + BLK - 1) / BLK + ROWS - 1) / ROWS * ROWS); }

inline bool split_heads(int L) { return KV_HEADS > 1 && KV_HEADS <= COLS && (L + TOKENS - 1) / TOKENS <= ROWS; }
inline int group_stride(int L) { return split_heads(L) ? 1 : COLS; }
inline int group0(int L, int c) { return split_heads(L) ? 0 : c; }
inline int col_groups(int L, int c) {
  const int g = (L + TOKENS - 1) / TOKENS;
  if (split_heads(L)) return c < KV_HEADS ? g : 0;
  return g > c ? (g - c + COLS - 1) / COLS : 0;
}
inline int col_rounds(int L, int c) { return (col_groups(L, c) + ROWS - 1) / ROWS; }
inline int class_rounds(int L) { return (col_rounds(L, 0) + K_CLASSES - 1) / K_CLASSES; }
inline int class_blocks(int pos, int L, int blocks, int c, int i) {
  const int j = std::min(col_rounds(L, c), (i + 1) * class_rounds(L)) - 1;
  const int last = std::min(L, TOKENS * (group0(L, c) + group_stride(L) * (ROWS * j + ROWS - 1) + 1)) - 1;
  return std::min(blocks, ((pos + last) / BLK + PASS) / PASS * PASS);
}

inline int hdr_at(int i) { return i < 16 ? i : ROW_WORDS - 16 + i; }

inline void pack_header(int32_t *hdr, int pos, int L, int blocks, bool all = false) {
  hdr[hdr_at(HDR_IDX_POS)] = pos;
  hdr[hdr_at(HDR_IDX_L)] = L;
  hdr[hdr_at(HDR_IDX_BLOCKS)] = blocks;
  hdr[hdr_at(HDR_IDX_PER)] = class_rounds(L);
  hdr[hdr_at(HDR_IDX_KV_IN)] = 2 * blocks * Q8_BLOCK_WORDS;
  hdr[hdr_at(HDR_IDX_S_OUT)] = 2 * blocks * SBLOCK_WORDS;
  hdr[hdr_at(HDR_IDX_HEADS)] = split_heads(L) ? 1 : KV_HEADS;
  hdr[hdr_at(HDR_IDX_GSTRIDE)] = group_stride(L);
  for (int c = 0; c < COLS; ++c) {
    hdr[hdr_at(HDR_IDX_ROUNDS + c)] = col_rounds(L, c);
    for (int i = 0; i < K_CLASSES; ++i)
      hdr[hdr_at(HDR_IDX_LEN + K_CLASSES * c + i)] =
          i * class_rounds(L) < col_rounds(L, c) ? (all ? blocks : class_blocks(pos, L, blocks, c, i)) * BLOCK_WORDS : 0;
  }
}

/// bf16 elements of scratch buffer for `blocks` key blocks: interleaved [K pair, V^T pair] per KV head + dump area.
inline size_t scratch_elems(int blocks) {
  return ((size_t)KV_HEADS * (blocks / PASS) * SCRATCH_PAIR_WORDS + DUMP_WORDS) * 2;
}

inline void prefill(npu_utils::npu_sequence &seq, int L, int cap, int kv_rows, int gate_stride, Bind hdr, Bind q,
                    Bind gate, Bind k, Bind v, Bind scratch, Bind out) {
  if (L < 1 || cap < ROWS || cap % ROWS || cap * BLK > kv_rows || gate_stride % 256)
    throw std::invalid_argument(std::format("attn_prefill_q8: L {}, cap {} blocks (mult {}), kv_rows {}, gate_stride {}",
                                            L, cap, ROWS, kv_rows, gate_stride));
  const uint32_t q8_head_words = (uint32_t)kv_rows * Q8_ROW_WORDS;
  const uint32_t row_words = KV_HEADS * QQ8_WORDS;
  const uint32_t gate_words = (uint32_t)(gate_stride / 256) * Q8_ROW_WORDS;
  const uint32_t step = group_stride(L) * TOKENS;
  const uint32_t cap_pair_words = (uint32_t)(cap / PASS) * SCRATCH_PAIR_WORDS;
  const uint32_t dump = KV_HEADS * cap_pair_words;
  const uint32_t per = class_rounds(L);
  const bool split = split_heads(L);

  const Dtype i32{4};
  {
    std_ops::BdBatch bh(seq);
    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c)) bh.linear({c, dma_dir::mm2s, SHIM_K}, SHIM_BD_HDR, i32, hdr, 0, HDR_WORDS);
    bh.emit();
  }
  for (int c = 0; c < COLS; ++c)
    if (col_groups(L, c)) seq.lock_acquire(std::format("{}_{}_0", HDR_LOCK_NAME, c), 1);

  const int heads = split ? 1 : KV_HEADS;
  for (int j = 0; j < heads; ++j) {
    // Phase 0a: launch Phase-1 Q8_1 K (SHIM_Q) + Q8_1 V (SHIM_G) -> bf16 K & V^T pairs in scratch (SHIM_OUT)
    {
      std_ops::BdBatch bv(seq);
      std::vector<npu_utils::uc_op> ops_kv1;
      for (int c = 0; c < COLS; ++c) {
        if (!col_groups(L, c)) continue;
        const shim_channel cq{c, dma_dir::mm2s, SHIM_Q}, cg{c, dma_dir::mm2s, SHIM_G}, co{c, dma_dir::s2mm, SHIM_OUT};
        const std::string hbuf = HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        bv.copy(cq, SHIM_BD_Q_K, i32, k, h * q8_head_words, {2, 2, BLK, Q8_ROW_WORDS},
                {Q8_BLOCK_WORDS, 0, Q8_ROW_WORDS, 1}, false, false);
        bv.copy(cg, SHIM_BD_G_V, i32, v, h * q8_head_words, {2, 2, BLK, Q8_ROW_WORDS},
                {Q8_BLOCK_WORDS, 0, Q8_ROW_WORDS, 1}, false, false);
        bv.linear(co, SHIM_BD_OUT, i32, scratch, h * cap_pair_words, SBLOCK_WORDS, false, false);
        ops_kv1.push_back(npu_utils::uc_read32{0, seq.buffer_addr(hbuf, HDR_IDX_KV_IN)});
        ops_kv1.push_back(npu_utils::uc_read32{1, seq.buffer_addr(hbuf, HDR_IDX_S_OUT)});
        ops_kv1.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cq, SHIM_BD_Q_K, 2), 0});
        ops_kv1.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cg, SHIM_BD_G_V, 2), 0});
        ops_kv1.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(co, SHIM_BD_OUT, 2), 1});
      }
      bv.emit(ops_kv1);
      for (int c = 0; c < COLS; ++c) {
        if (!col_groups(L, c)) continue;
        seq.npu_push_bd({c, dma_dir::mm2s, SHIM_Q}, SHIM_BD_Q_K);
        seq.npu_push_bd({c, dma_dir::mm2s, SHIM_G}, SHIM_BD_G_V);
        seq.npu_push_bd({c, dma_dir::s2mm, SHIM_OUT}, SHIM_BD_OUT, true);
      }
    }

    // Phase 0b (hidden behind Phase-1 compute): configure Phase-2 Q, GATE, K, VT, OUT BDs; queue Q + GATE right behind
    {
      std_ops::BdBatch b2(seq);
      std::vector<npu_utils::uc_op> ops_kv2;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n) continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n, classes = (rounds + per - 1) / per;
        const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, cv{c, dma_dir::mm2s, SHIM_V};
        const shim_channel cq{c, dma_dir::mm2s, SHIM_Q}, cg{c, dma_dir::mm2s, SHIM_G}, co{c, dma_dir::s2mm, SHIM_OUT};
        const std::string hbuf = HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QQ8_WORDS;

        b2.copy(cq, SHIM_BD_Q, i32, q, at, {n, 1, TOKENS, QQ8_WORDS}, {step * row_words, 0, row_words, 1});
        b2.copy(cg, SHIM_BD_GATE, i32, gate, g0 * TOKENS * gate_words + h * QQ8_WORDS, {n, 1, TOKENS, QQ8_WORDS},
                {step * gate_words, 0, gate_words, 1});
        if (pad) {
          b2.linear(cq, SHIM_BD_Q + 1, i32, scratch, dump, pad * QQ8_CORE_WORDS);
          b2.linear(cg, SHIM_BD_GATE + 1, i32, scratch, dump, pad * QQ8_CORE_WORDS);
        }
        b2.copy(co, SHIM_BD_OUT + 1, i32, out, at, {n, 1, TOKENS, QQ8_WORDS}, {step * row_words, 0, row_words, 1},
                pad == 0, false);
        if (pad) b2.linear(co, SHIM_BD_OUT + 2, i32, scratch, dump, pad * QQ8_CORE_WORDS, true, false);

        for (uint32_t i = 0; i < classes; ++i) {
          b2.copy(ck, SHIM_BD_K + i, i32, scratch, h * cap_pair_words, {2, PASS, TILES, PIECE_WORDS},
                  {SCRATCH_PAIR_WORDS, SBLOCK_WORDS, OUT_CHUNK_WORDS, 1}, false, false);
          b2.copy(cv, SHIM_BD_VT + i, i32, scratch, h * cap_pair_words + SCRATCH_HALF_PAIR,
                  {2, TILES, PASS, PIECE_WORDS}, {SCRATCH_PAIR_WORDS, OUT_CHUNK_WORDS, SBLOCK_WORDS, 1}, false, false);
          ops_kv2.push_back(npu_utils::uc_read32{0, seq.buffer_addr(hbuf, HDR_IDX_LEN + K_CLASSES * c + i)});
          ops_kv2.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, SHIM_BD_K + i, 2), 0});
          ops_kv2.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, SHIM_BD_VT + i, 2), 0});
        }
      }
      b2.emit(ops_kv2);
    }

    // Phase 1: wait for ALL active columns to finish writing K + V^T to scratch (race-free when !split)
    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c)) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_OUT});

    // Phase 2: push K, VT, and OUT BDs across all active columns
    for (int c = 0; c < COLS; ++c) {
      const uint32_t n = col_groups(L, c);
      if (!n) continue;
      const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n, classes = (rounds + per - 1) / per;
      const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, cv{c, dma_dir::mm2s, SHIM_V}, co{c, dma_dir::s2mm, SHIM_OUT};
      for (uint32_t i = 0; i < classes; ++i) {
        const uint32_t rep = std::min(per, rounds - i * per) - 1;
        seq.npu_push_bd(ck, SHIM_BD_K + i, false, rep);
        seq.npu_push_bd(cv, SHIM_BD_VT + i, false, rep);
      }
      seq.npu_push_bd(co, SHIM_BD_OUT + 1, pad == 0);
      if (pad) seq.npu_push_bd(co, SHIM_BD_OUT + 2, true);
    }

    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c)) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_OUT});
  }
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill_q8_1/attn_prefill_q8", seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) {
  }
  metadata(int L, int blocks, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch,
           Bind out)
      : npu_metadata("attn_prefill_q8_1/attn_prefill_q8", seq_gen), L(L), blocks(blocks), kv_rows(kv_rows),
        gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) {}
  int L, blocks, kv_rows, gate_stride;
  Bind hdr, q, gate, k, v, scratch, out;

  static void seq_gen(npu_utils::npu_sequence &seq, void *base) {
    const auto &m = *static_cast<const metadata *>(base);
    prefill(seq, m.L, m.blocks, m.kv_rows, m.gate_stride, m.hdr, m.q, m.gate, m.k, m.v, m.scratch, m.out);
  }
};

}  // namespace attn_prefill_q8
