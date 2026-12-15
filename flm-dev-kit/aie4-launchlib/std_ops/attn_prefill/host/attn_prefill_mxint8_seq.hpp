//===- attn_prefill_mxint8_seq.hpp - the sequence of attn_prefill_mx ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows (tokens at pos .. pos + L - 1) of causal attention (HAS_GATE: gated: out x sigmoid(gate)) against MX33
// K/V caches 0 .. pos + L - 1, for each L and each pos + L up to the cache rows (namespace attn_prefill_mx below).
// Two images in package attn_prefill_mxint8:
//   - attn_prefill_mx_s (use_short(L), <= 2 rounds on split_heads or 1 round else): 1-phase direct MX33 K and V.
//   - attn_prefill_mx   (!use_short(L)): Phase 1 dequantizes+transposes V once across all 12 cores into bf16 V^T
//                       in scratch (K stays MX33 in DDR); Phase 2 streams MX33 K to qk_mx64 and bf16 V^T to PORT_V.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "attn_prefill_mx_params.hpp"
#include "attn_prefill_mx_s_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace attn_prefill_mx {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

inline constexpr int HEAD_DIM = attn_prefill_mx_v::HEAD_DIM;
inline constexpr int Q_HEADS = attn_prefill_mx_v::Q_HEADS;
inline constexpr int KV_HEADS = attn_prefill_mx_v::KV_HEADS;
inline constexpr bool HAS_GATE = attn_prefill_mx_v::HAS_GATE;
inline constexpr int GROUP = attn_prefill_mx_v::GROUP;
inline constexpr int ROWS_Q = attn_prefill_mx_v::ROWS_Q;
inline constexpr int TOKENS = attn_prefill_mx_v::TOKENS;
inline constexpr int BLK = attn_prefill_mx_v::BLK;
inline constexpr int COLS = attn_prefill_mx_v::COLS;
inline constexpr int ROWS = attn_prefill_mx_v::ROWS;
inline constexpr int PASS = attn_prefill_mx_v::PASS;
inline constexpr int MX_ROW_BYTES = attn_prefill_mx_v::MX_ROW_BYTES;
inline constexpr int MX_ROW_WORDS = attn_prefill_mx_v::MX_ROW_WORDS;
inline constexpr int MX_POP_WORDS = attn_prefill_mx_v::MX_POP_WORDS;
inline constexpr int QM_WORDS = attn_prefill_mx_v::QM_WORDS;
inline constexpr int QM_CORE_WORDS = attn_prefill_mx_v::QM_CORE_WORDS;
inline constexpr int HDR_WORDS = std::max(attn_prefill_mx_v::HDR_WORDS, attn_prefill_mx_s::HDR_WORDS);
inline constexpr int TRACE_L = attn_prefill_mx_v::TRACE_L;
inline constexpr int TRACE_POS = attn_prefill_mx_v::TRACE_POS;
inline constexpr int TRACE_BLOCKS = attn_prefill_mx_v::TRACE_BLOCKS;
inline constexpr int TRACE_KV_ROWS = attn_prefill_mx_v::TRACE_KV_ROWS;

/// The key blocks of a call at pos: pos + L keys, rounded up to ROWS blocks.
inline int key_blocks(int pos, int L) { return (pos + L + BLK * ROWS - 1) / (BLK * ROWS) * ROWS; }

/// A short call: column c runs only kv head c, on all groups, so kv heads run in parallel.
inline bool split_heads(int L) { return L <= 2 * ROWS * TOKENS && KV_HEADS > 1 && KV_HEADS <= COLS; }

/// The token groups of column c.
inline int col_groups(int L, int c) {
  const int groups = (L + TOKENS - 1) / TOKENS;
  if (split_heads(L))
    return c < KV_HEADS ? groups : 0;
  return groups > c ? (groups - c + COLS - 1) / COLS : 0;
}

inline int group0(int L, int c) { return split_heads(L) ? 0 : c; }
inline int group_stride(int L) { return split_heads(L) ? 1 : COLS; }
inline int col_rounds(int L, int c) { return (col_groups(L, c) + ROWS - 1) / ROWS; }

/// True when each key block is visited at most 1-2 times per column: 1-phase direct MX33 V avoids Phase-1 overhead.
inline bool use_short(int L) { return L <= 2 * TOKENS; }

inline int k_classes_of(int L) { return use_short(L) ? attn_prefill_mx_s::K_CLASSES : attn_prefill_mx_v::K_CLASSES; }
inline int class_rounds(int L) {
  const int kc = k_classes_of(L);
  return (col_rounds(L, 0) + kc - 1) / kc;
}

inline int class_blocks(int pos, int L, int blocks, int c, int i) {
  const int j = std::min(col_rounds(L, c), (i + 1) * class_rounds(L)) - 1;
  const int last = std::min(L, TOKENS * (group0(L, c) + group_stride(L) * (ROWS * j + ROWS - 1) + 1)) - 1;
  return std::min(blocks, ((pos + last) / BLK + PASS) / PASS * PASS);
}

/// Phase-1 V blocks dequantized per head on column c (blocks c, c + COLS, ... < blocks).
inline int dq_units(int blocks, int c) { return (blocks - c + COLS - 1) / COLS; }
inline int dq_pad(int blocks, int c) {
  constexpr int G = attn_prefill_mx_v::DQ_GROUP;
  return (G - (KV_HEADS * dq_units(blocks, c)) % G) % G;
}

/// Host word index in `hdr` that lands at word `i` of the core L1 header buffer:
///   attn_prefill_mx_s: 32 words at key 0 half 0 (`0..31`) + 32 words at key 1 half 0 (`66..97`).
///   attn_prefill_mx  : three 128-B-aligned 32-word vectors in L1: `kv0[0..31]`, `kv1[0..31]`, `kv0[32*33..32*33+31]`.
inline int hdr_at_s(int i) { return (i >> 5) * MX_ROW_WORDS + (i & 31); }
inline int hdr_at(int i) { return hdr_at_s(i); }

inline void pack_header(int32_t *hdr, int pos, int L, int blocks, bool all = false) {
  if (use_short(L)) {
    namespace S = attn_prefill_mx_s;
    hdr[hdr_at_s(S::HDR_IDX_POS)] = pos;
    hdr[hdr_at_s(S::HDR_IDX_L)] = L;
    hdr[hdr_at_s(S::HDR_IDX_PER)] = class_rounds(L);
    hdr[hdr_at_s(S::HDR_IDX_HEADS)] = split_heads(L) ? 1 : KV_HEADS;
    hdr[hdr_at_s(S::HDR_IDX_GSTRIDE)] = group_stride(L);
    for (int c = 0; c < COLS; ++c) {
      hdr[hdr_at_s(S::HDR_IDX_ROUNDS + c)] = col_rounds(L, c);
      for (int i = 0; i < S::K_CLASSES; ++i) {
        const int nb = i * class_rounds(L) < col_rounds(L, c) ? (all ? blocks : class_blocks(pos, L, blocks, c, i)) : 0;
        hdr[hdr_at_s(S::HDR_IDX_LEN + S::K_CLASSES * c + i)] = nb * S::MX_BLOCK_WORDS;
        hdr[hdr_at_s(S::HDR_IDX_NB + S::K_CLASSES * c + i)] = nb;
      }
    }
    return;
  }
  namespace V = attn_prefill_mx_v;
  hdr[hdr_at(V::HDR_IDX_POS)] = pos;
  hdr[hdr_at(V::HDR_IDX_L)] = L;
  hdr[hdr_at(V::HDR_IDX_PER)] = class_rounds(L);
  hdr[hdr_at(V::HDR_IDX_HEADS)] = split_heads(L) ? 1 : KV_HEADS;
  hdr[hdr_at(V::HDR_IDX_GSTRIDE)] = group_stride(L);
  for (int c = 0; c < COLS; ++c) {
    const int cnt = dq_units(blocks, c);
    hdr[hdr_at(V::HDR_IDX_ROUNDS + c)] = col_rounds(L, c);
    hdr[hdr_at(V::HDR_IDX_DQ_CNT + c)] = cnt;
    hdr[hdr_at(V::HDR_IDX_DQ_IN + c)] = cnt * V::MX_BLOCK_WORDS;
    hdr[hdr_at(V::HDR_IDX_DQ_OUT + c)] = cnt * V::SBLOCK_WORDS;
    hdr[hdr_at(V::HDR_IDX_DQ_END + c)] = (cnt + dq_pad(blocks, c)) * V::SBLOCK_WORDS;
    for (int i = 0; i < V::K_CLASSES; ++i) {
      const int nb = i * class_rounds(L) < col_rounds(L, c) ? (all ? blocks : class_blocks(pos, L, blocks, c, i)) : 0;
      hdr[hdr_at(V::HDR_IDX_KLEN + V::K_CLASSES * c + i)] = nb * V::MX_BLOCK_WORDS;
      hdr[hdr_at(V::HDR_IDX_VLEN + V::K_CLASSES * c + i)] = nb * V::BLOCK_WORDS;
    }
  }
}

/// bf16 elements of scratch: V^T blocks of all kv heads (K stays MX33 in DDR) plus the pad dump area.
inline size_t scratch_elems(int blocks) {
  namespace V = attn_prefill_mx_v;
  return ((size_t)KV_HEADS * (size_t)blocks * V::SBLOCK_WORDS + V::DUMP_WORDS) * 2;
}

namespace detail {

inline void prefill_s(npu_utils::npu_sequence &seq, int L, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate,
                      Bind k, Bind v, Bind scratch, Bind out) {
  namespace S = attn_prefill_mx_s;
  const Dtype i32{4};
  const uint32_t mx_head_words = (uint32_t)kv_rows * MX_ROW_WORDS, row_words = KV_HEADS * QM_WORDS;
  [[maybe_unused]] const uint32_t gate_words = (uint32_t)(gate_stride / 128) * MX_POP_WORDS;
  const uint32_t step = group_stride(L) * TOKENS;
  const uint32_t per = class_rounds(L);
  const bool split = split_heads(L);
  const int heads = split ? 1 : KV_HEADS;

  {
    std_ops::BdBatch b(seq);
    for (int c = 0; c < COLS; ++c) {
      b.copy({c, dma_dir::mm2s, S::SHIM_K}, S::SHIM_BD_HDR_K, i32, hdr, 0,
             {1, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {0, 0, S::MX_POP_WORDS, 1});
      b.copy({c, dma_dir::mm2s, S::SHIM_V}, S::SHIM_BD_HDR_V, i32, hdr, 0,
             {1, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {0, 0, S::MX_POP_WORDS, 1});
    }
    b.emit();
  }
  for (int c = 0; c < COLS; ++c)
    seq.lock_acquire(std::format("{}_{}_0", S::HDR_LOCK_NAME, c), 1);

  for (int j = 0; j < heads; ++j) {
    // Wave 0: configure Q, Gate, Out, and K/V class 0 across all active columns, then immediately push class 0!
    {
      std_ops::BdBatch b0(seq);
      std::vector<npu_utils::uc_op> ops0;
      uint32_t r_idx = 0;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n;
        const shim_channel ck{c, dma_dir::mm2s, S::SHIM_K}, cv{c, dma_dir::mm2s, S::SHIM_V};
        const shim_channel cq{c, dma_dir::mm2s, S::SHIM_Q}, co{c, dma_dir::s2mm, S::SHIM_OUT};
        [[maybe_unused]] const shim_channel cg{c, dma_dir::mm2s, S::SHIM_G};
        const std::string hbuf = S::HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QM_WORDS;

        b0.copy(cq, S::SHIM_BD_Q, i32, q, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1});
        if constexpr (HAS_GATE)
          b0.copy(cg, S::SHIM_BD_GATE, i32, gate, g0 * TOKENS * gate_words + h * QM_WORDS,
                  {n, 1, TOKENS, QM_WORDS}, {step * gate_words, 0, gate_words, 1});
        if (pad) {
          b0.linear(cq, S::SHIM_BD_Q + 1, i32, scratch, 0, pad * QM_CORE_WORDS);
          if constexpr (HAS_GATE)
            b0.linear(cg, S::SHIM_BD_GATE + 1, i32, scratch, 0, pad * QM_CORE_WORDS);
        }
        b0.copy(ck, S::SHIM_BD_K, i32, k, h * mx_head_words,
                {2, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {S::PASS_KV_WORDS, 0, S::MX_POP_WORDS, 1}, false, false);
        b0.copy(cv, S::SHIM_BD_V, i32, v, h * mx_head_words,
                {2, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {S::PASS_KV_WORDS, 0, S::MX_POP_WORDS, 1}, false, false);
        b0.copy(co, S::SHIM_BD_OUT, i32, out, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1}, pad == 0);
        if (pad)
          b0.linear(co, S::SHIM_BD_OUT + 1, i32, scratch, 0, pad * QM_CORE_WORDS, true);

        ops0.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, S::HDR_IDX_LEN + S::K_CLASSES * c)});
        ops0.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, S::SHIM_BD_K, 2), r_idx});
        ops0.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, S::SHIM_BD_V, 2), r_idx});
        ++r_idx;
      }
      b0.emit(ops0);
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS;
        const uint32_t rep = std::min(per, rounds) - 1;
        seq.npu_push_bd({c, dma_dir::mm2s, S::SHIM_K}, S::SHIM_BD_K, false, rep);
        seq.npu_push_bd({c, dma_dir::mm2s, S::SHIM_V}, S::SHIM_BD_V, false, rep);
      }
    }

    // Remaining classes i >= 1 configured and pushed while class 0 is already running on the NPU
    for (uint32_t i = 1; i < S::K_CLASSES; ++i) {
      std_ops::BdBatch bi(seq);
      std::vector<npu_utils::uc_op> opsi;
      uint32_t r_idx = 0;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
        if (i >= classes)
          continue;
        const shim_channel ck{c, dma_dir::mm2s, S::SHIM_K}, cv{c, dma_dir::mm2s, S::SHIM_V};
        const std::string hbuf = S::HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        bi.copy(ck, S::SHIM_BD_K + i, i32, k, h * mx_head_words,
                {2, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {S::PASS_KV_WORDS, 0, S::MX_POP_WORDS, 1}, false, false);
        bi.copy(cv, S::SHIM_BD_V + i, i32, v, h * mx_head_words,
                {2, 1, 2 * PASS * BLK, S::MX_POP_WORDS}, {S::PASS_KV_WORDS, 0, S::MX_POP_WORDS, 1}, false, false);
        opsi.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, S::HDR_IDX_LEN + S::K_CLASSES * c + i)});
        opsi.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, S::SHIM_BD_K + i, 2), r_idx});
        opsi.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, S::SHIM_BD_V + i, 2), r_idx});
        ++r_idx;
      }
      if (!r_idx)
        break;
      bi.emit(opsi);
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
        if (i >= classes)
          continue;
        const uint32_t rep = std::min(per, rounds - i * per) - 1;
        seq.npu_push_bd({c, dma_dir::mm2s, S::SHIM_K}, S::SHIM_BD_K + i, false, rep);
        seq.npu_push_bd({c, dma_dir::mm2s, S::SHIM_V}, S::SHIM_BD_V + i, false, rep);
      }
    }
    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c))
        seq.npu_dma_wait({c, dma_dir::s2mm, S::SHIM_OUT});
  }
}

inline void prefill_v(npu_utils::npu_sequence &seq, int L, int cap, int kv_rows, int gate_stride, Bind hdr, Bind q,
                      Bind gate, Bind k, Bind v, Bind scratch, Bind out) {
  namespace V = attn_prefill_mx_v;
  const Dtype i32{4};
  const uint32_t mx_head_words = (uint32_t)kv_rows * MX_ROW_WORDS, row_words = KV_HEADS * QM_WORDS;
  const uint32_t cap_words = (uint32_t)cap * V::SBLOCK_WORDS, dump_at = (uint32_t)KV_HEADS * cap_words;
  [[maybe_unused]] const uint32_t gate_words = (uint32_t)(gate_stride / 128) * MX_POP_WORDS;
  const uint32_t step = group_stride(L) * TOKENS;
  const uint32_t per = class_rounds(L);
  const bool split = split_heads(L);
  const int heads = split ? 1 : KV_HEADS;
  const uint32_t max_rounds = (uint32_t)col_rounds(L, 0), max_classes = (max_rounds + per - 1) / per;
  const bool pipe_all = (heads == 2 && max_classes <= 4);
  const bool pipe_kq = (!pipe_all && heads == 2 && max_classes <= 6);

  {
    std_ops::BdBatch bh(seq);
    for (int c = 0; c < COLS; ++c)
      bh.linear({c, dma_dir::mm2s, V::SHIM_K}, V::SHIM_BD_HDR, i32, hdr, 0, V::HDR_WORDS);
    bh.emit();
  }
  for (int c = 0; c < COLS; ++c)
    seq.lock_acquire(std::format("{}_{}_0", V::HDR_LOCK_NAME, c), 1);

  // Phase 1a: launch V -> V^T across all 3 columns immediately!
  {
    std_ops::BdBatch bp1(seq);
    for (int c = 0; c < COLS; ++c) {
      const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K}, co{c, dma_dir::s2mm, V::SHIM_OUT};
      for (int h = 0; h < KV_HEADS; ++h) {
        bp1.copy(ck, uint32_t(V::SHIM_BD_V_IN + h), i32, v, h * mx_head_words + c * V::MX_BLOCK_WORDS,
                 {2, 1, 2 * BLK, V::MX_POP_WORDS}, {COLS * V::MX_BLOCK_WORDS, 0, V::MX_POP_WORDS, 1}, false, false);
        bp1.copy(co, uint32_t(V::SHIM_BD_VT_OUT + h), i32, scratch, h * cap_words + c * V::SBLOCK_WORDS,
                 {2, 1, 16, V::SBLOCK_WORDS / 16}, {COLS * V::SBLOCK_WORDS, 0, V::SBLOCK_WORDS / 16, 1}, false, false);
      }
    }
    bp1.emit();
    for (int c0 = 0; c0 < COLS; c0 += 2) {
      std::vector<npu_utils::uc_op> ops;
      uint32_t r = 0;
      for (int c = c0; c < std::min(COLS, c0 + 2); ++c) {
        const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K}, co{c, dma_dir::s2mm, V::SHIM_OUT};
        const std::string hbuf = V::HDR_BUF_NAME + std::format("_{}_0", c);
        ops.push_back(npu_utils::uc_read32{r, seq.buffer_addr(hbuf, V::HDR_IDX_DQ_IN + c)});
        ops.push_back(npu_utils::uc_read32{r + 1, seq.buffer_addr(hbuf, V::HDR_IDX_DQ_OUT + c)});
        ops.push_back(npu_utils::uc_read32{r + 2, seq.buffer_addr(hbuf, V::HDR_IDX_DQ_END + c)});
        for (int h = 0; h < KV_HEADS; ++h) {
          ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, V::SHIM_BD_V_IN + h, 2), r});
          ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(co, V::SHIM_BD_VT_OUT + h, 2),
                                                uint32_t(h == KV_HEADS - 1 ? r + 2 : r + 1)});
        }
        r += 3;
      }
      seq.npu_uc_bundle(ops);
      for (int c = c0; c < std::min(COLS, c0 + 2); ++c) {
        const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K}, co{c, dma_dir::s2mm, V::SHIM_OUT};
        for (int h = 0; h < KV_HEADS; ++h) {
          seq.npu_push_bd(ck, V::SHIM_BD_V_IN + h);
          seq.npu_push_bd(co, V::SHIM_BD_VT_OUT + h, h == KV_HEADS - 1);
        }
      }
    }
  }

  // Phase 1b (runs on uC 0 behind Phase-1 V -> V^T compute): push head 0's Q + GATE (+ head 1's if pipe_all),
  // and pre-write head 0's OUT BDs (and head 1's OUT BDs if pipe_all, disjoint from VT_OUT = 20..23)!
  {
    std_ops::BdBatch bpre(seq);
    const int pre_heads = pipe_all ? 2 : 1;
    for (int j = 0; j < pre_heads; ++j) {
      const uint32_t bd_q = V::SHIM_BD_Q + 2 * j;
      const uint32_t bd_g = j == 0 ? V::SHIM_BD_GATE : 28;
      const uint32_t bd_o = j == 0 ? V::SHIM_BD_OUT : 30;
      const bool out_tok = !pipe_all || j == 1;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n;
        const shim_channel cq{c, dma_dir::mm2s, V::SHIM_Q}, co{c, dma_dir::s2mm, V::SHIM_OUT};
        [[maybe_unused]] const shim_channel cg{c, dma_dir::mm2s, V::SHIM_G};
        const int h = split ? c : j;
        const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QM_WORDS;
        bpre.copy(cq, bd_q, i32, q, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1});
        if constexpr (HAS_GATE)
          bpre.copy(cg, bd_g, i32, gate, g0 * TOKENS * gate_words + h * QM_WORDS,
                    {n, 1, TOKENS, QM_WORDS}, {step * gate_words, 0, gate_words, 1});
        if (pad) {
          bpre.linear(cq, bd_q + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS);
          if constexpr (HAS_GATE)
            bpre.linear(cg, bd_g + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS);
        }
        bpre.copy(co, bd_o, i32, out, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1},
                  out_tok && pad == 0, false);
        if (pad)
          bpre.linear(co, bd_o + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS, out_tok, false);
      }
    }
    bpre.emit();
  }

  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, V::SHIM_OUT});

  // Phase 2: stream K (MX33) + V^T (bf16) per KV head
  for (int j = 0; j < heads; ++j) {
    const uint32_t bd_k0 = (pipe_all ? 4 * j : (pipe_kq && j == 1 ? 6 : 0)) + V::SHIM_BD_K;
    const uint32_t bd_vt0 = (pipe_all ? 4 * j : 0) + V::SHIM_BD_VT;
    const uint32_t bd_q = V::SHIM_BD_Q + 2 * (j & 1);
    const uint32_t bd_g = (pipe_all && j == 1) ? 28 : V::SHIM_BD_GATE;
    const uint32_t bd_o = (pipe_all && j == 1) ? 30 : V::SHIM_BD_OUT;
    const bool out_prewritten = (j == 0 || pipe_all);
    const bool k_prepushed = (pipe_kq && j == 1);

    if (out_prewritten) {
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n;
        const shim_channel co{c, dma_dir::s2mm, V::SHIM_OUT};
        const bool out_tok = !pipe_all || j == 1;
        seq.npu_push_bd(co, bd_o, out_tok && pad == 0);
        if (pad)
          seq.npu_push_bd(co, bd_o + 1, out_tok);
      }
    }

    // Launch class 0 across all 3 columns immediately!
    {
      std_ops::BdBatch b0(seq);
      std::vector<npu_utils::uc_op> ops0;
      uint32_t r_idx = 0;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n;
        const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K}, cv{c, dma_dir::mm2s, V::SHIM_V};
        const shim_channel cq{c, dma_dir::mm2s, V::SHIM_Q}, co{c, dma_dir::s2mm, V::SHIM_OUT};
        [[maybe_unused]] const shim_channel cg{c, dma_dir::mm2s, V::SHIM_G};
        const int h = split ? c : j;
        const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QM_WORDS;
        const std::string hbuf = V::HDR_BUF_NAME + std::format("_{}_0", c);

        if (j > 0 && !pipe_all) {
          if (!pipe_kq)
            b0.copy(cq, bd_q, i32, q, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1});
          if constexpr (HAS_GATE)
            b0.copy(cg, bd_g, i32, gate, g0 * TOKENS * gate_words + h * QM_WORDS,
                    {n, 1, TOKENS, QM_WORDS}, {step * gate_words, 0, gate_words, 1});
          if (pad) {
            if (!pipe_kq)
              b0.linear(cq, bd_q + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS);
            if constexpr (HAS_GATE)
              b0.linear(cg, bd_g + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS);
          }
          b0.copy(co, bd_o, i32, out, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1}, pad == 0);
          if (pad)
            b0.linear(co, bd_o + 1, i32, scratch, dump_at, pad * QM_CORE_WORDS, true);
        }
        if (!k_prepushed) {
          b0.copy(ck, bd_k0, i32, k, h * mx_head_words,
                  {2, 1, 2 * BLK, V::MX_POP_WORDS}, {V::MX_BLOCK_WORDS, 0, V::MX_POP_WORDS, 1}, false, false);
          ops0.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, V::HDR_IDX_KLEN + V::K_CLASSES * c)});
          ops0.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, bd_k0, 2), r_idx});
          r_idx += 1;
        }
        b0.copy(cv, bd_vt0, i32, scratch, h * cap_words,
                {2, V::TILES, PASS, V::PIECE_WORDS}, {PASS * V::SBLOCK_WORDS, V::OUT_CHUNK_WORDS, V::SBLOCK_WORDS, 1}, false, false);
        ops0.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, V::HDR_IDX_VLEN + V::K_CLASSES * c)});
        ops0.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, bd_vt0, 2), r_idx});
        r_idx += 1;
      }
      b0.emit(ops0);
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS;
        const uint32_t rep = std::min(per, rounds) - 1;
        if (!k_prepushed)
          seq.npu_push_bd({c, dma_dir::mm2s, V::SHIM_K}, bd_k0, false, rep);
        seq.npu_push_bd({c, dma_dir::mm2s, V::SHIM_V}, bd_vt0, false, rep);
      }
    }

    for (uint32_t i = 1; i < max_classes; ++i) {
      std_ops::BdBatch bi(seq);
      std::vector<npu_utils::uc_op> opsi;
      uint32_t r_idx = 0;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
        if (i >= classes)
          continue;
        const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K}, cv{c, dma_dir::mm2s, V::SHIM_V};
        const int h = split ? c : j;
        const std::string hbuf = V::HDR_BUF_NAME + std::format("_{}_0", c);
        if (!k_prepushed) {
          bi.copy(ck, bd_k0 + i, i32, k, h * mx_head_words,
                  {2, 1, 2 * BLK, V::MX_POP_WORDS}, {V::MX_BLOCK_WORDS, 0, V::MX_POP_WORDS, 1}, false, false);
          opsi.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, V::HDR_IDX_KLEN + V::K_CLASSES * c + i)});
          opsi.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, bd_k0 + i, 2), r_idx});
          r_idx += 1;
        }
        bi.copy(cv, bd_vt0 + i, i32, scratch, h * cap_words,
                {2, V::TILES, PASS, V::PIECE_WORDS}, {PASS * V::SBLOCK_WORDS, V::OUT_CHUNK_WORDS, V::SBLOCK_WORDS, 1}, false, false);
        opsi.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, V::HDR_IDX_VLEN + V::K_CLASSES * c + i)});
        opsi.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, bd_vt0 + i, 2), r_idx});
        r_idx += 1;
      }
      if (!r_idx)
        break;
      bi.emit(opsi);
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
        if (i >= classes)
          continue;
        const uint32_t rep = std::min(per, rounds - i * per) - 1;
        if (!k_prepushed)
          seq.npu_push_bd({c, dma_dir::mm2s, V::SHIM_K}, bd_k0 + i, false, rep);
        seq.npu_push_bd({c, dma_dir::mm2s, V::SHIM_V}, bd_vt0 + i, false, rep);
      }
    }

    // For pipe_kq (heads==2, 5 <= max_classes <= 6, e.g. L=1024): pre-push head 1's Q (BDs 14..15) and K (BDs 6..11)
    // right now behind head 0's execution before waiting on head 0's SHIM_OUT!
    if (pipe_kq && j == 0) {
      {
        std_ops::BdBatch bq1(seq);
        for (int c = 0; c < COLS; ++c) {
          const uint32_t n = col_groups(L, c);
          if (!n)
            continue;
          const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n;
          const shim_channel cq{c, dma_dir::mm2s, V::SHIM_Q};
          const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + 1 * QM_WORDS;
          bq1.copy(cq, V::SHIM_BD_Q + 2, i32, q, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1});
          if (pad)
            bq1.linear(cq, V::SHIM_BD_Q + 3, i32, scratch, dump_at, pad * QM_CORE_WORDS);
        }
        bq1.emit();
      }
      for (uint32_t i = 0; i < max_classes; ++i) {
        std_ops::BdBatch bk1(seq);
        std::vector<npu_utils::uc_op> opsk;
        uint32_t r_idx = 0;
        for (int c = 0; c < COLS; ++c) {
          const uint32_t n = col_groups(L, c);
          if (!n)
            continue;
          const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
          if (i >= classes)
            continue;
          const shim_channel ck{c, dma_dir::mm2s, V::SHIM_K};
          const std::string hbuf = V::HDR_BUF_NAME + std::format("_{}_0", c);
          bk1.copy(ck, V::SHIM_BD_K + 6 + i, i32, k, 1 * mx_head_words,
                   {2, 1, 2 * BLK, V::MX_POP_WORDS}, {V::MX_BLOCK_WORDS, 0, V::MX_POP_WORDS, 1}, false, false);
          opsk.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, V::HDR_IDX_KLEN + V::K_CLASSES * c + i)});
          opsk.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, V::SHIM_BD_K + 6 + i, 2), r_idx});
          r_idx += 1;
        }
        bk1.emit(opsk);
        for (int c = 0; c < COLS; ++c) {
          const uint32_t n = col_groups(L, c);
          if (!n)
            continue;
          const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
          if (i >= classes)
            continue;
          const uint32_t rep = std::min(per, rounds - i * per) - 1;
          seq.npu_push_bd({c, dma_dir::mm2s, V::SHIM_K}, V::SHIM_BD_K + 6 + i, false, rep);
        }
      }
    }

    if (!pipe_all || j == 1) {
      for (int c = 0; c < COLS; ++c)
        if (col_groups(L, c))
          seq.npu_dma_wait({c, dma_dir::s2mm, V::SHIM_OUT});
    }
  }
}

} // namespace detail

inline void prefill(npu_utils::npu_sequence &seq, int L, int cap, int kv_rows, int gate_stride, Bind hdr, Bind q,
                    Bind gate, Bind k, Bind v, Bind scratch, Bind out) {
  if (L < 1 || cap < ROWS || cap % ROWS || cap * BLK > kv_rows || (HAS_GATE && gate_stride % 128))
    throw std::invalid_argument(std::format("attn_prefill_mx: L {}, capacity {} blocks (a multiple of {}), kv_rows {}, "
                                            "gate_stride {}", L, cap, ROWS, kv_rows, gate_stride));
  if (use_short(L))
    detail::prefill_s(seq, L, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out);
  else
    detail::prefill_v(seq, L, cap, kv_rows, gate_stride, hdr, q, gate, k, v, scratch, out);
}

inline const char *program_of(int L) {
  return use_short(L) ? "attn_prefill_mxint8/attn_prefill_mx_s" : "attn_prefill_mxint8/attn_prefill_mx";
}

struct metadata : npu_utils::npu_metadata {
  template <bool G = HAS_GATE> requires G
  metadata(int L, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata(program_of(L), seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  template <bool G = HAS_GATE> requires G
  metadata(int L, int blocks, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch,
           Bind out)
      : npu_metadata(program_of(L), seq_gen), L(L), blocks(blocks), kv_rows(kv_rows),
        gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata(program_of(L), seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(0), hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int blocks, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata(program_of(L), seq_gen), L(L), blocks(blocks), kv_rows(kv_rows), gate_stride(0),
        hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  int L, blocks, kv_rows, gate_stride;
  Bind hdr, q, gate, k, v, scratch, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    prefill(seq, op.L, op.blocks, op.kv_rows, op.gate_stride, op.hdr, op.q, op.gate, op.k, op.v, op.scratch, op.out);
  }
};

} // namespace attn_prefill_mx
