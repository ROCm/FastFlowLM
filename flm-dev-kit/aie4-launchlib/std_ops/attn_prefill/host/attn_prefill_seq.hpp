//===- attn_prefill_seq.hpp - the sequence of attn_prefill_row ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows (tokens at pos .. pos + L - 1) of causal attention (HAS_GATE: gated: out x sigmoid(gate)) against the cache
// rows 0 .. pos + L - 1, for each L
// and each pos + L up to the cache rows (namespace attn_prefill_row below). The old program attn_prefill (16 q rows a
// core, pos read on the device, no `rerun`) was removed (git history:
// 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/attn_prefill/host/attn_prefill_old_seq.hpp).
// The numbers are in attn_prefill_row_params.hpp (attn_prefill/iron/attn_prefill_row_design.py).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "attn_prefill_row_params.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

//===----------------------------------------------------------------------===//
// attn_prefill_row: the same op with 64 q rows a core (attn_prefill/iron/attn_prefill_row_design.py), for each
// pos + L up to the cache rows. One sequence a L: pos and the key count are in the header block. The cores read it;
// the uC of each column copies the shim BD lengths of the call from the header buffer of core (c, 0).
//
// Buffers: hdr     HDR_WORDS int32, made by pack_header(pos, L, blocks) before each call
//          q       [L8][Q_HEADS][HEAD_DIM] bf16 (L8 = L rounded up to TOKENS = 8)
//          gate    [L8] rows of `gate_stride` bf16, the Q_HEADS x HEAD_DIM gate at the start (HAS_GATE only: with no
//                  gate the buffer and the `gate`, `gate_stride` arguments of the app do not exist)
//          k, v    caches [KV_HEADS][kv_rows][HEAD_DIM] bf16; rows 0 .. pos + L - 1 hold data; BLK blocks <= kv_rows
//          scratch scratch_elems(cap) bf16, cap = the key blocks that the app can serve: the op writes the V^T of
//                  each kv head there ([kv head][cap blocks][d tile][64 d][64 keys]) and reads it back; the end is
//                  a dump area
//          out     [L8][Q_HEADS][HEAD_DIM] bf16 (rows after L: garbage)
// `blocks` = key_blocks(pos, L) (key blocks of BLK keys, a multiple of ROWS). The rounds of a column are in at most
// K_CLASSES classes (rounds in a row, by L only); a round reads the blocks that the last token of its class can see
// (class_blocks). Two ways to make an app: metadata(L, kv_rows, ..) serves each pos (cap = kv_rows / BLK);
// metadata(L, blocks, kv_rows, ..) serves the calls with key_blocks(pos, L) <= blocks (cap = blocks, a small scratch).
//===----------------------------------------------------------------------===//
namespace attn_prefill_row {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// The key blocks of a call at pos: pos + L keys, rounded up to ROWS blocks.
inline int key_blocks(int pos, int L) { return (pos + L + BLK * ROWS - 1) / (BLK * ROWS) * ROWS; }

/// A short call (two rounds of one column hold all token groups): column c runs only kv head c, on all groups, so the
/// kv heads run at the same time (one transposer and at most 2 rounds a column; measured: faster up to 2 rounds).
/// Else column c runs the groups c, c + COLS, .. for each kv head in turn.
inline bool split_heads(int L) { return L <= 2 * ROWS * TOKENS && KV_HEADS > 1 && KV_HEADS <= COLS; }

/// The token groups of column c: n = c, c + COLS, .. < groups (split_heads: all groups in each column with a head).
inline int col_groups(int L, int c) {
  const int groups = (L + TOKENS - 1) / TOKENS;
  if (split_heads(L))
    return c < KV_HEADS ? groups : 0;
  return groups > c ? (groups - c + COLS - 1) / COLS : 0;
}

/// The first token group of column c, and the groups from a core to the next one.
inline int group0(int L, int c) { return split_heads(L) ? 0 : c; }
inline int group_stride(int L) { return split_heads(L) ? 1 : COLS; }

/// The rounds of column c.
inline int col_rounds(int L, int c) { return (col_groups(L, c) + ROWS - 1) / ROWS; }

/// The rounds of a class: rounds in a row that read the same key blocks (one shim BD with a repeat count). The same
/// number for each column; column 0 has the most rounds and gets at most K_CLASSES classes.
inline int class_rounds(int L) { return (col_rounds(L, 0) + K_CLASSES - 1) / K_CLASSES; }

/// The key blocks that a round of class i of column c reads at pos: up to the key of the last token of the class,
/// a multiple of PASS, at most `blocks`.
inline int class_blocks(int pos, int L, int blocks, int c, int i) {
  const int j = std::min(col_rounds(L, c), (i + 1) * class_rounds(L)) - 1;  // the last round of the class
  const int last = std::min(L, TOKENS * (group0(L, c) + group_stride(L) * (ROWS * j + ROWS - 1) + 1)) - 1;
  return std::min(blocks, ((pos + last) / BLK + PASS) / PASS * PASS);
}

/// The word of the header block (host) that is word i of the header buffer of a core. The header block goes through the
/// K path (the mem tile gathers 16 words of each key row): the first stream word has the words 0..15 of rows 0 and 1.
inline int hdr_at(int i) { return i < 16 ? i : ROW_WORDS - 16 + i; }

/// The header block of a call (hdr: HDR_WORDS words; the cores keep HDR_BUF_WORDS words: hdr_at). `all`: each round
/// reads all blocks (the trace build).
inline void pack_header(int32_t *hdr, int pos, int L, int blocks, bool all = false) {
  hdr[hdr_at(HDR_IDX_POS)] = pos;
  hdr[hdr_at(HDR_IDX_L)] = L;
  hdr[hdr_at(HDR_IDX_BLOCKS)] = blocks;
  hdr[hdr_at(HDR_IDX_PER)] = class_rounds(L);
  hdr[hdr_at(HDR_IDX_CAP)] = blocks * BLOCK_WORDS;
  hdr[hdr_at(HDR_IDX_HEADS)] = split_heads(L) ? 1 : KV_HEADS;
  hdr[hdr_at(HDR_IDX_GSTRIDE)] = group_stride(L);
  for (int c = 0; c < COLS; ++c) {
    hdr[hdr_at(HDR_IDX_ROUNDS + c)] = col_rounds(L, c);
    for (int i = 0; i < K_CLASSES; ++i)
      hdr[hdr_at(HDR_IDX_LEN + K_CLASSES * c + i)] =
          i * class_rounds(L) < col_rounds(L, c) ? (all ? blocks : class_blocks(pos, L, blocks, c, i)) * BLOCK_WORDS : 0;
  }
}

/// bf16 elements of the scratch buffer of an app for `blocks` key blocks: the V^T of each kv head, then the dump area
/// (ROWS - 1 core items).
inline size_t scratch_elems(int blocks) { return ((size_t)KV_HEADS * blocks + ROWS - 1) * BLOCK_WORDS * 2; }

/// `cap`: the key blocks that the app can serve (the layout of the scratch buffer); a call needs key_blocks <= cap.
/// gate_stride and gate: not used without HAS_GATE.
inline void prefill(npu_utils::npu_sequence &seq, int L, int cap, int kv_rows, int gate_stride, Bind hdr, Bind q,
                    Bind gate, Bind k, Bind v, Bind scratch, Bind out) {
  if (L < 1 || cap < ROWS || cap % ROWS || cap * BLK > kv_rows || (HAS_GATE && gate_stride % 2))
    throw std::invalid_argument(std::format("attn_prefill_row: L {}, capacity {} blocks (a multiple of {}), kv_rows {}, "
                                            "gate_stride {}", L, cap, ROWS, kv_rows, gate_stride));
  constexpr uint32_t TILE_WORDS = BLOCK_WORDS / TILES;  // a V^T d tile of a block: [64 d][64 keys]
  const uint32_t head_words = (uint32_t)kv_rows * ROW_WORDS, row_words = KV_HEADS * Q_WORDS;
  [[maybe_unused]] const uint32_t gate_words = (uint32_t)gate_stride / 2;
  const uint32_t step = group_stride(L) * TOKENS;
  const uint32_t cap_words = (uint32_t)cap * BLOCK_WORDS;
  const uint32_t dump = KV_HEADS * cap_words;  // word offset of the dump area in the scratch buffer
  const uint32_t per = class_rounds(L);
  const bool split = split_heads(L);  // column c runs only kv head c

  // All actions run on uC 0: the tokens of all shims go to the controller of column 0. The columns go in phases
  // (a phase for all columns, then the next phase), so that a wait of one column does not stop the others.
  const Dtype i32{4};
  {
    std_ops::BdBatch bh(seq);
    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c))  // no header: the cores of the column stay at the stream read
        bh.linear({c, dma_dir::mm2s, SHIM_K}, SHIM_BD_HDR, i32, hdr, 0, HDR_WORDS);
    bh.emit();
  }
  for (int c = 0; c < COLS; ++c)
    if (col_groups(L, c))
      seq.lock_acquire(std::format("{}_{}_0", HDR_LOCK_NAME, c), 1);  // the header is in L1 of core (c, 0)
  const int heads = split ? 1 : KV_HEADS;  // the kv heads of a column
  for (int j = 0; j < heads; ++j) {
    // Phase 0a: launch natural V -> V^T transposer across all active columns immediately
    {
      std_ops::BdBatch bv(seq);
      std::vector<npu_utils::uc_op> ops_v;
      uint32_t r_idx = 0;
      for (int c = 0; c < COLS; ++c) {
        if (!col_groups(L, c))
          continue;
        const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, co{c, dma_dir::s2mm, SHIM_OUT};
        const std::string hbuf = HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        bv.linear(ck, SHIM_BD_VNAT, i32, v, h * head_words, BLOCK_WORDS, false, false);
        bv.linear(co, SHIM_BD_OUT, i32, scratch, h * cap_words, BLOCK_WORDS, false, false);
        ops_v.push_back(npu_utils::uc_read32{r_idx, seq.buffer_addr(hbuf, HDR_IDX_CAP)});
        ops_v.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, SHIM_BD_VNAT, 2), r_idx});
        ops_v.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(co, SHIM_BD_OUT, 2), r_idx});
        ++r_idx;
      }
      bv.emit(ops_v);
      for (int c = 0; c < COLS; ++c) {
        if (!col_groups(L, c))
          continue;
        seq.npu_push_bd({c, dma_dir::mm2s, SHIM_K}, SHIM_BD_VNAT);
        seq.npu_push_bd({c, dma_dir::s2mm, SHIM_OUT}, SHIM_BD_OUT, true);
      }
    }

    // Phase 0b (hidden behind Phase-1 V -> V^T compute): configure Q, GATE, K, VT, and OUT BDs across all columns,
    // push Q + GATE immediately, and queue K right behind VNAT on SHIM_K
    {
      std_ops::BdBatch b2(seq);
      std::vector<npu_utils::uc_op> ops_kv;
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n, classes = (rounds + per - 1) / per;
        const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, cv{c, dma_dir::mm2s, SHIM_V}, cq{c, dma_dir::mm2s, SHIM_Q};
        [[maybe_unused]] const shim_channel cg{c, dma_dir::mm2s, SHIM_G};
        const shim_channel co{c, dma_dir::s2mm, SHIM_OUT};
        const std::string hbuf = HDR_BUF_NAME + std::format("_{}_0", c);
        const int h = split ? c : j;
        const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * Q_WORDS;

        b2.copy(cq, SHIM_BD_Q, i32, q, at, {n, 1, TOKENS, Q_WORDS}, {step * row_words, 0, row_words, 1});
        if constexpr (HAS_GATE)
          b2.copy(cg, SHIM_BD_GATE, i32, gate, g0 * TOKENS * gate_words + h * Q_WORDS,
                  {n, 1, TOKENS, Q_WORDS}, {step * gate_words, 0, gate_words, 1});
        if (pad) {
          b2.linear(cq, SHIM_BD_Q + 1, i32, scratch, dump, pad * CORE_WORDS);
          if constexpr (HAS_GATE)
            b2.linear(cg, SHIM_BD_GATE + 1, i32, scratch, dump, pad * CORE_WORDS);
        }
        b2.copy(co, SHIM_BD_OUT + 1, i32, out, at, {n, 1, TOKENS, Q_WORDS}, {step * row_words, 0, row_words, 1},
                pad == 0, false);
        if (pad)
          b2.linear(co, SHIM_BD_OUT + 2, i32, scratch, dump, pad * CORE_WORDS, true, false);
        for (uint32_t i = 0; i < classes; ++i) {
          b2.linear(ck, SHIM_BD_K + i, i32, k, h * head_words, BLOCK_WORDS, false, false);
          b2.copy(cv, SHIM_BD_VT + i, i32, scratch, h * cap_words, {2, TILES, PASS, TILE_WORDS},
                  {PASS * BLOCK_WORDS, TILE_WORDS, BLOCK_WORDS, 1}, false, false);
          ops_kv.push_back(npu_utils::uc_read32{0, seq.buffer_addr(hbuf, HDR_IDX_LEN + K_CLASSES * c + i)});
          ops_kv.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, SHIM_BD_K + i, 2), 0});
          ops_kv.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, SHIM_BD_VT + i, 2), 0});
        }
      }
      b2.emit(ops_kv);
      for (int c = 0; c < COLS; ++c) {
        const uint32_t n = col_groups(L, c);
        if (!n)
          continue;
        const uint32_t rounds = (n + ROWS - 1) / ROWS, classes = (rounds + per - 1) / per;
        for (uint32_t i = 0; i < classes; ++i)
          seq.npu_push_bd({c, dma_dir::mm2s, SHIM_K}, SHIM_BD_K + i, false, std::min(per, rounds - i * per) - 1);
      }
    }

    // Phase 1: as each column's V^T completes in scratch, push pre-written VT and OUT BDs immediately
    for (int c = 0; c < COLS; ++c) {
      const uint32_t n = col_groups(L, c);
      if (!n)
        continue;
      const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n, classes = (rounds + per - 1) / per;
      const shim_channel cv{c, dma_dir::mm2s, SHIM_V}, co{c, dma_dir::s2mm, SHIM_OUT};
      seq.npu_dma_wait(co);
      for (uint32_t i = 0; i < classes; ++i)
        seq.npu_push_bd(cv, SHIM_BD_VT + i, false, std::min(per, rounds - i * per) - 1);
      seq.npu_push_bd(co, SHIM_BD_OUT + 1, pad == 0);
      if (pad)
        seq.npu_push_bd(co, SHIM_BD_OUT + 2, true);
    }

    // Phase 2: wait for head output completion across all active columns
    for (int c = 0; c < COLS; ++c)
      if (col_groups(L, c))
        seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_OUT});
  }
}

/// prefill as an op of an app (program attn_prefill/attn_prefill_row). `rerun` is possible.
/// With HAS_GATE the constructors take `gate_stride` and `gate` (the buffer of the call has them: hdr, q, gate, k, v,
/// scratch, out). Without: no gate_stride and no gate (hdr, q, k, v, scratch, out).
struct metadata : npu_utils::npu_metadata {
  // No delegating constructors: clang resolves a non-dependent delegation at definition and rejects the requires(!G) target.
  /// An app for each pos of the cache: scratch_elems(kv_rows / BLK) bf16 of scratch.
  template <bool G = HAS_GATE> requires G
  metadata(int L, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill/attn_prefill_row", seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) {}
  /// An app for the calls with key_blocks(pos, L) <= blocks: scratch_elems(blocks) bf16 of scratch.
  template <bool G = HAS_GATE> requires G
  metadata(int L, int blocks, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch,
           Bind out)
      : npu_metadata("attn_prefill/attn_prefill_row", seq_gen), L(L), blocks(blocks), kv_rows(kv_rows),
        gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) {}
  /// No gate: the same two forms without `gate_stride` and `gate`.
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill/attn_prefill_row", seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(0), hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) {}
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int blocks, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill/attn_prefill_row", seq_gen), L(L), blocks(blocks), kv_rows(kv_rows), gate_stride(0),
        hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) {}
  int L, blocks, kv_rows, gate_stride;  // gate_stride, gate: not used without HAS_GATE
  Bind hdr, q, gate, k, v, scratch, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    prefill(seq, op.L, op.blocks, op.kv_rows, op.gate_stride, op.hdr, op.q, op.gate, op.k, op.v, op.scratch, op.out);
  }
};

} // namespace attn_prefill_row
