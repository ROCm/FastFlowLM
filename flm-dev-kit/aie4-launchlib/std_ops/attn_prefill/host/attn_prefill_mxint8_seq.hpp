//===- attn_prefill_mxint8_seq.hpp - the sequence of attn_prefill_mx ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows (tokens at pos .. pos + L - 1) of causal attention (HAS_GATE: gated: out x sigmoid(gate)) against the cache
// rows 0 .. pos + L - 1, for each L
// and each pos + L up to the cache rows (namespace attn_prefill_mx below). The old program attn_prefill (16 q rows a
// core, pos read on the device, no `rerun`) was removed (git history:
// 01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/attn_prefill/host/attn_prefill_old_seq.hpp).
// The numbers are in attn_prefill_mx_params.hpp (attn_prefill/mxint8/iron/attn_prefill_mx_design.py).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "attn_prefill_mx_params.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <vector>

//===----------------------------------------------------------------------===//
// attn_prefill_mx: the same op with 64 q rows a core (attn_prefill/mxint8/iron/attn_prefill_mx_design.py), for each
// pos + L up to the cache rows. One sequence a L: pos and the key count are in the header block. The cores read it;
// uC 0 copies the shim BD lengths of the call from the header buffer of core (c, 0).
//
// Buffers: hdr     HDR_WORDS int32, made by pack_header(pos, L, blocks) before each call
//          q       [L8][Q_HEADS * HEAD_DIM / 32][36 B] MX36 units (the qk_norm_rope_mxint8 out; L8 = L rounded
//                  up to TOKENS = 8)
//          gate    [L8] MX36 rows of `gate_stride` values (gate_stride / 32 units of 36 B; the dqmm x36 qkv), the
//                  Q_HEADS x HEAD_DIM gate at the start (HAS_GATE only: with no
//                  gate the buffer and the `gate`, `gate_stride` arguments of the app do not exist)
//          k, v    MXINT8 caches [KV_HEADS][kv_rows][MX_ROW_BYTES] (a row: HEAD_DIM / 32 blocks [E][32 int8], value
//                  int8 2^(E - 133)); rows 0 .. pos + L - 1 hold data; BLK blocks <= kv_rows
//          scratch scratch_elems(cap) bf16, cap = the key blocks that the app can serve: the op writes bf16 K and V^T of
//                  each kv head there ([kv head][K: cap blocks][16-row piece][16][256], [V^T: cap blocks][d tile]
//                  [64 d][64 keys]; a block is SBLOCK_WORDS: PIECES pieces OUT_CHUNK_WORDS apart, as the cores send
//                  them) and reads it back; the end is a dump area
//          out     [L8][Q_HEADS * HEAD_DIM / 32][36 B] MX36 units (rows after L: garbage)
// `blocks` = key_blocks(pos, L) (key blocks of BLK keys, a multiple of ROWS). The rounds of a column are in at most
// K_CLASSES classes (rounds in a row, by L only); a round reads the blocks that the last token of its class can see
// (class_blocks). Two ways to make an app: metadata(L, kv_rows, ..) serves each pos (cap = kv_rows / BLK);
// metadata(L, blocks, kv_rows, ..) serves the calls with key_blocks(pos, L) <= blocks (cap = blocks, a small scratch).
//===----------------------------------------------------------------------===//
namespace attn_prefill_mx {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// The key blocks of a call at pos: pos + L keys, rounded up to ROWS blocks.
inline int key_blocks(int pos, int L) { return (pos + L + BLK * ROWS - 1) / (BLK * ROWS) * ROWS; }

/// A short call (two rounds of one column hold all token groups): column c runs only kv head c, on all groups, so the
/// kv heads run at the same time (at most 2 rounds a column; measured on bf16: faster up to 2 rounds).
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

/// The MX units of a dequant segment (a kv head, K or V) of column c: the key blocks c, c + COLS, .. < blocks.
inline int dq_units(int blocks, int c) { return (blocks - c + COLS - 1) / COLS; }

/// The pad units of the last dequant segment of column c: the units of a column fill groups of DQ_GROUP (the kernel:
/// PIECES / 2 cores make a unit). 2 KV_HEADS units a block: no pad for DQ_GROUP 2. They go to the dump area.
constexpr int DQ_GROUP = ROWS / (PIECES / 2);
inline int dq_pad(int blocks, int c) { return (DQ_GROUP - 2 * KV_HEADS * dq_units(blocks, c) % DQ_GROUP) % DQ_GROUP; }

/// Blocks of the dump area after the scratch of the kv heads: the pad items of the rounds (ROWS - 1) and the pad
/// units of the dequant (odd KV_HEADS: at most block cap + 2 COLS - 1 of the last V^T).
constexpr int DUMP_BLOCKS = KV_HEADS % 2 ? 3 * COLS : ROWS - 1;

/// The header block of a call (hdr: HDR_WORDS words; the cores keep HDR_BUF_WORDS words: hdr_at). `all`: each round
/// reads all blocks (the trace build).
inline void pack_header(int32_t *hdr, int pos, int L, int blocks, bool all = false) {
  hdr[hdr_at(HDR_IDX_POS)] = pos;
  hdr[hdr_at(HDR_IDX_L)] = L;
  hdr[hdr_at(HDR_IDX_PER)] = class_rounds(L);
  hdr[hdr_at(HDR_IDX_HEADS)] = split_heads(L) ? 1 : KV_HEADS;
  hdr[hdr_at(HDR_IDX_GSTRIDE)] = group_stride(L);
  for (int c = 0; c < COLS; ++c) {
    hdr[hdr_at(HDR_IDX_ROUNDS + c)] = col_rounds(L, c);
    hdr[hdr_at(HDR_IDX_DQ + c)] = dq_units(blocks, c) * BLOCK_WORDS;
    hdr[hdr_at(HDR_IDX_DQO + c)] = dq_units(blocks, c) * SBLOCK_WORDS;  // even KV_HEADS: the DQE word (no pad)
    hdr[hdr_at(HDR_IDX_DQE + c)] = (dq_units(blocks, c) + dq_pad(blocks, c)) * SBLOCK_WORDS;
    for (int i = 0; i < K_CLASSES; ++i)
      hdr[hdr_at(HDR_IDX_LEN + K_CLASSES * c + i)] =
          i * class_rounds(L) < col_rounds(L, c) ? (all ? blocks : class_blocks(pos, L, blocks, c, i)) * BLOCK_WORDS : 0;
  }
}

/// bf16 elements of the scratch buffer of an app for `blocks` key blocks: the bf16 K and the V^T of each kv head,
/// then the dump area. A block takes SBLOCK_WORDS: PIECES pieces of PIECE_WORDS, OUT_CHUNK_WORDS apart.
inline size_t scratch_elems(int blocks) { return ((size_t)2 * KV_HEADS * blocks + DUMP_BLOCKS) * SBLOCK_WORDS * 2; }

/// `cap`: the key blocks that the app can serve (the layout of the scratch buffer); a call needs key_blocks <= cap.
/// gate_stride and gate: not used without HAS_GATE.
inline void prefill(npu_utils::npu_sequence &seq, int L, int cap, int kv_rows, int gate_stride, Bind hdr, Bind q,
                    Bind gate, Bind k, Bind v, Bind scratch, Bind out) {
  if (L < 1 || cap < ROWS || cap % ROWS || cap * BLK > kv_rows || (HAS_GATE && gate_stride % 32))
    throw std::invalid_argument(std::format("attn_prefill_mx: L {}, capacity {} blocks (a multiple of {}), kv_rows {}, "
                                            "gate_stride {}", L, cap, ROWS, kv_rows, gate_stride));
  static_assert(PIECE_WORDS == BLOCK_WORDS / TILES);  // a piece in the scratch: a V^T d tile [64 d][64 keys]
  const uint32_t mx_head_words = (uint32_t)kv_rows * MX_ROW_WORDS, row_words = KV_HEADS * QM_WORDS;
  constexpr uint32_t MX_BLOCK_WORDS = BLK * MX_ROW_WORDS;  // an MX key block in DDR (4224 words)
  [[maybe_unused]] const uint32_t gate_words = (uint32_t)gate_stride / 32 * QM_UNIT_WORDS;  // an MX36 gate row
  const uint32_t step = group_stride(L) * TOKENS;
  const uint32_t cap_words = (uint32_t)cap * SBLOCK_WORDS;
  const uint32_t dump = 2 * KV_HEADS * cap_words;  // word offset of the dump area in the scratch buffer
  const uint32_t per = class_rounds(L);
  const bool split = split_heads(L);  // column c runs only kv head c
  const int heads = split ? 1 : KV_HEADS;  // the kv heads of a column

  // All actions run on uC 0: the tokens of all shims go to the controller of column 0. The columns go in phases
  // (a phase for all columns, then the next phase), so that a wait of one column does not stop the others.
  // Each column gets the header: each column has a share of the dequant pass.
  for (int c = 0; c < COLS; ++c)
    shim_linear(seq, {c, dma_dir::mm2s, SHIM_K}, SHIM_BD_HDR, hdr, 0, HDR_WORDS);
  for (int c = 0; c < COLS; ++c)
    seq.lock_acquire(std::format("{}_{}_0", HDR_LOCK_NAME, c), 1);  // the header is in L1 of core (c, 0)

  // q and gate of head j of the groups of column c; a last round with less than ROWS groups reads the dump area.
  auto push_q = [&](int c, int j) {
    const uint32_t n = col_groups(L, c), pad = (n + ROWS - 1) / ROWS * ROWS - n;
    const shim_channel cq{c, dma_dir::mm2s, SHIM_Q};
    [[maybe_unused]] const shim_channel cg{c, dma_dir::mm2s, SHIM_G};  // HAS_GATE only
    const int h = split ? c : j;
    const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QM_WORDS;
    shim_copy(seq, cq, SHIM_BD_Q, q, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1});
    if constexpr (HAS_GATE)
      shim_copy(seq, cg, SHIM_BD_GATE, gate, g0 * TOKENS * gate_words + h * QM_WORDS, {n, 1, TOKENS, QM_WORDS},
                {step * gate_words, 0, gate_words, 1});
    if (pad) {
      shim_linear(seq, cq, SHIM_BD_Q + 1, scratch, dump, pad * QM_CORE_WORDS);
      if constexpr (HAS_GATE)
        shim_linear(seq, cg, SHIM_BD_GATE + 1, scratch, dump, pad * QM_CORE_WORDS);
    }
  };

  // The dequant pass: column c reads the MX blocks c, c + COLS, .. of each kv head (K, then V) and writes them as
  // bf16 K blocks and V^T blocks to the scratch ([kv head][K: cap blocks][V^T: cap blocks]). A unit: 32 sub-units of
  // MX_UNIT_WORDS, MX_UNIT_STEP apart (the cores undo the overlap). The lengths come from the header (uC).
  for (int c = 0; c < COLS; ++c) {
    const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, co{c, dma_dir::s2mm, SHIM_OUT};
    std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr(HDR_BUF_NAME + std::format("_{}_0", c), HDR_IDX_DQ + c)},
                                      npu_utils::uc_read32{1, seq.buffer_addr(HDR_BUF_NAME + std::format("_{}_0", c), HDR_IDX_DQE + c)},
                                      npu_utils::uc_read32{2, seq.buffer_addr(HDR_BUF_NAME + std::format("_{}_0", c), HDR_IDX_DQO + c)}};
    for (int h = 0; h < KV_HEADS; ++h)
      for (int kind = 0; kind < 2; ++kind) {
        const Bind &b = kind ? v : k;
        const uint32_t bi = SHIM_BD_MX + 2 * h + kind, bo = SHIM_BD_DQ_OUT + 2 * h + kind;
        seq.npu_dma_memcpy_nd({.metadata = ck, .bd_id = bi, .mem = b.mem(),
                               .offsets = {0, 0, 0, 0, b.word() + h * mx_head_words + c * MX_BLOCK_WORDS},
                               .sizes = {1, 2, 1, BLOCK_WORDS / MX_UNIT_WORDS, MX_UNIT_WORDS},
                               .strides = {0, COLS * MX_BLOCK_WORDS, 0, MX_UNIT_STEP, 1}, .push = false});
        seq.npu_dma_memcpy_nd({.metadata = co, .bd_id = bo, .mem = scratch.mem(),
                               .offsets = {0, 0, 0, 0, scratch.word() + (2 * h + kind) * cap_words + c * SBLOCK_WORDS},
                               .sizes = {1, 2, 1, SBLOCK_WORDS / 1024, 1024},
                               .strides = {0, COLS * SBLOCK_WORDS, 0, 1024, 1}, .push = false});
        const bool last = h == KV_HEADS - 1 && kind == 1;
        ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, bi, 2), 0});
        ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(co, bo, 2), last ? 1u : 2u});
      }
    seq.npu_uc_bundle(ops);
    for (int i = 0; i < 2 * KV_HEADS; ++i)
      seq.npu_push_bd(ck, SHIM_BD_MX + i);
    for (int i = 0; i < 2 * KV_HEADS; ++i)
      seq.npu_push_bd(co, SHIM_BD_DQ_OUT + i, i == 2 * KV_HEADS - 1);
    if (col_groups(L, c))
      push_q(c, 0);
  }
  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_OUT});  // all bf16 K and V^T are in the scratch buffer (all columns)

  for (int j = 0; j < heads; ++j)
  for (int phase = 0; phase < 2; ++phase)
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = col_groups(L, c);
    if (!n)
      continue;
    const uint32_t rounds = (n + ROWS - 1) / ROWS, pad = rounds * ROWS - n, classes = (rounds + per - 1) / per;
    const shim_channel ck{c, dma_dir::mm2s, SHIM_K}, cv{c, dma_dir::mm2s, SHIM_V};
    const shim_channel co{c, dma_dir::s2mm, SHIM_OUT};
    const int h = split ? c : j;
    const uint32_t g0 = group0(L, c), at = g0 * TOKENS * row_words + h * QM_WORDS;
    if (phase == 1) {
      seq.npu_dma_wait(co);  // the out of the head
      continue;
    }
    if (j > 0)
      push_q(c, j);
    // The K blocks and the V^T pass units ([pass][d tile][block of the pass][TILE_WORDS]) of a round of each class:
    // written with a length of one unit, not pushed; then the uC copies the lengths of the header. A kv head writes
    // them again (the BDs of the head before are complete: its out token came).
    std::vector<npu_utils::uc_op> ops;
    for (uint32_t i = 0; i < classes; ++i) {
      seq.npu_dma_memcpy_nd({.metadata = ck, .bd_id = SHIM_BD_K + i, .mem = scratch.mem(),
                             .offsets = {0, 0, 0, 0, scratch.word() + 2 * h * cap_words},
                             .sizes = {1, 2, 1, PIECES, PIECE_WORDS}, .strides = {0, SBLOCK_WORDS, 0, OUT_CHUNK_WORDS, 1},
                             .push = false});
      seq.npu_dma_memcpy_nd({.metadata = cv, .bd_id = SHIM_BD_VT + i, .mem = scratch.mem(),
                             .offsets = {0, 0, 0, 0, scratch.word() + 2 * h * cap_words + cap_words},
                             .sizes = {1, 2, TILES, PASS, PIECE_WORDS},
                             .strides = {0, PASS * SBLOCK_WORDS, OUT_CHUNK_WORDS, SBLOCK_WORDS, 1}, .push = false});
      ops.push_back(npu_utils::uc_read32{i, seq.buffer_addr(HDR_BUF_NAME + std::format("_{}_0", c), HDR_IDX_LEN + K_CLASSES * c + i)});
    }
    for (uint32_t i = 0; i < classes; ++i) {
      ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(ck, SHIM_BD_K + i, 2), i});
      ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(cv, SHIM_BD_VT + i, 2), i});
    }
    seq.npu_uc_bundle(ops);
    for (uint32_t i = 0; i < classes; ++i) {  // the rounds of class i: i per .. i per + per - 1
      seq.npu_push_bd(ck, SHIM_BD_K + i, false, std::min(per, rounds - i * per) - 1);
      seq.npu_push_bd(cv, SHIM_BD_VT + i, false, std::min(per, rounds - i * per) - 1);
    }
    shim_copy(seq, co, SHIM_BD_OUT, out, at, {n, 1, TOKENS, QM_WORDS}, {step * row_words, 0, row_words, 1}, pad == 0);
    if (pad)
      shim_linear(seq, co, SHIM_BD_OUT + 1, scratch, dump, pad * QM_CORE_WORDS, true);
  }
}

/// prefill as an op of an app (program attn_prefill_mxint8/attn_prefill_mx). `rerun` is set: the header block of
/// each call carries all data that changes from call to call.
/// With HAS_GATE the constructors take `gate_stride` and `gate` (the buffer of the call has them: hdr, q, gate, k, v,
/// scratch, out). Without: no gate_stride and no gate (hdr, q, k, v, scratch, out).
struct metadata : npu_utils::npu_metadata {
  // No delegating constructors: clang resolves a non-dependent delegation at definition and rejects the requires(!G) target.
  /// An app for each pos of the cache: scratch_elems(kv_rows / BLK) bf16 of scratch.
  template <bool G = HAS_GATE> requires G
  metadata(int L, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill_mxint8/attn_prefill_mx", seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  /// An app for the calls with key_blocks(pos, L) <= blocks: scratch_elems(blocks) bf16 of scratch.
  template <bool G = HAS_GATE> requires G
  metadata(int L, int blocks, int kv_rows, int gate_stride, Bind hdr, Bind q, Bind gate, Bind k, Bind v, Bind scratch,
           Bind out)
      : npu_metadata("attn_prefill_mxint8/attn_prefill_mx", seq_gen), L(L), blocks(blocks), kv_rows(kv_rows),
        gate_stride(gate_stride), hdr(hdr), q(q), gate(gate), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  /// No gate: the same two forms without `gate_stride` and `gate`.
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill_mxint8/attn_prefill_mx", seq_gen), L(L), blocks(kv_rows / BLK / ROWS * ROWS),
        kv_rows(kv_rows), gate_stride(0), hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  template <bool G = HAS_GATE> requires(!G)
  metadata(int L, int blocks, int kv_rows, Bind hdr, Bind q, Bind k, Bind v, Bind scratch, Bind out)
      : npu_metadata("attn_prefill_mxint8/attn_prefill_mx", seq_gen), L(L), blocks(blocks), kv_rows(kv_rows), gate_stride(0),
        hdr(hdr), q(q), gate(), k(k), v(v), scratch(scratch), out(out) { rerun = true; }
  int L, blocks, kv_rows, gate_stride;  // gate_stride, gate: not used without HAS_GATE
  Bind hdr, q, gate, k, v, scratch, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    prefill(seq, op.L, op.blocks, op.kv_rows, op.gate_stride, op.hdr, op.q, op.gate, op.k, op.v, op.scratch, op.out);
  }
};

} // namespace attn_prefill_mx
