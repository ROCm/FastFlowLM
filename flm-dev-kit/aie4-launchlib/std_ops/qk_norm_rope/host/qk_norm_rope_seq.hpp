//===- qk_norm_rope_seq.hpp - the sequence of the qk_norm_rope app -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows of qkv at the positions pos .. pos + L - 1
// (iron/qk_norm_rope_design.py has the design). The host makes the sequence
// for each L. pos is in device memory, thus one sequence is correct for all
// positions:
//   Each column runs on its own uC (uC 2c); its steps are:
//   1. The sequence writes the BDs that depend on pos, but does not push
//      them: the rope rows (SHIM_MM2S_Q_AUX, SHIM_MM2S_K_AUX) and the K / V
//      cache rows (SHIM_S2MM_KV). They have the base addresses of the
//      tensors (XRT patches them). The controller copies these BD words into
//      the RTP buffer of the k core of the column.
//   2. The RTP words (row counts), then the headers of the aux streams: q:
//      each ROPE_DIM piece of q_norm Q_CORES times; k: [pos | pad | k_norm].
//      The k core gets pos from its header. It writes the addresses of its
//      column (base + pos and the first row of the column) and releases the
//      BDW lock.
//   3. The controller waits for the BDW lock, copies the words into the BDs
//      and pushes them.
// The program has no once-only BD (the norm tables and pos go through the
// rope rings in each launch): metadata::rerun can be true.
// L has no limit. A shim BD holds at most BD_ROWS_MAX (4095, the 12-bit D1 wrap) rows of a column, so a call of more
// than COLS * BD_ROWS_MAX rows runs in equal passes (sequence_pass), one after another. A pass is a whole launch: the
// rings of the cores go on as in a rerun, and the pass waits for its tokens. The k core adds the first row of its
// column in the whole call (RTP_IDX_ROW0) to pos, so the cache rows are right in every pass.
// A short L (<= ONE_COL_ROWS) runs on column 0 only. The KV_HEADS heads of K
// (and of V) are one output BD when kv_rows HEAD_DIM / 2 words fit the step
// of a shim BD (22 bits), else one BD a head.
//
// The rope rows: by default the rows pos + rope_offset .. of the rope table.
// rope_offset is word PARAM_IDX_ROPE_OFFSET of pos (signed; 0 for plain
// text, the M-RoPE shift for text after an image). With rope_per_chunk, the
// rope Bind is a table of the L rows of this call (the host fills it, e.g.
// M-RoPE rows that mix the t / h / w frequencies), at fixed addresses.
//
// Buffers: pos   int32: pos (the cache row), rope_offset (PARAM_LEN words read)
//          qkv   [L][ROW] bf16 (q | gate | k | v)
//          norm  [q_norm HEAD_DIM | k_norm HEAD_DIM] bf16, as q4nx keeps them
//          rope  [>= pos + rope_offset + L][ROPE_DIM] bf16: row p = cos | sin;
//                with rope_per_chunk: [L][ROPE_DIM], row t for row t of the call
//          q     [L][Q_HEADS][HEAD_DIM] bf16 out
//          k, v  caches [KV_HEADS][kv_rows][HEAD_DIM] bf16: rows pos .. pos + L - 1 written
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "qk_norm_rope_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace qk_norm_rope {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// The columns of a launch of L rows: one for a short L (each more column costs BD writes on the one uC), else RUN_COLS.
/// cols > 0 sets it (tests).
inline int used_cols(int L, int cols = 0) {
  return cols > 0 ? std::min(cols, (int)COLS) : L <= ONE_COL_ROWS ? 1 : RUN_COLS;
}

/// The rows of column c, and its first row: the L rows split over the used columns.
inline uint32_t col_rows(int L, int c, int cols = 0) {
  cols = used_cols(L, cols);
  return c < cols ? (uint32_t)(L / cols + (c < L % cols)) : 0;
}
inline uint32_t col_row0(int L, int c, int cols = 0) {
  cols = used_cols(L, cols);
  return (uint32_t)(c * (L / cols) + std::min(c, L % cols));
}

// The shim BD ids (BD_Q .. BD_OUT) are in qk_norm_rope_params.hpp (iron/qk_norm_rope_design.py).

/// One pass: the rows p0 .. p0 + Lp - 1 of the call, on `cols` columns (each column has at most BD_ROWS_MAX rows).
/// The pass is a whole launch: header, RTP words, BDs, and the wait for the tokens of its outputs.
inline void sequence_pass(npu_utils::npu_sequence &seq, int Lp, int p0, int cols, int kv_rows, Bind pos, Bind qkv,
                          Bind norm, Bind rope, Bind q, Bind k, Bind v, bool rope_per_chunk) {
  using npu_utils::npu_sequence;
  using npu_utils::uc_read32;
  using npu_utils::uc_write32_d;
  auto rope_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_Q_AUX}; };
  auto ropek_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_K_AUX}; };
  auto out_ch = [](int c) { return shim_channel{c, dma_dir::s2mm, SHIM_S2MM_KV}; };
  const uint32_t head_rows = (uint32_t)kv_rows * HEAD_DIM; // bf16 of a head of the cache
  // The heads of K (and of V) are one BD when the head stride fits the step of a shim BD (22 bits of
  // words), else one BD a head. Output BD j is BD_OUT + out_step j: head 0 of K, .., head 0 of V, ..
  const bool one_bd = (uint64_t)head_rows * Dtype::bf16.bytes / 4 <= 0x3fffff;
  const uint32_t out_bds = one_bd ? 2 : 2 * KV_HEADS, out_step = one_bd ? KV_HEADS : 1;

  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (iron/
  // qk_norm_rope_design.py). The waits for the tokens come after the work of all columns.
  for (int c = 0; c < COLS; ++c) {
    // r0 is the first row of the column in the whole call (p0 + its row in the pass): the k core adds it to pos
    const uint32_t n = col_rows(Lp, c, cols), r0 = (uint32_t)p0 + col_row0(Lp, c, cols);
    if (!n)
      continue;
    const std::string tag = std::format("_{}_{}", c, K_CORE);
    const std::string rtp = RTP_BUF_NAME + tag, bdw = BDW_BUF_NAME + tag;

    // 1. The BDs that depend on pos, not pushed. They start at the first row of the column. They
    //    have the base addresses of the tensors (XRT patches them): the controller copies these
    //    BD words (word 1, word 0) into the RTP buffer of the k core of the column (one Bundle).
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
      const uint32_t rope_at = element_at(rope, Dtype::bf16);
      seq.npu_dma_memcpy_nd({.metadata = rope_ch(c), .bd_id = (uint32_t)BD_ROPE_Q,
                             .mem = npu_utils::buffer_arg{rope.arg, Dtype::bf16.bytes},
                             .offsets = {0, 0, 0, 0, rope_at}, .sizes = {1, 1, 1, 1, n * ROPE_DIM},
                             .strides = {0, 0, 0, 0, 1}, .push = false});
      // the k rows use the rope row of each row once for each k head: stride 0 over the heads
      seq.npu_dma_memcpy_nd({.metadata = ropek_ch(c), .bd_id = (uint32_t)BD_ROPE_K,
                             .mem = npu_utils::buffer_arg{rope.arg, Dtype::bf16.bytes},
                             .offsets = {0, 0, 0, 0, rope_at}, .sizes = {1, 1, KV_HEADS, n, ROPE_DIM},
                             .strides = {0, 0, 0, ROPE_DIM, 1}, .push = false});
      base_words(rope_ch(c), BD_ROPE_Q, RTP_IDX_ROPE_BD);
    }
    for (uint32_t j = 0; j < out_bds; ++j) {
      const Bind &t = j < out_bds / 2 ? k : v;
      const uint32_t head = one_bd ? 0 : j % KV_HEADS; // one BD: the heads are its dimension 2
      seq.npu_dma_memcpy_nd({.metadata = out_ch(c), .bd_id = BD_OUT + out_step * j,
                             .mem = npu_utils::buffer_arg{t.arg, Dtype::bf16.bytes},
                             .offsets = {0, 0, 0, 0, element_at(t, Dtype::bf16) + head * head_rows},
                             .sizes = {1, 1, one_bd ? (uint32_t)KV_HEADS : 1u, one_bd ? n : 1u,
                                       one_bd ? (uint32_t)HEAD_DIM : n * HEAD_DIM},
                             .strides = {0, 0, one_bd ? head_rows : 0u, one_bd ? (uint32_t)HEAD_DIM : 0u, 1},
                             .issue_token = false, .push = false});
    }
    base_words(out_ch(c), BD_OUT, RTP_IDX_K_BD);
    base_words(out_ch(c), BD_OUT + KV_HEADS, RTP_IDX_V_BD);
    reads.insert(reads.end(), writes.begin(), writes.end());
    seq.npu_uc_bundle(reads); // before the first push: the k core reads these words when its header comes

    // 2. The RTP words of the cores, before the first push: a core reads them when its header is
    //    there (no RTP lock). The k header: [pos param | pad: the end of q_norm | k_norm]; the k
    //    core writes the addresses of the BDs. The q header: each piece of q_norm Q_CORES times
    //    (the mem tile deals the items to the q cores in turn). The static transfers follow: with
    //    a rope table of the call, its rope rows too (the rows r0 .. of the table, no patch).
    //    The RTP words of the column are one uC DMA chain.
    std::vector<npu_utils::uc_write32> words;
    for (int r = 0; r < Q_CORES; ++r)
      words.push_back({seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), RTP_IDX_ROW_COUNT), n});
    words.push_back({seq.buffer_addr(rtp, RTP_IDX_ROW_COUNT), n});
    words.push_back({seq.buffer_addr(rtp, RTP_IDX_KV_ROWS), (uint32_t)kv_rows});
    words.push_back({seq.buffer_addr(rtp, RTP_IDX_ROW0), r0});
    seq.npu_write32_chain(words);
    shim_linear(seq, ropek_ch(c), BD_PARAM, Dtype::i32, pos, 0, PARAM_LEN);
    shim_linear(seq, ropek_ch(c), BD_K_NORM, Dtype::bf16, norm, HEAD_DIM - K_HDR_PAD_LEN, K_HDR_PAD_LEN + HEAD_DIM);
    // The k heads, then the v heads: n rows of one head, head by head
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_MM2S_K}, BD_KV, Dtype::bf16, qkv, r0 * ROW + K_AT,
              {1, 2 * KV_HEADS, n, HEAD_DIM}, {0, HEAD_DIM, ROW, 1});
    shim_copy(seq, rope_ch(c), BD_Q_NORM, Dtype::bf16, norm, 0, {1, W_PIECES, Q_CORES, ROPE_DIM}, {0, ROPE_DIM, 0, 1});
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_MM2S_Q}, BD_Q, Dtype::bf16, qkv, r0 * ROW, {1, 1, n, Q_LEN},
              {0, 0, ROW, 1});
    if (rope_per_chunk) {
      shim_linear(seq, rope_ch(c), BD_ROPE_Q, Dtype::bf16, rope, r0 * ROPE_DIM, n * ROPE_DIM);
      shim_copy(seq, ropek_ch(c), BD_ROPE_K, Dtype::bf16, rope, r0 * ROPE_DIM, {1, KV_HEADS, n, ROPE_DIM},
                {0, 0, ROPE_DIM, 1});
    }
    shim_linear(seq, {c, dma_dir::s2mm, SHIM_S2MM_Q}, BD_Q_OUT, Dtype::bf16, q, r0 * Q_LEN, n * Q_LEN, true);
  }
  // 3. The addresses of the k core into the BDs (Bundles of at most 8 words: $r0..$r7), then push the BDs. After steps 1-2
  //    of all columns: the single uC waits here for the k core of a column, the other columns already run.
  for (int c = 0; c < COLS; ++c) {
    if (!col_rows(Lp, c, cols))
      continue;
    const std::string tag = std::format("_{}_{}", c, K_CORE), bdw = BDW_BUF_NAME + tag;
    seq.lock_acquire(BDW_LOCK_NAME + tag, 1);
    std::vector<npu_utils::uc_op> ops;
    uint32_t regs = 0;
    auto flush = [&] {
      std::vector<npu_utils::uc_op> rd, wr;
      for (const auto &op : ops)
        (std::holds_alternative<uc_read32>(op) ? rd : wr).push_back(op);
      rd.insert(rd.end(), wr.begin(), wr.end());
      if (!rd.empty())
        seq.npu_uc_bundle(rd);
      ops.clear();
      regs = 0;
    };
    // BD words 0, 1 of a shim BD: from the words at `src` (the BDW buffer)
    auto copy_words = [&](uint32_t src, const std::vector<std::pair<shim_channel, uint32_t>> &to) {
      if (regs + 2 > 8)
        flush();
      ops.push_back(uc_read32{regs, src});
      ops.push_back(uc_read32{regs + 1, src + 4});
      for (const auto &[ch, bd] : to) {
        ops.push_back(uc_write32_d{npu_sequence::shim_bd_addr(ch, bd, 0), regs});
        ops.push_back(uc_write32_d{npu_sequence::shim_bd_addr(ch, bd, 0) + 4, regs + 1});
      }
      regs += 2;
    };
    if (!rope_per_chunk)
      copy_words(seq.buffer_addr(bdw, BDW_IDX_ROPE, 2), {{rope_ch(c), (uint32_t)BD_ROPE_Q}, {ropek_ch(c), (uint32_t)BD_ROPE_K}});
    for (uint32_t j = 0; j < out_bds; ++j)
      copy_words(seq.buffer_addr(bdw, BDW_IDX_OUT + 2 * out_step * j, 2), {{out_ch(c), BD_OUT + out_step * j}});
    flush();
    if (!rope_per_chunk) {
      seq.npu_push_bd(rope_ch(c), BD_ROPE_Q);
      seq.npu_push_bd(ropek_ch(c), BD_ROPE_K);
    }
    for (uint32_t j = 0; j < out_bds; ++j)
      seq.npu_push_bd(out_ch(c), BD_OUT + out_step * j, j == out_bds - 1);
  }
  for (int c = 0; c < COLS; ++c)
    if (col_rows(Lp, c, cols)) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Q});
      seq.npu_dma_wait(out_ch(c));
    }
}

/// The sequence of a call of L rows (any L >= 1). The BD field that depends on L is the D1 size (12-bit wrap: the rows of
/// a column in one BD, BD_ROWS_MAX). A longer call runs in passes of equal size, one after another: each pass is a
/// launch of the cores (the rings go on as in a rerun) and waits for its tokens. cols: the columns used (0: by L; tests).
inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope,
                     Bind q, Bind k, Bind v, bool rope_per_chunk = false, int cols = 0) {
  if (L < 1 || kv_rows < L)
    throw std::invalid_argument(std::format("qk_norm_rope: L {} is less than 1, or kv_rows {} is less than L", L, kv_rows));
  // A BD holds a 32-bit byte offset: the qkv and q buffers of the call must end below 4 GiB
  if ((uint64_t)L * ROW * Dtype::bf16.bytes + qkv.byte_offset > UINT32_MAX ||
      (uint64_t)L * Q_LEN * Dtype::bf16.bytes + q.byte_offset > UINT32_MAX)
    throw std::invalid_argument(std::format("qk_norm_rope: L {}: the qkv or q rows are past 4 GiB (32-bit BD offset)", L));
  const int ncols = used_cols(L, cols);
  const int most = ncols * BD_ROWS_MAX; // the rows of one pass
  const int passes = (L + most - 1) / most;
  for (int p = 0; p < passes; ++p)
    sequence_pass(seq, L / passes + (p < L % passes), p * (L / passes) + std::min(p, L % passes), ncols, kv_rows, pos,
                  qkv, norm, rope, q, k, v, rope_per_chunk);
}

/// sequence as an op of an app (program qk_norm_rope/qk_norm_rope). cols: the columns used (0: by L; tests).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k, Bind v,
           bool rope_per_chunk = false, int cols = 0)
      : npu_metadata("qk_norm_rope/qk_norm_rope", seq_gen), L(L), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm),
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

} // namespace qk_norm_rope
