//===- qk_norm_rope_mxint8_seq.hpp - the sequence of qk_norm_rope_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows of qkv at the positions pos .. pos + L - 1
// (iron/qk_norm_rope_mx_design.py has the design). The host makes the sequence
// for each L. pos is in device memory, thus one sequence is correct for all
// positions:
//   All columns run on uC 0 (single uC); the steps of each column are:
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
// (and of V) are one output BD when kv_rows MX_ROW_WORDS words fit the step
// of a shim BD (22 bits), else one BD a head.
//
// The rope rows: by default the rows pos + rope_offset .. of the rope table.
// rope_offset is word PARAM_IDX_ROPE_OFFSET of pos (signed; 0 for plain
// text, the M-RoPE shift for text after an image). With rope_per_chunk, the
// rope Bind is a table of the L rows of this call (the host fills it, e.g.
// M-RoPE rows that mix the t / h / w frequencies), at fixed addresses.
//
// Buffers: pos   int32: pos (the cache row), rope_offset (PARAM_LEN words read)
//          qkv   [L][QKV_ROW_WORDS] MX36 (q | gate | k | v): ROW / 32 units of 4 x [E uint8][8 int8]
//          norm  [q_norm HEAD_DIM | k_norm HEAD_DIM] bf16, as q4nx keeps them
//          rope  [>= pos + rope_offset + L][ROPE_DIM] bf16: row p = cos | sin;
//                with rope_per_chunk: [L][ROPE_DIM], row t for row t of the call
//          q     [L][QM_ROW_BYTES] MX36 out: a row is Q_LEN / 32 units of 4 x [E uint8][8 int8] (36 B)
//          k, v  caches [KV_HEADS][kv_rows][MX_ROW_BYTES] MXINT8: a row is HEAD_DIM / 32 blocks of
//                [E uint8][32 int8] (33 B); rows pos .. pos + L - 1 written (K after norm + rope)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "qk_norm_rope_mx_params.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace qk_norm_rope_mx {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// Fewer uC actions a launch (decode time): the RTP words and the BD words go in one uC DMA chain, then the
/// pushes go as uC DMA copies to the queue registers, one chain for each push rank (rank r: the r-th push of
/// a channel; a chain has no order, a WRITE_32 ends it). A BD with a token is pushed last on its channel.
/// launch::detail::memcpy_bd_words is not launchlib API: check it after a launchlib change.
class BdBatch {
public:
  explicit BdBatch(npu_utils::npu_sequence &seq) : seq_(seq) {}
  void write(uint32_t addr, uint32_t value) { words_.push_back(cert::DmaSyncCopy{addr, {value}}); }
  void copy(npu_utils::shim_channel ch, uint32_t bd, Dtype type, const Bind &b, uint32_t offset,
            std::array<uint32_t, 4> sizes, std::array<uint32_t, 4> strides, bool token = false, bool push = true) {
    bds_.push_back({.metadata = ch, .bd_id = bd, .mem = {b.arg, type.bytes},
                    .offsets = {0, 0, 0, 0, element_at(b, type) + offset},
                    .sizes = {1, sizes[0], sizes[1], sizes[2], sizes[3]},
                    .strides = {0, strides[0], strides[1], strides[2], strides[3]}, .issue_token = token, .push = push});
  }
  void linear(npu_utils::shim_channel ch, uint32_t bd, Dtype type, const Bind &b, uint32_t offset, uint32_t count,
              bool token = false, bool push = true) {
    copy(ch, bd, type, b, offset, {1, 1, 1, count}, {0, 0, 0, 1}, token, push);
  }
  /// Write all words and BDs, then the `mid` ops (in the same uC job), then push. The ELF counts its buffers
  /// from the plain BD writes (largest + 1): the BD of the largest buffer is a plain npu_dma_memcpy_nd.
  void emit(const std::vector<npu_utils::uc_op> &mid = {}) {
    for (const auto &a : words_)
      add(a);
    if (!bds_.empty()) {
      size_t keep = 0;
      for (size_t i = 1; i < bds_.size(); ++i)
        if (bds_[i].mem.index > bds_[keep].mem.index)
          keep = i;
      launch::Memcpy m = bds_[keep];
      m.push = m.issue_token = false;
      seq_.npu_dma_memcpy_nd(m);
      for (size_t i = 0; i < bds_.size(); ++i) {
        if (i == keep)
          continue;
        m = bds_[i];
        m.mem.index += npu_utils::detail::kFirstBufferArg;
        const auto w = launch::detail::memcpy_bd_words(m);
        add(cert::DmaSyncCopy{seq_.shim_bd_addr(m.metadata, m.bd_id), {w.begin(), w.end()}, m.mem.index});
      }
    }
    if (!mid.empty()) { // $r0..$r7 live in one uC job: mid is not split
      if (bytes_ + 12 * mid.size() > 7000)
        flush();
      ops_.insert(ops_.end(), mid.begin(), mid.end()), bytes_ += 12 * mid.size(), chain_ = 0;
    }
    std::map<std::tuple<int, int, int>, size_t> rank;
    std::set<std::tuple<int, int, int>> done; // the channels with a token push
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> by_rank;
    for (const auto &m : bds_) {
      if (!m.push)
        continue;
      const std::tuple<int, int, int> key{m.metadata.col, (int)m.metadata.dir, m.metadata.channel};
      if (done.count(key))
        throw std::logic_error("BdBatch: a push after the token push of its channel");
      if (m.issue_token) {
        done.insert(key);
        continue;
      }
      const size_t r = rank[key]++;
      if (by_rank.size() <= r)
        by_rank.resize(r + 1);
      by_rank[r].push_back({launch::ShimTile(m.metadata.col).chan(m.metadata.dir, m.metadata.channel).queue,
                            (m.bd_id & 0xf) | m.repeat_count << 16});
    }
    for (const auto &v : by_rank)
      for (size_t j = 0; j < v.size(); ++j)
        add(j ? npu_utils::uc_op{cert::DmaSyncCopy{v[j].first, {v[j].second}}}
              : npu_utils::uc_op{cert::Write32{v[j].first, v[j].second}});
    flush();
    for (const auto &m : bds_)
      if (m.push && m.issue_token)
        seq_.npu_push_bd(m.metadata, m.bd_id, true, m.repeat_count);
    words_.clear(), bds_.clear();
  }

private:
  // One npu_uc_bundle holds one page and at most 64 BDs a DES_SYNC: a full bundle goes out (cert/writer.hpp).
  void add(const npu_utils::uc_op &a) {
    const cert::DmaSyncCopy *c = std::get_if<cert::DmaSyncCopy>(&a);
    const size_t b = c ? 4 + 16 + 4 * c->words.size() + (c->patch_arg ? 8 : 0) : 16;
    if (bytes_ + b > 7000 || (c && chain_ == 64))
      flush();
    ops_.push_back(a), bytes_ += b, chain_ = c ? chain_ + 1 : 0;
  }
  void flush() {
    if (!ops_.empty())
      seq_.npu_uc_bundle(ops_);
    ops_.clear(), bytes_ = 0, chain_ = 0;
  }
  npu_utils::npu_sequence &seq_;
  std::vector<npu_utils::uc_op> words_, ops_;
  std::vector<launch::Memcpy> bds_;
  size_t bytes_ = 0, chain_ = 0;
};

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

// The shim BD ids (BD_Q .. BD_OUT) are in qk_norm_rope_mx_params.hpp (iron/qk_norm_rope_mx_design.py).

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
  const uint32_t head_rows = (uint32_t)kv_rows * MX_ROW_WORDS; // words of a head of the cache
  // The heads of K (and of V) are one BD when the head stride fits the step of a shim BD (22 bits of
  // words), else one BD a head. Output BD j is BD_OUT + out_step j: head 0 of K, .., head 0 of V, ..
  const bool one_bd = head_rows <= 0x3fffff;
  const uint32_t out_bds = one_bd ? 2 : 2 * KV_HEADS, out_step = one_bd ? KV_HEADS : 1;

  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (iron/
  // qk_norm_rope_mx_design.py). The waits for the tokens come after the work of all columns.
  // Steps 1 and 2 of all columns are one BdBatch: the BD and RTP words in one uC DMA chain, the base words
  // (step 1) after it in the same uC job, then the pushes (step 2).
  BdBatch batch(seq);
  std::vector<npu_utils::uc_op> base; // step 1 of each column: its reads, then its writes
  for (int c = 0; c < COLS; ++c) {
    // r0 is the first row of the column in the whole call (p0 + its row in the pass): the k core adds it to pos
    const uint32_t n = col_rows(Lp, c, cols), r0 = (uint32_t)p0 + col_row0(Lp, c, cols);
    if (!n)
      continue;
    const std::string rtp = RTP_BUF_NAME + std::format("_{}_{}", c, K_CORE);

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
      batch.linear(rope_ch(c), BD_ROPE_Q, Dtype::bf16, rope, 0, n * ROPE_DIM, false, false);
      // the k rows use the rope row of each row once for each k head: stride 0 over the heads
      batch.copy(ropek_ch(c), BD_ROPE_K, Dtype::bf16, rope, 0, {1, KV_HEADS, n, ROPE_DIM}, {0, 0, ROPE_DIM, 1}, false,
                 false);
      base_words(rope_ch(c), BD_ROPE_Q, RTP_IDX_ROPE_BD);
    }
    for (uint32_t j = 0; j < out_bds; ++j) {
      const Bind &t = j < out_bds / 2 ? k : v;
      const uint32_t head = one_bd ? 0 : j % KV_HEADS; // one BD: the heads are its dimension 2
      batch.copy(out_ch(c), BD_OUT + out_step * j, Dtype::word, t, head * head_rows,
                 {1, one_bd ? (uint32_t)KV_HEADS : 1u, one_bd ? n : 1u, one_bd ? (uint32_t)MX_ROW_WORDS : n * MX_ROW_WORDS},
                 {0, one_bd ? head_rows : 0u, one_bd ? (uint32_t)MX_ROW_WORDS : 0u, 1}, false, false);
    }
    base_words(out_ch(c), BD_OUT, RTP_IDX_K_BD);
    base_words(out_ch(c), BD_OUT + KV_HEADS, RTP_IDX_V_BD);
    base.insert(base.end(), reads.begin(), reads.end());
    base.insert(base.end(), writes.begin(), writes.end());

    // 2. The RTP words of the cores, before the first push: a core reads them when its header is
    //    there (no RTP lock). The k header: [pos param | pad: the end of q_norm | k_norm]; the k
    //    core writes the addresses of the BDs. The q header: each piece of q_norm Q_CORES times
    //    (the mem tile deals the items to the q cores in turn). The static transfers follow: with
    //    a rope table of the call, its rope rows too (the rows r0 .. of the table, no patch).
    for (int r = 0; r < Q_CORES; ++r)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, r), RTP_IDX_ROW_COUNT), n);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_ROW_COUNT), n);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_KV_ROWS), (uint32_t)kv_rows);
    batch.write(seq.buffer_addr(rtp, RTP_IDX_ROW0), r0);
    batch.linear(ropek_ch(c), BD_PARAM, Dtype::i32, pos, 0, PARAM_LEN);
    batch.linear(ropek_ch(c), BD_K_NORM, Dtype::bf16, norm, HEAD_DIM - K_HDR_PAD_LEN, K_HDR_PAD_LEN + HEAD_DIM);
    // The k heads, then the v heads: n rows of one head, head by head
    batch.copy({c, dma_dir::mm2s, SHIM_MM2S_K}, BD_KV, Dtype::word, qkv, r0 * QKV_ROW_WORDS + K_AT_WORDS,
               {1, 2 * KV_HEADS, n, HEAD_MX_WORDS}, {0, HEAD_MX_WORDS, QKV_ROW_WORDS, 1});
    batch.copy(rope_ch(c), BD_Q_NORM, Dtype::bf16, norm, 0, {1, W_PIECES, Q_CORES, ROPE_DIM}, {0, ROPE_DIM, 0, 1});
    batch.copy({c, dma_dir::mm2s, SHIM_MM2S_Q}, BD_Q, Dtype::word, qkv, r0 * QKV_ROW_WORDS, {1, 1, n, QM_ROW_WORDS},
               {0, 0, QKV_ROW_WORDS, 1});
    if (rope_per_chunk) {
      batch.linear(rope_ch(c), BD_ROPE_Q, Dtype::bf16, rope, r0 * ROPE_DIM, n * ROPE_DIM);
      batch.copy(ropek_ch(c), BD_ROPE_K, Dtype::bf16, rope, r0 * ROPE_DIM, {1, KV_HEADS, n, ROPE_DIM},
                 {0, 0, ROPE_DIM, 1});
    }
    batch.linear({c, dma_dir::s2mm, SHIM_S2MM_Q}, BD_Q_OUT, Dtype::word, q, r0 * QM_ROW_WORDS, n * QM_ROW_WORDS, true);
  }
  batch.emit(base); // the base words before the first push: the k core reads them when its header comes
  // 3. The addresses of the k core into the BDs (Bundles of at most 8 words: $r0..$r7), then push the BDs. After steps 1-2
  //    of all columns: the single uC waits here for the k core of a column, the other columns already run.
  //    The pushes without a token are WRITE_32 in the same Bundle; the rope BDs go first (the cores need them first).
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
    // BD words 0, 1 of a shim BD: from the words at `src` (the BDW buffer)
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

/// The sequence of a call of L rows (any L >= 1). The BD field that depends on L is the D1 size (12-bit wrap: the rows of
/// a column in one BD, BD_ROWS_MAX). A longer call runs in passes of equal size, one after another: each pass is a
/// launch of the cores (the rings go on as in a rerun) and waits for its tokens. cols: the columns used (0: by L; tests).
inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope,
                     Bind q, Bind k, Bind v, bool rope_per_chunk = false, int cols = 0) {
  if (L < 1 || kv_rows < L)
    throw std::invalid_argument(std::format("qk_norm_rope_mxint8: L {} is less than 1, or kv_rows {} is less than L", L, kv_rows));
  // A BD holds a 32-bit byte offset: the qkv and q buffers of the call must end below 4 GiB
  if ((uint64_t)L * QKV_ROW_WORDS * 4 + qkv.byte_offset > UINT32_MAX ||
      (uint64_t)L * QM_ROW_BYTES + q.byte_offset > UINT32_MAX)
    throw std::invalid_argument(std::format("qk_norm_rope_mxint8: L {}: the qkv or q rows are past 4 GiB (32-bit BD offset)", L));
  const int ncols = used_cols(L, cols);
  const int most = ncols * BD_ROWS_MAX; // the rows of one pass
  const int passes = (L + most - 1) / most;
  for (int p = 0; p < passes; ++p)
    sequence_pass(seq, L / passes + (p < L % passes), p * (L / passes) + std::min(p, L % passes), ncols, kv_rows, pos,
                  qkv, norm, rope, q, k, v, rope_per_chunk);
}

/// sequence as an op of an app (program qk_norm_rope_mxint8/qk_norm_rope_mx). cols: the columns used (0: by L; tests).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k, Bind v,
           bool rope_per_chunk = false, int cols = 0)
      : npu_metadata("qk_norm_rope_mxint8/qk_norm_rope_mx", seq_gen), L(L), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm),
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

} // namespace qk_norm_rope_mx
