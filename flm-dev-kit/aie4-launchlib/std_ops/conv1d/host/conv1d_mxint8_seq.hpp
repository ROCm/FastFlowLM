//===- conv1d_mxint8_seq.hpp - the runtime sequence of the conv1d_mxint8 app --*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = MXINT8(silu(conv1d([state; x]))) over D channels on all the cores
// (iron/conv1d_mxint8_design.py). The last STATE_ROWS rows of [state; x] go back as
// the new state (bf16). x [L][X_ROW_BYTES] bytes (q | k | v): a row is D / 32 MX36 units
// (4 x [E][8 int8], the same E; the y of dqmm_mxint8); y [L][Y_ROW_BYTES] bytes: a row is
// D / 32 OCP MXINT8 blocks [E8M0][32 int8] along the channels (the qkv row of
// gdn_prefill_mxint8); w [TAPS][D] bf16 (w[TAPS - 1] takes the newest row), state
// [STATE_ROWS][D] bf16. state_in can be state_out. The numbers come from
// conv1d_mxint8_params.hpp. The x and y offsets of a Bind count 32-bit words.
//
// The program has no once-only BD (w and st go to a core in each launch):
// metadata::rerun is true. Each launch is the same sequence.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "conv1d_mxint8_params.hpp"

#include <array>
#include <format>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace conv1d_mxint8 {

using npu_utils::dma_dir;

/// Fewer uC actions a launch (decode time): the RTP words and the BD words go in one uC DMA chain, then the
/// pushes go as uC DMA copies to the queue registers, one chain for each push rank (rank r: the r-th push of
/// a channel; a chain has no order, a WRITE_32 ends it). A BD with a token is pushed last on its channel.
/// launch::detail::memcpy_bd_words is not launchlib API: check it after a launchlib change.
class BdBatch {
public:
  explicit BdBatch(npu_utils::npu_sequence &seq) : seq_(seq) {}
  void write(uint32_t addr, uint32_t value) { words_.push_back(cert::DmaSyncCopy{addr, {value}}); }
  void copy(npu_utils::shim_channel ch, uint32_t bd, Dtype type, const Bind &b, uint32_t offset,
            std::array<uint32_t, 4> sizes, std::array<uint32_t, 4> strides, bool token = false, bool push = true,
            int packet_id = -1) {
    bds_.push_back({.metadata = ch, .bd_id = bd, .mem = {b.arg, type.bytes},
                    .offsets = {0, 0, 0, 0, element_at(b, type) + offset},
                    .sizes = {1, sizes[0], sizes[1], sizes[2], sizes[3]},
                    .strides = {0, strides[0], strides[1], strides[2], strides[3]}, .issue_token = token, .push = push,
                    .packet_id = packet_id});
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

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  // L has no limit of its own. The x and y BDs count the rows in dimension D3, which has no size field
  // (the 12-bit size fields are D0 .. D2): the BD ends when its buffer length (32 bits) is done.
  if (L <= 0)
    throw std::invalid_argument(std::format("conv1d_mxint8: L {} is not 1 or more", L));
  const uint32_t n = (uint32_t)L;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (conv1d_mxint8_design.py).
  // The RTP words come before the first push (BdBatch): a core reads its word when its w and st are there.
  // One emit a column: column 0 starts early. One emit for all columns: L 2048 +5..10 us (2026-11-18 A/B).
  BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c)
    for (int k = 0; k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_ROW_COUNT), n);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t W = (uint32_t)COL_WIDTH[c];
    for (int k = 0; k < CORES; ++k) {
      const uint32_t bd = SHIM_BD_BANK * (k / 2) + SHIM_BDS_MM2S * (k % 2), at = (uint32_t)(COL_BASE[c] + k * COL_WIDTH[c]);
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_CORE0 + k};
      // One channel, two packet streams: w as [W / VEC][TAPS][VEC] and st (PKT_HDR), then the x rows (PKT_X).
      // An x band of a core is W / 32 units of 36 B = 9 W / 32 words.
      batch.copy(ch, bd + SHIM_BD_W, Dtype::bf16, w, at, {1, W / VEC, TAPS, VEC}, {0, VEC, D, 1}, false, true,
                 PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_STATE_IN, Dtype::bf16, state_in, at, {1, 1, STATE_ROWS, W}, {0, 0, D, 1}, false,
                 true, PKT_HDR[k]);
      batch.copy(ch, bd + SHIM_BD_X, Dtype::word, x, at / 32 * X_UNIT_BYTES / 4, {n, 1, 1, W / 32 * X_UNIT_BYTES / 4},
                 {X_ROW_BYTES / 4, 0, 0, 1}, false, true, PKT_X[k]);
    }
    // The units of the 4 cores in turn. y: one run of CORES bands a row (U words a band).
    // state_out: [row][piece][core][U words]; piece 0 = words [0, U) of the row of a core, piece 1 = [W / 2 - U, W / 2).
    const uint32_t U = (uint32_t)COL_Y_WORDS[c];
    const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_Y};
    batch.copy(ch, SHIM_BD_Y, Dtype::word, y, (uint32_t)COL_BASE[c] / 32 * MX_BLOCK_BYTES / 4, {n, 1, 1, CORES * U},
               {Y_ROW_BYTES / 4, 0, 0, 1});
    batch.copy(ch, SHIM_BD_STATE_OUT, Dtype::word, state_out, (uint32_t)COL_BASE[c] / 2, {STATE_ROWS, 2, CORES, U},
               {D / 2, W / 2 - U, W / 2, 1}, true);
    batch.emit();
  }
  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
}

/// sequence as an op of an app (program conv1d_mxint8/conv1d_mxint8).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out)
      : npu_metadata("conv1d_mxint8/conv1d_mxint8", seq_gen), L(L), x(x), w(w), state_in(state_in), y(y), state_out(state_out) { rerun = true; }
  int L;
  Bind x, w, state_in, y, state_out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.w, self.state_in, self.y, self.state_out);
  }
};

} // namespace conv1d_mxint8
