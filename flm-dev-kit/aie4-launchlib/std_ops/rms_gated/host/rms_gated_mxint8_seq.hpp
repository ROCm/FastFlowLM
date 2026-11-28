//===- rms_gated_mxint8_seq.hpp - the runtime sequence of rms_gated_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated norm over L rows on up to COLS * CORES cores (iron/rms_gated_mxint8_design.py), rows packed:
//   x [L][HEADS * HEAD / 32] MX36 units (4 x [E][8 int8], 36 B), z the same, w = ssm_norm [HEAD] bf16
//   y [L][HEADS * HEAD / 32] MX36 units = rmsnorm_HEAD(x) w silu(z), for each head
// A chunk is CHUNK_HEADS heads (CHUNK_BYTES bytes, a whole count of words); the L * CHUNKS_PER_ROW chunks
// are in a line. The chunks go in groups of CORES, one chunk per core of a column, as rms_gated.
//
// The offsets, sizes and strides of x, z and y count 32-bit words; those of w count bf16. The numbers come
// from rms_gated_mxint8_params.hpp (made by iron/rms_gated_mxint8_design.py, read-only). Each Bind of x, z
// and y must start on a 4 B boundary.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "rms_gated_mxint8_params.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <tuple>
#include <variant>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace rms_gated_mxint8 {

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

/// The chunks [first, first + count) of a column.
struct Range {
  int first = 0, count = 0;
};

/// The chunks of column c, of U chunks.
inline Range column_chunks(int U, int c) {
  const int groups = (U + CORES - 1) / CORES;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(U, g0 * CORES);
  return {first, std::min(U, (g0 + gn) * CORES) - first};
}

/// The chunks of core k of a column of n chunks (the mem tile deals them in
/// turn: chunk i goes to core i % CORES).
inline int core_chunks(int n, int k) { return (n - k + CORES - 1) / CORES; }

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind z, Bind w, Bind y) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_gated_mxint8: L {} out of range", L));
  // U is an int: L x CHUNKS_PER_ROW must not wrap (the 4 GiB limit of the BD offsets is checked by the launch library)
  if ((int64_t)L * CHUNKS_PER_ROW > INT32_MAX)
    throw std::invalid_argument(std::format("rms_gated_mxint8: L {} is too large (chunk count past 2^31)", L));
  const int U = L * CHUNKS_PER_ROW;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0
  // (rms_gated_mxint8_design.py). A launch is the same sequence each time (no once-only BD), so an app can set `rerun`.
  // The chunk count of each core, in one uC DMA chain before the BDs: a core reads it after its w came.
  BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = (uint32_t)column_chunks(U, c).count;
    for (int k = 0; n && k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_CHUNK_COUNT),
                  (n + CORES - 1) / CORES);
  }
  for (int c = 0; c < COLS; ++c) {
    const Range chunks = column_chunks(U, c);
    if (!chunks.count)
      continue;
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X}, zch{c, dma_dir::mm2s, SHIM_MM2S_Z},
        wch{c, dma_dir::mm2s, SHIM_MM2S_W}, ych{c, dma_dir::s2mm, SHIM_S2MM_Y};
    const uint32_t n = (uint32_t)chunks.count, at = (uint32_t)chunks.first * CHUNK_WORDS;
    // The mem tile deals in turn and must end at core 0: `pad` chunks first (x, z: chunk `first`
    // again, y: to the place of chunk `first`, which the real chunk then overwrites).
    const uint32_t pad = (CORES - n % CORES) % CORES;
    // w = ssm_norm: one DDR run of HEAD to all cores of the column (each core copies it for each head)
    batch.linear(wch, SHIM_BD_W, Dtype::bf16, w, 0, HEAD);
    if (pad) {
      batch.copy(xch, SHIM_BD_X_PAD, Dtype::word, x, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(zch, SHIM_BD_Z_PAD, Dtype::word, z, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(ych, SHIM_BD_Y_PAD, Dtype::word, y, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
    }
    // The chunks of a column are one run of memory: a linear BD (the launch library sees that the strides cover the
    // sizes). A linear BD has no 12-bit size field, only the 32-bit buffer length: n has no limit.
    batch.copy(xch, SHIM_BD_X, Dtype::word, x, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(zch, SHIM_BD_Z, Dtype::word, z, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(ych, SHIM_BD_Y, Dtype::word, y, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1}, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (column_chunks(U, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
}

/// sequence as an op of an app (program rms_gated_mxint8/rms_gated_mxint8).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind z, Bind w, Bind y)
      : npu_metadata("rms_gated_mxint8/rms_gated_mxint8", seq_gen), L(L), x(x), z(z), w(w), y(y) {
    rerun = true; // the same sequence each launch (HW run 2026-11-25: rerun test and mixed runlist pass)
  }
  int L;
  Bind x, z, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.z, self.w, self.y);
  }
};

} // namespace rms_gated_mxint8
