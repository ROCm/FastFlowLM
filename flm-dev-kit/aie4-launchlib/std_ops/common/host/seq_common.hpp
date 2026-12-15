#ifndef STD_OPS_COMMON_HOST_SEQ_COMMON_HPP
#define STD_OPS_COMMON_HOST_SEQ_COMMON_HPP
//===- common/host/seq_common.hpp -- shared host sequence utilities -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Shared single-uC sequence utilities for std_ops:
//   - BdBatch: batches RTP/BD register writes into DES_SYNC chains on uC 0
//   - Mem-tile BD register address helpers (AIE4 mem tile row 1)
//===----------------------------------------------------------------------===//

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <variant>
#include <vector>

#include "npu_utils/aie4/bind.hpp"
#include "npu_utils/aie4/npu_sequence.hpp"

namespace std_ops {

/// Batch shim BD writes, RTP/register writes, and channel queue pushes into compact uC 0 bundles.
class BdBatch {
public:
  using Bind = ::Bind;
  using Dtype = ::Dtype;

  explicit BdBatch(npu_utils::npu_sequence &seq) : seq_(seq) {}

  void write(uint32_t addr, uint32_t value) { words_.push_back(cert::DmaSyncCopy{addr, {value}}); }
  void memcpy(launch::Memcpy m) { bds_.push_back(m); }

  void copy(npu_utils::shim_channel ch, uint32_t bd, Dtype type, const Bind &b, uint32_t offset,
            std::array<uint32_t, 4> sizes, std::array<uint32_t, 4> strides, bool token = false, bool push = true,
            int packet_id = -1) {
    bds_.push_back({.metadata = ch,
                    .bd_id = bd,
                    .mem = {b.arg, type.bytes},
                    .offsets = {0, 0, 0, 0, element_at(b, type) + offset},
                    .sizes = {1, sizes[0], sizes[1], sizes[2], sizes[3]},
                    .strides = {0, strides[0], strides[1], strides[2], strides[3]},
                    .issue_token = token,
                    .push = push,
                    .packet_id = packet_id});
  }

  void linear(npu_utils::shim_channel ch, uint32_t bd, Dtype type, const Bind &b, uint32_t offset, uint32_t count,
              bool token = false, bool push = true, int packet_id = -1) {
    copy(ch, bd, type, b, offset, {1, 1, 1, count}, {0, 0, 0, 1}, token, push, packet_id);
  }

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
      m.repeat_count = 0;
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
    if (!mid.empty()) {
      if (bytes_ + 12 * mid.size() > 7000)
        flush();
      ops_.insert(ops_.end(), mid.begin(), mid.end()), bytes_ += 12 * mid.size(), chain_ = 0;
    }
    std::map<std::tuple<int, int, int>, size_t> rank;
    std::set<std::tuple<int, int, int>> done;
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

/// AIE4 mem-tile (row 1) BD base and channel control addresses.
inline uint32_t mt_bd_addr(int col, int bd, int word = 0) {
  return launch::Tile(col, 1).addr(0xA0000u + uint32_t(bd) * 0x20u + uint32_t(word) * 4u);
}
inline uint32_t mt_s2mm_ctrl_addr(int col, int ch) {
  return launch::Tile(col, 1).addr(0xA0600u + uint32_t(ch) * 8u);
}
inline uint32_t mt_s2mm_queue_addr(int col, int ch) {
  return launch::Tile(col, 1).addr(0xA0604u + uint32_t(ch) * 8u);
}
inline uint32_t mt_mm2s_ctrl_addr(int col, int ch) {
  return launch::Tile(col, 1).addr(0xA0640u + uint32_t(ch) * 8u);
}
inline uint32_t mt_mm2s_queue_addr(int col, int ch) {
  return launch::Tile(col, 1).addr(0xA0644u + uint32_t(ch) * 8u);
}

} // namespace std_ops

#endif // STD_OPS_COMMON_HOST_SEQ_COMMON_HPP
