//===- moe_combine_mxint8_seq.hpp - mode-specialized MoE combine runtime sequence -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"
#include "npu_utils/aie4/bind.hpp"
#include "moe_combine_mx_0_params.hpp"
#include "moe_combine_mx_1_params.hpp"
#include "moe_combine_mx_2_params.hpp"
#include "moe_combine_mx_3_params.hpp"

#include "launch/hw/tile.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace moe_combine_mxint8 {

using npu_utils::dma_dir;
using std_ops::BdBatch;

using moe_combine_mx_0::D;
using moe_combine_mx_0::TOPK;
using moe_combine_mx_0::COLS;
using moe_combine_mx_0::CORES;
using moe_combine_mx_0::QD;
using moe_combine_mx_0::ROW_WORDS;
using moe_combine_mx_0::Y_ROW_BYTES;
using moe_combine_mx_0::Y_ROW_WORDS;
using moe_combine_mx_0::Y_PART_BYTES;
using moe_combine_mx_0::Y_PART_WORDS;
using moe_combine_mx_0::START_WORDS;
using moe_combine_mx_0::OUT_WORDS;
using moe_combine_mx_0::Q_WORDS;
using moe_combine_mx_0::RING;
using moe_combine_mx_0::TAB_WORDS;
using moe_combine_mx_0::TAB_IDX_ROW;
using moe_combine_mx_0::TAB_IDX_W;
using moe_combine_mx_0::TAB_IDX_SW;
using moe_combine_mx_0::TAB_IDX_N;
using moe_combine_mx_0::MODE_SHARED;
using moe_combine_mx_0::MODE_BF16;
using moe_combine_mx_0::MODE_SW_DEV;
using moe_combine_mx_0::Y_BD0;
using moe_combine_mx_0::RTP_IDX_TOKENS;
using moe_combine_mx_0::RTP_IDX_BASE_LO;
using moe_combine_mx_0::RTP_IDX_BASE_HI;
using moe_combine_mx_0::RTP_IDX_BD_REG;
using moe_combine_mx_0::RTP_IDX_BD_STRIDE;
using moe_combine_mx_0::RTP_IDX_QUEUE_REG;
using moe_combine_mx_0::RTP_IDX_BD_WORDS;
using moe_combine_mx_0::RTP_BUF_NAME;
using moe_combine_mx_0::RTP_LOCK_NAME;
using moe_combine_mx_0::SHIM_MM2S_START;
using moe_combine_mx_0::SHIM_MM2S_TAB;
using moe_combine_mx_0::SHIM_MM2S_Y;
using moe_combine_mx_0::SHIM_S2MM_OUT;
using moe_combine_mx_0::SHIM_MM2S_SW;
using moe_combine_mx_0::SHIM_S2MM_SW;
using moe_combine_mx_0::ID_BYTES;

inline constexpr uint32_t BD_START = 0, BD_TAB = 1, BD_SCRATCH = 2, BD_OUT = 3;
inline constexpr uint32_t BD_SW_SRC = 31, BD_SW_DST = 29, BD_SW_REST = 30;
inline constexpr int kShared = MODE_SHARED, kBf16 = MODE_BF16, kSwDev = MODE_SW_DEV;
inline constexpr uint32_t SW_WRAP = 4095;

struct Range {
  int first = 0, count = 0;
};

inline Range column_tokens(int L, int c) {
  const int base = L / COLS, extra = L % COLS;
  return {c * base + std::min(c, extra), base + (c < extra)};
}

inline int table_row(int L, int t) {
  int c = 0;
  while (c + 1 < COLS && t >= column_tokens(L, c + 1).first)
    ++c;
  return t + c;
}

inline const char *program_path(int mode) {
  static constexpr const char *kProgs[4] = {
      "moe_combine_mxint8/moe_combine_mx_0",
      "moe_combine_mxint8/moe_combine_mx_1",
      "moe_combine_mxint8/moe_combine_mx_2",
      "moe_combine_mxint8/moe_combine_mx_3",
  };
  return kProgs[mode & 3];
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int mode, Bind y, Bind start, Bind tab, Bind out,
                     Bind scratch, Bind sw = {}) {
  if (L <= 0 || mode < 0 || mode > (kShared | kBf16 | kSwDev) || ((mode & kSwDev) && !(mode & kShared)))
    throw std::invalid_argument(std::format("moe_combine_mxint8: L {} or mode {} out of range", L, mode));

  if (mode & kSwDev) {
    BdBatch sw_batch(seq);
    for (int c = 0; c < COLS; ++c) {
      const Range tokens = column_tokens(L, c);
      if (!tokens.count)
        continue;
      const uint32_t T = (uint32_t)tokens.count, t0 = (uint32_t)tokens.first;
      const uint32_t q = T / SW_WRAP, rest = T % SW_WRAP;
      const npu_utils::shim_channel dst{c, dma_dir::s2mm, SHIM_S2MM_SW};
      const uint32_t at = (t0 + (uint32_t)c) * TAB_WORDS + TAB_IDX_SW;
      if (q)
        sw_batch.copy(dst, BD_SW_DST, Dtype::word, tab, at, {1, q, SW_WRAP, 1}, {0, SW_WRAP * TAB_WORDS, TAB_WORDS, 1}, !rest);
      if (rest)
        sw_batch.copy(dst, BD_SW_REST, Dtype::word, tab, at + q * SW_WRAP * TAB_WORDS, {1, 1, rest, 1}, {0, 0, TAB_WORDS, 1}, true);
      sw_batch.linear({c, dma_dir::mm2s, SHIM_MM2S_SW}, BD_SW_SRC, Dtype::word, sw, t0, T);
    }
    sw_batch.emit();
    for (int c = 0; c < COLS; ++c)
      if (column_tokens(L, c).count)
        seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_SW});
    mode &= ~kSwDev;
  }

  const uint32_t s_words = (mode & kShared) ? (uint32_t)Y_ROW_WORDS : (uint32_t)START_WORDS;
  const uint32_t o_words = (mode & kBf16) ? (uint32_t)ROW_WORDS : (uint32_t)OUT_WORDS;

  BdBatch batch(seq);
  std::vector<npu_utils::uc_op> mid;

  for (int c = 0; c < COLS; ++c) {
    const Range tokens = column_tokens(L, c);
    if (!tokens.count)
      continue;
    const uint32_t T = (uint32_t)tokens.count, t0 = (uint32_t)tokens.first;
    const npu_utils::shim_channel ych{c, dma_dir::mm2s, SHIM_MM2S_Y},
        startch{c, dma_dir::mm2s, SHIM_MM2S_START},
        tabch{c, dma_dir::mm2s, SHIM_MM2S_TAB},
        outch{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    const launch::ShimTile shim(c);

    for (uint32_t k = 0; k < 2 * TOPK; ++k)
      batch.linear(ych, Y_BD0 + k, Dtype::word, y, 0, Y_ROW_WORDS, false, false);

    const uint32_t bd0 = shim.bd_addr(dma_dir::mm2s, SHIM_MM2S_Y, Y_BD0);
    const std::string rtp0 = std::format("{}_{}_0", RTP_BUF_NAME, c);
    for (int k = 0; k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_TOKENS), T);
    batch.write(seq.buffer_addr(rtp0, RTP_IDX_BD_REG), bd0 - shim.base());
    batch.write(seq.buffer_addr(rtp0, RTP_IDX_BD_STRIDE), shim.bd_addr(dma_dir::mm2s, SHIM_MM2S_Y, Y_BD0 + 1) - bd0);
    batch.write(seq.buffer_addr(rtp0, RTP_IDX_QUEUE_REG), shim.chan(dma_dir::mm2s, SHIM_MM2S_Y).queue - shim.base());

    const uint32_t base_dst = seq.buffer_addr(rtp0, RTP_IDX_BASE_LO, 2);
    const uint32_t words_dst = seq.buffer_addr(rtp0, RTP_IDX_BD_WORDS, 4);
    mid.push_back(npu_utils::uc_read32{0, npu_utils::npu_sequence::shim_bd_addr(ych, Y_BD0, 1)});
    mid.push_back(npu_utils::uc_read32{1, npu_utils::npu_sequence::shim_bd_addr(ych, Y_BD0, 0)});
    for (uint32_t k = 0; k < 4; ++k)
      mid.push_back(npu_utils::uc_read32{2 + k, npu_utils::npu_sequence::shim_bd_addr(ych, Y_BD0, 2 + k)});
    mid.push_back(npu_utils::uc_write32_d{base_dst, 0});
    mid.push_back(npu_utils::uc_write32_d{base_dst + 4, 1});
    for (uint32_t k = 0; k < 4; ++k)
      mid.push_back(npu_utils::uc_write32_d{words_dst + 4 * k, 2 + k});

    batch.linear(outch, BD_SCRATCH, Dtype::word, scratch, 0, o_words);
    batch.linear(outch, BD_OUT, Dtype::word, out, t0 * o_words, T * o_words, true);
    batch.linear(tabch, BD_TAB, Dtype::word, tab, (t0 + (uint32_t)c) * TAB_WORDS, T * TAB_WORDS);
    batch.linear(startch, BD_START, Dtype::word, start, t0 * s_words, T * s_words);
  }

  batch.emit(mid);

  for (int c = 0; c < COLS; ++c)
    if (column_tokens(L, c).count)
      for (int k = 0; k < CORES; ++k)
        seq.lock_release(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);

  for (int c = 0; c < COLS; ++c)
    if (column_tokens(L, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, int mode, Bind y, Bind start, Bind tab, Bind out, Bind scratch, Bind sw = {})
      : npu_metadata(program_path(mode), seq_gen), L(L), mode(mode), y(y), start(start), tab(tab), out(out),
        scratch(scratch), sw(sw) {
    rerun = true;
  }
  int L, mode;
  Bind y, start, tab, out, scratch, sw;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.mode, self.y, self.start, self.tab, self.out, self.scratch, self.sw);
  }
};

} // namespace moe_combine_mxint8
