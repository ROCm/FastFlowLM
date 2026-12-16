//===- moe_gather_mxint8_seq.hpp - the prefill MoE's gather on the NPU ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//   pool[SET_ROWS q + r] = x[token r of set q], for the sets of the table
//   x [tokens][D / 32][33] MX33; pool [sets][SET_ROWS][D / 32][33] MX33 (rows of pool set q at q SET_ROWS);
//   tab [COLS][TAB_COL_WORDS] int32: per column [sets n >= 1, scratch set], then per set
//   [pool set, SET_ROWS tokens]. The scratch set (a pool set no set of the call names)
//   takes one set of nothing from each column. table_* below write it.
//   moe_gather_mxint8::sequence(seq, Bind x, Bind tab, Bind pool);
//
// The call has no size: the counts are in the table (written per call), so one app
// serves every call. Per column: the steered BDs are written, not pushed; the core
// gets their patched addresses (x row 0, pool row 0), the shim-local addresses of
// the BD words and of the queues, and pushes every BD itself (control packets).
// Its last push asks a token: the sequence waits for it.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "moe_gather_mxint8_params.hpp"

#include "launch/hw/tile.hpp"

#include <format>
#include <optional>
#include <stdexcept>
#include <vector>

namespace moe_gather_mxint8 {

using npu_utils::dma_dir;

/// Column c's table: n sets (1 .. SETS), the scratch set; returns where its sets go
/// ([pool set, SET_ROWS tokens] each, from the column's word HDR_WORDS).
inline int32_t *table_column(int32_t *tab, int c, int n, int scratch_set) {
  if (n < 1 || n > SETS)
    throw std::invalid_argument(std::format("moe_gather_mxint8: {} sets in column {} (1 .. {})", n, c, (int)SETS));
  int32_t *col = tab + (size_t)c * TAB_COL_WORDS;
  col[HDR_SETS] = n;
  col[HDR_SCRATCH] = scratch_set;
  return col + HDR_WORDS;
}

inline void sequence(npu_utils::npu_sequence &seq, Bind x, Bind tab, Bind pool) {
  static_assert(RTP_IDX_SRC_HI == RTP_IDX_SRC_LO + 1 && RTP_IDX_DST_LO == RTP_IDX_SRC_LO + 2 &&
                RTP_IDX_DST_HI == RTP_IDX_SRC_LO + 3);
  static_assert(RTP_IDX_DST_BD == RTP_IDX_SRC_BD + 1 && RTP_IDX_BD_STRIDE == RTP_IDX_SRC_BD + 2 &&
                RTP_IDX_SRC_QUEUE == RTP_IDX_SRC_BD + 3 && RTP_IDX_DST_QUEUE == RTP_IDX_SRC_BD + 4);
  const bool keep_dst = pool.arg >= x.arg && pool.arg >= tab.arg;
  const bool keep_tab = !keep_dst && tab.arg >= x.arg;
  const bool keep_src = !keep_dst && !keep_tab;
  for (int c = 0; c < COLS; ++c) {
    const npu_utils::shim_channel srcch{c, dma_dir::mm2s, SHIM_SRC}, tabch{c, dma_dir::mm2s, SHIM_TAB},
        dstch{c, dma_dir::s2mm, SHIM_DST};
    const launch::ShimTile shim(c);
    if (c == 0) {
      if (keep_dst)
        seq.npu_dma_memcpy_nd({.metadata = dstch, .bd_id = DST_BD0, .mem = pool.mem(),
                               .offsets = {0, 0, 0, 0, pool.word()}, .sizes = {1, 1, 1, 1, SET_ROWS * ROW_WORDS},
                               .strides = {0, 0, 0, 0, 1}, .push = false});
      else if (keep_tab)
        seq.npu_dma_memcpy_nd({.metadata = tabch, .bd_id = BD_TAB, .mem = tab.mem(),
                               .offsets = {0, 0, 0, 0, element_at(tab, Dtype::word)},
                               .sizes = {1, 1, 1, 1, TAB_COL_WORDS}, .strides = {0, 0, 0, 0, 1}, .push = false});
      else
        seq.npu_dma_memcpy_nd({.metadata = srcch, .bd_id = SRC_BD0, .mem = x.mem(),
                               .offsets = {0, 0, 0, 0, x.word()}, .sizes = {1, 1, 1, 1, ROW_WORDS},
                               .strides = {0, 0, 0, 0, 1}, .push = false});
    }
    std::vector<npu_utils::uc_op> ops;
    ops.reserve(38);
    auto add_bd = [&](npu_utils::shim_channel ch, uint32_t bd_id, Bind b, uint32_t word_off, uint32_t count,
                      bool patch, std::optional<uint32_t> w5 = std::nullopt) {
      launch::Memcpy m{.metadata = ch,
                       .bd_id = bd_id,
                       .mem = {npu_utils::detail::kFirstBufferArg + b.arg, 4},
                       .offsets = {0, 0, 0, 0, word_off},
                       .sizes = {1, 1, 1, 1, count},
                       .strides = {0, 0, 0, 0, 1},
                       .push = false};
      auto w = launch::detail::memcpy_bd_words(m);
      if (w5)
        w[5] = *w5;
      ops.push_back(cert::DmaSyncCopy{seq.shim_bd_addr(ch, bd_id), {w.begin(), w.end()},
                                      patch ? std::optional<uint32_t>(m.mem.index) : std::nullopt});
    };
    // the two chained sets of SET_ROWS x rows (only SRC_BD0 needs XRT patching; the core rewrites words 0..1 of all)
    for (uint32_t k = 0; k < 2 * SET_ROWS; ++k) {
      const uint32_t next = k % SET_ROWS == SET_ROWS - 1 ? 0u : (1u << 26) | (((SRC_BD0 + k + 1) & 0xfu) << 27);
      if (c == 0 && k == 0 && keep_src)
        ops.push_back(cert::DmaSyncCopy{seq.shim_bd_addr(srcch, SRC_BD0, 5), {next}});
      else
        add_bd(srcch, SRC_BD0 + k, x, x.word(), ROW_WORDS, k == 0, next);
    }
    // the ring of pool set BDs (only DST_BD0 needs XRT patching; the core rewrites words 0..1 of all)
    for (uint32_t k = 0; k < DST_RING; ++k) {
      if (c == 0 && k == 0 && keep_dst)
        continue;
      add_bd(dstch, DST_BD0 + k, pool, pool.word(), SET_ROWS * ROW_WORDS, k == 0);
    }
    const std::string rtp = std::format("{}_{}_0", RTP_BUF_NAME, c);
    const uint32_t src0 = shim.bd_addr(dma_dir::mm2s, SHIM_SRC, SRC_BD0);
    ops.push_back(cert::DmaSyncCopy{seq.buffer_addr(rtp, RTP_IDX_SRC_BD, 5),
                                    {src0 - shim.base(),
                                      shim.bd_addr(dma_dir::s2mm, SHIM_DST, DST_BD0) - shim.base(),
                                      shim.bd_addr(dma_dir::mm2s, SHIM_SRC, SRC_BD0 + 1) - src0,
                                      shim.chan(dma_dir::mm2s, SHIM_SRC).queue - shim.base(),
                                      shim.chan(dma_dir::s2mm, SHIM_DST).queue - shim.base()}});
    if (!(c == 0 && keep_tab))
      add_bd(tabch, BD_TAB, tab, element_at(tab, Dtype::word) + (uint32_t)c * TAB_COL_WORDS, TAB_COL_WORDS, true);

    const uint32_t rtp0 = seq.buffer_addr(rtp, RTP_IDX_SRC_LO, 4);
    ops.push_back(npu_utils::uc_read32{0, seq.shim_bd_addr(srcch, SRC_BD0, 1)});
    ops.push_back(npu_utils::uc_read32{1, seq.shim_bd_addr(srcch, SRC_BD0, 0)});
    ops.push_back(npu_utils::uc_read32{2, seq.shim_bd_addr(dstch, DST_BD0, 1)});
    ops.push_back(npu_utils::uc_read32{3, seq.shim_bd_addr(dstch, DST_BD0, 0)});
    ops.push_back(npu_utils::uc_write32_d{rtp0 + 0, 0});
    ops.push_back(npu_utils::uc_write32_d{rtp0 + 4, 1});
    ops.push_back(npu_utils::uc_write32_d{rtp0 + 8, 2});
    ops.push_back(npu_utils::uc_write32_d{rtp0 + 12, 3});
    ops.push_back(cert::MaskWrite32{shim.chan(dma_dir::s2mm, SHIM_DST).ctrl, launch::ShimTile::kTokenMask,
                                    launch::ShimTile::token_field(c)});
    seq.npu_uc_bundle(ops);
    seq.set_lock_value(std::format("{}_{}_0", RTP_LOCK_NAME, c), 1);
    seq.npu_push_bd(tabch, BD_TAB);
  }
  for (int c = 0; c < COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_DST});
}

struct metadata : npu_utils::npu_metadata {
  metadata(Bind x, Bind tab, Bind pool) : npu_metadata("moe_gather_mxint8/moe_gather_mxint8", seq_gen), x(x), tab(tab), pool(pool) {}
  Bind x, tab, pool;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.x, self.tab, self.pool);
  }
};

} // namespace moe_gather_mxint8
