//===- moe_route_seq.hpp - the runtime sequence of moe_route -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The top TOP_K experts of each row and their softmax, on up to COLS * CORES
// cores (iron/moe_route_design.py). Buffers:
//
//   logits [L_pad][logits_cols] bf16: the op reads the first EXPERTS of a row
//   out    [L_pad][OUT_WORDS] u32: TOP_K expert ids, then their TOP_K weights (fp32)
//
// L_pad is L rounded up to BLOCK_ROWS. The op reads and writes the rows past
// L too. The blocks of BLOCK_ROWS rows go in rounds of CORES (one block for
// each core of a column). The rounds go to the columns in runs. The last
// round can have fewer real blocks than cores: the spare cores do the last
// block again and write the same bytes over its out rows.
//
// Each column has IN_STREAMS shim channels of in blocks; stream q has the
// blocks of the cores CORES_PER_STREAM q .. CORES_PER_STREAM (q + 1) - 1, a
// round at a time. The real blocks of a stream are one BD (the full rounds:
// the blocks of a round are next to each other), maybe one BD of a half
// round, and then the spare blocks (the last block again).
//
// All offsets, sizes and strides count 32-bit words. The numbers come from
// moe_route_params.hpp (made by iron/moe_route_design.py, read-only).
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "moe_route_params.hpp"
#include "npu_utils/aie4/bind.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <vector>

namespace moe_route {

using npu_utils::dma_dir;

/// The in blocks of in stream q of a column that has the rounds [first, first + n) of `blocks` blocks (pure).
struct InPlan {
  int first_block = 0, full = 0, rem = 0, spares = 0;
  int block(int s) const { return first_block + (s / CORES_PER_STREAM) * CORES + s % CORES_PER_STREAM; }
};

inline InPlan plan_in(int blocks, int first, int n, int q) {
  InPlan p;
  p.first_block = CORES * first + CORES_PER_STREAM * q;
  const int total = CORES_PER_STREAM * n;
  int real = 0;
  while (real < total && p.block(real) < blocks)
    ++real;
  p.full = real / CORES_PER_STREAM, p.rem = real % CORES_PER_STREAM, p.spares = total - real;
  return p;
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int logits_cols, Bind logits, Bind out) {
  if (L <= 0 || logits_cols < EXPERTS || logits_cols % 2)
    throw std::invalid_argument(std::format("moe_route: L {}, logits row {}", L, logits_cols));
  const int blocks = (L + BLOCK_ROWS - 1) / BLOCK_ROWS, rounds = (blocks + CORES - 1) / CORES;
  const uint32_t row = (uint32_t)logits_cols / 2, block_in = BLOCK_ROWS * row;
  if ((uint64_t)CORES * block_in > 0x3fffff)
    throw std::invalid_argument(std::format("moe_route: logits row {} is too wide (22-bit BD step)", logits_cols));
  if ((uint64_t)blocks * block_in * 4 > 0xffffffffull)
    throw std::invalid_argument(std::format("moe_route: the logits of L {} are more than 4 GiB (32-bit BD address)", L));

  // Register highest buffer index in Rt::args() on col 0 in BD 0 (immediately overwritten below).
  const Bind max_b = out.arg > logits.arg ? out : logits;
  seq.npu_dma_memcpy_nd({.metadata = {0, dma_dir::mm2s, SHIM_MM2S_IN},
                         .bd_id = SHIM_BD_IN,
                         .mem = max_b.mem(),
                         .offsets = {0, 0, 0, 0, 0},
                         .sizes = {1, 1, 1, 1, 1},
                         .strides = {0, 0, 0, 0, 1},
                         .push = false});

  // All actions run on uC 0: emit each column's BDs as one DES_SYNC + immediate queue pushes.
  bool used[COLS] = {};
  for (int c = 0, first = 0; c < COLS; ++c) {
    const int n = rounds / COLS + (c < rounds % COLS);
    if (!n)
      continue;
    used[c] = true;
    const launch::ShimTile shim(c);
    std::vector<npu_utils::uc_op> ops, pushes;
    auto add_bd = [&](npu_utils::shim_channel ch, uint32_t bd_id, Bind b, uint32_t off, std::array<uint32_t, 4> sz,
                      std::array<uint32_t, 4> st, bool issue_token = false) {
      launch::Memcpy m{.metadata = ch,
                       .bd_id = bd_id,
                       .mem = {npu_utils::detail::kFirstBufferArg + b.arg, Dtype::word.bytes},
                       .offsets = {0, 0, 0, 0, element_at(b, Dtype::word) + off},
                       .sizes = {1, sz[0], sz[1], sz[2], sz[3]},
                       .strides = {0, st[0], st[1], st[2], st[3]},
                       .push = false};
      const auto w = launch::detail::memcpy_bd_words(m);
      ops.push_back(cert::DmaSyncCopy{seq.shim_bd_addr(ch, bd_id), {w.begin(), w.end()}, m.mem.index});
      const auto hw = shim.chan(ch.dir, ch.channel);
      if (issue_token)
        pushes.push_back(cert::MaskWrite32{hw.ctrl, launch::ShimTile::kTokenMask, launch::ShimTile::token_field(c)});
      pushes.push_back(cert::Write32{hw.queue, (bd_id & 0xfu) | (issue_token ? 0x80000000u : 0u)});
    };
    for (int q = 0; q < IN_STREAMS; ++q) {
      const InPlan p = plan_in(blocks, first, n, q);
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, SHIM_MM2S_IN + q};
      const uint32_t bd = SHIM_BD_IN + 3 * q;
      if (p.full)
        add_bd(ch, bd, logits, (uint32_t)p.first_block * block_in,
               {(uint32_t)p.full, 1, CORES_PER_STREAM * BLOCK_ROWS, EXPERTS / 2}, {CORES * block_in, 0, row, 1});
      if (p.rem)
        add_bd(ch, bd + 1, logits, (uint32_t)p.block(p.full * CORES_PER_STREAM) * block_in,
               {1, 1, (uint32_t)p.rem * BLOCK_ROWS, EXPERTS / 2}, {0, 0, row, 1});
      if (p.spares)
        add_bd(ch, bd + 2, logits, (uint32_t)(blocks - 1) * block_in,
               {1, (uint32_t)p.spares, BLOCK_ROWS, EXPERTS / 2}, {0, 0, row, 1});
    }
    const int last = std::min(blocks, CORES * (first + n)), spares = CORES * (first + n) - last;
    const npu_utils::shim_channel out_ch{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    add_bd(out_ch, SHIM_BD_OUT, out, (uint32_t)(CORES * first) * OUT_BLOCK_WORDS,
           {1, 1, 1, (uint32_t)(last - CORES * first) * OUT_BLOCK_WORDS}, {0, 0, 0, 1}, !spares);
    if (spares)
      add_bd(out_ch, SHIM_BD_OUT_SPARE, out, (uint32_t)(blocks - 1) * OUT_BLOCK_WORDS,
             {1, 1, (uint32_t)spares, OUT_BLOCK_WORDS}, {0, 0, 0, 1}, true);
    ops.insert(ops.end(), pushes.begin(), pushes.end());
    seq.npu_uc_bundle(ops);
    first += n;
  }
  for (int c = 0; c < COLS; ++c)
    if (used[c])
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

/// sequence as an op of an app (program moe_route/moe_route).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int logits_cols, Bind logits, Bind out)
      : npu_metadata("moe_route/moe_route", seq_gen), L(L), logits_cols(logits_cols), logits(logits), out(out) {
    rerun = true;
  }
  int L, logits_cols;
  Bind logits, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.logits_cols, op.logits, op.out);
  }
};

} // namespace moe_route
