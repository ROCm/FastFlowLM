//===- attn_fused_mxint8_seq.hpp - the runtime sequence of attn_fused_mx -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Decode attention of one token at position pos (read on the device), in one call
// (program attn_fused_mxint8/attn_fused_mx, attn_fused/mxint8/iron/attn_fused_mx_design.py), with an MXINT8 KV
// cache. The model numbers and two flags come from the config (attn_fused_mx_params.hpp): HAS_QK_NORM (q / k RMS norm before the rope) and HAS_GATE (gate in
// the qkv row, output = sigmoid(gate) * attention).
//
// Buffers:
//   pos   PARAM_WORDS int32 (pos at PARAM_IDX_POS, the rope offset at PARAM_IDX_ROPE_OFFSET), then the rope row of
//         the token: ROPE_DIM bf16 (cos | sin) of row pos + rope offset of the rope table (POS_WORDS int32 in
//         all). The host writes both for each token. The rope row is pos + rope offset (0 for plain text;
//         M-RoPE text after an image).
//   qkv   bf16: q [Q_HEADS][HEAD_DIM] | gate [Q_HEADS][HEAD_DIM] (HAS_GATE only) |
//         k [KV_HEADS][HEAD_DIM] | v [KV_HEADS][HEAD_DIM]   (QKV_WORDS int32)
//   norm  [q_norm HEAD_DIM | k_norm HEAD_DIM] bf16 (HAS_QK_NORM only; with no norm the device does not read it,
//         bind any buffer)
//   k, v  caches [KV_HEADS][kv_rows][MX_ROW_BYTES] MXINT8: a row is HEAD_DIM / 32 blocks of 33 B ([E][32 int8],
//         value m / 64 * 2^(E - 127)); rows 0..pos-1 valid; the op writes row pos (the hardware quantize rule)
//   out   [Q_HEADS][HEAD_DIM] bf16 (the attention, times sigmoid(gate) with HAS_GATE)
// Sizes: HEAD_DIM 256, KV_HEADS 2 or 4. The sequence is for one cache size. It serves each pos up to
// kv_rows - BLK.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "attn_fused_mx_params.hpp"
#include "npu_utils/bind.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <tuple>
#include <vector>

namespace attn_fused_mx {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

inline void decode(npu_utils::npu_sequence &seq, int kv_rows, Bind pos, Bind qkv, [[maybe_unused]] Bind norm, Bind k,
                   Bind v,
                   Bind out) {
  if (kv_rows < 2 * BLK || kv_rows % BLK)
    throw std::invalid_argument(std::format("attn_fused_mx: kv_rows {} must be a multiple of {} and at least {}",
                                            kv_rows, BLK, 2 * BLK));
  const uint32_t head_words = (uint32_t)kv_rows * MX_ROW_WORDS, every = UNITS * BLOCK_WORDS;
  const uint32_t n_max = (uint32_t)kv_rows / (UNITS * BLK) + 2;
  auto mm2s = [](int c, int ch) { return shim_channel{c, dma_dir::mm2s, ch}; };
  // A linear BD of `words` words from word `at` of `b`. Pushed unless `push` is false.
  auto lin = [&](shim_channel ch, uint32_t bd, const Bind &b, uint32_t at, uint32_t words, bool token = false,
                 bool push = true) {
    seq.npu_dma_memcpy_nd({.metadata = ch, .bd_id = bd, .mem = b.mem(), .offsets = {0, 0, 0, 0, b.word() + at},
                           .sizes = {1, 1, 1, 1, words}, .strides = {0, 0, 0, 0, 1}, .issue_token = token,
                           .push = push});
  };
  // Copy words of the array on the uC: `moves` {source, destination} in one bundle (at most 8: the registers of a job).
  struct Move {
    uint32_t src, dst;
  };
  auto copy_words = [&](const std::vector<Move> &moves) {
    std::vector<npu_utils::uc_op> ops;
    for (size_t i = 0; i < moves.size(); ++i)
      ops.push_back(npu_utils::uc_read32{(uint32_t)i, moves[i].src});
    for (size_t i = 0; i < moves.size(); ++i)
      ops.push_back(npu_utils::uc_write32_d{moves[i].dst, (uint32_t)i});
    seq.npu_uc_bundle(ops);
  };
  auto bd_word = [](const shim_channel &ch, uint32_t bd, uint32_t word) {
    return npu_utils::npu_sequence::shim_bd_addr(ch, bd, word);
  };

  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (attn_fused_mx_design.py).
  // Phase 1 starts all columns (steps 1, 2), phase 2 does step 3, phase 3 waits for the outputs.
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c])
      continue;
    // 1. The header: param | rope row, the qkv row, the norms (HAS_QK_NORM). The cores start on it.
    lin(mm2s(c, 0), SHIM_BD_PARAM, pos, 0, POS_WORDS);
    lin(mm2s(c, 0), SHIM_BD_HDR, qkv, 0, QKV_WORDS);
    if constexpr (HAS_QK_NORM)
      lin(mm2s(c, 0), SHIM_BD_HDR + 1, norm, 0, 2 * ROW_WORDS);
    // 2. The K / V streams: the BDs (fixed start), the length from core (c, 0) into them, push.
    for (int t = 0; t < 2 * COL_HEADS; ++t) {
      const Bind &b = t & 1 ? v : k;
      seq.npu_dma_memcpy_nd({.metadata = mm2s(c, t), .bd_id = (uint32_t)SHIM_BD_KV[t], .mem = b.mem(),
                             .offsets = {0, 0, 0, 0, b.word() + (COL_HEAD0[c] + (t >> 1)) * head_words +
                                                         COL_UNIT0[c] * BLOCK_WORDS},
                             .sizes = {1, n_max, 1, (uint32_t)(COL_UNITS[c] * BLK), MX_ROW_WORDS},
                             .strides = {0, every, 0, MX_ROW_WORDS, 1}, .push = false});
    }
    {
      const std::string len = std::format("_{}_0", c);
      seq.lock_acquire(LEN_LOCK_NAME + len, 1);
      std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr(LEN_BUF_NAME + len, LEN_IDX_WORDS)}};
      for (int t = 0; t < 2 * COL_HEADS; ++t) // word 2 of a shim BD: the length
        ops.push_back(npu_utils::uc_write32_d{bd_word(mm2s(c, t), SHIM_BD_KV[t], 2), 0});
      seq.npu_uc_bundle(ops);
      for (int t = 0; t < 2 * COL_HEADS; ++t)
        seq.npu_push_bd(mm2s(c, t), SHIM_BD_KV[t]);
    }
  }
  auto o_ch = [](int c, int h) { return shim_channel{c, dma_dir::s2mm, h}; };
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c] || COL_UNIT0[c] != 0)
      continue;
    // 3. A column with the last cores: the cache rows at pos (k, v of head h on S2MM h), then the output.
    //    The row BDs of h 0 (address of row 0 of the column's head 0) go to the RTP of core (c, BDW_ROW), which
    //    adds the head and pos (BDW words). That core waits for the RTP before its blocks: write it first.
    const std::string core = std::format("_{}_{}", c, BDW_ROW);
    const std::string rtp = RTP_BUF_NAME + core, bdw = BDW_BUF_NAME + core;
    auto row_bds = [&](int h) { // not pushed: the BDW words patch them
      lin(o_ch(c, h), (uint32_t)SHIM_BD_ROW[h], k, COL_HEAD0[c] * head_words, MX_ROW_WORDS, false, false);
      lin(o_ch(c, h), (uint32_t)SHIM_BD_ROW[h] + 1, v, COL_HEAD0[c] * head_words, MX_ROW_WORDS, false, false);
    };
    row_bds(0);
    {
      std::vector<Move> moves; // BD word 1 (address low), then word 0 (address high) into RTP words idx, idx + 1
      for (int t = 0; t < 2; ++t) {
        const uint32_t at = seq.buffer_addr(rtp, t ? RTP_IDX_V_BD : RTP_IDX_K_BD, 2);
        moves.push_back({bd_word(o_ch(c, 0), SHIM_BD_ROW[0] + t, 1), at});
        moves.push_back({bd_word(o_ch(c, 0), SHIM_BD_ROW[0] + t, 0), at + 4});
      }
      copy_words(moves);
    }
    seq.npu_rtp_write(rtp, RTP_IDX_KV_ROWS, kv_rows);
    seq.set_lock_value(RTP_LOCK_NAME + core, 1);
    for (int h = 1; h < COL_HEADS; ++h)
      row_bds(h);
    seq.lock_acquire(BDW_LOCK_NAME + core, 1);
    {
      std::vector<Move> moves;
      for (int h = 0; h < COL_HEADS; ++h)
        for (int t = 0; t < 2; ++t)
          for (uint32_t w = 0; w < 2; ++w)
            moves.push_back({seq.buffer_addr(bdw, BDW_IDX_ROW + 2 * (2 * h + t) + w),
                             bd_word(o_ch(c, h), SHIM_BD_ROW[h] + t, w)});
      copy_words(moves);
    }
    for (int h = 0; h < COL_HEADS; ++h) {
      seq.npu_push_bd(o_ch(c, h), SHIM_BD_ROW[h]);
      seq.npu_push_bd(o_ch(c, h), SHIM_BD_ROW[h] + 1);
      lin(o_ch(c, h), SHIM_BD_OUT[h], out, (COL_HEAD0[c] + h) * Q_WORDS, Q_WORDS, true);
    }
  }
  for (int c = 0; c < COLS; ++c)
    if (COL_UNITS[c] && COL_UNIT0[c] == 0)
      for (int h = 0; h < COL_HEADS; ++h)
        seq.npu_dma_wait(o_ch(c, h));
}

/// decode as an op of an app (program attn_fused_mxint8/attn_fused_mx).
struct metadata : npu_utils::npu_metadata {
  metadata(int kv_rows, Bind pos, Bind qkv, Bind norm, Bind k, Bind v, Bind out)
      : npu_metadata("attn_fused_mxint8/attn_fused_mx", seq_gen), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm), k(k),
        v(v), out(out) {}
  int kv_rows;
  Bind pos, qkv, norm, k, v, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    decode(seq, op.kv_rows, op.pos, op.qkv, op.norm, op.k, op.v, op.out);
  }
};

} // namespace attn_fused_mx
