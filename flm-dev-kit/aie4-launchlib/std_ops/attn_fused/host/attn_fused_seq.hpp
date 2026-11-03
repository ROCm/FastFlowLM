//===- attn_fused_seq.hpp - the runtime sequence of attn_fused ---*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One decode token at position pos (read on the device), in one call
// (attn_fused/iron/attn_fused_design.py):
//   1. The norm cores get pos, their q, k and v parts, the norms and the rope
//      row. The rope row comes after core (NORM_COL, NORM_ROW0) has changed
//      pos into BD words and the controller has copied them. The norm cores
//      write the normed q into `out`, and k and v into the cache rows at pos.
//   2. After these writes, q (from `out`), the gate and the K / V streams go
//      to the attention cores. The length of the streams comes from core
//      (NORM_COL, NORM_ROW0). The attention cores write
//      sigmoid(gate) * attention into `out`.
// The sequence is for one cache size. It serves each pos up to kv_rows - BLK.
//
// Buffers: pos   int32 pos at word PARAM_IDX_POS, int32 rope offset at word
//                PARAM_IDX_ROPE_OFFSET (PARAM_WORDS words). The rope row is
//                pos + rope offset (0 for plain text; M-RoPE text after an image).
//          qkv   bf16: q [Q_HEADS][HEAD_DIM] | gate [Q_HEADS][HEAD_DIM] |
//                k [KV_HEADS][HEAD_DIM] | v [KV_HEADS][HEAD_DIM]
//          norm  [q_norm HEAD_DIM | k_norm HEAD_DIM] bf16
//          rope  [>= pos + rope offset + 1][ROPE_DIM] bf16 (cos | sin)
//          k, v  caches [KV_HEADS][kv_rows][HEAD_DIM] bf16, rows 0..pos-1
//                valid; the op writes row pos
//          out   [Q_HEADS][HEAD_DIM] bf16 (gated attention; the normed q before)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "attn_fused_params.hpp"
#include "npu_utils/bind.hpp"

#include <format>
#include <string>
#include <vector>

namespace attn_fused {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

inline void decode(npu_utils::npu_sequence &seq, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind k,
                   Bind v, Bind out) {
  if (kv_rows < 2 * BLK || kv_rows % BLK)
    throw std::invalid_argument(std::format("attn_fused: kv_rows {} must be a multiple of {} and at least {}",
                                            kv_rows, BLK, 2 * BLK));
  const uint32_t head_words = (uint32_t)kv_rows * ROW_WORDS, every = UNITS * BLOCK_WORDS;
  const uint32_t n_max = (uint32_t)kv_rows / (UNITS * BLK) + 2;
  const std::string core = std::format("_{}_{}", NORM_COL, NORM_ROW0);
  const std::string rtp = RTP_BUF_NAME + core, bdw = BDW_BUF_NAME + core;
  auto mm2s = [](int c, int ch) { return shim_channel{c, dma_dir::mm2s, ch}; };
  auto w_ch = [](int i) { return shim_channel{NORM_COL, dma_dir::s2mm, i}; };
  auto n_ch = [](int i) { return shim_channel{NORM_COL, dma_dir::mm2s, 2 * i}; };
  // a column with the last cores (unit 0) gets the gate and sends the output
  auto has_last = [](int c) { return COL_UNITS[c] > 0 && COL_UNIT0[c] == 0; };

  // 1. Not pushed: the K / V streams of each column (fixed start, length
  //    later), the rope rows and the cache rows (address later). Cache row
  //    BD SHIM_BD_ROW[i] + j of norm core i: k (j < NORM_HEADS), then v.
  for (int c = 0; c < COLS; ++c)
    for (int t = 0; COL_UNITS[c] && t < 2 * COL_HEADS; ++t) {
      const Bind &b = t & 1 ? v : k;
      seq.npu_dma_memcpy_nd({.metadata = mm2s(c, t), .bd_id = (uint32_t)SHIM_BD_KV[t], .mem = b.mem(),
                             .offsets = {0, 0, 0, b.word() + (COL_HEAD0[c] + (t >> 1)) * head_words +
                                                      COL_UNIT0[c] * BLOCK_WORDS},
                             .sizes = {n_max, 1, (uint32_t)(COL_UNITS[c] * BLK), ROW_WORDS},
                             .strides = {every, 0, ROW_WORDS, 1}, .push = false});
    }
  for (int i = 0; i < NORM_CORES; ++i) {
    seq.npu_dma_memcpy_nd({.metadata = n_ch(i), .bd_id = (uint32_t)SHIM_BD_N[i] + 4, .mem = rope.mem(),
                           .offsets = {0, 0, 0, rope.word()}, .sizes = {1, 1, 1, N_WORDS - N_IDX_ROPE},
                           .strides = {0, 0, 0, 1}, .push = false});
    for (int j = 0; j < 2 * NORM_HEADS; ++j) {
      const Bind &b = j < NORM_HEADS ? k : v;
      seq.npu_dma_memcpy_nd({.metadata = w_ch(i), .bd_id = (uint32_t)SHIM_BD_ROW[i] + j, .mem = b.mem(),
                             .offsets = {0, 0, 0, b.word()}, .sizes = {1, 1, 1, ROW_WORDS},
                             .strides = {0, 0, 0, 1}, .push = false});
    }
  }
  seq.rtp_write_bd_address(rtp, RTP_IDX_ROPE_BD, n_ch(0), SHIM_BD_N[0] + 4);
  seq.rtp_write_bd_address(rtp, RTP_IDX_K_BD, w_ch(0), SHIM_BD_ROW[0]);
  seq.rtp_write_bd_address(rtp, RTP_IDX_V_BD, w_ch(0), SHIM_BD_ROW[0] + NORM_HEADS);
  seq.npu_rtp_write(rtp, RTP_IDX_KV_ROWS, kv_rows);
  seq.set_lock_value(RTP_LOCK_NAME + core, 1);

  // 2. pos to each column; q, k, v of its heads and the norms to norm core
  //    i; the slot of its normed q in out.
  for (int c = 0; c < COLS; ++c)
    shim_linear(seq, mm2s(c, 0), SHIM_BD_PARAM, pos, 0, PARAM_WORDS);
  for (int i = 0; i < NORM_CORES; ++i) {
    const uint32_t bd = SHIM_BD_N[i], h0 = i * NORM_HEADS;
    shim_linear(seq, n_ch(i), bd, qkv, h0 * Q_WORDS, NORM_HEADS * Q_WORDS);
    shim_linear(seq, n_ch(i), bd + 1, qkv, 2 * QALL_WORDS + h0 * ROW_WORDS, NORM_HEADS * ROW_WORDS);
    shim_linear(seq, n_ch(i), bd + 2, qkv, 2 * QALL_WORDS + (KV_HEADS + h0) * ROW_WORDS, NORM_HEADS * ROW_WORDS);
    shim_linear(seq, n_ch(i), bd + 3, norm, 0, 2 * ROW_WORDS);
    shim_linear(seq, w_ch(i), SHIM_BD_QOUT[i], out, h0 * Q_WORDS, NORM_HEADS * Q_WORDS);
  }

  // 3. The BDW words into the BDs: the rope rows, the cache rows (then wait
  //    for them) and the K / V lengths.
  seq.lock_acquire(BDW_LOCK_NAME + core, 1);
  for (int i = 0; i < NORM_CORES; ++i) {
    seq.npu_addr_to_addr(seq.buffer_addr(bdw, BDW_IDX_ROPE, 2),
                         npu_utils::npu_sequence::shim_bd_addr(n_ch(i), SHIM_BD_N[i] + 4), 2);
    for (int j = 0; j < 2 * NORM_HEADS; ++j) { // head i NORM_HEADS + j mod NORM_HEADS, k or v
      const int h = i * NORM_HEADS + j % NORM_HEADS, t = j / NORM_HEADS;
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, BDW_IDX_ROW + 2 * (2 * h + t), 2),
                           npu_utils::npu_sequence::shim_bd_addr(w_ch(i), SHIM_BD_ROW[i] + j), 2);
    }
  }
  for (int c = 0; c < COLS; ++c) {
    if (!COL_UNITS[c])
      continue;
    std::vector<npu_utils::uc_op> ops{npu_utils::uc_read32{0, seq.buffer_addr(bdw, BDW_IDX_LEN + c)}};
    for (int t = 0; t < 2 * COL_HEADS; ++t) // word 2 of a shim BD: the length
      ops.push_back(npu_utils::uc_write32_d{npu_utils::npu_sequence::shim_bd_addr(mm2s(c, t), SHIM_BD_KV[t], 2), 0});
    seq.npu_uc_bundle(ops);
  }
  for (int i = 0; i < NORM_CORES; ++i) {
    seq.npu_push_bd(n_ch(i), SHIM_BD_N[i] + 4);
    for (int j = 0; j < 2 * NORM_HEADS; ++j)
      seq.npu_push_bd(w_ch(i), SHIM_BD_ROW[i] + j, j == 2 * NORM_HEADS - 1);
  }
  for (int i = 0; i < NORM_CORES; ++i)
    seq.npu_dma_wait(w_ch(i));

  // 4. The attention: q (normed, from out), the gate and the K / V streams.
  for (int c = 0; c < COLS; ++c)
    if (COL_UNITS[c])
      shim_linear(seq, mm2s(c, 0), SHIM_BD_Q, out, COL_HEAD0[c] * Q_WORDS, COL_Q_WORDS);
  for (int c = 0; c < COLS; ++c)
    if (has_last(c))
      shim_linear(seq, mm2s(c, 1), SHIM_BD_GATE, qkv, QALL_WORDS + COL_HEAD0[c] * Q_WORDS, COL_Q_WORDS);
  for (int c = 0; c < COLS; ++c)
    for (int h = 0; has_last(c) && h < COL_HEADS; ++h)
      shim_linear(seq, {c, dma_dir::s2mm, h}, SHIM_BD_OUT[h], out, (COL_HEAD0[c] + h) * Q_WORDS, Q_WORDS, true);
  for (int c = 0; c < COLS; ++c)
    for (int t = 0; COL_UNITS[c] && t < 2 * COL_HEADS; ++t)
      seq.npu_push_bd(mm2s(c, t), SHIM_BD_KV[t]);
  for (int c = 0; c < COLS; ++c)
    for (int h = 0; has_last(c) && h < COL_HEADS; ++h)
      seq.npu_dma_wait({c, dma_dir::s2mm, h});
}

/// decode as an op of an app (program attn_fused/attn_fused).
struct metadata : npu_utils::npu_metadata {
  metadata(int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind k, Bind v, Bind out)
      : npu_metadata("attn_fused/attn_fused", seq_gen), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm),
        rope(rope), k(k), v(v), out(out) {}
  int kv_rows;
  Bind pos, qkv, norm, rope, k, v, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    decode(seq, op.kv_rows, op.pos, op.qkv, op.norm, op.rope, op.k, op.v, op.out);
  }
};

} // namespace attn_fused
