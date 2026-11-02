//===- qk_norm_rope_seq.hpp - the sequence of the qk_norm_rope app -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows of qkv at the positions pos .. pos + L - 1
// (iron/qk_norm_rope_design.py has the design). The host makes the sequence
// for each L. pos is in device memory, thus one sequence is correct for all
// positions:
//   1. The sequence writes the BDs that depend on pos, but does not push
//      them: the rope rows (SHIM_MM2S_Q_AUX, SHIM_MM2S_K_AUX) and the K / V
//      cache rows (SHIM_S2MM_KV). The BDs of column 0 (row 0) have the base
//      addresses of the tensors (XRT patches them). The controller copies
//      these BD words into the RTP buffer of core (0, K_CORE).
//   2. The k core of each column gets its row count, then pos (the first
//      item of its k stream). Core (0, K_CORE) writes the addresses of each
//      column (base + pos and the first row of the column) and releases the
//      BDW lock.
//   3. The controller waits for the BDW lock, copies the words into the BDs
//      and pushes them.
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

namespace qk_norm_rope {

using npu_utils::dma_dir;
using npu_utils::shim_channel;

/// The rows of column c, and its first row: the L rows split in COLS.
inline uint32_t col_rows(int L, int c) { return (uint32_t)(L / COLS + (c < L % COLS)); }
inline uint32_t col_row0(int L, int c) { return (uint32_t)(c * (L / COLS) + std::min(c, L % COLS)); }

// Shim BD ids. BDs 0..15 report on Control32 channel 0, BDs 16..31 on
// channel 1: MM2S 0, 1 and S2MM 0 use bank 0, MM2S 2, 3 and S2MM 1 bank 1.
inline constexpr uint32_t BD_BANK = 16;
inline constexpr uint32_t BD_Q = 0, BD_Q_NORM = 1, BD_ROPE_Q = 2, BD_Q_OUT = 3;
inline constexpr uint32_t BD_PARAM = BD_BANK, BD_KV = BD_PARAM + 1; // k heads, then v heads
inline constexpr uint32_t BD_K_NORM = BD_KV + 2 * KV_HEADS, BD_ROPE_K = BD_K_NORM + 1;
inline constexpr uint32_t BD_OUT = BD_ROPE_K + 1; // K heads, then V heads
static_assert(BD_OUT + 2 * KV_HEADS <= 2 * BD_BANK);

inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope,
                     Bind q, Bind k, Bind v, bool rope_per_chunk = false) {
  if (L < 1 || L > MAX_ROWS || kv_rows < L)
    throw std::invalid_argument(
        std::format("qk_norm_rope: L {} is not 1..{}, or kv_rows {} is less than L", L, MAX_ROWS, kv_rows));
  const std::string core0 = std::format("_0_{}", K_CORE);
  const std::string rtp0 = RTP_BUF_NAME + core0, bdw = BDW_BUF_NAME + core0;
  auto rope_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_Q_AUX}; };
  auto ropek_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, SHIM_MM2S_K_AUX}; };
  auto out_ch = [](int c) { return shim_channel{c, dma_dir::s2mm, SHIM_S2MM_KV}; };
  const uint32_t head_rows = (uint32_t)kv_rows * HEAD_DIM; // bf16 of a head of the cache

  // 1. The BDs that depend on pos, not pushed. The BDs of column c start at
  //    its first row (a rope table of the call: its own rows, no patch).
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = col_rows(L, c);
    if (!n)
      continue;
    const uint32_t rope_at = element_at(rope, Dtype::bf16) + (rope_per_chunk ? col_row0(L, c) * ROPE_DIM : 0);
    for (const auto &[ch, bd] : {std::pair{rope_ch(c), BD_ROPE_Q}, std::pair{ropek_ch(c), BD_ROPE_K}})
      seq.npu_dma_memcpy_nd({.metadata = ch, .bd_id = bd, .mem = npu_utils::buffer_arg{rope.arg, Dtype::bf16.bytes},
                             .offsets = {0, 0, 0, rope_at}, .sizes = {1, 1, 1, n * ROPE_DIM},
                             .strides = {0, 0, 0, 1}, .push = false});
    for (int i = 0; i < 2 * KV_HEADS; ++i) {
      const Bind &t = i < KV_HEADS ? k : v;
      seq.npu_dma_memcpy_nd({.metadata = out_ch(c), .bd_id = BD_OUT + i,
                             .mem = npu_utils::buffer_arg{t.arg, Dtype::bf16.bytes},
                             .offsets = {0, 0, 0, element_at(t, Dtype::bf16) + (uint32_t)(i % KV_HEADS) * head_rows},
                             .sizes = {1, 1, 1, n * HEAD_DIM}, .strides = {0, 0, 0, 1}, .issue_token = false,
                             .push = false});
    }
  }
  seq.rtp_write_bd_address(rtp0, RTP_IDX_ROPE_BD, rope_ch(0), BD_ROPE_Q);
  seq.rtp_write_bd_address(rtp0, RTP_IDX_K_BD, out_ch(0), BD_OUT);
  seq.rtp_write_bd_address(rtp0, RTP_IDX_V_BD, out_ch(0), BD_OUT + KV_HEADS);

  // 2. The static transfers, then the RTPs: the DDR latency overlaps the RTP writes.
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = col_rows(L, c), r0 = col_row0(L, c);
    if (!n)
      continue;
    const shim_channel kin{c, dma_dir::mm2s, SHIM_MM2S_K};
    shim_linear(seq, kin, BD_PARAM, Dtype::i32, pos, 0, PARAM_LEN);
    // The k heads, then the v heads: n rows of one head each
    for (int i = 0; i < 2 * KV_HEADS; ++i)
      shim_copy(seq, kin, BD_KV + i, Dtype::bf16, qkv,
                r0 * ROW + (i < KV_HEADS ? K_AT : V_AT) + (i % KV_HEADS) * HEAD_DIM, {1, 1, n, HEAD_DIM},
                {0, 0, ROW, 1});
    shim_linear(seq, ropek_ch(c), BD_K_NORM, Dtype::bf16, norm, HEAD_DIM, HEAD_DIM);
    shim_copy(seq, {c, dma_dir::mm2s, SHIM_MM2S_Q}, BD_Q, Dtype::bf16, qkv, r0 * ROW, {1, 1, n, Q_LEN},
              {0, 0, ROW, 1});
    shim_linear(seq, rope_ch(c), BD_Q_NORM, Dtype::bf16, norm, 0, HEAD_DIM);
    shim_linear(seq, {c, dma_dir::s2mm, SHIM_S2MM_Q}, BD_Q_OUT, Dtype::bf16, q, r0 * Q_LEN, n * Q_LEN, true);
  }
  for (int c = 0; c < COLS; ++c) {
    const std::string tag = std::format("_{}_{}", c, K_CORE);
    seq.npu_rtp_write(RTP_BUF_NAME + tag, RTP_IDX_ROW_COUNT, col_rows(L, c));
    if (c == 0) {
      seq.npu_rtp_write(RTP_BUF_NAME + tag, RTP_IDX_KV_ROWS, kv_rows);
      for (int cc = 0; cc < COLS; ++cc)
        seq.npu_rtp_write(RTP_BUF_NAME + tag, RTP_IDX_ROW0 + cc, col_row0(L, cc));
    }
    seq.set_lock_value(RTP_LOCK_NAME + tag, 1);
  }

  // 3. The addresses of core (0, K_CORE) into the BDs, then push them.
  seq.lock_acquire(BDW_LOCK_NAME + core0, 1);
  for (int c = 0; c < COLS; ++c) {
    if (!col_rows(L, c))
      continue;
    const uint32_t at = c * BDW_COL_LEN;
    if (!rope_per_chunk) {
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at + BDW_IDX_ROPE, 2),
                           npu_utils::npu_sequence::shim_bd_addr(rope_ch(c), BD_ROPE_Q), 2);
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at + BDW_IDX_ROPE, 2),
                           npu_utils::npu_sequence::shim_bd_addr(ropek_ch(c), BD_ROPE_K), 2);
    }
    for (uint32_t i = 0; i < 2 * KV_HEADS; ++i)
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at + BDW_IDX_OUT + 2 * i, 2),
                           npu_utils::npu_sequence::shim_bd_addr(out_ch(c), BD_OUT + i), 2);
    seq.npu_push_bd(rope_ch(c), BD_ROPE_Q);
    for (int h = 0; h < KV_HEADS; ++h) // one time for each k head
      seq.npu_push_bd(ropek_ch(c), BD_ROPE_K);
    for (uint32_t i = 0; i < 2 * KV_HEADS; ++i)
      seq.npu_push_bd(out_ch(c), BD_OUT + i, i == 2 * KV_HEADS - 1);
  }
  for (int c = 0; c < COLS; ++c)
    if (col_rows(L, c)) {
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Q});
      seq.npu_dma_wait(out_ch(c));
    }
}

/// sequence as an op of an app (program qk_norm_rope/qk_norm_rope).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k, Bind v,
           bool rope_per_chunk = false)
      : npu_metadata("qk_norm_rope/qk_norm_rope", seq_gen), L(L), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm),
        rope(rope), q(q), k(k), v(v), rope_per_chunk(rope_per_chunk) {}
  int L, kv_rows;
  Bind pos, qkv, norm, rope, q, k, v;
  bool rope_per_chunk;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.kv_rows, self.pos, self.qkv, self.norm, self.rope, self.q, self.k, self.v,
             self.rope_per_chunk);
  }
};

} // namespace qk_norm_rope
