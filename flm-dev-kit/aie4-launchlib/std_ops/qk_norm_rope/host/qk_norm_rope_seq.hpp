//===- qk_norm_rope_seq.hpp - the qk_norm_rope app's sequence ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// L rows of qkv at positions pos .. pos + L - 1 (kernel/qk_norm_rope_design.h).
// The sequence is built per L; pos is read on the device, so one sequence
// serves every position:
//   1. The BDs that depend on pos are written unpushed: rope rows (MM2S 1, 3)
//      and K / V cache rows (S2MM 1). Column 0's (row 0) hold the tensors'
//      base addresses as XRT patched them; the uC copies those into core
//      (0, 3)'s RTP (no host-side address arithmetic).
//   2. Every column's core 3 gets its row count, then pos as the first item
//      of its k stream. Core (0, 3) writes each column's addresses (+ pos and
//      the column's first row) and releases a lock.
//   3. The uC waits for that lock (MASK_POLL), copies the words into the BDs
//      (READ_32 / WRITE_32_D) and pushes them.
//
// Rope rows: by default rows pos + rope_offset .. of the static table, with
// rope_offset = word 1 of the pos block (signed; 0 for plain text, the M-RoPE
// shift for text after an image). With rope_per_chunk the rope Bind is
// instead a table of this call's own L rows (host-filled, e.g. M-RoPE rows
// mixing t / h / w frequencies), read at fixed addresses.
//
// Buffers: pos   int32 pos (cache row) at word 0, int32 rope_offset at word 1 (QR_PARAM_WORDS words read)
//          qkv   [L][9216] bf16 (q | gate | k | v)
//          norm  [q_norm 256 | k_norm 256] bf16, as q4nx stores them
//          rope  [>= pos + rope_offset + L][64] bf16: row p = cos(p f_j) j < 32 | sin(p f_j);
//                with rope_per_chunk: [L][64], row t for the call's row t
//          q     [L][16][256] bf16 out
//          k, v  caches [2][kv_rows][256] bf16: rows pos .. pos + L - 1 written
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "qk_norm_rope_design.h"

#include <format>
#include <string>

namespace qk_norm_rope {

constexpr int kCols = 3;
using npu_utils::dma_dir;
using npu_utils::shim_channel;

// shim BD ids: MM2S 0 / 1 and S2MM 0 own 0..15, MM2S 2 / 3 and S2MM 1 own 16..31
enum : uint32_t { kBdQ = 0, kBdQNorm = 1, kBdRopeQ = 2, kBdQOut = 3 };
enum : uint32_t { kBdParam = 16, kBdKv = 17 /* k0 k1 v0 v1 */, kBdKNorm = 21, kBdRopeK = 22, kBdOut = 23 /* K0 K1 V0 V1 */ };

inline void sequence(npu_utils::npu_sequence &seq, int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k,
                     Bind v, bool rope_per_chunk = false) {
  if (L < 1 || L > 4095 || kv_rows < L)
    throw std::invalid_argument(std::format("qk_norm_rope: L {} must be 1..4095, kv_rows {} at least L", L, kv_rows));
  const std::string core0 = "0_3";
  const uint32_t row_words = QR_ROW / 2, head_words = (uint32_t)kv_rows * QR_H_WORDS;
  auto rope_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, QR_SH_QAUX}; };
  auto ropek_ch = [](int c) { return shim_channel{c, dma_dir::mm2s, QR_SH_KAUX}; };
  auto out_ch = [](int c) { return shim_channel{c, dma_dir::s2mm, QR_SH_KOUT}; };

  // 1. the pos-dependent BDs, unpushed; column c's start at its first row (a
  //    per-chunk rope table: its own rows, nothing to patch)
  for (int c = 0; c < kCols; ++c) {
    const uint32_t n = qr_rows(L, c), rope_at = rope.word() + (rope_per_chunk ? qr_row0(L, c) * QR_ROPE_WORDS : 0);
    if (!n)
      continue;
    seq.npu_dma_memcpy_nd({.metadata = rope_ch(c), .bd_id = kBdRopeQ, .mem = rope.mem(), .offsets = {0, 0, 0, rope_at},
                          .sizes = {1, 1, 1, n * QR_ROPE_WORDS}, .strides = {0, 0, 0, 1}, .push = false});
    seq.npu_dma_memcpy_nd({.metadata = ropek_ch(c), .bd_id = kBdRopeK, .mem = rope.mem(), .offsets = {0, 0, 0, rope_at},
                          .sizes = {1, 1, 1, n * QR_ROPE_WORDS}, .strides = {0, 0, 0, 1}, .push = false});
    for (int i = 0; i < 4; ++i) {
      const Bind &t = i < 2 ? k : v;
      seq.npu_dma_memcpy_nd({.metadata = out_ch(c), .bd_id = kBdOut + i, .mem = t.mem(),
                            .offsets = {0, 0, 0, t.word() + (i & 1) * head_words}, .sizes = {1, 1, 1, n * QR_H_WORDS},
                            .strides = {0, 0, 0, 1}, .issue_token = false, .push = false});
    }
  }
  seq.rtp_write_bd_address("qr_rtp_" + core0, QR_RTP_ROPE, rope_ch(0), kBdRopeQ);
  seq.rtp_write_bd_address("qr_rtp_" + core0, QR_RTP_K, out_ch(0), kBdOut);
  seq.rtp_write_bd_address("qr_rtp_" + core0, QR_RTP_V, out_ch(0), kBdOut + 2);

  // 2. row counts, then the static transfers
  for (int c = 0; c < kCols; ++c) {
    const std::string id = std::format("{}_3", c);
    seq.npu_rtp_write("qr_rtp_" + id, QR_RTP_ROWS, qr_rows(L, c));
    seq.npu_rtp_write("qr_rtp_" + id, QR_RTP_L, L);
    seq.npu_rtp_write("qr_rtp_" + id, QR_RTP_KV_ROWS, kv_rows);
    seq.set_lock_value("qr_rtp_lock_" + id, 1);
  }
  for (int c = 0; c < kCols; ++c) {
    const uint32_t n = qr_rows(L, c), r0 = qr_row0(L, c);
    if (!n)
      continue;
    const shim_channel kin{c, dma_dir::mm2s, QR_SH_K};
    shim_linear(seq, kin, kBdParam, pos, 0, QR_PARAM_WORDS);
    // k0, k1, v0, v1: n rows of one head
    for (int i = 0; i < 4; ++i)
      shim_copy(seq, kin, kBdKv + i, qkv, r0 * row_words + (i < 2 ? QR_K_OFF : QR_V_OFF) / 2 + (i & 1) * QR_H_WORDS,
                {1, 1, n, QR_H_WORDS}, {0, 0, row_words, 1});
    shim_linear(seq, ropek_ch(c), kBdKNorm, norm, QR_H_WORDS, QR_H_WORDS);
    shim_copy(seq, {c, dma_dir::mm2s, QR_SH_Q}, kBdQ, qkv, r0 * row_words, {1, 1, n, QR_Q_WORDS}, {0, 0, row_words, 1});
    shim_linear(seq, rope_ch(c), kBdQNorm, norm, 0, QR_H_WORDS);
    shim_linear(seq, {c, dma_dir::s2mm, QR_SH_QOUT}, kBdQOut, q, r0 * QR_Q_WORDS, n * QR_Q_WORDS, true);
  }

  // 3. core (0, 3)'s addresses into the BDs, then push them
  seq.lock_acquire("qr_bdw_lock_" + core0, 1);
  const std::string bdw = "qr_bdw_" + core0;
  for (int c = 0; c < kCols; ++c) {
    if (!qr_rows(L, c))
      continue;
    const uint32_t at = c * QR_BDW_COL;
    if (!rope_per_chunk) {
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at, 2), npu_utils::npu_sequence::shim_bd_addr(rope_ch(c), kBdRopeQ), 2);
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at, 2), npu_utils::npu_sequence::shim_bd_addr(ropek_ch(c), kBdRopeK), 2);
    }
    for (uint32_t i = 0; i < 4; ++i)
      seq.npu_addr_to_addr(seq.buffer_addr(bdw, at + 2 + 2 * i, 2),
                                        npu_utils::npu_sequence::shim_bd_addr(out_ch(c), kBdOut + i), 2);
    seq.npu_push_bd(rope_ch(c), kBdRopeQ);
    seq.npu_push_bd(ropek_ch(c), kBdRopeK); // once for k0, once for k1
    seq.npu_push_bd(ropek_ch(c), kBdRopeK);
    for (uint32_t i = 0; i < 4; ++i)
      seq.npu_push_bd(out_ch(c), kBdOut + i, i == 3);
  }
  for (int c = 0; c < kCols; ++c)
    if (qr_rows(L, c)) {
      seq.npu_dma_wait({c, dma_dir::s2mm, QR_SH_QOUT});
      seq.npu_dma_wait(out_ch(c));
    }
}

/// sequence as an app's op (program qk_norm_rope/qk_norm_rope).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind q, Bind k, Bind v,
           bool rope_per_chunk = false)
      : npu_metadata("qk_norm_rope/qk_norm_rope", seq_gen), L(L), kv_rows(kv_rows), pos(pos), qkv(qkv), norm(norm), rope(rope),
        q(q), k(k), v(v), rope_per_chunk(rope_per_chunk) {}
  int L, kv_rows;
  Bind pos, qkv, norm, rope, q, k, v;
  bool rope_per_chunk;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.kv_rows, op.pos, op.qkv, op.norm, op.rope, op.q, op.k, op.v, op.rope_per_chunk);
  }
};

} // namespace qk_norm_rope
