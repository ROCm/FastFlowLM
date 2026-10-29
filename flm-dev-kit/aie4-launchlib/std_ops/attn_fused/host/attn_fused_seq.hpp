//===- attn_fused_seq.hpp - the attn_fused app's sequence --------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One decode token at pos (read on the device), in one call
// (kernels/attn_fused_design.h):
//   1. the norm cores take pos, their qkv parts, the norms and (once core
//      (2, 1) has turned pos into BD words and the uC copied them) the rope
//      row; they write the normed q into `out` and k, v into the cache rows at pos;
//   2. once those writes are done, q (from `out`), the gate and the K / V
//      streams (lengths from core (2, 1)) go to the attention cores, which
//      leave sigmoid(gate) * attention in `out`.
// Built once for the cache size; serves every pos <= kv_rows - 64.
//
// Buffers: pos   int32 pos (cache row) at word 0, int32 rope_offset at word 1: the rope row is
//                pos + rope_offset (0 for plain text; M-RoPE text after an image) (8 words read)
//          qkv   [9216] bf16: q 16x256 | gate 16x256 | k 2x256 | v 2x256
//          norm  [q_norm 256 | k_norm 256] bf16
//          rope  [>= pos + rope_offset + 1][64] bf16 (cos | sin per rope position)
//          k, v  caches [2][kv_rows][256] bf16: rows 0..pos-1 valid, row pos written
//          out   [16][256] bf16 (gated attention; scratch for q meanwhile)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "attn_fused_design.h"
#include "bind.hpp"
#include "launch/rt/actions.hpp"

#include <format>

namespace attn_fused {

constexpr int kCols = 3;
using launch::DmaDir;
using launch::ShimChannel;

// shim BD ids: MM2S 0 / 1 and S2MM 0 own 0..15, MM2S 2 / 3 and S2MM 1 own 16..31
enum : uint32_t { kBdParam = 0, kBdQ = 1, kBdK0 = 2, kBdGate = 3, kBdV0 = 4, kBdOut0 = 5, kBdN0 = 6 /* 6..10 */,
                  kBdQOut0 = 11, kBdRow0 = 12 /* K0 V0 */ };
enum : uint32_t { kBdK1 = 16, kBdV1 = 17, kBdOut1 = 18, kBdN1 = 19 /* 19..23 */, kBdQOut1 = 24, kBdRow1 = 25 /* K1 V1 */ };

inline void decode(launch::Rt &rt, int kv_rows, Bind pos, Bind qkv, Bind norm, Bind rope, Bind k, Bind v, Bind out) {
  if (kv_rows < 128 || kv_rows % 64)
    throw std::invalid_argument(std::format("attn_fused: kv_rows {} must be a multiple of 64", kv_rows));
  const uint32_t head_words = (uint32_t)kv_rows * AF_ROW_WORDS, every = AF_UNITS * AF_BLOCK_WORDS;
  const uint32_t n_max = (uint32_t)kv_rows / (AF_UNITS * AF_BLK) + 2;
  const uint32_t bds[4] = {kBdK0, kBdV0, kBdK1, kBdV1};
  const std::string core = "2_1";
  auto mm2s = [](int c, int ch) { return ShimChannel{c, DmaDir::mm2s, ch}; };
  const ShimChannel w_ch[2] = {{2, DmaDir::s2mm, 0}, {2, DmaDir::s2mm, 1}};
  const uint32_t n_bd[2] = {kBdN0, kBdN1}, row_bd[2] = {kBdRow0, kBdRow1}, qout_bd[2] = {kBdQOut0, kBdQOut1};

  // 1. unpushed: every column's K / V streams (fixed start, length later), the
  //    rope rows and the cache rows (address later)
  for (int c = 0; c < kCols; ++c)
    for (int t = 0; t < 4; ++t) {
      const Bind &b = t & 1 ? v : k;
      const uint32_t rows = c < 2 ? 2 * AF_BLK : AF_BLK;
      rt.npu_dma_memcpy_nd({.metadata = mm2s(c, t), .bd_id = bds[t], .mem = b.mem(),
                            .offsets = {0, 0, 0, b.word() + (t >> 1) * head_words + c * 2 * AF_BLOCK_WORDS},
                            .sizes = {n_max, 1, rows, AF_ROW_WORDS}, .strides = {every, 0, AF_ROW_WORDS, 1},
                            .push = false});
    }
  for (int g = 0; g < 2; ++g) {
    rt.npu_dma_memcpy_nd({.metadata = mm2s(2, 2 * g), .bd_id = n_bd[g] + 4, .mem = rope.mem(),
                          .offsets = {0, 0, 0, rope.word()}, .sizes = {1, 1, 1, AF_N_WORDS - AF_N_ROPE},
                          .strides = {0, 0, 0, 1}, .push = false});
    for (int t = 0; t < 2; ++t) {
      const Bind &b = t ? v : k;
      rt.npu_dma_memcpy_nd({.metadata = w_ch[g], .bd_id = row_bd[g] + t, .mem = b.mem(),
                            .offsets = {0, 0, 0, b.word()}, .sizes = {1, 1, 1, AF_ROW_WORDS},
                            .strides = {0, 0, 0, 1}, .push = false});
    }
  }
  launch::actions::rtp_write_bd_address(rt, "af_rtp_" + core, AF_RTP_ROPE, mm2s(2, 0), kBdN0 + 4);
  launch::actions::rtp_write_bd_address(rt, "af_rtp_" + core, AF_RTP_K, w_ch[0], kBdRow0);
  launch::actions::rtp_write_bd_address(rt, "af_rtp_" + core, AF_RTP_V, w_ch[0], kBdRow0 + 1);
  rt.npu_rtp_write("af_rtp_" + core, AF_RTP_KV_ROWS, kv_rows);
  rt.set_lock_value("af_rtp_lock_" + core, 1);

  // 2. pos everywhere; the norm cores' q half, k, v head g and the norms; q's slot in out
  for (int c = 0; c < kCols; ++c)
    shim_linear(rt, mm2s(c, 0), kBdParam, pos, 0, AF_PARAM_WORDS);
  for (int g = 0; g < 2; ++g) {
    const ShimChannel ch = mm2s(2, 2 * g);
    shim_linear(rt, ch, n_bd[g], qkv, g * AF_Q_WORDS, AF_Q_WORDS);
    shim_linear(rt, ch, n_bd[g] + 1, qkv, 2 * AF_QALL_WORDS + g * AF_ROW_WORDS, AF_ROW_WORDS);
    shim_linear(rt, ch, n_bd[g] + 2, qkv, 2 * AF_QALL_WORDS + 2 * AF_ROW_WORDS + g * AF_ROW_WORDS, AF_ROW_WORDS);
    shim_linear(rt, ch, n_bd[g] + 3, norm, 0, 2 * AF_ROW_WORDS);
    shim_linear(rt, w_ch[g], qout_bd[g], out, g * AF_Q_WORDS, AF_Q_WORDS);
  }

  // 3. core (2, 1)'s words into the BDs; the rope rows; the cache rows, then wait for them
  rt.lock_acquire("af_bdw_lock_" + core, 1);
  const std::string bdw = "af_bdw_" + core;
  for (int g = 0; g < 2; ++g) {
    launch::actions::npu_addr_to_addr(rt, rt.buffer_addr(bdw, AF_BDW_ROPE, 2),
                                      launch::Rt::shim_bd_addr(mm2s(2, 2 * g), n_bd[g] + 4), 2);
    for (int t = 0; t < 2; ++t)
      launch::actions::npu_addr_to_addr(rt, rt.buffer_addr(bdw, AF_BDW_ROW + 2 * (2 * g + t), 2),
                                        launch::Rt::shim_bd_addr(w_ch[g], row_bd[g] + t), 2);
  }
  for (int c = 0; c < kCols; ++c) {
    std::vector<cert::Action> ops{cert::Read32{0, rt.buffer_addr(bdw, AF_BDW_LEN + c)}};
    for (int t = 0; t < 4; ++t)
      ops.push_back(cert::Write32D{launch::Rt::shim_bd_addr(mm2s(c, t), bds[t], 2), 0});
    rt.npu_uc_bundle(ops);
  }
  for (int g = 0; g < 2; ++g) {
    rt.npu_push_bd(mm2s(2, 2 * g), n_bd[g] + 4);
    rt.npu_push_bd(w_ch[g], row_bd[g]);
    rt.npu_push_bd(w_ch[g], row_bd[g] + 1, true);
  }
  for (int g = 0; g < 2; ++g)
    rt.npu_dma_wait(w_ch[g]);

  // 4. the attention: q (normed, from out), the gate, the K / V streams
  for (int c = 0; c < kCols; ++c)
    shim_linear(rt, mm2s(c, 0), kBdQ, out, 0, AF_QALL_WORDS);
  shim_linear(rt, mm2s(0, 1), kBdGate, qkv, AF_QALL_WORDS, AF_QALL_WORDS);
  shim_linear(rt, {0, DmaDir::s2mm, 0}, kBdOut0, out, 0, AF_Q_WORDS, true);
  shim_linear(rt, {0, DmaDir::s2mm, 1}, kBdOut1, out, AF_Q_WORDS, AF_Q_WORDS, true);
  for (int c = 0; c < kCols; ++c)
    for (int t = 0; t < 4; ++t)
      rt.npu_push_bd(mm2s(c, t), bds[t]);
  rt.npu_dma_wait({0, DmaDir::s2mm, 0});
  rt.npu_dma_wait({0, DmaDir::s2mm, 1});
}

} // namespace attn_fused
