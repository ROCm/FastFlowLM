//===- gdn_prefill_seq.hpp - the runtime sequence of gdn_prefill -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated delta rule over L tokens on all the cores
// (iron/gdn_prefill_design.py). The numbers come from gdn_prefill_params.hpp.
// Rows go in blocks of T: Lp = T ceil(L / T) rows of qkv, ab and o are read
// or written (the kernel does not use the rows after L; their o rows are
// zeros).
//   qkv   [Lp][QKV_ROW_WORDS] words: the conv1d output (q | k | v, bf16)
//   ab    [Lp][ab_row] bf16: alpha [V_HEADS] | beta [V_HEADS] at the start of a row
//   ab_w  [V_HEADS][ABW_WORDS] words, gdn_decode::pack_ab_w() (only A and dt_bias are read)
//   S     [V_HEADS][2 units][DK k][VC v] fp32, read and written in place
//   o     [Lp][O_ROW_WORDS] words (bf16)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "gdn_prefill_params.hpp"

#include <format>
#include <stdexcept>

namespace gdn_prefill {

using npu_utils::dma_dir;

inline void sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  if (L <= 0 || L > MAX_L || ab_row < 2 * AB_ROW_WORDS || ab_row % 2)
    throw std::invalid_argument(
        std::format("gdn_prefill: L {} is not 1..{}, or ab_row {} is odd or < {}", L, MAX_L, ab_row, 2 * AB_ROW_WORDS));
  const uint32_t nblk = (L + T - 1) / T, Lp = nblk * T;
  const uint32_t ab_row_words = ab_row / 2;
  for (int c = 0; c < COLS; ++c) {
    const uint32_t nr = COL_NR[c], m0 = COL_M0[c];
    // The units CORES m0 .. CORES (m0 + nr) of the column: one run of state.
    shim_linear(seq, {c, dma_dir::mm2s, SHIM_MM2S_S}, 0, S, CORES * m0 * S_WORDS, CORES * nr * S_WORDS);
    // The pre block (a filler q|k block, a filler v block, A and dt_bias of
    // each head), then for each round m: q, k of qk head m, v of the v heads
    // HEAD_STEP m .., a|b.
    const npu_utils::shim_channel qk{c, dma_dir::mm2s, SHIM_MM2S_QK};
    shim_linear(seq, qk, 14, qkv, 0, QK_WORDS);
    shim_copy(seq, qk, 1, qkv, m0 * DK / 2, {nr, Lp, 2, DK / 2}, {DK / 2, QKV_ROW_WORDS, QKV_K_OFF, 1});
    const npu_utils::shim_channel v{c, dma_dir::mm2s, SHIM_MM2S_V};
    shim_linear(seq, v, 31, qkv, 0, V_WORDS);
    shim_copy(seq, v, 16, qkv, QKV_V_OFF + m0 * HEAD_STEP * DV / 2, {1, nr, Lp, HEAD_STEP * DV / 2},
              {0, HEAD_STEP * DV / 2, QKV_ROW_WORDS, 1});
    const npu_utils::shim_channel abc{c, dma_dir::mm2s, SHIM_MM2S_AB};
    shim_copy(seq, abc, 17, ab_w, ABW_A, {1, 1, V_HEADS, PRE_STRIDE}, {0, 0, ABW_WORDS, 1});
    shim_copy(seq, abc, 18, ab, 0, {1, nr, Lp, AB_ROW_WORDS}, {0, 0, ab_row_words, 1});
    // Pair p, for each round m: the o blocks of v head HEAD_STEP m + p
    // ([T rows][unit 0 | unit 1]), then its state slot by slot.
    for (int p = 0; p < 2; ++p) {
      const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_PAIR0 + p};
      for (uint32_t j = 0; j < nr; ++j) {
        const uint32_t bd = (p ? 19 : 2) + 2 * j, h = HEAD_STEP * (m0 + j) + p;
        shim_copy(seq, ch, bd, o, h * DV / 2, {nblk, 2, T, VC / 2}, {T * O_ROW_WORDS, VC / 2, O_ROW_WORDS, 1});
        shim_copy(seq, ch, bd + 1, S, 2 * h * S_WORDS, {1, S_SLOTS, 2, OUT_WORDS}, {0, OUT_WORDS, S_WORDS, 1},
                  j + 1 == nr);
      }
    }
  }
  for (int c = 0; c < COLS; ++c)
    for (int k = 0; k < CORES; ++k) {
      seq.npu_rtp_write(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_L, L);
      seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);
    }
  for (int c = 0; c < COLS; ++c)
    for (int p = 0; p < 2; ++p)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_PAIR0 + p});
}

/// sequence as an app's op (program gdn_prefill/gdn_prefill).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o)
      : npu_metadata("gdn_prefill/gdn_prefill", seq_gen), L(L), ab_row(ab_row), qkv(qkv), ab(ab), ab_w(ab_w), S(S),
        o(o) {}
  int L, ab_row;
  Bind qkv, ab, ab_w, S, o;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.ab_row, op.qkv, op.ab, op.ab_w, op.S, op.o);
  }
};

} // namespace gdn_prefill
