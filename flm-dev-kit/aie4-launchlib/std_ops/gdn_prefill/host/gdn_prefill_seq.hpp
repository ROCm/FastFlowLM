//===- gdn_prefill_seq.hpp - the gdn_prefill app's runtime sequence -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated delta rule over L tokens on all 12 cores
// (kernel/gdn_prefill_design.h). Rows go in blocks of 16: Lp = 16
// ceil(L / 16) rows of qkv, ab and o are read or written (rows past L are
// not used; o's are zeros).
//   qkv   [Lp][8192] bf16, conv1d's output (q 2048 | k 2048 | v 4096)
//   ab    [Lp][ab_row] bf16, x [W_alpha | W_beta]: alpha in 0..31, beta in 32..63
//         (ab_row 64, or dqmm::kRoundCols as the dqmm_ab app writes it)
//   ab_w  gdn_decode::pack_ab_w()'s records (A and dt_bias of each head are read)
//   S     [32][4][128 k][32 v] fp32 (gdn_state_at), read and written in place
//   o     [Lp][4096] bf16
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "gdn_prefill_design.h"

#include <format>
#include <string>

namespace gdn_prefill {

constexpr int kCols = 3, kRows = 4;
constexpr uint32_t kRowWords = 4096, kORowWords = 2048;
using npu_utils::dma_dir;

inline void sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  if (L <= 0 || L > 2048 || ab_row < 2 * GP_V_HEADS || ab_row % 2)
    throw std::invalid_argument(std::format("gdn_prefill: L {} is not 1..2048 or ab_row {} < 64", L, ab_row));
  const uint32_t nblk = (L + GP_T - 1) / GP_T, Lp = nblk * GP_T;
  const uint32_t nr_of[kCols] = {GP_NR_COL0, GP_NR_COL12, GP_NR_COL12}, m0_of[kCols] = {0, GP_M0_COL1, GP_M0_COL2};
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < kRows; ++r) {
      const std::string id = std::format("{}_{}", c, r);
      seq.npu_rtp_write("gp_rtp_" + id, GP_RTP_L, L);
      seq.set_lock_value("gp_rtp_lock_" + id, 1);
    }
  for (int c = 0; c < kCols; ++c) {
    const uint32_t nr = nr_of[c], m0 = m0_of[c];
    // the column's units 4 m0 .. 4 (m0 + nr): one run of state
    shim_linear(seq, {c, dma_dir::mm2s, 0}, 0, S, 4 * m0 * GP_S_WORDS, 4 * nr * GP_S_WORDS);
    // per round m: q, k of head m on every row, v of heads 2m, 2m + 1; a|b again each round
    shim_copy(seq, {c, dma_dir::mm2s, 1}, 1, qkv, m0 * GP_DK / 2, {nr, Lp, 2, GP_DK / 2}, {GP_DK / 2, kRowWords, 1024, 1});
    shim_copy(seq, {c, dma_dir::mm2s, 2}, 16, qkv, 2048 + m0 * GP_DK, {1, nr, Lp, GP_DK}, {0, GP_DK, kRowWords, 1});
    shim_copy(seq, {c, dma_dir::mm2s, 3}, 17, ab_w, GP_ABW_A, {1, 1, GP_V_HEADS, 2}, {0, 0, GP_ABW_WORDS, 1});
    shim_copy(seq, {c, dma_dir::mm2s, 3}, 18, ab, 0, {1, nr, Lp, GP_V_HEADS}, {0, 0, (uint32_t)ab_row / 2, 1});
    // pair p, per round m: head 2m + p's o blocks [16 rows][a 64 | b 64], then its state slot by slot
    for (int p = 0; p < 2; ++p) {
      const npu_utils::shim_channel ch{c, dma_dir::s2mm, p};
      for (uint32_t j = 0; j < nr; ++j) {
        const uint32_t bd = (p ? 19 : 2) + 2 * j, h = 2 * (m0 + j) + p;
        shim_copy(seq, ch, bd, o, h * GP_DK / 2, {nblk, 2, GP_T, GP_VC / 2}, {GP_T * kORowWords, GP_VC / 2, kORowWords, 1});
        shim_copy(seq, ch, bd + 1, S, 2 * h * GP_S_WORDS, {1, GP_S_SLOTS, 2, GP_OUT_WORDS},
                  {0, GP_OUT_WORDS, GP_S_WORDS, 1}, j + 1 == nr);
      }
    }
  }
  for (int c = 0; c < kCols; ++c)
    for (int p = 0; p < 2; ++p)
      seq.npu_dma_wait({c, dma_dir::s2mm, p});
}

/// sequence as an app's op (program gdn_prefill/gdn_prefill).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o)
      : npu_metadata("gdn_prefill/gdn_prefill", seq_gen), L(L), ab_row(ab_row), qkv(qkv), ab(ab), ab_w(ab_w), S(S), o(o) {}
  int L, ab_row;
  Bind qkv, ab, ab_w, S, o;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.ab_row, op.qkv, op.ab, op.ab_w, op.S, op.o);
  }
};

} // namespace gdn_prefill
