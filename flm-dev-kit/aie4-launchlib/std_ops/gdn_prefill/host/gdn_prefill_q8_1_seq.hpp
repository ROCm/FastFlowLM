//===- gdn_prefill_q8_1_seq.hpp - runtime sequence of gdn_prefill_q8_1 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Q8_1 gated delta rule over L tokens on 12 cores (iron/gdn_prefill_q8_design.py):
//   qkv   [Lp][QKV_ROW_WORDS] words (Q8_1, 32 blocks of 72 words = 2304 words per row; conv1d_q8_1 output)
//   ab    [Lp][ab_row] bf16: alpha [V_HEADS] | beta [V_HEADS]
//   ab_w  [V_HEADS][ABW_WORDS] words (gdn_decode::pack_ab_w; reads A, dt_bias, ABW_VALID)
//   S     [V_HEADS][2 units][DK k][VC v] fp32, read and written in place
//   o     [Lc][O_ROW_WORDS] words (Q8_1, 16 blocks of 72 words = 1152 words per row; Lc = ceil32(L))
//
//===----------------------------------------------------------------------===//

#pragma once

#include "gdn_prefill_q8_params.hpp"
#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace gdn_prefill_q8 {

using npu_utils::dma_dir;

inline void pass(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  const uint32_t nblk = (L + T - 1) / T, Lp = nblk * T, nchunk = (L + CHUNK - 1) / CHUNK;
  const uint32_t ab_row_words = ab_row / 2;
  for (int c = 0; c < COLS; ++c) {
    std_ops::BdBatch batch(seq);
    for (int k = 0; k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_L), (uint32_t)L);
    const uint32_t nr = COL_NR[c], m0 = COL_M0[c];
    batch.linear({c, dma_dir::mm2s, SHIM_MM2S_S}, SHIM_BD_S, Dtype::word, S, CORES * m0 * S_WORDS,
                 CORES * nr * S_WORDS);
    const npu_utils::shim_channel qk{c, dma_dir::mm2s, SHIM_MM2S_QK};
    batch.linear(qk, SHIM_BD_QK_PRE, Dtype::word, qkv, 0, QK_WORDS);
    for (uint32_t j = 0; j < nr; ++j) {
      const uint32_t m = m0 + j;
      const uint32_t qk_blk = (QK_ROUND == 2) ? m : (m / 2);
      batch.copy(qk, SHIM_BD_QK + j, Dtype::word, qkv, qk_blk * Q8_BLOCK_WORDS, {1, Lp, 2, Q8_BLOCK_WORDS},
                 {0, QKV_ROW_WORDS, QKV_K_OFF, 1});
    }
    const npu_utils::shim_channel v{c, dma_dir::mm2s, SHIM_MM2S_V};
    batch.linear(v, SHIM_BD_V_PRE, Dtype::word, qkv, 0, V_WORDS);
    batch.copy(v, SHIM_BD_V, Dtype::word, qkv, QKV_V_OFF + m0 * Q8_BLOCK_WORDS, {1, nr, Lp, Q8_BLOCK_WORDS},
               {0, Q8_BLOCK_WORDS, QKV_ROW_WORDS, 1});
    const npu_utils::shim_channel abc{c, dma_dir::mm2s, SHIM_MM2S_AB};
    batch.copy(abc, SHIM_BD_AB_PRE, Dtype::word, ab_w, ABW_A, {1, 1, V_HEADS, PRE_STRIDE}, {0, 0, ABW_WORDS, 1});
    batch.copy(abc, SHIM_BD_AB, Dtype::word, ab, 0, {1, nr, Lp, AB_ROW_WORDS}, {0, 0, ab_row_words, 1});

    const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    for (uint32_t j = 0; j < nr; ++j) {
      const uint32_t bd = SHIM_BD_OUT + 2 * j, m = m0 + j;
      batch.copy(ch, bd, Dtype::word, o, m * Q8_BLOCK_WORDS, {1, nchunk, CHUNK, Q8_BLOCK_WORDS},
                 {0, CHUNK * O_ROW_WORDS, O_ROW_WORDS, 1});
      batch.copy(ch, bd + 1, Dtype::word, S, CORES * m * S_WORDS, {S_OUT_D3, S_OUT_D2, CORES, OUT_WORDS},
                 {S_OUT_S3, S_OUT_S2, S_WORDS, 1}, j + 1 == nr);
    }
    batch.emit();
    for (int k = 0; k < CORES; ++k) seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);
  }
  for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  if (L <= 0 || ab_row < 2 * AB_ROW_WORDS || ab_row % 2)
    throw std::invalid_argument(
        std::format("gdn_prefill_q8: L {} is below 1, or ab_row {} is odd or < {}", L, ab_row, 2 * AB_ROW_WORDS));
  for (int row0 = 0; row0 < L; row0 += PASS_ROWS)
    pass(seq, std::min(PASS_ROWS, L - row0), ab_row, qkv.at((size_t)row0 * QKV_ROW_WORDS * 4),
         ab.at((size_t)row0 * ab_row * 2), ab_w, S, o.at((size_t)row0 * O_ROW_WORDS * 4));
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o)
      : npu_metadata("gdn_prefill_q8_1/gdn_prefill_q8", seq_gen), L(L), ab_row(ab_row), qkv(qkv), ab(ab), ab_w(ab_w),
        S(S), o(o) {
    rerun = true;
  }
  int L, ab_row;
  Bind qkv, ab, ab_w, S, o;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.ab_row, op.qkv, op.ab, op.ab_w, op.S, op.o);
  }
};

}  // namespace gdn_prefill_q8
