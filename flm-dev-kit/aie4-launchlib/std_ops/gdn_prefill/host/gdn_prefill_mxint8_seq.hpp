//===- gdn_prefill_mxint8_seq.hpp - the runtime sequence of gdn_prefill_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated delta rule over L tokens on all the cores
// (iron/gdn_prefill_mxint8_design.py). The numbers come from gdn_prefill_mxint8_params.hpp.
// One program (chunks of 32 tokens, the matrix products on the MMAC) serves every L >= 1; the engine calls
// gdn_prefill_mxint8::metadata for each L. The token-serial program that served L < 16 is in git history (01b1d046a^:FLM_Xclbin_AIE4/qwen3_6_moe_launch/deprecated/gdn_prefill_mxint8).
// Rows go in blocks of T: Lp = T ceil(L / T) rows of qkv, ab and o are read
// or written (the kernel does not use the rows after L; their o rows are
// zeros). L has no limit: a call of more than PASS_ROWS tokens runs in passes (sequence()).
//   qkv   [Lp][QKV_ROW_WORDS] words: the conv1d_mxint8 output (q | k | v, MXINT8: blocks of 33 B along the row)
//   ab    [Lp][ab_row] bf16: alpha [V_HEADS] | beta [V_HEADS] at the start of a row
//   ab_w  [V_HEADS][ABW_WORDS] words, gdn_decode::pack_ab_w() (only A and dt_bias are read)
//   S     [V_HEADS][2 units][DK k][VC v] fp32, read and written in place
//   o     [Lp][O_ROW_WORDS] words (bf16)
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"
#include "npu_utils/bind.hpp"
#include "gdn_prefill_mxint8_params.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace gdn_prefill_mxint8 {

using npu_utils::dma_dir;

/// One pass: the tokens [0, L) of qkv, ab and o as they are given (the caller moves the Binds to the first token of the
/// pass), on the state S in place. The launch ends when the o and state of each column are in DDR (the wait).
inline void pass(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  const uint32_t nblk = (L + T - 1) / T, Lp = nblk * T, nchunk = (L + CHUNK - 1) / CHUNK;
  const uint32_t ab_row_words = ab_row / 2;
  for (int c = 0; c < COLS; ++c) {
    ::std_ops::BdBatch batch(seq);
    for (int k = 0; k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_L), (uint32_t)L);
    const uint32_t nr = COL_NR[c], m0 = COL_M0[c];
    // The units CORES m0 .. CORES (m0 + nr) of the column: one run of state.
    batch.linear({c, dma_dir::mm2s, SHIM_MM2S_S}, SHIM_BD_S, Dtype::word, S, CORES * m0 * S_WORDS, CORES * nr * S_WORDS);
    // The pre block (a filler q|k block, a filler v block, A and dt_bias of
    // each head), then for each round m: q, k of its QK_ROUND q, k heads, v of
    // the v heads HEAD_STEP m .., a|b.
    const npu_utils::shim_channel qk{c, dma_dir::mm2s, SHIM_MM2S_QK};
    batch.linear(qk, SHIM_BD_QK_PRE, Dtype::word, qkv, 0, QK_WORDS);
    constexpr uint32_t QW = QK_ROUND * QH_BYTES / 4; // words of the q (or k) heads of a round (MXINT8)
    batch.copy(qk, SHIM_BD_QK, Dtype::word, qkv, m0 * QW, {nr, Lp, 2, QW}, {QW, QKV_ROW_WORDS, QKV_K_OFF, 1});
    const npu_utils::shim_channel v{c, dma_dir::mm2s, SHIM_MM2S_V};
    batch.linear(v, SHIM_BD_V_PRE, Dtype::word, qkv, 0, V_WORDS);
    constexpr uint32_t VW = HEAD_STEP * VH_BYTES / 4; // words of the v heads of a round (MXINT8)
    batch.copy(v, SHIM_BD_V, Dtype::word, qkv, QKV_V_OFF + m0 * VW, {1, nr, Lp, VW}, {0, VW, QKV_ROW_WORDS, 1});
    const npu_utils::shim_channel abc{c, dma_dir::mm2s, SHIM_MM2S_AB};
    batch.copy(abc, SHIM_BD_AB_PRE, Dtype::word, ab_w, ABW_A, {1, 1, V_HEADS, PRE_STRIDE}, {0, 0, ABW_WORDS, 1});
    batch.copy(abc, SHIM_BD_AB, Dtype::word, ab, 0, {1, nr, Lp, AB_ROW_WORDS}, {0, 0, ab_row_words, 1});
    // For each round m, the 4 cores in turn (slot by slot): the o chunks of the v heads HEAD_STEP m .. ([CHUNK rows]
    // [O_UNIT_WORDS MX36 words of each core], core r: columns r VC of the 2 heads), then the states (S_WORDS apart;
    // S_SLOTS slots S_SLOT_STEP apart, the overlap is written twice with the same words).
    const npu_utils::shim_channel ch{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    for (uint32_t j = 0; j < nr; ++j) {
      const uint32_t bd = SHIM_BD_OUT + 2 * j, m = m0 + j;
      batch.copy(ch, bd, Dtype::word, o, m * CORES * O_UNIT_WORDS, {nchunk, CORES, CHUNK, O_UNIT_WORDS},
                {CHUNK * O_ROW_WORDS, O_UNIT_WORDS, O_ROW_WORDS, 1});
      batch.copy(ch, bd + 1, Dtype::word, S, CORES * m * S_WORDS, {1, S_SLOTS, CORES, OUT_WORDS},
                {0, S_SLOT_STEP, S_WORDS, 1}, j + 1 == nr);
    }
    batch.emit();
    for (int k = 0; k < CORES; ++k)
      seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, k), 1);
  }
  for (int c = 0; c < COLS; ++c) seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

/// The whole call: L >= 1 tokens, no upper limit. The D2 / D1 size of the q|k, v and ab BDs is a 12-bit wrap (Lp <= 4095),
/// so a call of more than PASS_ROWS tokens is cut into passes of PASS_ROWS tokens (a multiple of CHUNK and T: no pass
/// but the last has a partial chunk). A pass is a launch: it reads the state S from DDR and writes it back, so the state
/// goes from pass to pass through DDR (4 MB of traffic a pass, about 0.5 % of a pass of PASS_ROWS tokens).
/// The rows of qkv and ab: L rounded up to T are read; the rows of o (MX36): L rounded up to CHUNK are written (README).
inline void sequence(npu_utils::npu_sequence &seq, int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o) {
  if (L <= 0 || ab_row < 2 * AB_ROW_WORDS || ab_row % 2)
    throw std::invalid_argument(
        std::format("gdn_prefill_mxint8: L {} is below 1, or ab_row {} is odd or < {}", L, ab_row, 2 * AB_ROW_WORDS));
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0 (gdn_prefill_mxint8_design.py).
  for (int row0 = 0; row0 < L; row0 += PASS_ROWS)
    pass(seq, std::min(PASS_ROWS, L - row0), ab_row, qkv.at((size_t)row0 * QKV_ROW_WORDS * 4),
         ab.at((size_t)row0 * ab_row * 2), ab_w, S, o.at((size_t)row0 * O_ROW_WORDS * 4));
}

/// sequence as an app's op (program gdn_prefill_mxint8/gdn_prefill_mxint8): the entry point for each L >= 1.
/// `rerun` is true: each launch is the same sequence (decision 19; the test chains reruns bit-exact).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, int ab_row, Bind qkv, Bind ab, Bind ab_w, Bind S, Bind o)
      : npu_metadata("gdn_prefill_mxint8/gdn_prefill_mxint8", seq_gen), L(L), ab_row(ab_row), qkv(qkv), ab(ab), ab_w(ab_w), S(S),
        o(o) {
    rerun = true;
  }
  int L, ab_row;
  Bind qkv, ab, ab_w, S, o;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.ab_row, op.qkv, op.ab, op.ab_w, op.S, op.o);
  }
};

} // namespace gdn_prefill_mxint8
