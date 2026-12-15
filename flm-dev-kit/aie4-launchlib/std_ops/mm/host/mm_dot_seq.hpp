//===- mm_dot_seq.hpp - the runtime sequence of mm_dot -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// mm_dot over L rows on up to COLS * CORES cores (iron/mm_dot_design.py).
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "mm_dot_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace mm_dot {

using npu_utils::dma_dir;

struct Range {
  int first = 0, count = 0;
};

inline Range column_rows(int L, int c) {
  const int groups = (L + ROWS_PER_COL - 1) / ROWS_PER_COL;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(L, g0 * ROWS_PER_COL);
  return {first, std::min(L, (g0 + gn) * ROWS_PER_COL) - first};
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int act, Bind x, Bind w, Bind out) {
  if (L <= 0)
    throw std::invalid_argument(std::format("mm_dot: L {} out of range", L));
  if (act < ACT_NONE || act > ACT_SIGMOID)
    throw std::invalid_argument(std::format("mm_dot: act {} out of range", act));
  if (2ull * L * K > 0xffffffffull)
    throw std::invalid_argument(std::format("mm_dot: L {} is too large (32-bit BD byte offset)", L));

  constexpr uint32_t R = K;
  std_ops::BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = (uint32_t)column_rows(L, c).count;
    for (int k = 0; n && k < CORES; ++k) {
      const std::string name = std::format("{}_{}_{}", RTP_BUF_NAME, c, k);
      batch.write(seq.buffer_addr(name, RTP_IDX_ROW_COUNT), (n + ROWS_PER_COL - 1) / ROWS_PER_COL);
      batch.write(seq.buffer_addr(name, RTP_IDX_ACT), (uint32_t)act);
    }
  }
  auto emit_x_groups = [&](npu_utils::shim_channel ch, uint32_t bd_q, uint32_t bd, uint32_t off, uint32_t groups) {
    if (!groups)
      return;
    constexpr uint32_t kMaxWrap = 4095;
    if constexpr (N_SPLIT == 1) {
      while (groups > kMaxWrap) {
        batch.copy(ch, bd_q, Dtype::bf16, x, off, {kMaxWrap, 2, R / 64, 64}, {4 * R, R, 64, 1});
        off += kMaxWrap * 4 * R;
        groups -= kMaxWrap;
      }
      batch.copy(ch, bd, Dtype::bf16, x, off, {groups, 2, R / 64, 64}, {4 * R, R, 64, 1});
    } else if constexpr (N_SPLIT == 2) {
      while (groups > kMaxWrap) {
        batch.copy(ch, bd_q, Dtype::bf16, x, off, {kMaxWrap, 1, R / 64, 64}, {2 * R, 0, 64, 1});
        off += kMaxWrap * 2 * R;
        groups -= kMaxWrap;
      }
      batch.copy(ch, bd, Dtype::bf16, x, off, {groups, 1, R / 64, 64}, {2 * R, 0, 64, 1});
    } else {
      batch.linear(ch, bd, Dtype::bf16, x, off, groups * R);
    }
  };
  for (int c = 0; c < COLS; ++c) {
    const Range rows = column_rows(L, c);
    if (!rows.count)
      continue;
    const npu_utils::shim_channel x0ch{c, dma_dir::mm2s, SHIM_MM2S_X0}, x1ch{c, dma_dir::mm2s, SHIM_MM2S_X1},
        wch{c, dma_dir::mm2s, SHIM_MM2S_W}, och{c, dma_dir::s2mm, SHIM_S2MM_OUT};
    const uint32_t n = (uint32_t)rows.count, at = (uint32_t)rows.first * R, o_at = (uint32_t)rows.first * OUT_WORDS_ROW;
    const uint32_t pad = (ROWS_PER_COL - n % ROWS_PER_COL) % ROWS_PER_COL, g = (n + pad) / ROWS_PER_COL;
    if constexpr (N_SPLIT == 1) {
      batch.copy(wch, SHIM_BD_W, Dtype::bf16, w, 0, {CORES, N, K / 64, 64}, {0, K, 64, 1});
      if (pad == 0) {
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at, g);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at + 2 * R, g);
      } else if (pad == 1) {
        batch.copy(x0ch, SHIM_BD_X0_PAD, Dtype::bf16, x, at, {2, 1, R / 64, 64}, {0, 0, 64, 1});
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at + 3 * R, g - 1);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at + 1 * R, g);
      } else if (pad == 2) {
        batch.copy(x0ch, SHIM_BD_X0_PAD, Dtype::bf16, x, at, {2, 1, R / 64, 64}, {0, 0, 64, 1});
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at + 2 * R, g - 1);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at, g);
      } else { // pad == 3
        batch.copy(x0ch, SHIM_BD_X0_PAD, Dtype::bf16, x, at, {2, 1, R / 64, 64}, {0, 0, 64, 1});
        batch.copy(x1ch, SHIM_BD_X1_PAD, Dtype::bf16, x, at, {2, 1, R / 64, 64}, {0, 0, 64, 1});
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at + 1 * R, g - 1);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at + 3 * R, g - 1);
      }
    } else if constexpr (N_SPLIT == 2) {
      batch.linear(wch, SHIM_BD_W, Dtype::bf16, w, 0, (uint32_t)N * K);
      if (pad == 0) {
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at, g);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at + R, g);
      } else { // pad == 1: pair 0 gets [pad(row 0), row 1, 3, ...], pair 1 gets [row 0, 2, ...]
        batch.linear(x0ch, SHIM_BD_X0_PAD, Dtype::bf16, x, at, R);
        emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at + R, g - 1);
        emit_x_groups(x1ch, SHIM_BD_X1_Q, SHIM_BD_X1, at, g);
      }
    } else { // N_SPLIT == 4, ROWS_PER_COL == 1, pad == 0
      batch.linear(wch, SHIM_BD_W, Dtype::bf16, w, 0, (uint32_t)N * K);
      emit_x_groups(x0ch, SHIM_BD_X0_Q, SHIM_BD_X0, at, g);
    }
    if (pad)
      batch.copy(och, SHIM_BD_OUT_PAD, Dtype::word, out, o_at, {1, 1, pad, OUT_WORDS_ROW}, {0, 0, 0, 1});
    batch.linear(och, SHIM_BD_OUT, Dtype::word, out, o_at, n * OUT_WORDS_ROW, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (column_rows(L, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, int act, Bind x, Bind w, Bind out)
      : npu_metadata(std::string(PKG_NAME) + "/mm_dot", seq_gen), L(L), act(act), x(x), w(w), out(out) {
    rerun = true;
  }
  int L, act;
  Bind x, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.act, self.x, self.w, self.out);
  }
};

} // namespace mm_dot
