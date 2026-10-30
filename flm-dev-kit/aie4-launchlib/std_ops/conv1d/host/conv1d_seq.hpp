//===- conv1d_seq.hpp - the conv1d app's runtime sequence -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = silu(conv1d([state; x])) over 8192 channels on all 12 cores
// (kernel/conv1d_design.h); the last 3 rows of [state; x] go back as the
// new state. x, y [L][8192] bf16 (q | k | v), w [4][8192] bf16 (w[3] takes
// the newest row), state [3][8192] bf16; state_in may be state_out.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "conv1d_design.h"

#include <format>
#include <string>

namespace conv1d {

constexpr int kCols = 3, kRows = 4;
constexpr uint32_t kRowWords = CV_D / 2;
using npu_utils::dma_dir;

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  if (L <= 0 || L > 4095)
    throw std::invalid_argument(std::format("conv1d: L {} is not 1..4095", L));
  const int width[kCols] = {CV_W_COL0, CV_W_COL12, CV_W_COL12};
  const int base[kCols] = {0, CV_BASE_COL1, CV_BASE_COL2};
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < kRows; ++r) {
      const std::string id = std::format("{}_{}", c, r);
      seq.npu_rtp_write("cv_rtp_" + id, CV_RTP_L, L);
      seq.set_lock_value("cv_rtp_lock_" + id, 1);
    }
  for (int c = 0; c < kCols; ++c) {
    const uint32_t W = width[c] / 2; // words
    for (int r = 0; r < kRows; ++r) {
      // BDs 0..5 / 16..21: three per MM2S channel, in its bank
      const uint32_t bd = (r < 2 ? 0 : 16) + 3 * (r % 2), off = (base[c] + r * width[c]) / 2;
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, r};
      shim_copy(seq, ch, bd, w, off, {1, 1, CV_TAPS, W}, {0, 0, kRowWords, 1});
      shim_copy(seq, ch, bd + 1, state_in, off, {1, 1, CV_STATE, W}, {0, 0, kRowWords, 1});
      shim_copy(seq, ch, bd + 2, x, off, {1, 1, (uint32_t)L, W}, {0, 0, kRowWords, 1});
    }
    // a pair's rows side by side: 2 W words of each row
    for (int p = 0; p < 2; ++p) {
      const uint32_t bd = (p ? 16 : 0) + 6, off = (base[c] + 2 * p * width[c]) / 2;
      const npu_utils::shim_channel ch{c, dma_dir::s2mm, p};
      shim_copy(seq, ch, bd, y, off, {1, 1, (uint32_t)L, 2 * W}, {0, 0, kRowWords, 1});
      shim_copy(seq, ch, bd + 1, state_out, off, {1, 1, CV_STATE, 2 * W}, {0, 0, kRowWords, 1}, true);
    }
  }
  for (int c = 0; c < kCols; ++c)
    for (int p = 0; p < 2; ++p)
      seq.npu_dma_wait({c, dma_dir::s2mm, p});
}

/// sequence as an app's op (program conv1d/conv1d).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out)
      : npu_metadata("conv1d/conv1d", seq_gen), L(L), x(x), w(w), state_in(state_in), y(y), state_out(state_out) {}
  int L;
  Bind x, w, state_in, y, state_out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.L, op.x, op.w, op.state_in, op.y, op.state_out);
  }
};

} // namespace conv1d
