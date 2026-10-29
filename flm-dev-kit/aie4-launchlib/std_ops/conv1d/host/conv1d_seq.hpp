//===- conv1d_seq.hpp - the conv1d app's runtime sequence -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y = silu(conv1d([state; x])) over 8192 channels on all 12 cores
// (kernels/conv1d_design.h); the last 3 rows of [state; x] go back as the
// new state. x, y [L][8192] bf16 (q | k | v), w [4][8192] bf16 (w[3] takes
// the newest row), state [3][8192] bf16; state_in may be state_out.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "bind.hpp"
#include "conv1d_design.h"

#include <format>
#include <string>

namespace conv1d {

constexpr int kCols = 3, kRows = 4;
constexpr uint32_t kRowWords = CV_D / 2;
using launch::DmaDir;

inline void sequence(launch::Rt &rt, int L, Bind x, Bind w, Bind state_in, Bind y, Bind state_out) {
  if (L <= 0 || L > 4095)
    throw std::invalid_argument(std::format("conv1d: L {} is not 1..4095", L));
  const int width[kCols] = {CV_W_COL0, CV_W_COL12, CV_W_COL12};
  const int base[kCols] = {0, CV_BASE_COL1, CV_BASE_COL2};
  for (int c = 0; c < kCols; ++c)
    for (int r = 0; r < kRows; ++r) {
      const std::string id = std::format("{}_{}", c, r);
      rt.npu_rtp_write("cv_rtp_" + id, CV_RTP_L, L);
      rt.set_lock_value("cv_rtp_lock_" + id, 1);
    }
  for (int c = 0; c < kCols; ++c) {
    const uint32_t W = width[c] / 2; // words
    for (int r = 0; r < kRows; ++r) {
      // BDs 0..5 / 16..21: three per MM2S channel, in its bank
      const uint32_t bd = (r < 2 ? 0 : 16) + 3 * (r % 2), off = (base[c] + r * width[c]) / 2;
      const launch::ShimChannel ch{c, DmaDir::mm2s, r};
      shim_copy(rt, ch, bd, w, off, {1, 1, CV_TAPS, W}, {0, 0, kRowWords, 1});
      shim_copy(rt, ch, bd + 1, state_in, off, {1, 1, CV_STATE, W}, {0, 0, kRowWords, 1});
      shim_copy(rt, ch, bd + 2, x, off, {1, 1, (uint32_t)L, W}, {0, 0, kRowWords, 1});
    }
    // a pair's rows side by side: 2 W words of each row
    for (int p = 0; p < 2; ++p) {
      const uint32_t bd = (p ? 16 : 0) + 6, off = (base[c] + 2 * p * width[c]) / 2;
      const launch::ShimChannel ch{c, DmaDir::s2mm, p};
      shim_copy(rt, ch, bd, y, off, {1, 1, (uint32_t)L, 2 * W}, {0, 0, kRowWords, 1});
      shim_copy(rt, ch, bd + 1, state_out, off, {1, 1, CV_STATE, 2 * W}, {0, 0, kRowWords, 1}, true);
    }
  }
  for (int c = 0; c < kCols; ++c)
    for (int p = 0; p < 2; ++p)
      rt.npu_dma_wait({c, DmaDir::s2mm, p});
}

} // namespace conv1d
