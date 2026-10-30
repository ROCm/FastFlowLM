//===- mvm_seq.hpp - the mvm app's runtime sequence -------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[M] = W[M x K] x[K] on all 12 cores (kernel/mvm_design.h): M / 64 panels
// in rounds of 4, the rounds split over the columns as evenly as they go.
// W is [panel][K / 256 chunk][9472 B], x and y bf16.
// sequence_norm: x = rmsnorm(h + r) w made on the cores (rms Op::add, L = 1,
// bit for bit), and [x | h + r] written out as rms writes it.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mvm_design.h"

#include <format>
#include <string>
#include <tuple>
#include <vector>

namespace mvm {

constexpr int kCols = 3, kRows = 4;
using npu_utils::dma_dir;

/// One matrix of a call: y[M] = W[M x K] x.
struct Segment {
  Bind w, y;
  int M;
};

inline void check(int M, int K) {
  if (M <= 0 || M % (MV_PANEL_ROWS * kRows) || K <= 0 || K % MV_CHUNK_K || K > MV_X_MAX || MV_X_MAX % K)
    throw std::invalid_argument(std::format("mvm: M {} must be a multiple of 256, K {} a divisor of {} and of 256", M,
                                            K, MV_X_MAX));
}

/// Column c's rounds (of 4 panels) out of `total`: [first, first + count).
inline std::pair<int, int> rounds(int total, int c) {
  const int base = total / kCols, extra = total % kCols;
  return {c * base + std::min(c, extra), base + (c < extra)};
}

/// Norm mode's other inputs and its output: x = rmsnorm(h + r) w; xh = [x | h + r].
struct Norm {
  Bind r, w, xh;
};

/// Every segment against the same x, in one call: the segments' rounds are
/// one list, split over the columns; a column's run can cross segments.
/// With `norm`, x is h and the cores make x themselves (K = 2048).
inline void sequence(npu_utils::npu_sequence &seq, int K, Bind x, const std::vector<Segment> &segs, const Norm *norm = nullptr) {
  int total = 0;
  for (const Segment &s : segs) {
    check(s.M, K);
    total += s.M / (MV_PANEL_ROWS * kRows);
  }
  const uint32_t chunks = K / MV_CHUNK_K, panel_words = chunks * MV_CHUNK_WORDS;
  if (norm && K != MV_D)
    throw std::invalid_argument("mvm: norm mode takes K = 2048");
  // BD ids per channel: MM2S 0 x (nx BDs) then W, MM2S 1 from 6, MM2S 2/3 from
  // 16/22, S2MM 0 y from 11; column 0's S2MM 1 [x | h'] 27
  const uint32_t nx = norm ? 3 : K == MV_X_MAX ? 2 : 1;
  const uint32_t kWBd[kRows] = {nx, 6, 16, 22}, kYBd = 11, kXhBd = 27, kMaxSegs = 6 - nx;
  if (segs.size() > kMaxSegs)
    throw std::invalid_argument(std::format("mvm: at most {} segments in this call", kMaxSegs));
  for (int c = 0; c < kCols; ++c) {
    const auto [first, n] = rounds(total, c);
    if (!n)
      continue;
    // ahead of row 0's W, the x slot: h, r, w; or x repeated to fill it (K =
    // 4096: x, then its first third again)
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, 0};
    constexpr uint32_t third = MV_X_WORDS / 3;
    if (norm) {
      shim_linear(seq, xch, 0, x, 0, third);
      shim_linear(seq, xch, 1, norm->r, 0, third);
      shim_linear(seq, xch, 2, norm->w, 0, third);
    } else if (K == MV_X_MAX) {
      shim_linear(seq, xch, 0, x, 0, MV_X_MAX / 2);
      shim_linear(seq, xch, 1, x, 0, MV_X_WORDS - MV_X_MAX / 2);
    } else {
      shim_copy(seq, xch, 0, x, 0, {1, 1, (uint32_t)(2 * MV_X_WORDS / K), (uint32_t)K / 2}, {0, 0, 0, 1});
    }
    std::vector<std::tuple<const Segment *, int, int>> runs; // segment, its first round, rounds
    for (int at = 0, i = 0; i < (int)segs.size(); at += segs[i].M / (MV_PANEL_ROWS * kRows), ++i) {
      const int lo = std::max(first, at), hi = std::min(first + n, at + segs[i].M / (MV_PANEL_ROWS * kRows));
      if (lo < hi)
        runs.push_back({&segs[i], lo - at, hi - lo});
    }
    for (int r = 0; r < kRows; ++r)
      for (size_t i = 0; i < runs.size(); ++i) {
        const auto [sg, lf, cnt] = runs[i];
        shim_copy(seq, {c, dma_dir::mm2s, r}, kWBd[r] + (uint32_t)i, sg->w, (uint32_t)(4 * lf + r) * panel_words,
                  {1, (uint32_t)cnt, chunks, MV_CHUNK_WORDS}, {0, 4 * panel_words, MV_CHUNK_WORDS, 1});
      }
    for (size_t i = 0; i < runs.size(); ++i) {
      const auto [sg, lf, cnt] = runs[i];
      shim_linear(seq, {c, dma_dir::s2mm, MV_SHIM_Y}, kYBd + (uint32_t)i, sg->y, (uint32_t)lf * kRows * MV_Y_WORDS,
                  (uint32_t)cnt * kRows * MV_Y_WORDS, i + 1 == runs.size());
    }
  }
  if (norm) {
    shim_linear(seq, {0, dma_dir::s2mm, MV_SHIM_XH}, kXhBd, norm->xh, 0, MV_XH_WORDS, true);
    // lets mem 0 MM2S 9 send [x | h'] (plain mode leaves it in the mem tile)
    seq.lock_release("mv_mt_xh_full", 1);
  }
  // The RTP words after the transfers start, so the first W is on its way meanwhile.
  for (int c = 0; c < kCols; ++c) {
    const int n = rounds(total, c).second;
    for (int r = 0; r < kRows; ++r) {
      const std::string id = std::format("{}_{}", c, r);
      seq.npu_rtp_write("mv_rtp_" + id, 0, chunks | (norm ? MV_NORM : 0));
      seq.npu_rtp_write("mv_rtp_" + id, 1, n);
      seq.set_lock_value("mv_rtp_lock_" + id, 1);
    }
  }
  for (int c = 0; c < kCols; ++c)
    if (rounds(total, c).second)
      seq.npu_dma_wait({c, dma_dir::s2mm, MV_SHIM_Y});
  if (norm)
    seq.npu_dma_wait({0, dma_dir::s2mm, MV_SHIM_XH});
}

inline void sequence(npu_utils::npu_sequence &seq, int M, int K, Bind x, Bind w, Bind y) { sequence(seq, K, x, {{w, y, M}}); }

/// h' = h + r, x = rmsnorm(h') norm_w; xh_out = [x | h'] (rms Op::add, L = 1); then
/// the segments against x. K = 2048.
inline void sequence_norm(npu_utils::npu_sequence &seq, int K, Bind h, Bind r, Bind norm_w, Bind xh_out,
                          const std::vector<Segment> &segs) {
  const Norm norm{r, norm_w, xh_out};
  sequence(seq, K, h, segs, &norm);
}

/// sequence (every segment against x) as an app's op (program mvm/mvm).
struct metadata : npu_utils::npu_metadata {
  metadata(int K, Bind x, std::vector<Segment> segs) : npu_metadata("mvm/mvm", seq_gen), K(K), x(x), segs(std::move(segs)) {}
  int K;
  Bind x;
  std::vector<Segment> segs;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.K, op.x, op.segs);
  }
};

/// sequence_norm as an app's op (program mvm/mvm).
struct norm_metadata : npu_utils::npu_metadata {
  norm_metadata(int K, Bind h, Bind r, Bind norm_w, Bind xh_out, std::vector<Segment> segs)
      : npu_metadata("mvm/mvm", seq_gen), K(K), h(h), r(r), norm_w(norm_w), xh_out(xh_out), segs(std::move(segs)) {}
  int K;
  Bind h, r, norm_w, xh_out;
  std::vector<Segment> segs;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const norm_metadata &op = npu_utils::metadata_cast<norm_metadata>(meta);
    sequence_norm(seq, op.K, op.h, op.r, op.norm_w, op.xh_out, op.segs);
  }
};

} // namespace mvm
