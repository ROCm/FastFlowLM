//===- mvm_seq.hpp - the runtime sequence of mvm ----------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// y[M] = W[M x K] x[K] on all the cores (mvm/iron/mvm_design.py): M /
// PANEL_ROWS panels in rounds of ROWS. The rounds go to the columns as evenly
// as possible. W is [panel][K / CHUNK_K chunk][CHUNK_WORDS int32]; x and y
// are bf16.
// sequence_norm: the cores make x = rmsnorm(h + r) w (rms_add, L = 1, bit for
// bit), and write [x | h + r] as rms_add writes it.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mvm_params.hpp"

#include <algorithm>
#include <format>
#include <string>
#include <tuple>
#include <vector>

namespace mvm {

using npu_utils::dma_dir;

inline constexpr int ROUND_ROWS = PANEL_ROWS * ROWS; // rows of y in a round

/// One matrix of a call: y[M] = W[M x K] x.
struct Segment {
  Bind w, y;
  int M;
};

inline void check(int M, int K) {
  if (M <= 0 || M % ROUND_ROWS || K <= 0 || K % CHUNK_K || K > K_MAX || K_MAX % K)
    throw std::invalid_argument(std::format("mvm: M {} must be a multiple of {}, K {} a divisor of {} and a multiple of {}",
                                            M, ROUND_ROWS, K, K_MAX, CHUNK_K));
}

/// The rounds of column c out of `total`: [first, first + count).
inline std::pair<int, int> rounds(int total, int c) {
  const int base = total / COLS, extra = total - base * COLS;
  return {c * base + std::min(c, extra), base + (c < extra)};
}

/// The other inputs and the output of norm mode: x = rmsnorm(h + r) w; xh = [x | h + r].
struct Norm {
  Bind r, w, xh;
};

/// All segments against the same x, in one call. The rounds of the segments
/// are one list, which goes to the columns; the run of a column can cross
/// segments. With `norm`, x is h and the cores make x (K = D).
inline void sequence(npu_utils::npu_sequence &seq, int K, Bind x, const std::vector<Segment> &segs,
                     const Norm *norm = nullptr) {
  int total = 0;
  for (const Segment &s : segs) {
    check(s.M, K);
    total += s.M / ROUND_ROWS;
  }
  const uint32_t chunks = K / CHUNK_K, panel_words = chunks * CHUNK_WORDS;
  if (norm && K != D)
    throw std::invalid_argument(std::format("mvm: norm mode takes K = {}", D));
  // Shim BDs: MM2S 0 has the x BDs (nx), then W; MM2S r > 0 has W from
  // SHIM_BD_W[r]; S2MM SHIM_Y has y from SHIM_BD_Y.
  const uint32_t nx = norm ? 3 : K == K_MAX ? 2 : 1;
  const uint32_t max_segs = std::min<uint32_t>(SHIM_BD_W[1] - nx, MAX_SEGS);
  if (segs.size() > max_segs)
    throw std::invalid_argument(std::format("mvm: at most {} segments in this call", max_segs));
  for (int c = 0; c < COLS; ++c) {
    const auto [first, n] = rounds(total, c);
    if (!n)
      continue;
    // Before the W of row 0, the x slot: h, r, w; or x again and again to
    // fill it (K = K_MAX: x, then the start of x again).
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, 0};
    constexpr uint32_t third = X_WORDS / 3;
    if (norm) {
      shim_linear(seq, xch, 0, x, 0, third);
      shim_linear(seq, xch, 1, norm->r, 0, third);
      shim_linear(seq, xch, 2, norm->w, 0, third);
    } else if (K == K_MAX) {
      shim_linear(seq, xch, 0, x, 0, K_MAX / 2);
      shim_linear(seq, xch, 1, x, 0, X_WORDS - K_MAX / 2);
    } else {
      shim_copy(seq, xch, 0, x, 0, {1, 1, (uint32_t)(2 * X_WORDS / K), (uint32_t)K / 2}, {0, 0, 0, 1});
    }
    std::vector<std::tuple<const Segment *, int, int>> runs; // segment, its first round, rounds
    for (int at = 0, i = 0; i < (int)segs.size(); at += segs[i].M / ROUND_ROWS, ++i) {
      const int lo = std::max(first, at), hi = std::min(first + n, at + segs[i].M / ROUND_ROWS);
      if (lo < hi)
        runs.push_back({&segs[i], lo - at, hi - lo});
    }
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t bd0 = r == 0 ? nx : SHIM_BD_W[r];
      for (size_t i = 0; i < runs.size(); ++i) {
        const auto [sg, lf, cnt] = runs[i];
        shim_copy(seq, {c, dma_dir::mm2s, r}, bd0 + (uint32_t)i, sg->w, (uint32_t)(ROWS * lf + r) * panel_words,
                  {1, (uint32_t)cnt, chunks, CHUNK_WORDS}, {0, ROWS * panel_words, CHUNK_WORDS, 1});
      }
    }
    for (size_t i = 0; i < runs.size(); ++i) {
      const auto [sg, lf, cnt] = runs[i];
      shim_linear(seq, {c, dma_dir::s2mm, SHIM_Y}, SHIM_BD_Y + (uint32_t)i, sg->y, (uint32_t)lf * ROWS * Y_WORDS,
                  (uint32_t)cnt * ROWS * Y_WORDS, i + 1 == runs.size());
    }
  }
  if (norm) {
    shim_linear(seq, {0, dma_dir::s2mm, SHIM_XH}, SHIM_BD_XH, norm->xh, 0, XH_WORDS, true);
    // Lets mem 0 send [x | h'] (plain mode keeps it in the mem tile).
    seq.lock_release(MT_XH_FULL_NAME, 1);
  }
  // The RTP words go after the transfers start: the first W moves meanwhile.
  for (int c = 0; c < COLS; ++c) {
    const int n = rounds(total, c).second;
    for (int r = 0; r < ROWS; ++r) {
      const std::string buf = std::format("{}_{}_{}", RTP_BUF_NAME, c, r);
      seq.npu_rtp_write(buf, RTP_IDX_CHUNKS, chunks);
      seq.npu_rtp_write(buf, RTP_IDX_PANELS, n);
      seq.npu_rtp_write(buf, RTP_IDX_NORM, norm ? 1 : 0);
      seq.set_lock_value(std::format("{}_{}_{}", RTP_LOCK_NAME, c, r), 1);
    }
  }
  for (int c = 0; c < COLS; ++c)
    if (rounds(total, c).second)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_Y});
  if (norm)
    seq.npu_dma_wait({0, dma_dir::s2mm, SHIM_XH});
}

inline void sequence(npu_utils::npu_sequence &seq, int M, int K, Bind x, Bind w, Bind y) {
  sequence(seq, K, x, {{w, y, M}});
}

/// h' = h + r, x = rmsnorm(h') norm_w; xh_out = [x | h'] (rms_add, L = 1);
/// then the segments against x. K = D.
inline void sequence_norm(npu_utils::npu_sequence &seq, int K, Bind h, Bind r, Bind norm_w, Bind xh_out,
                          const std::vector<Segment> &segs) {
  const Norm norm{r, norm_w, xh_out};
  sequence(seq, K, h, segs, &norm);
}

/// sequence (all segments against x) as an op of an app (program mvm/mvm).
struct metadata : npu_utils::npu_metadata {
  metadata(int K, Bind x, std::vector<Segment> segs)
      : npu_metadata("mvm/mvm", seq_gen), K(K), x(x), segs(std::move(segs)) {}
  int K;
  Bind x;
  std::vector<Segment> segs;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, op.K, op.x, op.segs);
  }
};

/// sequence_norm as an op of an app (program mvm/mvm).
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
