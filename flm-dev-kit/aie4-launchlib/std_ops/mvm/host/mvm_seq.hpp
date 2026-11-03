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
// bit), and write [x | h + r] as rms_add writes it. With glu (program
// mvm_glu), a panel of W is [32 gate | 32 up] rows and y gets M / 2 values
// h = silu(gate) up.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "mvm_glu_params.hpp"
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
  if (M <= 0 || M % ROUND_ROWS || K <= 0 || K % CHUNK_K || K > K_MAX)
    throw std::invalid_argument(std::format("mvm: M {} must be a multiple of {}, K {} a multiple of {} and at most {}",
                                            M, ROUND_ROWS, K, CHUNK_K, K_MAX));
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
/// segments. With `norm`, x is h and the cores make x (K = D). `glu`: the
/// program is mvm_glu, and the y of a segment has M / 2 values.
inline void sequence(npu_utils::npu_sequence &seq, int K, Bind x, const std::vector<Segment> &segs,
                     const Norm *norm = nullptr, bool glu = false) {
  int total = 0;
  for (const Segment &s : segs) {
    check(s.M, K);
    total += s.M / ROUND_ROWS;
  }
  const uint32_t chunks = K / CHUNK_K, panel_words = chunks * CHUNK_WORDS;
  if (norm && K != D)
    throw std::invalid_argument(std::format("mvm: norm mode takes K = {}", D));
  const uint32_t y_words = glu ? mvm_glu::Y_WORDS : Y_WORDS;
  // The x slot is filled whole: norm mode h, r, w, then the first norm_rest
  // words of h; else x `reps` times (one BD), then its first `rest` words.
  const uint32_t third = D / 2, norm_rest = X_WORDS - 3 * third;
  const uint32_t reps = X_WORDS / (K / 2), rest = X_WORDS % (K / 2);
  // Shim BDs: MM2S 0 has the x BDs (nx), then W; MM2S r > 0 has W from
  // SHIM_BD_W[r]; S2MM SHIM_Y has y from SHIM_BD_Y.
  const uint32_t nx = norm ? 3 + (norm_rest > 0) : 1 + (rest > 0);
  const uint32_t max_segs = std::min<uint32_t>(SHIM_BD_W[1] - nx, MAX_SEGS);
  if (segs.size() > max_segs)
    throw std::invalid_argument(std::format("mvm: at most {} segments in this call", max_segs));
  for (int c = 0; c < COLS; ++c) {
    const auto [first, n] = rounds(total, c);
    if (!n)
      continue;
    // Before the W of row 0, the x slot
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, 0};
    if (norm) {
      shim_linear(seq, xch, 0, x, 0, third);
      shim_linear(seq, xch, 1, norm->r, 0, third);
      shim_linear(seq, xch, 2, norm->w, 0, third);
      if (norm_rest)
        shim_linear(seq, xch, 3, x, 0, norm_rest);
    } else {
      shim_copy(seq, xch, 0, x, 0, {1, 1, reps, (uint32_t)K / 2}, {0, 0, 0, 1});
      if (rest)
        shim_linear(seq, xch, 1, x, 0, rest);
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
      shim_linear(seq, {c, dma_dir::s2mm, SHIM_Y}, SHIM_BD_Y + (uint32_t)i, sg->y, (uint32_t)lf * ROWS * y_words,
                  (uint32_t)cnt * ROWS * y_words, i + 1 == runs.size());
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
/// then the segments against x. K = D. glu: program mvm_glu.
inline void sequence_norm(npu_utils::npu_sequence &seq, int K, Bind h, Bind r, Bind norm_w, Bind xh_out,
                          const std::vector<Segment> &segs, bool glu = false) {
  const Norm norm{r, norm_w, xh_out};
  sequence(seq, K, h, segs, &norm, glu);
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

/// sequence_norm as an op of an app (program mvm/mvm; glu: mvm/mvm_glu).
struct norm_metadata : npu_utils::npu_metadata {
  norm_metadata(int K, Bind h, Bind r, Bind norm_w, Bind xh_out, std::vector<Segment> segs, bool glu = false)
      : npu_metadata(glu ? "mvm/mvm_glu" : "mvm/mvm", seq_gen), K(K), h(h), r(r), norm_w(norm_w), xh_out(xh_out),
        segs(std::move(segs)), glu(glu) {}
  int K;
  Bind h, r, norm_w, xh_out;
  std::vector<Segment> segs;
  bool glu;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const norm_metadata &op = npu_utils::metadata_cast<norm_metadata>(meta);
    sequence_norm(seq, op.K, op.h, op.r, op.norm_w, op.xh_out, op.segs, op.glu);
  }
};

} // namespace mvm
