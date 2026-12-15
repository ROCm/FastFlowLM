//===- rms_gated_q8_1_seq.hpp - the runtime sequence of rms_gated_q8_1 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated norm over L rows on up to COLS * CORES cores (iron/rms_gated_q8_1_design.py):
//   x [L][HEADS * HEAD / 256] Q8_1 groups (288 B), z the same, w = ssm_norm [HEAD] bf16
//   y [L][HEADS * HEAD / 256] Q8_1 groups = rmsnorm_HEAD(x) w silu(z), for each head
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "rms_gated_q8_1_params.hpp"

#include <algorithm>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace rms_gated_q8_1 {

using npu_utils::dma_dir;
using std_ops::BdBatch;

struct Range {
  int first = 0, count = 0;
};

inline Range column_chunks(int U, int c) {
  const int groups = (U + CORES - 1) / CORES;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(U, g0 * CORES);
  return {first, std::min(U, (g0 + gn) * CORES) - first};
}

inline int core_chunks(int n, int k) { return (n - k + CORES - 1) / CORES; }

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind z, Bind w, Bind y) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_gated_q8_1: L {} out of range", L));
  if ((int64_t)L * CHUNKS_PER_ROW > INT32_MAX)
    throw std::invalid_argument(std::format("rms_gated_q8_1: L {} is too large (chunk count past 2^31)", L));
  const int U = L * CHUNKS_PER_ROW;
  BdBatch batch(seq);
  for (int c = 0; c < COLS; ++c) {
    const uint32_t n = (uint32_t)column_chunks(U, c).count;
    for (int k = 0; n && k < CORES; ++k)
      batch.write(seq.buffer_addr(std::format("{}_{}_{}", RTP_BUF_NAME, c, k), RTP_IDX_CHUNK_COUNT),
                  (n + CORES - 1) / CORES);
  }
  for (int c = 0; c < COLS; ++c) {
    const Range chunks = column_chunks(U, c);
    if (!chunks.count)
      continue;
    const npu_utils::shim_channel xch{c, dma_dir::mm2s, SHIM_MM2S_X}, zch{c, dma_dir::mm2s, SHIM_MM2S_Z},
        wch{c, dma_dir::mm2s, SHIM_MM2S_W}, ych{c, dma_dir::s2mm, SHIM_S2MM_Y};
    const uint32_t n = (uint32_t)chunks.count, at = (uint32_t)chunks.first * CHUNK_WORDS;
    const uint32_t pad = (CORES - n % CORES) % CORES;
    batch.linear(wch, SHIM_BD_W, Dtype::bf16, w, 0, HEAD);
    if (pad) {
      batch.copy(xch, SHIM_BD_X_PAD, Dtype::word, x, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(zch, SHIM_BD_Z_PAD, Dtype::word, z, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(ych, SHIM_BD_Y_PAD, Dtype::word, y, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
    }
    batch.copy(xch, SHIM_BD_X, Dtype::word, x, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(zch, SHIM_BD_Z, Dtype::word, z, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(ych, SHIM_BD_Y, Dtype::word, y, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1}, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (column_chunks(U, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
}

struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind z, Bind w, Bind y)
      : npu_metadata(std::string(PKG_NAME) + "/rms_gated_q8_1", seq_gen), L(L), x(x), z(z), w(w), y(y) {
    rerun = true;
  }
  int L;
  Bind x, z, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.z, self.w, self.y);
  }
};

} // namespace rms_gated_q8_1
