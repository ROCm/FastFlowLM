//===- rms_gated_mxint8_seq.hpp - the runtime sequence of rms_gated_mxint8 -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The gated norm over L rows on up to COLS * CORES cores (iron/rms_gated_mxint8_design.py), rows packed:
//   x [L][HEADS * HEAD / 32] MX33 blocks ([E8M0][32 int8], 33 B), z the same, w = ssm_norm [HEAD] bf16
//   y [L][HEADS * HEAD / 32] MX33 blocks = rmsnorm_HEAD(x) w silu(z), for each head
// A chunk is CHUNK_HEADS heads (CHUNK_BYTES bytes, a whole count of words); the L * CHUNKS_PER_ROW chunks
// are in a line. The chunks go in groups of CORES, one chunk per core of a column, as rms_gated.
//
// The offsets, sizes and strides of x, z and y count 32-bit words; those of w count bf16. The numbers come
// from rms_gated_mxint8_params.hpp (made by iron/rms_gated_mxint8_design.py, read-only). Each Bind of x, z
// and y must start on a 4 B boundary.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "seq_common.hpp"

#include "npu_utils/aie4/bind.hpp"
#include "rms_gated_mxint8_params.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <tuple>
#include <variant>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace rms_gated_mxint8 {

using npu_utils::dma_dir;

using std_ops::BdBatch;

/// The chunks [first, first + count) of a column.
struct Range {
  int first = 0, count = 0;
};

/// The chunks of column c, of U chunks.
inline Range column_chunks(int U, int c) {
  const int groups = (U + CORES - 1) / CORES;
  const int base = groups / COLS, extra = groups % COLS;
  const int g0 = c * base + std::min(c, extra), gn = base + (c < extra);
  const int first = std::min(U, g0 * CORES);
  return {first, std::min(U, (g0 + gn) * CORES) - first};
}

/// The chunks of core k of a column of n chunks (the mem tile deals them in
/// turn: chunk i goes to core i % CORES).
inline int core_chunks(int n, int k) { return (n - k + CORES - 1) / CORES; }

inline void sequence(npu_utils::npu_sequence &seq, int L, Bind x, Bind z, Bind w, Bind y) {
  if (L <= 0)
    throw std::invalid_argument(std::format("rms_gated_mxint8: L {} out of range", L));
  // U is an int: L x CHUNKS_PER_ROW must not wrap (the 4 GiB limit of the BD offsets is checked by the launch library)
  if ((int64_t)L * CHUNKS_PER_ROW > INT32_MAX)
    throw std::invalid_argument(std::format("rms_gated_mxint8: L {} is too large (chunk count past 2^31)", L));
  const int U = L * CHUNKS_PER_ROW;
  // All actions run on uC 0: the tokens of all shims go to the controller of column 0
  // (rms_gated_mxint8_design.py). A launch is the same sequence each time (no once-only BD), so an app can set `rerun`.
  // The chunk count of each core, in one uC DMA chain before the BDs: a core reads it after its w came.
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
    // The mem tile deals in turn and must end at core 0: `pad` chunks first (x, z: chunk `first`
    // again, y: to the place of chunk `first`, which the real chunk then overwrites).
    const uint32_t pad = (CORES - n % CORES) % CORES;
    // w = ssm_norm: one DDR run of HEAD to all cores of the column (each core copies it for each head)
    batch.linear(wch, SHIM_BD_W, Dtype::bf16, w, 0, HEAD);
    if (pad) {
      batch.copy(xch, SHIM_BD_X_PAD, Dtype::word, x, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(zch, SHIM_BD_Z_PAD, Dtype::word, z, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
      batch.copy(ych, SHIM_BD_Y_PAD, Dtype::word, y, at, {1, 1, pad, CHUNK_WORDS}, {0, 0, 0, 1});
    }
    // The chunks of a column are one run of memory: a linear BD (the launch library sees that the strides cover the
    // sizes). A linear BD has no 12-bit size field, only the 32-bit buffer length: n has no limit.
    batch.copy(xch, SHIM_BD_X, Dtype::word, x, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(zch, SHIM_BD_Z, Dtype::word, z, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1});
    batch.copy(ych, SHIM_BD_Y, Dtype::word, y, at, {1, n, 1, CHUNK_WORDS}, {0, CHUNK_WORDS, 0, 1}, true);
  }
  batch.emit();
  for (int c = 0; c < COLS; ++c)
    if (column_chunks(U, c).count)
      seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_Y});
}

/// sequence as an op of an app (program rms_gated_mxint8/rms_gated_mxint8).
struct metadata : npu_utils::npu_metadata {
  metadata(int L, Bind x, Bind z, Bind w, Bind y)
      : npu_metadata(std::string(PKG_NAME) + "/rms_gated_mxint8", seq_gen), L(L), x(x), z(z), w(w), y(y) {
    rerun = true; // the same sequence each launch (HW run 2026-11-25: rerun test and mixed runlist pass)
  }
  int L;
  Bind x, z, w, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.L, self.x, self.z, self.w, self.y);
  }
};

} // namespace rms_gated_mxint8
