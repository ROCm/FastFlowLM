//===- mvm_dot_mxint8_seq.hpp - L=1 runtime sequence of mvm_dot_mxint8 ------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/aie4/bind.hpp"
#include "seq_common.hpp"
#include "mvm_dot_mxint8_params.hpp"

#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>

namespace mvm_dot_mxint8 {

using npu_utils::dma_dir;

inline void sequence(npu_utils::npu_sequence &seq, int act, Bind x, Bind w, Bind out) {
  if (act < ACT_NONE || act > ACT_SIGMOID)
    throw std::invalid_argument(std::format("mvm_dot_mxint8: act {} out of range", act));

  std_ops::BdBatch batch(seq);
  for (int c = 0; c < RUN_COLS; ++c) {
    for (int k = 0; k < RUN_CORES; ++k) {
      const std::string name = std::format("{}_{}_{}", RTP_BUF_NAME, c, k);
      batch.write(seq.buffer_addr(name, RTP_IDX_ACT), (uint32_t)act);
    }
  }
  uint32_t row_off = 0;
  for (int c = 0; c < RUN_COLS; ++c) {
    const uint32_t rows_c = (uint32_t)COL_BATCHES[c] * RUN_CORES * N_STEP;
    const uint32_t out_words_c = (uint32_t)COL_BATCHES[c] * RUN_CORES * OUT_WORDS_STEP;
    batch.linear({c, dma_dir::mm2s, SHIM_MM2S_X}, SHIM_BD_X, Dtype::word, x, 0, (uint32_t)X_ROW_WORDS);
    batch.linear({c, dma_dir::mm2s, SHIM_MM2S_W}, SHIM_BD_W, Dtype::bf16, w, row_off * K, rows_c * K);
    batch.linear({c, dma_dir::s2mm, SHIM_S2MM_OUT}, SHIM_BD_OUT, Dtype::word, out,
                 OUT_BF16 ? (row_off / 2) : row_off, out_words_c, true);
    row_off += rows_c;
  }
  batch.emit();
  for (int c = 0; c < RUN_COLS; ++c)
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_OUT});
}

inline void sequence(npu_utils::npu_sequence &seq, int L, int act, Bind x, Bind w, Bind out) {
  if (L != 1)
    throw std::invalid_argument(std::format("mvm_dot_mxint8: L {} must be 1 (use mm_dot for L > 1)", L));
  sequence(seq, act, x, w, out);
}

struct metadata : npu_utils::npu_metadata {
  metadata(int act, Bind x, Bind w, Bind out)
      : npu_metadata(std::string(PKG_NAME) + "/mvm_dot_mxint8", seq_gen), act(act), x(x), w(w), out(out) {
    rerun = true;
  }
  metadata(int L, int act, Bind x, Bind w, Bind out) : metadata(act, x, w, out) {
    if (L != 1)
      throw std::invalid_argument(std::format("mvm_dot_mxint8: L {} must be 1 (use mm_dot for L > 1)", L));
  }
  int act;
  Bind x, w, out;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &self = npu_utils::metadata_cast<metadata>(meta);
    sequence(seq, self.act, self.x, self.w, self.out);
  }
};

} // namespace mvm_dot_mxint8
