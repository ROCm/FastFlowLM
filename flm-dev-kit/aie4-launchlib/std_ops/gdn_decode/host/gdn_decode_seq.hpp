//===- gdn_decode_seq.hpp - the runtime sequence of gdn_decode -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The middle of a linear-attention layer for one decode token on all 12 cores
// (iron/gdn_decode_design.py). The numbers come from gdn_decode_params.hpp.
//   qkv_raw    [ROW_WORDS] words: the row of the qkv projection (q | k | v, bf16)
//   conv_w     [TAPS][ROW_WORDS] words (w[TAPS - 1] takes the newest row)
//   conv_state [STATE_ROWS][ROW_WORDS] words, changed in place (the last
//              STATE_ROWS rows of [state; qkv_raw])
//   x          [D] bf16: the input norm of the layer (alpha / beta projection)
//   ab_w       [V_HEADS][ABW_WORDS] words, pack_ab_w(): alpha | beta bf16 [D], A, dt_bias
//   S          [V_HEADS][HEAD_SLABS][DK k][LANES v] fp32, read and written in place
//   z          [V_HEADS DV] bf16;  ssm_norm [DV] bf16
//   y          [V_HEADS DV] bf16 = rmsnorm(o) ssm_norm silu(z), o the output of
//              the gated delta rule
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "gdn_decode_params.hpp"

#include <cstring>

namespace gdn_decode {

using npu_utils::dma_dir;

/// Words of q (or k) in a qkv row.
constexpr uint32_t QK_WORDS = QK_HEADS * DK / 2;
/// Words of a qkv row: q | k | v.
constexpr uint32_t ROW_WORDS = 2 * QK_WORDS + V_HEADS * DV / 2;
/// Words of the state of a head.
constexpr uint32_t HEAD_WORDS = HEAD_SLABS * SLAB_WORDS;
/// A shim D0 size has 12 bits: a slab goes as 2 runs of HALF words.
constexpr uint32_t HALF = SLAB_WORDS / 2;

/// ab_w for one layer, from q4nx's ssm_alpha_proj / ssm_beta_proj (bf16
/// [D k][V_HEADS h]), A and dt_bias ([V_HEADS] f32): V_HEADS * ABW_WORDS words.
inline void pack_ab_w(uint32_t *dst, const uint16_t *alpha, const uint16_t *beta, const float *A,
                      const float *dt_bias) {
  std::memset(dst, 0, (size_t)V_HEADS * ABW_WORDS * 4);
  for (int h = 0; h < V_HEADS; h++) {
    uint32_t *rec = dst + (size_t)h * ABW_WORDS;
    uint16_t *w = (uint16_t *)rec;
    for (int k = 0; k < D; k++) {
      w[k] = alpha[(size_t)k * V_HEADS + h];
      w[D + k] = beta[(size_t)k * V_HEADS + h];
    }
    std::memcpy(rec + ABW_A, A + h, 4);
    std::memcpy(rec + ABW_DT, dt_bias + h, 4);
  }
}

/// The middle of the layer for one decode token:
/// conv1d + SiLU, the conv state shift, decay / beta, the gated delta rule,
/// the gated norm.
inline void sequence_fused(npu_utils::npu_sequence &seq, Bind qkv_raw, Bind conv_w, Bind conv_state, Bind x, Bind ab_w, Bind S,
                           Bind z, Bind ssm_norm, Bind y) {
  for (int c = 0; c < COLS; ++c) {
    const uint32_t nh = COL_NH[c], hc = COL_HEAD0[c];
    const uint32_t qk = hc / 2 * DK / 2, v = 2 * QK_WORDS + hc * DV / 2; // q, v channels of the column, words
    const uint32_t qkw = nh * DK, vw = 2 * nh * DV; // its 2 nh q|k heads, CORES nh v heads, words
    // BDs: MM2S 0: 0, 1; MM2S 1: 2..6; S2MM 0: 7..15; MM2S 2: 16..23; MM2S 3: 24, 25; S2MM 1: 26..28
    const uint32_t first[CORES] = {0, 5, 22, 24};
    for (int r = 0; r < CORES; ++r) {
      // shim MM2S channel r: SHIM_MM2S_CORE0, SHIM_MM2S_QK, SHIM_MM2S_V, SHIM_MM2S_CORE3
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, r};
      if (r == SHIM_MM2S_QK) { // the q|k rows of the column: raw, state, w
        shim_copy(seq, ch, 2, qkv_raw, qk, {1, 1, 2, qkw}, {0, 0, QK_WORDS, 1});
        shim_copy(seq, ch, 3, conv_state, qk, {1, STATE_ROWS, 2, qkw}, {0, ROW_WORDS, QK_WORDS, 1});
        shim_copy(seq, ch, 4, conv_w, qk, {1, TAPS, 2, qkw}, {0, ROW_WORDS, QK_WORDS, 1});
      }
      if (r == SHIM_MM2S_V) { // the v rows of the column: raw, state, w, z; x, ssm_norm
        shim_linear(seq, ch, 16, qkv_raw, v, vw);
        shim_copy(seq, ch, 17, conv_state, v, {1, 1, STATE_ROWS, vw}, {0, 0, ROW_WORDS, 1});
        shim_copy(seq, ch, 18, conv_w, v, {1, 1, TAPS, vw}, {0, 0, ROW_WORDS, 1});
        shim_linear(seq, ch, 19, z, hc * DV / 2, vw);
        shim_linear(seq, ch, 20, x, 0, X_WORDS);
        shim_linear(seq, ch, 21, ssm_norm, 0, NORM_WORDS);
      }
      // core r: the heads hc + r + CORES i
      const uint32_t h0 = hc + r;
      shim_copy(seq, ch, first[r], ab_w, h0 * ABW_WORDS, {1, 1, nh, ABW_WORDS}, {0, 0, CORES * ABW_WORDS, 1});
      shim_copy(seq, ch, first[r] + 1, S, h0 * HEAD_WORDS, {1, nh, 2 * HEAD_SLABS, HALF},
                {0, CORES * HEAD_WORDS, HALF, 1});
    }
  }
  // The outputs after the inputs of all columns: no column waits for the BDs of another to start.
  for (int c = 0; c < COLS; ++c) {
    const uint32_t nh = COL_NH[c], hc = COL_HEAD0[c];
    for (uint32_t i = 0; i < nh; ++i) {
      const uint32_t h = hc + CORES * i, g = h / 2, last = i + 1 == nh;
      // The tails: y of the heads h .. h + 3; the new conv state of the q|k
      // heads g, g + 1, then the v of the heads h .. h + 3.
      const npu_utils::shim_channel t{c, dma_dir::s2mm, SHIM_S2MM_TAIL};
      shim_linear(seq, t, 7 + 3 * i, y, h * DV / 2, CORES * Y_WORDS);
      shim_copy(seq, t, 8 + 3 * i, conv_state, g * DK / 2, {2, STATE_ROWS, 2, DK / 2},
                {DK / 2, ROW_WORDS, QK_WORDS, 1});
      shim_copy(seq, t, 9 + 3 * i, conv_state, 2 * QK_WORDS + h * DV / 2, {1, 2, STATE_ROWS, DV},
                {0, DV, ROW_WORDS, 1}, last);
      // S' of the heads h .. h + 3, slab j of each in turn
      shim_copy(seq, {c, dma_dir::s2mm, SHIM_S2MM_S}, 26 + i, S, h * HEAD_WORDS, {HEAD_SLABS, CORES, 2, HALF},
                {SLAB_WORDS, HEAD_WORDS, HALF, 1}, last);
    }
  }
  for (int c = 0; c < COLS; ++c) {
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_TAIL});
    seq.npu_dma_wait({c, dma_dir::s2mm, SHIM_S2MM_S});
  }
}

/// sequence_fused as an app's op (program gdn_decode/gdn_decode).
struct metadata : npu_utils::npu_metadata {
  metadata(Bind qkv_raw, Bind conv_w, Bind conv_state, Bind x, Bind ab_w, Bind S, Bind z, Bind ssm_norm, Bind y)
      : npu_metadata("gdn_decode/gdn_decode", seq_gen), qkv_raw(qkv_raw), conv_w(conv_w), conv_state(conv_state), x(x),
        ab_w(ab_w), S(S), z(z), ssm_norm(ssm_norm), y(y) {}
  Bind qkv_raw, conv_w, conv_state, x, ab_w, S, z, ssm_norm, y;
  static void seq_gen(npu_utils::npu_sequence &seq, void *meta) {
    const metadata &op = npu_utils::metadata_cast<metadata>(meta);
    sequence_fused(seq, op.qkv_raw, op.conv_w, op.conv_state, op.x, op.ab_w, op.S, op.z, op.ssm_norm, op.y);
  }
};

} // namespace gdn_decode
