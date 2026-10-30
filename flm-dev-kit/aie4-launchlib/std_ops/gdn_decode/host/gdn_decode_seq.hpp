//===- gdn_decode_seq.hpp - the gdn_decode app's runtime sequence -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// A linear-attention layer's middle for one decode token on all 12 cores
// (kernel/gdn_decode_design.h):
//   qkv_raw    [8192] bf16, the qkv projection's row (q 2048 | k 2048 | v 4096)
//   conv_w     [4][8192] bf16 (w[3] takes the newest row)
//   conv_state [3][8192] bf16, updated in place (the last 3 rows of [state; qkv_raw])
//   x          [2048] bf16, the layer's input norm (alpha / beta projection)
//   ab_w       [32][GD_ABW_WORDS] words, pack_ab_w(): alpha | beta bf16 [2048], A, dt_bias
//   S          [32][4][128 k][32 v] fp32 (gdn_state_at), read and written in place
//   z          [4096] bf16;  ssm_norm [128] bf16 (as q4nx stores it)
//   y          [4096] bf16 = rmsnorm_128(o) ssm_norm silu(z), o the gated delta rule's output
//
//===----------------------------------------------------------------------===//

#pragma once

#include "npu_utils/bind.hpp"
#include "gdn_decode_design.h"

#include <cstring>

namespace gdn_decode {

constexpr int kCols = 3, kRows = 4;
constexpr uint32_t kHeadWords = 4 * GD_SLAB_WORDS, kHalf = GD_SLAB_WORDS / 2;
using npu_utils::dma_dir;

/// ab_w for one layer, from q4nx's ssm_alpha_proj / ssm_beta_proj (bf16
/// [2048 k][32 h]), A and dt_bias ([32] f32): GD_V_HEADS * GD_ABW_WORDS words.
inline void pack_ab_w(uint32_t *dst, const uint16_t *alpha, const uint16_t *beta, const float *A,
                      const float *dt_bias) {
  std::memset(dst, 0, (size_t)GD_V_HEADS * GD_ABW_WORDS * 4);
  for (int h = 0; h < GD_V_HEADS; h++) {
    uint32_t *rec = dst + (size_t)h * GD_ABW_WORDS;
    uint16_t *w = (uint16_t *)rec;
    for (int k = 0; k < GD_D; k++) {
      w[k] = alpha[(size_t)k * GD_V_HEADS + h];
      w[GD_D + k] = beta[(size_t)k * GD_V_HEADS + h];
    }
    std::memcpy(rec + GD_ABW_A, A + h, 4);
    std::memcpy(rec + GD_ABW_DT, dt_bias + h, 4);
  }
}

/// The layer's middle for one decode token (kernel/gdn_decode_design.h):
/// conv1d + SiLU, the conv state shift, decay / beta, the gated delta rule,
/// the gated norm.
inline void sequence_fused(npu_utils::npu_sequence &seq, Bind qkv_raw, Bind conv_w, Bind conv_state, Bind x, Bind ab_w, Bind S,
                           Bind z, Bind ssm_norm, Bind y) {
  constexpr uint32_t kRow = GD_D * 2; // a [8192] row in words; z and y rows are [4096]
  for (int c = 0; c < kCols; ++c) {
    const uint32_t nh = c < 2 ? GD_NH_COL01 : GD_NH_COL2, hc = c * GD_HEADS_PER_COL01;
    const uint32_t qk = hc / 2 * GD_DK / 2, v = GD_D + hc * GD_DV / 2; // the column's q, v channels, words
    const uint32_t qkw = nh * GD_DK, vw = 2 * nh * GD_DV;            // its 2 nh k heads, 4 nh v heads, words
    // BDs: MM2S 0: 0, 1; MM2S 1: 2..6; S2MM 0: 7..15; MM2S 2: 16..23; MM2S 3: 24, 25; S2MM 1: 26..28
    const uint32_t first[kRows] = {0, 5, 22, 24};
    for (int r = 0; r < kRows; ++r) {
      const npu_utils::shim_channel ch{c, dma_dir::mm2s, r};
      if (r == 1) { // the column's q|k rows: raw, state 0..2, w 0..3
        shim_copy(seq, ch, 2, qkv_raw, qk, {1, 1, 2, qkw}, {0, 0, GD_D / 2, 1});
        shim_copy(seq, ch, 3, conv_state, qk, {1, 3, 2, qkw}, {0, kRow, GD_D / 2, 1});
        shim_copy(seq, ch, 4, conv_w, qk, {1, 4, 2, qkw}, {0, kRow, GD_D / 2, 1});
      }
      if (r == 2) { // the column's v rows: raw, state 0..2, w 0..3, z; x, ssm_norm
        shim_linear(seq, ch, 16, qkv_raw, v, vw);
        shim_copy(seq, ch, 17, conv_state, v, {1, 1, 3, vw}, {0, 0, kRow, 1});
        shim_copy(seq, ch, 18, conv_w, v, {1, 1, 4, vw}, {0, 0, kRow, 1});
        shim_linear(seq, ch, 19, z, hc * GD_DV / 2, vw);
        shim_linear(seq, ch, 20, x, 0, GD_X_WORDS);
        shim_linear(seq, ch, 21, ssm_norm, 0, GD_NORM_WORDS);
      }
      // core r: heads hc + r + 4 i; D0 sizes are 12 bits: a head's state as 8 runs of 2048 words
      const uint32_t h0 = hc + r;
      shim_copy(seq, ch, first[r], ab_w, h0 * GD_ABW_WORDS, {1, 1, nh, GD_ABW_WORDS}, {0, 0, 4 * GD_ABW_WORDS, 1});
      shim_copy(seq, ch, first[r] + 1, S, h0 * kHeadWords, {1, nh, 8, kHalf}, {0, 4 * kHeadWords, kHalf, 1});
    }
  }
  // the outputs after every column's inputs: no column waits for another's BDs to start reading
  for (int c = 0; c < kCols; ++c) {
    const uint32_t nh = c < 2 ? GD_NH_COL01 : GD_NH_COL2, hc = c * GD_HEADS_PER_COL01;
    for (uint32_t i = 0; i < nh; ++i) {
      const uint32_t h = hc + 4 * i, g = h / 2, last = i + 1 == nh;
      // tails: y of heads h .. h + 3; the new conv state of q|k heads g, g + 1, then v of heads h .. h + 3
      const npu_utils::shim_channel t{c, dma_dir::s2mm, 0};
      shim_linear(seq, t, 7 + 3 * i, y, h * GD_DV / 2, 2 * GD_DV);
      shim_copy(seq, t, 8 + 3 * i, conv_state, g * GD_DK / 2, {2, 3, 2, GD_DK / 2}, {GD_DK / 2, kRow, GD_D / 2, 1});
      shim_copy(seq, t, 9 + 3 * i, conv_state, GD_D + h * GD_DV / 2, {1, 2, 3, GD_DV}, {0, GD_DV, kRow, 1}, last);
      // S' of heads h .. h + 3, slab j of each in turn
      shim_copy(seq, {c, dma_dir::s2mm, 1}, 26 + i, S, h * kHeadWords, {4, 4, 2, kHalf},
                {GD_SLAB_WORDS, kHeadWords, kHalf, 1}, last);
    }
  }
  for (int c = 0; c < kCols; ++c)
    for (int p = 0; p < 2; ++p)
      seq.npu_dma_wait({c, dma_dir::s2mm, p});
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
