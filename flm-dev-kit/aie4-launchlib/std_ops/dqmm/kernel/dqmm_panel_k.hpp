//===- dqmm_panel_k.hpp - the panel loop of the image dqmm_k (no limit on K) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The loop of dqmm_panel_dyn.hpp (the image dqmm) with the K chunks in their own RTP word (no 5-bit field) and the q slot in the
// ping-pong buffer (the K chunks of a panel may be odd). The fp32 sums of the M tiles stay in L1 over all K chunks: the x parts of
// the mem tile are only a change of the data path, the order of the additions is the one of the image dqmm.
//   RTP word RTP_IDX_SHAPE: m_tiles (2 or 4) | glu << 3 | the panels of the core in the call << 4; word RTP_IDX_K_CHUNKS: the K chunks.
// Include with DQMM_DYN defined and `namespace params = dqmm_k;`.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "dqmm_panel.hpp"
#include "dqmm_act.hpp"

namespace dqmm_kernel {

/// One M tile of the panel from the partial sums in L1 -> bf16 y, N_OUT wide.
__attribute__((noinline)) void plain_tile(const v64accfloat *restrict acc, bf16 *restrict y) {
#pragma clang loop min_iteration_count(M)
  for (int r = 0; r < M; r++)
    aie::store_v(y + r * N_OUT, aie::accum<accfloat, N_TILE>(acc[r]).to_vector<bf16>());
}

/// One panel. The x slot of an M tile is its index & 1 (m_tiles is even); the q slot is pp[PP_IDX_Q].
__attribute__((noinline)) void panel_k(bf16 *const x[2], uint8 *const qw[2], bf16 *const y[2], bf16 *restrict W,
                                       float *restrict acc_l1, uint8 *restrict scale_l1, const bf16 *restrict pick,
                                       int32_t *restrict pp, const Locks &lk, int k_chunks, int m_tiles, bool glu, int act) {
  int qs = pp[PP_IDX_Q];
#pragma clang loop min_iteration_count(1)
  for (int kc = 0; kc < k_chunks; kc++) {
    uint8 *q = qw[qs];
    qs ^= 1;
    acquire_greater_equal(q, lk.q_cons, 1);
    dequant_chunk(W, q, scale_l1, pick);
    release(q, lk.q_prod, 1);

    for (int mt = 0; mt < m_tiles; mt++) {
      bf16 *xs = x[mt & 1];
      v64accfloat *pacc = (v64accfloat *)(acc_l1 + mt * M * N_TILE);
      v64accfloat acc[M];
#pragma unroll
      for (int r = 0; r < M; r++)
        acc[r] = kc != 0 ? pacc[r] : undef_v64accfloat();

      acquire_greater_equal(xs, lk.x_cons, 1);
      mm_chunk(acc, xs, W, kc == 0);
      release(xs, lk.x_prod, 1);

#pragma unroll
      for (int r = 0; r < M; r++)
        pacc[r] = acc[r];
      if (kc != k_chunks - 1) continue;
      bf16 *ys = y[pp[PP_IDX_Y]];
      acquire_greater_equal(ys, lk.y_prod, 1);
      if (glu) {
        glu_tile(pacc, ys, N_TILE / 2); // h in the second half of the 64-wide row; the shim writes both halves to one place (host)
      } else {
        plain_tile(pacc, ys);
        if (act) dqmm_act::apply_bf16(ys, M * 2, act);
      }
      release(ys, lk.y_cons, 1);
      pp[PP_IDX_Y] ^= 1;
    }
  }
  pp[PP_IDX_Q] = qs;
}

} // namespace dqmm_kernel

/// One panel (dqmm_kernel::panel_k). The int32 arguments are the lock values; `go` is the lock of the call.
extern "C" void dequant_mm_panel_k(int32_t *rtp, bf16 *x0, bf16 *x1, uint8 *q0, uint8 *q1, bf16 *y0, bf16 *y1, bf16 *W,
                                   float *acc_l1, uint8 *scale_l1, bf16 *pick, int32_t *pp, int32_t x_prod, int32_t x_cons,
                                   int32_t q_prod, int32_t q_cons, int32_t y_prod, int32_t y_cons, int32_t go) {
  static int left, k_chunks, m_tiles, glu, act; // the counts of the call (the core keeps them between panels)
  while (left == 0) {                           // a call with no panel for this core waits here for the next one
    acquire_greater_equal(rtp, go, 1);
    const uint32_t word = (uint32_t)((volatile int32_t *)rtp)[params::RTP_IDX_SHAPE];
    k_chunks = ((volatile int32_t *)rtp)[params::RTP_IDX_K_CHUNKS];
    m_tiles = word & 7, glu = (word >> 3) & 1;
    act = (word >> params::RTP_ACT_SHIFT) & 3;
    left = (word >> 4) & ((1u << (params::RTP_ACT_SHIFT - 4)) - 1);
  }
  left--;
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  bf16 *const y[2] = {y0, y1};
  const dqmm_kernel::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod,
                              (unsigned)q_cons, (unsigned)y_prod, (unsigned)y_cons};
  trace_sync0();
  dqmm_kernel::panel_k(x, qw, y, W, acc_l1, scale_l1, pick, pp, lk, k_chunks, m_tiles, glu != 0, act);
  trace_sync1();
}
