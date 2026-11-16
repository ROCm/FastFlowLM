//===- dqmm_panel_dyn.hpp - dqmm_panel.hpp with run-time K chunks, M tiles and GLU -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Step 1 of the run-time shape study (2026-11-12). The loops of dqmm_kernel::panel with the counts of the
// launch in one RTP word (the dataflow is the static one of the same program without dyn):
//   k_chunks (bits 0..4) | m_tiles (1, 2 or 4: bits 5..7) | glu << 8 | the panels the core runs in this launch << 9
// The host sequence writes the word and gives the lock `go` once for the launch. The kernel takes `go` when its
// panel counter is 0 (the lock intrinsic orders the reads of the words after it: it takes the pointer of the RTP buffer).
// Include after dqmm_panel.hpp with DQMM_DYN defined and `namespace params = <program>;`.
//
//===----------------------------------------------------------------------===//

#pragma once

#include "dqmm_panel.hpp"

namespace dqmm_kernel {

/// One M tile of the panel from the partial sums in L1 -> bf16 y, N_OUT wide.
__attribute__((noinline)) void plain_tile(const v64accfloat *restrict acc, bf16 *restrict y) {
#pragma clang loop min_iteration_count(M)
  for (int r = 0; r < M; r++)
    aie::store_v(y + r * N_OUT, aie::accum<accfloat, N_TILE>(acc[r]).to_vector<bf16>());
}

/// One panel with run-time K chunks and GLU; the M tiles are a template argument (the entry switches on the run-time
/// value). The x and q slots go back to slot 0 at the end of a panel (k_chunks is even).
template <int m_tiles>
__attribute__((noinline)) void panel_dyn(bf16 *const x[2], uint8 *const qw[2], bf16 *const y[2], bf16 *restrict W,
                                         float *restrict acc_l1, uint8 *restrict scale_l1, const bf16 *restrict pick,
                                         int32_t *restrict pp, const Locks &lk, int k_chunks, bool glu) {
#pragma clang loop min_iteration_count(2)
  for (int kc = 0; kc < k_chunks; kc++) {
    uint8 *q = qw[kc & 1];
    acquire_greater_equal(q, lk.q_cons, 1);
    dequant_chunk(W, q, scale_l1, pick);
    release(q, lk.q_prod, 1);

    for (int mt = 0; mt < m_tiles; mt++) {
      bf16 *xs = x[(kc * m_tiles + mt) & 1];
      v64accfloat *pacc = (v64accfloat *)(acc_l1 + mt * M * N_TILE);
      v64accfloat acc[M];
#pragma unroll
      for (int r = 0; r < M; r++)
        acc[r] = kc != 0 ? pacc[r] : undef_v64accfloat();

      acquire_greater_equal(xs, lk.x_cons, 1);
      mm_chunk(acc, xs, W, kc == 0);
      release(xs, lk.x_prod, 1);

      if (kc != k_chunks - 1) {
#pragma unroll
        for (int r = 0; r < M; r++)
          pacc[r] = acc[r];
        continue;
      }
      bf16 *ys = y[pp[PP_IDX_Y]];
      acquire_greater_equal(ys, lk.y_prod, 1);
      // Through L1 for both: the epilogue is one shared function each, not 32 stores in each of the three instances.
#pragma unroll
      for (int r = 0; r < M; r++)
        pacc[r] = acc[r];
      if (glu)
        glu_tile(pacc, ys, N_TILE / 2); // h in the second half of the 64-wide row; the shim writes both halves to one place (host)
      else
        plain_tile(pacc, ys);
      release(ys, lk.y_cons, 1);
      pp[PP_IDX_Y] ^= 1;
    }
  }
}

} // namespace dqmm_kernel

// zero_int32, trace_sync0 and trace_sync1 are in dqmm_panel.hpp.

/// One panel (dqmm_kernel::panel_dyn). The int32 arguments are the lock values; `go` is the lock of the launch.
extern "C" void dequant_mm_panel_dyn(int32_t *rtp, bf16 *x0, bf16 *x1, uint8 *q0, uint8 *q1, bf16 *y0, bf16 *y1,
                                     bf16 *W, float *acc_l1, uint8 *scale_l1, bf16 *pick, int32_t *pp, int32_t x_prod,
                                     int32_t x_cons, int32_t q_prod, int32_t q_cons, int32_t y_prod, int32_t y_cons,
                                     int32_t go) {
  static int left, k_chunks, m_tiles, glu; // the counts of the launch (the core keeps them between calls)
  while (left == 0) {                      // a launch with no panel for this core waits here for the next one
    acquire_greater_equal(rtp, go, 1);
    const int word = ((volatile int32_t *)rtp)[0];
    k_chunks = word & 31, m_tiles = (word >> 5) & 7, glu = (word >> 8) & 1;
    left = word >> 9;
  }
  left--;
  aie::set_rounding(aie::rounding_mode::conv_even);
  bf16 *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  bf16 *const y[2] = {y0, y1};
  const dqmm_kernel::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod,
                              (unsigned)q_cons, (unsigned)y_prod, (unsigned)y_cons};
  trace_sync0();
  // 1, 2 or 4 M tiles: jobs of 32 rows, the projections of 64 rows, the projections of L 65 to 128.
  if (m_tiles == 1)
    dqmm_kernel::panel_dyn<1>(x, qw, y, W, acc_l1, scale_l1, pick, pp, lk, k_chunks, glu != 0);
  else if (m_tiles == 4)
    dqmm_kernel::panel_dyn<4>(x, qw, y, W, acc_l1, scale_l1, pick, pp, lk, k_chunks, glu != 0);
  else
    dqmm_kernel::panel_dyn<2>(x, qw, y, W, acc_l1, scale_l1, pick, pp, lk, k_chunks, glu != 0);
  trace_sync1();
}
