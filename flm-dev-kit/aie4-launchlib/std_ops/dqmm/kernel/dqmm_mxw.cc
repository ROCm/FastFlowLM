//===- dqmm_mxw.cc - dqmm design mxw: packed MX33 W -> ebs8 staging + MX33 MMAC leaf + MS0 out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The use-once / replay image dqmm_mxwr of design mxw (dqmm_mx.cc with MX33 W: no Q4_K convert, no 32-row jobs).
// One call of dqmm_mxw_panel computes one word-aligned output unit:
//   - ybf == 1, glu == 0: 1 W panel  (64 cols)  -> 64 bf16 cols/row  (32 words/row) on MS0
//   - ybf == 0, glu == 0: 2 W panels (128 cols) -> 128 MX33 cols/row (33 words/row) on MS0
//   - ybf == 0, glu == 1: 4 W panels (256 cols) -> 128 MX33 cols/row (33 words/row) on MS0
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_mxwr_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_mxwr;

extern "C" void mx_leaf(void *dst, const int8_t *x, const int8_t *w, int chunks, int first, int load, int store);

namespace {

#include "dqmm_mxw.hpp"

// One 64-col W panel over k_chunks against 1 replay of x, m_tiles (1 or 2) M tiles of 64 rows:
//   m_tiles == 1: writes store_mode (1: fp32[64][64], 2: bf16[64][64]) at dst.
//   m_tiles == 2: accumulates in the leaf registers / acc; on the last chunk writes store_mode into dst[mt].
__attribute__((noinline, minsize)) void run_one_panel(int8_t *const x[2], uint8 *const qw[2], void *dst, uint8 *restrict W,
                                                      int32_t *restrict pp, int x_prod, int x_cons, int q_prod, int q_cons,
                                                      int k_chunks, int m_tiles, int store_mode) {
  int pq = pp[PP_IDX_Q], px = pp[PP_IDX_X];
#pragma clang loop unroll(disable)
  for (int kc = 0; kc < k_chunks; ++kc) {
    const bool first = (kc == 0), last = (kc == k_chunks - 1);
    expand_chunk(W, qw, pq, q_prod, q_cons);
#pragma clang loop unroll(disable)
    for (int mt = 0; mt < m_tiles; ++mt) {
      int8_t *xs = x[px];
      px ^= 1;
      void *out = (float *)dst + mt * M * N_TILE;
      acquire_greater_equal(xs, x_cons, 1);
      mx_leaf(out, xs, (const int8_t *)W, 1, first, m_tiles > 1 && !first, last ? store_mode : (m_tiles > 1));
      release(xs, x_prod, 1);
    }
  }
  pp[PP_IDX_Q] = pq;
  pp[PP_IDX_X] = px;
}

__attribute__((noinline)) void trace_sync0() { event0(); }
__attribute__((noinline)) void trace_sync1() { event1(); }

} // namespace

extern "C" __attribute__((noinline, minsize)) void zero_int32(int32_t *p, int32_t n) {
#pragma clang loop unroll(disable)
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" __attribute__((minsize)) void dqmm_mxw_panel(int32_t *rtp, int8_t *x0, int8_t *x1, uint8 *q0, uint8 *q1,
                                                        bf16 *stage, uint8 *W, float *acc, int32_t *pp, int32_t x_prod,
                                                        int32_t x_cons, int32_t q_prod, int32_t q_cons, int32_t go) {
  static int left, cfg;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    cfg = ((volatile int32_t *)rtp)[0];
    left = (unsigned)cfg >> RTP_UNITS_SHIFT;
  }
  const int word = cfg;
  const int k_chunks = word & ((1 << RTP_KC_BITS) - 1), tiles = (word >> RTP_MT_SHIFT) & 3;
  const int glu = (word >> RTP_GLU_SHIFT) & 1, ybf = (word >> RTP_YBF_SHIFT) & 1;
  const int is_last = (--left == 0);
  aie::set_rounding(aie::rounding_mode::conv_even);
  int8_t *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  const int last_mt = is_last ? tiles - 1 : -1;
  void *const dst1 = tiles == 1 ? (void *)stage : (void *)acc;
  trace_sync0();
  if (ybf) {
    run_one_panel(x, qw, dst1, W, pp, x_prod, x_cons, q_prod, q_cons, k_chunks, tiles, 2);
#pragma clang loop unroll(disable)
    for (int mt = 0; mt < tiles; ++mt)
      put_n64_ms((const float *)dst1 + mt * M * N_TILE, M * 2, mt == last_mt);
  } else if (!glu) {
    run_one_panel(x, qw, dst1, W, pp, x_prod, x_cons, q_prod, q_cons, k_chunks, tiles, 2);
    if (tiles == 2) {
#pragma clang loop unroll(disable)
      for (int mt = 0; mt < 2; ++mt)
        copy_n64(acc + mt * M * N_TILE, stage + mt * M * N_TILE, M * 2);
    }
    run_one_panel(x, qw, acc, W, pp, x_prod, x_cons, q_prod, q_cons, k_chunks, tiles, 1);
#pragma clang loop unroll(disable)
    for (int mt = 0; mt < tiles; ++mt)
      mx_pair_bf16_fp32_ms(stage + mt * M * N_TILE, acc + mt * M * N_TILE, M, mt == last_mt);
  } else {
    const int h_elems = M * (N_TILE / 2);
#pragma clang loop unroll(disable)
    for (int sp = 0; sp < 4; ++sp) {
      run_one_panel(x, qw, acc, W, pp, x_prod, x_cons, q_prod, q_cons, k_chunks, tiles, 1);
      mx_glu_bf16(acc, GLU_TBL.v, stage + sp * h_elems, M);
    }
    mx_quad_bf16_ms(stage, stage + 3 * h_elems, h_elems * 2, M, is_last);
  }
  trace_sync1();
}
