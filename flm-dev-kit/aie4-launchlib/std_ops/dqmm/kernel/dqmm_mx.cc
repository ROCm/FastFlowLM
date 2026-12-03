//===- dqmm_mx.cc - dqmm_mxint8: Q4_K -> internal W convert + MX33 MMAC leaf + MS0 out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call of dqmm_mx_panel computes one word-aligned output unit:
//   - ybf == 1, glu == 0: 1 W panel  (64 cols)  -> 64 bf16 cols/row  (32 words/row) on MS0
//   - ybf == 1, glu == 1: 1 W panel  (64 cols)  -> 32 bf16 cols/row  (16 words/row) on MS0
//   - ybf == 0, glu == 0: 2 W panels (128 cols) -> 128 MX33 cols/row (33 words/row) on MS0
//   - ybf == 0, glu == 1: 4 W panels (256 cols) -> 128 MX33 cols/row (33 words/row) on MS0
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_mx_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_mx;

extern "C" void mx_leaf(void *dst, const int8_t *x, const int8_t *w, int chunks, int first, int load, int store);
extern "C" void mx_leaf32(void *dst, const int8_t *x, const int8_t *w, int chunks, int first, int load, int store);

namespace {

struct Locks {
  unsigned x_prod, x_cons, q_prod, q_cons;
};

#include "dqmm_mx_cvt.hpp"

constexpr int HALF_ROWS = M / 2;
constexpr int HALF_X_BYTES = HALF_ROWS * PAIR_WORDS * 4; // 4224 B: kp=0 offset of 2nd chunk in a 32-row X slot

// Compute one 64-col W panel over k_chunks against 1 replay of X:
//   m_tiles == 0: 32-row MoE job -> writes store_mode (1: fp32[32][64], 2: bf16[32][64]) at dst.
//   m_tiles == 1: 64-row M-tile  -> writes store_mode (1: fp32[64][64], 2: bf16[64][64]) at dst.
//   m_tiles == 2: 128-row block  -> accumulates in acc[2][4096]; on last chunk writes store_mode into acc[mt].
__attribute__((noinline, minsize)) void run_one_panel(int8_t *const x[2], uint8 *const qw[2], void *dst,
                                                      uint8 *restrict W, float *restrict acc, uint8 *restrict scale,
                                                      const bf16 *restrict pick, int32_t *restrict pp,
                                                      const Locks &lk, int k_chunks, int m_tiles, int store_mode) {
  int pq = pp[PP_IDX_Q], px = pp[PP_IDX_X];
  const bool half = (m_tiles == 0);
  const int tiles = half ? 1 : m_tiles;
#pragma clang loop unroll(disable)
  for (int kc = 0; kc < k_chunks; ++kc) {
    const bool first = (kc == 0), last = (kc == k_chunks - 1);
    uint8 *q = qw[pq];
    pq ^= 1;
    acquire_greater_equal(q, lk.q_cons, 1);
    convert_chunk(W, q, scale, pick);
    release(q, lk.q_prod, 1);
    if (half) {
      int8_t *xs = x[px];
      if (!(kc & 1)) acquire_greater_equal(xs, lk.x_cons, 1);
      mx_leaf32(dst, xs + (kc & 1) * HALF_X_BYTES, (const int8_t *)W, 1, first, 0, last ? store_mode : 0);
      if (kc & 1) {
        release(xs, lk.x_prod, 1);
        px ^= 1;
      }
    } else {
#pragma clang loop unroll(disable)
      for (int mt = 0; mt < tiles; ++mt) {
        int8_t *xs = x[px];
        px ^= 1;
        void *out = (float *)dst + mt * M * N_TILE;
        acquire_greater_equal(xs, lk.x_cons, 1);
        mx_leaf(out, xs, (const int8_t *)W, 1, first, tiles > 1 && !first, last ? store_mode : (tiles > 1));
        release(xs, lk.x_prod, 1);
      }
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

extern "C" __attribute__((noinline, minsize)) void make_pick(bf16 *pick) {
  zero_int32((int32_t *)pick, PICK_LANES * PICK_LANES / 2);
#pragma clang loop unroll(disable)
  for (int t = 0; t < PICK_LANES; t++)
    pick[PICK_LANES * t + 16 * (t >> 4) + 8 * (t & 1) + 2 * ((t >> 2) & 3) + ((t >> 1) & 1)] = bf16(PICK_SCALE);
}

extern "C" __attribute__((minsize)) void dqmm_mx_panel(int32_t *rtp, int8_t *x0, int8_t *x1, uint8 *q0, uint8 *q1,
                                                       bf16 *stage, uint8 *W, float *acc, uint8 *scale, bf16 *pick,
                                                       int32_t *pp, int32_t x_prod, int32_t x_cons, int32_t q_prod,
                                                       int32_t q_cons, int32_t go) {
  static int left, cfg;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    cfg = ((volatile int32_t *)rtp)[0];
    left = (unsigned)cfg >> RTP_UNITS_SHIFT;
  }
  const int word = cfg;
  const int k_chunks = word & ((1 << RTP_KC_BITS) - 1), m_tiles = (word >> RTP_MT_SHIFT) & 3;
  const int glu = (word >> RTP_GLU_SHIFT) & 1, ybf = (word >> RTP_YBF_SHIFT) & 1;
  const int is_last = (--left == 0);
  aie::set_rounding(aie::rounding_mode::conv_even);
  int8_t *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  const Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod, (unsigned)q_cons};
  const bool half = (m_tiles == 0);
  const int tiles = half ? 1 : m_tiles;
  const int rows = half ? HALF_ROWS : M;
  const int last_mt = is_last ? tiles - 1 : -1;
  void *const dst1 = tiles == 1 ? (void *)stage : (void *)acc;
  trace_sync0();
  if (ybf) {
    if (!glu) {
      run_one_panel(x, qw, dst1, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, 2);
#pragma clang loop unroll(disable)
      for (int mt = 0; mt < tiles; ++mt)
        put_n64_ms((const float *)dst1 + mt * M * N_TILE, rows * 2, mt == last_mt);
    } else {
      run_one_panel(x, qw, acc, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, 1);
#pragma clang loop unroll(disable)
      for (int mt = 0; mt < tiles; ++mt) {
        mx_glu_bf16(acc + mt * M * N_TILE, GLU_TBL.v, stage, rows);
        put_n64_ms(stage, rows, mt == last_mt);
      }
    }
  } else if (!glu) {
    run_one_panel(x, qw, dst1, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, 2);
    if (tiles == 2) {
#pragma clang loop unroll(disable)
      for (int mt = 0; mt < 2; ++mt)
        copy_n64(acc + mt * M * N_TILE, stage + mt * M * N_TILE, M * 2);
    }
    run_one_panel(x, qw, acc, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, 1);
#pragma clang loop unroll(disable)
    for (int mt = 0; mt < tiles; ++mt)
      mx_pair_bf16_fp32_ms(stage + mt * M * N_TILE, acc + mt * M * N_TILE, rows, mt == last_mt);
  } else {
    const int h_elems = rows * (N_TILE / 2);
#pragma clang loop unroll(disable)
    for (int sp = 0; sp < 4; ++sp) {
      run_one_panel(x, qw, acc, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, 1);
      mx_glu_bf16(acc, GLU_TBL.v, stage + sp * h_elems, rows);
    }
    mx_quad_bf16_ms(stage, stage + 3 * h_elems, h_elems * 2, rows, is_last);
  }
  trace_sync1();
}
