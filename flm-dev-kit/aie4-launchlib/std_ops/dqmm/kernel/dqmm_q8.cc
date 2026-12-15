//===- dqmm_q8.cc - dqmm_q8_1: Q4_K -> bf16 W + Q8_1 MMAC.f leaf + MS0 out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call of dqmm_q8_panel computes one word-aligned output unit:
//   - ybf == 1, glu == 0: 1 W panel  (64 cols)  -> out_rows x 64 bf16 (32 words/row) on MS0
//   - ybf == 1, glu == 1: 1 W panel  (64 cols)  -> out_rows x 32 bf16 (16 words/row) on MS0
//   - ybf == 0, glu == 0: 4 W panels (256 cols) -> out_rows x 256 Q8_1 (72 words/row) on MS0
//   - ybf == 0, glu == 1: 8 W panels (512 cols) -> out_rows x 256 Q8_1 (72 words/row) on MS0
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_q8_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_q8;

extern "C" void q8_leaf(bf16 *dst_bf16, float *acc_fp32, const int8_t *x_q, const float *dx,
                        const uint8_t *w_stage, int ng, int steps, int flags);
extern "C" void q8_leaf32(bf16 *dst_bf16, float *acc_fp32, const int8_t *x_q, const float *dx,
                          const uint8_t *w_stage, int dx_stride_bytes, int ng, int steps, int flags);

namespace {

struct Locks {
  unsigned x_prod, x_cons, q_prod, q_cons;
};

#include "dqmm_q8_cvt.hpp"

constexpr int PACKED32_CHUNK_BYTES = 32 * Q8_GRP_BYTES; // 9216 B

__attribute__((noinline, minsize)) void run_one_panel(int32_t *const x[2], int32_t *const qw[2], bf16 *restrict gu,
                                                      float *restrict acc, uint8_t *restrict W, uint8 *restrict scale,
                                                      const bf16 *restrict pick, int32_t *restrict pp,
                                                      const Locks &lk, int k_chunks, int out_rows, int row_off,
                                                      int packed32) {
  int pq = pp[PP_IDX_Q], px = pp[PP_IDX_X];
  const bool use32 = (out_rows <= 32);
  const int roff_bytes = row_off * Q8_GRP_BYTES;
#pragma clang loop unroll(disable)
  for (int kc = 0; kc < k_chunks; ++kc) {
    const int flags = ((kc == 0) ? 1 : 0) | ((kc == k_chunks - 1) ? 2 : 0);
    uint8 *q = (uint8 *)qw[pq];
    pq ^= 1;
    acquire_greater_equal(q, lk.q_cons, 1);
    dequant_w_stage_l1(W, q, scale, pick);
    release(q, lk.q_prod, 1);
    if (packed32) {
      uint8_t *xs = (uint8_t *)x[px];
      if (!(kc & 1)) acquire_greater_equal(xs, lk.x_cons, 1);
      uint8_t *xsub = xs + (kc & 1) * PACKED32_CHUNK_BYTES;
      rescale_q8_to_xpack<false>(xsub + roff_bytes, xsub, (float *)scale, out_rows, 32);
      q8_leaf32(gu, acc, (const int8_t *)xsub, (const float *)(xsub + 8192), W, 128, INT8_NG, INT8_STEPS, flags);
      if (kc & 1) {
        release(xs, lk.x_prod, 1);
        px ^= 1;
      }
    } else {
      uint8_t *xs = (uint8_t *)x[px];
      px ^= 1;
      acquire_greater_equal(xs, lk.x_cons, 1);
      if (use32) {
        rescale_q8_to_xpack<false>(xs + roff_bytes, xs, (float *)scale, out_rows, 32);
        q8_leaf32(gu, acc, (const int8_t *)xs, (const float *)(xs + 8192), W, 128, INT8_NG, INT8_STEPS, flags);
      } else {
        rescale_q8_to_xpack<false>(xs, xs, (float *)scale, M, M);
        q8_leaf(gu, acc, (const int8_t *)xs, (const float *)(xs + 16384), W, INT8_NG, INT8_STEPS, flags);
      }
      release(xs, lk.x_prod, 1);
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

extern "C" __attribute__((noinline, minsize)) void zero_x(int32_t *p, int32_t n) { zero_int32(p, n); }

extern "C" __attribute__((noinline, minsize)) void make_pick(bf16 *pick) {
  zero_int32((int32_t *)pick, PICK_LANES * PICK_LANES / 2);
#pragma clang loop unroll(disable)
  for (int t = 0; t < PICK_LANES; t++)
    pick[PICK_LANES * t + 16 * (t >> 4) + 8 * (t & 1) + 2 * ((t >> 2) & 3) + ((t >> 1) & 1)] = bf16(PICK_SCALE);
}

extern "C" __attribute__((minsize)) void dqmm_q8_panel(int32_t *rtp, int32_t *x0, int32_t *x1, int32_t *q0, int32_t *q1,
                                                       int32_t *stage, int32_t *W_i, int32_t *acc_i, int32_t *scale_i,
                                                       int32_t *pick_i, int32_t *pp, int32_t x_prod, int32_t x_cons,
                                                       int32_t q_prod, int32_t q_cons, int32_t go) {
  static int left, cfg;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    cfg = ((volatile int32_t *)rtp)[RTP_IDX_CFG];
    left = ((volatile int32_t *)rtp)[RTP_IDX_UNITS];
  }
  const int word = cfg;
  const int k_chunks = word & ((1 << RTP_KC_BITS) - 1);
  const int out_rows = (word >> RTP_ROWS_SHIFT) & 0x7f;
  const int row_off = (word >> RTP_ROFF_SHIFT) & 0x3f;
  const int packed32 = (word >> RTP_PK32_SHIFT) & 1;
  const int glu = (word >> RTP_GLU_SHIFT) & 1;
  const int ybf = (word >> RTP_YBF_SHIFT) & 1;
  const int is_last = (--left == 0);
  aie::set_rounding(aie::rounding_mode::conv_even);
  int32_t *const x[2] = {x0, x1};
  int32_t *const qw[2] = {q0, q1};
  uint8_t *const W = (uint8_t *)W_i;
  bf16 *const gu = (bf16 *)(W + 24576); // [24576..32768), disjoint from W_STAGE [0..17408)
  float *const acc = (float *)acc_i;
  uint8_t *const st_u8 = (uint8_t *)stage;
  uint8 *const scale = (uint8 *)scale_i;
  const bf16 *const pick = (const bf16 *)pick_i;
  const Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod, (unsigned)q_cons};

  trace_sync0();
  if (ybf) {
    run_one_panel(x, qw, gu, acc, W, scale, pick, pp, lk, k_chunks, out_rows, row_off, packed32);
    if (!glu) {
      put_n64_ms(gu, out_rows * 2, is_last);
    } else {
      mx_glus_bf16(gu, GLU_TBL.v, (bf16 *)stage, out_rows);
      put_n64_ms(stage, out_rows, is_last);
    }
  } else if (!glu) {
#pragma clang loop unroll(disable)
    for (int sp = 0; sp < 4; ++sp) {
      run_one_panel(x, qw, gu, acc, W, scale, pick, pp, lk, k_chunks, out_rows, row_off, packed32);
      quant_sub32_rows(gu, 64, out_rows, st_u8, Q8_GRP_BYTES, sp * 64, st_u8 + 256, Q8_GRP_BYTES, 2 * sp);
      quant_sub32_rows(gu + 32, 64, out_rows, st_u8, Q8_GRP_BYTES, sp * 64 + 32, st_u8 + 256, Q8_GRP_BYTES, 2 * sp + 1);
    }
    put_q8_rows_ms(st_u8, out_rows, is_last);
  } else {
#pragma clang loop unroll(disable)
    for (int sp = 0; sp < 8; ++sp) {
      run_one_panel(x, qw, gu, acc, W, scale, pick, pp, lk, k_chunks, out_rows, row_off, packed32);
      mx_glus_bf16(gu, GLU_TBL.v, (bf16 *)W, out_rows);
      quant_sub32_rows((bf16 *)W, 32, out_rows, st_u8, Q8_GRP_BYTES, sp * 32, st_u8 + 256, Q8_GRP_BYTES, sp);
    }
    put_q8_rows_ms(st_u8, out_rows, is_last);
  }
  trace_sync1();
}
