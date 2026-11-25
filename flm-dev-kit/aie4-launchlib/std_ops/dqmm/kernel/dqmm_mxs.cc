//===- dqmm_mxs.cc - dqmm_mxint8 / dqmm_mxs: convert a panel part once, then the MX MMAC leaf over each L block -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call of dqmm_mxs_panel is one panel (64 output features) of the group. Phase 1: convert the `fill` Q4_K chunks of this core
// (they come in the Q4_K / x slots) to W36 and send them to the mem tile. Phase 2: for each of the `lb` L blocks of this core, the
// mem tile sends x (Q4_K / x slots) and the panel W36 (W slots) chunk by chunk; the asm leaf mx_leafs keeps the fp32 sums in the
// accumulator registers over the K chunks and writes bf16 y at the last chunk; then y becomes MX36 rows of 72 B in place
// (GLU: h = bf16(bf16(silu(g)) u), the row is [h36][h36]: the shim writes both halves to one place).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_mxs_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_mxs;

extern "C" void mx_leafs(bf16 *y, const int8_t *x, const int8_t *w, int chunks, int first, int last);

namespace {

#include "dqmm_mx_cvt.hpp"

// The sigmoid as dqmm: e = 2^(-|g| log2 e), r = 1 / (1 + e) by one Newton step (rel err 0.35 %, below MX int8; -10 % GLU time) from a linear guess.
constexpr float NEG_LOG2E = -1.4426950408889634f, RCP_C0 = 24.0f / 17.0f, RCP_C1 = 8.0f / 17.0f;
constexpr int RCP_STEPS = 1, GLU_HALF = N_TILE / 2, GLU_ROWS = 4;

/// In place: y [row][g 32 | u 32] bf16 -> MX36 rows [h36][h36] of 72 B (row r ends at 72 (r + 1), before row r + 1 at 128 (r + 1)).
__attribute__((noinline)) void glu_rows(bf16 *y) {
  v64mxint8_ebs32_unaligned *out = (v64mxint8_ebs32_unaligned *)y;
  fifo_state_t fs;
  fifo_st_reset(fs);
  using vf = aie::vector<float, GLU_HALF>;
  const vf two = aie::broadcast<float, GLU_HALF>(2.0f);
  const vf c0 = aie::broadcast<float, GLU_HALF>(RCP_C0);
  const vf k_neg = aie::broadcast<float, GLU_HALF>(NEG_LOG2E);
  const vf k_pos = aie::broadcast<float, GLU_HALF>(-NEG_LOG2E);
#pragma clang loop min_iteration_count(L_BLOCK / GLU_ROWS)
  for (int r0 = 0; r0 < L_BLOCK; r0 += GLU_ROWS) {
    vf gf[GLU_ROWS], e[GLU_ROWS], d[GLU_ROWS], rv[GLU_ROWS];
    aie::vector<bf16, GLU_HALF> u[GLU_ROWS];
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      aie::vector<bf16, N_TILE> row = aie::load_v<N_TILE>(y + (r0 + i) * N_TILE);
      aie::accum<accfloat, GLU_HALF> ga;
      ga.from_vector(row.extract<GLU_HALF>(0));
      gf[i] = ga.to_vector<float>();
      u[i] = row.extract<GLU_HALF>(1);
    }
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++)
      e[i] = aie::exp2<float>(aie::min(aie::mul(gf[i], k_neg).to_vector<float>(), aie::mul(gf[i], k_pos).to_vector<float>()));
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      d[i] = aie::add(e[i], 1.0f);
      aie::accum<accfloat, GLU_HALF> ra(c0);
      rv[i] = aie::msc(ra, d[i], RCP_C1).to_vector<float>();
    }
#pragma unroll
    for (int it = 0; it < RCP_STEPS; it++) {
#pragma unroll
      for (int i = 0; i < GLU_ROWS; i++) {
        aie::accum<accfloat, GLU_HALF> t(two);
        vf tv = aie::msc(t, d[i], rv[i]).to_vector<float>();
        rv[i] = aie::mul(rv[i], tv).to_vector<float>();
      }
    }
#pragma unroll
    for (int i = 0; i < GLU_ROWS; i++) {
      vf er = aie::mul(e[i], rv[i]).to_vector<float>();
      vf sig = aie::select(rv[i], er, aie::lt(gf[i], 0.0f));
      aie::vector<bf16, GLU_HALF> s = aie::mul(gf[i], sig).to_vector<bf16>();
      const aie::vector<bf16, GLU_HALF> h = aie::mul(s, u[i]).to_vector<bf16>();
      aie::accum<accfloat, N_TILE> hh;
      hh.from_vector(aie::concat(h, h));
      fifo_st_push_conv_v64mxint8_ebs32(out, hh.to_native(), fs);
    }
  }
  fifo_st_flush(out, fs);
}

/// In place: y [row][64] bf16 -> MX36 rows of 72 B (row r ends at 72 (r + 1), before row r + 1 at 128 (r + 1)).
__attribute__((noinline)) void mx_rows(bf16 *y) {
  v64mxint8_ebs32_unaligned *out = (v64mxint8_ebs32_unaligned *)y;
  fifo_state_t fs;
  fifo_st_reset(fs);
  // 4 rows a step: the loads and converts of the rows overlap (1 row a step: about 12 cyc a row).
#pragma clang loop min_iteration_count(L_BLOCK / 4)
  for (int r = 0; r < L_BLOCK; r += 4) {
    aie::accum<accfloat, N_TILE> a[4];
#pragma unroll
    for (int i = 0; i < 4; i++)
      a[i].from_vector(aie::load_v<N_TILE>(y + (r + i) * N_TILE));
#pragma unroll
    for (int i = 0; i < 4; i++)
      fifo_st_push_conv_v64mxint8_ebs32(out, a[i].to_native(), fs);
  }
  fifo_st_flush(out, fs);
}

// Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) void trace_sync0() { event0(); }
__attribute__((noinline)) void trace_sync1() { event1(); }

} // namespace

/// pp[0 .. n) = 0. The core calls it one time, before its loop.
extern "C" __attribute__((optnone, noinline)) void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The picker matrix of chunk_scales (one time).
extern "C" __attribute__((optnone, noinline)) void make_pick(bf16 *pick) {
  for (int t = 0; t < PICK_LANES; t++)
    for (int i = 0; i < PICK_LANES; i++)
      pick[PICK_LANES * t + i] = i == t ? bf16(PICK_SCALE) : bf16(0.0f);
}

/// One panel. RTP word 0: fill | lb << RTP_LB_SHIFT | glu << RTP_GLU_SHIFT | K chunks << RTP_KC_SHIFT; word 1: panels of the call.
extern "C" void dqmm_mxs_panel(int32_t *rtp, int8_t *qx0, int8_t *qx1, int8_t *w0, int8_t *w1, uint8 *o0, uint8 *o1, bf16 *y,
                               uint8 *scale, bf16 *pick, int32_t *pp, int32_t qx_prod, int32_t qx_cons, int32_t w_prod,
                               int32_t w_cons, int32_t o_prod, int32_t o_cons, int32_t y_prod, int32_t y_cons, int32_t go) {
  static int left, fill, lb, glu, kc;
  static bool hold_o; // an odd fill: the call keeps one unit of `o free` (the ring restarts at slot fill & 1 each panel)
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    const int32_t word = ((volatile int32_t *)rtp)[RTP_IDX_PARAMS], panels = ((volatile int32_t *)rtp)[RTP_IDX_PANELS];
    fill = word & ((1 << RTP_FILL_BITS) - 1);
    lb = (word >> RTP_LB_SHIFT) & 7;
    glu = (word >> RTP_GLU_SHIFT) & 1;
    kc = (unsigned)word >> RTP_KC_SHIFT;
    left = panels;
    hold_o = (fill & 1) != 0;
    if (left > 0 && hold_o)
      acquire_greater_equal(o0, o_prod, 1);
  }
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  int8_t *const qx[2] = {qx0, qx1};
  int8_t *const w[2] = {w0, w1};
  int pq = pp[PP_IDX_QX], pw = pp[PP_IDX_W];
  const int head = F_MAX - fill; // the core ring starts at O_head: the out slot of fill i is (head + i) mod 2
  for (int i = 0; i < fill; i++) {
    uint8 *o = ((head + i) & 1) ? o1 : o0;
    uint8 *q = (uint8 *)qx[pq];
    acquire_greater_equal(q, qx_cons, 1);
    acquire_greater_equal(o, o_prod, 1);
    convert_chunk(o, q, scale, pick);
    release(q, qx_prod, 1);
    release(o, o_cons, 1);
    pq ^= 1;
  }
  for (int s = 0; s < lb; s++) {
    for (int c = 0; c < kc; c++) {
      int8_t *xs = qx[pq], *ws = w[pw];
      acquire_greater_equal(ws, w_cons, 1);
      acquire_greater_equal(xs, qx_cons, 1);
      const int last = c == kc - 1;
      if (last)
        acquire_greater_equal(y, y_prod, 1);
      mx_leafs(y, xs, ws, 1, c == 0, last);
      release(ws, w_prod, 1);
      release(xs, qx_prod, 1);
      pq ^= 1;
      pw ^= 1;
    }
    if (glu)
      glu_rows(y);
    else
      mx_rows(y);
    release(y, y_cons, 1);
  }
  pp[PP_IDX_QX] = pq;
  pp[PP_IDX_W] = pw;
  trace_sync1();
  if (--left == 0 && hold_o)
    release(o0, o_prod, 1);
}
