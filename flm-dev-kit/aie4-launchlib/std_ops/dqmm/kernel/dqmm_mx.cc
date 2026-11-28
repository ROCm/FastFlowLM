//===- dqmm_mx.cc - dqmm_mxint8: Q4_K -> MXINT8 convert + MX MMAC leaf, one panel a call -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one panel: y[L block x 64] = x W^T. For each K chunk: convert the Q4_K chunk once to MXINT8 W36
// ([step 4][n 64][2 units of 36 B]), then the asm leaf mx_leaf (kernel/asm/mx_leaf.s) adds x W^T into the fp32 sums
// of each M tile (64 rows, in L1). The last chunk writes y as MX36 rows of 72 B (2 units of 36 B) from the fp32 sums
// (GLU: h = bf16(bf16(silu(g)) u), the row is [h36][h36]: the shim writes both halves to one place).
// Convert: w = fp32((128 + q) a + (c - 128 a)), a = bf16(S s), c = bf16(M m), then the HW quantize per 32 k of a row.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "dqmm_mx_params.hpp"

typedef bfloat16 bf16;
using namespace dqmm_mx;

extern "C" void mx_leaf(float *acc, const int8_t *x, const int8_t *w, int chunks, int first, int load, int store);
// 32 rows, one chunk, no load (kernel/asm/mx_leaf32.s): x of the chunk at x, [step 4][row 32][72 B] with a 4608 B step pitch.
extern "C" void mx_leaf32(float *acc, const int8_t *x, const int8_t *w, int chunks, int first, int load, int store);

namespace {

struct Locks {
  unsigned x_prod, x_cons, q_prod, q_cons, y_prod, y_cons;
};

#include "dqmm_mx_cvt.hpp"

// A 32-row tile (RTP M tiles 0): an x slot holds 2 chunks, [step 4][chunk 2][row 32][72 B]; chunk 1 starts at this byte.
constexpr int HALF_ROWS = M / 2, HALF_X_BYTES = HALF_ROWS * STEP_WORDS * 4;

/// One M tile (rows 64 or 32): the fp32 sums -> MX36 rows (72 B a row).
__attribute__((noinline)) void plain_tile(const v64accfloat *restrict acc, int8_t *restrict y, int rows) {
  v64mxint8_ebs32_unaligned *out = (v64mxint8_ebs32_unaligned *)y;
  fifo_state_t fs;
  fifo_st_reset(fs);
  // 4 loads before 4 pushes hide the load latency (1 row a trip took 14 cycles).
#pragma clang loop min_iteration_count(HALF_ROWS / 4)
  for (int r = 0; r < rows; r += 4) {
    const v64accfloat a0 = acc[r], a1 = acc[r + 1], a2 = acc[r + 2], a3 = acc[r + 3];
    fifo_st_push_conv_v64mxint8_ebs32(out, a0, fs);
    fifo_st_push_conv_v64mxint8_ebs32(out, a1, fs);
    fifo_st_push_conv_v64mxint8_ebs32(out, a2, fs);
    fifo_st_push_conv_v64mxint8_ebs32(out, a3, fs);
  }
  fifo_st_flush(out, fs);
}

/// 32 rows of fp32 sums -> bf16 rows of 64 (RNE), 4 KiB: half of a 64-row tile (the y slot holds 4608 B).
__attribute__((noinline)) void bf16_half(const v64accfloat *restrict acc, bf16 *restrict y) {
#pragma clang loop min_iteration_count(HALF_ROWS)
  for (int r = 0; r < HALF_ROWS; r++)
    aie::store_v(y + r * N_TILE, aie::accum<accfloat, N_TILE>(acc[r]).to_vector<bf16>());
}

/// One panel: k_chunks chunks against m_tiles M tiles (0: one tile of 32 rows, an even chunk count). The x and q slots of
/// the next transfer are words of pp (any chunk count).
__attribute__((noinline)) void panel(int8_t *const x[2], uint8 *const qw[2], int8_t *const y[2], uint8 *restrict W,
                                     float *restrict acc, uint8 *restrict scale, const bf16 *restrict pick,
                                     int32_t *restrict pp, const Locks &lk, int k_chunks, int m_tiles, bool glu, bool ybf) {
  int pq = pp[PP_IDX_Q], px = pp[PP_IDX_X];
  const bool half = m_tiles == 0;
  const int tiles = half ? 1 : m_tiles, rows = half ? HALF_ROWS : M;
  for (int kc = 0; kc < k_chunks; kc++) {
    uint8 *q = qw[pq];
    pq ^= 1;
    acquire_greater_equal(q, lk.q_cons, 1);
    convert_chunk(W, q, scale, pick);
    release(q, lk.q_prod, 1);
    for (int mt = 0; mt < tiles; mt++) {
      int8_t *xs = x[px];
      float *pacc = acc + mt * M * N_TILE;
      // One M tile: the sums stay in the accumulator registers over the chunks (mx_scales keeps them).
      const bool regs = tiles == 1, last = kc == k_chunks - 1;
      if (half) { // the x slot of 2 chunks: take it at the even chunk, free it after the odd chunk
        if (!(kc & 1))
          acquire_greater_equal(xs, lk.x_cons, 1);
        mx_leaf32(pacc, xs + (kc & 1) * HALF_X_BYTES, (const int8_t *)W, 1, kc == 0, 0, last);
        if (kc & 1) {
          release(xs, lk.x_prod, 1);
          px ^= 1;
        }
      } else {
        px ^= 1;
        acquire_greater_equal(xs, lk.x_cons, 1);
        mx_leaf(pacc, xs, (const int8_t *)W, 1, kc == 0, !regs && kc != 0, !regs || last);
        release(xs, lk.x_prod, 1);
      }
      if (!last)
        continue;
      if (ybf) { // bf16 y: a slot a 32-row half; the mem tile joins 2 halves to a tile
        for (int h = 0; h < rows; h += HALF_ROWS) {
          int8_t *ys = y[pp[PP_IDX_Y]];
          acquire_greater_equal(ys, lk.y_prod, 1);
          bf16_half((const v64accfloat *)pacc + h, (bf16 *)ys);
          release(ys, lk.y_cons, 1);
          pp[PP_IDX_Y] ^= 1;
        }
        continue;
      }
      int8_t *ys = y[pp[PP_IDX_Y]];
      acquire_greater_equal(ys, lk.y_prod, 1);
      if (glu)
        mx_glu((const float *)pacc, GLU_TBL.v, ys, rows);
      else
        plain_tile((const v64accfloat *)pacc, ys, rows);
      release(ys, lk.y_cons, 1);
      pp[PP_IDX_Y] ^= 1;
    }
  }
  pp[PP_IDX_Q] = pq;
  pp[PP_IDX_X] = px;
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

/// The picker rows of mx_scales in the order of use: row t = ((h 4 + s) 2 + g) 2 + c picks lane 16 h + 8 c + 2 s + g.
/// Vector zero, then one scalar a row (the optnone scalar form took 43.6k cycles at each core start).
extern "C" __attribute__((noinline)) void make_pick(bf16 *pick) {
  for (int t = 0; t < PICK_LANES; t++)
    aie::store_v(pick + PICK_LANES * t, aie::zeros<bf16, PICK_LANES>());
  for (int t = 0; t < PICK_LANES; t++)
    pick[PICK_LANES * t + 16 * (t >> 4) + 8 * (t & 1) + 2 * ((t >> 2) & 3) + ((t >> 1) & 1)] = bf16(PICK_SCALE);
}

/// One panel. RTP word: k_chunks (RTP_KC_BITS bits) | m_tiles << RTP_MT_SHIFT (0: one 32-row tile) | glu << RTP_GLU_SHIFT |
/// bf16 y << RTP_YBF_SHIFT | panels << RTP_PANELS_SHIFT.
extern "C" void dqmm_mx_panel(int32_t *rtp, int8_t *x0, int8_t *x1, uint8 *q0, uint8 *q1, int8_t *y0, int8_t *y1, uint8 *W,
                              float *acc, uint8 *scale, bf16 *pick, int32_t *pp, int32_t x_prod, int32_t x_cons,
                              int32_t q_prod, int32_t q_cons, int32_t y_prod, int32_t y_cons, int32_t go) {
  static int left, k_chunks, m_tiles, glu, ybf;
  while (left == 0) {
    acquire_greater_equal(rtp, go, 1);
    const int word = ((volatile int32_t *)rtp)[0];
    k_chunks = word & ((1 << RTP_KC_BITS) - 1), m_tiles = (word >> RTP_MT_SHIFT) & 3, glu = (word >> RTP_GLU_SHIFT) & 1;
    ybf = (word >> RTP_YBF_SHIFT) & 1;
    left = (unsigned)word >> RTP_PANELS_SHIFT;
  }
  left--;
  aie::set_rounding(aie::rounding_mode::conv_even);
  int8_t *const x[2] = {x0, x1};
  uint8 *const qw[2] = {q0, q1};
  int8_t *const y[2] = {y0, y1};
  const Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)q_prod, (unsigned)q_cons, (unsigned)y_prod, (unsigned)y_cons};
  trace_sync0();
  panel(x, qw, y, W, acc, scale, pick, pp, lk, k_chunks, m_tiles, glu != 0, ybf != 0);
  trace_sync1();
}
