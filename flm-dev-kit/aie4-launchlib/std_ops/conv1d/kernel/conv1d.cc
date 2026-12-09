//===- conv1d.cc - causal conv1d (+ SiLU), the channels of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_ROW_COUNT] rows of the W channels
// of this core. The core gets TAPS rows of w, then STATE_ROWS state rows and
// L x rows into a ring of RING row slots (all rows of a launch go through the
// ring: no once-only BD, a `rerun` works). It copies w to its w buffer. It
// sends L y rows, then the last STATE_ROWS input rows (the state of the next
// launch). The host writes the RTP word before it pushes the first BD: the
// kernel reads it after the w rows are there.
//
// The kernel does the x and y locks (iron/conv1d_design.py gives the lock
// values as arguments). pp[PP_IDX_RING] is the ring slot of the next input
// row, pp[PP_IDX_Y] is the next y slot. The numbers come from
// conv1d_params.hpp, which conv1d_design.py --header makes (read-only).
//
// Two rows are done in each step of the row loop, as four short loops over the 2 rows (the fp32
// rows stay in L1 between the loops). Peano does not software-pipeline one long fp32 chain (it
// had 41 cycles a vector, trace; a vector register file of 8 y registers is too small for the
// overlap), but it pipelines each short loop. Cycles a trip (a trip is a vector of a row, the first
// loop 2 rows; rc2: 2 vectors); the V slot bound is in brackets:
//
//   s  = sum_k w_k x_k                        cv_conv2 (asm)  8 [8]  (Peano: 13)
//   d  = 1 + 2^(-s log2 e)                    pass_d          2 [2]  (VEXP2.fp32: AIE4 has a vector exp2)
//   r0 = seed of 1 / d, c = 1 - d r0          pass_rc2        4 for 2 vectors (Peano with 1 vector: 4)
//   y  = bf16(s r0 (1 + c + c^2))             pass_r1y        3 [3]  (a cubic step: 1.3e-4 off)
//
// ACT (conv1d_params.hpp, from ACTIVATION in the config) is fixed at build time: ACT_SILU runs the 4 loops above,
// ACT_NONE runs only cv_conv2 and pass_cvt (y = bf16(s)). The loops of the other function are not in the object.
//
// No vector reciprocal: the seed is a bit trick (a 32-lane integer sub is two 16-lane ops, M slot).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "conv1d_params.hpp"

namespace conv1d {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf = aie::vector<float, VEC>;
using accf = aie::accum<accfloat, VEC>;

// 1 / d for d >= 1: a bit-trick seed (RCP_MAGIC - bits of d) and one cubic step. VEXP2 takes its input biased by
// EXP2_BIAS (the intrinsic adds it, the hardware op does not). A biased input below 2^9 gives 0 and above
// 2^10 gives inf (x86sim of VEXP2): s is clamped at S_MIN, so 2^t stays finite; a large s gives e = 0 by
// itself (silu is x there). The clamp is a max of s BEFORE the mac, not a min of t after it: Peano put a
// vmin_ge.fp32 and the vexp2.fp32 that reads its result in two neighbouring bundles, and the exp2 was wrong
// (cosine 0.77, HW 2026-11-09). A vmac.f in front of the vexp2.fp32 is safe (5 cycles apart).
constexpr int32_t RCP_MAGIC = 0x7EF311C7;
constexpr float NEG_LOG2E = -1.4426950408889634f;
constexpr float EXP2_BIAS = 895.001f;
constexpr float S_MIN = -44.0f; // 2^(44 log2 e) = 2^63.5 is finite; silu(s) for s < -44 is 0 in bf16

/// The arguments of cv_conv2 (kernel/asm/cv_conv2.s, made by kernel/asm/gen_conv_asm.py): the loop needs 8 pointers.
struct ConvArgs {
  float *s0, *s1;
  const bf16 *w, *x0, *x1, *x2, *x3, *x4;
};

/// The arguments of cv_conv2_d: 2 rows with arbitrary 4-tap pointers (used for TAPS == 4, DILATION > 1).
struct Conv2DArgs {
  float *s0, *s1;
  const bf16 *w;
  const bf16 *a0, *a1, *a2, *a3;
  const bf16 *b0, *b1, *b2, *b3;
};

/// s0, s1 = the conv of 2 rows (rows x0..x3 and x1..x4), fp32, n >= 12 trips of 32 channels. w is [n][TAPS][VEC].
/// Hand-scheduled, 8 cycles a trip (the V slot is full).
extern "C" void cv_conv2(const ConvArgs *a, int32_t n);
/// s0, s1 = the conv of 2 rows with independent 4-tap pointers a0..a3 and b0..b3, II = 8 (4.00 cyc/vec).
extern "C" void cv_conv2_d(const Conv2DArgs *a, int32_t n);
static_assert(W_MIN / VEC >= 12, "cv_conv2 has a prologue and an epilogue of about 3 trips");
static_assert(STEP_ROWS == 2, "rows2 and the y slots: 2 rows a step");

/// s = the conv of 1 row (rows x0..x3), fp32.
__attribute__((noinline)) void pass_conv1(float *restrict s, const bf16 *restrict x0, const bf16 *restrict x1,
                                          const bf16 *restrict x2, const bf16 *restrict x3,
                                          const bf16 *restrict w, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    accf acc = aie::mul(aie::load_v<VEC>(x0), aie::load_v<VEC>(w));
    acc = aie::mac(acc, aie::load_v<VEC>(x1), aie::load_v<VEC>(w + VEC));
    acc = aie::mac(acc, aie::load_v<VEC>(x2), aie::load_v<VEC>(w + 2 * VEC));
    acc = aie::mac(acc, aie::load_v<VEC>(x3), aie::load_v<VEC>(w + 3 * VEC));
    aie::store_v(s, acc.to_vector<float>());
    x0 += VEC; x1 += VEC; x2 += VEC; x3 += VEC;
    w += 4 * VEC;
    s += VEC;
  }
}

/// s = the conv of 1 row for general TAPS != 4, fp32.
__attribute__((noinline)) static void pass_conv1_gen(float *restrict s, const bf16 *const *xp,
                                                     const bf16 *restrict w, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    accf acc = aie::mul(aie::load_v<VEC>(xp[0] + i * VEC), aie::load_v<VEC>(w));
#pragma clang loop unroll(full)
    for (int k = 1; k < TAPS; k++)
      acc = aie::mac(acc, aie::load_v<VEC>(xp[k] + i * VEC), aie::load_v<VEC>(w + k * VEC));
    aie::store_v(s + i * VEC, acc.to_vector<float>());
    w += TAPS * VEC;
  }
}

/// y = bf16(s), n vectors (ACT_NONE).
__attribute__((noinline)) static void pass_cvt(bf16 *restrict y, const float *restrict s, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    accf a;
    a.from_vector(aie::load_v<VEC>(s));
    aie::store_v(y, a.to_vector<bf16>());
    s += VEC;
    y += VEC;
  }
}

/// d = 1 + 2^(-s log2 e), n vectors.
__attribute__((noinline)) static void pass_d(float *restrict d, const float *restrict s, int n) {
  accf bias, one;
  bias.from_vector(aie::broadcast<float, VEC>(EXP2_BIAS));
  one.from_vector(aie::broadcast<float, VEC>(1.0f));
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    const vf sv = aie::max(aie::load_v<VEC>(s), S_MIN);
    const vf t = aie::mac(bias, sv, NEG_LOG2E).to_vector<float>();
    const accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
    aie::store_v(d, aie::add(e, one).to_vector<float>());
    s += VEC;
    d += VEC;
  }
}

/// r0 = seed of 1 / d, c = 1 - d r0, n vectors.
__attribute__((noinline)) static void pass_rc(float *restrict r0, float *restrict c, const float *restrict d, int n) {
  const aie::vector<int32_t, VEC> magic = aie::broadcast<int32_t, VEC>(RCP_MAGIC);
  accf one;
  one.from_vector(aie::broadcast<float, VEC>(1.0f));
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    const vf dv = aie::load_v<VEC>(d);
    const vf r = aie::sub(magic, dv.cast_to<int32_t>()).cast_to<float>();
    aie::store_v(r0, r);
    aie::store_v(c, aie::msc(one, dv, r).to_vector<float>());
    d += VEC;
    r0 += VEC;
    c += VEC;
  }
}

/// The same as pass_rc, 2 vectors a trip, n trips (2 n vectors): the 2 vectors do not share a register, so Peano
/// overlaps the trips (2 cycles a vector against 4 with one vector a trip: a vector register is live for more than
/// the trip length, and the 32-lane integer sub is two 16-lane ops).
__attribute__((noinline)) static void pass_rc2(float *restrict r0, float *restrict c, const float *restrict d, int n) {
  const aie::vector<int32_t, VEC> magic = aie::broadcast<int32_t, VEC>(RCP_MAGIC);
  accf one;
  one.from_vector(aie::broadcast<float, VEC>(1.0f));
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    const vf da = aie::load_v<VEC>(d);
    const vf db = aie::load_v<VEC>(d + VEC);
    const vf ra = aie::sub(magic, da.cast_to<int32_t>()).cast_to<float>();
    const vf rb = aie::sub(magic, db.cast_to<int32_t>()).cast_to<float>();
    aie::store_v(r0, ra);
    aie::store_v(r0 + VEC, rb);
    aie::store_v(c, aie::msc(one, da, ra).to_vector<float>());
    aie::store_v(c + VEC, aie::msc(one, db, rb).to_vector<float>());
    d += 2 * VEC;
    r0 += 2 * VEC;
    c += 2 * VEC;
  }
}

/// Hand-scheduled fused reciprocal + SiLU + bf16 store (kernel/asm/rcy_bf16.s): 2 npairs vectors at 5.00 cyc/vec.
extern "C" void rcy_bf16(const float *s, const float *d, bf16 *y, int32_t npairs);

/// y = bf16(s r0 (1 + c + c^2)), n vectors.
__attribute__((noinline)) static void pass_r1y(bf16 *restrict y, const float *restrict s, const float *restrict r0,
                                        const float *restrict c, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    const vf cv = aie::load_v<VEC>(c);
    accf q;
    q.from_vector(cv);
    q = aie::mac(q, cv, cv);
    const vf rv = aie::load_v<VEC>(r0);
    accf ra;
    ra.from_vector(rv);
    const vf r = aie::mac(ra, rv, q.to_vector<float>()).to_vector<float>();
    aie::store_v(y, aie::mul(aie::load_v<VEC>(s), r).to_vector<bf16>());
    c += VEC;
    r0 += VEC;
    s += VEC;
    y += VEC;
  }
}

/// y = x for one row.
__attribute__((noinline)) void copy_row(bf16 *restrict y, const bf16 *restrict x, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    aie::store_v(y, aie::load_v<VEC>(x));
    x += VEC;
    y += VEC;
  }
}

/// Transpose 4 linear tap rows w0..w3 ([TAPS][W]) into w ([W / VEC][TAPS][VEC]).
__attribute__((noinline)) static void transpose_w(bf16 *restrict w, const bf16 *restrict w0, const bf16 *restrict w1,
                                                  const bf16 *restrict w2, const bf16 *restrict w3, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    aie::store_v(w, aie::load_v<VEC>(w0));
    aie::store_v(w + VEC, aie::load_v<VEC>(w1));
    aie::store_v(w + 2 * VEC, aie::load_v<VEC>(w2));
    aie::store_v(w + 3 * VEC, aie::load_v<VEC>(w3));
    w0 += VEC;
    w1 += VEC;
    w2 += VEC;
    w3 += VEC;
    w += 4 * VEC;
  }
}

/// Transpose TAPS linear tap rows ([TAPS][W]) into w ([W / VEC][TAPS][VEC]) for general TAPS != 4.
__attribute__((noinline)) static void transpose_w_gen(bf16 *restrict w, const bf16 *const *wp, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
#pragma clang loop unroll(full)
    for (int k = 0; k < TAPS; k++)
      aie::store_v(w + k * VEC, aie::load_v<VEC>(wp[k] + i * VEC));
    w += TAPS * VEC;
  }
}

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned x_prod, x_cons, y_prod, y_cons;
};

/// The buffers of a core: the x ring, the Y_SLOTS y slots (side by side, W apart), and the fp32 rows of 2 rows.
struct Rows {
  bf16 *ring;
  bf16 *st;
  bf16 *y;
  float *s, *d, *r0, *c;
  int32_t *pp;
  const Locks &lk;
  int W;
  int v_save;

  /// Input row i of this launch (0 is the first state row).
  const bf16 *x(int i) const { return slot(pp[PP_IDX_RING] + i); }

  /// The ring slot k (mod RING).
  const bf16 *slot(unsigned k) const { return ring + k % RING * W_MAX; }

  /// Wait for `n` free y slots (they are free in turn).
  bf16 *y_get(int n) const {
    acquire_greater_equal(y, lk.y_prod, n);
    return y + pp[PP_IDX_Y] * W;
  }

  /// Send `n` y slots.
  void y_put(int n) const {
    release(y, lk.y_cons, n);
    pp[PP_IDX_Y] = (pp[PP_IDX_Y] + n) & (Y_SLOTS - 1);
  }
};

/// The rows t and t + 1 (2 y rows side by side in y slots 0..1 or 2..3: pp[PP_IDX_Y] is even).
void rows2(const Rows &rows, const bf16 *restrict w, int t) {
  const int n = rows.W / VEC;
  const unsigned k = rows.pp[PP_IDX_RING] + t; // the ring slot of the row t
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 2);
  if constexpr (TAPS == 4 && DILATION == 1) {
    const ConvArgs args{rows.s, rows.s + rows.W, w, rows.slot(k), rows.slot(k + 1), rows.slot(k + 2), rows.slot(k + 3),
                        rows.slot(k + 4)};
    cv_conv2(&args, n);
  } else if constexpr (TAPS == 4) {
    const Conv2DArgs args{rows.s, rows.s + rows.W, w,
                          rows.slot(k), rows.slot(k + DILATION), rows.slot(k + 2 * DILATION), rows.slot(k + 3 * DILATION),
                          rows.slot(k + 1), rows.slot(k + 1 + DILATION), rows.slot(k + 1 + 2 * DILATION),
                          rows.slot(k + 1 + 3 * DILATION)};
    cv_conv2_d(&args, n);
  } else {
    const bf16 *xa[TAPS], *xb[TAPS];
    for (int tap = 0; tap < TAPS; tap++) {
      xa[tap] = rows.slot(k + tap * DILATION);
      xb[tap] = rows.slot(k + 1 + tap * DILATION);
    }
    pass_conv1_gen(rows.s, xa, w, n);
    pass_conv1_gen(rows.s + rows.W, xb, w, n);
  }
  if (rows.v_save == t + 1 || rows.v_save == t + 2)
    for (int j = 0; j < STATE_ROWS; j++)
      copy_row(rows.st + j * rows.W, rows.x(rows.v_save + j), n);
  release(rows.ring, rows.lk.x_prod, 2); // rows t, t + 1 are in no later window
  if constexpr (ACT == ACT_SILU) {
    pass_d(rows.d, rows.s, 2 * n);
    rcy_bf16(rows.s, rows.d, rows.y_get(2), n);
  } else {
    pass_cvt(rows.y_get(2), rows.s, 2 * n);
  }
  rows.y_put(2);
}

/// The row t.
void rows1(const Rows &rows, const bf16 *restrict w, int t) {
  const int n = rows.W / VEC;
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
  if constexpr (TAPS == 4) {
    pass_conv1(rows.s, rows.x(t), rows.x(t + DILATION), rows.x(t + 2 * DILATION), rows.x(t + 3 * DILATION), w, n);
  } else {
    const bf16 *xp[TAPS];
    for (int tap = 0; tap < TAPS; tap++)
      xp[tap] = rows.x(t + tap * DILATION);
    pass_conv1_gen(rows.s, xp, w, n);
  }
  if (rows.v_save == t + 1)
    for (int j = 0; j < STATE_ROWS; j++)
      copy_row(rows.st + j * rows.W, rows.x(rows.v_save + j), n);
  release(rows.ring, rows.lk.x_prod, 1);
  if constexpr (ACT == ACT_SILU) {
    pass_d(rows.d, rows.s, n);
    pass_rc(rows.r0, rows.c, rows.d, n);
    pass_r1y(rows.y_get(1), rows.s, rows.r0, rows.c, n);
  } else {
    pass_cvt(rows.y_get(1), rows.s, n);
  }
  rows.y_put(1);
}

/// One launch.
void conv_launch(Rows &rows, bf16 *restrict w, const int32_t *rtp) {
  const Locks &lk = rows.lk;
  // w: the first TAPS rows of the ring arrive linearly ([TAPS][W]) and transpose into [W / VEC][TAPS][VEC].
  acquire_greater_equal(rows.ring, lk.x_cons, TAPS);
  if constexpr (TAPS == 4) {
    transpose_w(w, rows.x(0), rows.x(1), rows.x(2), rows.x(3), rows.W / VEC);
  } else {
    const bf16 *wp[TAPS];
    for (int tap = 0; tap < TAPS; tap++)
      wp[tap] = rows.x(tap);
    transpose_w_gen(w, wp, rows.W / VEC);
  }
  release(rows.ring, lk.x_prod, TAPS);
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + TAPS) % RING;
  const int L = rtp[RTP_IDX_ROW_COUNT], V = rtp[RTP_IDX_VALID];
  rows.v_save = V < L ? V : -1;
  acquire_greater_equal(rows.ring, lk.x_cons, STATE_ROWS);

  int t = 0;
  if ((rows.pp[PP_IDX_Y] & 1) && L > 0) // align to an even y slot (0 or 2) before rows2
    rows1(rows, w, t++);
  for (; t + 1 < L; t += 2)
    rows2(rows, w, t);
  if (t < L)
    rows1(rows, w, t);

  // The last STATE_ROWS input rows go out as the state of the next launch.
  for (int j = 0; j < STATE_ROWS; j++) {
    copy_row(rows.y_get(1), V < L ? rows.st + j * rows.W : rows.x(L + j), rows.W / VEC);
    rows.y_put(1);
    release(rows.ring, lk.x_prod, 1);
  }
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + L + STATE_ROWS) % RING;
}

} // namespace conv1d

/// pp[0 .. n) = 0. The core calls it one time, before its launch loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core: rtp[RTP_IDX_ROW_COUNT] rows of W channels.
extern "C" void conv1d_core(bfloat16 *ring, bfloat16 *w, bfloat16 *st, bfloat16 *y, float *s, float *d, float *r0,
                            float *c, const int32_t *rtp, int32_t *pp, int32_t W, int32_t x_prod, int32_t x_cons,
                            int32_t y_prod, int32_t y_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const conv1d::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)y_prod, (unsigned)y_cons};
  conv1d::Rows rows{ring, st, y, s, d, r0, c, pp, lk, W, -1};
  trace_sync0();
  conv1d::conv_launch(rows, w, rtp);
  trace_sync1();
}
