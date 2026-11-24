//===- conv1d_mxint8.cc - causal conv1d (+ SiLU), MXINT8 y, the channels of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_ROW_COUNT] rows of the W channels of this core. The core gets TAPS rows
// of w, then STATE_ROWS state rows and L x rows into a ring of RING row slots (no once-only BD: a `rerun` works).
// It copies w to its w buffer. On its output stream it sends L y rows in MXINT8 (W / 32 blocks of 33 B each), then
// the last STATE_ROWS input rows (the state of the next launch) as 2 pieces a row (iron/conv1d_mxint8_design.py).
// The host writes the RTP word before it pushes the first BD: the kernel reads it after the w rows are there.
//
// The kernel does the x locks (the design gives the lock values as arguments). The output stream has no lock.
// pp[PP_IDX_RING] is the ring slot of the next input row. The numbers come from conv1d_mxint8_params.hpp.
//
// Two rows are done in each step of the row loop, as three short loops over the 2 rows (the fp32 rows stay in L1
// between the loops; the same operations as conv1d, the last two loops of conv1d are one loop here):
//
//   s  = sum_k w_k x_k                        cv_conv2 (asm)
//   d  = 1 + 2^(-s log2 e)                    pass_d
//   r0 = seed of 1 / d, c = 1 - d r0,
//   y  = MX(bf16(s r0 (1 + c + c^2)))         rcy_put (asm): the stream port converts fp32 to MXINT8
//
// y is rounded to bf16 before the MXINT8 conversion: y = quantize(the y of conv1d), bit for bit.
// ACT_NONE runs only cv_conv2 and pass_cvt_mx (y = MX(bf16(s))).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "conv1d_mxint8_params.hpp"

namespace conv1d_mxint8 {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf = aie::vector<float, VEC>;
using accf = aie::accum<accfloat, VEC>;

// 1 / d for d >= 1: a bit-trick seed (0x7EF311C7 - bits of d) and one cubic step. VEXP2 takes its input biased by
// EXP2_BIAS (the intrinsic adds it, the hardware op does not). A biased input below 2^9 gives 0 and above
// 2^10 gives inf (x86sim of VEXP2): s is clamped at S_MIN, so 2^t stays finite; a large s gives e = 0 by
// itself (silu is x there). The clamp is a max of s BEFORE the mac, not a min of t after it: Peano put a
// vmin_ge.fp32 and the vexp2.fp32 that reads its result in two neighbouring bundles, and the exp2 was wrong
// (cosine 0.77, HW 2026-11-09). A vmac.f in front of the vexp2.fp32 is safe (5 cycles apart).
constexpr float NEG_LOG2E = -1.4426950408889634f;
constexpr float EXP2_BIAS = 895.001f;
constexpr float S_MIN = -44.0f; // 2^(44 log2 e) = 2^63.5 is finite; silu(s) for s < -44 is 0 in bf16

/// The arguments of cv_conv2 (kernel/asm/cv_conv2.s, made by kernel/asm/gen_conv_asm.py): the loop needs 8 pointers.
struct ConvArgs {
  float *s0, *s1;
  const bf16 *w, *x0, *x1, *x2, *x3, *x4;
};

/// s0, s1 = the conv of 2 rows (rows x0..x3 and x1..x4), fp32, n >= 12 trips of 32 channels. w is [n][TAPS][VEC].
/// Hand-scheduled, 8 cycles a trip (the V slot is full). The same operations in the same order as the C loop it
/// replaced (mul, then 3 macs a row; the C is in the docstring of kernel/asm/gen_conv_asm.py): bit for bit the
/// same result (same y hash on HW). Peano's loop was 13 cycles a trip.
extern "C" void cv_conv2(const ConvArgs *a, int32_t n);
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

/// y = MX(bf16(s r0 (1 + c + c^2))) with r0 = the seed of 1 / d (0x7EF311C7 - bits of d), c = 1 - d r0, n vectors,
/// on the output stream (one 33 B block a vector). Hand-scheduled (kernel/asm/rcy_put.s, made by
/// kernel/asm/gen_rcy_asm.py): 6 cycles a vector, the port rate. The same instructions, operand order and config
/// words as the old Peano loops (rc, rc2, r1y), so the same bits:
///   r0 = (magic - d.cast<int32>).cast<float>; c = msc(1, d, r0); q = mac(c, c, c); r = mac(r0, r0, q);
///   put_ms_v32mxint8_ebs32(fp32(bf16(mul(s, r))), 0)
extern "C" void rcy_put(const float *s, const float *d, int32_t n);
static_assert(W_MIN / VEC >= 6, "rcy_put has a prologue and an epilogue of 5 vectors");

/// y = MX(bf16(s)), n vectors, on the output stream (ACT_NONE).
__attribute__((noinline)) static void pass_cvt_mx(const float *restrict s, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    accf a, y;
    a.from_vector(aie::load_v<VEC>(s));
    y.from_vector(a.to_vector<bf16>());
    put_ms_v32mxint8_ebs32((v32accfloat)y, 0);
    s += VEC;
  }
}

/// n 32-bit words from p (4 B aligned) on the output stream.
__attribute__((noinline)) static void put_words(const int32_t *p, int n) {
  int i = 0;
  for (; i + 16 <= n; i += 16)
    put_ms((v16int32)aie::load_unaligned_v<16>(p + i), 0);
  for (; i < n; i++)
    put_ms(p[i], 0);
}

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned x_prod, x_cons;
};

/// The buffers of a core: the x ring and the fp32 rows of 2 rows.
struct Rows {
  bf16 *ring;
  float *s, *d;
  int32_t *pp;
  const Locks &lk;
  int W;

  /// Input row i of this launch (0 is the first state row).
  const bf16 *x(int i) const { return slot(pp[PP_IDX_RING] + i); }

  /// The ring slot k (mod RING).
  const bf16 *slot(unsigned k) const { return ring + k % RING * W_MAX; }
};

/// The rows t and t + 1: their y rows go out one after the other.
void rows2(const Rows &rows, const bf16 *restrict w, int t) {
  const int n = rows.W / VEC;
  const unsigned k = rows.pp[PP_IDX_RING] + t; // the ring slot of the row t
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 2);
  const ConvArgs args{rows.s, rows.s + rows.W, w, rows.slot(k), rows.slot(k + 1), rows.slot(k + 2), rows.slot(k + 3),
                      rows.slot(k + 4)};
  cv_conv2(&args, n);
  if constexpr (ACT == ACT_SILU) {
    pass_d(rows.d, rows.s, 2 * n);
    rcy_put(rows.s, rows.d, 2 * n);
  } else {
    pass_cvt_mx(rows.s, 2 * n);
  }
  release(rows.ring, rows.lk.x_prod, 2); // rows t, t + 1 are in no later window
}

/// The row t.
void rows1(const Rows &rows, const bf16 *restrict w, int t) {
  const int n = rows.W / VEC;
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
  pass_conv1(rows.s, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), w, n);
  if constexpr (ACT == ACT_SILU) {
    pass_d(rows.d, rows.s, n);
    rcy_put(rows.s, rows.d, n);
  } else {
    pass_cvt_mx(rows.s, n);
  }
  release(rows.ring, rows.lk.x_prod, 1);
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

/// One launch.
void conv_launch(const Rows &rows, bf16 *restrict w, const int32_t *rtp) {
  const Locks &lk = rows.lk;
  // w: the first TAPS rows of the ring. The stream is [W / VEC][TAPS][VEC]: ring row j is its bf16 j W .. (j + 1) W.
  acquire_greater_equal(rows.ring, lk.x_cons, TAPS);
  for (int j = 0; j < TAPS; j++)
    copy_row(w + j * rows.W, rows.x(j), rows.W / VEC);
  release(rows.ring, lk.x_prod, TAPS);
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + TAPS) % RING;
  const int L = rtp[RTP_IDX_ROW_COUNT]; // written before the first BD push of this launch
  acquire_greater_equal(rows.ring, lk.x_cons, STATE_ROWS);

  int t = 0;
  for (; t + 1 < L; t += 2)
    rows2(rows, w, t);
  if (t < L)
    rows1(rows, w, t);

  // The last STATE_ROWS input rows go out as the state of the next launch: 2 pieces of a unit (33 W / 128 words)
  // a row, words [0, unit) and [W / 2 - unit, W / 2) (they overlap: the shim BD writes the same bytes twice).
  const int unit = rows.W / VEC * MX_BLOCK_BYTES / 4, half = rows.W / 2;
  // The port sends 512-bit beats (spec 5.3.2): TLAST on the last word sends the partial last beat of the launch.
  for (int j = 0; j < STATE_ROWS; j++) {
    const int32_t *p = (const int32_t *)rows.x(L + j);
    put_words(p, unit);
    put_words(p + half - unit, unit - 1);
    put_ms(p[half - 1], j == STATE_ROWS - 1);
    release(rows.ring, lk.x_prod, 1);
  }
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + L + STATE_ROWS) % RING;
}

} // namespace conv1d_mxint8

/// pp[0 .. n) = 0. The core calls it one time, before its launch loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

// Trace sync points (make trace): Peano moves a bare event0() past a call. A call to a noinline function keeps the order.
__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

/// One launch of a core: rtp[RTP_IDX_ROW_COUNT] rows of W channels.
extern "C" void conv1d_core(bfloat16 *ring, bfloat16 *w, float *s, float *d, const int32_t *rtp,
                            int32_t *pp, int32_t W, int32_t x_prod, int32_t x_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const conv1d_mxint8::Locks lk{(unsigned)x_prod, (unsigned)x_cons};
  const conv1d_mxint8::Rows rows{ring, s, d, pp, lk, W};
  trace_sync0();
  conv1d_mxint8::conv_launch(rows, w, rtp);
  trace_sync1();
}
