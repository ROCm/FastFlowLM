//===- conv1d_mxint8.cc - causal conv1d (+ SiLU), MXINT8 y, the channels of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_ROW_COUNT] rows of the W channels of this core. The core gets w (TAPS
// rows) and the STATE_ROWS state rows (bf16) on S2MM 0, and L x rows (MX36, W / 32 units of 36 B) into a ring of
// RING slots on S2MM 1 (no once-only BD: a `rerun` works). It copies the state rows into its own ring xb of XB bf16
// rows and makes each x row bf16 there (identity MX MMAC, exact). On its output stream it sends L y rows in MXINT8
// (W / 32 blocks of 33 B each), then the last STATE_ROWS rows of xb (the state of the next launch) as 2 pieces a
// row (iron/conv1d_mxint8_design.py). The host writes the RTP word before it pushes the first BD: the kernel
// reads it after w and st are there.
//
// The kernel does the locks (the design gives the lock values as arguments). The output stream has no lock.
// pp[PP_IDX_RING] is the x ring slot of the next x row. pp[PP_IDX_ID] != 0: the identity bytes are built.
// The numbers come from conv1d_mxint8_params.hpp.
//
// Two rows are done in each step of the row loop, as three short loops over the 2 rows (the fp32 rows stay in L1
// between the loops; the same operations as conv1d, the last two loops of conv1d are one loop here):
//
//   s  = sum_k w_k x_k                        cv_conv2 (asm)
//   d  = 1 + 2^(-s log2 e)                    pass_d
//   r0 = seed of 1 / d, c = 1 - d r0,
//   y  = MX(s r0 (1 + c + c^2))               rcy_deq_put (asm): the stream port converts fp32 to MXINT8; the same
//                                             loop makes the x rows of the step after next bf16 in xb
//
// y is fp32 into the MXINT8 conversion (no bf16 step). ACT_NONE runs cv_conv2 and cvt_deq_put (y = MX(s), the same
// deq of the next x rows). The arguments of each step are in a table of XB / 2 entries, built during the header wait.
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

/// y = MX(s r0 (1 + c + c^2)) with r0 = the seed of 1 / d (0x7EF311C7 - bits of d), c = 1 - d r0, n vectors,
/// on the output stream (one 33 B block a vector). Hand-scheduled (kernel/asm/rcy_put.s, made by
/// kernel/asm/gen_rcy_asm.py): 6 cycles a vector, the port rate. The same instructions, operand order and config
/// words as the old Peano loops (rc, rc2, r1y), so the same bits:
///   r0 = (magic - d.cast<int32>).cast<float>; c = msc(1, d, r0); q = mac(c, c, c); r = mac(r0, r0, q);
///   put_ms_v32mxint8_ebs32(mul(s, r), 0)
extern "C" void rcy_put(const float *s, const float *d, int32_t n);

/// rcy_put of 4 nq vectors, and in the same loop (24 cycles = 4 vectors = 1 unit) the nq units of the MX36 row xs
/// to bf16 at xd: deq_row in the free slots (pop in A, MMAC in V2). kernel/asm/rcy_deq_put.s (gen_rcy_asm.py).
extern "C" void rcy_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);
/// ACT_NONE: y = MX(s) (4 nq vectors, d is not read) and the same deq of xs to xd. kernel/asm/cvt_deq_put.s.
extern "C" void cvt_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);
constexpr auto put_deq = ACT == ACT_SILU ? rcy_deq_put : cvt_deq_put;
static_assert(W_MIN / 128 >= 2, "rcy_deq_put: lc = nq - 1");
static_assert(XB % 2 == 0 && STATE_ROWS % 2 == 1, "rows2: the xb rows t + 5, t + 6 (+ 1) never wrap");
static_assert(W_MIN / VEC >= 6, "rcy_put has a prologue and an epilogue of 5 vectors");

/// y = MX(s), n vectors, on the output stream (ACT_NONE).
__attribute__((noinline)) static void pass_cvt_mx(const float *restrict s, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    accf a;
    a.from_vector(aie::load_v<VEC>(s));
    put_ms_v32mxint8_ebs32((v32accfloat)a, 0);
    s += VEC;
  }
}

/// The identity MX matrix (B of the MMAC), as rms_gated_mxint8: column c has m = 64 at k = c, E = 127 in its own
/// block (c / 32). Unit j (132 B): columns 2j, 2j + 1. The bytes are built one time (build != 0).
__attribute__((noinline)) void load_identity(int8_t *restrict id, bool build) {
  if (build) {
    for (int i = 0; i < ID_BYTES / 4; ++i)
      ((int32_t *)id)[i] = 0;
    for (int c = 0; c < 64; ++c) {
      int8_t *col = id + (c / 2) * 132 + (c % 2) * 66 + (c / 32) * 33;
      col[0] = 127;
      col[1 + c % 32] = 64;
    }
  }
  fifo_state_t f;
  for (unsigned j = 0; j < 32; j++) {
    v128mxint8_ebs32_unaligned *restrict pB = (v128mxint8_ebs32_unaligned *)(id + j * 132);
    fifo_ld_reset(pB, f);
    fifo_ld_pop_1d_byte_staging(pB, f, 0, j);
  }
  staging_to_matrix_m64x64mxint8();
}

/// 64 MX values as bf16 (the identity MMAC; an int8 times 2^E is exact in bf16).
static inline aie::vector<bf16, 64> dequant(v64mxint8_ebs8 a) {
  aie::accum<accfloat, 64> yf(mac_conf(a, v64accfloat{}, 1));
  return yf.to_vector<bf16>();
}

/// The bf16 row y of the MX36 row x (n units of 128 channels = 144 B each).
__attribute__((noinline)) void deq_row(bf16 *restrict y, const int8_t *restrict x, int n) {
  // A FIFO reset for each unit (as rms_gated_mxint8): one FIFO over a whole row gave wrong values on HW.
#pragma clang loop min_iteration_count(W_MIN / 128)
  for (int u = 0; u < n; u++) {
    v128mxint8_ebs8_unaligned *restrict pA = (v128mxint8_ebs8_unaligned *)(x + u * 144);
    fifo_state_t f;
    addr_t cnt = 0;
    fifo_ld_reset(pA, f);
    const v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(pA, f, 0, 0, cnt, 0);
    aie::store_v(y, dequant(extract_v64mxint8_ebs8(a, 0)));
    aie::store_v(y + 64, dequant(extract_v64mxint8_ebs8(a, 1)));
    y += 128;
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
  unsigned x_prod, x_cons, h_prod, h_cons;
};

/// The buffers of a core: the x ring (MX36), the bf16 rows xb and the fp32 rows of 2 rows.
struct Rows {
  int8_t *ring;
  bf16 *xb;
  float *s, *d;
  int32_t *pp;
  const Locks &lk;
  int W;
  int xs; // bytes of a x ring slot (W / 128 units of 144 B)

  /// Input row i of this launch (0 is the first state row) in xb. Rows back to back; + 1: the pair of rows2 never wraps.
  bf16 *x(int i) const { return xb + (unsigned)(i + 1) % XB * W; }

  /// The x ring slot of x row t of this launch.
  const int8_t *slot(int t) const { return ring + (unsigned)(pp[PP_IDX_RING] + t) % RING * xs; }
};

/// The x row t of this launch into xb (C path: rows 0 and 1 of a launch).
void take_row(const Rows &rows, int t) {
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
  deq_row(rows.x(t + STATE_ROWS), rows.slot(t), rows.W / 128);
  release(rows.ring, rows.lk.x_prod, 1);
}

/// The y row of s, d on the output stream. If t < L, the x row t goes into xb in the same loop (silu: rcy_deq_put).
void out_row(const Rows &rows, const float *s, const float *d, int t, int L) {
  const int n = rows.W / VEC;
  if (t < L) {
    acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
    put_deq(s, d, n / 4, rows.slot(t), rows.x(t + STATE_ROWS));
    release(rows.ring, rows.lk.x_prod, 1);
  } else if constexpr (ACT == ACT_SILU) {
    rcy_put(s, d, n);
  } else {
    pass_cvt_mx(s, n);
  }
}

/// A step of the row loop at t = 2 k (mod XB): the cv_conv2 arguments, the ring slots of x rows t + 2, t + 3, the xb
/// row of x row t + 2 and pair = the 2 slots are back to back (one rcy_deq_put). Built one time a launch.
struct Step {
  ConvArgs a;
  const int8_t *xs0, *xs1;
  bf16 *xd;
  bool pair;
};
static_assert(RING == XB, "one step table of XB / 2 steps covers the ring and xb");

/// The rows t and t + 1 (their x rows are in xb); the x rows t + 2 and t + 3 go into xb (t + 3 < L).
__attribute__((always_inline)) inline void steps2(const Rows &rows, const Step &st) {
  const int n = rows.W / VEC;
  cv_conv2(&st.a, n);
  if constexpr (ACT == ACT_SILU)
    pass_d(rows.d, rows.s, 2 * n);
  if (st.pair) {
    acquire_greater_equal(rows.ring, rows.lk.x_cons, 2);
    put_deq(rows.s, rows.d, n / 2, st.xs0, st.xd);
    release(rows.ring, rows.lk.x_prod, 2);
    return;
  }
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
  put_deq(rows.s, rows.d, n / 4, st.xs0, st.xd);
  release(rows.ring, rows.lk.x_prod, 1);
  acquire_greater_equal(rows.ring, rows.lk.x_cons, 1);
  put_deq(rows.s + rows.W, rows.d + rows.W, n / 4, st.xs1, st.xd + rows.W);
  release(rows.ring, rows.lk.x_prod, 1);
}

/// The rows t and t + 1 (their x rows are in xb); the x rows t + 2 and t + 3 go into xb.
void rows2(const Rows &rows, const ConvArgs &args, int t, int L) {
  const int n = rows.W / VEC;
  cv_conv2(&args, n);
  if constexpr (ACT == ACT_SILU)
    pass_d(rows.d, rows.s, 2 * n);
  // One loop for both rows when x rows t + 2, t + 3 are in back-to-back ring slots (xb never wraps here).
  if (t + 3 < L && (unsigned)(rows.pp[PP_IDX_RING] + t + 2) % RING != RING - 1) {
    acquire_greater_equal(rows.ring, rows.lk.x_cons, 2);
    put_deq(rows.s, rows.d, n / 2, rows.slot(t + 2), rows.x(t + 2 + STATE_ROWS));
    release(rows.ring, rows.lk.x_prod, 2);
    return;
  }
  out_row(rows, rows.s, rows.d, t + 2, L);
  out_row(rows, rows.s + rows.W, rows.d + rows.W, t + 3, L);
}

/// The last row t (its x row is in xb).
void rows1(const Rows &rows, const bf16 *restrict w, int t, int L) {
  const int n = rows.W / VEC;
  pass_conv1(rows.s, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), w, n);
  if constexpr (ACT == ACT_SILU)
    pass_d(rows.d, rows.s, n);
  out_row(rows, rows.s, rows.d, L, L);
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

/// One launch. w is [W / VEC][TAPS][VEC] (the stream order), st [STATE_ROWS][W].
void conv_launch(const Rows &rows, const bf16 *restrict w, const bf16 *restrict st, int8_t *ident,
                 const int32_t *rtp) {
  const Locks &lk = rows.lk;
  // The work that needs no input first: it hides in the wait for w and st.
  load_identity(ident, rows.pp[PP_IDX_ID] == 0);
  rows.pp[PP_IDX_ID] = 1;
  Step steps[XB / 2];
  for (int k = 0; k < XB / 2; k++) {
    const int t = 2 * k;
    steps[k] = {{rows.s, rows.s + rows.W, w, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), rows.x(t + 4)},
                rows.slot(t + 2), rows.slot(t + 3), rows.x(t + 2 + STATE_ROWS),
                (unsigned)(rows.pp[PP_IDX_RING] + t + 2) % RING != RING - 1};
  }
  acquire_greater_equal(lk.h_cons, 2); // w and st (one lock for 2 buffers: the id form)
  const int L = rtp[RTP_IDX_ROW_COUNT]; // written before the first BD push of this launch
  for (int j = 0; j < STATE_ROWS; j++)
    copy_row(rows.x(j), st + j * rows.W, rows.W / VEC);

  // x row t goes into xb in the output loop of rows t - 2, t - 1 (out_row); rows 0 and 1 here.
  for (int t = 0; t < 2 && t < L; t++)
    take_row(rows, t);
  int t = 0;
  for (unsigned k = 0; t + 3 < L; t += 2, k = (k + 1) % (XB / 2))
    steps2(rows, steps[k]);
  for (; t + 1 < L; t += 2)
    rows2(rows, steps[(unsigned)t / 2 % (XB / 2)].a, t, L);
  if (t < L)
    rows1(rows, w, t, L);

  // The last STATE_ROWS rows of xb go out as the state of the next launch: 2 pieces of a unit (33 W / 128 words)
  // a row, words [0, unit) and [W / 2 - unit, W / 2) (they overlap: the shim BD writes the same bytes twice).
  const int unit = rows.W / VEC * MX_BLOCK_BYTES / 4, half = rows.W / 2;
  // The port sends 512-bit beats (spec 5.3.2): TLAST on the last word sends the partial last beat of the launch.
  for (int j = 0; j < STATE_ROWS; j++) {
    const int32_t *p = (const int32_t *)rows.x(L + j);
    put_words(p, unit);
    put_words(p + half - unit, unit - 1);
    put_ms(p[half - 1], j == STATE_ROWS - 1);
  }
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + L) % RING;
  release(lk.h_prod, 2); // w and st are free for the next launch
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
extern "C" void conv1d_core(int8_t *ring, bfloat16 *xb, bfloat16 *w, bfloat16 *st, int8_t *ident, float *s,
                            float *d, const int32_t *rtp, int32_t *pp, int32_t W, int32_t x_prod, int32_t x_cons,
                            int32_t h_prod, int32_t h_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const conv1d_mxint8::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)h_prod, (unsigned)h_cons};
  const conv1d_mxint8::Rows rows{ring, xb, s, d, pp, lk, W, W / 128 * 144};
  trace_sync0();
  conv1d_mxint8::conv_launch(rows, w, st, ident, rtp);
  trace_sync1();
}
