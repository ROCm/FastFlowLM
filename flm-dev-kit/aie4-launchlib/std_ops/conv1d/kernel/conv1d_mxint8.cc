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
// Four rows are done in each step of the row loop, as three short loops over the 4 rows (the fp32 rows stay in L1
// between the loops; the same operations as conv1d, the last two loops of conv1d are one loop here):
//
//   s  = sum_k w_k x_k                        cv_conv2 (asm)
//   d  = 1 + 2^(-s log2 e)                    pass_d
//   r0 = seed of 1 / d, c = 1 - d r0,
//   y  = MX(s r0 (1 + c + c^2))               rcy_deq_put (asm): the stream port converts fp32 to MXINT8; the same
//                                             loop makes the x rows of the step after next bf16 in xb
//
// y is fp32 into the MXINT8 conversion (no bf16 step). ACT_NONE runs cv_conv2 and cvt_deq_put (y = MX(s), the same
// deq of the next x rows). The arguments of each step are in a table of XB / 4 entries, built during the header wait.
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
/// cv_conv4 computes 4 rows (a0->s0..a1->s1) in one 16-cycle ZOL pass (A-slot w loads, B-slot x loads, zero stack).
extern "C" void cv_conv2(const ConvArgs *a, int32_t n);
extern "C" void cv_conv4(const ConvArgs *a0, const ConvArgs *a1, int32_t n);
static_assert(W_MIN / VEC >= 12, "cv_conv2 has a prologue and an epilogue of about 3 trips");
static_assert(STEP_ROWS == 4, "step4 and the rows of s, d: 4 rows a step");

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

/// y = MX(s r0 (1 + c + c^2)) with r0 = the seed of 1 / d (0x7EF311C7 - bits of d), c = 1 - d r0, 4 nq vectors,
/// on the output stream (one 33 B block a vector). Hand-scheduled (kernel/asm/rcy_put.s, made by
/// kernel/asm/gen_rcy_asm.py): 21 cycles per 4 vectors (5.25 cyc/vec). The same instructions, operand order and config
/// words as the old Peano loops (rc, rc2, r1y), so the same bits:
///   r0 = (magic - d.cast<int32>).cast<float>; c = msc(1, d, r0); q = mac(c, c, c); r = mac(r0, r0, q);
///   put_ms_v32mxint8_ebs32(mul(s, r), 0)
extern "C" void rcy_put(const float *s, const float *d, int32_t nq);

/// rcy_put of 4 nq vectors, and in the same loop (21 cycles = 4 vectors = 1 unit, 5.25 cyc/vec) the nq units of the
/// MX36 row xs to bf16 at xd: deq_row in the free slots (pop in A, MMAC in V2). kernel/asm/rcy_deq_put.s.
extern "C" void rcy_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);
/// ACT_NONE: y = MX(s) (4 nq vectors in 10 cycles = 2.50 cyc/vec) and the same deq of xs to xd. kernel/asm/cvt_deq_put.s.
extern "C" void cvt_deq_put(const float *s, const float *d, int32_t nq, const int8_t *xs, bf16 *xd);
constexpr auto put_deq = ACT == ACT_SILU ? rcy_deq_put : cvt_deq_put;
static_assert(W_MIN / 128 >= 2, "rcy_put / rcy_deq_put / cvt_deq_put: lc = nq - 1");
static_assert(XB % 4 == 0 && (STATE_ROWS + 1) % 4 == 0, "step4: the xb rows of x rows t + 4 .. t + 7 never wrap");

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
__attribute__((noinline)) void load_identity(int8_t *restrict id) {
  for (int i = 0; i < ID_BYTES / 4; ++i)
    ((int32_t *)id)[i] = 0;
  for (int c = 0; c < 64; ++c) {
    int8_t *col = id + (c / 2) * 132 + (c % 2) * 66 + (c / 32) * 33;
    col[0] = 127;
    col[1 + c % 32] = 64;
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
  for (; i + 64 <= n; i += 64) { // 4 loads ahead of 4 puts: the load latency does not set the trip
    const v16int32 a = aie::load_unaligned_v<16>(p + i), b = aie::load_unaligned_v<16>(p + i + 16);
    const v16int32 c = aie::load_unaligned_v<16>(p + i + 32), d = aie::load_unaligned_v<16>(p + i + 48);
    put_ms(a, 0), put_ms(b, 0), put_ms(c, 0), put_ms(d, 0);
  }
  for (; i + 16 <= n; i += 16)
    put_ms((v16int32)aie::load_unaligned_v<16>(p + i), 0);
  for (; i + 4 <= n; i += 4) {
    const int a = p[i], b = p[i + 1], c = p[i + 2], d = p[i + 3];
    put_ms(a, 0), put_ms(b, 0), put_ms(c, 0), put_ms(d, 0);
  }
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

  /// Input row i of this launch (0 is the first state row) in xb. Rows back to back; + 1: the 4 deq rows of step4 never wrap.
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

/// A step of the row loop at t = 4 j (mod XB): the cv_conv2 arguments of rows t, t + 1 and rows t + 2, t + 3, the
/// ring slot and the xb row of x row t + 4, and n1 = the x rows from t + 4 before the ring wraps to slot 0.
struct Step {
  ConvArgs a[2];
  const int8_t *xs;
  bf16 *xd;
  int n1;
};
static_assert(RING == XB, "one step table of XB / 4 steps covers the ring and xb");

/// The m rows from t (their x rows are in xb); the k x rows t + 4 .. t + 3 + k go into xb in the output loop (k <= m).
__attribute__((always_inline)) inline void step4(const Rows &rows, const Step &st, const bf16 *w, int m, int k) {
  const int n = rows.W / VEC, W = rows.W;
  if (m == 4)
    cv_conv4(&st.a[0], &st.a[1], n);
  else {
    if (m >= 2)
      cv_conv2(&st.a[0], n);
    if (m & 1) {
      const ConvArgs &a = st.a[m / 2];
      pass_conv1(a.s0, a.x0, a.x1, a.x2, a.x3, w, n);
    }
  }
  if constexpr (ACT == ACT_SILU)
    pass_d(rows.d, rows.s, m * n);
  if (k > 0) {
    const int k1 = k < st.n1 ? k : st.n1;
    acquire_greater_equal(rows.ring, rows.lk.x_cons, k);
    put_deq(rows.s, rows.d, k1 * n / 4, st.xs, st.xd);
    if (k > k1)
      put_deq(rows.s + k1 * W, rows.d + k1 * W, (k - k1) * n / 4, rows.ring, st.xd + k1 * W);
    release(rows.ring, rows.lk.x_prod, k);
  }
  if (m > k) {
    if constexpr (ACT == ACT_SILU)
      rcy_put(rows.s + k * W, rows.d + k * W, (m - k) * n / 4);
    else
      pass_cvt_mx(rows.s + k * W, (m - k) * n);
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

/// One launch. w is [W / VEC][TAPS][VEC] (the stream order), st [STATE_ROWS][W].
void conv_launch(const Rows &rows, const bf16 *restrict w, bf16 *restrict st, int8_t *ident,
                 const int32_t *rtp) {
  const Locks &lk = rows.lk;
  // The work that needs no input first: it hides in the wait for w and st.
  if (rows.pp[PP_IDX_ID] == 0) {
    load_identity(ident);
    rows.pp[PP_IDX_ID] = 1;
  }
  Step steps[XB / 4];
  for (int j = 0; j < XB / 4; j++) {
    const int t = 4 * j, r = (unsigned)(rows.pp[PP_IDX_RING] + t + 4) % RING;
    steps[j] = {{{rows.s, rows.s + rows.W, w, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), rows.x(t + 4)},
                 {rows.s + 2 * rows.W, rows.s + 3 * rows.W, w, rows.x(t + 2), rows.x(t + 3), rows.x(t + 4),
                  rows.x(t + 5), rows.x(t + 6)}},
                rows.slot(t + 4), rows.x(t + 4 + STATE_ROWS), RING - r < 4 ? RING - r : 4};
  }
  acquire_greater_equal(lk.h_cons, 2); // w and st (one lock for 2 buffers: the id form)
  const int L = rtp[RTP_IDX_ROW_COUNT], V = rtp[RTP_IDX_VALID];
  for (int j = 0; j < STATE_ROWS; j++)
    copy_row(rows.x(j), st + j * rows.W, rows.W / VEC);

  // x row t + 4 goes into xb in the output loop of rows t .. t + 3 (step4); rows 0 .. 3 here.
  for (int t = 0; t < 4 && t < L; t++)
    take_row(rows, t);
  const int t_save = V < L && V > 4 ? ((V - 1) / 4 - 1) * 4 : -1;
  if (V < L && V <= 4)
    for (int j = 0; j < STATE_ROWS; j++)
      copy_row(st + j * rows.W, rows.x(V + j), rows.W / VEC);
  int t = 0;
  unsigned j = 0;
  for (; t + 7 < L; t += 4, j = (j + 1) % (XB / 4)) {
    step4(rows, steps[j], w, 4, 4);
    if (t == t_save)
      for (int r = 0; r < STATE_ROWS; r++)
        copy_row(st + r * rows.W, rows.x(V + r), rows.W / VEC);
  }
  for (; t < L; t += 4, j = (j + 1) % (XB / 4)) {
    const int left = L - t;
    step4(rows, steps[j], w, left < 4 ? left : 4, left > 4 ? left - 4 : 0);
    if (t == t_save)
      for (int r = 0; r < STATE_ROWS; r++)
        copy_row(st + r * rows.W, rows.x(V + r), rows.W / VEC);
  }

  // The last STATE_ROWS rows of xb (or st when V < L) go out as the state of the next launch.
  const int unit = rows.W / VEC * MX_BLOCK_BYTES / 4, half = rows.W / 2;
  for (int j = 0; j < STATE_ROWS; j++) {
    const int32_t *p = (const int32_t *)(V < L ? st + j * rows.W : rows.x(L + j));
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
