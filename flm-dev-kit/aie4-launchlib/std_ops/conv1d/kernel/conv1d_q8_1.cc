//===- conv1d_q8_1.cc - causal conv1d (+ SiLU), Q8_1 x in, Q8_1 y out -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Reuses cv_conv2 / cv_conv4 (kernel/asm/cv_conv2.s) on bf16 xb rows dequantized
// from Q8_1 x, computes fp32 SiLU (pass_d + cubic 1/d), and streams Q8_1 y rows
// (288 B / 256 values) + overlapping bf16 state_out pieces on MS0.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_q8_1.hpp"
#include "conv1d_q8_1_params.hpp"

namespace conv1d_q8_1 {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf = aie::vector<float, VEC>;
using accf = aie::accum<accfloat, VEC>;

constexpr float NEG_LOG2E = -1.4426950408889634f;
constexpr float EXP2_BIAS = 895.001f;
constexpr float S_MIN = -44.0f;

struct ConvArgs {
  float *s0, *s1;
  const bf16 *w, *x0, *x1, *x2, *x3, *x4;
};

struct Conv2DArgs {
  float *s0, *s1;
  const bf16 *w;
  const bf16 *a0, *a1, *a2, *a3;
  const bf16 *b0, *b1, *b2, *b3;
};

extern "C" void cv_conv2(const ConvArgs *a, int32_t n);
extern "C" void cv_conv4(const ConvArgs *a0, const ConvArgs *a1, int32_t n);
extern "C" void cv_conv2_d(const Conv2DArgs *a, int32_t n);
static_assert(W_MIN / VEC >= 12, "cv_conv2 requires n >= 12");
static_assert(STEP_ROWS == 4, "step4 uses 4 rows per step");
static_assert(W_MIN >= 512 && W_MIN % 256 == 0, "W_MIN must be a multiple of 256");
static_assert(XB % 4 == 0 && (STATE_ROWS + XB_OFF) % 4 == 0, "xb rows never wrap within a 4-row step");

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

__attribute__((noinline)) static void deq_q8_groups(bf16 *restrict xd, const uint8_t *restrict xs, int ngroups) {
  for (int g = 0; g < ngroups; ++g)
    aie4_q8_1::dequant256_bf16(xs + g * 288, xd + g * 256);
}

__attribute__((noinline)) static void put_q8_groups(const float *restrict s, const float *restrict d, int ngroups) {
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
  const aie::vector<int32, 32> kMagic = aie::broadcast<int32, 32>(0x7EF311C7);
  const accf one(aie::broadcast<float, 32>(1.0f));
  alignas(32) bf16 ds_buf[16];
  for (int g = 0; g < ngroups; ++g) {
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; ++b) {
      const vf sv = aie::load_v<32>(s);
      vf yv = sv;
      if constexpr (ACT == ACT_SILU) {
        const vf dv = aie::load_v<32>(d);
        const vf r0 = aie::sub(kMagic, dv.cast_to<int32>()).cast_to<float>();
        const vf c = aie::msc(one, dv, r0).to_vector<float>();
        const vf q = aie::mac(accf(c), c, c).to_vector<float>();
        const vf r = aie::mac(accf(r0), r0, q).to_vector<float>();
        yv = aie::mul(sv, r).to_vector<float>();
      }
      s += 32;
      d += 32;
      const int32 imax = aie::reduce_max(aie::bit_and(yv.cast_to<int32>(), kAbsMask));
      const float amax = __builtin_bit_cast(float, imax);
      const bf16 db = (bf16)(amax * (1.0f / 127.0f));
      const float df = (float)db;
      const float rc = (df > 0.0f) ? aie::inv(df) : 0.0f;
      const float inv_d = rc * (2.0f - df * rc);
      const vf scaled = aie::mul(yv, inv_d).to_vector<float>();
      const aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
      put_ms((v8int32)q, 0);
      const int sum_q = (int)aie::reduce_add(q.unpack());
      ds_buf[b] = db;
      ds_buf[8 + b] = (bf16)(df * aie::to_float(sum_q));
    }
    put_ms((v8int32)aie::load_v<16>(ds_buf), 0);
  }
}

__attribute__((noinline)) static void put_words(const int32_t *p, int n) {
  int i = 0;
  for (; i + 64 <= n; i += 64) {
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

struct Locks {
  unsigned x_prod, x_cons, h_prod, h_cons;
};

struct Rows {
  uint8_t *ring;
  bf16 *xb;
  float *s, *d;
  int32_t *pp;
  const Locks &lk;
  int W;
  int xs;

  bf16 *x(int i) const { return xb + (unsigned)(i + XB_OFF) % XB * W; }
  const uint8_t *slot(int t) const { return ring + (unsigned)(pp[PP_IDX_RING] + t) % RING * xs; }
};

static inline void take_rows(const Rows &rows, int t0, int k) {
  const int ng = rows.W / 256;
  const int r = (int)((unsigned)(rows.pp[PP_IDX_RING] + t0) % RING);
  const int k1 = RING - r < k ? RING - r : k;
  acquire_greater_equal(rows.ring, rows.lk.x_cons, k);
  deq_q8_groups(rows.x(t0 + STATE_ROWS), rows.ring + r * rows.xs, k1 * ng);
  if (k > k1)
    deq_q8_groups(rows.x(t0 + k1 + STATE_ROWS), rows.ring, (k - k1) * ng);
  release(rows.ring, rows.lk.x_prod, k);
}

struct Step {
  ConvArgs a[2];
  Conv2DArgs ad[2];
  const uint8_t *xs;
  bf16 *xd;
  int n1;
  int t0;
};
static_assert(XB % RING == 0, "one step table of XB / 4 steps covers the ring and xb");

__attribute__((always_inline)) inline void step4(const Rows &rows, const Step &st, const bf16 *w, int m, int k) {
  const int n = rows.W / VEC, ng = rows.W / 256;
  if constexpr (TAPS == 4 && DILATION == 1) {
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
  } else if constexpr (TAPS == 4) {
    if (m == 4) {
      cv_conv2_d(&st.ad[0], n);
      cv_conv2_d(&st.ad[1], n);
    } else {
      if (m >= 2)
        cv_conv2_d(&st.ad[0], n);
      if (m & 1) {
        const Conv2DArgs &a = st.ad[m / 2];
        pass_conv1(a.s0, a.a0, a.a1, a.a2, a.a3, w, n);
      }
    }
  } else {
    for (int r = 0; r < m; r++) {
      const bf16 *xp[TAPS];
      for (int tap = 0; tap < TAPS; tap++)
        xp[tap] = rows.x(st.t0 + r + tap * DILATION);
      pass_conv1_gen(rows.s + r * rows.W, xp, w, n);
    }
  }
  if constexpr (ACT == ACT_SILU)
    pass_d(rows.d, rows.s, m * n);
  put_q8_groups(rows.s, rows.d, m * ng);
  if (k > 0) {
    const int k1 = k < st.n1 ? k : st.n1;
    acquire_greater_equal(rows.ring, rows.lk.x_cons, k);
    deq_q8_groups(st.xd, st.xs, k1 * ng);
    if (k > k1)
      deq_q8_groups(st.xd + k1 * rows.W, rows.ring, (k - k1) * ng);
    release(rows.ring, rows.lk.x_prod, k);
  }
}

__attribute__((noinline)) void copy_row(bf16 *restrict y, const bf16 *restrict x, int n) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < n; i++) {
    aie::store_v(y, aie::load_v<VEC>(x));
    x += VEC;
    y += VEC;
  }
}

void conv_launch(const Rows &rows, const bf16 *restrict w, bf16 *restrict st, const int32_t *rtp) {
  const Locks &lk = rows.lk;
  Step steps[XB / 4];
  for (int j = 0; j < XB / 4; j++) {
    const int t = 4 * j, r = (unsigned)(rows.pp[PP_IDX_RING] + t + 4) % RING;
    steps[j].xs = rows.slot(t + 4);
    steps[j].xd = rows.x(t + 4 + STATE_ROWS);
    steps[j].n1 = RING - r < 4 ? RING - r : 4;
    steps[j].t0 = t;
    if constexpr (TAPS == 4 && DILATION == 1) {
      steps[j].a[0] = {rows.s, rows.s + rows.W, w, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3),
                       rows.x(t + 4)};
      steps[j].a[1] = {rows.s + 2 * rows.W, rows.s + 3 * rows.W, w, rows.x(t + 2), rows.x(t + 3), rows.x(t + 4),
                       rows.x(t + 5), rows.x(t + 6)};
    } else if constexpr (TAPS == 4) {
      steps[j].ad[0] = {rows.s, rows.s + rows.W, w,
                        rows.x(t), rows.x(t + DILATION), rows.x(t + 2 * DILATION), rows.x(t + 3 * DILATION),
                        rows.x(t + 1), rows.x(t + 1 + DILATION), rows.x(t + 1 + 2 * DILATION),
                        rows.x(t + 1 + 3 * DILATION)};
      steps[j].ad[1] = {rows.s + 2 * rows.W, rows.s + 3 * rows.W, w,
                        rows.x(t + 2), rows.x(t + 2 + DILATION), rows.x(t + 2 + 2 * DILATION),
                        rows.x(t + 2 + 3 * DILATION),
                        rows.x(t + 3), rows.x(t + 3 + DILATION), rows.x(t + 3 + 2 * DILATION),
                        rows.x(t + 3 + 3 * DILATION)};
    }
  }
  acquire_greater_equal(lk.h_cons, 2);
  const int L = rtp[RTP_IDX_ROW_COUNT], V = rtp[RTP_IDX_VALID];
  for (int j = 0; j < STATE_ROWS; j++)
    copy_row(rows.x(j), st + j * rows.W, rows.W / VEC);

  const int init_k = L < 4 ? L : 4;
  if (init_k > 0)
    take_rows(rows, 0, init_k);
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

  const int unit = rows.W / 256 * Q8_GRP_BYTES / 4, half = rows.W / 2;
  for (int j = 0; j < STATE_ROWS; j++) {
    const int32_t *p = (const int32_t *)(V < L ? st + j * rows.W : rows.x(L + j));
    put_words(p, unit);
    put_words(p + half - unit, unit - 1);
    put_ms(p[half - 1], j == STATE_ROWS - 1);
  }
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + L) % RING;
  release(lk.h_prod, 2);
}

} // namespace conv1d_q8_1

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void conv1d_q8_1_core(int8_t *ring, bfloat16 *xb, bfloat16 *w, bfloat16 *st, float *s,
                                 float *d, const int32_t *rtp, int32_t *pp, int32_t W, int32_t x_prod, int32_t x_cons,
                                 int32_t h_prod, int32_t h_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const conv1d_q8_1::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)h_prod, (unsigned)h_cons};
  const conv1d_q8_1::Rows rows{reinterpret_cast<uint8_t *>(ring), xb, s, d, pp, lk, W, W / 256 * 288};
  conv1d_q8_1::conv_launch(rows, w, st, rtp);
}
