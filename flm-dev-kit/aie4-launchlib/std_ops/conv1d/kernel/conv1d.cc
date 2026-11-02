//===- conv1d.cc - causal conv1d + SiLU, the channels of one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call is one launch: L = rtp[RTP_IDX_ROW_COUNT] rows of the W channels
// of this core. The core gets w [TAPS][W], then STATE_ROWS state rows and L x
// rows into a ring of RING row slots. It sends L y rows, then the last
// STATE_ROWS input rows (the state of the next launch).
//
// The kernel does the x, y and w locks (iron/conv1d_design.py gives the lock
// values as arguments). pp[PP_IDX_RING] is the ring slot of the next input
// row, pp[PP_IDX_Y] is the next y slot. The numbers come from
// conv1d_params.hpp, which conv1d_design.py --header makes (read-only).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "conv1d_params.hpp"

namespace conv1d {

using bf16 = bfloat16;
using vbf = aie::vector<bf16, VEC>;
using vf = aie::vector<float, VEC>;
using accf = aie::accum<accfloat, VEC>;

// 1 / d for d >= 1: a bit-trick seed and one cubic step, 1.3e-4 off. AIE4 has
// no vector reciprocal. VEXP2 takes its input biased by EXP2_BIAS.
constexpr int32_t RCP_MAGIC = 0x7EF311C7;
constexpr float NEG_LOG2E = -1.4426950408889634f;
constexpr float EXP2_BIAS = 895.001f;
constexpr float EXP2_CLAMP = 64.0f;

/// v = sum_k w_k x_k for one row, x3 the newest, in fp32.
__attribute__((noinline)) void conv_row(float *restrict v, const bf16 *restrict x0, const bf16 *restrict x1,
                                        const bf16 *restrict x2, const bf16 *restrict x3, const bf16 *restrict w,
                                        int W) {
  const bf16 *w0 = w, *w1 = w + W, *w2 = w + 2 * W, *w3 = w + 3 * W;
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < W; i += VEC) {
    accf acc = aie::mul(aie::load_v<VEC>(x0 + i), aie::load_v<VEC>(w0 + i));
    acc = aie::mac(acc, aie::load_v<VEC>(x1 + i), aie::load_v<VEC>(w1 + i));
    acc = aie::mac(acc, aie::load_v<VEC>(x2 + i), aie::load_v<VEC>(w2 + i));
    acc = aie::mac(acc, aie::load_v<VEC>(x3 + i), aie::load_v<VEC>(w3 + i));
    aie::store_v(v + i, acc.to_vector<float>());
  }
}

/// Two rows, v0 from x0..x3 and v1 from x1..x4: the middle rows and w are
/// loaded one time.
__attribute__((noinline)) void conv_row2(float *restrict v0, float *restrict v1, const bf16 *restrict x0,
                                         const bf16 *restrict x1, const bf16 *restrict x2, const bf16 *restrict x3,
                                         const bf16 *restrict x4, const bf16 *restrict w, int W) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int c = 0; c < W; c += VEC) {
    vbf w0 = aie::load_v<VEC>(w + c);
    vbf w1 = aie::load_v<VEC>(w + W + c);
    vbf w2 = aie::load_v<VEC>(w + 2 * W + c);
    vbf w3 = aie::load_v<VEC>(w + 3 * W + c);
    vbf a1 = aie::load_v<VEC>(x1 + c);
    vbf a2 = aie::load_v<VEC>(x2 + c);
    vbf a3 = aie::load_v<VEC>(x3 + c);
    accf acc0 = aie::mul(aie::load_v<VEC>(x0 + c), w0);
    acc0 = aie::mac(acc0, a1, w1);
    acc0 = aie::mac(acc0, a2, w2);
    acc0 = aie::mac(acc0, a3, w3);
    aie::store_v(v0 + c, acc0.to_vector<float>());
    accf acc1 = aie::mul(a1, w0);
    acc1 = aie::mac(acc1, a2, w1);
    acc1 = aie::mac(acc1, a3, w2);
    acc1 = aie::mac(acc1, aie::load_v<VEC>(x4 + c), w3);
    aie::store_v(v1 + c, acc1.to_vector<float>());
  }
}

/// y = silu(v) = v / (1 + 2^(-v log2 e)), rounded to bf16.
__attribute__((noinline)) void silu_row(bf16 *restrict y, const float *restrict v, int W) {
  const aie::vector<int32_t, VEC> magic = aie::broadcast<int32_t, VEC>(RCP_MAGIC);
  accf one, bias;
  one.from_vector(aie::broadcast<float, VEC>(1.0f));
  bias.from_vector(aie::broadcast<float, VEC>(EXP2_BIAS));
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < W; i += VEC) {
    const vf x = aie::load_v<VEC>(v + i);
    vf t = aie::mac(bias, x, NEG_LOG2E).to_vector<float>();
    t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
    accf e(::exp2_bf20_hw((v32accfloat)accf(t)));
    vf d = aie::add(e, one).to_vector<float>();
    // r = 1 / d: seed r0, then r0 (1 + eps + eps^2), eps = 1 - d r0
    vf r = aie::sub(magic, d.cast_to<int32_t>()).cast_to<float>();
    e = aie::msc(one, d, r);
    vf eps = e.to_vector<float>();
    e = aie::mac(e, eps, eps);
    accf ra;
    ra.from_vector(r);
    r = aie::mac(ra, r, e.to_vector<float>()).to_vector<float>();
    aie::store_v(y + i, aie::mul(x, r).to_vector<bf16>());
  }
}

/// y = x for one row.
__attribute__((noinline)) void copy_row(bf16 *restrict y, const bf16 *restrict x, int W) {
#pragma clang loop min_iteration_count(W_MIN / VEC)
  for (int i = 0; i < W; i += VEC)
    aie::store_v(y + i, aie::load_v<VEC>(x + i));
}

/// The locks of the kernel (lock values for the lock intrinsics).
struct Locks {
  unsigned x_prod, x_cons, y_prod, y_cons, w_prod, w_cons;
};

/// The ring and the two y slots of a core.
struct Rows {
  bf16 *ring;
  bf16 *y[2];
  int32_t *pp;
  const Locks &lk;

  /// Input row i of this launch (0 is the first state row).
  const bf16 *x(int i) const { return ring + (unsigned)(pp[PP_IDX_RING] + i) % RING * W_MAX; }

  /// Wait for a free y slot.
  bf16 *y_get() const {
    acquire_greater_equal(y[pp[PP_IDX_Y]], lk.y_prod, 1);
    return y[pp[PP_IDX_Y]];
  }

  /// Send the y slot of y_get.
  void y_put() const {
    release(y[pp[PP_IDX_Y]], lk.y_cons, 1);
    pp[PP_IDX_Y] ^= 1;
  }
};

/// One launch. conv_out holds the fp32 rows between the conv and the SiLU
/// (two rows of W_MAX).
void conv_silu(const Rows &rows, const bf16 *restrict w, float *restrict conv_out, int L, int W) {
  const Locks &lk = rows.lk;
  acquire_greater_equal(w, lk.w_cons, 1);
  acquire_greater_equal(rows.ring, lk.x_cons, STATE_ROWS);

  int t = 0;
  for (; t + 1 < L; t += 2) {
    acquire_greater_equal(rows.ring, lk.x_cons, 2);
    conv_row2(conv_out, conv_out + W_MAX, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), rows.x(t + 4), w, W);
    for (int r = 0; r < 2; r++) {
      silu_row(rows.y_get(), conv_out + r * W_MAX, W);
      rows.y_put();
    }
    release(rows.ring, lk.x_prod, 2); // rows t, t + 1 are in no later window
  }
  for (; t < L; t++) {
    acquire_greater_equal(rows.ring, lk.x_cons, 1);
    conv_row(conv_out, rows.x(t), rows.x(t + 1), rows.x(t + 2), rows.x(t + 3), w, W);
    silu_row(rows.y_get(), conv_out, W);
    rows.y_put();
    release(rows.ring, lk.x_prod, 1);
  }

  // The last STATE_ROWS input rows go out as the state of the next launch.
  for (int j = 0; j < STATE_ROWS; j++) {
    copy_row(rows.y_get(), rows.x(L + j), W);
    rows.y_put();
    release(rows.ring, lk.x_prod, 1);
  }
  release(const_cast<bf16 *>(w), lk.w_prod, 1);
  rows.pp[PP_IDX_RING] = (unsigned)(rows.pp[PP_IDX_RING] + L + STATE_ROWS) % RING;
}

} // namespace conv1d

/// pp[0 .. n) = 0. The core calls it one time, before its launch loop.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// One launch of a core: rtp[RTP_IDX_ROW_COUNT] rows of W channels.
extern "C" void conv1d_silu(bfloat16 *ring, bfloat16 *w, bfloat16 *y0, bfloat16 *y1, float *conv_out,
                            const int32_t *rtp, int32_t *pp, int32_t W, int32_t x_prod, int32_t x_cons,
                            int32_t y_prod, int32_t y_cons, int32_t w_prod, int32_t w_cons) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const conv1d::Locks lk{(unsigned)x_prod, (unsigned)x_cons, (unsigned)y_prod,
                         (unsigned)y_cons, (unsigned)w_prod, (unsigned)w_cons};
  const conv1d::Rows rows{ring, {y0, y1}, pp, lk};
  conv1d::conv_silu(rows, w, conv_out, rtp[conv1d::RTP_IDX_ROW_COUNT], W);
}
