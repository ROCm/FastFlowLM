//===- conv1d.cc - causal depthwise conv1d + SiLU, one core's channels -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// One call: rtp[L] rows of this core's W channels (W a constant of the design).
// The core receives w [4][W], then 3 state rows and L x rows into a ring of
// CV_RING row slots, and sends L y rows, then the last 3 input rows (the next
// call's state). Slot (i % CV_RING) holds row i of [state; x]: every call
// starts from reset DMAs and statics. From FLM_Xclbin_AIE4 conv1d.cc.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "conv1d_design.h"

typedef bfloat16 bf16;

// 1 / d for d >= 1: a bit-trick seed and one cubic step, 1.3e-4 off. AIE4
// has no vector reciprocal; VEXP2 takes its input biased by 895.
static constexpr int32 RCP_MAGIC = 0x7EF311C7;
static constexpr float NEG_LOG2E = -1.4426950408889634f;
static constexpr float EXP2_BIAS = 895.001f;
static constexpr float EXP2_CLAMP = 64.0f;

/// v = sum_k w_k x_k for one row, x3 the newest, in fp32.
static __attribute__((noinline)) void conv_row(float *restrict v, const bf16 *restrict x0, const bf16 *restrict x1,
                                               const bf16 *restrict x2, const bf16 *restrict x3,
                                               const bf16 *restrict w, int W) {
  const bf16 *w0 = w, *w1 = w + W, *w2 = w + 2 * W, *w3 = w + 3 * W;
  for (int i = 0; i < W; i += CV_VEC)
    chess_prepare_for_pipelining chess_loop_range(CV_W_COL12 / CV_VEC, CV_W_MAX / CV_VEC) {
      aie::accum<accfloat, CV_VEC> acc = aie::mul(aie::load_v<CV_VEC>(x0 + i), aie::load_v<CV_VEC>(w0 + i));
      acc = aie::mac(acc, aie::load_v<CV_VEC>(x1 + i), aie::load_v<CV_VEC>(w1 + i));
      acc = aie::mac(acc, aie::load_v<CV_VEC>(x2 + i), aie::load_v<CV_VEC>(w2 + i));
      acc = aie::mac(acc, aie::load_v<CV_VEC>(x3 + i), aie::load_v<CV_VEC>(w3 + i));
      aie::store_v(v + i, acc.to_vector<float>());
    }
}

/// Two rows at once, v0 from x0..x3 and v1 from x1..x4: the middle rows and w
/// are loaded once (9 loads where two conv_row calls take 16).
static __attribute__((noinline)) void conv_row2(float *restrict v0, float *restrict v1, const bf16 *restrict x0,
                                                const bf16 *restrict x1, const bf16 *restrict x2,
                                                const bf16 *restrict x3, const bf16 *restrict x4,
                                                const bf16 *restrict w, int W) {
  for (int c = 0; c < W; c += CV_VEC)
    chess_prepare_for_pipelining chess_loop_range(CV_W_COL12 / CV_VEC, CV_W_MAX / CV_VEC) {
      aie::vector<bf16, CV_VEC> w0 = aie::load_v<CV_VEC>(w + c);
      aie::vector<bf16, CV_VEC> w1 = aie::load_v<CV_VEC>(w + W + c);
      aie::vector<bf16, CV_VEC> w2 = aie::load_v<CV_VEC>(w + 2 * W + c);
      aie::vector<bf16, CV_VEC> w3 = aie::load_v<CV_VEC>(w + 3 * W + c);
      aie::vector<bf16, CV_VEC> a1 = aie::load_v<CV_VEC>(x1 + c);
      aie::vector<bf16, CV_VEC> a2 = aie::load_v<CV_VEC>(x2 + c);
      aie::vector<bf16, CV_VEC> a3 = aie::load_v<CV_VEC>(x3 + c);
      aie::accum<accfloat, CV_VEC> acc0 = aie::mul(aie::load_v<CV_VEC>(x0 + c), w0);
      acc0 = aie::mac(acc0, a1, w1);
      acc0 = aie::mac(acc0, a2, w2);
      acc0 = aie::mac(acc0, a3, w3);
      aie::store_v(v0 + c, acc0.to_vector<float>());
      aie::accum<accfloat, CV_VEC> acc1 = aie::mul(a1, w0);
      acc1 = aie::mac(acc1, a2, w1);
      acc1 = aie::mac(acc1, a3, w2);
      acc1 = aie::mac(acc1, aie::load_v<CV_VEC>(x4 + c), w3);
      aie::store_v(v1 + c, acc1.to_vector<float>());
    }
}

/// y = silu(v) = v / (1 + 2^(-v log2 e)), rounded to bf16.
static __attribute__((noinline)) void silu_row(bf16 *restrict y, const float *restrict v, int W) {
  const float *restrict v2 = v; // read again at the end, not kept live
  const aie::vector<int32, CV_VEC> magic = aie::broadcast<int32, CV_VEC>(RCP_MAGIC);
  aie::accum<accfloat, CV_VEC> one, bias;
  one.from_vector(aie::broadcast<float, CV_VEC>(1.0f));
  bias.from_vector(aie::broadcast<float, CV_VEC>(EXP2_BIAS));
  for (int i = 0; i < W; i += CV_VEC)
    chess_prepare_for_pipelining chess_loop_range(CV_W_COL12 / CV_VEC, CV_W_MAX / CV_VEC) {
      aie::vector<float, CV_VEC> t = aie::mac(bias, aie::load_v<CV_VEC>(v), NEG_LOG2E).to_vector<float>();
      v += CV_VEC;
      t = aie::max(aie::min(t, EXP2_BIAS + EXP2_CLAMP), EXP2_BIAS - EXP2_CLAMP);
      aie::accum<accfloat, CV_VEC> e(::exp2_bf20_hw((v32accfloat)aie::accum<accfloat, CV_VEC>(t)));
      aie::vector<float, CV_VEC> d = aie::add(e, one).to_vector<float>();
      // r = 1/d: seed r0, then r0 (1 + eps + eps^2), eps = 1 - d r0
      aie::vector<float, CV_VEC> r = aie::sub(magic, d.cast_to<int32>()).cast_to<float>();
      e = aie::msc(one, d, r);
      aie::vector<float, CV_VEC> eps = e.to_vector<float>();
      e = aie::mac(e, eps, eps);
      aie::accum<accfloat, CV_VEC> ra;
      ra.from_vector(r);
      r = aie::mac(ra, r, e.to_vector<float>()).to_vector<float>();
      aie::store_v(y, aie::mul(aie::load_v<CV_VEC>(v2), r).to_vector<bf16>());
      v2 += CV_VEC;
      y += CV_VEC;
    }
}

// conv_out: the fp32 rows between the conv and the SiLU loops (fused, the conv
// value stays live across the SiLU chain and the loop spills), two rows.
extern "C" void conv1d_silu(bf16 *restrict ring, bf16 *restrict w, bf16 *restrict y0, bf16 *restrict y1,
                            float *restrict conv_out, const int32_t *restrict rtp, int32_t W) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int L = rtp[CV_RTP_L];
  unsigned y_odd = 0;
  acquire_greater_equal(CV_LK_W_CONS + CV_LOCK_BASE, 1);
  acquire_greater_equal(CV_LK_X_CONS + CV_LOCK_BASE, CV_STATE);

  int t = 0;
  for (; t + 1 < L; t += 2) {
    acquire_greater_equal(CV_LK_X_CONS + CV_LOCK_BASE, 2);
    conv_row2(conv_out, conv_out + CV_W_MAX, ring + ((t + 0) % CV_RING) * CV_W_MAX,
              ring + ((t + 1) % CV_RING) * CV_W_MAX, ring + ((t + 2) % CV_RING) * CV_W_MAX,
              ring + ((t + 3) % CV_RING) * CV_W_MAX, ring + ((t + 4) % CV_RING) * CV_W_MAX, w, W);
    for (int r = 0; r < 2; r++) {
      // a y lock per row, so one y drains while the other is computed
      acquire_greater_equal(CV_LK_Y_PROD + CV_LOCK_BASE, 1);
      silu_row(y_odd ? y1 : y0, conv_out + r * CV_W_MAX, W);
      release(CV_LK_Y_CONS + CV_LOCK_BASE, 1);
      y_odd ^= 1;
    }
    release(CV_LK_X_PROD + CV_LOCK_BASE, 2); // rows t, t + 1 are out of every later window
  }
  for (; t < L; t++) {
    acquire_greater_equal(CV_LK_X_CONS + CV_LOCK_BASE, 1);
    acquire_greater_equal(CV_LK_Y_PROD + CV_LOCK_BASE, 1);
    conv_row(conv_out, ring + ((t + 0) % CV_RING) * CV_W_MAX, ring + ((t + 1) % CV_RING) * CV_W_MAX,
             ring + ((t + 2) % CV_RING) * CV_W_MAX, ring + ((t + 3) % CV_RING) * CV_W_MAX, w, W);
    silu_row(y_odd ? y1 : y0, conv_out, W);
    release(CV_LK_Y_CONS + CV_LOCK_BASE, 1);
    y_odd ^= 1;
    release(CV_LK_X_PROD + CV_LOCK_BASE, 1);
  }

  // the last 3 rows of [state; x] go back out as the next call's state
  for (int j = 0; j < CV_STATE; j++) {
    bf16 *y = y_odd ? y1 : y0;
    const bf16 *x = ring + ((L + j) % CV_RING) * CV_W_MAX;
    acquire_greater_equal(CV_LK_Y_PROD + CV_LOCK_BASE, 1);
    for (int i = 0; i < W; i += CV_VEC)
      chess_prepare_for_pipelining chess_loop_range(CV_W_COL12 / CV_VEC, CV_W_MAX / CV_VEC) {
        aie::store_v(y + i, aie::load_v<CV_VEC>(x + i));
      }
    release(CV_LK_Y_CONS + CV_LOCK_BASE, 1);
    y_odd ^= 1;
    release(CV_LK_X_PROD + CV_LOCK_BASE, 1);
  }
  release(CV_LK_W_PROD + CV_LOCK_BASE, 1);
}
