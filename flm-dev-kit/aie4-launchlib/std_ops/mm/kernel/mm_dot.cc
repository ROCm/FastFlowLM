//===- vec_dot_proj.cc -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The vec_dot_proj kernel: for a row x [K] bf16 and each n < N, d = dot(x, W[n]) in fp32, then the bf16 of
// act(d) goes out on the core stream as one int32 word (bf16 bits << 16). All math in fp32 vector operations
// in a fixed order, so the test can model it (see the comments).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "vec_dot_proj_params.hpp"

namespace vec_dot_proj {

using bf16 = bfloat16;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using v16i = aie::vector<int32, 16>;
using accf32 = aie::accum<accfloat, 32>;

/// t = sum of the 32 lanes of a0 + a1 in a fixed order: lane tree 32 -> 1 (the test models it).
static inline __attribute__((always_inline)) float lane_sum(accf32 a0, accf32 a1) {
  v32f t32 = aie::add(a0.to_vector<float>(), a1.to_vector<float>());
  v16f t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  return t[0];
}

static inline __attribute__((always_inline)) v16f mulf(v16f a, v16f b) { return aie::mul(a, b).to_vector<float>(); }

/// sigmoid(d) in each lane, in fp32 in this order: a = min(|d|, 87); n = (a * -log2e + 1.5 2^23) - 1.5 2^23;
/// f = (-a - n LN2_HI) - n LN2_LO; p = Horner 1/720 .. 1 in f (7 terms); e = p * 2^n; q = 1 + e;
/// r = 0x7EF311C3 - q (int), 4 x r = r (2 - q r); sig = d >= 0 ? r : e r.
static __attribute__((noinline)) v16f sigmoid_f32(v16f d) {
  const v16i di = d.cast_to<int32>();
  const v16f a = aie::min(aie::bit_and(di, aie::broadcast<int32, 16>(0x7fffffff)).cast_to<float>(),
                          aie::broadcast<float, 16>(87.0f));
  const v16f na = aie::bit_or(a.cast_to<int32>(), aie::broadcast<int32, 16>((int32)0x80000000)).cast_to<float>();
  const v16f magic = aie::broadcast<float, 16>(12582912.0f);
  const v16f nm = aie::add(aie::mul(a, -1.44269504f).to_vector<float>(), magic);
  const v16f n = aie::sub(nm, magic);
  v16f f = aie::sub(na, aie::mul(n, 0.693359375f).to_vector<float>());
  f = aie::sub(f, aie::mul(n, -2.12194440e-4f).to_vector<float>());
  v16f p = aie::broadcast<float, 16>(1.0f / 720);
  const float coef[6] = {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  for (int i = 0; i < 6; i++)
    p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(coef[i]));
  const v16i ni = aie::sub(nm.cast_to<int32>(), aie::broadcast<int32, 16>(0x4B400000));
  const v16f scale = aie::upshift(aie::add(ni, aie::broadcast<int32, 16>(127)), 23).cast_to<float>();
  const v16f e = aie::mul(p, scale).to_vector<float>();
  const v16f q = aie::add(e, aie::broadcast<float, 16>(1.0f));
  v16f r = aie::sub(aie::broadcast<int32, 16>(0x7EF311C3), q.cast_to<int32>()).cast_to<float>();
  for (int k = 0; k < 4; k++)
    r = mulf(r, aie::sub(aie::broadcast<float, 16>(2.0f), mulf(q, r)));
  const v16f er = mulf(e, r);
  return aie::select(r, er, aie::lt(di, aie::zeros<int32, 16>()));
}

/// The bf16 word (bf16 bits << 16) of act(d), RNE. act in fp32: 0 d; 1 GELU tanh form d sig(c (d + 0.044715 d^3))
/// with c = 2 sqrt(2 / pi) and d^3 = (d d) d; 2 silu d sig(d); 3 sig(d).
static __attribute__((noinline)) int32_t act_word(float d, int32_t act) {
  const v16f t = aie::broadcast<float, 16>(d);
  v16f s = t;
  if (act == ACT_SIGMOID) {
    s = sigmoid_f32(t);
  } else if (act == ACT_SILU) {
    s = mulf(t, sigmoid_f32(t));
  } else if (act == ACT_GELU) {
    const v16f t3 = mulf(mulf(t, t), t);
    const v16f u = aie::add(t, aie::mul(t3, 0.044715f).to_vector<float>());
    s = mulf(t, sigmoid_f32(aie::mul(u, 1.5957691216f).to_vector<float>()));
  }
  const uint32_t w = (uint32_t)s.cast_to<int32>()[0];
  return (int32_t)(((w + 0x7fffu + ((w >> 16) & 1u)) >> 16) << 16);
}

} // namespace vec_dot_proj

using namespace vec_dot_proj;

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// One row: for each n, d0 / d1 = mac over the K / 64 chunks of x[0:32] W[n][0:32] / x[32:64] W[n][32:64]
/// (lane j of d0 adds chunk by chunk), d = lane_sum(d0, d1); then the word of act(d) goes out on the stream,
/// with TLAST on the last word of the row.
extern "C" void vec_dot_proj_row(bf16 *x0, bf16 *x1, bf16 *w, int32_t *rtp, int32_t *pp) {
  const bf16 *restrict x = pp[PP_IDX_X] ? x1 : x0;
  pp[PP_IDX_X] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int32_t act = rtp[RTP_IDX_ACT];
  for (int n = 0; n < N; n++) {
    const bf16 *restrict px = x, *restrict pw = w + n * K;
    accf32 d0 = aie::zeros<accfloat, 32>(), d1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(K / 64)
    for (int i = 0; i < K / 64; i++) {
      d0 = aie::mac(d0, aie::load_v<32>(px), aie::load_v<32>(pw));
      d1 = aie::mac(d1, aie::load_v<32>(px + 32), aie::load_v<32>(pw + 32));
      px += 64;
      pw += 64;
    }
    // TLAST on the last word of a row: the core stream keeps a part beat (512 bits) until TLAST (NOTES).
    put_ms(act_word(lane_sum(d0, d1), act), n == N - 1);
  }
}
