//===- vec_dot_proj_mxint8.cc ----------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The vec_dot_proj_mxint8 kernel: the x row (K / 32 MX36 units) is dequantized into xb [K] bf16 (exact),
// then as vec_dot_proj/bf16: for each n < N, d = dot(x, W[n]) in fp32, then the bf16 of
// act(d) goes out on the core stream as one int32 word (bf16 bits << 16). All math in fp32 vector operations
// in a fixed order, so the test can model it (see the comments).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "vec_dot_proj_mxint8_params.hpp"

namespace vec_dot_proj_mxint8 {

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

/// The identity MX matrix (B of the MMAC, from moe_combine/mxint8): column c has m = 64 at k = c, E = 127 in
/// its own block (c / 32), E = 0 and m = 0 in the other. Unit j (132 B): columns 2j, 2j + 1, each [block 0][block 1].
/// The matrix register keeps it; nothing else in this ELF writes it.
__attribute__((noinline)) static void load_identity(int8_t *restrict id) {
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

/// 128 MX36 values (16 blocks of 8, 144 B at any 4 B address).
static inline v128mxint8_ebs8 load_unit(const int8_t *p) {
  v128mxint8_ebs8_unaligned *restrict pA = (v128mxint8_ebs8_unaligned *)p;
  fifo_state_t f;
  addr_t cnt = 0;
  fifo_ld_reset(pA, f);
  return fifo_ld_pop_2d_byte(pA, f, 0, 0, cnt, 0);
}

} // namespace vec_dot_proj_mxint8

using namespace vec_dot_proj_mxint8;

/// Once before the forever loop: the ping-pong buffer to 0 and the identity matrix to the matrix register.
extern "C" void vec_dot_proj_mxint8_init(int32_t *pp, int8_t *id) {
  for (int32_t i = 0; i < PP_LEN; i++)
    pp[i] = 0;
  load_identity(id);
}

/// One row: x (MX36) to xb (bf16) with the identity MMAC, 64 values a step; then for each n, d0 / d1 = mac over the K / 64 chunks of x[0:32] W[n][0:32] / x[32:64] W[n][32:64]
/// (lane j of d0 adds chunk by chunk), d = lane_sum(d0, d1); then the word of act(d) goes out on the stream,
/// with TLAST on the last word of the row.
extern "C" void vec_dot_proj_mxint8_row(int8_t *x0, int8_t *x1, bf16 *xb, bf16 *w, int32_t *rtp, int32_t *pp) {
  const int8_t *restrict xq = pp[PP_IDX_X] ? x1 : x0;
  pp[PP_IDX_X] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int u = 0; u < K / 128; u++) {
    const v128mxint8_ebs8 a = load_unit(xq + u * 144);
    aie::accum<accfloat, 64> y0(mac_conf(extract_v64mxint8_ebs8(a, 0), v64accfloat{}, 1));
    aie::accum<accfloat, 64> y1(mac_conf(extract_v64mxint8_ebs8(a, 1), v64accfloat{}, 1));
    aie::store_v(xb + u * 128, y0.to_vector<bf16>());
    aie::store_v(xb + u * 128 + 64, y1.to_vector<bf16>());
  }
  const bf16 *restrict x = xb;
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
