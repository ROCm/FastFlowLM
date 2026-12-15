//===- rms_add_q8_1.cc - rms_add_q8_1, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each launch: rms_add_q8_1_take_w once, then rms_add_q8_1_row (r = bf16) or
// rms_add_q8_1_rq8_row (r = q8_1) per row.
// When WRITE_H != 0, streams [h (bf16, 2 D B) | y (Q8_1, Y_ROW_BYTES)];
// when WRITE_H == 0 (out_h = "none"), streams [y (Q8_1, Y_ROW_BYTES)] only.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_q8_1.hpp"

#undef FMT_X
#undef X_BLOCK_VALS
#undef X_BLOCK_BYTES
#undef FMT_R
#undef R_BLOCK_VALS
#undef R_BLOCK_BYTES
#undef FMT_W
#undef W_BLOCK_VALS
#undef W_BLOCK_BYTES
#undef FMT_Y
#undef Y_BLOCK_VALS
#undef Y_BLOCK_BYTES
#undef FMT_OUT_H
#undef OUT_H_BLOCK_VALS
#undef OUT_H_BLOCK_BYTES
#undef FMT_YH
#undef YH_BLOCK_VALS
#undef YH_BLOCK_BYTES
#include "rms_add_q8_1_params.hpp"

namespace rms_add_q8_1 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) void finish_norm(const bf16 *restrict h,
                                                              const bf16 *restrict w, accf32 s0, accf32 s1) {
  v32f t32 = aie::add(s0.to_vector<float>(), s1.to_vector<float>());
  v16f t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  v16f m = aie::mul(aie::broadcast<float, 16>(t[0]), 1.0f / D).to_vector<float>();
  m = aie::add(m, aie::broadcast<float, 16>(EPS));
  v16f half = aie::mul(m, 0.5f).to_vector<float>();
  v16f y = aie::sub(aie::broadcast<int32, 16>(0x5f3759df), aie::downshift(m.cast_to<int32>(), 1)).cast_to<float>();
  for (int k = 0; k < 3; k++) {
    v16f a = aie::mul(y, y).to_vector<float>();
    v16f b = aie::mul(half, a).to_vector<float>();
    v16f c = aie::sub(aie::broadcast<float, 16>(1.5f), b);
    y = aie::mul(y, c).to_vector<float>();
  }
  const float s = y[0];
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
  alignas(32) bf16 ds_buf[16];
  const bf16 *restrict qh = h, *restrict qw = w;
  constexpr int GROUPS = D / 256;
  for (int g = 0; g < GROUPS; ++g) {
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; ++b) {
      const v32f p = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
      const v32f v = aie::mul(p, s).to_vector<float>();
      qh += 32;
      qw += 32;
      const int32 imax = aie::reduce_max(aie::bit_and(v.cast_to<int32>(), kAbsMask));
      const float amax = __builtin_bit_cast(float, imax);
      const bf16 db = (bf16)(amax * (1.0f / 127.0f));
      const float df = (float)db;
      const float rc = (df > 0.0f) ? aie::inv(df) : 0.0f;
      const float inv_d = rc * (2.0f - df * rc);
      const v32f scaled = aie::mul(v, inv_d).to_vector<float>();
      const aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
      put_ms((v8int32)q, 0);
      const int sum_q = (int)aie::reduce_add(q.unpack());
      ds_buf[b] = db;
      ds_buf[8 + b] = (bf16)(df * aie::to_float(sum_q));
    }
    put_ms((v8int32)aie::load_v<16>(ds_buf), (g == GROUPS - 1) ? 1 : 0);
  }
}

void add_norm_bf16(bf16 *restrict h, const bf16 *restrict x, const bf16 *restrict r,
                   const bf16 *restrict w) {
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  const bf16 *restrict px = x, *restrict pr = r;
  bf16 *restrict ph = h;
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D / 64; i++) {
    accf32 a0, a1;
    a0.from_vector(aie::load_v<32>(px));
    a1.from_vector(aie::load_v<32>(px + 32));
    a0 = aie::add(a0, aie::load_v<32>(pr));
    a1 = aie::add(a1, aie::load_v<32>(pr + 32));
    v32bf h0 = a0.to_vector<bf16>(), h1 = a1.to_vector<bf16>();
    aie::store_v(ph, h0);
    aie::store_v(ph + 32, h1);
    if constexpr (WRITE_H != 0) {
      put_ms((v16int32)h0.cast_to<int32>(), 0);
      put_ms((v16int32)h1.cast_to<int32>(), 0);
    }
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
    px += 64;
    pr += 64;
    ph += 64;
  }
  finish_norm(h, w, s0, s1);
}

void add_norm_rq8(bf16 *restrict h, const bf16 *restrict x, const uint8_t *restrict r,
                  const bf16 *restrict w) {
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  const bf16 *restrict px = x;
  bf16 *restrict ph = h;
  constexpr int GROUPS = D / 256;
  for (int g = 0; g < GROUPS; ++g) {
    const int8 *restrict qs = (const int8 *)(r + g * 288);
    const aie::vector<bf16, 16> ds = aie::load_v<16>((const bf16 *)(r + g * 288 + 256));
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; b += 2) {
      accf32 a0 = aie::mul(aie::to_float<float>(aie::load_v<32>(qs + b * 32), 0), (float)ds[b]);
      accf32 a1 = aie::mul(aie::to_float<float>(aie::load_v<32>(qs + (b + 1) * 32), 0), (float)ds[b + 1]);
      a0 = aie::add(a0, aie::load_v<32>(px));
      a1 = aie::add(a1, aie::load_v<32>(px + 32));
      const v32bf h0 = a0.to_vector<bf16>(), h1 = a1.to_vector<bf16>();
      aie::store_v(ph, h0);
      aie::store_v(ph + 32, h1);
      if constexpr (WRITE_H != 0) {
        put_ms((v16int32)h0.cast_to<int32>(), 0);
        put_ms((v16int32)h1.cast_to<int32>(), 0);
      }
      s0 = aie::mac(s0, h0, h0);
      s1 = aie::mac(s1, h1, h1);
      px += 64;
      ph += 64;
    }
  }
  finish_norm(h, w, s0, s1);
}

} // namespace rms_add_q8_1

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void rms_add_q8_1_take_w(bfloat16 *x0, bfloat16 *x1, bfloat16 *restrict w, int32_t *pp) {
  const bfloat16 *restrict x = pp[rms_add_q8_1::PP_IDX_X] ? x1 : x0;
  pp[rms_add_q8_1::PP_IDX_X] ^= 1;
#pragma clang loop min_iteration_count(rms_add_q8_1::D / 64)
  for (int i = 0; i < rms_add_q8_1::D / 64; i++) {
    aie::store_v(w, aie::load_v<32>(x));
    aie::store_v(w + 32, aie::load_v<32>(x + 32));
    x += 64;
    w += 64;
  }
}

extern "C" void rms_add_q8_1_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *h,
                                 bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_q8_1::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add_q8_1::PP_IDX_R] ? r1 : r0;
  pp[rms_add_q8_1::PP_IDX_X] ^= 1;
  pp[rms_add_q8_1::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  rms_add_q8_1::add_norm_bf16(h, x, r, w);
}

extern "C" void rms_add_q8_1_rq8_row(bfloat16 *x0, bfloat16 *x1, int32_t *r0, int32_t *r1, bfloat16 *h,
                                     bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_q8_1::PP_IDX_X] ? x1 : x0;
  const uint8_t *r = (const uint8_t *)(pp[rms_add_q8_1::PP_IDX_R] ? r1 : r0);
  pp[rms_add_q8_1::PP_IDX_X] ^= 1;
  pp[rms_add_q8_1::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  rms_add_q8_1::add_norm_rq8(h, x, r, w);
}
