//===- rms_add.cc - rms_add (bf16), one core of the design -------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each launch: rms_add_take_w for g = 0..GROUPS-1, then per token/group:
//   - r = none        : rms_add_norm_only_row (uses ra_ssq_bf16 asm when D>=512)
//   - scale = none    : rms_add_row           (h = bf16(x + r), y = rmsnorm(h)*w[g])
//   - scale = bf16_word: rms_add_scaled_row   (h = bf16(x + (mult*scale[g])*r), y = rmsnorm(h)*w[g])
// Streams [h | y] when WRITE_H != 0, or [y] when WRITE_H == 0 on core MS0.
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <cstdint>

#include "aie4_math.hpp"

#undef FMT_X
#undef X_BLOCK_VALS
#undef X_BLOCK_BYTES
#undef FMT_R
#undef R_BLOCK_VALS
#undef R_BLOCK_BYTES
#undef FMT_SCALE
#undef SCALE_BLOCK_VALS
#undef SCALE_BLOCK_BYTES
#undef FMT_W
#undef W_BLOCK_VALS
#undef W_BLOCK_BYTES
#undef FMT_Y
#undef Y_BLOCK_VALS
#undef Y_BLOCK_BYTES
#undef FMT_OUT_H
#undef OUT_H_BLOCK_VALS
#undef OUT_H_BLOCK_BYTES
#include "rms_add_params.hpp"

extern "C" void ra_ssq_bf16(const bfloat16 *x, float *acc64, int n128);

namespace rms_add {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) float bits_to_f32(int32_t w) {
  union { int32_t i; float f; } u{w};
  return u.f;
}

static inline __attribute__((always_inline)) void finish_norm(const bf16 *restrict h, const bf16 *restrict w,
                                                              accf32 s0, accf32 s1, int last_group) {
  const float sumsq = aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>()));
  const float s = aie::invsqrt(sumsq * (1.0f / D) + EPS);
  const bf16 *restrict qh = h, *restrict qw = w;
  if constexpr (D / 64 > 1) {
#pragma clang loop min_iteration_count(D / 64 - 1)
    for (int i = 0; i < D / 64 - 1; i++) {
      v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
      v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
      v32bf y0 = aie::mul(p0, s).to_vector<bf16>();
      v32bf y1 = aie::mul(p1, s).to_vector<bf16>();
      put_ms((v16int32)y0.cast_to<int32>(), 0);
      put_ms((v16int32)y1.cast_to<int32>(), 0);
      qh += 64;
      qw += 64;
    }
  }
  {
    v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
    v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
    v32bf y0 = aie::mul(p0, s).to_vector<bf16>();
    v32bf y1 = aie::mul(p1, s).to_vector<bf16>();
    put_ms((v16int32)y0.cast_to<int32>(), 0);
    put_ms((v16int32)y1.cast_to<int32>(), last_group);
  }
}

void add_norm(bf16 *restrict h, const bf16 *restrict x, const bf16 *restrict r, const bf16 *restrict w,
              int last_group) {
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
  finish_norm(h, w, s0, s1, last_group);
}

void scaled_add_norm(bf16 *restrict h, const bf16 *restrict x, const bf16 *restrict r, const bf16 *restrict w,
                     float alpha, int last_group) {
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  const bf16 *restrict px = x, *restrict pr = r;
  bf16 *restrict ph = h;
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D / 64; i++) {
    accf32 a0, a1, r0a, r1a;
    a0.from_vector(aie::load_v<32>(px));
    a1.from_vector(aie::load_v<32>(px + 32));
    r0a.from_vector(aie::load_v<32>(pr));
    r1a.from_vector(aie::load_v<32>(pr + 32));
    a0 = aie::mac(a0, r0a.to_vector<float>(), alpha);
    a1 = aie::mac(a1, r1a.to_vector<float>(), alpha);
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
  finish_norm(h, w, s0, s1, last_group);
}

void norm_only(const bf16 *restrict x, const bf16 *restrict w, int last_group) {
  accf32 s0, s1;
  if constexpr (D >= 512 && (D % 128) == 0) {
    alignas(64) float acc64[64];
    ra_ssq_bf16(x, acc64, D / 128);
    s0.from_vector(aie::load_v<32>(acc64));
    s1.from_vector(aie::load_v<32>(acc64 + 32));
  } else {
    s0 = aie::zeros<accfloat, 32>();
    s1 = aie::zeros<accfloat, 32>();
    const bf16 *restrict px = x;
#pragma clang loop min_iteration_count(D / 64)
    for (int i = 0; i < D / 64; i++) {
      v32bf x0 = aie::load_v<32>(px), x1 = aie::load_v<32>(px + 32);
      s0 = aie::mac(s0, x0, x0);
      s1 = aie::mac(s1, x1, x1);
      px += 64;
    }
  }
  finish_norm(x, w, s0, s1, last_group);
}

} // namespace rms_add

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void zero_int32(int32_t *p, int32_t n) { aie4_common::zero_int32(p, n); }

extern "C" void rms_add_take_w(bfloat16 *x0, bfloat16 *x1, bfloat16 *restrict w, int32_t g, int32_t *pp) {
  const bfloat16 *restrict x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  pp[rms_add::PP_IDX_X] ^= 1;
  bfloat16 *restrict dst = w + g * rms_add::D;
#pragma clang loop min_iteration_count(rms_add::D / 64)
  for (int i = 0; i < rms_add::D / 64; i++) {
    aie::store_v(dst, aie::load_v<32>(x));
    aie::store_v(dst + 32, aie::load_v<32>(x + 32));
    x += 64;
    dst += 64;
  }
}

extern "C" void rms_add_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *h, bfloat16 *w,
                            int32_t g, int32_t *pp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add::PP_IDX_R] ? r1 : r0;
  pp[rms_add::PP_IDX_X] ^= 1;
  pp[rms_add::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add::add_norm(h, x, r, w + g * rms_add::D, g == rms_add::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_scaled_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, int32_t *s0, int32_t *s1,
                                   bfloat16 *h, bfloat16 *w, int32_t g, int32_t *pp, const int32_t *rtp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  const int rp = pp[rms_add::PP_IDX_R];
  const bfloat16 *r = rp ? r1 : r0;
  const int32_t *s = rp ? s1 : s0;
  pp[rms_add::PP_IDX_X] ^= 1;
  if (g == rms_add::GROUPS - 1)
    pp[rms_add::PP_IDX_R] = rp ^ 1;
  const float alpha = rms_add::bits_to_f32(rtp[rms_add::RTP_IDX_SCALE_MULT]) * rms_add::bits_to_f32(s[g]);
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add::scaled_add_norm(h, x, r, w + g * rms_add::D, alpha, g == rms_add::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_norm_only_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *w, int32_t g, int32_t *pp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  pp[rms_add::PP_IDX_X] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add::norm_only(x, w + g * rms_add::D, g == rms_add::GROUPS - 1);
  trace_sync1();
}
