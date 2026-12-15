//===- rms_add_mxint8.cc - rms_add_mxint8, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each launch: rms_add_mxint8_take_w for g = 0..GROUPS-1, then per token/group:
//   - r = none         : rms_add_mxint8_norm_only_row (uses ra_ssq_bf16 asm)
//   - scale = none     : rms_add_mxint8_row (r=bf16) or rms_add_mxint8_rmx_row (r=mx33)
//   - scale = bf16_word: rms_add_mxint8_scaled_row (r=bf16) or rms_add_mxint8_scaled_rmx_row (r=mx33)
// Streams [h | y] when WRITE_H != 0, or [y] when WRITE_H == 0 on core MS0.
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <cstdint>

#include "aie4_math.hpp"
#include "aie4_mx.hpp"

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
#include "rms_add_mxint8_params.hpp"

extern "C" void ra_ssq_bf16(const bfloat16 *x, float *acc64, int n128);

namespace rms_add_mxint8 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v64bf = aie::vector<bf16, 64>;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) float bits_to_f32(int32_t w) {
  union { int32_t i; float f; } u{w};
  return u.f;
}

static inline __attribute__((always_inline)) void finish_norm(const bf16 *restrict h, const bf16 *restrict w,
                                                              accf32 s0, accf32 s1, int last_group) {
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
  const bf16 *restrict qh = h, *restrict qw = w;
  if constexpr (D / 64 > 1) {
#pragma clang loop min_iteration_count(D / 64 - 1)
    for (int i = 0; i < D / 64 - 1; i++) {
      v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
      v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
      put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p0, s), 0);
      put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p1, s), 0);
      qh += 64;
      qw += 64;
    }
  }
  {
    v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
    v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
    put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p0, s), 0);
    put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p1, s), last_group);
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

void add_norm_rmx(bf16 *restrict h, const bf16 *restrict x, const int8_t *restrict r, const bf16 *restrict w,
                  int last_group) {
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  const bf16 *restrict px = x;
  bf16 *restrict ph = h;
  v128mxint8_ebs32_unaligned *restrict pR = (v128mxint8_ebs32_unaligned *)r;
  fifo_state_t fr;
  fifo_ld_reset(pR, fr);
#pragma clang loop min_iteration_count(D / 128)
  for (int u = 0; u < D / 128; u++) {
    if constexpr (D > 4096) {
      if (u > 0 && (u & 31) == 0)
        fifo_ld_fill(pR, fr);
    }
    const v128mxint8_ebs32 rq = fifo_ld_pop(pR, fr);
    const aie::accum<accfloat, 64> ra0(mac_conf(extract_v64mxint8_ebs32(rq, 0), v64accfloat{}, 1));
    const aie::accum<accfloat, 64> ra1(mac_conf(extract_v64mxint8_ebs32(rq, 1), v64accfloat{}, 1));
    accf32 a0 = aie::add(ra0.extract<32>(0), aie::load_v<32>(px));
    accf32 a1 = aie::add(ra0.extract<32>(1), aie::load_v<32>(px + 32));
    accf32 a2 = aie::add(ra1.extract<32>(0), aie::load_v<32>(px + 64));
    accf32 a3 = aie::add(ra1.extract<32>(1), aie::load_v<32>(px + 96));
    const v32bf h0 = a0.to_vector<bf16>(), h1 = a1.to_vector<bf16>();
    const v32bf h2 = a2.to_vector<bf16>(), h3 = a3.to_vector<bf16>();
    aie::store_v(ph, h0);
    aie::store_v(ph + 32, h1);
    aie::store_v(ph + 64, h2);
    aie::store_v(ph + 96, h3);
    if constexpr (WRITE_H != 0) {
      put_ms((v16int32)h0.cast_to<int32>(), 0);
      put_ms((v16int32)h1.cast_to<int32>(), 0);
      put_ms((v16int32)h2.cast_to<int32>(), 0);
      put_ms((v16int32)h3.cast_to<int32>(), 0);
    }
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
    s0 = aie::mac(s0, h2, h2);
    s1 = aie::mac(s1, h3, h3);
    px += 128;
    ph += 128;
  }
  finish_norm(h, w, s0, s1, last_group);
}

void scaled_add_norm_rmx(bf16 *restrict h, const bf16 *restrict x, const int8_t *restrict r, const bf16 *restrict w,
                         float alpha, int last_group) {
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
  const bf16 *restrict px = x;
  bf16 *restrict ph = h;
  v128mxint8_ebs32_unaligned *restrict pR = (v128mxint8_ebs32_unaligned *)r;
  fifo_state_t fr;
  fifo_ld_reset(pR, fr);
#pragma clang loop min_iteration_count(D / 128)
  for (int u = 0; u < D / 128; u++) {
    if constexpr (D > 4096) {
      if (u > 0 && (u & 31) == 0)
        fifo_ld_fill(pR, fr);
    }
    const v128mxint8_ebs32 rq = fifo_ld_pop(pR, fr);
    const aie::accum<accfloat, 64> ra0(mac_conf(extract_v64mxint8_ebs32(rq, 0), v64accfloat{}, 1));
    const aie::accum<accfloat, 64> ra1(mac_conf(extract_v64mxint8_ebs32(rq, 1), v64accfloat{}, 1));
    accf32 a0, a1, a2, a3;
    a0.from_vector(aie::load_v<32>(px));
    a1.from_vector(aie::load_v<32>(px + 32));
    a2.from_vector(aie::load_v<32>(px + 64));
    a3.from_vector(aie::load_v<32>(px + 96));
    a0 = aie::mac(a0, ra0.extract<32>(0).to_vector<float>(), alpha);
    a1 = aie::mac(a1, ra0.extract<32>(1).to_vector<float>(), alpha);
    a2 = aie::mac(a2, ra1.extract<32>(0).to_vector<float>(), alpha);
    a3 = aie::mac(a3, ra1.extract<32>(1).to_vector<float>(), alpha);
    const v32bf h0 = a0.to_vector<bf16>(), h1 = a1.to_vector<bf16>();
    const v32bf h2 = a2.to_vector<bf16>(), h3 = a3.to_vector<bf16>();
    aie::store_v(ph, h0);
    aie::store_v(ph + 32, h1);
    aie::store_v(ph + 64, h2);
    aie::store_v(ph + 96, h3);
    if constexpr (WRITE_H != 0) {
      put_ms((v16int32)h0.cast_to<int32>(), 0);
      put_ms((v16int32)h1.cast_to<int32>(), 0);
      put_ms((v16int32)h2.cast_to<int32>(), 0);
      put_ms((v16int32)h3.cast_to<int32>(), 0);
    }
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
    s0 = aie::mac(s0, h2, h2);
    s1 = aie::mac(s1, h3, h3);
    px += 128;
    ph += 128;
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

} // namespace rms_add_mxint8

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void zero_int32(int32_t *p, int32_t n) { aie4_common::zero_int32(p, n); }

extern "C" void rms_add_mxint8_init(int32_t *pp, int32_t *ident) {
  aie4_common::zero_int32(pp, rms_add_mxint8::PP_LEN);
  aie4_common::mx_load_identity(reinterpret_cast<int8_t *>(ident), 127);
}

extern "C" void rms_add_mxint8_take_w(bfloat16 *x0, bfloat16 *x1, bfloat16 *restrict w, int32_t g, int32_t *pp) {
  const bfloat16 *restrict x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  bfloat16 *restrict dst = w + g * rms_add_mxint8::D;
#pragma clang loop min_iteration_count(rms_add_mxint8::D / 64)
  for (int i = 0; i < rms_add_mxint8::D / 64; i++) {
    aie::store_v(dst, aie::load_v<32>(x));
    aie::store_v(dst + 32, aie::load_v<32>(x + 32));
    x += 64;
    dst += 64;
  }
}

extern "C" void rms_add_mxint8_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *h,
                                   bfloat16 *w, int32_t g, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add_mxint8::PP_IDX_R] ? r1 : r0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  pp[rms_add_mxint8::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::add_norm(h, x, r, w + g * rms_add_mxint8::D, g == rms_add_mxint8::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_mxint8_rmx_row(bfloat16 *x0, bfloat16 *x1, int32_t *r0, int32_t *r1, bfloat16 *h,
                                       bfloat16 *w, int32_t g, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const int8_t *r = reinterpret_cast<const int8_t *>(pp[rms_add_mxint8::PP_IDX_R] ? r1 : r0);
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  pp[rms_add_mxint8::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::add_norm_rmx(h, x, r, w + g * rms_add_mxint8::D, g == rms_add_mxint8::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_mxint8_scaled_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, int32_t *s0,
                                          int32_t *s1, bfloat16 *h, bfloat16 *w, int32_t g, int32_t *pp,
                                          const int32_t *rtp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const int rp = pp[rms_add_mxint8::PP_IDX_R];
  const bfloat16 *r = rp ? r1 : r0;
  const int32_t *s = rp ? s1 : s0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  if (g == rms_add_mxint8::GROUPS - 1)
    pp[rms_add_mxint8::PP_IDX_R] = rp ^ 1;
  const float alpha = rms_add_mxint8::bits_to_f32(rtp[rms_add_mxint8::RTP_IDX_SCALE_MULT]) *
                      rms_add_mxint8::bits_to_f32(s[g]);
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::scaled_add_norm(h, x, r, w + g * rms_add_mxint8::D, alpha, g == rms_add_mxint8::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_mxint8_scaled_rmx_row(bfloat16 *x0, bfloat16 *x1, int32_t *r0, int32_t *r1, int32_t *s0,
                                              int32_t *s1, bfloat16 *h, bfloat16 *w, int32_t g, int32_t *pp,
                                              const int32_t *rtp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const int rp = pp[rms_add_mxint8::PP_IDX_R];
  const int8_t *r = reinterpret_cast<const int8_t *>(rp ? r1 : r0);
  const int32_t *s = rp ? s1 : s0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  if (g == rms_add_mxint8::GROUPS - 1)
    pp[rms_add_mxint8::PP_IDX_R] = rp ^ 1;
  const float alpha = rms_add_mxint8::bits_to_f32(rtp[rms_add_mxint8::RTP_IDX_SCALE_MULT]) *
                      rms_add_mxint8::bits_to_f32(s[g]);
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::scaled_add_norm_rmx(h, x, r, w + g * rms_add_mxint8::D, alpha, g == rms_add_mxint8::GROUPS - 1);
  trace_sync1();
}

extern "C" void rms_add_mxint8_norm_only_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *w, int32_t g, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::norm_only(x, w + g * rms_add_mxint8::D, g == rms_add_mxint8::GROUPS - 1);
  trace_sync1();
}
