//===- rms_add_mxint8.cc - rms_add_mxint8, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each launch: rms_add_mxint8_take_w once, then rms_add_mxint8_row (r = bf16) or
// rms_add_mxint8_rmx_row (r = mx33) per row.
// When WRITE_H != 0, streams [h (bf16, 2 D B) | y (MX33, Y_ROW_BYTES)];
// when WRITE_H == 0 (out_h = "none"), streams [y (MX33, Y_ROW_BYTES)] only.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_mx.hpp"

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
#include "rms_add_mxint8_params.hpp"

namespace rms_add_mxint8 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v64bf = aie::vector<bf16, 64>;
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
    put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p1, s), 1);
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

void add_norm_rmx(bf16 *restrict h, const bf16 *restrict x, const int8_t *restrict r,
                  const bf16 *restrict w) {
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
  finish_norm(h, w, s0, s1);
}

} // namespace rms_add_mxint8

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void rms_add_mxint8_init(int32_t *pp, int32_t *ident) {
  for (int32_t i = 0; i < rms_add_mxint8::PP_LEN; i++)
    pp[i] = 0;
  aie4_common::mx_load_identity((int8_t *)ident, 127);
}

extern "C" void rms_add_mxint8_take_w(bfloat16 *x0, bfloat16 *x1, bfloat16 *restrict w, int32_t *pp) {
  const bfloat16 *restrict x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
#pragma clang loop min_iteration_count(rms_add_mxint8::D / 64)
  for (int i = 0; i < rms_add_mxint8::D / 64; i++) {
    aie::store_v(w, aie::load_v<32>(x));
    aie::store_v(w + 32, aie::load_v<32>(x + 32));
    x += 64;
    w += 64;
  }
}

extern "C" void rms_add_mxint8_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *h,
                                   bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add_mxint8::PP_IDX_R] ? r1 : r0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  pp[rms_add_mxint8::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::add_norm_bf16(h, x, r, w);
  trace_sync1();
}

extern "C" void rms_add_mxint8_rmx_row(bfloat16 *x0, bfloat16 *x1, int32_t *r0, int32_t *r1, bfloat16 *h,
                                       bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const int8_t *r = (const int8_t *)(pp[rms_add_mxint8::PP_IDX_R] ? r1 : r0);
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  pp[rms_add_mxint8::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add_mxint8::add_norm_rmx(h, x, r, w);
  trace_sync1();
}
