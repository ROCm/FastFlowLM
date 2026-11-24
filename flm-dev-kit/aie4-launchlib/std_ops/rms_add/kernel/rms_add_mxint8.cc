//===- rms_add_mxint8.cc - rms_add_mxint8, one core of the design -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_add_mxint8_design.py) does all the locks. Each launch: rms_add_mxint8_take_w one
// time (the first x buffer is w), then rms_add_mxint8_row for each row. A row goes out on the core output
// stream: h (bf16, 2 D bytes), then y as D / 32 MXINT8 blocks of 33 B (put_ms_v32mxint8_ebs32 converts
// 32 fp32 lanes to [E][32 int8]; bit-exact to common/mxint8_ref, HW probe 2026-11-23).
// Arithmetic of rms_add: h = bf16(x + r), sum of squares in fp32, s = invsqrt(mean + EPS), y = (h w) s in fp32.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "rms_add_mxint8_params.hpp"

namespace rms_add_mxint8 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using accf32 = aie::accum<accfloat, 32>;

void add_norm(bf16 *restrict h, const bf16 *restrict x, const bf16 *restrict r, const bf16 *restrict w) {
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
    put_ms((v16int32)h0.cast_to<int32>(), 0);
    put_ms((v16int32)h1.cast_to<int32>(), 0);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
    px += 64;
    pr += 64;
    ph += 64;
  }
  // s in a fixed order of fp32 operations, so the test can model it bit for bit (aie::reduce_add and
  // aie::invsqrt have no known order or rule): lane tree 32 -> 1, then the 0x5f3759df guess and 3 Newton steps.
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
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D / 64; i++) {
    v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
    v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
    put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p0, s), 0);
    put_ms_v32mxint8_ebs32((v32accfloat)aie::mul(p1, s), 0);
    qh += 64;
    qw += 64;
  }
}

} // namespace rms_add_mxint8

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The first x buffer of a launch is w: copy it to the w buffer, then flip the x slot.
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

/// The next row: x and r of the slots in pp (PP_IDX_X, PP_IDX_R), then flip each slot. h is L1 scratch.
extern "C" void rms_add_mxint8_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *h,
                                   bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add_mxint8::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add_mxint8::PP_IDX_R] ? r1 : r0;
  pp[rms_add_mxint8::PP_IDX_X] ^= 1;
  pp[rms_add_mxint8::PP_IDX_R] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  rms_add_mxint8::add_norm(h, x, r, w);
}
