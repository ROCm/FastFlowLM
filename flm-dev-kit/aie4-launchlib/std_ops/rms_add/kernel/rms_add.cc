//===- rms_add.cc - rms_add, one core of the rms_add design ------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_add_design.py) does all the locks. In each launch it calls
// rms_add_take_w one time (the first x buffer is w), then rms_add_row (or rms_add_noh_row
// when out_h = "none") one time for each row.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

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
#include "rms_add_params.hpp"

namespace rms_add {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using accf32 = aie::accum<accfloat, 32>;

/// y = bf16(h w s), h = bf16(x + r), s = 1 / rms(h).
void add_norm(bf16 *restrict y, bf16 *restrict h, const bf16 *restrict x, const bf16 *restrict r,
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
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
    px += 64;
    pr += 64;
    ph += 64;
  }
  const float sumsq = aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>()));
  const float s = aie::invsqrt(sumsq * (1.0f / D) + EPS);
  const bf16 *restrict qh = h, *restrict qw = w;
  bf16 *restrict py = y;
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D / 64; i++) {
    v32f p0 = aie::mul(aie::load_v<32>(qh), aie::load_v<32>(qw)).to_vector<float>();
    v32f p1 = aie::mul(aie::load_v<32>(qh + 32), aie::load_v<32>(qw + 32)).to_vector<float>();
    aie::store_v(py, aie::mul(p0, s).to_vector<bf16>());
    aie::store_v(py + 32, aie::mul(p1, s).to_vector<bf16>());
    qh += 64;
    qw += 64;
    py += 64;
  }
}

} // namespace rms_add

__attribute__((noinline)) static void trace_sync0() { event0(); }
__attribute__((noinline)) static void trace_sync1() { event1(); }

extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

extern "C" void rms_add_take_w(bfloat16 *x0, bfloat16 *x1, bfloat16 *restrict w, int32_t *pp) {
  const bfloat16 *restrict x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  pp[rms_add::PP_IDX_X] ^= 1;
#pragma clang loop min_iteration_count(rms_add::D / 64)
  for (int i = 0; i < rms_add::D / 64; i++) {
    aie::store_v(w, aie::load_v<32>(x));
    aie::store_v(w + 32, aie::load_v<32>(x + 32));
    x += 64;
    w += 64;
  }
}

extern "C" void rms_add_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *out0,
                            bfloat16 *out1, bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add::PP_IDX_R] ? r1 : r0;
  bfloat16 *out = pp[rms_add::PP_IDX_OUT] ? out1 : out0;
  pp[rms_add::PP_IDX_X] ^= 1;
  pp[rms_add::PP_IDX_R] ^= 1;
  pp[rms_add::PP_IDX_OUT] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add::add_norm(out, out + rms_add::OUT_H_OFFSET, x, r, w);
  trace_sync1();
}

extern "C" void rms_add_noh_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *out0,
                                bfloat16 *out1, bfloat16 *h, bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add::PP_IDX_R] ? r1 : r0;
  bfloat16 *out = pp[rms_add::PP_IDX_OUT] ? out1 : out0;
  pp[rms_add::PP_IDX_X] ^= 1;
  pp[rms_add::PP_IDX_R] ^= 1;
  pp[rms_add::PP_IDX_OUT] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  trace_sync0();
  rms_add::add_norm(out, h, x, r, w);
  trace_sync1();
}
