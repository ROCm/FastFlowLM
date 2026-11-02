//===- rms_add.cc - rms_add, one core of the rms_add design ------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_add_design.py) does all the locks. It calls
// rms_add_row one time for each row. The numbers come from rms_add_params.hpp,
// which rms_add_design.py --header makes (read-only).
//
// Arithmetic of FLM_Xclbin_AIE4/qwen3_6_moe/rms_norm (h bit-exact, y 1 ulp):
// sum of squares in fp32; the weights as stored (q4nx holds Qwen3.6's 1 + w).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "rms_add_params.hpp"

namespace rms_add {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using accf32 = aie::accum<accfloat, 32>;

/// out = [bf16(h w s) | h], h = bf16(x + r), s = 1 / rms(h).
void add_norm(bf16 *restrict out, const bf16 *restrict x, const bf16 *restrict r, const bf16 *restrict w) {
  bf16 *restrict h = out + OUT_H_OFFSET;
  accf32 s0 = aie::zeros<accfloat, 32>(), s1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D; i += 64) {
    accf32 a0, a1;
    a0.from_vector(aie::load_v<32>(x + i));
    a1.from_vector(aie::load_v<32>(x + i + 32));
    a0 = aie::add(a0, aie::load_v<32>(r + i));
    a1 = aie::add(a1, aie::load_v<32>(r + i + 32));
    v32bf h0 = a0.to_vector<bf16>(), h1 = a1.to_vector<bf16>();
    aie::store_v(h + i, h0);
    aie::store_v(h + i + 32, h1);
    s0 = aie::mac(s0, h0, h0);
    s1 = aie::mac(s1, h1, h1);
  }
  const float sumsq = aie::reduce_add(aie::add(s0.to_vector<float>(), s1.to_vector<float>()));
  const float s = aie::invsqrt(sumsq * (1.0f / D) + EPS);
  // h w is exact in fp32, as in the CPU reference
#pragma clang loop min_iteration_count(D / 64)
  for (int i = 0; i < D; i += 64) {
    v32f p0 = aie::mul(aie::load_v<32>(h + i), aie::load_v<32>(w + i)).to_vector<float>();
    v32f p1 = aie::mul(aie::load_v<32>(h + i + 32), aie::load_v<32>(w + i + 32)).to_vector<float>();
    aie::store_v(out + i, aie::mul(p0, s).to_vector<bf16>());
    aie::store_v(out + i + 32, aie::mul(p1, s).to_vector<bf16>());
  }
}

} // namespace rms_add

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The next row: x, r and out of the slots in pp (PP_IDX_X, PP_IDX_R,
/// PP_IDX_OUT). Then flip each slot.
extern "C" void rms_add_row(bfloat16 *x0, bfloat16 *x1, bfloat16 *r0, bfloat16 *r1, bfloat16 *out0,
                            bfloat16 *out1, bfloat16 *w, int32_t *pp) {
  const bfloat16 *x = pp[rms_add::PP_IDX_X] ? x1 : x0;
  const bfloat16 *r = pp[rms_add::PP_IDX_R] ? r1 : r0;
  bfloat16 *out = pp[rms_add::PP_IDX_OUT] ? out1 : out0;
  pp[rms_add::PP_IDX_X] ^= 1;
  pp[rms_add::PP_IDX_R] ^= 1;
  pp[rms_add::PP_IDX_OUT] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  rms_add::add_norm(out, x, r, w);
}
