//===- rms_gated.cc - the gated norm, one core of rms_gated -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The core body (iron/rms_gated_design.py) does all the locks. It calls
// rms_gated_chunk one time for each chunk (CHUNK_HEADS heads). The numbers
// come from rms_gated_params.hpp, which rms_gated_design.py --header makes
// (read-only).
//
// y = bf16(x w s silu(z)), s = 1 / rms(x) of the head; sum of squares in fp32.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "rms_gated_params.hpp"

namespace rms_gated {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using accf32 = aie::accum<accfloat, 32>;

// The AIE4 aie_api has no vector exp2, and aie::inv is 32 scalar INVs. Thus
// silu uses only mul / add and one float -> int conversion. The two loops
// below are noinline: one long loop body does not pipeline.

/// e = exp(-|z|) over a chunk: 2^t, t = -|z| log2(e) clamped to -126,
/// t = k + f (the 1.5 * 2^23 rounding trick), 2^f a degree-4 series,
/// 2^k put into the exponent bits.
__attribute__((noinline)) void exp_neg_abs(float *restrict e, const bf16 *restrict z) {
  constexpr float round = 12582912.0f; // 1.5 * 2^23
  for (int i = 0; i < CHUNK_LEN; i += 32) {
    v32f zf = aie::mul(aie::load_v<32>(z + i), bf16(1.0f)).to_vector<float>();
    v32f t = aie::mul(aie::abs(zf), -1.44269504f).to_vector<float>();
    t = aie::max(t, -126.0f);
    v32f m = aie::add(t, round);
    v32f f = aie::sub(t, aie::sub(m, round));
    v32f k127 = aie::sub(m, round - 127.0f);
    v32f p2k = aie::vector_cast<float>(aie::to_fixed<int32>(k127, 23));
    accf32 p(aie::broadcast<float, 32>(0.0096181291f));
    for (float c : {0.0555041087f, 0.2402265070f, 0.6931471806f, 1.0f})
      p = aie::mac(accf32(aie::broadcast<float, 32>(c)), p.to_vector<float>(), f);
    aie::store_v(e + i, aie::mul(p.to_vector<float>(), p2k).to_vector<float>());
  }
}

/// 1 / d for d in [1, 2]: a linear guess, then two Newton steps (rel err ~1e-5).
inline v32f recip_1_2(v32f d) {
  accf32 a(aie::broadcast<float, 32>(24.0f / 17.0f));
  v32f r = aie::msc(a, d, 8.0f / 17.0f).to_vector<float>();
#pragma unroll
  for (int i = 0; i < 2; i++) {
    accf32 two(aie::broadcast<float, 32>(2.0f));
    v32f c = aie::msc(two, d, r).to_vector<float>(); // 2 - d r
    r = aie::mul(r, c).to_vector<float>();
  }
  return r;
}

/// y = bf16(x w s[head] silu(z)), with e = exp(-|z|):
/// silu(z) = relu(z) - |z| e / (1 + e). No select, no cancellation for z < 0.
__attribute__((noinline)) void gate(bf16 *restrict y, const bf16 *restrict x, const bf16 *restrict w,
                                    const float *restrict s, const float *restrict e, const bf16 *restrict z) {
  for (int i = 0; i < CHUNK_LEN; i += 32) {
    v32f zf = aie::mul(aie::load_v<32>(z + i), bf16(1.0f)).to_vector<float>();
    v32f ev = aie::load_v<32>(e + i);
    v32f er = aie::mul(ev, recip_1_2(aie::add(ev, 1.0f))).to_vector<float>();
    accf32 a(aie::max(zf, 0.0f));
    v32f g = aie::msc(a, aie::abs(zf), er).to_vector<float>();
    v32f p = aie::mul(aie::load_v<32>(x + i), aie::load_v<32>(w + i)).to_vector<float>();
    v32f q = aie::mul(p, s[i / HEAD]).to_vector<float>();
    aie::store_v(y + i, aie::mul(q, g).to_vector<bf16>());
  }
}

/// s[h] = 1 / rms(x) of each head h of the chunk.
void head_scales(float *restrict s, const bf16 *restrict x) {
  for (int hd = 0; hd < CHUNK_HEADS; hd++) {
    const bf16 *xh = x + hd * HEAD;
    accf32 a = aie::zeros<accfloat, 32>(), b = aie::zeros<accfloat, 32>();
    for (int i = 0; i < HEAD; i += 64) {
      v32bf v0 = aie::load_v<32>(xh + i), v1 = aie::load_v<32>(xh + i + 32);
      a = aie::mac(a, v0, v0);
      b = aie::mac(b, v1, v1);
    }
    const float sumsq = aie::reduce_add(aie::add(a.to_vector<float>(), b.to_vector<float>()));
    s[hd] = aie::invsqrt(sumsq * (1.0f / HEAD) + EPS);
  }
}

} // namespace rms_gated

/// p[0 .. n) = 0. The core calls it one time for its ping-pong words.
extern "C" void zero_int32(int32_t *p, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    p[i] = 0;
}

/// The next chunk: x, z and y of the slots in pp (PP_IDX_X, PP_IDX_Z,
/// PP_IDX_Y). Then flip each slot. e (CHUNK_LEN floats), s (CHUNK_HEADS floats): scratch.
extern "C" void rms_gated_chunk(bfloat16 *x0, bfloat16 *x1, bfloat16 *z0, bfloat16 *z1, bfloat16 *y0,
                               bfloat16 *y1, bfloat16 *w, float *e, float *s, int32_t *pp) {
  const bfloat16 *x = pp[rms_gated::PP_IDX_X] ? x1 : x0;
  const bfloat16 *z = pp[rms_gated::PP_IDX_Z] ? z1 : z0;
  bfloat16 *y = pp[rms_gated::PP_IDX_Y] ? y1 : y0;
  pp[rms_gated::PP_IDX_X] ^= 1;
  pp[rms_gated::PP_IDX_Z] ^= 1;
  pp[rms_gated::PP_IDX_Y] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  rms_gated::exp_neg_abs(e, z);
  rms_gated::head_scales(s, x);
  rms_gated::gate(y, x, w, s, e, z);
}
