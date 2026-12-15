//===- dqmm_act.hpp - compact standalone output activations (GELU/SiLU/sigmoid) -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Single-function compact epilogue using AIE4 vexp2.fp32 + 2 Newton steps (~500 B total in PM).
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>

namespace dqmm_act {

using bf16 = bfloat16;
using v32f = aie::vector<float, 32>;
using acc32 = aie::accum<accfloat, 32>;

inline constexpr float NEG_LOG2E = -1.4426950408889634f;
inline constexpr float RCP_C0 = 24.0f / 17.0f;
inline constexpr float RCP_C1 = 8.0f / 17.0f;
inline constexpr float GELU_2C = 2.0f * 0.7978845608028654f;
inline constexpr float GELU_K = 0.044715f;

static __attribute__((noinline, minsize)) void apply(void *restrict ptr, int n32, int act, bool is_fp32) {
  bf16 *pb = (bf16 *)ptr;
  float *pf = (float *)ptr;
  const v32f two = aie::broadcast<float, 32>(2.0f);
  const v32f c0 = aie::broadcast<float, 32>(RCP_C0);
  const v32f g2c = aie::broadcast<float, 32>(GELU_2C);
  const v32f g2ck = aie::broadcast<float, 32>(GELU_2C * GELU_K);
#pragma clang loop unroll(disable)
  for (int i = 0; i < n32; ++i) {
    v32f g;
    if (is_fp32) {
      g = aie::load_v<32>(pf + i * 32);
    } else {
      acc32 a;
      a.from_vector(aie::load_v<32>(pb + i * 32));
      g = a.to_vector<float>();
    }
    v32f z = g;
    if (act == 1) {
      v32f g2 = aie::mul(g, g).to_vector<float>();
      v32f p = aie::mac(acc32(g2c), g2, g2ck).to_vector<float>();
      z = aie::mul(g, p).to_vector<float>();
    }
    v32f e = aie::exp2<float>(aie::min(aie::mul(z, NEG_LOG2E).to_vector<float>(),
                                       aie::mul(z, -NEG_LOG2E).to_vector<float>()));
    v32f d = aie::add(e, 1.0f);
    v32f rv = aie::msc(acc32(c0), d, RCP_C1).to_vector<float>();
#pragma clang loop unroll(disable)
    for (int it = 0; it < 2; ++it) {
      v32f t = aie::msc(acc32(two), d, rv).to_vector<float>();
      rv = aie::mul(rv, t).to_vector<float>();
    }
    v32f er = aie::mul(e, rv).to_vector<float>();
    v32f sig = aie::select(rv, er, aie::lt(z, 0.0f));
    v32f out = (act == 3) ? sig : aie::mul(g, sig).to_vector<float>();
    if (is_fp32)
      aie::store_v(pf + i * 32, out);
    else
      aie::store_v(pb + i * 32, acc32(out).to_vector<bf16>());
  }
}

static inline __attribute__((always_inline)) void apply_bf16(bf16 *y, int n32, int act) {
  apply(y, n32, act, false);
}

static inline __attribute__((always_inline)) void apply_fp32(float *y, int n32, int act) {
  apply(y, n32, act, true);
}

} // namespace dqmm_act
