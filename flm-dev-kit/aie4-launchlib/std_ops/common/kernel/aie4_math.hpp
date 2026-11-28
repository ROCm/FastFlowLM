#ifndef STD_OPS_COMMON_KERNEL_AIE4_MATH_HPP
#define STD_OPS_COMMON_KERNEL_AIE4_MATH_HPP
//===- common/kernel/aie4_math.hpp -- shared Peano AIE4 kernel math -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Fast, scalarization-free Peano AIE4 helpers for ping-pong state, reductions,
// and scalar/vector activations.
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <cstdint>

namespace aie4_common {

/// Zero `n` int32 words in a ping-pong state buffer once before the forever loop.
static inline __attribute__((always_inline)) void zero_int32(int32_t *p, int n) {
  for (int i = 0; i < n; ++i)
    p[i] = 0;
}

/// Tree-reduce two 32-lane fp32 accumulators in deterministic lane order.
static inline __attribute__((always_inline)) float lane_sum32(aie::accum<accfloat, 32> a0,
                                                              aie::accum<accfloat, 32> a1) {
  aie::vector<float, 32> t32 = aie::add(a0.to_vector<float>(), a1.to_vector<float>());
  aie::vector<float, 16> t = aie::add(t32.extract<16>(0), t32.extract<16>(1));
  t = aie::add(t, aie::shuffle_down(t, 8));
  t = aie::add(t, aie::shuffle_down(t, 4));
  t = aie::add(t, aie::shuffle_down(t, 2));
  t = aie::add(t, aie::shuffle_down(t, 1));
  return t[0];
}

/// Exact scalar counterpart of the 7-term Horner + 4-step NR fp32 sigmoid (zero v16i extract/push overhead).
static inline __attribute__((always_inline)) float sigmoid_f32_scalar(float d) {
  union { float f; uint32_t u; int32_t i; } du{d}, au, nau, nmu, su, qu, ru;
  au.u = du.u & 0x7fffffffu;
  const float a = au.f < 87.0f ? au.f : 87.0f;
  au.f = a;
  nau.u = au.u | 0x80000000u;
  const float magic = 12582912.0f;
  const float nm = a * -1.44269504f + magic;
  const float n = nm - magic;
  float f = nau.f - n * 0.693359375f;
  f = f - n * -2.12194440e-4f;
  float p = 1.0f / 720.0f;
  p = p * f + (1.0f / 120.0f);
  p = p * f + (1.0f / 24.0f);
  p = p * f + (1.0f / 6.0f);
  p = p * f + 0.5f;
  p = p * f + 1.0f;
  p = p * f + 1.0f;
  nmu.f = nm;
  const int32_t ni = nmu.i - 0x4B400000;
  su.u = uint32_t(ni + 127) << 23;
  const float e = p * su.f;
  const float q = e + 1.0f;
  qu.f = q;
  ru.i = 0x7EF311C3 - qu.i;
  float r = ru.f;
  for (int k = 0; k < 4; ++k)
    r = r * (2.0f - q * r);
  const float er = e * r;
  return du.i < 0 ? er : r;
}

/// RNE bf16 word (bf16 bits << 16) of scalar activation `act(d)` (0 none, 1 GELU, 2 silu, 3 sigmoid).
static inline __attribute__((always_inline)) int32_t act_bf16_word_scalar(float d, int32_t act) {
  float s = d;
  if (act == 3) {
    s = sigmoid_f32_scalar(d);
  } else if (act == 2) {
    s = d * sigmoid_f32_scalar(d);
  } else if (act == 1) {
    const float d3 = (d * d) * d;
    const float u = d + d3 * 0.044715f;
    s = d * sigmoid_f32_scalar(u * 1.5957691216f);
  }
  union { float f; uint32_t u; } su{s};
  return int32_t(((su.u + 0x7fffu + ((su.u >> 16) & 1u)) >> 16) << 16);
}

} // namespace aie4_common

#endif // STD_OPS_COMMON_KERNEL_AIE4_MATH_HPP
