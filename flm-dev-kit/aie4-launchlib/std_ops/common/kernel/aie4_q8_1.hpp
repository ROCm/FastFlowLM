#ifndef STD_OPS_COMMON_KERNEL_AIE4_Q8_1_HPP
#define STD_OPS_COMMON_KERNEL_AIE4_Q8_1_HPP
//===- common/kernel/aie4_q8_1.hpp -- shared Peano AIE4 Q8_1 stages -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Reusable Q8_1 (288 B / 256 values: [256 int8][8 bf16 d][8 bf16 s], 32B-aligned)
// vector quantize, dequantize, and stream primitives for AIE4 cores.
// Zero L1 identity table (0 B vs 4224 B for MX33) and zero MMAC register clobber.
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <cstdint>

namespace aie4_q8_1 {

inline constexpr int Q8_BLK = 32;
inline constexpr int Q8_GRP = 256;
inline constexpr int Q8_SUBS = 8;
inline constexpr int Q8_GRP_BYTES = 288; // 9 x 32 B = 72 int32 words

/// Dequantize one 32-byte-aligned 288 B Q8_1 group (256 values) to 256 bfloat16 in L1.
inline void dequant256_bf16(const uint8_t *__restrict grp, bfloat16 *__restrict dst) {
  const aie::vector<bfloat16, 16> ds = aie::load_v<16>((const bfloat16 *)(grp + 256));
#pragma clang loop unroll(disable)
  for (int b = 0; b < Q8_SUBS; ++b) {
    aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(grp + 32 * b));
    aie::vector<float, 32> qf = aie::to_float<float>(q, 0);
    aie::store_v(dst + 32 * b, aie::mul(qf, (float)ds[b]).to_vector<bfloat16>());
  }
}

/// Dequantize one 32-byte-aligned 288 B Q8_1 group (256 values) to 256 float32 in L1.
inline void dequant256_fp32(const uint8_t *__restrict grp, float *__restrict dst) {
  const aie::vector<bfloat16, 16> ds = aie::load_v<16>((const bfloat16 *)(grp + 256));
#pragma clang loop unroll(disable)
  for (int b = 0; b < Q8_SUBS; ++b) {
    aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(grp + 32 * b));
    aie::vector<float, 32> qf = aie::to_float<float>(q, 0);
    aie::store_v(dst + 32 * b, aie::mul(qf, (float)ds[b]).to_vector<float>());
  }
}

/// Dequantize one 32-element sub-block `b` (0..7) inside a 288 B Q8_1 group directly to v32float.
inline aie::vector<float, 32> dequant32_fp32(const uint8_t *__restrict grp, bfloat16 db, int b) {
  aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(grp + 32 * b));
  aie::vector<float, 32> qf = aie::to_float<float>(q, 0);
  return aie::mul(qf, (float)db).to_vector<float>();
}

/// Quantize 256 float32 values in L1 -> one 32-byte-aligned 288 B Q8_1 group in L1.
inline void quant256_fp32(const float *__restrict src, uint8_t *__restrict grp) {
  alignas(32) bfloat16 ds_buf[16];
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
#pragma clang loop unroll(disable)
  for (int b = 0; b < Q8_SUBS; ++b) {
    aie::vector<float, 32> v = aie::load_v<32>(src + 32 * b);
    int32 imax = aie::reduce_max(aie::bit_and(v.cast_to<int32>(), kAbsMask));
    float amax = __builtin_bit_cast(float, imax);
    bfloat16 db = (bfloat16)(amax * (1.0f / 127.0f));
    float df = (float)db;
    float r = (df > 0.0f) ? aie::inv(df) : 0.0f;
    float inv_d = r * (2.0f - df * r);
    aie::vector<float, 32> scaled = aie::mul(v, inv_d).to_vector<float>();
    aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
    aie::store_v((int8 *)(grp + 32 * b), q);
    int sum_q = (int)aie::reduce_add(q.unpack());
    ds_buf[b] = db;
    ds_buf[Q8_SUBS + b] = (bfloat16)(df * aie::to_float(sum_q));
  }
  aie::store_v((bfloat16 *)(grp + 256), aie::load_v<16>(ds_buf));
}

/// Quantize 256 bfloat16 values in L1 -> one 32-byte-aligned 288 B Q8_1 group in L1.
inline void quant256_bf16(const bfloat16 *__restrict src, uint8_t *__restrict grp) {
  alignas(32) bfloat16 ds_buf[16];
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
#pragma clang loop unroll(disable)
  for (int b = 0; b < Q8_SUBS; ++b) {
    aie::accum<accfloat, 32> acc;
    acc.from_vector(aie::load_v<32>(src + 32 * b));
    aie::vector<float, 32> v = acc.to_vector<float>();
    int32 imax = aie::reduce_max(aie::bit_and(v.cast_to<int32>(), kAbsMask));
    float amax = __builtin_bit_cast(float, imax);
    bfloat16 db = (bfloat16)(amax * (1.0f / 127.0f));
    float df = (float)db;
    float r = (df > 0.0f) ? aie::inv(df) : 0.0f;
    float inv_d = r * (2.0f - df * r);
    aie::vector<float, 32> scaled = aie::mul(v, inv_d).to_vector<float>();
    aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
    aie::store_v((int8 *)(grp + 32 * b), q);
    int sum_q = (int)aie::reduce_add(q.unpack());
    ds_buf[b] = db;
    ds_buf[Q8_SUBS + b] = (bfloat16)(df * aie::to_float(sum_q));
  }
  aie::store_v((bfloat16 *)(grp + 256), aie::load_v<16>(ds_buf));
}

/// Stream one 288 B Q8_1 group (9 x 256-bit = 72 int32 words) from L1 out on MS0, with optional TLAST on the last word.
inline void put288_ms(const uint8_t *__restrict grp, int tlast = 0) {
  const v8int32 *p = (const v8int32 *)grp;
  for (int i = 0; i < 8; ++i)
    put_ms(p[i], 0);
  put_ms(p[8], tlast);
}

/// Quantize 256 bfloat16 values from 4 panel buffers (64 cols each = 256 cols) and stream 288 B on MS0.
inline void quant4x64_bf16_ms(const bfloat16 *p0, const bfloat16 *p1, const bfloat16 *p2, const bfloat16 *p3,
                              int tlast = 0) {
  alignas(32) bfloat16 ds_buf[16];
  const bfloat16 *const ps[4] = {p0, p1, p2, p3};
  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
#pragma clang loop unroll(disable)
  for (int b = 0; b < Q8_SUBS; ++b) {
    aie::accum<accfloat, 32> acc;
    acc.from_vector(aie::load_v<32>(ps[b >> 1] + (b & 1) * 32));
    aie::vector<float, 32> v = acc.to_vector<float>();
    int32 imax = aie::reduce_max(aie::bit_and(v.cast_to<int32>(), kAbsMask));
    float amax = __builtin_bit_cast(float, imax);
    bfloat16 db = (bfloat16)(amax * (1.0f / 127.0f));
    float df = (float)db;
    float r = (df > 0.0f) ? aie::inv(df) : 0.0f;
    float inv_d = r * (2.0f - df * r);
    aie::vector<float, 32> scaled = aie::mul(v, inv_d).to_vector<float>();
    aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
    put_ms((v8int32)q, 0);
    int sum_q = (int)aie::reduce_add(q.unpack());
    ds_buf[b] = db;
    ds_buf[Q8_SUBS + b] = (bfloat16)(df * aie::to_float(sum_q));
  }
  put_ms((v8int32)aie::load_v<16>(ds_buf), tlast);
}

} // namespace aie4_q8_1

#endif // STD_OPS_COMMON_KERNEL_AIE4_Q8_1_HPP
