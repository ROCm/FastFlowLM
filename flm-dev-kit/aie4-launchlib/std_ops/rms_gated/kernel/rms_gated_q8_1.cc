//===- rms_gated_q8_1.cc - rms_gated with Q8_1 x, z and y, one core -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Each launch: rms_gated_q8_1_take_w copies w CHUNK_HEADS times into wb;
// rms_gated_q8_1_chunk dequantizes Q8_1 x -> fp32 xf and Q8_1 z -> fp32 zh = 0.5 * z,
// computes sc = 1 / rms(x) per head, evaluates y = x * w * sc * (z/2) * (1 + tanh(z/2)),
// and streams Q8_1 groups (288 B / 256 values) on MS0.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie4_q8_1.hpp"
#include "rms_gated_q8_1_params.hpp"

namespace rms_gated_q8_1 {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using v32f = aie::vector<float, 32>;
using v16f = aie::vector<float, 16>;
using accf = aie::accum<accfloat, 32>;

static_assert(CHUNK_LEN % 256 == 0, "CHUNK_LEN must be a multiple of 256");
static_assert(HEAD % 64 == 0, "HEAD must be a multiple of 64");

constexpr int VECS = HEAD / 32;
constexpr int GROUPS = CHUNK_LEN / 256;

__attribute__((noinline)) void gate_chunk(const uint8_t *restrict xq, const uint8_t *restrict zq,
                                          const bf16 *restrict wb, float *restrict xf, float *restrict zh) {
  for (int g = 0; g < GROUPS; ++g) {
    aie4_q8_1::dequant256_fp32(xq + g * 288, xf + g * 256);
    const aie::vector<bf16, 16> zds = aie::load_v<16>((const bf16 *)(zq + g * 288 + 256));
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; ++b) {
      const aie::vector<int8, 32> q = aie::load_v<32>((const int8 *)(zq + g * 288 + 32 * b));
      const v32f qf = aie::to_float<float>(q, 0);
      aie::store_v(zh + g * 256 + 32 * b, aie::mul(qf, 0.5f * (float)zds[b]).to_vector<float>());
    }
  }

  alignas(64) float sc[CHUNK_HEADS];
  for (int hd = 0; hd < CHUNK_HEADS; ++hd) {
    const float *restrict xh = xf + hd * HEAD;
    accf s0 = aie::mul_square(aie::load_v<32>(xh));
#pragma unroll
    for (int i = 1; i < VECS; ++i)
      s0 = aie::mac_square(s0, aie::load_v<32>(xh + i * 32));
    const v32f s32 = s0.to_vector<float>();
    v16f t = aie::add(s32.extract<16>(0), s32.extract<16>(1));
    t = aie::add(t, aie::shuffle_down(t, 8));
    t = aie::add(t, aie::shuffle_down(t, 4));
    t = aie::add(t, aie::shuffle_down(t, 2));
    t = aie::add(t, aie::shuffle_down(t, 1));
    const float m = t[0] * (1.0f / HEAD) + EPS;
    float r = aie::invsqrt(m);
    r = r * (1.5f - 0.5f * m * r * r);
    sc[hd] = r;
  }

  const aie::vector<int32, 32> kAbsMask = aie::broadcast<int32, 32>(0x7FFFFFFF);
  const aie::vector<int8, 32> kMin = aie::broadcast<int8, 32>(-127);
  alignas(32) bf16 ds_buf[16];
  for (int g = 0; g < GROUPS; ++g) {
#pragma clang loop unroll(disable)
    for (int b = 0; b < 8; ++b) {
      const int at = g * 256 + b * 32;
      const float sh = sc[at / HEAD];
      const v32f zhv = aie::load_v<32>(zh + at);
      const v32bf t(::tanh((v32accfloat)accf(zhv)));
      accf tf, wfa;
      tf.from_vector(t);
      wfa.from_vector(aie::load_v<32>(wb + at));
      const v32f xw = aie::mul(aie::load_v<32>(xf + at), wfa.to_vector<float>()).to_vector<float>();
      const v32f qv = aie::mul(aie::mul(xw, sh).to_vector<float>(), zhv).to_vector<float>();
      const v32f yv = aie::mac(accf(qv), qv, tf.to_vector<float>()).to_vector<float>();

      const int32 imax = aie::reduce_max(aie::bit_and(yv.cast_to<int32>(), kAbsMask));
      const float amax = __builtin_bit_cast(float, imax);
      const bf16 db = (bf16)(amax * (1.0f / 127.0f));
      const float df = (float)db;
      const float rc = (df > 0.0f) ? aie::inv(df) : 0.0f;
      const float inv_d = rc * (2.0f - df * rc);
      const v32f scaled = aie::mul(yv, inv_d).to_vector<float>();
      const aie::vector<int8, 32> q = aie::max(aie::to_fixed<int8>(scaled, 0), kMin);
      put_ms((v8int32)q, 0);
      const int sum_q = (int)aie::reduce_add(q.unpack());
      ds_buf[b] = db;
      ds_buf[8 + b] = (bf16)(df * aie::to_float(sum_q));
    }
    put_ms((v8int32)aie::load_v<16>(ds_buf), (g == GROUPS - 1) ? 1 : 0);
  }
}

} // namespace rms_gated_q8_1

extern "C" void rms_gated_q8_1_init(int32_t *pp, int32_t n) {
  for (int32_t i = 0; i < n; i++)
    pp[i] = 0;
}

extern "C" void rms_gated_q8_1_take_w(const bfloat16 *restrict w_in, bfloat16 *restrict wb) {
  using namespace rms_gated_q8_1;
  for (int h = 0; h < CHUNK_HEADS; h++)
    for (int i = 0; i < HEAD; i += 32)
      aie::store_v(wb + h * HEAD + i, aie::load_v<32>(w_in + i));
}

extern "C" void rms_gated_q8_1_chunk(int32_t *x0, int32_t *x1, int32_t *z0, int32_t *z1,
                                     bfloat16 *wb, float *xf, float *zh, int32_t *pp) {
  using namespace rms_gated_q8_1;
  const uint8_t *x = (const uint8_t *)(pp[PP_IDX_X] ? x1 : x0);
  const uint8_t *z = (const uint8_t *)(pp[PP_IDX_Z] ? z1 : z0);
  pp[PP_IDX_X] ^= 1;
  pp[PP_IDX_Z] ^= 1;
  aie::set_rounding(aie::rounding_mode::conv_even);
  gate_chunk(x, z, wb, xf, zh);
}
