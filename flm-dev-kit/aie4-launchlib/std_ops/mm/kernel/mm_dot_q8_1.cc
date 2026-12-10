//===- mm_dot_q8_1.cc ------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The mm_dot_q8_1 kernel: Q8_1 x rows (288 B per 256 values) are dequantized
// in registers (int8 -> exact fp32 * bf16 scale d[b]) and accumulated into fp32 dot
// accumulators against W[n], followed by 16-lane vector fp32 activation.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mm_dot_q8_1_params.hpp"

namespace mm_dot_q8_1 {

using bf16 = bfloat16;
using v16f = aie::vector<float, 16>;
using v16i = aie::vector<int32, 16>;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) v16f mulf(v16f a, v16f b) { return aie::mul(a, b).to_vector<float>(); }

static __attribute__((noinline)) v16f sigmoid_vec16(v16f d) {
  const v16f a = aie::min(aie::max(d, aie::neg(d)), aie::broadcast<float, 16>(87.0f));
  const v16f na = aie::neg(a);
  const v16f magic = aie::broadcast<float, 16>(12582912.0f);
  const v16f nm = aie::add(aie::mul(a, -1.44269504f).to_vector<float>(), magic);
  const v16f n = aie::sub(nm, magic);
  v16f f = aie::sub(na, aie::mul(n, 0.693359375f).to_vector<float>());
  f = aie::sub(f, aie::mul(n, -2.12194440e-4f).to_vector<float>());
  v16f p = aie::broadcast<float, 16>(1.0f / 720.0f);
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(1.0f / 120.0f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(1.0f / 24.0f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(1.0f / 6.0f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(0.5f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(1.0f));
  p = aie::add(aie::mul(p, f).to_vector<float>(), aie::broadcast<float, 16>(1.0f));
  const v16i ni = aie::add(nm.cast_to<int32>(), aie::broadcast<int32, 16>(-0x4B400000 + 127));
  const v16f scale = aie::upshift(ni, 23).cast_to<float>();
  const v16f e = aie::mul(p, scale).to_vector<float>();
  const v16f q = aie::add(e, aie::broadcast<float, 16>(1.0f));
  v16f r = aie::sub(aie::broadcast<int32, 16>(0x7EF311C3), q.cast_to<int32>()).cast_to<float>();
#pragma unroll
  for (int k = 0; k < 4; ++k)
    r = mulf(r, aie::sub(aie::broadcast<float, 16>(2.0f), mulf(q, r)));
  const v16f er = mulf(e, r);
  return aie::select(r, er, aie::lt(d, aie::zeros<float, 16>()));
}

static __attribute__((noinline)) void emit_act_batch(const float *restrict dbuf, int count, int32_t act) {
  const v16f t = aie::load_v<16>(dbuf);
  v16f s = t;
  if (act == ACT_SIGMOID) {
    s = sigmoid_vec16(t);
  } else if (act == ACT_SILU) {
    s = mulf(t, sigmoid_vec16(t));
  } else if (act == ACT_GELU) {
    const v16f t3 = mulf(mulf(t, t), t);
    const v16f u = aie::add(t, aie::mul(t3, 0.044715f).to_vector<float>());
    s = mulf(t, sigmoid_vec16(aie::mul(u, 1.5957691216f).to_vector<float>()));
  }
  aie::accum<accfloat, 16> sa;
  sa.from_vector(s);
  alignas(64) uint16_t bbuf[32];
  aie::store_v((bf16 *)bbuf, aie::concat(sa.to_vector<bf16>(), aie::zeros<bf16, 16>()));
  for (int i = 0; i < count; ++i)
    put_ms((int32_t)((uint32_t)bbuf[i] << 16), true);
}

static inline __attribute__((always_inline)) float dot_q8_1(const uint8_t *restrict xq, const bf16 *restrict pw) {
  accf32 d0 = aie::zeros<accfloat, 32>(), d1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(K / 256)
  for (int g = 0; g < K / 256; ++g) {
    const int8 *restrict qs = (const int8 *)(xq + g * 288);
    const aie::vector<bf16, 16> vds = aie::load_v<16>((const bf16 *)(xq + g * 288 + 256));
#pragma unroll
    for (int b = 0; b < 8; b += 2) {
      const aie::vector<float, 32> xf0 =
          aie::mul(aie::to_float<float>(aie::load_v<32>(qs + b * 32), 0), (float)vds[b]).to_vector<float>();
      const aie::vector<float, 32> xf1 =
          aie::mul(aie::to_float<float>(aie::load_v<32>(qs + (b + 1) * 32), 0), (float)vds[b + 1]).to_vector<float>();
      aie::accum<accfloat, 32> aw0, aw1;
      aw0.from_vector(aie::load_v<32>(pw));
      aw1.from_vector(aie::load_v<32>(pw + 32));
      d0 = aie::mac(d0, xf0, aw0.to_vector<float>());
      d1 = aie::mac(d1, xf1, aw1.to_vector<float>());
      pw += 64;
    }
  }
  return aie4_common::lane_sum32(d0, d1);
}

} // namespace mm_dot_q8_1

using namespace mm_dot_q8_1;

extern "C" void mm_dot_q8_1_init(int32_t *pp) {
  aie4_common::zero_int32(pp, PP_LEN);
}

extern "C" void mm_dot_q8_1_rows(int32_t *x0, int32_t *x1, bf16 *w, int32_t *rtp, int32_t *pp,
                                       int32_t x_prod, int32_t x_cons) {
  int32_t rows = rtp[RTP_IDX_ROW_COUNT];
  if (rows <= 0)
    return;
  const int32_t act = rtp[RTP_IDX_ACT];
  int32_t slot = pp[PP_IDX_X];
  aie::set_rounding(aie::rounding_mode::conv_even);
  if constexpr (N == 1) {
    alignas(64) float dbuf[16];
    for (int i = 0; i < 16; ++i)
      dbuf[i] = 0.0f;
    for (int32_t r = 0; r < rows; r += 16) {
      const int batch = rows - r < 16 ? rows - r : 16;
      for (int m = 0; m < batch; ++m) {
        acquire_greater_equal(x0, x_cons, 1);
        const uint8_t *restrict xq = (const uint8_t *)(slot ? x1 : x0);
        slot ^= 1;
        dbuf[m] = dot_q8_1(xq, w);
        release(x0, x_prod, 1);
      }
      emit_act_batch(dbuf, batch, act);
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      acquire_greater_equal(x0, x_cons, 1);
      const uint8_t *restrict xq = (const uint8_t *)(slot ? x1 : x0);
      slot ^= 1;
      if constexpr (OUT_BF16) {
        for (int n = 0; n < N; n += 2) {
          const uint32_t w0 = (uint32_t)aie4_common::act_bf16_word_scalar(dot_q8_1(xq, w + n * K), act) >> 16;
          const uint32_t w1 = (uint32_t)aie4_common::act_bf16_word_scalar(dot_q8_1(xq, w + (n + 1) * K), act) & 0xffff0000u;
          put_ms((int32_t)(w0 | w1), n + 2 == N);
        }
      } else {
        for (int n = 0; n < N; ++n)
          put_ms(aie4_common::act_bf16_word_scalar(dot_q8_1(xq, w + n * K), act), n == N - 1);
      }
      release(x0, x_prod, 1);
    }
  }
  pp[PP_IDX_X] = slot;
}
