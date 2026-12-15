//===- mm_dot.cc -----------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The mm_dot kernel: for each row x [K] bf16 (streamed in K_PARTS chunks of K_TILE)
// and local output n < N_LOCAL, d = dot(x, W[n]) in fp32, then 16-lane vector fp32 activation
// emits bf16 words (bf16 bits << 16) on the output stream (TLAST on last word of each row).
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mm_dot_params.hpp"

namespace mm_dot {

using bf16 = bfloat16;
using v16f = aie::vector<float, 16>;
using v16i = aie::vector<int32, 16>;
using v32bf = aie::vector<bf16, 32>;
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

static __attribute__((noinline)) void emit_act_batch(const float *restrict dbuf, int rows_b, int32_t act) {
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
  int idx = 0;
  if constexpr (OUT_BF16) {
    for (int r = 0; r < rows_b; ++r)
      for (int n = 0; n < N_LOCAL; n += 2, idx += 2)
        put_ms((int32_t)((uint32_t)bbuf[idx] | ((uint32_t)bbuf[idx + 1] << 16)), n + 2 == N_LOCAL);
  } else {
    for (int r = 0; r < rows_b; ++r)
      for (int n = 0; n < N_LOCAL; ++n, ++idx)
        put_ms((int32_t)((uint32_t)bbuf[idx] << 16), n == N_LOCAL - 1);
  }
}

static inline __attribute__((always_inline)) void dot_bf16_chunk(accf32 &d0, accf32 &d1, const bf16 *restrict px,
                                                                 const bf16 *restrict pw) {
#pragma clang loop min_iteration_count(K_TILE / 64)
  for (int i = 0; i < K_TILE / 64; ++i) {
    d0 = aie::mac(d0, aie::load_v<32>(px), aie::load_v<32>(pw));
    d1 = aie::mac(d1, aie::load_v<32>(px + 32), aie::load_v<32>(pw + 32));
    px += 64;
    pw += 64;
  }
}

/// Fused 2-row dot: loads x once per 64 bf16 and accumulates against both w0 and w1.
static inline __attribute__((always_inline)) void dot_bf16_chunk2(accf32 &a0, accf32 &a1, accf32 &b0, accf32 &b1,
                                                                  const bf16 *restrict px, const bf16 *restrict pw0,
                                                                  const bf16 *restrict pw1) {
#pragma clang loop min_iteration_count(K_TILE / 64)
  for (int i = 0; i < K_TILE / 64; ++i) {
    const v32bf xv0 = aie::load_v<32>(px);
    const v32bf xv1 = aie::load_v<32>(px + 32);
    a0 = aie::mac(a0, xv0, aie::load_v<32>(pw0));
    a1 = aie::mac(a1, xv1, aie::load_v<32>(pw0 + 32));
    b0 = aie::mac(b0, xv0, aie::load_v<32>(pw1));
    b1 = aie::mac(b1, xv1, aie::load_v<32>(pw1 + 32));
    px += 64;
    pw0 += 64;
    pw1 += 64;
  }
}

} // namespace mm_dot

using namespace mm_dot;

extern "C" void zero_int32(int32_t *p, int32_t n) {
  aie4_common::zero_int32(p, n);
}

extern "C" void mm_dot_rows(bf16 *x0, bf16 *x1, bf16 *w, int32_t *rtp, int32_t *pp,
                                  int32_t x_prod, int32_t x_cons) {
  int32_t rows = rtp[RTP_IDX_ROW_COUNT];
  if (rows <= 0)
    return;
  const int32_t act = rtp[RTP_IDX_ACT];
  int32_t slot = pp[PP_IDX_X];
  aie::set_rounding(aie::rounding_mode::conv_even);
  if constexpr (N_LOCAL <= 16) {
    constexpr int BATCH_ROWS = 16 / N_LOCAL;
    alignas(64) float dbuf[16];
    for (int i = 0; i < 16; ++i)
      dbuf[i] = 0.0f;
    for (int32_t r = 0; r < rows; r += BATCH_ROWS) {
      const int batch = rows - r < BATCH_ROWS ? rows - r : BATCH_ROWS;
      for (int m = 0; m < batch; ++m) {
        if constexpr (N_LOCAL == 1) {
          accf32 d0 = aie::zeros<accfloat, 32>(), d1 = aie::zeros<accfloat, 32>();
          for (int p = 0; p < K_PARTS; ++p) {
            acquire_greater_equal(x0, x_cons, 1);
            const bf16 *restrict px = slot ? x1 : x0;
            slot ^= 1;
            dot_bf16_chunk(d0, d1, px, w + p * K_TILE);
            release(x0, x_prod, 1);
          }
          dbuf[m] = aie4_common::lane_sum32(d0, d1);
        } else if constexpr (N_LOCAL == 2) {
          accf32 a0 = aie::zeros<accfloat, 32>(), a1 = aie::zeros<accfloat, 32>();
          accf32 b0 = aie::zeros<accfloat, 32>(), b1 = aie::zeros<accfloat, 32>();
          for (int p = 0; p < K_PARTS; ++p) {
            acquire_greater_equal(x0, x_cons, 1);
            const bf16 *restrict px = slot ? x1 : x0;
            slot ^= 1;
            dot_bf16_chunk2(a0, a1, b0, b1, px, w + p * K_TILE, w + K + p * K_TILE);
            release(x0, x_prod, 1);
          }
          dbuf[2 * m] = aie4_common::lane_sum32(a0, a1);
          dbuf[2 * m + 1] = aie4_common::lane_sum32(b0, b1);
        } else {
          accf32 d0[N_LOCAL], d1[N_LOCAL];
          for (int n = 0; n < N_LOCAL; ++n) {
            d0[n] = aie::zeros<accfloat, 32>();
            d1[n] = aie::zeros<accfloat, 32>();
          }
          for (int p = 0; p < K_PARTS; ++p) {
            acquire_greater_equal(x0, x_cons, 1);
            const bf16 *restrict px = slot ? x1 : x0;
            slot ^= 1;
            for (int n = 0; n < N_LOCAL; ++n)
              dot_bf16_chunk(d0[n], d1[n], px, w + n * K + p * K_TILE);
            release(x0, x_prod, 1);
          }
          for (int n = 0; n < N_LOCAL; ++n)
            dbuf[m * N_LOCAL + n] = aie4_common::lane_sum32(d0[n], d1[n]);
        }
      }
      emit_act_batch(dbuf, batch, act);
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      accf32 d0[N_LOCAL], d1[N_LOCAL];
      for (int n = 0; n < N_LOCAL; ++n) {
        d0[n] = aie::zeros<accfloat, 32>();
        d1[n] = aie::zeros<accfloat, 32>();
      }
      for (int p = 0; p < K_PARTS; ++p) {
        acquire_greater_equal(x0, x_cons, 1);
        const bf16 *restrict px = slot ? x1 : x0;
        slot ^= 1;
        for (int n = 0; n < N_LOCAL; ++n)
          dot_bf16_chunk(d0[n], d1[n], px, w + n * K + p * K_TILE);
        release(x0, x_prod, 1);
      }
      if constexpr (OUT_BF16) {
        for (int n = 0; n < N_LOCAL; n += 2) {
          const uint32_t w0 = (uint32_t)aie4_common::act_bf16_word_scalar(aie4_common::lane_sum32(d0[n], d1[n]), act) >> 16;
          const uint32_t w1 = (uint32_t)aie4_common::act_bf16_word_scalar(aie4_common::lane_sum32(d0[n + 1], d1[n + 1]), act) & 0xffff0000u;
          put_ms((int32_t)(w0 | w1), n + 2 == N_LOCAL);
        }
      } else {
        for (int n = 0; n < N_LOCAL; ++n)
          put_ms(aie4_common::act_bf16_word_scalar(aie4_common::lane_sum32(d0[n], d1[n]), act), n == N_LOCAL - 1);
      }
    }
  }
  pp[PP_IDX_X] = slot;
}
