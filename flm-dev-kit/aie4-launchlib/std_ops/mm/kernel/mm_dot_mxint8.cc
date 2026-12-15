//===- mm_dot_mxint8.cc ----------------------------------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The mm_dot_mxint8 kernel: MX33 x chunks (K_TILE values, K_PARTS per row) are dequantized
// directly in registers via the identity MX MMAC (staged once in mm_dot_mxint8_init) and
// accumulated into fp32 dot accumulators against W[n] with zero L1 xb round-trip, followed by
// 16-lane vector fp32 activation.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#include "aie4_mx.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mm_dot_mxint8_params.hpp"

extern "C" {
void vd_dot_mx33_chunk2_32(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
void vd_dot_mx33_chunk2_16(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
void vd_dot_mx33_chunk2_8(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
}

namespace mm_dot_mxint8 {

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

static inline __attribute__((always_inline)) void dot_mx33_chunk(accf32 &d0, accf32 &d1, const int8_t *restrict xq,
                                                                 const bf16 *restrict pw) {
  v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)xq;
  fifo_state_t f;
  fifo_ld_reset(pA, f);
#pragma clang loop min_iteration_count(K_TILE / 128)
  for (int u = 0; u < K_TILE / 128; ++u) {
    if constexpr (K_TILE > 4096) {
      if (u > 0 && (u & 31) == 0)
        fifo_ld_fill(pA, f);
    }
    const v128mxint8_ebs32 a = fifo_ld_pop(pA, f);
    const aie::vector<bf16, 64> xv0 =
        aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(a, 0), v64accfloat{}, 1)).to_vector<bf16>();
    const aie::vector<bf16, 64> xv1 =
        aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(a, 1), v64accfloat{}, 1)).to_vector<bf16>();
    const aie::vector<bf16, 64> wv0 = aie::load_v<64>(pw);
    const aie::vector<bf16, 64> wv1 = aie::load_v<64>(pw + 64);
    d0 = aie::mac(d0, xv0.extract<32>(0), wv0.extract<32>(0));
    d1 = aie::mac(d1, xv0.extract<32>(1), wv0.extract<32>(1));
    d0 = aie::mac(d0, xv1.extract<32>(0), wv1.extract<32>(0));
    d1 = aie::mac(d1, xv1.extract<32>(1), wv1.extract<32>(1));
    pw += 128;
  }
}

/// Fused 2-row MX33 dot: dequantizes each 128-value x block ONCE in registers and MACs against both w0 and w1.
static inline __attribute__((always_inline)) void dot_mx33_chunk2(accf32 &a0, accf32 &a1, accf32 &b0, accf32 &b1,
                                                                  const int8_t *restrict xq, const bf16 *restrict pw0,
                                                                  const bf16 *restrict pw1) {
  v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)xq;
  fifo_state_t f;
  fifo_ld_reset(pA, f);
#pragma clang loop min_iteration_count(K_TILE / 128)
  for (int u = 0; u < K_TILE / 128; ++u) {
    if constexpr (K_TILE > 4096) {
      if (u > 0 && (u & 31) == 0)
        fifo_ld_fill(pA, f);
    }
    const v128mxint8_ebs32 a = fifo_ld_pop(pA, f);
    const aie::vector<bf16, 64> xv0 =
        aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(a, 0), v64accfloat{}, 1)).to_vector<bf16>();
    const aie::vector<bf16, 64> xv1 =
        aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(a, 1), v64accfloat{}, 1)).to_vector<bf16>();
    const aie::vector<bf16, 32> x00 = xv0.extract<32>(0), x01 = xv0.extract<32>(1);
    const aie::vector<bf16, 32> x10 = xv1.extract<32>(0), x11 = xv1.extract<32>(1);
    const aie::vector<bf16, 64> w0v0 = aie::load_v<64>(pw0);
    const aie::vector<bf16, 64> w0v1 = aie::load_v<64>(pw0 + 64);
    const aie::vector<bf16, 64> w1v0 = aie::load_v<64>(pw1);
    const aie::vector<bf16, 64> w1v1 = aie::load_v<64>(pw1 + 64);
    a0 = aie::mac(a0, x00, w0v0.extract<32>(0));
    a1 = aie::mac(a1, x01, w0v0.extract<32>(1));
    a0 = aie::mac(a0, x10, w0v1.extract<32>(0));
    a1 = aie::mac(a1, x11, w0v1.extract<32>(1));
    b0 = aie::mac(b0, x00, w1v0.extract<32>(0));
    b1 = aie::mac(b1, x01, w1v0.extract<32>(1));
    b0 = aie::mac(b0, x10, w1v1.extract<32>(0));
    b1 = aie::mac(b1, x11, w1v1.extract<32>(1));
    pw0 += 128;
    pw1 += 128;
  }
}

} // namespace mm_dot_mxint8

using namespace mm_dot_mxint8;

extern "C" void mm_dot_mxint8_init(int32_t *pp, int8_t *id) {
  aie4_common::zero_int32(pp, PP_LEN);
  aie4_common::mx_load_identity(id);
}

extern "C" void mm_dot_mxint8_rows(int8_t *x0, int8_t *x1, bf16 *w, int32_t *rtp, int32_t *pp,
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
            const int8_t *restrict xq = slot ? x1 : x0;
            slot ^= 1;
            dot_mx33_chunk(d0, d1, xq, w + p * K_TILE);
            release(x0, x_prod, 1);
          }
          dbuf[m] = aie4_common::lane_sum32(d0, d1);
        } else if constexpr (N_LOCAL == 2 && (K_TILE == 4096 || K_TILE == 2048 || K_TILE == 1024)) {
          alignas(128) float acc4[128];
          const aie::vector<float, 32> z32 = aie::zeros<float, 32>();
          aie::store_v(acc4, z32);
          aie::store_v(acc4 + 32, z32);
          aie::store_v(acc4 + 64, z32);
          aie::store_v(acc4 + 96, z32);
          for (int p = 0; p < K_PARTS; ++p) {
            acquire_greater_equal(x0, x_cons, 1);
            const int8_t *restrict xq = slot ? x1 : x0;
            slot ^= 1;
            if constexpr (K_TILE == 4096)
              vd_dot_mx33_chunk2_32(acc4, xq, w + p * K_TILE, w + K + p * K_TILE);
            else if constexpr (K_TILE == 2048)
              vd_dot_mx33_chunk2_16(acc4, xq, w + p * K_TILE, w + K + p * K_TILE);
            else
              vd_dot_mx33_chunk2_8(acc4, xq, w + p * K_TILE, w + K + p * K_TILE);
            release(x0, x_prod, 1);
          }
          accf32 a0, a1, b0, b1;
          a0.from_vector(aie::load_v<32>(acc4));
          a1.from_vector(aie::load_v<32>(acc4 + 32));
          b0.from_vector(aie::load_v<32>(acc4 + 64));
          b1.from_vector(aie::load_v<32>(acc4 + 96));
          dbuf[2 * m] = aie4_common::lane_sum32(a0, a1);
          dbuf[2 * m + 1] = aie4_common::lane_sum32(b0, b1);
        } else if constexpr (N_LOCAL == 2) {
          accf32 a0 = aie::zeros<accfloat, 32>(), a1 = aie::zeros<accfloat, 32>();
          accf32 b0 = aie::zeros<accfloat, 32>(), b1 = aie::zeros<accfloat, 32>();
          for (int p = 0; p < K_PARTS; ++p) {
            acquire_greater_equal(x0, x_cons, 1);
            const int8_t *restrict xq = slot ? x1 : x0;
            slot ^= 1;
            dot_mx33_chunk2(a0, a1, b0, b1, xq, w + p * K_TILE, w + K + p * K_TILE);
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
            const int8_t *restrict xq = slot ? x1 : x0;
            slot ^= 1;
            for (int n = 0; n < N_LOCAL; ++n)
              dot_mx33_chunk(d0[n], d1[n], xq, w + n * K + p * K_TILE);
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
        const int8_t *restrict xq = slot ? x1 : x0;
        slot ^= 1;
        for (int n = 0; n < N_LOCAL; ++n)
          dot_mx33_chunk(d0[n], d1[n], xq, w + n * K + p * K_TILE);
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
