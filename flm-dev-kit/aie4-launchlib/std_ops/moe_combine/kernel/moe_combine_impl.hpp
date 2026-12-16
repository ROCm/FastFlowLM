//===- moe_combine_impl.hpp - mode-specialized AIE4 MoE combine kernel -*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie4_math.hpp"
#include "aie4_mx.hpp"

namespace {

using namespace MC_NS;
using bf16 = bfloat16;
using v32f = aie::vector<float, 32>;
using v32bf = aie::vector<bf16, 32>;

static inline uint32_t ctrl_write(uint32_t address, uint32_t words) {
  return ((words - 1u) << 21) | (address >> 2);
}

static inline __attribute__((always_inline)) v32f scale_round32(v32f v, float w) {
  const v32bf bf = aie::mul(v, w).template to_vector<bf16>();
  aie::accum<accfloat, 32> pf;
  pf.from_vector(bf);
  return pf.template to_vector<float>();
}

#if MC_IS_MX

constexpr int MX_POP = aie4_common::MX_IDENTITY_POP_BYTES; // 132 B = 128 MX33 values

static inline __attribute__((always_inline)) v128mxint8_ebs32 load_mx_unit(const int8_t *p) {
  v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)p;
  fifo_state_t f;
  fifo_ld_reset(pA, f);
  return fifo_ld_pop(pA, f);
}

static inline __attribute__((always_inline)) void mx128_scaled(
    const int8_t *src, float w, v32f &d0, v32f &d1, v32f &d2, v32f &d3) {
  const v128mxint8_ebs32 u = load_mx_unit(src);
  const aie::vector<float, 64> f0 =
      aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(u, 0), v64accfloat{}, 1)).template to_vector<float>();
  const aie::vector<float, 64> f1 =
      aie::accum<accfloat, 64>(mac_conf(extract_v64mxint8_ebs32(u, 1), v64accfloat{}, 1)).template to_vector<float>();
  d0 = scale_round32(f0.template extract<32>(0), w);
  d1 = scale_round32(f0.template extract<32>(1), w);
  d2 = scale_round32(f1.template extract<32>(0), w);
  d3 = scale_round32(f1.template extract<32>(1), w);
}

__attribute__((noinline)) static void combine_token(
    const void *restrict start_ptr, const int8_t *const *restrict rows,
    const float *restrict w, float sw, int n, void *restrict out_ptr) {
  constexpr bool SHARED = (COMBINE_MODE & MODE_SHARED) != 0;
  constexpr bool BF16 = (COMBINE_MODE & MODE_BF16) != 0;
  for (int b = 0; b < QD / 128; ++b) {
    v32f s0, s1, s2, s3;
    if constexpr (SHARED) {
      mx128_scaled(static_cast<const int8_t *>(start_ptr) + b * MX_POP, sw, s0, s1, s2, s3);
    } else {
      const float *sp = static_cast<const float *>(start_ptr) + b * 128;
      s0 = aie::load_v<32>(sp + 0);
      s1 = aie::load_v<32>(sp + 32);
      s2 = aie::load_v<32>(sp + 64);
      s3 = aie::load_v<32>(sp + 96);
    }
    int k = 0;
    for (; k + 1 < n; k += 2) {
      const int8_t *r0 = rows[k] + b * MX_POP, *r1 = rows[k + 1] + b * MX_POP;
      const float w0 = w[k], w1 = w[k + 1];
      v32f a0, a1, a2, a3, c0, c1, c2, c3;
      mx128_scaled(r0, w0, a0, a1, a2, a3);
      mx128_scaled(r1, w1, c0, c1, c2, c3);
      s0 = aie::add(aie::add(s0, a0), c0);
      s1 = aie::add(aie::add(s1, a1), c1);
      s2 = aie::add(aie::add(s2, a2), c2);
      s3 = aie::add(aie::add(s3, a3), c3);
    }
    if (k < n) {
      v32f a0, a1, a2, a3;
      mx128_scaled(rows[k] + b * MX_POP, w[k], a0, a1, a2, a3);
      s0 = aie::add(s0, a0);
      s1 = aie::add(s1, a1);
      s2 = aie::add(s2, a2);
      s3 = aie::add(s3, a3);
    }
    if constexpr (BF16) {
      bf16 *op = static_cast<bf16 *>(out_ptr) + b * 128;
      aie::store_v(op + 0,  aie::accum<accfloat, 32>(s0).template to_vector<bf16>());
      aie::store_v(op + 32, aie::accum<accfloat, 32>(s1).template to_vector<bf16>());
      aie::store_v(op + 64, aie::accum<accfloat, 32>(s2).template to_vector<bf16>());
      aie::store_v(op + 96, aie::accum<accfloat, 32>(s3).template to_vector<bf16>());
    } else {
      float *op = static_cast<float *>(out_ptr) + b * 128;
      aie::store_v(op + 0,  s0);
      aie::store_v(op + 32, s1);
      aie::store_v(op + 64, s2);
      aie::store_v(op + 96, s3);
    }
  }
}

#elif defined(MC_IS_Q8) && MC_IS_Q8

static inline __attribute__((always_inline)) v32f q8_sub32_scaled(const uint8_t *grp, int b, float w) {
  const bf16 *ds = reinterpret_cast<const bf16 *>(grp + 256);
  const v32f xf = aie::mul(aie::to_float<float>(aie::load_v<32>(reinterpret_cast<const int8 *>(grp + 32 * b)), 0),
                           (float)ds[b]).template to_vector<float>();
  return scale_round32(xf, w);
}

__attribute__((noinline)) static void combine_token(
    const void *restrict start_ptr, const uint8_t *const *restrict rows,
    const float *restrict w, float sw, int n, void *restrict out_ptr) {
  constexpr bool SHARED = (COMBINE_MODE & MODE_SHARED) != 0;
  constexpr bool BF16 = (COMBINE_MODE & MODE_BF16) != 0;
  for (int g = 0; g < QD / 256; ++g) {
    for (int b = 0; b < 8; b += 2) {
      const int off = g * 256 + b * 32;
      v32f s0, s1;
      if constexpr (SHARED) {
        const uint8_t *sg = static_cast<const uint8_t *>(start_ptr) + g * 288;
        s0 = q8_sub32_scaled(sg, b, sw);
        s1 = q8_sub32_scaled(sg, b + 1, sw);
      } else {
        const float *sp = static_cast<const float *>(start_ptr) + off;
        s0 = aie::load_v<32>(sp);
        s1 = aie::load_v<32>(sp + 32);
      }
      int k = 0;
      for (; k + 1 < n; k += 2) {
        const uint8_t *r0 = rows[k] + g * 288, *r1 = rows[k + 1] + g * 288;
        const float w0 = w[k], w1 = w[k + 1];
        s0 = aie::add(aie::add(s0, q8_sub32_scaled(r0, b, w0)), q8_sub32_scaled(r1, b, w1));
        s1 = aie::add(aie::add(s1, q8_sub32_scaled(r0, b + 1, w0)), q8_sub32_scaled(r1, b + 1, w1));
      }
      if (k < n) {
        const uint8_t *r0 = rows[k] + g * 288;
        const float w0 = w[k];
        s0 = aie::add(s0, q8_sub32_scaled(r0, b, w0));
        s1 = aie::add(s1, q8_sub32_scaled(r0, b + 1, w0));
      }
      if constexpr (BF16) {
        bf16 *op = static_cast<bf16 *>(out_ptr) + off;
        aie::store_v(op,      aie::accum<accfloat, 32>(s0).template to_vector<bf16>());
        aie::store_v(op + 32, aie::accum<accfloat, 32>(s1).template to_vector<bf16>());
      } else {
        float *op = static_cast<float *>(out_ptr) + off;
        aie::store_v(op,      s0);
        aie::store_v(op + 32, s1);
      }
    }
  }
}

#else

static inline __attribute__((always_inline)) v32f bf16_term(const bf16 *y, float w) {
  aie::accum<accfloat, 32> yf;
  yf.from_vector(aie::load_v<32>(y));
  return scale_round32(yf.template to_vector<float>(), w);
}

static inline __attribute__((always_inline)) v32f bf16_shared(const bf16 *sy, bf16 swb) {
  aie::accum<accfloat, 32> t;
  t.from_vector(aie::mul(aie::load_v<32>(sy), swb).template to_vector<bf16>());
  return t.template to_vector<float>();
}

__attribute__((noinline)) static void combine_token(
    const void *restrict start_ptr, const bf16 *const *restrict rows,
    const float *restrict w, float sw, int n, void *restrict out_ptr) {
  constexpr bool SHARED = (COMBINE_MODE & MODE_SHARED) != 0;
  constexpr bool BF16 = (COMBINE_MODE & MODE_BF16) != 0;
  const bf16 swb = (bf16)sw;
  for (int b = 0; b < QD / 128; ++b) {
    v32f s0, s1, s2, s3;
    if constexpr (SHARED) {
      const bf16 *sp = static_cast<const bf16 *>(start_ptr) + b * 128;
      s0 = bf16_shared(sp + 0,  swb);
      s1 = bf16_shared(sp + 32, swb);
      s2 = bf16_shared(sp + 64, swb);
      s3 = bf16_shared(sp + 96, swb);
    } else {
      const float *sp = static_cast<const float *>(start_ptr) + b * 128;
      s0 = aie::load_v<32>(sp + 0);
      s1 = aie::load_v<32>(sp + 32);
      s2 = aie::load_v<32>(sp + 64);
      s3 = aie::load_v<32>(sp + 96);
    }
    int k = 0;
    for (; k + 1 < n; k += 2) {
      const bf16 *r0 = rows[k] + b * 128, *r1 = rows[k + 1] + b * 128;
      const float w0 = w[k], w1 = w[k + 1];
      const v32f a0 = bf16_term(r0 + 0,  w0), a1 = bf16_term(r0 + 32, w0);
      const v32f a2 = bf16_term(r0 + 64, w0), a3 = bf16_term(r0 + 96, w0);
      const v32f c0 = bf16_term(r1 + 0,  w1), c1 = bf16_term(r1 + 32, w1);
      const v32f c2 = bf16_term(r1 + 64, w1), c3 = bf16_term(r1 + 96, w1);
      s0 = aie::add(aie::add(s0, a0), c0);
      s1 = aie::add(aie::add(s1, a1), c1);
      s2 = aie::add(aie::add(s2, a2), c2);
      s3 = aie::add(aie::add(s3, a3), c3);
    }
    if (k < n) {
      const bf16 *r0 = rows[k] + b * 128;
      const float w0 = w[k];
      s0 = aie::add(s0, bf16_term(r0 + 0,  w0));
      s1 = aie::add(s1, bf16_term(r0 + 32, w0));
      s2 = aie::add(s2, bf16_term(r0 + 64, w0));
      s3 = aie::add(s3, bf16_term(r0 + 96, w0));
    }
    if constexpr (BF16) {
      bf16 *op = static_cast<bf16 *>(out_ptr) + b * 128;
      aie::store_v(op + 0,  aie::accum<accfloat, 32>(s0).template to_vector<bf16>());
      aie::store_v(op + 32, aie::accum<accfloat, 32>(s1).template to_vector<bf16>());
      aie::store_v(op + 64, aie::accum<accfloat, 32>(s2).template to_vector<bf16>());
      aie::store_v(op + 96, aie::accum<accfloat, 32>(s3).template to_vector<bf16>());
    } else {
      float *op = static_cast<float *>(out_ptr) + b * 128;
      aie::store_v(op + 0,  s0);
      aie::store_v(op + 32, s1);
      aie::store_v(op + 64, s2);
      aie::store_v(op + 96, s3);
    }
  }
}

#endif

} // namespace

#if MC_IS_MX
extern "C" void MC_INIT_FN(int32_t *pp, int32_t *ident) {
  aie4_common::zero_int32(pp, PP_LEN);
  aie4_common::mx_load_identity(reinterpret_cast<int8_t *>(ident));
}
#else
extern "C" void MC_INIT_FN(int32_t *pp) {
  aie4_common::zero_int32(pp, PP_LEN);
}
#endif

extern "C" void MC_TOKENS_FN(
    int32_t *ring, int32_t *tb0, int32_t *tb1, int32_t *sb0, int32_t *sb1, int32_t *out_ring,
    int32_t *cw0, int32_t *cw1, int32_t *cw2, int32_t *cw3,
    int32_t *cw4, int32_t *cw5, int32_t *cw6, int32_t *cw7,
    int32_t *cp, int32_t *rtp, int32_t *pp,
    int32_t y_prod, int32_t y_cons, int32_t tab_prod, int32_t tab_cons,
    int32_t s_prod, int32_t s_cons, int32_t out_free, int32_t out_ready,
    int32_t send, int32_t a, int32_t ctrl_free, int32_t part) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  const int tokens = rtp[RTP_IDX_TOKENS];
  if (tokens <= 0)
    return;
  int32_t *const cw[TOPK] = {cw0, cw1, cw2, cw3, cw4, cw5, cw6, cw7};
  const uint32_t base_lo = rtp[RTP_IDX_BASE_LO], base_hi = rtp[RTP_IDX_BASE_HI];
  const uint32_t bd_reg = rtp[RTP_IDX_BD_REG], bd_stride = rtp[RTP_IDX_BD_STRIDE];
  const uint32_t queue_word0 = ctrl_write(rtp[RTP_IDX_QUEUE_REG], 1);
  const uint32_t w2 = rtp[RTP_IDX_BD_WORDS], w3 = rtp[RTP_IDX_BD_WORDS + 1], w4 = rtp[RTP_IDX_BD_WORDS + 2];
  const uint32_t w5 = (uint32_t)rtp[RTP_IDX_BD_WORDS + 3] & ~(0x1fu << 26);
  uint32_t yp = (uint32_t)pp[PP_IDX_Y];
  uint32_t tslot = (uint32_t)pp[PP_IDX_TS];
  uint32_t sslot = tslot;
  uint32_t oslot = (uint32_t)pp[PP_IDX_OUT];
  float w[2][TOPK], sw[2];
  int rows[2] = {0, 0};
  for (int i = 0; i <= tokens; ++i) {
    int n = 0;
    int32_t *tb = tslot ? tb1 : tb0;
    if (i < tokens) {
      acquire_greater_equal(tb, tab_cons, 1);
      n = tb[TAB_IDX_N];
    }
    const uint32_t set = (uint32_t)(i & 1) * TOPK;
    if (part == 0) {
      acquire_greater_equal(cp, ctrl_free, 1);
      for (int k = 0; k < TOPK; ++k) {
        const uint32_t row = k < n ? (uint32_t)tb[TAB_IDX_ROW + k] : 0u;
        const uint32_t lo = base_lo + row * (Y_ROW_WORDS * 4u);
        int32_t *c = cw[k];
        c[0] = ctrl_write(bd_reg + (set + k) * bd_stride, 6);
        c[1] = base_hi + (lo < base_lo);
        c[2] = lo;
        c[3] = w2;
        c[4] = w3;
        c[5] = w4;
        c[6] = w5 | (k + 1 < n ? (1u << 26) | (((Y_BD0 + set + k + 1) & 0xf) << 27) : 0u);
      }
      if (n > 0) {
        cp[0] = queue_word0;
        cp[1] = (Y_BD0 + set) & 0xf;
      } else {
        cp[0] = ctrl_write(bd_reg + set * bd_stride, 1);
        cp[1] = base_hi;
      }
      release(cp, send, 1);
    }
    if (i < tokens) {
      for (int k = 0; k < TOPK; ++k)
        w[i & 1][k] = ((const float *)tb)[TAB_IDX_W + k];
      sw[i & 1] = ((const float *)tb)[TAB_IDX_SW];
      rows[i & 1] = n;
      release(tb, tab_prod, 1);
      tslot ^= 1u;
    }
    int32_t *dst = out_ring + oslot * O_PART_WORDS;
    if (i == 0) {
      acquire_greater_equal(dst, out_free, 1);
      release(dst, out_ready, 1);
      oslot ^= 1u;
      continue;
    }
    const int j = (i - 1) & 1, m = rows[j];
    int32_t *src = sslot ? sb1 : sb0;
    acquire_greater_equal(src, s_cons, 1);
    if (m > 0)
      acquire_greater_equal(ring, y_cons, m);
    acquire_greater_equal(dst, out_free, 1);
#if MC_IS_MX
    const int8_t *ring_b = reinterpret_cast<const int8_t *>(ring), *y[TOPK];
    for (int k = 0; k < m; ++k)
      y[k] = ring_b + ((yp + (uint32_t)k) & (RING - 1)) * Y_PART_BYTES;
#elif defined(MC_IS_Q8) && MC_IS_Q8
    const uint8_t *ring_b = reinterpret_cast<const uint8_t *>(ring), *y[TOPK];
    for (int k = 0; k < m; ++k)
      y[k] = ring_b + ((yp + (uint32_t)k) & (RING - 1)) * Y_PART_BYTES;
#else
    const bf16 *ring_b = reinterpret_cast<const bf16 *>(ring), *y[TOPK];
    for (int k = 0; k < m; ++k)
      y[k] = ring_b + ((yp + (uint32_t)k) & (RING - 1)) * QD;
#endif
    combine_token(src, y, w[j], sw[j], m, dst);
    release(dst, out_ready, 1);
    oslot ^= 1u;
    if (m > 0) {
      release(ring, y_prod, m);
      yp = (yp + (uint32_t)m) & (RING - 1);
    }
    release(src, s_prod, 1);
    sslot ^= 1u;
  }
  pp[PP_IDX_Y] = (int32_t)yp;
  pp[PP_IDX_TS] = (int32_t)sslot;
  pp[PP_IDX_OUT] = (int32_t)oslot;
}
