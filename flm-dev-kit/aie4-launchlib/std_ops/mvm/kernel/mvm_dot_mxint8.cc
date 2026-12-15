//===- mvm_dot_mxint8.cc - L=1 small/general-(K, N) MX33 dot ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#include "aie4_mx.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mvm_dot_mxint8_params.hpp"

extern "C" {
void vd_dot_mx33_chunk2_32(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
void vd_dot_mx33_chunk2_16(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
void vd_dot_mx33_chunk2_8(float *acc4, const int8_t *xq, const bfloat16 *pw0, const bfloat16 *pw1);
}

namespace mvm_dot_mxint8 {

using bf16 = bfloat16;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) float dot_mx33_row(const int8_t *restrict xq, const bf16 *restrict pw) {
  accf32 d0 = aie::zeros<accfloat, 32>(), d1 = aie::zeros<accfloat, 32>();
  v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)xq;
  fifo_state_t f;
  fifo_ld_reset(pA, f);
#pragma clang loop min_iteration_count(K / 128)
  for (int u = 0; u < K / 128; ++u) {
    if constexpr (K > 4096) {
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
  return aie4_common::lane_sum32(d0, d1);
}

static inline __attribute__((always_inline)) void dot_mx33_row2(float &s0, float &s1, const int8_t *restrict xq,
                                                                const bf16 *restrict pw0, const bf16 *restrict pw1) {
  if constexpr (K == 4096 || K == 2048 || K == 1024) {
    alignas(128) float acc4[128];
    const aie::vector<float, 32> z32 = aie::zeros<float, 32>();
    aie::store_v(acc4, z32);
    aie::store_v(acc4 + 32, z32);
    aie::store_v(acc4 + 64, z32);
    aie::store_v(acc4 + 96, z32);
    if constexpr (K == 4096)
      vd_dot_mx33_chunk2_32(acc4, xq, pw0, pw1);
    else if constexpr (K == 2048)
      vd_dot_mx33_chunk2_16(acc4, xq, pw0, pw1);
    else
      vd_dot_mx33_chunk2_8(acc4, xq, pw0, pw1);
    accf32 a0, a1, b0, b1;
    a0.from_vector(aie::load_v<32>(acc4));
    a1.from_vector(aie::load_v<32>(acc4 + 32));
    b0.from_vector(aie::load_v<32>(acc4 + 64));
    b1.from_vector(aie::load_v<32>(acc4 + 96));
    s0 = aie4_common::lane_sum32(a0, a1);
    s1 = aie4_common::lane_sum32(b0, b1);
  } else {
    accf32 a0 = aie::zeros<accfloat, 32>(), a1 = aie::zeros<accfloat, 32>();
    accf32 b0 = aie::zeros<accfloat, 32>(), b1 = aie::zeros<accfloat, 32>();
    v128mxint8_ebs32_unaligned *restrict pA = (v128mxint8_ebs32_unaligned *)xq;
    fifo_state_t f;
    fifo_ld_reset(pA, f);
#pragma clang loop min_iteration_count(K / 128)
    for (int u = 0; u < K / 128; ++u) {
      if constexpr (K > 4096) {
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
    s0 = aie4_common::lane_sum32(a0, a1);
    s1 = aie4_common::lane_sum32(b0, b1);
  }
}

} // namespace mvm_dot_mxint8

using namespace mvm_dot_mxint8;

extern "C" void mvm_dot_mxint8_init(int32_t *pp, int32_t *id) {
  aie4_common::zero_int32(pp, PP_LEN);
  aie4_common::mx_load_identity((int8_t *)id);
}

extern "C" void mvm_dot_mxint8_run(int32_t *x, bf16 *w0, bf16 *w1, int32_t *rtp, int32_t *pp, int32_t w_batches,
                                   int32_t w_prod, int32_t w_cons) {
  const int32_t act = rtp[RTP_IDX_ACT];
  const int8_t *restrict xq = (const int8_t *)x;
  int32_t slot = pp[PP_IDX_W];
  aie::set_rounding(aie::rounding_mode::conv_even);
  for (int32_t b = 0; b < w_batches; ++b) {
    acquire_greater_equal(w0, w_cons, 1);
    const bf16 *restrict pw = (W_SLOTS == 2 && slot) ? w1 : w0;
    if constexpr (W_SLOTS == 2)
      slot ^= 1;
    const bool final_batch = (RUN_CORES > 1) || (b + 1 == w_batches);
    if constexpr (OUT_BF16) {
      for (int n = 0; n < N_STEP; n += 2) {
        float d0, d1;
        dot_mx33_row2(d0, d1, xq, pw + n * K, pw + (n + 1) * K);
        const uint32_t y0 = (uint32_t)aie4_common::act_bf16_word_scalar(d0, act) >> 16;
        const uint32_t y1 = (uint32_t)aie4_common::act_bf16_word_scalar(d1, act) & 0xffff0000u;
        put_ms((int32_t)(y0 | y1), final_batch && (n + 2 == N_STEP));
      }
    } else if constexpr (N_STEP % 2 == 0) {
      for (int n = 0; n < N_STEP; n += 2) {
        float d0, d1;
        dot_mx33_row2(d0, d1, xq, pw + n * K, pw + (n + 1) * K);
        put_ms(aie4_common::act_bf16_word_scalar(d0, act), false);
        put_ms(aie4_common::act_bf16_word_scalar(d1, act), final_batch && (n + 2 == N_STEP));
      }
    } else {
      for (int n = 0; n < N_STEP; ++n) {
        const float d = dot_mx33_row(xq, pw + n * K);
        put_ms(aie4_common::act_bf16_word_scalar(d, act), final_batch && (n + 1 == N_STEP));
      }
    }
    release(w0, w_prod, 1);
  }
  if constexpr (W_SLOTS == 2)
    pp[PP_IDX_W] = slot;
}
