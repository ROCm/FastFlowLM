//===- mvm_dot.cc - L=1 small/general-(K, N) bf16 dot kernel ----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mvm_dot_params.hpp"

namespace mvm_dot {

using bf16 = bfloat16;
using v32bf = aie::vector<bf16, 32>;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) float dot_bf16_row(const bf16 *restrict px, const bf16 *restrict pw) {
  accf32 d0 = aie::zeros<accfloat, 32>(), d1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(K / 64)
  for (int i = 0; i < K / 64; ++i) {
    d0 = aie::mac(d0, aie::load_v<32>(px), aie::load_v<32>(pw));
    d1 = aie::mac(d1, aie::load_v<32>(px + 32), aie::load_v<32>(pw + 32));
    px += 64;
    pw += 64;
  }
  return aie4_common::lane_sum32(d0, d1);
}

static inline __attribute__((always_inline)) void dot_bf16_row2(float &s0, float &s1, const bf16 *restrict px,
                                                                const bf16 *restrict pw0, const bf16 *restrict pw1) {
  accf32 a0 = aie::zeros<accfloat, 32>(), a1 = aie::zeros<accfloat, 32>();
  accf32 b0 = aie::zeros<accfloat, 32>(), b1 = aie::zeros<accfloat, 32>();
#pragma clang loop min_iteration_count(K / 64)
  for (int i = 0; i < K / 64; ++i) {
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
  s0 = aie4_common::lane_sum32(a0, a1);
  s1 = aie4_common::lane_sum32(b0, b1);
}

} // namespace mvm_dot

using namespace mvm_dot;

extern "C" void zero_int32(int32_t *p, int32_t n) {
  aie4_common::zero_int32(p, n);
}

extern "C" void mvm_dot_run(bf16 *x, bf16 *w0, bf16 *w1, int32_t *rtp, int32_t *pp, int32_t w_batches,
                            int32_t w_prod, int32_t w_cons) {
  const int32_t act = rtp[RTP_IDX_ACT];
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
        dot_bf16_row2(d0, d1, x, pw + n * K, pw + (n + 1) * K);
        const uint32_t y0 = (uint32_t)aie4_common::act_bf16_word_scalar(d0, act) >> 16;
        const uint32_t y1 = (uint32_t)aie4_common::act_bf16_word_scalar(d1, act) & 0xffff0000u;
        put_ms((int32_t)(y0 | y1), final_batch && (n + 2 == N_STEP));
      }
    } else if constexpr (N_STEP % 2 == 0) {
      for (int n = 0; n < N_STEP; n += 2) {
        float d0, d1;
        dot_bf16_row2(d0, d1, x, pw + n * K, pw + (n + 1) * K);
        put_ms(aie4_common::act_bf16_word_scalar(d0, act), false);
        put_ms(aie4_common::act_bf16_word_scalar(d1, act), final_batch && (n + 2 == N_STEP));
      }
    } else {
      for (int n = 0; n < N_STEP; ++n) {
        const float d = dot_bf16_row(x, pw + n * K);
        put_ms(aie4_common::act_bf16_word_scalar(d, act), final_batch && (n + 1 == N_STEP));
      }
    }
    release(w0, w_prod, 1);
  }
  if constexpr (W_SLOTS == 2)
    pp[PP_IDX_W] = slot;
}
