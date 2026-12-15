//===- mvm_dot_q8_1.cc - L=1 small/general-(K, N) Q8_1 dot ------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>

#include "aie4_math.hpp"
#undef FMT_OUT
#undef OUT_BLOCK_VALS
#undef OUT_BLOCK_BYTES
#include "mvm_dot_q8_1_params.hpp"

namespace mvm_dot_q8_1 {

using bf16 = bfloat16;
using accf32 = aie::accum<accfloat, 32>;

static inline __attribute__((always_inline)) float dot_q8_1_row(const uint8_t *restrict xq, const bf16 *restrict pw) {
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

} // namespace mvm_dot_q8_1

using namespace mvm_dot_q8_1;

extern "C" void mvm_dot_q8_1_init(int32_t *pp) {
  aie4_common::zero_int32(pp, PP_LEN);
}

extern "C" void mvm_dot_q8_1_run(int32_t *x, bf16 *w0, bf16 *w1, int32_t *rtp, int32_t *pp, int32_t w_batches,
                                 int32_t w_prod, int32_t w_cons) {
  const int32_t act = rtp[RTP_IDX_ACT];
  const uint8_t *restrict xq = (const uint8_t *)x;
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
        const uint32_t y0 = (uint32_t)aie4_common::act_bf16_word_scalar(dot_q8_1_row(xq, pw + n * K), act) >> 16;
        const uint32_t y1 = (uint32_t)aie4_common::act_bf16_word_scalar(dot_q8_1_row(xq, pw + (n + 1) * K), act) & 0xffff0000u;
        put_ms((int32_t)(y0 | y1), final_batch && (n + 2 == N_STEP));
      }
    } else {
      for (int n = 0; n < N_STEP; ++n) {
        const float d = dot_q8_1_row(xq, pw + n * K);
        put_ms(aie4_common::act_bf16_word_scalar(d, act), final_batch && (n + 1 == N_STEP));
      }
    }
    release(w0, w_prod, 1);
  }
  if constexpr (W_SLOTS == 2)
    pp[PP_IDX_W] = slot;
}
