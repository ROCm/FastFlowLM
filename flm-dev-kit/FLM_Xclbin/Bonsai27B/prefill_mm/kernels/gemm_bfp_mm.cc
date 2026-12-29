// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"

static constexpr unsigned MM_M = 64, MM_N = 32, MM_RS = 8, GQP_KC = 128;
static constexpr unsigned ROW_B = MM_M / MM_RS;  // 8
static constexpr unsigned COL_B = MM_N / MM_RS;  // 4
static constexpr unsigned K_B = GQP_KC / MM_RS;  // 16

extern "C" {

void gqp_zero_c(float *__restrict c) {
  const aie::vector<float, 32> z = aie::zeros<float, 32>();
  AIE_LOOP_RANGE(64, 64)
  for (unsigned i = 0; i < MM_M * MM_N; i += 32) aie::store_v(c + i, z);
}

void gqp_mm_bfp(const uint8_t *__restrict pA_u8, const uint8_t *__restrict pB_u8, float *__restrict pC) {
  const int8_t *__restrict pA = reinterpret_cast<const int8_t *>(pA_u8);
  const bfp16ebs8 *__restrict pB = reinterpret_cast<const bfp16ebs8 *>(pB_u8);
  const int *__restrict pE = reinterpret_cast<const int *>(pA + MM_M * GQP_KC);
  AIE_LOOP_MIN_ITERATION_COUNT(4)
  for (unsigned z = 0; z < ROW_B; z += 2) {
    float *__restrict pC1 = pC + (z * COL_B) * 64;
    float *__restrict pC2 = pC + ((z + 1) * COL_B) * 64;
    const int e0l = pE[2 * z], e0h = pE[2 * z + 1], e1l = pE[2 * z + 2], e1h = pE[2 * z + 3];
    for (unsigned j = 0; j < COL_B; j += 2) {
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sb(pB);
      sb.seek(j * K_B);
      const v64int8 *__restrict pA0 = reinterpret_cast<const v64int8 *>(pA + z * K_B * 64);
      const v64int8 *__restrict pA1 = pA0 + K_B;
      v64accfloat c00 = aie::accum<accfloat, 64>(aie::load_v<64>(pC1));
      v64accfloat c01 = aie::accum<accfloat, 64>(aie::load_v<64>(pC1 + 64));
      v64accfloat c10 = aie::accum<accfloat, 64>(aie::load_v<64>(pC2));
      v64accfloat c11 = aie::accum<accfloat, 64>(aie::load_v<64>(pC2 + 64));
      AIE_LOOP_RANGE(K_B, K_B)
      AIE_LOOP_UNROLL(2)
      for (unsigned i = 0; i < K_B; ++i) {
        v64bfp16ebs8 A0, A1;
        A0.mantissa = *pA0++;
        A1.mantissa = *pA1++;
        A0 = ::insert(::insert(A0, 0, e0l), 1, e0h);
        A1 = ::insert(::insert(A1, 0, e1l), 1, e1h);
        const v64bfp16ebs8 B0 = sb.pop();
        const v64bfp16ebs8 B1 = sb.pop();
        c00 = mac_8x8_8x8T(A0, B0, c00);
        c01 = mac_8x8_8x8T(A0, B1, c01);
        c10 = mac_8x8_8x8T(A1, B0, c10);
        c11 = mac_8x8_8x8T(A1, B1, c11);
      }
      aie::store_v(pC1, aie::accum<accfloat, 64>(c00).template to_vector<float>());
      aie::store_v(pC1 + 64, aie::accum<accfloat, 64>(c01).template to_vector<float>());
      aie::store_v(pC2, aie::accum<accfloat, 64>(c10).template to_vector<float>());
      aie::store_v(pC2 + 64, aie::accum<accfloat, 64>(c11).template to_vector<float>());
      pC1 += 128;
      pC2 += 128;
    }
  }
}

void gqp_c_tok_major(const float *__restrict acc, float *__restrict out) {
  AIE_LOOP_RANGE(8, 8)
  for (unsigned z = 0; z < 8; ++z) {
    AIE_LOOP_UNROLL_FULL
    for (unsigned j = 0; j < 4; ++j) {
      const float *__restrict blk = acc + (z * 4 + j) * 64;
      const aie::vector<int32_t, 32> t0 = aie::transpose(aie::vector_cast<int32_t>(aie::load_v<32>(blk)), 4, 8);
      const aie::vector<int32_t, 32> t1 = aie::transpose(aie::vector_cast<int32_t>(aie::load_v<32>(blk + 32)), 4, 8);
      const auto zz = aie::interleave_zip(t0, t1, 4);
      const aie::vector<float, 32> lo = aie::vector_cast<float>(zz.first), hi = aie::vector_cast<float>(zz.second);
      AIE_LOOP_UNROLL_FULL
      for (unsigned tt = 0; tt < 4; ++tt) {
        aie::store_v(out + (j * 8 + tt) * 64 + z * 8, lo.template extract<8>(tt));
        aie::store_v(out + (j * 8 + 4 + tt) * 64 + z * 8, hi.template extract<8>(tt));
      }
    }
  }
}

}  // extern "C"
