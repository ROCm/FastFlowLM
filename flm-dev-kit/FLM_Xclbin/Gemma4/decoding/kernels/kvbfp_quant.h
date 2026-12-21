// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __KVBFP_QUANT_H__
#define __KVBFP_QUANT_H__

#include "aie_kernel_utils.h"
#include "model_spec.h"

// Quantize one bf16 head row of length DH into int8 mantissas m[0..DH-1]
// sharing one unsigned biased exponent E (value = int8 * 2^(E - 133)).
// Note: m must be 32-byte aligned because aie::store_v writes 32/64-byte vectors.
static inline uint8_t kvb_quant_row(const bf16 *__restrict x, int8_t *__restrict m) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    aie::set_saturation(aie::saturation_mode::saturate);
    aie::vector<int16, 32> emax = aie::zeros<int16, 32>();
    for (int j = 0; j < DH; j += 32) {
        const aie::vector<int16, 32> b = aie::load_v<32>(x + j).template cast_to<int16>();
        emax = aie::max(emax, aie::bit_and(b, aie::broadcast<int16, 32>((int16)0x7FFF)));
    }
    int32_t E = aie::reduce_max(emax) >> 7;
    if (E < 7) {
        for (int j = 0; j < DH; j += 64) {
            aie::store_v(m + j, aie::zeros<int8, 64>());
        }
        return (uint8_t)E;
    }
    for (int pass = 0; pass < 2; ++pass, ++E) {
        // 2^(133 - E) is exact in bf16, so x * f divides by the step without intermediate rounding.
        const int16_t fbits = (int16_t)((260 - E) << 7);
        const bf16 f = *(const bf16 *)&fbits;
        int32_t top = 0;
        for (int j = 0; j < DH; j += 32) {
            const aie::accum<accfloat, 32> p = aie::mul(aie::load_v<32>(x + j), f);
            const aie::vector<int32, 32> q = aie::to_fixed<int32>(p.template to_vector<float>(), 0);
            top = aie::reduce_max(aie::max(q, top));
            aie::accum<acc32, 32> qa;
            qa.from_vector(q, 0);
            aie::store_v(m + j, qa.template to_vector<int8>(0));
        }
        if (top <= 127) {
            break;
        }
    }
    return (uint8_t)E;
}

#endif // __KVBFP_QUANT_H__
