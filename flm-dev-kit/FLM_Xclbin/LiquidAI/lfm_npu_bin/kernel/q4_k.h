// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q4_K_H__
#define __Q4_K_H__

#include "aie_kernel_utils.h"

// Q4_K, one 32 x 256 block: w = S[r] * s * u + M[r] * m, u an unsigned nibble, s and m uint8 per 32
// columns of a row. The same bytes the host gives the matmul prefill kernel.
typedef struct {
    uint8 scales[8 * 32]; // group major: scales[g * 32 + row]
    uint8 mins[8 * 32];
    uint8 qs[32 * 256 / 2]; // column major, 16 bytes a column, the even row in the low nibble
    bf16 S[32];
    bf16 M[32];
} q4k_block;

static_assert(sizeof(q4k_block) == 4736);

inline aie::vector<bf16, 32> _u8_to_bf16(const aie::vector<uint8, 32> v) {
    aie::accum<accfloat, 32> acc;
    acc.from_vector(aie::to_float(v, 0));
    return acc.template to_vector<bf16>();
}

// c += A * B.
// HAS_MIN (the lm_head): the nibble's top bit is flipped (q = u - 8, signed) and the two levels are
// folded: w = (S s) q + (M m + 8 S s).
// Else (a layer block, made from a symmetric Q4_1 block d * q): m == s is d = S s with u = q + 8,
// m < s is d = -S s with u = 7 - q. XOR with 8 or 7 gives q back, so w = d q and there is no min.
template <bool HAS_MIN>
__attribute__((noinline)) void _qmm_q4k_32x256(const q4k_block* A, const bf16* B, float* c) {
    constexpr int pr = 32;

    const uint8* q_ptr = A->qs;
    aie::vector<uint8, 64> flip = aie::broadcast<uint8, 64>(0x88);
    const aie::vector<bf16, pr> row_S = aie::load_v<pr>(A->S);
    const aie::vector<bf16, pr> row_M = aie::load_v<pr>(A->M);
    const aie::vector<bf16, pr> row_neg_S =
        aie::bit_xor(row_S.template cast_to<uint16>(), aie::broadcast<uint16, pr>(0x8000)).template cast_to<bf16>();

    aie::accum<accfloat, pr> c_accum;
    c_accum.from_vector(aie::load_v<pr>(c));

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int g = 0; g < 8; g++) {
        aie::vector<bf16, 32> b_col = aie::load_v<32>(B + g * 32);
        const aie::vector<uint8, 32> s = aie::load_v<32>(A->scales + g * pr);
        const aie::vector<uint8, 32> m = aie::load_v<32>(A->mins + g * pr);

        aie::vector<bf16, pr> a_scales;
        aie::vector<bf16, pr> a_mins;
        if constexpr (HAS_MIN) {
            aie::accum<accfloat, pr> scale_acc = aie::mul(_u8_to_bf16(s), row_S);
            a_scales = scale_acc.template to_vector<bf16>();
            aie::accum<accfloat, pr> min_acc = aie::mul(_u8_to_bf16(m), row_M);
            min_acc = aie::mac(min_acc, a_scales, (bfloat16)8.0f);
            a_mins = min_acc.template to_vector<bf16>();
        } else {
            const aie::mask<32> negative = aie::lt(m, s);
            aie::accum<accfloat, pr> scale_acc = aie::mul(_u8_to_bf16(s), aie::select(row_S, row_neg_S, negative));
            a_scales = scale_acc.template to_vector<bf16>();
            // per row 8 or 7, then two rows a byte; 16 bytes are one column of the group
            aie::vector<uint16, 16> pair =
                aie::select(aie::broadcast<uint8, 32>(8), aie::broadcast<uint8, 32>(7), negative).template cast_to<uint16>();
            pair = aie::bit_or(pair, aie::downshift(pair, 4));
            const aie::vector<uint8, 16> column = aie::filter_even(pair.template cast_to<uint8>());
            flip = aie::concat(column, column, column, column);
        }

        aie::accum<accfloat, pr> c_local_accum;
        c_local_accum.from_vector(aie::zeros<float, pr>());

        AIE_LOOP_UNROLL_FULL
        for (int l = 0; l < 8; l++) { // 128 nibbles = 4 columns of 32 rows
            aie::vector<uint8, 64> bytes = aie::load_v<64>(q_ptr);
            q_ptr += 64;
            aie::accum<accfloat, 128> a_acc;
            a_acc.from_vector(aie::to_float(aie::bit_xor(bytes, flip).template cast_to<int4>(), 0));
            aie::vector<bf16, 128> a = a_acc.template to_vector<bf16>();

            c_local_accum = aie::mac(c_local_accum, a.template extract<pr>(0), (bfloat16)b_col.get(l * 4 + 0));
            c_local_accum = aie::mac(c_local_accum, a.template extract<pr>(1), (bfloat16)b_col.get(l * 4 + 1));
            c_local_accum = aie::mac(c_local_accum, a.template extract<pr>(2), (bfloat16)b_col.get(l * 4 + 2));
            c_local_accum = aie::mac(c_local_accum, a.template extract<pr>(3), (bfloat16)b_col.get(l * 4 + 3));
        }
        c_accum = aie::mac(c_accum, c_local_accum.template to_vector<bf16>(), a_scales);

        if constexpr (HAS_MIN) {
            // fp32 sum of the 32 inputs (a float vector add does not legalize on this Peano, so add in the accumulator)
            aie::accum<accfloat, 16> b_acc;
            b_acc.from_vector(b_col.template extract<16>(0));
            b_acc = aie::add(b_acc, b_col.template extract<16>(1));
            float sum_b = aie::reduce_add(b_acc.template to_vector<float>());
            c_accum = aie::mac(c_accum, a_mins, (bfloat16)sum_b);
        }
    }
    aie::store_v(c, c_accum.template to_vector<float>());
}

template <int M, int N, bool HAS_MIN>
inline void _qmm_bf16(const q4k_block* A, const bf16* B, float* c) {
    static_assert(M == 32 && N == 256);
    _qmm_q4k_32x256<HAS_MIN>(A, B, c);
}

#endif // __Q4_K_H__
