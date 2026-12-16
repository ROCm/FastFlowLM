// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q1_CORE_H__
#define __Q1_CORE_H__
#include "aie_kernel_utils.h"
#include "common.hpp"

/// Bonsai 1-bit (Q1_0) weight block, the decode layout (Bonsai/decoding, q10_block_t):
///     scales  uint16 fp16 [g 2][row 32]                 d of row r, columns 128 g .. 128 g + 127
///     bits    uint32 [p 32][g 2][q 4]                   bit 4 i + j = sign of row 8 q + i, column 128 g + 4 p + j
/// One block is 32 rows x 256 columns, 1152 bytes.
static constexpr int Q1_GROUP       = 128;
static constexpr int Q1_BLOCK_BYTES = 1152;
static constexpr int Q1_SCALE_BYTES = 2 * QXNX_ROW_BLOCK_SIZE * 2;

/// scale table of one core's 16 rows of one block: [nb 2][g 2][hi, lo][64], lane 8 m + n = row 8 nb + n
static constexpr int Q1_SCL_LANES      = 64;
static constexpr int Q1_SCL_PAIR_ELEMS = 2 * 2 * 2 * Q1_SCL_LANES;

/// fp16 bit patterns -> d = hi + lo, both exact in bf16; exponent field 0 (zero, subnormal) -> 0
/// (same as Bonsai/decoding/kernels/q1_core.h q1_scale_parts)
template <unsigned N>
static inline __attribute__((always_inline)) void
q1_scale_parts(aie::vector<int16, N> h, aie::vector<bf16, N> &hi, aie::vector<bf16, N> &lo) {
    aie::vector<int16, N> sign = aie::bit_and((int16)-32768, h);
    aie::vector<int16, N> em = aie::downshift(aie::bit_and((int16)0x7ff8, h), 3);
    aie::vector<int16, N> e7 = aie::bit_and((int16)0x0f80, em);
    aie::vector<int16, N> m3 = aie::bit_and((int16)7, h);

    aie::vector<int16, N> hi_bits   = aie::bit_or(sign, aie::add(em, (int16)(112 << 7)));
    aie::vector<int16, N> base_bits = aie::bit_or(sign, aie::add(e7, (int16)(109 << 7)));
    aie::vector<int16, N> a_bits    = aie::bit_or(base_bits, m3);

    aie::vector<int16, N> keep = aie::neg(aie::min(e7, (int16)1));

    hi = aie::bit_and(hi_bits, keep).template cast_to<bf16>();
    aie::accum<accfloat, N> r;
    r.from_vector(a_bits.template cast_to<bf16>());
    r = aie::msc(r, base_bits.template cast_to<bf16>(), aie::broadcast<bf16, N>((bf16)1.0f));
    lo = aie::bit_and(r.template to_vector<bf16>().template cast_to<int16>(), keep).template cast_to<bf16>();
}

/// 8 int16 -> 64 lanes, lane 8 m + n = s[n] (the n lanes of an 8 x 8 mmul output tile)
static inline __attribute__((always_inline)) aie::vector<int16, 64> q1_repeat8(const int16 *s) {
    aie::vector<int16, 64> r = aie::broadcast<int16, 64>(s[0]);
    for (int n = 1; n < 8; n++)
        r = aie::select(r, aie::broadcast<int16, 64>(s[n]), aie::mask<64>::from_uint64(0x0101010101010101ull << n));
    return r;
}

/// @brief One core's half of a 1-bit block -> exact +-1 bfp16 mmul B tiles and the scale table.
///
/// @param w_region  bfp16 tiles region[kt * 2 + nb] (kt 0..31 k blocks of 8, nb 0..1 = rows row + 8 nb ..),
///                  each 8 n x 8 k, n major: the operand layout of mac_8x8_8x8T (as _Q4_K_bfp16 wrote it)
/// @param scl       this core's scale table for the block (Q1_SCL_PAIR_ELEMS bf16)
/// @param qw        the block
/// @param row       first row this core owns (0 or 16)
static inline void _Q1_bfp16(bfp16ebs8 *__restrict w_region, bf16 *__restrict scl, const uint8 *__restrict qw, int row) {
    const int16 *sc = (const int16 *)qw + row;
    for (int nb = 0; nb < 2; nb++)
        for (int g = 0; g < 2; g++) {
            aie::vector<bf16, 64> hi, lo;
            q1_scale_parts<64>(q1_repeat8(sc + 32 * g + 8 * nb), hi, lo);
            bf16 *ph = scl + (nb * 2 + g) * 2 * Q1_SCL_LANES;
            aie::store_v(ph, hi);
            aie::store_v(ph + Q1_SCL_LANES, lo);
        }

    const aie::vector<bf16, 32> one  = aie::broadcast<bf16, 32>((bf16)1.0f);
    const aie::vector<bf16, 32> mone = aie::broadcast<bf16, 32>((bf16)-1.0f);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);
    const uint32 *bits = (const uint32 *)(qw + Q1_SCALE_BYTES) + row / 8;
    for (int g = 0; g < 2; g++) {
        const uint32 *pb = bits + 4 * g;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(16, 16)
        for (int t = 0; t < 16; t++) {
            // k block 16 g + t = columns 4 p .. 4 p + 7 with p = 2 t, 2 t + 1: words [p][g][q], q = row / 8 + nb
            const uint32 a0 = pb[0], a1 = pb[1], b0 = pb[8], b1 = pb[9];
            pb += 16;
            auto z0 = aie::interleave_zip(aie::select(mone, one, aie::mask<32>::from_uint32(a0)),
                                          aie::select(mone, one, aie::mask<32>::from_uint32(b0)), 4);
            auto z1 = aie::interleave_zip(aie::select(mone, one, aie::mask<32>::from_uint32(a1)),
                                          aie::select(mone, one, aie::mask<32>::from_uint32(b1)), 4);
            w_out << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::concat(z0.first, z0.second)));
            w_out << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::concat(z1.first, z1.second)));
        }
    }
}

#endif // __Q1_CORE_H__
