// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q4_CORE_H__
#define __Q4_CORE_H__
#include "aie_kernel_utils.h"
#include "common.hpp"

/// bf16 has an 8 bit exponent and a 7 bit mantissa, so the [128, 256) binade has
/// an ulp of exactly 1: the bit pattern 0x4300 | v *is* the number 128 + v, for
/// every v in [0, 15].  A uint4 -> bf16 conversion is therefore just byte
/// placement -- unpack the nibbles to bytes and zip 0x43 in as the high byte --
/// instead of aie::to_float's convert chain through the accumulator files.  The
/// weights come out biased by 128, which the caller pays back for free.
static constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;
static constexpr int   NIBBLE_BIAS        = 128;

static inline __attribute__((always_inline)) aie::vector<bf16, 64> _q4_biased_bf16(
    aie::vector<uint8, 64> nibble_bytes,
    aie::vector<uint8, 64> bias_bytes
) {
    // little endian: low byte is the nibble, high byte the 0x43 exponent field
    return aie::vector_cast<bf16>(
        aie::concat(aie::interleave_zip(nibble_bytes, bias_bytes, 1)));
}

// lane n * 8 + k = v[n]: one value per row of an n-major 8 x 8 tile
static inline __attribute__((always_inline)) aie::vector<bf16, 64> _splat8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}

// lane g * 8 + r = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> _rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

/// @brief Dequantize one core's 16 rows of a Q4_K weight unit (the decode kernel's order, q4k_to_npu in
///        FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_decode.cpp) into bfp16 mmul B tiles.
///
/// The unit is one 32 row x 256 column block, row = 16 H + 2 r + par:
///
///     scales u8   [hp 4][g 8][r 8]          at 0      (hp = 2 H + par)
///     mins   u8   [hp 4][g 8][r 8]          at 256
///     qs          [H 2][par 2][kt 32][r 8][k 8] nibbles, low first, at 512 (column 8 kt + k)
///     S, M   bf16 [hp 4][r 8]               at 4608, 4672 (M stored negated)
///
/// and w = S s_g q + M m_g.  Core H owns rows 16 H .. 16 H + 15; per k block kt, zipping the par 0 and par 1
/// [r][k] tiles in groups of 8 gives rows 2 r + par in order, already n major: lo = rows +0..7, hi = +8..15.
///
/// Output: region[kt * 2 + (0: rows +0..7, 1: rows +8..15)], each 8 n x 8 k, n major (the operand layout of
/// mac_8x8_8x8T). Every weight is rounded once, fp32 -> bfp16; the caller sets the rounding mode.
///
/// @param scr  64-byte aligned scratch, 512 bytes (the row ordered per-group scales and mins)
static inline void _Q4_K_bfp16_q4m(bfp16ebs8* w_region, const uint8* qw, int H, bf16* scr) {
    static constexpr int LANES = 64;
    const uint8* sc = qw + 128 * H;               // hp = 2 H: par 0, then par 1 64 bytes on
    const uint8* mn = qw + 256 + 128 * H;
    const bf16*  S  = (const bf16*)(qw + 4608 + 32 * H);
    const bf16*  M  = (const bf16*)(qw + 4672 + 32 * H);
    const uint8* q0 = qw + 512 + 2048 * H;
    const uint8* q1 = q0 + 1024;

    // effective scale / min per [g][r] of each parity, rounded to bf16 (the MAC operand), then zipped to the row
    // order [g][n 16] (n = 2 r + par) in scr: scales at 0, mins at 128
    auto eff = [](const uint8* v, const bf16* s8) {
        aie::accum<accfloat, LANES> t;
        t.from_vector(aie::to_float(aie::load_v<LANES>(v), 0));
        return aie::mul(t.template to_vector<bf16>(), _rep8(aie::load_v<8>(s8))).template to_vector<bf16>();
    };
    {
        auto z = aie::interleave_zip(eff(sc, S), eff(sc + 64, S + 8), 1);
        aie::store_v(scr, z.first);
        aie::store_v(scr + 64, z.second);
        z = aie::interleave_zip(eff(mn, M), eff(mn + 64, M + 8), 1);
        aie::store_v(scr + 128, z.first);
        aie::store_v(scr + 192, z.second);
    }

    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);
    const aie::vector<uint8, LANES> bias_bytes = aie::broadcast<uint8, LANES>(Q4_BIASED_EXP_BYTE);

    for (int g = 0; g < 8; g++) {
        const aie::vector<bf16, LANES> s_lo = _splat8(aie::load_v<8>(scr + 16 * g));
        const aie::vector<bf16, LANES> s_hi = _splat8(aie::load_v<8>(scr + 16 * g + 8));
        // the MAC operand is 128 + q: base = M m - 128 S s (both bf16 exact, 128 a power of two: exact)
        aie::accum<accfloat, LANES> b_lo, b_hi;
        b_lo.from_vector(_splat8(aie::load_v<8>(scr + 128 + 16 * g)));
        b_hi.from_vector(_splat8(aie::load_v<8>(scr + 128 + 16 * g + 8)));
        b_lo = aie::msc(b_lo, s_lo, bfloat16(NIBBLE_BIAS));
        b_hi = aie::msc(b_hi, s_hi, bfloat16(NIBBLE_BIAS));

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(2, 2)
        for (int j = 0; j < 2; j++) {
            // two k blocks per 64 byte load of each parity
            const int kt = 4 * g + 2 * j;
            aie::vector<uint8, 128> u0 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(q0 + 32 * kt)));
            aie::vector<uint8, 128> u1 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(q1 + 32 * kt)));
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) {
                auto t = aie::interleave_zip(u0.template extract<64>(e), u1.template extract<64>(e), 8);
                w_out << ::to_v64bfp16ebs8(aie::mac(b_lo, _q4_biased_bf16(t.first, bias_bytes), s_lo));
                w_out << ::to_v64bfp16ebs8(aie::mac(b_hi, _q4_biased_bf16(t.second, bias_bytes), s_hi));
            }
        }
    }
}

/// @brief Dequantize one Q8_0 unit (16 rows x 256 columns, the decode kernel's order, q8_to_npu) into bfp16 tiles.
///
///     d bf16 [g 8][row 16] at 0, q int8 [hp 2][kt 32][r 8][k 8] at 256 (row 8 hp + r, column 8 kt + k)
///
/// w = d q, exact in fp32, rounded once to bfp16. Output region[kt * 2 + hp] as _Q4_K_bfp16_q4m.
static inline void _Q8_bfp16(bfp16ebs8* w_region, const uint8* qw) {
    static constexpr int LANES = 64;
    const bf16* d = (const bf16*)qw;
    const int8* q = (const int8*)(qw + 256);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);
    for (int g = 0; g < 8; g++) {
        const aie::vector<bf16, LANES> s_lo = _splat8(aie::load_v<8>(d + 16 * g));
        const aie::vector<bf16, LANES> s_hi = _splat8(aie::load_v<8>(d + 16 * g + 8));
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, 4)
        for (int kt = 4 * g; kt < 4 * g + 4; kt++) {
            aie::accum<accfloat, LANES> a, b;
            a.from_vector(aie::to_float(aie::load_v<LANES>(q + 64 * kt), 0));
            b.from_vector(aie::to_float(aie::load_v<LANES>(q + 2048 + 64 * kt), 0));
            w_out << ::to_v64bfp16ebs8(aie::mul(a.template to_vector<bf16>(), s_lo));
            w_out << ::to_v64bfp16ebs8(aie::mul(b.template to_vector<bf16>(), s_hi));
        }
    }
}

#endif // __Q4_CORE_H__
