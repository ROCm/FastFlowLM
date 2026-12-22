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

// _splat8 of v2 = [v v] (the 8 values stored twice): the 64 lane copy is register moves, then one transpose
static inline __attribute__((always_inline)) aie::vector<bf16, 64> _splat8_rep2(aie::vector<bf16, 16> v2) {
    aie::vector<bf16, 32> v32 = aie::concat(v2, v2);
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
/// and w = S s_g q + M m_g.  Core H owns rows 16 H .. 16 H + 15.  Per k block kt the par 0 [r][k] tile is the
/// lo B tile and the par 1 tile the hi one, as they are (no row interleave: shuffle slot ops are what bind this
/// loop), so the lo tile carries rows 2 r and the hi tile rows 2 r + 1; q4_unzip_pair puts the y columns back.
/// Building with Q4_ROW_ZIP zips the two tiles in groups of 8 instead (lo = rows +0..7, hi = +8..15, y in
/// order): the same products, bit for bit.
///
/// Output: region[kt * 2 + (0: lo, 1: hi)], each 8 n x 8 k, n major (the operand layout of mac_8x8_8x8T). Every
/// weight is rounded once, fp32 -> bfp16; the caller sets the rounding mode.
///
/// @param scr  64-byte aligned scratch, 1 KB (the per-group scales and mins of the lo / hi rows)
static inline void _Q4_K_bfp16_q4m(bfp16ebs8* __restrict w_region, const uint8* __restrict qw, int H,
                                   bf16* __restrict scr) {
    static constexpr int LANES = 64;
    const uint8* sc = qw + 128 * H;               // hp = 2 H: par 0, then par 1 64 bytes on
    const uint8* mn = qw + 256 + 128 * H;
    const bf16*  S  = (const bf16*)(qw + 4608 + 32 * H);
    const bf16*  M  = (const bf16*)(qw + 4672 + 32 * H);
    const uint8* q0 = qw + 512 + 2048 * H;
    const uint8* q1 = q0 + 1024;

    // effective scale / min per [g][r] of each parity, rounded to bf16 (the MAC operand), stored per group as
    // [lo lo hi hi] (each 8 values twice, so a splat is one load + transpose): scales at 0, mins at 256
    auto eff = [](const uint8* v, const bf16* s8) {
        aie::accum<accfloat, LANES> t;
        t.from_vector(aie::to_float(aie::load_v<LANES>(v), 0));
        return aie::mul(t.template to_vector<bf16>(), _rep8(aie::load_v<8>(s8))).template to_vector<bf16>();
    };
#ifdef Q4_ROW_ZIP
    constexpr int PZ = 1;                         // lo / hi = rows +0..7 / +8..15
#else
    constexpr int PZ = 8;                         // lo / hi = par 0 / par 1
#endif
    for (int i = 0; i < 2; i++) {
        const uint8* v = i ? mn : sc;
        const bf16* s8 = i ? M : S;
        auto z = aie::interleave_zip(eff(v, s8), eff(v + 64, s8 + 8), PZ);
        auto r = aie::interleave_zip(z.first, z.first, 8);
        aie::store_v(scr + 256 * i, r.first);
        aie::store_v(scr + 256 * i + 64, r.second);
        r = aie::interleave_zip(z.second, z.second, 8);
        aie::store_v(scr + 256 * i + 128, r.first);
        aie::store_v(scr + 256 * i + 192, r.second);
    }

    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(w_region);
    const aie::vector<uint8, LANES> bias_bytes = aie::broadcast<uint8, LANES>(Q4_BIASED_EXP_BYTE);

    // one software pipelined loop over the groups (the k loops unrolled inside)
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int g = 0; g < 8; g++) {
        const aie::vector<bf16, LANES> s_lo = _splat8_rep2(aie::load_v<16>(scr + 32 * g));
        const aie::vector<bf16, LANES> s_hi = _splat8_rep2(aie::load_v<16>(scr + 32 * g + 16));
        // the MAC operand is 128 + q: base = M m - 128 S s (both bf16 exact, 128 a power of two: exact)
        aie::accum<accfloat, LANES> b_lo, b_hi;
        b_lo.from_vector(_splat8_rep2(aie::load_v<16>(scr + 256 + 32 * g)));
        b_hi.from_vector(_splat8_rep2(aie::load_v<16>(scr + 256 + 32 * g + 16)));
        b_lo = aie::msc(b_lo, s_lo, bfloat16(NIBBLE_BIAS));
        b_hi = aie::msc(b_hi, s_hi, bfloat16(NIBBLE_BIAS));

#pragma clang loop unroll(full)
        for (int j = 0; j < 2; j++) {
            // two k blocks per 64 byte load of each parity
            const int kt = 4 * g + 2 * j;
            aie::vector<uint8, 128> u0 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(q0 + 32 * kt)));
            aie::vector<uint8, 128> u1 = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(q1 + 32 * kt)));
#pragma clang loop unroll(full)
            for (int e = 0; e < 2; e++) {
#ifdef Q4_ROW_ZIP
                auto t = aie::interleave_zip(u0.template extract<64>(e), u1.template extract<64>(e), 8);
                w_out << ::to_v64bfp16ebs8(aie::mac(b_lo, _q4_biased_bf16(t.first, bias_bytes), s_lo));
                w_out << ::to_v64bfp16ebs8(aie::mac(b_hi, _q4_biased_bf16(t.second, bias_bytes), s_hi));
#else
                w_out << ::to_v64bfp16ebs8(aie::mac(b_lo, _q4_biased_bf16(u0.template extract<64>(e), bias_bytes), s_lo));
                w_out << ::to_v64bfp16ebs8(aie::mac(b_hi, _q4_biased_bf16(u1.template extract<64>(e), bias_bytes), s_hi));
#endif
            }
        }
    }
}

#ifdef Q4_ROW_ZIP
static constexpr bool Q4_Y_UNZIP = false;
#else
static constexpr bool Q4_Y_UNZIP = true;
#endif
/// @brief Put back the columns of one core's two n8 output tiles [2][8 m][8 n] (bf16, in place) of a Q4_K
///        product: tile 0 holds the rows 2 r, tile 1 the rows 2 r + 1 (r = 0..7).
static inline __attribute__((always_inline)) void q4_unzip_pair(bf16* __restrict p) {
    const aie::vector<bf16, 64> a = aie::load_v<64>(p), b = aie::load_v<64>(p + 64);
    const auto lo = aie::interleave_zip(aie::filter_even(a, 4), aie::filter_even(b, 4), 1);
    const auto hi = aie::interleave_zip(aie::filter_odd(a, 4), aie::filter_odd(b, 4), 1);
    aie::store_v(p, aie::concat(lo.first, lo.second));
    aie::store_v(p + 64, aie::concat(hi.first, hi.second));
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
