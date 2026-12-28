// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_bfp16.hpp
/// \brief 16 rows of 80 values -> the bfp16 tiles of the prefill attention kernel (EXAONE3_5/attention_prefill).
///
/// A tile is 8 x 8 values in 72 bytes, each row one block of an exponent byte (the largest exponent of the 8) and 8 two's
/// complement mantissas, truncated like the AIE2P conversion: q = signed 24-bit mantissa >> (17 + max_exp - exp), the shift
/// capped at 31. 16 rows of 80 values are 20 tiles, 1440 bytes.
#pragma once
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace exaone_bfp16 {

inline constexpr uint32_t DH = 80;
inline constexpr uint32_t BLOCKS = DH / 8;
inline constexpr size_t TILE_BYTES = 72;
inline constexpr size_t ROW_BYTES = DH * 9 / 8;
inline constexpr size_t GROUP_BYTES = 16 * ROW_BYTES;

/// fp32 bit patterns of 16 values
inline __m512i load_bits(const float* p) { return _mm512_castps_si512(_mm512_loadu_ps(p)); }
inline __m512i load_bits(const uint16_t* p) {
    return _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16);
}

/// signed mantissas of 16 values at their block's exponent, as bytes
inline __m128i mantissas(__m512i bits, __m512i exp, __m512i max_exp) {
    const __m512i zero = _mm512_setzero_si512();
    __m512i magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFF));
    magnitude = _mm512_mask_or_epi32(magnitude, _mm512_cmpneq_epi32_mask(exp, zero), magnitude, _mm512_set1_epi32(0x800000));
    const __m512i mantissa = _mm512_mask_sub_epi32(magnitude, _mm512_cmplt_epi32_mask(bits, zero), zero, magnitude);
    const __m512i shift = _mm512_min_epi32(_mm512_add_epi32(_mm512_sub_epi32(max_exp, exp), _mm512_set1_epi32(17)), _mm512_set1_epi32(31));
    return _mm512_cvtepi32_epi8(_mm512_srav_epi32(mantissa, shift));
}

inline __m512i exponents(__m512i bits) { return _mm512_and_si512(_mm512_srli_epi32(bits, 23), _mm512_set1_epi32(0xFF)); }

/// q or K: [10 dh blocks][rows 0-7 | rows 8-15] tiles, a tile row = 8 dh of one row
template <typename T>
inline void pack_rows(uint8_t* group, const T* const rows[16]) {
    for (uint32_t kb = 0; kb < BLOCKS; kb += 2) {
        uint8_t* pair = group + (size_t)kb * 2 * TILE_BYTES;
        for (int r = 0; r < 16; r++) {
            const __m512i bits = load_bits(rows[r] + kb * 8);
            const __m512i exp = exponents(bits);
            __m512i max_exp = _mm512_max_epu32(exp, _mm512_shuffle_epi32(exp, _MM_PERM_CDAB));
            max_exp = _mm512_max_epu32(max_exp, _mm512_shuffle_epi32(max_exp, _MM_PERM_BADC));
            max_exp = _mm512_max_epu32(max_exp, _mm512_shuffle_i32x4(max_exp, max_exp, _MM_SHUFFLE(2, 3, 0, 1)));
            const __m128i q8 = mantissas(bits, exp, max_exp);

            uint8_t* b0 = pair + (r / 8) * TILE_BYTES + (r % 8) * 9;
            uint8_t* b1 = b0 + 2 * TILE_BYTES;
            b0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(max_exp));
            b1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(max_exp, 2));
            _mm_storel_epi64((__m128i*)(b0 + 1), q8);
            _mm_storel_epi64((__m128i*)(b1 + 1), _mm_srli_si128(q8, 8));
        }
    }
}

/// V^T: a tile is 8 dh x 8 keys, each dh one block of its 8 keys. `head` is one head's V^T, laid out per 128 keys as
/// [5 pairs of dh blocks][8 key groups of 16][the two dh blocks][keys 0-7 | 8-15] tiles; `group_index` is the key group.
inline void pack_vt(uint8_t* head, size_t group_index, const uint16_t* const rows[16]) {
    uint8_t* base = head + (group_index / 8) * (BLOCKS * 16) * TILE_BYTES;
    const size_t kt = group_index % 8;
    for (int kg = 0; kg < 2; kg++) {
        for (uint32_t pair = 0; pair < BLOCKS / 2; pair++) {
            // 8 keys x 16 dh (two blocks): max over the keys per dh, then each key's 16 mantissas
            __m512i bits[8];
            __m512i max_exp = _mm512_setzero_si512();
            for (int k = 0; k < 8; k++) {
                bits[k] = load_bits(rows[kg * 8 + k] + pair * 16);
                max_exp = _mm512_max_epu32(max_exp, exponents(bits[k]));
            }
            alignas(64) uint32_t exps[16];
            _mm512_store_si512(exps, max_exp);
            alignas(16) uint8_t q8[8][16];
            for (int k = 0; k < 8; k++)
                _mm_store_si128((__m128i*)q8[k], mantissas(bits[k], exponents(bits[k]), max_exp));
            for (int half = 0; half < 2; half++) {
                uint8_t* tile = base + (pair * 32 + kt * 4 + half * 2 + kg) * TILE_BYTES;
                for (int d = 0; d < 8; d++) {
                    tile[d * 9] = (uint8_t)exps[half * 8 + d];
                    for (int k = 0; k < 8; k++)
                        tile[d * 9 + 1 + k] = q8[k][half * 8 + d];
                }
            }
        }
    }
}

}  // namespace exaone_bfp16
