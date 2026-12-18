// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_bfp16.hpp
/// \brief bfp16 copy of the finished 16-key K/V chunks that decode attention reads, and the
///        ranged BO syncs it needs. Started from detail/hunyuan_npu/hunyuan_bfp16.hpp (own
///        namespace); the packers round to nearest even.
#ifndef __BONSAI_BFP16_HPP__
#define __BONSAI_BFP16_HPP__
#include <immintrin.h>
#include <cassert>
#include <cstdint>
#include <cstring>
#include "buffer.hpp"
#include "typedef.hpp"

namespace bonsai_bfp16 {

/// bytes of one 16-key chunk of one head (128 dh): 16 d-blocks x 2 key blocks x 72 B
constexpr size_t HEAD_CHUNK_BYTES = 2304;
constexpr int CHUNK_KEYS = 16;

// The packers round to nearest even, as the attention cores' own conversions do (they set conv_even):
// to_v64bfp16ebs8 rounds each value to an 8-bit mantissa under the block's largest exponent, ties to
// even; a positive value that rounds up to +128 does not fit, so that block takes the next exponent
// and its 8 values are rounded again from the inputs; subnormal inputs read as 0. A finished chunk
// is then byte for byte what the cores make of the same bf16 rows (the newest-chunk path).
// _bfp16_rne_tile_group is detail/hunyuan_npu/hunyuan_bfp16.hpp's, copied.

/// 16 rows of Din bf16 (row_stride apart) -> bfp16 tiles [Din / 8][2 row blocks][72 B] (8 values
/// of one row share an exponent). Din % 32 == 0.
inline void _bfp16_rne_tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride = 0) {
    const size_t stride = row_stride > 0 ? row_stride : Din;
    const __m512i exp_mask = _mm512_set1_epi16(0xFF);
    const __m512i mantissa_mask = _mm512_set1_epi16(0x7F);
    const __m512i implicit_one = _mm512_set1_epi16(0x80);
    const __m512i one = _mm512_set1_epi16(1);
    const __m512i eight = _mm512_set1_epi16(8);
    const __m512i top = _mm512_set1_epi16(128);
    const __m512i zero = _mm512_setzero_si512();
    auto block_max = [](__m512i v) {
        v = _mm512_max_epu16(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC));
        v = _mm512_max_epu16(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
        return _mm512_max_epu16(v, _mm512_rol_epi32(v, 16));
    };

    assert(Din % 32 == 0);
    for (int kb = 0; kb < Din / 8; kb += 4) {
        uint8_t* tiles = group_tiles + (size_t)kb * 144;
        for (int r = 0; r < 16; r++) {
            const __m512i bits = _mm512_loadu_si512((const void*)(rows + r * stride + kb * 8));
            const __m512i exp = _mm512_and_si512(_mm512_srli_epi16(bits, 7), exp_mask);
            const __mmask32 normal = _mm512_cmpneq_epi16_mask(exp, zero);
            const __mmask32 negative = _mm512_movepi16_mask(bits);
            const __m512i m8 = _mm512_maskz_mov_epi16(normal, _mm512_or_si512(_mm512_and_si512(bits, mantissa_mask), implicit_one));
            __m512i max_exp = block_max(exp);

            auto round_shift = [&](__m512i d) {
                d = _mm512_min_epu16(d, eight);
                const __m512i shift = _mm512_add_epi16(d, one);
                const __m512i half_minus_one = _mm512_sub_epi16(_mm512_sllv_epi16(one, d), one);
                const __m512i odd = _mm512_and_si512(_mm512_srlv_epi16(m8, shift), one);
                return _mm512_srlv_epi16(_mm512_add_epi16(_mm512_add_epi16(m8, half_minus_one), odd), shift);
            };
            const __m512i d = _mm512_sub_epi16(max_exp, exp);
            __m512i q = round_shift(d);
            const __mmask32 overflow = _mm512_mask_cmpge_epu16_mask(~negative, q, top);
            if (overflow) {
                const __m512i bump = block_max(_mm512_maskz_mov_epi16(overflow, one));
                max_exp = _mm512_add_epi16(max_exp, bump);
                q = round_shift(_mm512_add_epi16(d, bump));
            }
            const __m512i mantissa = _mm512_mask_sub_epi16(q, negative, zero, q);

            const __m256i q8 = _mm512_cvtepi16_epi8(mantissa);
            const __m256i e8 = _mm512_cvtepi16_epi8(max_exp);
            const __m128i q_lo = _mm256_castsi256_si128(q8);
            const __m128i q_hi = _mm256_extracti128_si256(q8, 1);
            const __m128i e_lo = _mm256_castsi256_si128(e8);
            const __m128i e_hi = _mm256_extracti128_si256(e8, 1);
            uint8_t* block_0 = tiles + (r / 8) * 72 + (r % 8) * 9;
            uint8_t* block_1 = block_0 + 144;
            uint8_t* block_2 = block_0 + 288;
            uint8_t* block_3 = block_0 + 432;
            block_0[0] = (uint8_t)_mm_extract_epi8(e_lo, 0);
            block_1[0] = (uint8_t)_mm_extract_epi8(e_lo, 8);
            block_2[0] = (uint8_t)_mm_extract_epi8(e_hi, 0);
            block_3[0] = (uint8_t)_mm_extract_epi8(e_hi, 8);
            _mm_storel_epi64((__m128i*)(block_0 + 1), q_lo);
            _mm_storeh_pd((double*)(block_1 + 1), _mm_castsi128_pd(q_lo));
            _mm_storel_epi64((__m128i*)(block_2 + 1), q_hi);
            _mm_storeh_pd((double*)(block_3 + 1), _mm_castsi128_pd(q_hi));
        }
    }
}

/// 16 rows (keys, row_stride apart) x Din of V -> V^T bfp16 tiles [Din / 8][2 key blocks][72 B]: a
/// tile is 8 dh x 8 keys, each dh one block of its 8 keys. Lane r = dh r of the tile, one step per key.
inline void _bfp16_rne_vt_tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride) {
    const __m256i exp_mask = _mm256_set1_epi32(0xFF);
    const __m256i mantissa_mask = _mm256_set1_epi32(0x7F);
    const __m256i implicit_one = _mm256_set1_epi32(0x80);
    const __m256i sign_bit = _mm256_set1_epi32(0x8000);
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i eight = _mm256_set1_epi32(8);
    const __m256i top = _mm256_set1_epi32(128);
    const __m256i zero = _mm256_setzero_si256();

    auto round_shift = [&](__m256i m8, __m256i d) {
        d = _mm256_min_epu32(d, eight);
        const __m256i shift = _mm256_add_epi32(d, one);
        const __m256i half_minus_one = _mm256_sub_epi32(_mm256_sllv_epi32(one, d), one);
        const __m256i odd = _mm256_and_si256(_mm256_srlv_epi32(m8, shift), one);
        return _mm256_srlv_epi32(_mm256_add_epi32(_mm256_add_epi32(m8, half_minus_one), odd), shift);
    };

    for (int kg = 0; kg < 2; kg++) {
        for (int j = 0; j < Din / 8; j++) {
            __m256i m8[8], exp[8];
            __mmask8 negative[8];
            __m256i max_exp = zero;
            for (int k = 0; k < 8; k++) {
                const __m128i v = _mm_loadu_si128((const __m128i*)(rows + (size_t)(kg * 8 + k) * row_stride + j * 8));
                const __m256i bits = _mm256_cvtepu16_epi32(v);
                exp[k] = _mm256_and_si256(_mm256_srli_epi32(bits, 7), exp_mask);
                const __mmask8 normal = _mm256_cmpneq_epi32_mask(exp[k], zero);
                negative[k] = _mm256_test_epi32_mask(bits, sign_bit);
                m8[k] = _mm256_maskz_mov_epi32(normal, _mm256_or_si256(_mm256_and_si256(bits, mantissa_mask), implicit_one));
                max_exp = _mm256_max_epu32(max_exp, exp[k]);
            }
            __m256i q[8];
            __mmask8 overflow = 0;
            for (int k = 0; k < 8; k++) {
                q[k] = round_shift(m8[k], _mm256_sub_epi32(max_exp, exp[k]));
                overflow |= _mm256_mask_cmpge_epu32_mask((__mmask8)~negative[k], q[k], top);
            }
            if (overflow) {
                max_exp = _mm256_mask_add_epi32(max_exp, overflow, max_exp, one);
                for (int k = 0; k < 8; k++) q[k] = round_shift(m8[k], _mm256_sub_epi32(max_exp, exp[k]));
            }

            alignas(32) uint32_t exps[8];
            _mm256_store_si256((__m256i*)exps, max_exp);
            uint8_t* tile = group_tiles + ((size_t)j * 2 + kg) * 72;
            for (int r = 0; r < 8; r++) {
                tile[r * 9] = (uint8_t)exps[r];
            }
            for (int k = 0; k < 8; k++) {
                const __m256i mantissa = _mm256_mask_sub_epi32(q[k], negative[k], zero, q[k]);
                alignas(16) uint8_t q8[16];
                _mm_store_si128((__m128i*)q8, _mm256_cvtepi32_epi8(mantissa));
                for (int r = 0; r < 8; r++) {
                    tile[r * 9 + 1 + k] = q8[r];
                }
            }
        }
    }
}

/// _bfp16_rne_tile_group from fp32 rows (the prefill q, scaled in fp32 before its one rounding):
/// 16 rows x Din -> [Din / 8][2 row blocks][72 B]. Same rule as the bf16 packer and as
/// FLM_Xclbin/Bonsai/prefill_attn/host/pack.hpp (rne): each value's 24-bit mantissa is shifted right
/// by 17 + (block exponent - its exponent), capped at 31, ties to even; a positive value that
/// reaches 128 moves its block to the next exponent. Subnormal inputs read as 0. Din % 16 == 0.
inline void _bfp16_rne_tile_group_f32(uint8_t* group_tiles, const float* rows, int Din, int row_stride) {
    const __m512i exp_mask = _mm512_set1_epi32(0xFF);
    const __m512i mant_mask = _mm512_set1_epi32(0x7FFFFF);
    const __m512i implicit_one = _mm512_set1_epi32(0x800000);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i base_shift = _mm512_set1_epi32(17);
    const __m512i max_shift = _mm512_set1_epi32(31);
    const __m512i top = _mm512_set1_epi32(128);
    const __m512i zero = _mm512_setzero_si512();
    auto block_max = [](__m512i v) {
        v = _mm512_max_epu32(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC));
        v = _mm512_max_epu32(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB));
        return _mm512_max_epu32(v, _mm512_shuffle_i32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1)));
    };
    auto round_shift = [&](__m512i mag, __m512i d) {
        const __m512i sh = _mm512_min_epu32(_mm512_add_epi32(d, base_shift), max_shift);
        const __m512i half_minus_one = _mm512_sub_epi32(_mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one)), one);
        const __m512i odd = _mm512_and_si512(_mm512_srlv_epi32(mag, sh), one);
        return _mm512_srlv_epi32(_mm512_add_epi32(_mm512_add_epi32(mag, half_minus_one), odd), sh);
    };
    for (int r = 0; r < 16; r++) {
        for (int kb = 0; kb < Din / 8; kb += 2) {
            const __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(rows + (size_t)r * row_stride + kb * 8));
            const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(bits, 23), exp_mask);
            const __mmask16 normal = _mm512_cmpneq_epi32_mask(exp, zero);
            const __mmask16 negative = _mm512_movepi32_mask(bits);
            const __m512i mag = _mm512_maskz_mov_epi32(normal, _mm512_or_si512(_mm512_and_si512(bits, mant_mask), implicit_one));
            __m512i max_exp = block_max(exp);
            const __m512i d = _mm512_sub_epi32(max_exp, exp);
            __m512i q = round_shift(mag, d);
            const __mmask16 overflow = _mm512_mask_cmpge_epu32_mask(~negative, q, top);
            if (overflow) {
                const __m512i bump = block_max(_mm512_maskz_mov_epi32(overflow, one));
                max_exp = _mm512_add_epi32(max_exp, bump);
                q = round_shift(mag, _mm512_add_epi32(d, bump));
            }
            const __m512i mantissa = _mm512_mask_sub_epi32(q, negative, zero, q);
            alignas(16) uint8_t q8[16];
            alignas(64) uint32_t e32[16];
            _mm_store_si128((__m128i*)q8, _mm512_cvtepi32_epi8(mantissa));
            _mm512_store_si512((void*)e32, max_exp);
            for (int b = 0; b < 2; b++) {
                uint8_t* blk = group_tiles + (size_t)(kb + b) * 144 + (r / 8) * 72 + (r % 8) * 9;
                blk[0] = (uint8_t)e32[8 * b];
                std::memcpy(blk + 1, q8 + 8 * b, 8);
            }
        }
    }
}

/// push host writes of bytes [off, off + len) of `b` to the device (ranged, fenced)
template <typename T>
inline void flush_bytes(buffer<T>& b, size_t off, size_t len) {
    if (len == 0) return;
    b.sync_range_to_device_exact(off, len);
}

/// make device writes to bytes [off, off + len) of `b` visible to the host (ranged, fenced)
template <typename T>
inline void invalidate_bytes(buffer<T>& b, size_t off, size_t len) {
    if (len == 0) return;
    b.sync_range_from_device_exact(off, len);
}

}  // namespace bonsai_bfp16

#endif  // __BONSAI_BFP16_HPP__
