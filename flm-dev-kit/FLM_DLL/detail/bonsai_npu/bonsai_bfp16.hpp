// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_bfp16.hpp
/// \brief bfp16 copy of the finished 16-key K/V chunks that decode attention reads, and the
///        ranged BO syncs it needs. Copied from detail/hunyuan_npu/hunyuan_bfp16.hpp (same
///        packers, own namespace; the prefill x packer is left out).
#ifndef __BONSAI_BFP16_HPP__
#define __BONSAI_BFP16_HPP__
#include <immintrin.h>
#include <cassert>
#include <cstdint>
#include "buffer.hpp"
#include "typedef.hpp"

namespace bonsai_bfp16 {

/// bytes of one 16-key chunk of one head (128 dh): 16 d-blocks x 2 key blocks x 72 B
constexpr size_t HEAD_CHUNK_BYTES = 2304;
constexpr int CHUNK_KEYS = 16;

// The packers below are copied verbatim from FLM_DLL/detail/qwen3_5vl_flash/cpu_functions.hpp
// (their rounding is the AIE2P bf16 -> bfp16 truncation; checked bit-identical against the
// emulated mmul for Hy-MT2's decode attention, decoding/README.md).
inline void _bfp16_tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride = 0){
    const size_t stride = row_stride > 0 ? row_stride : Din;
    const __m512i xor1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i xor2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i xor4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    const __m512i exp_mask = _mm512_set1_epi32(0xFF);
    const __m512i mantissa_mask = _mm512_set1_epi32(0x7FFFFF);
    const __m512i implicit_one = _mm512_set1_epi32(0x800000);
    const __m512i zero = _mm512_setzero_si512();

    for (int kb = 0; kb < Din / 8; kb += 2) {
        uint8_t* tile_pair = group_tiles + (size_t)kb * 144;
        for (int r = 0; r < 16; r++) {
            __m512i bits = _mm512_castps_si512(bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(rows + r * stride + kb * 8))));
            __m512i exp = _mm512_and_si512(_mm512_srli_epi32(bits, 23), exp_mask);
            __m512i max_exp = _mm512_max_epu32(exp, _mm512_permutexvar_epi32(xor1, exp));
            max_exp = _mm512_max_epu32(max_exp, _mm512_permutexvar_epi32(xor2, max_exp));
            max_exp = _mm512_max_epu32(max_exp, _mm512_permutexvar_epi32(xor4, max_exp));

            __m512i magnitude = _mm512_and_si512(bits, mantissa_mask);
            __mmask16 normal = _mm512_cmpneq_epi32_mask(exp, zero);
            magnitude = _mm512_mask_or_epi32(magnitude, normal, magnitude, implicit_one);
            __mmask16 negative = _mm512_cmplt_epi32_mask(bits, zero);
            __m512i mantissa = _mm512_mask_sub_epi32(magnitude, negative, zero, magnitude);
            __m512i shift = _mm512_min_epi32(_mm512_add_epi32(_mm512_sub_epi32(max_exp, exp), _mm512_set1_epi32(17)), _mm512_set1_epi32(31));
            __m128i q8 = _mm512_cvtepi32_epi8(_mm512_srav_epi32(mantissa, shift));

            uint8_t* block_0 = tile_pair + (r / 8) * 72 + (r % 8) * 9;
            uint8_t* block_1 = block_0 + 144;
            block_0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(max_exp));
            block_1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(max_exp, 2));
            _mm_storel_epi64((__m128i*)(block_0 + 1), q8);
            _mm_storel_epi64((__m128i*)(block_1 + 1), _mm_srli_si128(q8, 8));
        }
    }
}

// 16 rows (keys, row_stride apart) x Din of V -> V^T bfp16 tiles [Din / 8][2 key blocks][72 B] for the 2B attention
// kernel: a tile is 8 dh x 8 keys, each dh one block of its 8 keys (same rounding as _bfp16_tile_group).
inline void _bfp16_vt_tile_group(uint8_t* group_tiles, const bf16* rows, int Din, int row_stride){
    const __m256i exp_mask = _mm256_set1_epi32(0xFF);
    const __m256i mantissa_mask = _mm256_set1_epi32(0x7FFFFF);
    const __m256i implicit_one = _mm256_set1_epi32(0x800000);
    const __m256i zero = _mm256_setzero_si256();

    for (int kg = 0; kg < 2; kg++) {
        for (int j = 0; j < Din / 8; j++) {
            __m256i bits[8];
            __m256i max_exp = zero;
            for (int k = 0; k < 8; k++) {
                const __m128i v = _mm_loadu_si128((const __m128i*)(rows + (size_t)(kg * 8 + k) * row_stride + j * 8));
                bits[k] = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16);
                max_exp = _mm256_max_epu32(max_exp, _mm256_and_si256(_mm256_srli_epi32(bits[k], 23), exp_mask));
            }
            alignas(32) uint32_t exps[8];
            _mm256_store_si256((__m256i*)exps, max_exp);
            uint8_t* tile = group_tiles + ((size_t)j * 2 + kg) * 72;
            for (int r = 0; r < 8; r++) {
                tile[r * 9] = (uint8_t)exps[r];
            }
            for (int k = 0; k < 8; k++) {
                __m256i exp = _mm256_and_si256(_mm256_srli_epi32(bits[k], 23), exp_mask);
                __m256i magnitude = _mm256_and_si256(bits[k], mantissa_mask);
                magnitude = _mm256_mask_or_epi32(magnitude, _mm256_cmpneq_epi32_mask(exp, zero), magnitude, implicit_one);
                __m256i mantissa = _mm256_mask_sub_epi32(magnitude, _mm256_cmplt_epi32_mask(bits[k], zero), zero, magnitude);
                __m256i shift = _mm256_min_epi32(_mm256_add_epi32(_mm256_sub_epi32(max_exp, exp), _mm256_set1_epi32(17)), _mm256_set1_epi32(31));
                alignas(16) uint8_t q8[16];
                _mm_store_si128((__m128i*)q8, _mm256_cvtepi32_epi8(_mm256_srav_epi32(mantissa, shift)));
                // key k of every dh row r: the 8 x 8 transpose done with plain stores (no AVX-512 VBMI needed)
                for (int r = 0; r < 8; r++) {
                    tile[r * 9 + 1 + k] = q8[r];
                }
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
