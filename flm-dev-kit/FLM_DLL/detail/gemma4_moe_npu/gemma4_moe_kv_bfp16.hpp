// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_kv_bfp16.hpp
/// \brief K and V as the prefill overlay's attention ops read them: bfp16 tiles of 16 keys, packed on
///        the host in the order the cores consume them, so the shim, memtile and core DMAs move them
///        unchanged (the overlay's host/kv_bfp16.hpp, kernel/attn/attn_kernel.h)
/// \note bfp16 block: one shared exponent byte e and 8 int8 mantissas q, value q x 2^(e - 133).
///       An 8 x 8 tile is 8 blocks (one per row), 72 bytes.
///       K tile (16 keys x dh): tiles [d8][k8 0, 1], a block = one key's 8 dims.
///       V tile (16 keys x dh): V^T tiles [d8 pair][k8 0, 1][d8 of the pair], a block = one dim's 8 keys.
///       Buffer: K tiles head-major, [kv_heads][kv_rows / 16] tiles; V the same from v_base.
#pragma once
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include "gemma4_moe_prefill_ops.hpp"

namespace gemma4_moe_kv_bfp16 {

/// \brief bf16 units per key row of a K or V tile (dh x 9 / 8 bytes)
inline constexpr uint32_t row_units(uint32_t dh) { return dh * 9 / 16; }
/// \brief bytes of `rows` keys of one head's K (or V)
inline constexpr size_t bytes(size_t rows, uint32_t dh) { return rows * dh / 8 * 9; }

/// \brief 16 floats -> two bfp16 blocks (p[0 .. 7] -> b0, p[8 .. 15] -> b1). Rounds to nearest even,
///        saturating; a block whose largest exponent is below 6 is zero.
inline void pack2(const float* p, uint8_t* b0, uint8_t* b1) {
    const __m512i xor1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i xor2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i xor4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    const __m512 v = _mm512_loadu_ps(p);
    const __m512i exp = _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v), 23), _mm512_set1_epi32(0xFF));
    __m512i e = _mm512_max_epu32(exp, _mm512_permutexvar_epi32(xor1, exp));
    e = _mm512_max_epu32(e, _mm512_permutexvar_epi32(xor2, e));
    e = _mm512_max_epu32(e, _mm512_permutexvar_epi32(xor4, e));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, _mm512_set1_epi32(6));
    // 2^(133 - e) has the biased exponent 260 - e
    const __m512 scale =
        _mm512_maskz_mov_ps(live, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), e), 23)));
    const __m512i qi = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v, scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i q8 = _mm512_cvtsepi32_epi8(qi);
    const __m512i eo = _mm512_maskz_mov_epi32(live, e);
    b0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(eo));
    b1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(eo, 2));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(b0 + 1), q8);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(b1 + 1), _mm_srli_si128(q8, 8));
}

/// \brief the K and V tiles of 16 keys of one head: rows r < valid from k / v (row pitch ld bf16),
///        the rest zero; dh a multiple of 16, at most 512
inline void pack_tile(uint8_t* kt, uint8_t* vt, const bf16* k, const bf16* v, size_t ld, int dh, int valid) {
    alignas(64) float t[512 * 16];   // V^T: [dim][key]
    alignas(64) float row[512];
    const __m512i col = _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
                                           _mm512_set1_epi32(16));
    for (int r = 0; r < 16; r++) {
        const bool live = r < valid;
        for (int d = 0; d < dh; d += 16) {
            _mm512_store_ps(row + d, live ? load_bfloat16_to_m512(k + r * ld + d) : _mm512_setzero_ps());
            const __m512 x = live ? load_bfloat16_to_m512(v + r * ld + d) : _mm512_setzero_ps();
            _mm512_i32scatter_ps(t + (size_t)d * 16 + r, col, x, 4);
        }
        // key r, dims 16 j .. 16 j + 15: blocks (2 j, r) and (2 j + 1, r), 144 bytes apart
        for (int j = 0; j < dh / 16; j++) {
            uint8_t* b = kt + (size_t)(4 * j + r / 8) * 72 + (r % 8) * 9;
            pack2(row + j * 16, b, b + 144);
        }
    }
    // dim c, keys 0 .. 15: blocks (c, keys 0-7) and (c, keys 8-15), 144 bytes apart
    for (int c = 0; c < dh; c++) {
        const int j = c / 8;
        uint8_t* b = vt + (size_t)(j / 2 * 4 + j % 2) * 72 + (c % 8) * 9;
        pack2(t + (size_t)c * 16, b, b + 144);
    }
}

/// \brief rows [row_begin, rows) (multiples of 16) of kv_heads heads into the buffer, on the prefill pool
/// \param dst     K tiles, head-major, kv_rows key rows per head; V tiles from dst + v_bytes
/// \param k, v    [row][kv_heads * dh] bf16, row pitch ld; rows >= valid are packed as zero
inline void pack(uint8_t* dst, size_t v_bytes, uint32_t kv_rows, const bf16* k, const bf16* v, size_t ld,
                 int kv_heads, int dh, int row_begin, int rows, int valid) {
    const int t0 = row_begin / 16, tiles = rows / 16 - t0;
    if (tiles <= 0) return;
    gemma4_moe_cpu::prefill_pool().run((int64_t)tiles * kv_heads, [&](int64_t i0, int64_t i1, int) {
        for (int64_t i = i0; i < i1; i++) {
            const int h = (int)(i / tiles), t = t0 + (int)(i % tiles);
            uint8_t* kt = dst + bytes((size_t)h * kv_rows + (size_t)t * 16, dh);
            const size_t src = (size_t)t * 16 * ld + (size_t)h * dh;
            pack_tile(kt, kt + v_bytes, k + src, v + src, ld, dh, valid - t * 16);
        }
    });
}

}  // namespace gemma4_moe_kv_bfp16
