// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// x of the prefill overlay's dqx op (FLM_Xclbin/Qwen4/prefill_overlay/host/xbfp.hpp): bf16 rows converted on the host
// into the bfp16 A tiles the cores multiply (bfp16ebs8: a block is one row's 8 consecutive k, 1 shared exponent byte +
// 8 int8 mantissas), bit for bit the conversion the dq op's cores do (round to nearest even): denormals flush to zero;
// the exponent byte is the block's largest biased exponent e; mantissa q = RNE(v 2^(133 - e)); if any q rounds up to
// +128 the exponent is e + 1 instead (then |q| <= 127, -128 allowed).
//
// Layout of a job's x: [Din / 512 k tiles][NB 16-row blocks][64 k8][16 rows][9 B]: a 16-row block of a k tile is
// 9216 B, 4 chunks of 2304 B (128 k) that a core takes as they are.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace q4m_xbfp {

constexpr uint32_t XB_ROW8 = 9;                    //!< bytes of one row's 8 k
constexpr uint32_t XB_K8 = 16 * XB_ROW8;           //!< 16 rows at one k8
constexpr uint32_t XB_BLOCK = 64 * XB_K8;          //!< 16 rows x 512 k: 9216 B

inline size_t bytes(uint32_t Din, uint32_t NB) { return (size_t)(Din / 512) * NB * XB_BLOCK; }

/// @brief byte offset of row t, column col (a multiple of 8) in a layout of NB 16-row blocks
inline size_t off(uint32_t NB, uint32_t t, uint32_t col) {
    return (((size_t)(col >> 9) * NB + (t >> 4)) * 64 + ((col & 511) >> 3)) * XB_K8 + (t & 15) * XB_ROW8;
}

/// @brief one row's 8 bf16 (bits) -> 9 bytes (the reference conversion)
inline void block8(const uint16_t* x, uint8_t* o) {
    uint32_t mx = 0;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = (x[i] >> 7) & 0xFF;
        if (e > mx) mx = e;
    }
    // |v| 2^(133 - mx) = (128 + m) 2^(e - mx - 1): a right shift by d = mx - e + 1 >= 1, rounded to nearest even
    auto mag = [&](int i, uint32_t m) -> uint32_t {
        const uint32_t e = (x[i] >> 7) & 0xFF;
        if (e == 0) return 0;
        const uint32_t a = 128 | (x[i] & 0x7F), d = m - e + 1;
        if (d > 9) return 0;
        const uint32_t q = a >> d, rem = a & ((1u << d) - 1), half = 1u << (d - 1);
        return q + (rem > half || (rem == half && (q & 1)));
    };
    uint32_t q[8];
    bool over = false;
    for (int i = 0; i < 8; i++) {
        q[i] = mag(i, mx);
        over |= q[i] == 128 && !(x[i] & 0x8000);
    }
    if (over) {
        mx++;
        for (int i = 0; i < 8; i++) q[i] = mag(i, mx);
    }
    o[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) o[1 + i] = (uint8_t)((x[i] & 0x8000) ? (0u - q[i]) : q[i]);
}

/// @brief the magnitudes of block8() for 16 lanes (bf16 bits in the low 16 bits of each 32-bit lane), every lane
///        against its 8-lane block's exponent mx
inline __m512i mag16(__m512i e, __m512i a, __m512i mx) {
    const __m512i one = _mm512_set1_epi32(1);
    // d = mx - e + 1, at most 10 (a < 256: a >> 10 = 0 and rem < half, as block8's d > 9)
    const __m512i d = _mm512_min_epu32(_mm512_add_epi32(_mm512_sub_epi32(mx, e), one), _mm512_set1_epi32(10));
    const __m512i q = _mm512_srlv_epi32(a, d);
    const __m512i rem = _mm512_and_si512(a, _mm512_sub_epi32(_mm512_sllv_epi32(one, d), one));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(d, one));
    const __mmask16 up = _mm512_cmpgt_epu32_mask(rem, half)
                         | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    return _mm512_mask_add_epi32(q, up, q, one);
}

/// @brief 16 consecutive bf16 of one row (bits in the low 16 bits of each 32-bit lane) -> two blocks at d0 and d1
inline void put16(__m512i b, uint8_t* d0, uint8_t* d1) {
    const __m512i e = _mm512_and_si512(_mm512_srli_epi32(b, 7), _mm512_set1_epi32(0xFF));
    __m512i mx = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    mx = _mm512_max_epu32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epu32(mx, _mm512_shuffle_i32x4(mx, mx, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_test_epi32_mask(e, e);
    const __m512i a = _mm512_maskz_or_epi32(live, _mm512_set1_epi32(0x80), _mm512_and_si512(b, _mm512_set1_epi32(0x7F)));
    const __mmask16 neg = _mm512_test_epi32_mask(b, _mm512_set1_epi32(0x8000));
    __m512i q = mag16(e, a, mx);
    const __mmask16 over = _mm512_mask_cmpeq_epi32_mask((__mmask16)~neg, q, _mm512_set1_epi32(128));
    if (over) {
        const __mmask16 blocks = (__mmask16)((over & 0xFF ? 0xFF : 0) | (over & 0xFF00 ? 0xFF00 : 0));
        mx = _mm512_mask_add_epi32(mx, blocks, mx, _mm512_set1_epi32(1));
        q = mag16(e, a, mx);
    }
    q = _mm512_mask_sub_epi32(q, neg, _mm512_setzero_si512(), q);
    alignas(16) uint8_t m[16];
    _mm_store_si128((__m128i*)m, _mm512_cvtepi32_epi8(q));
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(mx));
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(mx, 2));
    std::memcpy(d0 + 1, m, 8);
    std::memcpy(d1 + 1, m + 8, 8);
}

/// @brief 16 fp32 -> bf16 (round to nearest even, as f2bf) -> two blocks
inline void put16_f32(__m512 v, uint8_t* d0, uint8_t* d1) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    put16(_mm512_srli_epi32(u, 16), d0, d1);
}

/// @brief 16 bf16 -> two blocks
inline void put16_bf16(const uint16_t* p, uint8_t* d0, uint8_t* d1) {
    put16(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), d0, d1);
}

/// @brief zeros as row t of every k tile
inline void zero_row(uint8_t* base, uint32_t NB, uint32_t t, uint32_t Din) {
    for (uint32_t col = 0; col < Din; col += 8) std::memset(base + off(NB, t, col), 0, XB_ROW8);
}

}  // namespace q4m_xbfp
