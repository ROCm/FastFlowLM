// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_hct.hpp
/// \brief mHC down transposed (hcT): a pass's normed streams xn[T][HCD] as the Q8_0 weights of an sx round (N = T,
///        K = HCD) and a mixer's 256 down rows as its x, so y[256][T] = down . xn^T. The sx op computes 128 n per array
///        column and pass: mHC down's own N 256 keeps 2 of 8 columns busy, T tokens keep all of them.
/// \note The round: S 2 splits of nc 16 blocks of 256 columns, nb 8 units (16 tokens each) a group, G = its passes
///       groups a channel (a column takes 64 units a pass); channel c of 16 at c ch_bytes(T) holds [g][cb][b]. y: token
///       t's partial sums at columns t (split 0) and G 1024 + t (split 1) of each of the 256 rows.
#pragma once

#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "qwen4_moe_overlay.hpp"

namespace q4m::hct {

constexpr uint32_t S = 2, NC = 16, NB = 8;

/// \brief the round's groups per channel (= its passes)
inline uint32_t groups(int T) { return ((uint32_t)(T + 15) / 16 + 63) / 64; }
inline size_t ch_bytes(int T) { return (size_t)groups(T) * NC * NB * q4m_overlay::UNIT; }
/// \brief the weight buffer's bytes (16 channels)
inline size_t bytes(int T) { return 16 * ch_bytes(T); }
/// \brief y's pitch (bf16 elements); split 1's sums at y_pitch / 2
inline uint32_t y_pitch(int T) { return S * groups(T) * 1024; }

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
inline float bf2f(uint16_t v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
/// \brief v rounded to bf16 (f2bf's rounding), as fp32
inline __m512 round_bf16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u)));
}

/// \brief token t's columns col .. col + 31 (col a multiple of 32) = a, b (rounded to bf16 first) as one Q8_0 group
///        of the round at base (G = groups(T)): d = bf16(amax / 127), q = the values over d rounded to nearest even and
///        clamped to +-127 (the prefill's q8_from_bf16)
inline void put32(uint8_t* base, uint32_t G, uint32_t t, uint32_t col, __m512 a, __m512 b) {
    a = round_bf16(a);
    b = round_bf16(b);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    const uint16_t d = f2bf(amax / 127.0f);
    const float df = bf2f(d), id = df > 0 ? 1.0f / df : 0.0f;
    const __m512 iv = _mm512_set1_ps(id);
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127);
    const __m128i qa = _mm512_cvtepi32_epi8(_mm512_max_epi32(lo, _mm512_min_epi32(hi, _mm512_cvtps_epi32(_mm512_mul_ps(a, iv)))));
    const __m128i qb = _mm512_cvtepi32_epi8(_mm512_max_epi32(lo, _mm512_min_epi32(hi, _mm512_cvtps_epi32(_mm512_mul_ps(b, iv)))));
    const uint32_t u = t / 16, row = t % 16, kb = col / 256, gq = col % 256 / 32;
    const uint32_t ch = u / (G * NB), g = u / NB % G, bi = u % NB, s = kb / NC, cb = kb % NC;
    uint8_t* unit = base + (size_t)(s * (16 / S) + ch) * G * NC * NB * q4m_overlay::UNIT
                  + ((size_t)(g * NC + cb) * NB + bi) * q4m_overlay::UNIT;
    std::memcpy(unit + 2 * (16 * gq + row), &d, 2);
    // q [hp 2][kt 32][r 8][k 8]: row 8 hp + r, column 8 kt + k
    uint8_t* q = unit + 256 + 2048 * (row / 8) + 8 * (row % 8) + 64 * (4 * gq);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q), qa);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 64), _mm_unpackhi_epi64(qa, qa));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 128), qb);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 192), _mm_unpackhi_epi64(qb, qb));
}

/// \brief the unit of the round at base (G = groups(T)) holding tokens 16 u .. 16 u + 15, columns col .. col + 255
///        (col a multiple of 256)
inline uint8_t* unit_at(uint8_t* base, uint32_t G, uint32_t u, uint32_t col) {
    const uint32_t kb = col / 256;
    const uint32_t ch = u / (G * NB), g = u / NB % G, bi = u % NB, s = kb / NC, cb = kb % NC;
    return base + (size_t)(s * (16 / S) + ch) * G * NC * NB * q4m_overlay::UNIT + ((size_t)(g * NC + cb) * NB + bi) * q4m_overlay::UNIT;
}

/// \brief put32() into a unit of its own: row (token t % 16) of unit, Q8_0 group gq (columns 32 gq .. 32 gq + 31 of its
///        256); the same values
inline void put32_unit(uint8_t* unit, uint32_t row, uint32_t gq, __m512 a, __m512 b) {
    a = round_bf16(a);
    b = round_bf16(b);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(a), _mm512_abs_ps(b)));
    const uint16_t d = f2bf(amax / 127.0f);
    const float df = bf2f(d), id = df > 0 ? 1.0f / df : 0.0f;
    const __m512 iv = _mm512_set1_ps(id);
    const __m512i lo = _mm512_set1_epi32(-127), hi = _mm512_set1_epi32(127);
    const __m128i qa = _mm512_cvtepi32_epi8(_mm512_max_epi32(lo, _mm512_min_epi32(hi, _mm512_cvtps_epi32(_mm512_mul_ps(a, iv)))));
    const __m128i qb = _mm512_cvtepi32_epi8(_mm512_max_epi32(lo, _mm512_min_epi32(hi, _mm512_cvtps_epi32(_mm512_mul_ps(b, iv)))));
    std::memcpy(unit + 2 * (16 * gq + row), &d, 2);
    uint8_t* q = unit + 256 + 2048 * (row / 8) + 8 * (row % 8) + 64 * (4 * gq);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q), qa);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 64), _mm_unpackhi_epi64(qa, qa));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 128), qb);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(q + 192), _mm_unpackhi_epi64(qb, qb));
}

}  // namespace q4m::hct
