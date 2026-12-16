// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file q4m_vsimd.hpp
/// \brief AVX-512 helpers of the d1-omni-600M engine, 16 lanes: bf16 rounding, bfp16 encoding, exp and the two GELUs.
#pragma once
#include <immintrin.h>
#include <omp.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__GNUC__)
#define Q4MV_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define Q4MV_FORCEINLINE __attribute__((always_inline)) inline
#else
#define Q4MV_UNLIKELY(x) (x)
#define Q4MV_FORCEINLINE __forceinline
#endif

namespace q4m_vsimd {

/// round to bf16 (nearest even), kept as fp32
inline __m512 round_bf16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u)));
}

/// 16 bf16 bit patterns -> fp32
inline __m512 load_bf16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/// two bfp16 blocks (9 B: the largest exponent field, then 8 signed mantissas) from 16 floats rounded to bf16 first, one
/// block per 8 lanes: the same integer steps as q4m_vgemm_seq::encode_block, the core's own conversion under conv_even.
/// rest (optional): (bf16(a) - its bfp16 value) * rest_scale
inline void encode2(uint8_t* o0, uint8_t* o1, __m512 a, float* rest = nullptr, float rest_scale = 1.f) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(a);
    u = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), one))), 16);
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    // max exponent of each 8 lanes: three butterfly steps (swap 1, 2, 4 apart)
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)), _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128((__m128i*)qb, _mm512_cvtepi32_epi8(q));
    _mm_store_si128((__m128i*)eb, _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
    if (rest) {   // block value = q * 2^(mx - 133); blocks under 2^-120 decode to 0 (their rest is then the whole value)
        const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(mx, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
        const __m512 val = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale);
        const __m512 a_bf = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
        _mm512_storeu_ps(rest, _mm512_mul_ps(_mm512_sub_ps(a_bf, val), _mm512_set1_ps(rest_scale)));
    }
}

/// encode2's two blocks for lanes 0..7 and 8..15 written 9 B apart (o[0..18): e0 q0..q7 e1 q8..q15), as rows i and i + 1 of
/// one k tile sit in the packed x. q = RNE(bf16(a) * 2^(133 - mx)) in fp32 is encode2's integer rounding whenever mx >= 8 or
/// the block is all 0; the rare blocks of max exponent 1..7 take encode2 itself. REST: returns encode2's rest
template <bool REST>
inline __m512 encode_pair(uint8_t* o, __m512 a, float rest_scale = 1.f) {
    __m512i u = _mm512_castps_si512(a);
    u = _mm512_and_si512(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)))),
                         _mm512_set1_epi32((int)0xFFFF0000u));
    const __m512 a_bf = _mm512_castsi512_ps(u);
    const __m512i ex = _mm512_srli_epi32(_mm512_slli_epi32(u, 1), 24);
    __m512i mx = _mm512_max_epi32(ex, _mm512_shuffle_epi32(ex, _MM_PERM_CDAB));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_i32x4(mx, mx, 0xB1));
    if (Q4MV_UNLIKELY(_mm512_mask_cmplt_epi32_mask(_mm512_test_epi32_mask(mx, mx), mx, _mm512_set1_epi32(8)) != 0)) {
        alignas(64) float rest[16];
        encode2(o, o + 9, a, REST ? rest : nullptr, rest_scale);
        return REST ? _mm512_load_ps(rest) : _mm512_setzero_ps();
    }
    const __m512 p2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_min_epi32(_mm512_sub_epi32(_mm512_set1_epi32(127 + 133), mx), _mm512_set1_epi32(254)), 23));
    const __m512i q = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a_bf, p2)), _mm512_set1_epi32(127));
    // bytes [mx, q0..q7, mx, q8..q13] in one 16 B store, then q14, q15
    const __m512i w = _mm512_mask_mov_epi32(_mm512_permutexvar_epi32(_mm512_set_epi32(13, 12, 11, 10, 9, 8, 0, 7, 6, 5, 4, 3, 2, 1, 0, 0), q), 0x0201, mx);
    _mm_storeu_si128((__m128i*)o, _mm512_cvtepi32_epi8(w));
    _mm_mask_storeu_epi8(o + 2, 0xC000, _mm512_cvtepi32_epi8(q));
    if constexpr (REST) {
        const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(mx, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
        return _mm512_mul_ps(_mm512_sub_ps(a_bf, _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale)), _mm512_set1_ps(rest_scale));
    }
    return _mm512_setzero_ps();
}

/// encode2 (no rest) for 16 values that are bf16 already, with encode_pair's fp32 rounding (its encode2 fallback alike)
inline void encode2_bf16(uint8_t* o0, uint8_t* o1, __m512 a) {
    const __m512i u = _mm512_castps_si512(a);
    const __m512i ex = _mm512_srli_epi32(_mm512_slli_epi32(u, 1), 24);
    __m512i mx = _mm512_max_epi32(ex, _mm512_shuffle_epi32(ex, _MM_PERM_CDAB));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_epi32(mx, _MM_PERM_BADC));
    mx = _mm512_max_epi32(mx, _mm512_shuffle_i32x4(mx, mx, 0xB1));
    if (Q4MV_UNLIKELY(_mm512_mask_cmplt_epi32_mask(_mm512_test_epi32_mask(mx, mx), mx, _mm512_set1_epi32(8)) != 0)) {
        encode2(o0, o1, a);
        return;
    }
    const __m512 p2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_min_epi32(_mm512_sub_epi32(_mm512_set1_epi32(127 + 133), mx), _mm512_set1_epi32(254)), 23));
    const __m512i q = _mm512_min_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a, p2)), _mm512_set1_epi32(127));
    // [mx0, q0..q7] and [mx1, q8..q15]
    const __m128i qb = _mm512_cvtepi32_epi8(q), mb = _mm512_cvtepi32_epi8(mx);
    _mm_mask_storeu_epi8(o0, 0x1FF, _mm_mask_blend_epi8(1, _mm_bslli_si128(qb, 1), mb));
    _mm_mask_storeu_epi8(o1, 0x1FF, _mm_mask_blend_epi8(1, _mm_bsrli_si128(qb, 7), _mm_bsrli_si128(mb, 8)));
}

/// two bfp16 blocks -> their 16 values (lanes 0..7 from b0, 8..15 from b1): q 2^(e - 133), 0 for e < 7 (as encode2's rest)
inline __m512 decode2(const uint8_t* b0, const uint8_t* b1) {
    const __m128i q = _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i*)(b0 + 1)), _mm_loadl_epi64((const __m128i*)(b1 + 1)));
    const __m512i e = _mm512_mask_set1_epi32(_mm512_set1_epi32(b0[0]), 0xFF00, b1[0]);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), scale);
}

/// r[i] lane j -> r[j] lane i (16 x 16 fp32)
inline void transpose16(__m512* r) {
    auto pd = [](__m512 x) { return _mm512_castps_pd(x); };
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        r[i] = _mm512_castpd_ps(_mm512_unpacklo_pd(pd(t[i]), pd(t[i + 2])));
        r[i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(pd(t[i]), pd(t[i + 2])));
        r[i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(pd(t[i + 1]), pd(t[i + 3])));
        r[i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(pd(t[i + 1]), pd(t[i + 3])));
    }
    for (int i = 0; i < 16; i += 8)
        for (int j = 0; j < 4; j++) {
            t[i + j] = _mm512_shuffle_f32x4(r[i + j], r[i + j + 4], 0x88);
            t[i + j + 4] = _mm512_shuffle_f32x4(r[i + j], r[i + j + 4], 0xDD);
        }
    for (int j = 0; j < 8; j++) {
        r[j] = _mm512_shuffle_f32x4(t[j], t[j + 8], 0x88);
        r[j + 8] = _mm512_shuffle_f32x4(t[j], t[j + 8], 0xDD);
    }
}

/// rows i and i + 1, k [k, k + 8) as one vector
inline __m512 load_pair(const float* r0, const float* r1) {
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_loadu_ps(r0)), _mm256_loadu_ps(r1), 1);
}

/// e^x for x in [-87, 88] (clamped outside), within 2 ulp of std::exp: Cody-Waite reduction, then a degree-7 polynomial
inline __m512 exp(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)), _mm512_set1_ps(88.f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(1.9875691500e-4f), _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    return _mm512_scalef_ps(p, n);
}

/// 0.5 x (1 + erf(x / sqrt 2)); erf from a rational approximation (fp32 accuracy, its argument clamped to [-4, 4]). Rounded to
/// bf16 it equals the std::erf form but for a few inputs below -3.9, where the result is under 3e-4 and off by one bf16 step.
inline __m512 gelu_erf(__m512 x) {
    const __m512 z = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.70710678118654752440f)), _mm512_set1_ps(4.f)),
                                   _mm512_set1_ps(-4.f));
    const __m512 z2 = _mm512_mul_ps(z, z);
    __m512 p = _mm512_fmadd_ps(z2, _mm512_set1_ps(-2.72614225801306e-10f), _mm512_set1_ps(2.77068142495902e-08f));
    p = _mm512_fmadd_ps(z2, p, _mm512_set1_ps(-2.10102402082508e-06f));
    p = _mm512_fmadd_ps(z2, p, _mm512_set1_ps(-5.69250639462346e-05f));
    p = _mm512_fmadd_ps(z2, p, _mm512_set1_ps(-7.34990630326855e-04f));
    p = _mm512_fmadd_ps(z2, p, _mm512_set1_ps(-2.95459980854025e-03f));
    p = _mm512_fmadd_ps(z2, p, _mm512_set1_ps(-1.60960333262415e-02f));
    p = _mm512_mul_ps(z, p);
    __m512 q = _mm512_fmadd_ps(z2, _mm512_set1_ps(-1.45660718464996e-05f), _mm512_set1_ps(-2.13374055278905e-04f));
    q = _mm512_fmadd_ps(z2, q, _mm512_set1_ps(-1.68282697438203e-03f));
    q = _mm512_fmadd_ps(z2, q, _mm512_set1_ps(-7.37332916720468e-03f));
    q = _mm512_fmadd_ps(z2, q, _mm512_set1_ps(-1.42647390514189e-02f));
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), _mm512_add_ps(_mm512_set1_ps(1.f), _mm512_div_ps(p, q)));
}

/// 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), as x - x / (1 + e^(2z)) (e^(2z) clamped: no inf / inf)
inline __m512 gelu_tanh(__m512 x) {
    const __m512 z = _mm512_mul_ps(_mm512_set1_ps(0.79788456080286536f),
                                   _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(0.044715f), x), _mm512_mul_ps(x, x), x));
    return _mm512_sub_ps(x, _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.f), exp(_mm512_add_ps(z, z)))));
}

/// x sigmoid(x) = x / (1 + e^-x)
inline __m512 silu(__m512 x) {
    return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.f), exp(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

/// 16 fp32 -> 16 bf16 bit patterns (nearest even)
inline void store_bf16(uint16_t* p, __m512 v) {
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(round_bf16(v)), 16)));
}

/// bytes (a multiple of 64) to a device buffer: streamed past the caches when dst is 64-byte aligned, so no line of dst is
/// read first nor left dirty for the buffer's sync; the caller fences (_mm_sfence) before the buffer is handed on
inline void stream_copy(void* dst, const void* src, size_t bytes) {
    if ((reinterpret_cast<uintptr_t>(dst) & 63) || (bytes & 63)) {
        std::memcpy(dst, src, bytes);
        return;
    }
    for (size_t i = 0; i < bytes; i += 64)
        _mm512_stream_si512((__m512i*)((uint8_t*)dst + i), _mm512_loadu_si512((const uint8_t*)src + i));
}

/// horizontal sum
inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }

/// a thread's own count for threads() (0: none): the trunk's lanes each take part of the CPUs
inline thread_local int lane_threads = 0;

/// host threads: half of the logical CPUs (all of them below 8); the SMT sibling only adds contention to these
/// AVX-512 loops. Q4MV_THREADS overrides.
inline int threads() {
    if (lane_threads) return lane_threads;
    static const int n = [] {
        if (const char* e = std::getenv("Q4MV_THREADS")) { const int v = std::atoi(e); if (v > 0) return v; }
        const int procs = omp_get_num_procs();
        return procs >= 8 ? procs / 2 : procs;
    }();
    return n;
}

}  // namespace q4m_vsimd
