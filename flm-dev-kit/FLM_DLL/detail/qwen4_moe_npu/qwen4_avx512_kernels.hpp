// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_avx512_kernels.hpp
/// \brief AVX-512 / AVX512-BF16 host hot-path kernels for Qwen4-35B-A3B on Zen 5:
///        1. Hardware _mm512_dpbf16_ps BF16 GEMV & GEMM (4-row / 4x4-tile unrolled + OpenMP)
///        2. Fused zero-alloc Hyper-Connection gated_residual_mix & gated_residual_inject
///        3. Fused on-the-fly AVX-512 Q4_K (4736 B/blk) & Q8_0 (8704 B/blk) GEMV & GEMM
///        4. Vectorized (1 + w) grouped RMSNorm & Gated Sigmoid/SiLU RMSNorm
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qwen4_avx512 {

// ---------------------------------------------------------------------------
// Packed quantization block constants (exact match to qwen4_cpu / FLM Q4NX)
// ---------------------------------------------------------------------------

static constexpr int Q4NX_ROW_BLK = 32;
static constexpr int Q4NX_COL_BLK = 256;
static constexpr int Q4NX_GRP_SIZE = 32;
static constexpr size_t Q4K_BLK_BYTES = 4736;
static constexpr size_t Q80_BLK_BYTES = 8704;
static constexpr size_t Q40_BLK_BYTES = 4608;
static constexpr size_t Q41_BLK_BYTES = 5120;

/// Optimal thread count for 1-token memory-bound Hyper-Connection GEMV.
/// Respects explicit OMP_NUM_THREADS; otherwise caps to physical cores (max 8) to avoid SMT barrier stalls.
inline int hc_decode_threads() {
#ifdef _OPENMP
    static const int cached = []() {
        if (const char* env = std::getenv("OMP_NUM_THREADS"); env && env[0] != '\0') {
            return omp_get_max_threads();
        }
        const int max_t = omp_get_max_threads();
        return std::max(1, std::min(8, max_t / 2));
    }();
    return cached;
#else
    return 1;
#endif
}

// ---------------------------------------------------------------------------
// Scalar conversion & activation helpers
// ---------------------------------------------------------------------------

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

// ---------------------------------------------------------------------------
// AVX-512 SIMD primitives
// ---------------------------------------------------------------------------

namespace detail {

#if defined(__AVX512F__)

static inline __m512 load_bf16x16_to_f32(const uint16_t* ptr) {
    __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
    return _mm512_castsi512_ps(v32);
}

static inline __m256i f32x16_to_bf16_rne(__m512 v) {
#if defined(__AVX512BF16__)
    __m256bh bh = _mm512_cvtneps_pbh(v);
    __m256i out;
    std::memcpy(&out, &bh, sizeof(out));
    return out;
#else
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
    __m512i rounded = _mm512_add_epi32(u, bias);
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
#endif
}

static inline void store_f32x16_as_bf16(uint16_t* dst, __m512 v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), f32x16_to_bf16_rne(v));
}

#if defined(__AVX512BF16__)
static inline __m512bh load_m512bh(const uint16_t* ptr) {
    __m512bh v;
    std::memcpy(&v, ptr, 64);
    return v;
}

static inline void store_f32x32_as_bf16(uint16_t* dst, __m512 lo, __m512 hi) {
    __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
    std::memcpy(dst, &bh, 64);
}
#endif

#if defined(__AVX512BF16__) && defined(__AVX512BW__)
static inline __m512bh maskz_load_m512bh(__mmask32 mask, const uint16_t* ptr) {
    __m512i raw = _mm512_maskz_loadu_epi16(mask, ptr);
    __m512bh v;
    std::memcpy(&v, &raw, 64);
    return v;
}
#endif

/// High-accuracy fast AVX-512 expf approximation (< 1e-6 relative error across [-87, 87]).
/// Uses Cody-Waite range reduction + degree-6 Taylor polynomial on [-ln2/2, ln2/2].
static inline __m512 exp_ps_fast(__m512 x) {
    const __m512 max_x = _mm512_set1_ps(87.336544f);
    const __m512 min_x = _mm512_set1_ps(-87.336544f);
    x = _mm512_min_ps(_mm512_max_ps(x, min_x), max_x);

    const __m512 inv_ln2 = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi  = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo  = _mm512_set1_ps(1.428606765330187045e-6f);

    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, inv_ln2),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512i n_i32 = _mm512_cvtps_epi32(fx);

    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);

    const __m512 c6  = _mm512_set1_ps(1.0f / 720.0f);
    const __m512 c5  = _mm512_set1_ps(1.0f / 120.0f);
    const __m512 c4  = _mm512_set1_ps(1.0f / 24.0f);
    const __m512 c3  = _mm512_set1_ps(1.0f / 6.0f);
    const __m512 c2  = _mm512_set1_ps(0.5f);
    const __m512 one = _mm512_set1_ps(1.0f);

    __m512 p = _mm512_fmadd_ps(c6, r, c5);
    p = _mm512_fmadd_ps(p, r, c4);
    p = _mm512_fmadd_ps(p, r, c3);
    p = _mm512_fmadd_ps(p, r, c2);
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);

    __m512i pow2n_bits = _mm512_slli_epi32(_mm512_add_epi32(n_i32, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n_bits));
}

static inline __m512 sigmoid_ps_fast(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_fast(neg_x)));
}

static inline __m512 silu_ps_fast(__m512 x) {
    return _mm512_mul_ps(x, sigmoid_ps_fast(x));
}

/// Simultaneously reduces 4 __m512 accumulators to 4 scalar floats packed in a __m128.
static inline __m128 hsum4_ps(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
    __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
    __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
    __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
    __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));

    __m128 b0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
    __m128 b2 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
    __m128 b3 = _mm_add_ps(_mm256_castps256_ps128(a3), _mm256_extractf128_ps(a3, 1));

    _MM_TRANSPOSE4_PS(b0, b1, b2, b3);
    return _mm_add_ps(_mm_add_ps(b0, b1), _mm_add_ps(b2, b3));
}

/// 4-row BF16 dot product using hardware _mm512_dpbf16_ps (or AVX-512F fallback).
/// Computes 4 dot products of x_bf16[0..in_dim) with w_base[0..3, 0..in_dim) into a __m128.
static inline __m128 bf16_dot4_vec(
    const uint16_t* x_bf16,
    const uint16_t* w0,
    const uint16_t* w1,
    const uint16_t* w2,
    const uint16_t* w3,
    int in_dim
) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    int k = 0;
#if defined(__AVX512BF16__)
    for (; k + 64 <= in_dim; k += 64) {
        __m512bh x0 = load_m512bh(x_bf16 + k);
        __m512bh x1 = load_m512bh(x_bf16 + k + 32);

        acc0 = _mm512_dpbf16_ps(acc0, x0, load_m512bh(w0 + k));
        acc1 = _mm512_dpbf16_ps(acc1, x0, load_m512bh(w1 + k));
        acc2 = _mm512_dpbf16_ps(acc2, x0, load_m512bh(w2 + k));
        acc3 = _mm512_dpbf16_ps(acc3, x0, load_m512bh(w3 + k));

        acc0 = _mm512_dpbf16_ps(acc0, x1, load_m512bh(w0 + k + 32));
        acc1 = _mm512_dpbf16_ps(acc1, x1, load_m512bh(w1 + k + 32));
        acc2 = _mm512_dpbf16_ps(acc2, x1, load_m512bh(w2 + k + 32));
        acc3 = _mm512_dpbf16_ps(acc3, x1, load_m512bh(w3 + k + 32));
    }
    for (; k + 32 <= in_dim; k += 32) {
        __m512bh x0 = load_m512bh(x_bf16 + k);
        acc0 = _mm512_dpbf16_ps(acc0, x0, load_m512bh(w0 + k));
        acc1 = _mm512_dpbf16_ps(acc1, x0, load_m512bh(w1 + k));
        acc2 = _mm512_dpbf16_ps(acc2, x0, load_m512bh(w2 + k));
        acc3 = _mm512_dpbf16_ps(acc3, x0, load_m512bh(w3 + k));
    }
#if defined(__AVX512BW__)
    if (k < in_dim) {
        const __mmask32 mask = static_cast<__mmask32>((1u << (in_dim - k)) - 1u);
        __m512bh x0 = maskz_load_m512bh(mask, x_bf16 + k);
        acc0 = _mm512_dpbf16_ps(acc0, x0, maskz_load_m512bh(mask, w0 + k));
        acc1 = _mm512_dpbf16_ps(acc1, x0, maskz_load_m512bh(mask, w1 + k));
        acc2 = _mm512_dpbf16_ps(acc2, x0, maskz_load_m512bh(mask, w2 + k));
        acc3 = _mm512_dpbf16_ps(acc3, x0, maskz_load_m512bh(mask, w3 + k));
        k = in_dim;
    }
#endif
#else
    for (; k + 16 <= in_dim; k += 16) {
        __m512 xv = load_bf16x16_to_f32(x_bf16 + k);
        acc0 = _mm512_fmadd_ps(xv, load_bf16x16_to_f32(w0 + k), acc0);
        acc1 = _mm512_fmadd_ps(xv, load_bf16x16_to_f32(w1 + k), acc1);
        acc2 = _mm512_fmadd_ps(xv, load_bf16x16_to_f32(w2 + k), acc2);
        acc3 = _mm512_fmadd_ps(xv, load_bf16x16_to_f32(w3 + k), acc3);
    }
#endif

    __m128 res = hsum4_ps(acc0, acc1, acc2, acc3);
    if (k < in_dim) {
        float t[4];
        _mm_storeu_ps(t, res);
        for (; k < in_dim; ++k) {
            const float xk = bf16_to_f32(x_bf16[k]);
            t[0] += xk * bf16_to_f32(w0[k]);
            t[1] += xk * bf16_to_f32(w1[k]);
            t[2] += xk * bf16_to_f32(w2[k]);
            t[3] += xk * bf16_to_f32(w3[k]);
        }
        res = _mm_loadu_ps(t);
    }
    return res;
}

/// Single-row BF16 dot product using hardware _mm512_dpbf16_ps (or AVX-512F fallback).
static inline float bf16_dot1_scalar(
    const uint16_t* x_bf16,
    const uint16_t* w0,
    int in_dim
) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int k = 0;
#if defined(__AVX512BF16__)
    for (; k + 64 <= in_dim; k += 64) {
        acc0 = _mm512_dpbf16_ps(acc0, load_m512bh(x_bf16 + k),      load_m512bh(w0 + k));
        acc1 = _mm512_dpbf16_ps(acc1, load_m512bh(x_bf16 + k + 32), load_m512bh(w0 + k + 32));
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; k + 32 <= in_dim; k += 32) {
        acc0 = _mm512_dpbf16_ps(acc0, load_m512bh(x_bf16 + k), load_m512bh(w0 + k));
    }
#if defined(__AVX512BW__)
    if (k < in_dim) {
        const __mmask32 mask = static_cast<__mmask32>((1u << (in_dim - k)) - 1u);
        acc0 = _mm512_dpbf16_ps(acc0, maskz_load_m512bh(mask, x_bf16 + k), maskz_load_m512bh(mask, w0 + k));
        k = in_dim;
    }
#endif
#else
    for (; k + 32 <= in_dim; k += 32) {
        acc0 = _mm512_fmadd_ps(load_bf16x16_to_f32(x_bf16 + k),      load_bf16x16_to_f32(w0 + k),      acc0);
        acc1 = _mm512_fmadd_ps(load_bf16x16_to_f32(x_bf16 + k + 16), load_bf16x16_to_f32(w0 + k + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; k + 16 <= in_dim; k += 16) {
        acc0 = _mm512_fmadd_ps(load_bf16x16_to_f32(x_bf16 + k), load_bf16x16_to_f32(w0 + k), acc0);
    }
#endif
    float sum = _mm512_reduce_add_ps(acc0);
    for (; k < in_dim; ++k) {
        sum += bf16_to_f32(x_bf16[k]) * bf16_to_f32(w0[k]);
    }
    return sum;
}

/// Compute 16 consecutive rows of w_bf16[0..15, 0..in_dim) dot x_bf16[0..in_dim) -> __m512.
static inline __m512 bf16_dot16_vec(
    const uint16_t* x_bf16,
    const uint16_t* w_base,
    int in_dim
) {
    const size_t stride = static_cast<size_t>(in_dim);
    __m128 r0 = bf16_dot4_vec(x_bf16, w_base + 0 * stride,  w_base + 1 * stride,
                              w_base + 2 * stride,  w_base + 3 * stride,  in_dim);
    __m128 r1 = bf16_dot4_vec(x_bf16, w_base + 4 * stride,  w_base + 5 * stride,
                              w_base + 6 * stride,  w_base + 7 * stride,  in_dim);
    __m128 r2 = bf16_dot4_vec(x_bf16, w_base + 8 * stride,  w_base + 9 * stride,
                              w_base + 10 * stride, w_base + 11 * stride, in_dim);
    __m128 r3 = bf16_dot4_vec(x_bf16, w_base + 12 * stride, w_base + 13 * stride,
                              w_base + 14 * stride, w_base + 15 * stride, in_dim);
    __m256 lo = _mm256_insertf128_ps(_mm256_castps128_ps256(r0), r1, 1);
    __m256 hi = _mm256_insertf128_ps(_mm256_castps128_ps256(r2), r3, 1);
    return _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1);
}

#endif  // __AVX512F__

}  // namespace detail

// ---------------------------------------------------------------------------
// Bulk FP32 <-> BF16 conversions
// ---------------------------------------------------------------------------

inline void convert_f32_to_bf16(uint16_t* dst, const float* src, int n) {
    int i = 0;
#if defined(__AVX512BF16__)
    for (; i + 32 <= n; i += 32) {
        __m512 lo = _mm512_loadu_ps(src + i);
        __m512 hi = _mm512_loadu_ps(src + i + 16);
        detail::store_f32x32_as_bf16(dst + i, lo, hi);
    }
#endif
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        detail::store_f32x16_as_bf16(dst + i, _mm512_loadu_ps(src + i));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16_rne(src[i]);
    }
}

inline void convert_bf16_to_f32(float* dst, const uint16_t* src, int n) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(dst + i,      detail::load_bf16x16_to_f32(src + i));
        _mm512_storeu_ps(dst + i + 16, detail::load_bf16x16_to_f32(src + i + 16));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, detail::load_bf16x16_to_f32(src + i));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bf16_to_f32(src[i]);
    }
}

// ---------------------------------------------------------------------------
// 1. Hardware AVX512-BF16 GEMV & GEMM (_mm512_dpbf16_ps)
// ---------------------------------------------------------------------------

/// BF16 matrix-vector product: y[o] = sum_{k=0..in_dim-1} bf16(x_bf16[k]) * bf16(w_bf16[o, k])
/// Uses hardware _mm512_dpbf16_ps with 4-row unrolling and OpenMP across output rows.
inline void bf16_gemv_dpbf16(
    float* y,
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int in_dim,
    int out_dim
) {
    if (in_dim <= 0 || out_dim <= 0) return;
    const size_t stride = static_cast<size_t>(in_dim);
    const int out_blk4 = out_dim / 4;
    const bool use_omp = (out_blk4 >= 8 && static_cast<int64_t>(out_dim) * in_dim >= 131072);

#if defined(__AVX512F__)
    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (use_omp)
    for (int ob = 0; ob < out_blk4; ++ob) {
        const int o = ob * 4;
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(o + 0) * stride;
        const uint16_t* w1 = w0 + stride;
        const uint16_t* w2 = w1 + stride;
        const uint16_t* w3 = w2 + stride;
        __m128 res = detail::bf16_dot4_vec(x_bf16, w0, w1, w2, w3, in_dim);
        _mm_storeu_ps(y + o, res);
    }
    for (int o = out_blk4 * 4; o < out_dim; ++o) {
        y[o] = detail::bf16_dot1_scalar(x_bf16, w_bf16 + static_cast<size_t>(o) * stride, in_dim);
    }
#else
    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (use_omp)
    for (int o = 0; o < out_dim; ++o) {
        const uint16_t* wo = w_bf16 + static_cast<size_t>(o) * stride;
        float acc = 0.0f;
        for (int k = 0; k < in_dim; ++k) {
            acc += bf16_to_f32(x_bf16[k]) * bf16_to_f32(wo[k]);
        }
        y[o] = acc;
    }
#endif
}

/// BF16 matrix-matrix product: y[t, o] = sum_k bf16(x_bf16[t, k]) * bf16(w_bf16[o, k])
/// Dispatches to bf16_gemv_dpbf16 for seq_len == 1, and uses 4x4 register-tiled
/// _mm512_dpbf16_ps (reusing each weight load across 4 tokens) for seq_len > 1.
inline void bf16_gemm_dpbf16(
    float* y,
    const uint16_t* x_bf16,
    const uint16_t* w_bf16,
    int seq_len,
    int in_dim,
    int out_dim
) {
    if (seq_len <= 0 || in_dim <= 0 || out_dim <= 0) return;
    if (seq_len == 1) {
        bf16_gemv_dpbf16(y, x_bf16, w_bf16, in_dim, out_dim);
        return;
    }

    const size_t x_stride = static_cast<size_t>(in_dim);
    const size_t w_stride = static_cast<size_t>(in_dim);
    const size_t y_stride = static_cast<size_t>(out_dim);

#if defined(__AVX512BF16__)
    const int t_blk4 = seq_len / 4;
    const int o_blk4 = out_dim / 4;
    const int64_t total_ops = static_cast<int64_t>(seq_len) * out_dim * in_dim;

    // 4-token x 4-row register-blocked tile: 16 __m512 accumulators (fits cleanly in 32 ZMM regs)
    if (t_blk4 > 0 && o_blk4 > 0) {
        #pragma omp parallel for schedule(static) collapse(2) num_threads(hc_decode_threads()) if (total_ops >= 262144)
        for (int tb = 0; tb < t_blk4; ++tb) {
            for (int ob = 0; ob < o_blk4; ++ob) {
                const int t = tb * 4;
                const int o = ob * 4;
                const uint16_t* x0 = x_bf16 + static_cast<size_t>(t + 0) * x_stride;
                const uint16_t* x1 = x0 + x_stride;
                const uint16_t* x2 = x1 + x_stride;
                const uint16_t* x3 = x2 + x_stride;

                const uint16_t* w0 = w_bf16 + static_cast<size_t>(o + 0) * w_stride;
                const uint16_t* w1 = w0 + w_stride;
                const uint16_t* w2 = w1 + w_stride;
                const uint16_t* w3 = w2 + w_stride;

                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(),
                       c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(),
                       c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(),
                       c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(),
                       c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();

                int k = 0;
                for (; k + 32 <= in_dim; k += 32) {
                    __m512bh vx0 = detail::load_m512bh(x0 + k);
                    __m512bh vx1 = detail::load_m512bh(x1 + k);
                    __m512bh vx2 = detail::load_m512bh(x2 + k);
                    __m512bh vx3 = detail::load_m512bh(x3 + k);

                    __m512bh vw0 = detail::load_m512bh(w0 + k);
                    c00 = _mm512_dpbf16_ps(c00, vx0, vw0);
                    c10 = _mm512_dpbf16_ps(c10, vx1, vw0);
                    c20 = _mm512_dpbf16_ps(c20, vx2, vw0);
                    c30 = _mm512_dpbf16_ps(c30, vx3, vw0);

                    __m512bh vw1 = detail::load_m512bh(w1 + k);
                    c01 = _mm512_dpbf16_ps(c01, vx0, vw1);
                    c11 = _mm512_dpbf16_ps(c11, vx1, vw1);
                    c21 = _mm512_dpbf16_ps(c21, vx2, vw1);
                    c31 = _mm512_dpbf16_ps(c31, vx3, vw1);

                    __m512bh vw2 = detail::load_m512bh(w2 + k);
                    c02 = _mm512_dpbf16_ps(c02, vx0, vw2);
                    c12 = _mm512_dpbf16_ps(c12, vx1, vw2);
                    c22 = _mm512_dpbf16_ps(c22, vx2, vw2);
                    c32 = _mm512_dpbf16_ps(c32, vx3, vw2);

                    __m512bh vw3 = detail::load_m512bh(w3 + k);
                    c03 = _mm512_dpbf16_ps(c03, vx0, vw3);
                    c13 = _mm512_dpbf16_ps(c13, vx1, vw3);
                    c23 = _mm512_dpbf16_ps(c23, vx2, vw3);
                    c33 = _mm512_dpbf16_ps(c33, vx3, vw3);
                }
#if defined(__AVX512BW__)
                if (k < in_dim) {
                    const __mmask32 mask = static_cast<__mmask32>((1u << (in_dim - k)) - 1u);
                    __m512bh vx0 = detail::maskz_load_m512bh(mask, x0 + k);
                    __m512bh vx1 = detail::maskz_load_m512bh(mask, x1 + k);
                    __m512bh vx2 = detail::maskz_load_m512bh(mask, x2 + k);
                    __m512bh vx3 = detail::maskz_load_m512bh(mask, x3 + k);

                    __m512bh vw0 = detail::maskz_load_m512bh(mask, w0 + k);
                    c00 = _mm512_dpbf16_ps(c00, vx0, vw0);
                    c10 = _mm512_dpbf16_ps(c10, vx1, vw0);
                    c20 = _mm512_dpbf16_ps(c20, vx2, vw0);
                    c30 = _mm512_dpbf16_ps(c30, vx3, vw0);

                    __m512bh vw1 = detail::maskz_load_m512bh(mask, w1 + k);
                    c01 = _mm512_dpbf16_ps(c01, vx0, vw1);
                    c11 = _mm512_dpbf16_ps(c11, vx1, vw1);
                    c21 = _mm512_dpbf16_ps(c21, vx2, vw1);
                    c31 = _mm512_dpbf16_ps(c31, vx3, vw1);

                    __m512bh vw2 = detail::maskz_load_m512bh(mask, w2 + k);
                    c02 = _mm512_dpbf16_ps(c02, vx0, vw2);
                    c12 = _mm512_dpbf16_ps(c12, vx1, vw2);
                    c22 = _mm512_dpbf16_ps(c22, vx2, vw2);
                    c32 = _mm512_dpbf16_ps(c32, vx3, vw2);

                    __m512bh vw3 = detail::maskz_load_m512bh(mask, w3 + k);
                    c03 = _mm512_dpbf16_ps(c03, vx0, vw3);
                    c13 = _mm512_dpbf16_ps(c13, vx1, vw3);
                    c23 = _mm512_dpbf16_ps(c23, vx2, vw3);
                    c33 = _mm512_dpbf16_ps(c33, vx3, vw3);
                }
#endif
                _mm_storeu_ps(y + static_cast<size_t>(t + 0) * y_stride + o, detail::hsum4_ps(c00, c01, c02, c03));
                _mm_storeu_ps(y + static_cast<size_t>(t + 1) * y_stride + o, detail::hsum4_ps(c10, c11, c12, c13));
                _mm_storeu_ps(y + static_cast<size_t>(t + 2) * y_stride + o, detail::hsum4_ps(c20, c21, c22, c23));
                _mm_storeu_ps(y + static_cast<size_t>(t + 3) * y_stride + o, detail::hsum4_ps(c30, c31, c32, c33));
            }
        }
    }

    // Remaining output rows [o_blk4*4 .. out_dim) for tiled tokens [0 .. t_blk4*4)
    if (o_blk4 * 4 < out_dim && t_blk4 > 0) {
        for (int t = 0; t < t_blk4 * 4; ++t) {
            const uint16_t* xt = x_bf16 + static_cast<size_t>(t) * x_stride;
            float* yt = y + static_cast<size_t>(t) * y_stride;
            for (int o = o_blk4 * 4; o < out_dim; ++o) {
                yt[o] = detail::bf16_dot1_scalar(xt, w_bf16 + static_cast<size_t>(o) * w_stride, in_dim);
            }
        }
    }

    // Remaining tokens [t_blk4*4 .. seq_len)
    for (int t = t_blk4 * 4; t < seq_len; ++t) {
        bf16_gemv_dpbf16(
            y + static_cast<size_t>(t) * y_stride,
            x_bf16 + static_cast<size_t>(t) * x_stride,
            w_bf16,
            in_dim,
            out_dim
        );
    }
#else
    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (static_cast<int64_t>(seq_len) * out_dim >= 4096)
    for (int t = 0; t < seq_len; ++t) {
        const uint16_t* xt = x_bf16 + static_cast<size_t>(t) * x_stride;
        float* yt = y + static_cast<size_t>(t) * y_stride;
        for (int o = 0; o < out_dim; ++o) {
            const uint16_t* wo = w_bf16 + static_cast<size_t>(o) * w_stride;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) {
                acc += bf16_to_f32(xt[k]) * bf16_to_f32(wo[k]);
            }
            yt[o] = acc;
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2. Vectorized RMSNorm (1 + w) & Gated Sigmoid/SiLU RMSNorm
// ---------------------------------------------------------------------------

/// Vectorized grouped RMSNorm with Qwen4's (1.0 + weight) convention.
/// x, out: [seq_len, hidden_size]; weight: [hidden_size] (or [group_size] if weight_per_group_shared).
inline void rms_norm_1plus_avx512(
    float* out,
    const float* x,
    const float* weight,
    int seq_len,
    int hidden_size,
    int group_size,
    float eps = 1e-6f,
    bool weight_per_group_shared = false
) {
    if (seq_len <= 0 || hidden_size <= 0 || group_size <= 0) return;
    const int num_groups = hidden_size / group_size;
    const int total_groups = seq_len * num_groups;

    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (total_groups >= 32 && static_cast<int64_t>(seq_len) * hidden_size >= 16384)
    for (int tg = 0; tg < total_groups; ++tg) {
        const int t = tg / num_groups;
        const int g = tg % num_groups;
        const int base = g * group_size;
        const float* xg = x + static_cast<size_t>(t) * hidden_size + base;
        float* og = out + static_cast<size_t>(t) * hidden_size + base;
        const float* wg = weight_per_group_shared ? weight : (weight + base);

        float sum_sq = 0.0f;
        int i = 0;
#if defined(__AVX512F__)
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        __m512 s2 = _mm512_setzero_ps();
        __m512 s3 = _mm512_setzero_ps();
        for (; i + 64 <= group_size; i += 64) {
            __m512 v0 = _mm512_loadu_ps(xg + i);
            __m512 v1 = _mm512_loadu_ps(xg + i + 16);
            __m512 v2 = _mm512_loadu_ps(xg + i + 32);
            __m512 v3 = _mm512_loadu_ps(xg + i + 48);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
            s2 = _mm512_fmadd_ps(v2, v2, s2);
            s3 = _mm512_fmadd_ps(v3, v3, s3);
        }
        s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
        for (; i + 16 <= group_size; i += 16) {
            __m512 v0 = _mm512_loadu_ps(xg + i);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
        }
        sum_sq = _mm512_reduce_add_ps(s0);
#endif
        for (; i < group_size; ++i) {
            sum_sq += xg[i] * xg[i];
        }

        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(group_size) + eps);
        i = 0;
#if defined(__AVX512F__)
        const __m512 v_inv = _mm512_set1_ps(inv_rms);
        const __m512 v_one = _mm512_set1_ps(1.0f);
        for (; i + 32 <= group_size; i += 32) {
            __m512 x0 = _mm512_loadu_ps(xg + i);
            __m512 x1 = _mm512_loadu_ps(xg + i + 16);
            __m512 w0 = _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i));
            __m512 w1 = _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16));
            _mm512_storeu_ps(og + i,      _mm512_mul_ps(_mm512_mul_ps(x0, v_inv), w0));
            _mm512_storeu_ps(og + i + 16, _mm512_mul_ps(_mm512_mul_ps(x1, v_inv), w1));
        }
        for (; i + 16 <= group_size; i += 16) {
            __m512 x0 = _mm512_loadu_ps(xg + i);
            __m512 w0 = _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i));
            _mm512_storeu_ps(og + i, _mm512_mul_ps(_mm512_mul_ps(x0, v_inv), w0));
        }
#endif
        for (; i < group_size; ++i) {
            og[i] = xg[i] * inv_rms * (1.0f + wg[i]);
        }
    }
}

/// Vectorized Qwen4MoeTextRMSNormGated (used in GatedDeltaNet output norm):
///   out[r, i] = (x[r, i] / sqrt(mean(x[r]^2) + eps)) * weight[i] * act(gate[r, i])
/// where act is sigmoid (use_sigmoid_gate == true, Qwen4 default) or silu (false).
/// Note: weight is multiplied directly (NOT 1 + weight), matching HF Qwen4MoeTextRMSNormGated.
inline void rms_norm_gated_sigmoid_avx512(
    float* out,
    const float* x,
    const float* gate,
    const float* weight,
    int num_rows,
    int dim,
    float eps = 1e-6f,
    bool use_sigmoid_gate = true
) {
    if (num_rows <= 0 || dim <= 0) return;

    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (num_rows >= 32 && static_cast<int64_t>(num_rows) * dim >= 16384)
    for (int r = 0; r < num_rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        const float* gr = gate + static_cast<size_t>(r) * dim;
        float* otr = out + static_cast<size_t>(r) * dim;

        float sum_sq = 0.0f;
        int i = 0;
#if defined(__AVX512F__)
        __m512 s0 = _mm512_setzero_ps();
        __m512 s1 = _mm512_setzero_ps();
        for (; i + 32 <= dim; i += 32) {
            __m512 v0 = _mm512_loadu_ps(xr + i);
            __m512 v1 = _mm512_loadu_ps(xr + i + 16);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
        }
        s0 = _mm512_add_ps(s0, s1);
        for (; i + 16 <= dim; i += 16) {
            __m512 v0 = _mm512_loadu_ps(xr + i);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
        }
        sum_sq = _mm512_reduce_add_ps(s0);
#endif
        for (; i < dim; ++i) {
            sum_sq += xr[i] * xr[i];
        }

        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        i = 0;
#if defined(__AVX512F__)
        const __m512 v_inv = _mm512_set1_ps(inv_rms);
        if (use_sigmoid_gate) {
            for (; i + 16 <= dim; i += 16) {
                __m512 xv = _mm512_loadu_ps(xr + i);
                __m512 wv = _mm512_loadu_ps(weight + i);
                __m512 gv = _mm512_loadu_ps(gr + i);
                __m512 act = detail::sigmoid_ps_fast(gv);
                __m512 res = _mm512_mul_ps(_mm512_mul_ps(xv, v_inv), _mm512_mul_ps(wv, act));
                _mm512_storeu_ps(otr + i, res);
            }
        } else {
            for (; i + 16 <= dim; i += 16) {
                __m512 xv = _mm512_loadu_ps(xr + i);
                __m512 wv = _mm512_loadu_ps(weight + i);
                __m512 gv = _mm512_loadu_ps(gr + i);
                __m512 act = detail::silu_ps_fast(gv);
                __m512 res = _mm512_mul_ps(_mm512_mul_ps(xv, v_inv), _mm512_mul_ps(wv, act));
                _mm512_storeu_ps(otr + i, res);
            }
        }
#endif
        if (use_sigmoid_gate) {
            for (; i < dim; ++i) {
                otr[i] = xr[i] * inv_rms * weight[i] * sigmoid_f32(gr[i]);
            }
        } else {
            for (; i < dim; ++i) {
                otr[i] = xr[i] * inv_rms * weight[i] * silu_f32(gr[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Hyper-Connection (Gated Residual) Mix & Inject (Zero-Alloc!)
// ---------------------------------------------------------------------------

/// Reusable caller-owned scratch buffer for qwen4_gated_residual_mix_avx512.
/// Guarantees zero heap allocations per token once sized for max seq_len.
struct GatedResidualScratch {
    std::vector<float> normed_f32;      // [seq_len * hc_hidden]
    std::vector<uint16_t> normed_bf16;  // [seq_len * hc_hidden]
    std::vector<float> low_f32;         // [seq_len * hc_lowrank]
    std::vector<uint16_t> low_bf16;     // [seq_len * hc_lowrank]

    void ensure(int seq_len, int hc_hidden, int hc_lowrank) {
        const size_t n_h = static_cast<size_t>(seq_len) * hc_hidden;
        const size_t n_l = static_cast<size_t>(seq_len) * hc_lowrank;
        if (normed_f32.size() < n_h) normed_f32.resize(n_h);
        if (normed_bf16.size() < n_h) normed_bf16.resize(n_h);
        if (low_f32.size() < n_l) low_f32.resize(n_l);
        if (low_bf16.size() < n_l) low_bf16.resize(n_l);
    }
};

/// Fused AVX512-BF16 Qwen4MoeTextGatedResidual mixer:
///   1. Grouped (1 + hc_norm_w) RMSNorm + simultaneous BF16 conversion
///   2. BF16 DPBF16 down-projection [hc_hidden -> hc_lowrank] + SiLU(v / hc_count) + BF16 pack
///   3. Optional BF16 DPBF16 inject projection [hc_hidden -> hc_count] + 2 * sigmoid(v / hc_count)
///   4. Fused BF16 DPBF16 up-projection [hc_lowrank -> hc_hidden] + sigmoid-weighted stream reduction
///      directly into mixed_out (no intermediate up[hc_hidden] buffer write/read!)
///
/// For seq_len == 1, executes steps 1–4 inside a SINGLE OpenMP parallel region!
inline void qwen4_gated_residual_mix_avx512(
    float* mixed_out,              // [seq_len, hidden_size]
    float* inject_out,             // [seq_len, hc_count] or nullptr
    const float* hyper_input,      // [seq_len, hc_count * hidden_size]
    const float* hc_norm_w,        // [hc_count * hidden_size]
    const uint16_t* down_w_bf16,   // [hc_lowrank, hc_hidden] BF16
    const uint16_t* up_w_bf16,     // [hc_hidden, hc_lowrank] BF16
    const uint16_t* inject_w_bf16, // [hc_count, hc_hidden] BF16 or nullptr
    int seq_len,
    int hidden_size,
    int hc_count,
    int hc_lowrank,
    GatedResidualScratch& scratch,
    float eps = 1e-6f
) {
    if (seq_len <= 0 || hidden_size <= 0 || hc_count <= 0 || hc_lowrank <= 0) return;

    const int hc_hidden = hc_count * hidden_size;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    scratch.ensure(seq_len, hc_hidden, hc_lowrank);

    float* normed_f32 = scratch.normed_f32.data();
    uint16_t* normed_bf16 = scratch.normed_bf16.data();
    float* low_f32 = scratch.low_f32.data();
    uint16_t* low_bf16 = scratch.low_bf16.data();

#if defined(__AVX512F__)
    if (seq_len == 1) {
        const bool use_omp = (static_cast<int64_t>(hc_hidden) * hc_lowrank >= 131072);
        const int low_blk4 = hc_lowrank / 4;
        const int d_blk16 = hidden_size / 16;

        #pragma omp parallel if (use_omp) num_threads(hc_decode_threads())
        {
            // Step 1: Fused grouped RMSNorm (1 + w) + FP32->BF16 conversion across hc_count streams
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                const int base = c * hidden_size;
                const float* xg = hyper_input + base;
                const float* wg = hc_norm_w + base;
                float* nf = normed_f32 + base;
                uint16_t* nb = normed_bf16 + base;

                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                __m512 s2 = _mm512_setzero_ps();
                __m512 s3 = _mm512_setzero_ps();
                int i = 0;
                for (; i + 64 <= hidden_size; i += 64) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    __m512 v1 = _mm512_loadu_ps(xg + i + 16);
                    __m512 v2 = _mm512_loadu_ps(xg + i + 32);
                    __m512 v3 = _mm512_loadu_ps(xg + i + 48);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                    s2 = _mm512_fmadd_ps(v2, v2, s2);
                    s3 = _mm512_fmadd_ps(v3, v3, s3);
                }
                s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
                for (; i + 16 <= hidden_size; i += 16) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                }
                float sum_sq = _mm512_reduce_add_ps(s0);
                for (; i < hidden_size; ++i) sum_sq += xg[i] * xg[i];

                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_size) + eps);
                const __m512 v_inv = _mm512_set1_ps(inv_rms);
                const __m512 v_one = _mm512_set1_ps(1.0f);

                i = 0;
#if defined(__AVX512BF16__)
                for (; i + 32 <= hidden_size; i += 32) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i + 16), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16)));
                    _mm512_storeu_ps(nf + i,      y0);
                    _mm512_storeu_ps(nf + i + 16, y1);
                    detail::store_f32x32_as_bf16(nb + i, y0, y1);
                }
#endif
                for (; i + 16 <= hidden_size; i += 16) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    _mm512_storeu_ps(nf + i, y0);
                    detail::store_f32x16_as_bf16(nb + i, y0);
                }
                for (; i < hidden_size; ++i) {
                    float val = xg[i] * inv_rms * (1.0f + wg[i]);
                    nf[i] = val;
                    nb[i] = f32_to_bf16_rne(val);
                }
            }  // implicit barrier: normed_f32 and normed_bf16 ready

            // Step 2: Down-projection [hc_hidden -> hc_lowrank] + SiLU(v * inv_hc) + BF16 pack
            const size_t down_stride = static_cast<size_t>(hc_hidden);
            #pragma omp for schedule(static) nowait
            for (int rb = 0; rb < low_blk4; ++rb) {
                const int r = rb * 4;
                const uint16_t* w0 = down_w_bf16 + static_cast<size_t>(r + 0) * down_stride;
                const uint16_t* w1 = w0 + down_stride;
                const uint16_t* w2 = w1 + down_stride;
                const uint16_t* w3 = w2 + down_stride;
                __m128 dot4 = detail::bf16_dot4_vec(normed_bf16, w0, w1, w2, w3, hc_hidden);
                float vals[4];
                _mm_storeu_ps(vals, dot4);
                for (int j = 0; j < 4; ++j) {
                    float s = silu_f32(vals[j] * inv_hc);
                    low_f32[r + j] = s;
                    low_bf16[r + j] = f32_to_bf16_rne(s);
                }
            }

            // Handle lowrank tail + optional inject projection concurrently on one thread before barrier
            #pragma omp single
            {
                for (int r = low_blk4 * 4; r < hc_lowrank; ++r) {
                    float v = detail::bf16_dot1_scalar(
                        normed_bf16, down_w_bf16 + static_cast<size_t>(r) * down_stride, hc_hidden);
                    float s = silu_f32(v * inv_hc);
                    low_f32[r] = s;
                    low_bf16[r] = f32_to_bf16_rne(s);
                }
                if (inject_w_bf16 && inject_out) {
                    if (hc_count == 4) {
                        __m128 inj = detail::bf16_dot4_vec(
                            normed_bf16,
                            inject_w_bf16 + 0 * down_stride,
                            inject_w_bf16 + 1 * down_stride,
                            inject_w_bf16 + 2 * down_stride,
                            inject_w_bf16 + 3 * down_stride,
                            hc_hidden
                        );
                        float iv[4];
                        _mm_storeu_ps(iv, inj);
                        for (int c = 0; c < 4; ++c) {
                            inject_out[c] = 2.0f * sigmoid_f32(iv[c] * inv_hc);
                        }
                    } else {
                        for (int c = 0; c < hc_count; ++c) {
                            float v = detail::bf16_dot1_scalar(
                                normed_bf16, inject_w_bf16 + static_cast<size_t>(c) * down_stride, hc_hidden);
                            inject_out[c] = 2.0f * sigmoid_f32(v * inv_hc);
                        }
                    }
                }
            }  // implicit barrier: low_bf16 ready

            // Step 3: Fused Up-projection [hc_lowrank -> hc_hidden] + sigmoid-weighted stream reduction
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            const size_t up_stride = static_cast<size_t>(hc_lowrank);
            #pragma omp for schedule(static)
            for (int db = 0; db < d_blk16; ++db) {
                const int d = db * 16;
                __m512 m_acc = _mm512_setzero_ps();
                for (int c = 0; c < hc_count; ++c) {
                    const int row_base = c * hidden_size + d;
                    __m512 up_v = detail::bf16_dot16_vec(
                        low_bf16, up_w_bf16 + static_cast<size_t>(row_base) * up_stride, hc_lowrank);
                    __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                    __m512 norm_v = _mm512_loadu_ps(normed_f32 + row_base);
                    m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
                }
                _mm512_storeu_ps(mixed_out + d, _mm512_mul_ps(m_acc, v_inv_hc));
            }
        }

        // Tail dims (if hidden_size % 16 != 0)
        const size_t up_stride = static_cast<size_t>(hc_lowrank);
        for (int d = d_blk16 * 16; d < hidden_size; ++d) {
            float m_acc = 0.0f;
            for (int c = 0; c < hc_count; ++c) {
                const int row = c * hidden_size + d;
                float u = detail::bf16_dot1_scalar(
                    low_bf16, up_w_bf16 + static_cast<size_t>(row) * up_stride, hc_lowrank);
                m_acc += sigmoid_f32(u) * normed_f32[row];
            }
            mixed_out[d] = m_acc * inv_hc;
        }
        return;
    }
#endif  // __AVX512F__

    // General path (seq_len > 1 or non-AVX512 fallback)
    rms_norm_1plus_avx512(normed_f32, hyper_input, hc_norm_w, seq_len, hc_hidden, hidden_size, eps, false);
    convert_f32_to_bf16(normed_bf16, normed_f32, seq_len * hc_hidden);

    bf16_gemm_dpbf16(low_f32, normed_bf16, down_w_bf16, seq_len, hc_hidden, hc_lowrank);
    const int n_low = seq_len * hc_lowrank;
    {
        int i = 0;
#if defined(__AVX512F__)
        const __m512 v_inv = _mm512_set1_ps(inv_hc);
        for (; i + 16 <= n_low; i += 16) {
            __m512 v = detail::silu_ps_fast(_mm512_mul_ps(_mm512_loadu_ps(low_f32 + i), v_inv));
            _mm512_storeu_ps(low_f32 + i, v);
            detail::store_f32x16_as_bf16(low_bf16 + i, v);
        }
#endif
        for (; i < n_low; ++i) {
            float s = silu_f32(low_f32[i] * inv_hc);
            low_f32[i] = s;
            low_bf16[i] = f32_to_bf16_rne(s);
        }
    }

    if (inject_w_bf16 && inject_out) {
        bf16_gemm_dpbf16(inject_out, normed_bf16, inject_w_bf16, seq_len, hc_hidden, hc_count);
        for (int i = 0; i < seq_len * hc_count; ++i) {
            inject_out[i] = 2.0f * sigmoid_f32(inject_out[i] * inv_hc);
        }
    }

    const size_t up_stride = static_cast<size_t>(hc_lowrank);
    const int d_blk16 = hidden_size / 16;
#if defined(__AVX512F__)
    #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * hc_hidden * hc_lowrank >= 262144)
    for (int t = 0; t < seq_len; ++t) {
        for (int db = 0; db < d_blk16; ++db) {
            const int d = db * 16;
            const uint16_t* lt = low_bf16 + static_cast<size_t>(t) * hc_lowrank;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            __m512 m_acc = _mm512_setzero_ps();
            for (int c = 0; c < hc_count; ++c) {
                const int row_base = c * hidden_size + d;
                __m512 up_v = detail::bf16_dot16_vec(
                    lt, up_w_bf16 + static_cast<size_t>(row_base) * up_stride, hc_lowrank);
                __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                __m512 norm_v = _mm512_loadu_ps(nt + row_base);
                m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
            }
            _mm512_storeu_ps(mt + d, _mm512_mul_ps(m_acc, v_inv_hc));
        }
    }
    if (d_blk16 * 16 < hidden_size) {
        for (int t = 0; t < seq_len; ++t) {
            const uint16_t* lt = low_bf16 + static_cast<size_t>(t) * hc_lowrank;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
            for (int d = d_blk16 * 16; d < hidden_size; ++d) {
                float m_acc = 0.0f;
                for (int c = 0; c < hc_count; ++c) {
                    const int row = c * hidden_size + d;
                    float u = detail::bf16_dot1_scalar(
                        lt, up_w_bf16 + static_cast<size_t>(row) * up_stride, hc_lowrank);
                    m_acc += sigmoid_f32(u) * nt[row];
                }
                mt[d] = m_acc * inv_hc;
            }
        }
    }
#else
    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        const uint16_t* lt = low_bf16 + static_cast<size_t>(t) * hc_lowrank;
        const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
        float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
        for (int d = 0; d < hidden_size; ++d) {
            float m_acc = 0.0f;
            for (int c = 0; c < hc_count; ++c) {
                const int row = c * hidden_size + d;
                const uint16_t* wu = up_w_bf16 + static_cast<size_t>(row) * up_stride;
                float u = 0.0f;
                for (int r = 0; r < hc_lowrank; ++r) {
                    u += bf16_to_f32(lt[r]) * bf16_to_f32(wu[r]);
                }
                m_acc += sigmoid_f32(u) * nt[row];
            }
            mt[d] = m_acc * inv_hc;
        }
    }
#endif
}

/// Vectorized Hyper-Connection stream injection:
///   hyper_inout[t, c, d] += block_out[t, d] * inject_weights[t, c]
/// Reuses each loaded block_out vector across all hc_count streams.
inline void qwen4_gated_residual_inject_avx512(
    float* hyper_inout,
    const float* block_out,
    const float* inject_weights,
    int seq_len,
    int hidden_size,
    int hc_count
) {
    if (seq_len <= 0 || hidden_size <= 0 || hc_count <= 0) return;
    const int hc_hidden = hc_count * hidden_size;

    #pragma omp parallel for schedule(static) num_threads(hc_decode_threads()) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        float* ht = hyper_inout + static_cast<size_t>(t) * hc_hidden;
        const float* bt = block_out + static_cast<size_t>(t) * hidden_size;
        const float* wt = inject_weights + static_cast<size_t>(t) * hc_count;

        int d = 0;
#if defined(__AVX512F__)
        if (hc_count == 4) {
            const __m512 s0 = _mm512_set1_ps(wt[0]);
            const __m512 s1 = _mm512_set1_ps(wt[1]);
            const __m512 s2 = _mm512_set1_ps(wt[2]);
            const __m512 s3 = _mm512_set1_ps(wt[3]);
            float* h0 = ht;
            float* h1 = ht + hidden_size;
            float* h2 = ht + 2 * hidden_size;
            float* h3 = ht + 3 * hidden_size;

            for (; d + 32 <= hidden_size; d += 32) {
                __m512 b0 = _mm512_loadu_ps(bt + d);
                __m512 b1 = _mm512_loadu_ps(bt + d + 16);
                _mm512_storeu_ps(h0 + d,      _mm512_fmadd_ps(b0, s0, _mm512_loadu_ps(h0 + d)));
                _mm512_storeu_ps(h0 + d + 16, _mm512_fmadd_ps(b1, s0, _mm512_loadu_ps(h0 + d + 16)));
                _mm512_storeu_ps(h1 + d,      _mm512_fmadd_ps(b0, s1, _mm512_loadu_ps(h1 + d)));
                _mm512_storeu_ps(h1 + d + 16, _mm512_fmadd_ps(b1, s1, _mm512_loadu_ps(h1 + d + 16)));
                _mm512_storeu_ps(h2 + d,      _mm512_fmadd_ps(b0, s2, _mm512_loadu_ps(h2 + d)));
                _mm512_storeu_ps(h2 + d + 16, _mm512_fmadd_ps(b1, s2, _mm512_loadu_ps(h2 + d + 16)));
                _mm512_storeu_ps(h3 + d,      _mm512_fmadd_ps(b0, s3, _mm512_loadu_ps(h3 + d)));
                _mm512_storeu_ps(h3 + d + 16, _mm512_fmadd_ps(b1, s3, _mm512_loadu_ps(h3 + d + 16)));
            }
            for (; d + 16 <= hidden_size; d += 16) {
                __m512 b0 = _mm512_loadu_ps(bt + d);
                _mm512_storeu_ps(h0 + d, _mm512_fmadd_ps(b0, s0, _mm512_loadu_ps(h0 + d)));
                _mm512_storeu_ps(h1 + d, _mm512_fmadd_ps(b0, s1, _mm512_loadu_ps(h1 + d)));
                _mm512_storeu_ps(h2 + d, _mm512_fmadd_ps(b0, s2, _mm512_loadu_ps(h2 + d)));
                _mm512_storeu_ps(h3 + d, _mm512_fmadd_ps(b0, s3, _mm512_loadu_ps(h3 + d)));
            }
        } else {
            for (; d + 16 <= hidden_size; d += 16) {
                __m512 b0 = _mm512_loadu_ps(bt + d);
                for (int c = 0; c < hc_count; ++c) {
                    float* hc = ht + static_cast<size_t>(c) * hidden_size + d;
                    __m512 sc = _mm512_set1_ps(wt[c]);
                    _mm512_storeu_ps(hc, _mm512_fmadd_ps(b0, sc, _mm512_loadu_ps(hc)));
                }
            }
        }
#endif
        for (; d < hidden_size; ++d) {
            const float bd = bt[d];
            for (int c = 0; c < hc_count; ++c) {
                ht[static_cast<size_t>(c) * hidden_size + d] += bd * wt[c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. INT8 Block-256 Quantized Hyper-Connection Mixer (2x Less RAM & DRAM BW!)
// ---------------------------------------------------------------------------

/// Row-major symmetric INT8 matrix with one FP32 scale per 256-element block.
/// Cuts Hyper-Connection weight footprint & DRAM traffic in half vs BF16 (~99.99% cosine).
struct I8Block256Matrix {
    int rows = 0;
    int cols = 0;
    int blocks_per_row = 0;
    std::vector<int8_t> data;
    std::vector<float> scales;

    bool valid() const { return rows > 0 && cols > 0 && !data.empty() && !scales.empty(); }

    static I8Block256Matrix from_bf16(const uint16_t* src, int r, int c) {
        I8Block256Matrix out;
        if (r <= 0 || c <= 0 || (c % 256) != 0) return out;
        out.rows = r;
        out.cols = c;
        out.blocks_per_row = c / 256;
        out.data.resize(static_cast<size_t>(r) * c);
        out.scales.resize(static_cast<size_t>(r) * out.blocks_per_row);

        #pragma omp parallel for schedule(static) if (r >= 64)
        for (int row = 0; row < r; ++row) {
            const uint16_t* srow = src + static_cast<size_t>(row) * c;
            int8_t* drow = out.data.data() + static_cast<size_t>(row) * c;
            float* sc_row = out.scales.data() + static_cast<size_t>(row) * out.blocks_per_row;
            for (int b = 0; b < out.blocks_per_row; ++b) {
                const uint16_t* sb = srow + b * 256;
                int8_t* db = drow + b * 256;
                float max_abs = 0.0f;
                float vals[256];
                for (int k = 0; k < 256; ++k) {
                    float v = bf16_to_f32(sb[k]);
                    vals[k] = v;
                    float av = std::fabs(v);
                    if (av > max_abs) max_abs = av;
                }
                const float scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                sc_row[b] = scale;
                for (int k = 0; k < 256; ++k) {
                    int q = static_cast<int>(std::lrintf(vals[k] * inv_scale));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    db[k] = static_cast<int8_t>(q);
                }
            }
        }
        return out;
    }
};

namespace detail {
#if defined(__AVX512F__)
static inline __m128 i8_blk256_dot4_vec(
    const float* x,
    const int8_t* w0, const float* s0,
    const int8_t* w1, const float* s1,
    const int8_t* w2, const float* s2,
    const int8_t* w3, const float* s3,
    int cols
) {
    const int n_blks = cols / 256;
    __m512 tot0 = _mm512_setzero_ps();
    __m512 tot1 = _mm512_setzero_ps();
    __m512 tot2 = _mm512_setzero_ps();
    __m512 tot3 = _mm512_setzero_ps();

    for (int b = 0; b < n_blks; ++b) {
        const int base = b * 256;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();

        for (int k = 0; k < 256; k += 16) {
            const __m512 xv = _mm512_loadu_ps(x + base + k);
            a0 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + base + k)))), a0);
            a1 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + base + k)))), a1);
            a2 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + base + k)))), a2);
            a3 = _mm512_fmadd_ps(xv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + base + k)))), a3);
        }
        tot0 = _mm512_fmadd_ps(a0, _mm512_set1_ps(s0[b]), tot0);
        tot1 = _mm512_fmadd_ps(a1, _mm512_set1_ps(s1[b]), tot1);
        tot2 = _mm512_fmadd_ps(a2, _mm512_set1_ps(s2[b]), tot2);
        tot3 = _mm512_fmadd_ps(a3, _mm512_set1_ps(s3[b]), tot3);
    }
    return hsum4_ps(tot0, tot1, tot2, tot3);
}

static inline __m512 i8_blk256_dot16_vec(
    const float* x,
    const int8_t* w_base,
    const float* s_base,
    int cols
) {
    const size_t stride = static_cast<size_t>(cols);
    const size_t s_stride = static_cast<size_t>(cols / 256);
    __m128 r0 = i8_blk256_dot4_vec(x,
        w_base + 0 * stride, s_base + 0 * s_stride,
        w_base + 1 * stride, s_base + 1 * s_stride,
        w_base + 2 * stride, s_base + 2 * s_stride,
        w_base + 3 * stride, s_base + 3 * s_stride, cols);
    __m128 r1 = i8_blk256_dot4_vec(x,
        w_base + 4 * stride, s_base + 4 * s_stride,
        w_base + 5 * stride, s_base + 5 * s_stride,
        w_base + 6 * stride, s_base + 6 * s_stride,
        w_base + 7 * stride, s_base + 7 * s_stride, cols);
    __m128 r2 = i8_blk256_dot4_vec(x,
        w_base + 8 * stride, s_base + 8 * s_stride,
        w_base + 9 * stride, s_base + 9 * s_stride,
        w_base + 10 * stride, s_base + 10 * s_stride,
        w_base + 11 * stride, s_base + 11 * s_stride, cols);
    __m128 r3 = i8_blk256_dot4_vec(x,
        w_base + 12 * stride, s_base + 12 * s_stride,
        w_base + 13 * stride, s_base + 13 * s_stride,
        w_base + 14 * stride, s_base + 14 * s_stride,
        w_base + 15 * stride, s_base + 15 * s_stride, cols);
    __m512 out = _mm512_castps128_ps512(r0);
    out = _mm512_insertf32x4(out, r1, 1);
    out = _mm512_insertf32x4(out, r2, 2);
    out = _mm512_insertf32x4(out, r3, 3);
    return out;
}

/// Weight-reuse INT8 block-256 dot product for T in [1..8] tokens against ONE weight row.
/// Reads weight row `w` and scales `s` EXACTLY ONCE from memory!
static inline void i8_blk256_dot1_batch(
    float* out_t,
    const float* X,
    const int8_t* w,
    const float* s,
    int T,
    int cols
) {
    const int n_blks = cols / 256;
    __m512 tot[8];
    for (int t = 0; t < T; ++t) tot[t] = _mm512_setzero_ps();
    for (int b = 0; b < n_blks; ++b) {
        const int base = b * 256;
        __m512 a[8];
        for (int t = 0; t < T; ++t) a[t] = _mm512_setzero_ps();
        for (int k = 0; k < 256; k += 16) {
            const __m512 wv = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + base + k))));
            for (int t = 0; t < T; ++t) {
                a[t] = _mm512_fmadd_ps(_mm512_loadu_ps(X + static_cast<size_t>(t) * cols + base + k), wv, a[t]);
            }
        }
        const __m512 vs = _mm512_set1_ps(s[b]);
        for (int t = 0; t < T; ++t) tot[t] = _mm512_fmadd_ps(a[t], vs, tot[t]);
    }
    for (int t = 0; t < T; ++t) out_t[t] = _mm512_reduce_add_ps(tot[t]);
}
#endif
}  // namespace detail

/// Fused AVX-512 INT8 Hyper-Connection mixer (half the DRAM bandwidth & RAM vs BF16!).
/// Requires hc_hidden % 256 == 0 and hc_lowrank % 256 == 0 (exact for Qwen4-35B-A3B: 8192 & 256).
inline void qwen4_gated_residual_mix_i8_avx512(
    float* mixed_out,
    float* inject_out,
    const float* hyper_input,
    const float* hc_norm_w,
    const I8Block256Matrix& down_w,
    const I8Block256Matrix& up_w,
    const uint16_t* inject_w_bf16,
    int seq_len,
    int hidden_size,
    int hc_count,
    int hc_lowrank,
    GatedResidualScratch& scratch,
    float eps = 1e-6f
) {
    if (seq_len <= 0 || hidden_size <= 0 || hc_count <= 0 || hc_lowrank <= 0) return;
    const int hc_hidden = hc_count * hidden_size;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    scratch.ensure(seq_len, hc_hidden, hc_lowrank);

    float* normed_f32 = scratch.normed_f32.data();
    uint16_t* normed_bf16 = scratch.normed_bf16.data();
    float* low_f32 = scratch.low_f32.data();

#if defined(__AVX512F__)
    if (seq_len == 1) {
        const int low_blk4 = hc_lowrank / 4;
        const int d_blk16 = hidden_size / 16;
        const size_t down_stride = static_cast<size_t>(hc_hidden);
        const size_t down_s_stride = static_cast<size_t>(down_w.blocks_per_row);
        const size_t up_stride = static_cast<size_t>(hc_lowrank);
        const size_t up_s_stride = static_cast<size_t>(up_w.blocks_per_row);

        #pragma omp parallel num_threads(hc_decode_threads())
        {
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                const int base = c * hidden_size;
                const float* xg = hyper_input + base;
                const float* wg = hc_norm_w + base;
                float* nf = normed_f32 + base;
                uint16_t* nb = normed_bf16 + base;

                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                for (int i = 0; i < hidden_size; i += 64) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    __m512 v1 = _mm512_loadu_ps(xg + i + 16);
                    __m512 v2 = _mm512_loadu_ps(xg + i + 32);
                    __m512 v3 = _mm512_loadu_ps(xg + i + 48);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                    s2 = _mm512_fmadd_ps(v2, v2, s2);
                    s3 = _mm512_fmadd_ps(v3, v3, s3);
                }
                const float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_size) + eps);
                const __m512 v_inv = _mm512_set1_ps(inv_rms);
                const __m512 v_one = _mm512_set1_ps(1.0f);

                for (int i = 0; i < hidden_size; i += 32) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i + 16), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16)));
                    _mm512_storeu_ps(nf + i, y0);
                    _mm512_storeu_ps(nf + i + 16, y1);
                    if (inject_w_bf16 && inject_out) {
#if defined(__AVX512BF16__)
                        detail::store_f32x32_as_bf16(nb + i, y0, y1);
#else
                        detail::store_f32x16_as_bf16(nb + i, y0);
                        detail::store_f32x16_as_bf16(nb + i + 16, y1);
#endif
                    }
                }
            }

            #pragma omp for schedule(static) nowait
            for (int rb = 0; rb < low_blk4; ++rb) {
                const int r = rb * 4;
                __m128 dot4 = detail::i8_blk256_dot4_vec(
                    normed_f32,
                    down_w.data.data() + static_cast<size_t>(r + 0) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 0) * down_s_stride,
                    down_w.data.data() + static_cast<size_t>(r + 1) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 1) * down_s_stride,
                    down_w.data.data() + static_cast<size_t>(r + 2) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 2) * down_s_stride,
                    down_w.data.data() + static_cast<size_t>(r + 3) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 3) * down_s_stride,
                    hc_hidden
                );
                float vals[4];
                _mm_storeu_ps(vals, dot4);
                for (int j = 0; j < 4; ++j) {
                    low_f32[r + j] = silu_f32(vals[j] * inv_hc);
                }
            }

            #pragma omp single
            {
                if (inject_w_bf16 && inject_out) {
                    if (hc_count == 4) {
                        __m128 inj = detail::bf16_dot4_vec(
                            normed_bf16,
                            inject_w_bf16 + 0 * down_stride,
                            inject_w_bf16 + 1 * down_stride,
                            inject_w_bf16 + 2 * down_stride,
                            inject_w_bf16 + 3 * down_stride,
                            hc_hidden
                        );
                        float iv[4];
                        _mm_storeu_ps(iv, inj);
                        for (int c = 0; c < 4; ++c) inject_out[c] = 2.0f * sigmoid_f32(iv[c] * inv_hc);
                    } else {
                        for (int c = 0; c < hc_count; ++c) {
                            float v = detail::bf16_dot1_scalar(
                                normed_bf16, inject_w_bf16 + static_cast<size_t>(c) * down_stride, hc_hidden);
                            inject_out[c] = 2.0f * sigmoid_f32(v * inv_hc);
                        }
                    }
                }
            }

            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            #pragma omp for schedule(static)
            for (int db = 0; db < d_blk16; ++db) {
                const int d = db * 16;
                __m512 m_acc = _mm512_setzero_ps();
                for (int c = 0; c < hc_count; ++c) {
                    const int row_base = c * hidden_size + d;
                    __m512 up_v = detail::i8_blk256_dot16_vec(
                        low_f32,
                        up_w.data.data() + static_cast<size_t>(row_base) * up_stride,
                        up_w.scales.data() + static_cast<size_t>(row_base) * up_s_stride,
                        hc_lowrank
                    );
                    __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                    __m512 norm_v = _mm512_loadu_ps(normed_f32 + row_base);
                    m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
                }
                _mm512_storeu_ps(mixed_out + d, _mm512_mul_ps(m_acc, v_inv_hc));
            }
        }
        return;
    }

    if (seq_len <= 8) {
        const size_t down_stride = static_cast<size_t>(hc_hidden);
        const size_t down_s_stride = static_cast<size_t>(down_w.blocks_per_row);
        const size_t up_stride = static_cast<size_t>(hc_lowrank);
        const size_t up_s_stride = static_cast<size_t>(up_w.blocks_per_row);
        const int d_blk16 = hidden_size / 16;

        #pragma omp parallel num_threads(hc_decode_threads())
        {
            #pragma omp for schedule(static)
            for (int tc = 0; tc < seq_len * hc_count; ++tc) {
                const int t = tc / hc_count;
                const int c = tc % hc_count;
                const int base = c * hidden_size;
                const float* xg = hyper_input + static_cast<size_t>(t) * hc_hidden + base;
                const float* wg = hc_norm_w + base;
                float* nf = normed_f32 + static_cast<size_t>(t) * hc_hidden + base;
                uint16_t* nb = normed_bf16 + static_cast<size_t>(t) * hc_hidden + base;

                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                for (int i = 0; i < hidden_size; i += 64) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    __m512 v1 = _mm512_loadu_ps(xg + i + 16);
                    __m512 v2 = _mm512_loadu_ps(xg + i + 32);
                    __m512 v3 = _mm512_loadu_ps(xg + i + 48);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                    s2 = _mm512_fmadd_ps(v2, v2, s2);
                    s3 = _mm512_fmadd_ps(v3, v3, s3);
                }
                const float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_size) + eps);
                const __m512 v_inv = _mm512_set1_ps(inv_rms);
                const __m512 v_one = _mm512_set1_ps(1.0f);

                for (int i = 0; i < hidden_size; i += 32) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i + 16), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16)));
                    _mm512_storeu_ps(nf + i, y0);
                    _mm512_storeu_ps(nf + i + 16, y1);
                    if (inject_w_bf16 && inject_out) {
#if defined(__AVX512BF16__)
                        detail::store_f32x32_as_bf16(nb + i, y0, y1);
#else
                        detail::store_f32x16_as_bf16(nb + i, y0);
                        detail::store_f32x16_as_bf16(nb + i + 16, y1);
#endif
                    }
                }
            }

            // Read down_w ONCE for all seq_len tokens!
            #pragma omp for schedule(static) nowait
            for (int r = 0; r < hc_lowrank; ++r) {
                float dots[8];
                detail::i8_blk256_dot1_batch(
                    dots, normed_f32,
                    down_w.data.data() + static_cast<size_t>(r) * down_stride,
                    down_w.scales.data() + static_cast<size_t>(r) * down_s_stride,
                    seq_len, hc_hidden
                );
                for (int t = 0; t < seq_len; ++t) {
                    low_f32[static_cast<size_t>(t) * hc_lowrank + r] = silu_f32(dots[t] * inv_hc);
                }
            }

            #pragma omp single
            {
                if (inject_w_bf16 && inject_out) {
                    for (int t = 0; t < seq_len; ++t) {
                        const uint16_t* nb_t = normed_bf16 + static_cast<size_t>(t) * hc_hidden;
                        float* io_t = inject_out + static_cast<size_t>(t) * hc_count;
                        if (hc_count == 4) {
                            __m128 inj = detail::bf16_dot4_vec(
                                nb_t,
                                inject_w_bf16 + 0 * down_stride,
                                inject_w_bf16 + 1 * down_stride,
                                inject_w_bf16 + 2 * down_stride,
                                inject_w_bf16 + 3 * down_stride,
                                hc_hidden
                            );
                            float iv[4];
                            _mm_storeu_ps(iv, inj);
                            for (int c = 0; c < 4; ++c) io_t[c] = 2.0f * sigmoid_f32(iv[c] * inv_hc);
                        } else {
                            for (int c = 0; c < hc_count; ++c) {
                                float v = detail::bf16_dot1_scalar(nb_t, inject_w_bf16 + static_cast<size_t>(c) * down_stride, hc_hidden);
                                io_t[c] = 2.0f * sigmoid_f32(v * inv_hc);
                            }
                        }
                    }
                }
            }

            // Read up_w ONCE for all seq_len tokens!
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            #pragma omp for schedule(static)
            for (int db = 0; db < d_blk16; ++db) {
                const int d = db * 16;
                __m512 m_acc[8];
                for (int t = 0; t < seq_len; ++t) m_acc[t] = _mm512_setzero_ps();
                for (int c = 0; c < hc_count; ++c) {
                    const int row_base = c * hidden_size + d;
                    alignas(64) float up_buf[8][16];
                    for (int j = 0; j < 16; ++j) {
                        const int row = row_base + j;
                        float dots[8];
                        detail::i8_blk256_dot1_batch(
                            dots, low_f32,
                            up_w.data.data() + static_cast<size_t>(row) * up_stride,
                            up_w.scales.data() + static_cast<size_t>(row) * up_s_stride,
                            seq_len, hc_lowrank
                        );
                        for (int t = 0; t < seq_len; ++t) up_buf[t][j] = dots[t];
                    }
                    for (int t = 0; t < seq_len; ++t) {
                        __m512 sig_v = detail::sigmoid_ps_fast(_mm512_load_ps(up_buf[t]));
                        __m512 norm_v = _mm512_loadu_ps(normed_f32 + static_cast<size_t>(t) * hc_hidden + row_base);
                        m_acc[t] = _mm512_fmadd_ps(sig_v, norm_v, m_acc[t]);
                    }
                }
                for (int t = 0; t < seq_len; ++t) {
                    _mm512_storeu_ps(mixed_out + static_cast<size_t>(t) * hidden_size + d, _mm512_mul_ps(m_acc[t], v_inv_hc));
                }
            }
        }
        return;
    }

    rms_norm_1plus_avx512(normed_f32, hyper_input, hc_norm_w, seq_len, hc_hidden, hidden_size, eps, false);
    const size_t down_stride = static_cast<size_t>(hc_hidden);
    const size_t down_s_stride = static_cast<size_t>(down_w.blocks_per_row);
    const size_t up_stride = static_cast<size_t>(hc_lowrank);
    const size_t up_s_stride = static_cast<size_t>(up_w.blocks_per_row);
    const int low_blk4 = hc_lowrank / 4;
    const int d_blk16 = hidden_size / 16;

    #pragma omp parallel for schedule(static) collapse(2) num_threads(hc_decode_threads())
    for (int t = 0; t < seq_len; ++t) {
        for (int rb = 0; rb < low_blk4; ++rb) {
            const int r = rb * 4;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* lt = low_f32 + static_cast<size_t>(t) * hc_lowrank;
            __m128 dot4 = detail::i8_blk256_dot4_vec(
                nt,
                down_w.data.data() + static_cast<size_t>(r + 0) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 0) * down_s_stride,
                down_w.data.data() + static_cast<size_t>(r + 1) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 1) * down_s_stride,
                down_w.data.data() + static_cast<size_t>(r + 2) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 2) * down_s_stride,
                down_w.data.data() + static_cast<size_t>(r + 3) * down_stride, down_w.scales.data() + static_cast<size_t>(r + 3) * down_s_stride,
                hc_hidden
            );
            float vals[4];
            _mm_storeu_ps(vals, dot4);
            for (int j = 0; j < 4; ++j) lt[r + j] = silu_f32(vals[j] * inv_hc);
        }
    }

    if (inject_w_bf16 && inject_out) {
        convert_f32_to_bf16(normed_bf16, normed_f32, seq_len * hc_hidden);
        bf16_gemm_dpbf16(inject_out, normed_bf16, inject_w_bf16, seq_len, hc_hidden, hc_count);
        for (int i = 0; i < seq_len * hc_count; ++i) {
            inject_out[i] = 2.0f * sigmoid_f32(inject_out[i] * inv_hc);
        }
    }

    #pragma omp parallel for schedule(static) collapse(2) num_threads(hc_decode_threads())
    for (int t = 0; t < seq_len; ++t) {
        for (int db = 0; db < d_blk16; ++db) {
            const int d = db * 16;
            const float* lt = low_f32 + static_cast<size_t>(t) * hc_lowrank;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            __m512 m_acc = _mm512_setzero_ps();
            for (int c = 0; c < hc_count; ++c) {
                const int row_base = c * hidden_size + d;
                __m512 up_v = detail::i8_blk256_dot16_vec(
                    lt,
                    up_w.data.data() + static_cast<size_t>(row_base) * up_stride,
                    up_w.scales.data() + static_cast<size_t>(row_base) * up_s_stride,
                    hc_lowrank
                );
                __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                __m512 norm_v = _mm512_loadu_ps(nt + row_base);
                m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
            }
            _mm512_storeu_ps(mt + d, _mm512_mul_ps(m_acc, v_inv_hc));
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3c. INT4 Block-32 Symmetric Quantized Hyper-Connection Mixer (3.5x Less RAM & BW vs BF16!)
// ---------------------------------------------------------------------------

/// Row-major symmetric INT4 matrix with one BF16 scale per 32-element group (18 B / 32 weights = 4.5 bpw).
/// Shrinks all 81 Qwen4-35B-A3B Hyper-Connections from 684 MB (BF16) -> 348 MB (INT8) -> 196 MB (INT4).
struct Q4Block32Matrix {
    int rows = 0;
    int cols = 0;
    int groups_per_row = 0;
    std::vector<uint8_t> qs;       // [rows, cols / 2]: byte j holds lo=q[j], hi=q[j+16] (unsigned q+8 in [1..15])
    std::vector<uint16_t> scales;  // [rows, cols / 32] BF16 scales

    bool valid() const { return rows > 0 && cols > 0 && !qs.empty() && !scales.empty(); }

    static Q4Block32Matrix from_bf16(const uint16_t* src, int r, int c) {
        Q4Block32Matrix out;
        if (r <= 0 || c <= 0 || (c % 32) != 0) return out;
        out.rows = r;
        out.cols = c;
        out.groups_per_row = c / 32;
        out.qs.resize(static_cast<size_t>(r) * (c / 2));
        out.scales.resize(static_cast<size_t>(r) * out.groups_per_row);

        #pragma omp parallel for schedule(static) if (r >= 64)
        for (int row = 0; row < r; ++row) {
            const uint16_t* srow = src + static_cast<size_t>(row) * c;
            uint8_t* qrow = out.qs.data() + static_cast<size_t>(row) * (c / 2);
            uint16_t* sc_row = out.scales.data() + static_cast<size_t>(row) * out.groups_per_row;
            for (int g = 0; g < out.groups_per_row; ++g) {
                const uint16_t* sg = srow + g * 32;
                uint8_t* qg = qrow + g * 16;
                float vals[32];
                float max_abs = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    float v = bf16_to_f32(sg[k]);
                    vals[k] = v;
                    float av = std::fabs(v);
                    if (av > max_abs) max_abs = av;
                }
                const float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 0.0f;
                const uint16_t sc_bf16 = f32_to_bf16_rne(scale);
                const float sc_eff = bf16_to_f32(sc_bf16);
                const float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
                sc_row[g] = sc_bf16;
                for (int j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::lrintf(vals[j] * inv_sc));
                    int q1 = static_cast<int>(std::lrintf(vals[j + 16] * inv_sc));
                    q0 = std::max(-7, std::min(7, q0)) + 8;
                    q1 = std::max(-7, std::min(7, q1)) + 8;
                    qg[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        return out;
    }
};

namespace detail {
#if defined(__AVX512F__)
static inline __m128 q4_blk32_dot4_vec(
    const float* x,
    const uint8_t* w0, const uint16_t* s0,
    const uint8_t* w1, const uint16_t* s1,
    const uint8_t* w2, const uint16_t* s2,
    const uint8_t* w3, const uint16_t* s3,
    int cols
) {
    const int n_grps = cols / 32;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m512i v_eight = _mm512_set1_epi32(8);
    __m512 tot0 = _mm512_setzero_ps();
    __m512 tot1 = _mm512_setzero_ps();
    __m512 tot2 = _mm512_setzero_ps();
    __m512 tot3 = _mm512_setzero_ps();

    for (int g = 0; g < n_grps; ++g) {
        const __m512 x_lo = _mm512_loadu_ps(x + g * 32);
        const __m512 x_hi = _mm512_loadu_ps(x + g * 32 + 16);
        const int qoff = g * 16;

        auto accum_row = [&](const uint8_t* w, uint16_t sb, __m512& tot) {
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + qoff));
            const __m128i lo_u8 = _mm_and_si128(raw, mask_0f);
            const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
            const __m512 w_lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo_u8), v_eight));
            const __m512 w_hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi_u8), v_eight));
            const __m512 a = _mm512_fmadd_ps(x_hi, w_hi, _mm512_mul_ps(x_lo, w_lo));
            tot = _mm512_fmadd_ps(a, _mm512_set1_ps(bf16_to_f32(sb)), tot);
        };
        accum_row(w0, s0[g], tot0);
        accum_row(w1, s1[g], tot1);
        accum_row(w2, s2[g], tot2);
        accum_row(w3, s3[g], tot3);
    }
    return hsum4_ps(tot0, tot1, tot2, tot3);
}

static inline __m512 q4_blk32_dot16_vec(
    const float* x,
    const uint8_t* w_base,
    const uint16_t* s_base,
    int cols
) {
    const size_t q_stride = static_cast<size_t>(cols / 2);
    const size_t s_stride = static_cast<size_t>(cols / 32);
    __m128 r0 = q4_blk32_dot4_vec(x,
        w_base + 0 * q_stride, s_base + 0 * s_stride,
        w_base + 1 * q_stride, s_base + 1 * s_stride,
        w_base + 2 * q_stride, s_base + 2 * s_stride,
        w_base + 3 * q_stride, s_base + 3 * s_stride, cols);
    __m128 r1 = q4_blk32_dot4_vec(x,
        w_base + 4 * q_stride, s_base + 4 * s_stride,
        w_base + 5 * q_stride, s_base + 5 * s_stride,
        w_base + 6 * q_stride, s_base + 6 * s_stride,
        w_base + 7 * q_stride, s_base + 7 * s_stride, cols);
    __m128 r2 = q4_blk32_dot4_vec(x,
        w_base + 8 * q_stride, s_base + 8 * s_stride,
        w_base + 9 * q_stride, s_base + 9 * s_stride,
        w_base + 10 * q_stride, s_base + 10 * s_stride,
        w_base + 11 * q_stride, s_base + 11 * s_stride, cols);
    __m128 r3 = q4_blk32_dot4_vec(x,
        w_base + 12 * q_stride, s_base + 12 * s_stride,
        w_base + 13 * q_stride, s_base + 13 * s_stride,
        w_base + 14 * q_stride, s_base + 14 * s_stride,
        w_base + 15 * q_stride, s_base + 15 * s_stride, cols);
    __m512 out = _mm512_castps128_ps512(r0);
    out = _mm512_insertf32x4(out, r1, 1);
    out = _mm512_insertf32x4(out, r2, 2);
    out = _mm512_insertf32x4(out, r3, 3);
    return out;
}

/// Weight-reuse Q4 block-32 dot product for T in [1..8] tokens against ONE weight row.
/// Unpacks each 32-weight Q4 group ONCE into scaled FP32 registers and dots all T tokens!
static inline void q4_blk32_dot1_batch(
    float* out_t,
    const float* X,
    const uint8_t* w,
    const uint16_t* s,
    int T,
    int cols
) {
    const int n_grps = cols / 32;
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m512i v_eight = _mm512_set1_epi32(8);
    __m512 tot[8];
    for (int t = 0; t < T; ++t) tot[t] = _mm512_setzero_ps();

    for (int g = 0; g < n_grps; ++g) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + g * 16));
        const __m128i lo_u8 = _mm_and_si128(raw, mask_0f);
        const __m128i hi_u8 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        const __m512 vsc = _mm512_set1_ps(bf16_to_f32(s[g]));
        const __m512 w_lo = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo_u8), v_eight)), vsc);
        const __m512 w_hi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi_u8), v_eight)), vsc);
        const int off = g * 32;
        for (int t = 0; t < T; ++t) {
            const float* xt = X + static_cast<size_t>(t) * cols + off;
            tot[t] = _mm512_fmadd_ps(_mm512_loadu_ps(xt), w_lo, tot[t]);
            tot[t] = _mm512_fmadd_ps(_mm512_loadu_ps(xt + 16), w_hi, tot[t]);
        }
    }
    for (int t = 0; t < T; ++t) out_t[t] = _mm512_reduce_add_ps(tot[t]);
}
#endif
}  // namespace detail

inline void qwen4_gated_residual_mix_q4_avx512(
    float* mixed_out,
    float* inject_out,
    const float* hyper_input,
    const float* hc_norm_w,
    const Q4Block32Matrix& down_w,
    const Q4Block32Matrix& up_w,
    const uint16_t* inject_w_bf16,
    int seq_len,
    int hidden_size,
    int hc_count,
    int hc_lowrank,
    GatedResidualScratch& scratch,
    float eps = 1e-6f
) {
    if (seq_len <= 0 || hidden_size <= 0 || hc_count <= 0 || hc_lowrank <= 0) return;
    const int hc_hidden = hc_count * hidden_size;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    scratch.ensure(seq_len, hc_hidden, hc_lowrank);

    float* normed_f32 = scratch.normed_f32.data();
    uint16_t* normed_bf16 = scratch.normed_bf16.data();
    float* low_f32 = scratch.low_f32.data();

#if defined(__AVX512F__)
    const size_t down_q_stride = static_cast<size_t>(hc_hidden / 2);
    const size_t down_s_stride = static_cast<size_t>(down_w.groups_per_row);
    const size_t up_q_stride = static_cast<size_t>(hc_lowrank / 2);
    const size_t up_s_stride = static_cast<size_t>(up_w.groups_per_row);
    const size_t inj_stride = static_cast<size_t>(hc_hidden);
    const int low_blk4 = hc_lowrank / 4;
    const int d_blk16 = hidden_size / 16;

    if (seq_len == 1) {
        #pragma omp parallel num_threads(hc_decode_threads())
        {
            #pragma omp for schedule(static)
            for (int c = 0; c < hc_count; ++c) {
                const int base = c * hidden_size;
                const float* xg = hyper_input + base;
                const float* wg = hc_norm_w + base;
                float* nf = normed_f32 + base;
                uint16_t* nb = normed_bf16 + base;

                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                for (int i = 0; i < hidden_size; i += 64) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    __m512 v1 = _mm512_loadu_ps(xg + i + 16);
                    __m512 v2 = _mm512_loadu_ps(xg + i + 32);
                    __m512 v3 = _mm512_loadu_ps(xg + i + 48);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                    s2 = _mm512_fmadd_ps(v2, v2, s2);
                    s3 = _mm512_fmadd_ps(v3, v3, s3);
                }
                const float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_size) + eps);
                const __m512 v_inv = _mm512_set1_ps(inv_rms);
                const __m512 v_one = _mm512_set1_ps(1.0f);

                for (int i = 0; i < hidden_size; i += 32) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i + 16), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16)));
                    _mm512_storeu_ps(nf + i, y0);
                    _mm512_storeu_ps(nf + i + 16, y1);
                    if (inject_w_bf16 && inject_out) {
#if defined(__AVX512BF16__)
                        detail::store_f32x32_as_bf16(nb + i, y0, y1);
#else
                        detail::store_f32x16_as_bf16(nb + i, y0);
                        detail::store_f32x16_as_bf16(nb + i + 16, y1);
#endif
                    }
                }
            }

            #pragma omp for schedule(static) nowait
            for (int rb = 0; rb < low_blk4; ++rb) {
                const int r = rb * 4;
                __m128 dot4 = detail::q4_blk32_dot4_vec(
                    normed_f32,
                    down_w.qs.data() + static_cast<size_t>(r + 0) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 0) * down_s_stride,
                    down_w.qs.data() + static_cast<size_t>(r + 1) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 1) * down_s_stride,
                    down_w.qs.data() + static_cast<size_t>(r + 2) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 2) * down_s_stride,
                    down_w.qs.data() + static_cast<size_t>(r + 3) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 3) * down_s_stride,
                    hc_hidden
                );
                float vals[4];
                _mm_storeu_ps(vals, dot4);
                for (int j = 0; j < 4; ++j) low_f32[r + j] = silu_f32(vals[j] * inv_hc);
            }

            #pragma omp single
            {
                if (inject_w_bf16 && inject_out) {
                    if (hc_count == 4) {
                        __m128 inj = detail::bf16_dot4_vec(
                            normed_bf16,
                            inject_w_bf16 + 0 * inj_stride,
                            inject_w_bf16 + 1 * inj_stride,
                            inject_w_bf16 + 2 * inj_stride,
                            inject_w_bf16 + 3 * inj_stride,
                            hc_hidden
                        );
                        float iv[4];
                        _mm_storeu_ps(iv, inj);
                        for (int c = 0; c < 4; ++c) inject_out[c] = 2.0f * sigmoid_f32(iv[c] * inv_hc);
                    } else {
                        for (int c = 0; c < hc_count; ++c) {
                            float v = detail::bf16_dot1_scalar(
                                normed_bf16, inject_w_bf16 + static_cast<size_t>(c) * inj_stride, hc_hidden);
                            inject_out[c] = 2.0f * sigmoid_f32(v * inv_hc);
                        }
                    }
                }
            }

            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            #pragma omp for schedule(static)
            for (int db = 0; db < d_blk16; ++db) {
                const int d = db * 16;
                __m512 m_acc = _mm512_setzero_ps();
                for (int c = 0; c < hc_count; ++c) {
                    const int row_base = c * hidden_size + d;
                    __m512 up_v = detail::q4_blk32_dot16_vec(
                        low_f32,
                        up_w.qs.data() + static_cast<size_t>(row_base) * up_q_stride,
                        up_w.scales.data() + static_cast<size_t>(row_base) * up_s_stride,
                        hc_lowrank
                    );
                    __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                    __m512 norm_v = _mm512_loadu_ps(normed_f32 + row_base);
                    m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
                }
                _mm512_storeu_ps(mixed_out + d, _mm512_mul_ps(m_acc, v_inv_hc));
            }
        }
        return;
    }

    if (seq_len <= 8) {
        #pragma omp parallel num_threads(hc_decode_threads())
        {
            #pragma omp for schedule(static)
            for (int tc = 0; tc < seq_len * hc_count; ++tc) {
                const int t = tc / hc_count;
                const int c = tc % hc_count;
                const int base = c * hidden_size;
                const float* xg = hyper_input + static_cast<size_t>(t) * hc_hidden + base;
                const float* wg = hc_norm_w + base;
                float* nf = normed_f32 + static_cast<size_t>(t) * hc_hidden + base;
                uint16_t* nb = normed_bf16 + static_cast<size_t>(t) * hc_hidden + base;

                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
                __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                for (int i = 0; i < hidden_size; i += 64) {
                    __m512 v0 = _mm512_loadu_ps(xg + i);
                    __m512 v1 = _mm512_loadu_ps(xg + i + 16);
                    __m512 v2 = _mm512_loadu_ps(xg + i + 32);
                    __m512 v3 = _mm512_loadu_ps(xg + i + 48);
                    s0 = _mm512_fmadd_ps(v0, v0, s0);
                    s1 = _mm512_fmadd_ps(v1, v1, s1);
                    s2 = _mm512_fmadd_ps(v2, v2, s2);
                    s3 = _mm512_fmadd_ps(v3, v3, s3);
                }
                const float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
                const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(hidden_size) + eps);
                const __m512 v_inv = _mm512_set1_ps(inv_rms);
                const __m512 v_one = _mm512_set1_ps(1.0f);

                for (int i = 0; i < hidden_size; i += 32) {
                    __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i)));
                    __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xg + i + 16), v_inv),
                                              _mm512_add_ps(v_one, _mm512_loadu_ps(wg + i + 16)));
                    _mm512_storeu_ps(nf + i, y0);
                    _mm512_storeu_ps(nf + i + 16, y1);
                    if (inject_w_bf16 && inject_out) {
#if defined(__AVX512BF16__)
                        detail::store_f32x32_as_bf16(nb + i, y0, y1);
#else
                        detail::store_f32x16_as_bf16(nb + i, y0);
                        detail::store_f32x16_as_bf16(nb + i + 16, y1);
#endif
                    }
                }
            }

            // Read down_w ONCE for all seq_len tokens!
            #pragma omp for schedule(static) nowait
            for (int r = 0; r < hc_lowrank; ++r) {
                float dots[8];
                detail::q4_blk32_dot1_batch(
                    dots, normed_f32,
                    down_w.qs.data() + static_cast<size_t>(r) * down_q_stride,
                    down_w.scales.data() + static_cast<size_t>(r) * down_s_stride,
                    seq_len, hc_hidden
                );
                for (int t = 0; t < seq_len; ++t) {
                    low_f32[static_cast<size_t>(t) * hc_lowrank + r] = silu_f32(dots[t] * inv_hc);
                }
            }

            #pragma omp single
            {
                if (inject_w_bf16 && inject_out) {
                    for (int t = 0; t < seq_len; ++t) {
                        const uint16_t* nb_t = normed_bf16 + static_cast<size_t>(t) * hc_hidden;
                        float* io_t = inject_out + static_cast<size_t>(t) * hc_count;
                        if (hc_count == 4) {
                            __m128 inj = detail::bf16_dot4_vec(
                                nb_t,
                                inject_w_bf16 + 0 * inj_stride,
                                inject_w_bf16 + 1 * inj_stride,
                                inject_w_bf16 + 2 * inj_stride,
                                inject_w_bf16 + 3 * inj_stride,
                                hc_hidden
                            );
                            float iv[4];
                            _mm_storeu_ps(iv, inj);
                            for (int c = 0; c < 4; ++c) io_t[c] = 2.0f * sigmoid_f32(iv[c] * inv_hc);
                        } else {
                            for (int c = 0; c < hc_count; ++c) {
                                float v = detail::bf16_dot1_scalar(nb_t, inject_w_bf16 + static_cast<size_t>(c) * inj_stride, hc_hidden);
                                io_t[c] = 2.0f * sigmoid_f32(v * inv_hc);
                            }
                        }
                    }
                }
            }

            // Read up_w ONCE for all seq_len tokens!
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            #pragma omp for schedule(static)
            for (int db = 0; db < d_blk16; ++db) {
                const int d = db * 16;
                __m512 m_acc[8];
                for (int t = 0; t < seq_len; ++t) m_acc[t] = _mm512_setzero_ps();
                for (int c = 0; c < hc_count; ++c) {
                    const int row_base = c * hidden_size + d;
                    alignas(64) float up_buf[8][16];
                    for (int j = 0; j < 16; ++j) {
                        const int row = row_base + j;
                        float dots[8];
                        detail::q4_blk32_dot1_batch(
                            dots, low_f32,
                            up_w.qs.data() + static_cast<size_t>(row) * up_q_stride,
                            up_w.scales.data() + static_cast<size_t>(row) * up_s_stride,
                            seq_len, hc_lowrank
                        );
                        for (int t = 0; t < seq_len; ++t) up_buf[t][j] = dots[t];
                    }
                    for (int t = 0; t < seq_len; ++t) {
                        __m512 sig_v = detail::sigmoid_ps_fast(_mm512_load_ps(up_buf[t]));
                        __m512 norm_v = _mm512_loadu_ps(normed_f32 + static_cast<size_t>(t) * hc_hidden + row_base);
                        m_acc[t] = _mm512_fmadd_ps(sig_v, norm_v, m_acc[t]);
                    }
                }
                for (int t = 0; t < seq_len; ++t) {
                    _mm512_storeu_ps(mixed_out + static_cast<size_t>(t) * hidden_size + d, _mm512_mul_ps(m_acc[t], v_inv_hc));
                }
            }
        }
        return;
    }

    rms_norm_1plus_avx512(normed_f32, hyper_input, hc_norm_w, seq_len, hc_hidden, hidden_size, eps, false);
    #pragma omp parallel for schedule(static) collapse(2) num_threads(hc_decode_threads())
    for (int t = 0; t < seq_len; ++t) {
        for (int rb = 0; rb < low_blk4; ++rb) {
            const int r = rb * 4;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* lt = low_f32 + static_cast<size_t>(t) * hc_lowrank;
            __m128 dot4 = detail::q4_blk32_dot4_vec(
                nt,
                down_w.qs.data() + static_cast<size_t>(r + 0) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 0) * down_s_stride,
                down_w.qs.data() + static_cast<size_t>(r + 1) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 1) * down_s_stride,
                down_w.qs.data() + static_cast<size_t>(r + 2) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 2) * down_s_stride,
                down_w.qs.data() + static_cast<size_t>(r + 3) * down_q_stride, down_w.scales.data() + static_cast<size_t>(r + 3) * down_s_stride,
                hc_hidden
            );
            float vals[4];
            _mm_storeu_ps(vals, dot4);
            for (int j = 0; j < 4; ++j) lt[r + j] = silu_f32(vals[j] * inv_hc);
        }
    }

    if (inject_w_bf16 && inject_out) {
        convert_f32_to_bf16(normed_bf16, normed_f32, seq_len * hc_hidden);
        bf16_gemm_dpbf16(inject_out, normed_bf16, inject_w_bf16, seq_len, hc_hidden, hc_count);
        for (int i = 0; i < seq_len * hc_count; ++i) inject_out[i] = 2.0f * sigmoid_f32(inject_out[i] * inv_hc);
    }

    #pragma omp parallel for schedule(static) collapse(2) num_threads(hc_decode_threads())
    for (int t = 0; t < seq_len; ++t) {
        for (int db = 0; db < d_blk16; ++db) {
            const int d = db * 16;
            const float* lt = low_f32 + static_cast<size_t>(t) * hc_lowrank;
            const float* nt = normed_f32 + static_cast<size_t>(t) * hc_hidden;
            float* mt = mixed_out + static_cast<size_t>(t) * hidden_size;
            const __m512 v_inv_hc = _mm512_set1_ps(inv_hc);
            __m512 m_acc = _mm512_setzero_ps();
            for (int c = 0; c < hc_count; ++c) {
                const int row_base = c * hidden_size + d;
                __m512 up_v = detail::q4_blk32_dot16_vec(
                    lt,
                    up_w.qs.data() + static_cast<size_t>(row_base) * up_q_stride,
                    up_w.scales.data() + static_cast<size_t>(row_base) * up_s_stride,
                    hc_lowrank
                );
                __m512 sig_v = detail::sigmoid_ps_fast(up_v);
                __m512 norm_v = _mm512_loadu_ps(nt + row_base);
                m_acc = _mm512_fmadd_ps(sig_v, norm_v, m_acc);
            }
            _mm512_storeu_ps(mt + d, _mm512_mul_ps(m_acc, v_inv_hc));
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. Fused On-The-Fly AVX-512 Q4_K (4736 B/blk) & Q8_0 (8704 B/blk) GEMV/GEMM
// ---------------------------------------------------------------------------

namespace detail {

#if defined(__AVX512F__) && defined(__AVX512BW__)
/// Quantize x[0..in_dim) into per-32-element group int16 (15-bit precision, err ~3e-5),
/// storing group scales x_sc[g], group sums x_sum[g], and zero-padded int16 values x_q[cols_padded].
static inline void quantize_x_groups_i16(
    int16_t* x_q,
    float* x_sc,
    float* x_sum,
    float* x_q4_bias,
    const float* x,
    int in_dim,
    int cols_padded
) {
    const int num_groups = cols_padded / Q4NX_GRP_SIZE;
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512 v_max_i16 = _mm512_set1_ps(32767.0f);
    const __m512 v_min_i16 = _mm512_set1_ps(-32767.0f);

    for (int g = 0; g < num_groups; ++g) {
        const int base = g * Q4NX_GRP_SIZE;
        const int valid = std::max(0, std::min(Q4NX_GRP_SIZE, in_dim - base));
        int16_t* dst = x_q + base;

        if (valid == 0) {
            x_sc[g] = 0.0f;
            if (x_sum) x_sum[g] = 0.0f;
            if (x_q4_bias) x_q4_bias[g] = 0.0f;
            std::memset(dst, 0, Q4NX_GRP_SIZE * sizeof(int16_t));
            continue;
        }

        if (valid == Q4NX_GRP_SIZE) {
            __m512 v0 = _mm512_loadu_ps(x + base);
            __m512 v1 = _mm512_loadu_ps(x + base + 16);
            float sum = 0.0f;
            if (x_sum || x_q4_bias) {
                sum = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
                if (x_sum) x_sum[g] = sum;
            }
            __m512 amax_v = _mm512_max_ps(_mm512_and_ps(v0, v_sign_mask),
                                          _mm512_and_ps(v1, v_sign_mask));
            float max_abs = _mm512_reduce_max_ps(amax_v);
            if (max_abs == 0.0f) {
                x_sc[g] = 0.0f;
                if (x_q4_bias) x_q4_bias[g] = 0.0f;
                std::memset(dst, 0, Q4NX_GRP_SIZE * sizeof(int16_t));
            } else {
                const float sc = max_abs * (1.0f / 32767.0f);
                x_sc[g] = sc;
                __m512 inv_sc = _mm512_set1_ps(32767.0f / max_abs);
                __m512i qi0 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v0, inv_sc), v_min_i16), v_max_i16));
                __m512i qi1 = _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(v1, inv_sc), v_min_i16), v_max_i16));
                if (x_q4_bias) {
                    int32_t q_sum = _mm512_reduce_add_epi32(_mm512_add_epi32(qi0, qi1));
                    // Residual sum correction for unsigned 4-bit nibbles (mean = 7.5):
                    // eliminates the DC bias term 7.5 * sum_c(x[c] - sc * x_q[c]).
                    x_q4_bias[g] = 7.5f * (sum - sc * static_cast<float>(q_sum));
                }
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst),      _mm512_cvtepi32_epi16(qi0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), _mm512_cvtepi32_epi16(qi1));
            }
        } else {
            float max_abs = 0.0f;
            float sum = 0.0f;
            for (int i = 0; i < valid; ++i) {
                float v = x[base + i];
                sum += v;
                float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
            if (x_sum) x_sum[g] = sum;
            if (max_abs == 0.0f) {
                x_sc[g] = 0.0f;
                if (x_q4_bias) x_q4_bias[g] = 0.0f;
                std::memset(dst, 0, Q4NX_GRP_SIZE * sizeof(int16_t));
            } else {
                const float sc = max_abs * (1.0f / 32767.0f);
                x_sc[g] = sc;
                const float inv_sc = 32767.0f / max_abs;
                int32_t q_sum = 0;
                for (int i = 0; i < valid; ++i) {
                    float q = std::round(x[base + i] * inv_sc);
                    q = std::max(-32767.0f, std::min(32767.0f, q));
                    int16_t qi = static_cast<int16_t>(q);
                    dst[i] = qi;
                    q_sum += qi;
                }
                for (int i = valid; i < Q4NX_GRP_SIZE; ++i) dst[i] = 0;
                if (x_q4_bias) {
                    x_q4_bias[g] = 7.5f * (sum - sc * static_cast<float>(q_sum));
                }
            }
        }
    }
}

static inline __m512i dp_i16_add(__m512i acc, __m512i a, __m512i b) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, a, b);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b));
#endif
}
#endif  // __AVX512F__ && __AVX512BW__

}  // namespace detail

/// Fast AVX-512 on-the-fly dequantized Q4_K GEMV matching FLM's 32x256 (4736 B) block layout:
///   [0..255]     uint8_t  s8[8][32]   (group scale multipliers)
///   [256..511]   uint8_t  m8[8][32]   (group min multipliers)
///   [512..4607]  uint8_t  qs[256][16] (col-major nibbles: lo -> row 2b, hi -> row 2b+1)
///   [4608..4671] uint16_t S_u16[32]   (BF16 row super-scales)
///   [4672..4735] uint16_t M_u16[32]   (BF16 row super-mins)
///
/// Uses per-group 15-bit int16 activation quantization + vpmaddwd (_mm512_madd_epi16)
/// to process 64 weights (2 columns x 32 rows) per pair of integer MACs with ~1e-5 accuracy.
inline void q4k_gemv_avx512(
    float* y,
    const float* x,
    const uint8_t* w_data,
    int in_dim,
    int out_dim,
    int cols_padded = 0
) {
    if (in_dim <= 0 || out_dim <= 0) return;
    if (cols_padded <= 0) {
        cols_padded = ((in_dim + Q4NX_COL_BLK - 1) / Q4NX_COL_BLK) * Q4NX_COL_BLK;
    }
    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = cols_padded / Q4NX_COL_BLK;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    // Zero-alloc stack buffers for typical Qwen4 dims (cols_padded <= 8192)
    static constexpr int STACK_COLS = 8192;
    alignas(64) int16_t stack_xq[STACK_COLS];
    alignas(64) float stack_xsc[STACK_COLS / Q4NX_GRP_SIZE];
    alignas(64) float stack_xsum[STACK_COLS / Q4NX_GRP_SIZE];
    alignas(64) float stack_xbias[STACK_COLS / Q4NX_GRP_SIZE];
    std::vector<int16_t> heap_xq;
    std::vector<float> heap_xsc, heap_xsum, heap_xbias;

    int16_t* x_q = stack_xq;
    float* x_sc = stack_xsc;
    float* x_sum_arr = stack_xsum;
    float* x_bias_arr = stack_xbias;
    const int total_groups = cols_padded / Q4NX_GRP_SIZE;
    if (cols_padded > STACK_COLS) {
        heap_xq.resize(cols_padded);
        heap_xsc.resize(total_groups);
        heap_xsum.resize(total_groups);
        heap_xbias.resize(total_groups);
        x_q = heap_xq.data();
        x_sc = heap_xsc.data();
        x_sum_arr = heap_xsum.data();
        x_bias_arr = heap_xbias.data();
    }
    detail::quantize_x_groups_i16(x_q, x_sc, x_sum_arr, x_bias_arr, x, in_dim, cols_padded);
    const int32_t* x_pairs = reinterpret_cast<const int32_t*>(x_q);

    const __m256i mask_0f_256 = _mm256_set1_epi8(0x0F);
    const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

    #pragma omp parallel for schedule(static) if (row_blocks >= 4 && static_cast<int64_t>(out_dim) * in_dim >= 65536)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const int r_base = rb * Q4NX_ROW_BLK;
        const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);

        __m512 acc_lo = _mm512_setzero_ps();  // rows 0..15
        __m512 acc_hi = _mm512_setzero_ps();  // rows 16..31

        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q4K_BLK_BYTES;
            const int c_base = cb * Q4NX_COL_BLK;
            const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
            if (c_valid == 0) continue;

            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + 256;
            const uint8_t* qs = blk + 512;
            const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
            const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

            const __m512 S_lo = detail::load_bf16x16_to_f32(S_u16);
            const __m512 S_hi = detail::load_bf16x16_to_f32(S_u16 + 16);
            const __m512 M_lo = detail::load_bf16x16_to_f32(M_u16);
            const __m512 M_hi = detail::load_bf16x16_to_f32(M_u16 + 16);

            for (int g = 0; g < 8; ++g) {
                const int gc_start = g * Q4NX_GRP_SIZE;
                const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                if (gc_start >= gc_end) break;

                const int grp_idx = cb * 8 + g;
                const int32_t* xp = x_pairs + grp_idx * (Q4NX_GRP_SIZE / 2);
                const int pair_count = (gc_end - gc_start + 1) / 2;

                __m512i qe0 = _mm512_setzero_si512();
                __m512i qo0 = _mm512_setzero_si512();
                __m512i qe1 = _mm512_setzero_si512();
                __m512i qo1 = _mm512_setzero_si512();

                const uint8_t* qptr = qs + static_cast<size_t>(gc_start) * 16;
                int p = 0;
                for (; p + 2 <= pair_count; p += 2) {
                    // Pair 0 (columns 2p, 2p+1)
                    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr));
                    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + 16));
                    __m256i ua = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(a0, a1)),
                                                         _mm_unpackhi_epi8(a0, a1), 1);
                    __m512i wea = _mm512_cvtepu8_epi16(_mm256_and_si256(ua, mask_0f_256));
                    __m512i woa = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(ua, 4), mask_0f_256));
                    __m512i vxa = _mm512_set1_epi32(xp[p]);
                    qe0 = detail::dp_i16_add(qe0, wea, vxa);
                    qo0 = detail::dp_i16_add(qo0, woa, vxa);

                    // Pair 1 (columns 2p+2, 2p+3)
                    __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + 32));
                    __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + 48));
                    __m256i ub = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(b0, b1)),
                                                         _mm_unpackhi_epi8(b0, b1), 1);
                    __m512i web = _mm512_cvtepu8_epi16(_mm256_and_si256(ub, mask_0f_256));
                    __m512i wob = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(ub, 4), mask_0f_256));
                    __m512i vxb = _mm512_set1_epi32(xp[p + 1]);
                    qe1 = detail::dp_i16_add(qe1, web, vxb);
                    qo1 = detail::dp_i16_add(qo1, wob, vxb);

                    qptr += 64;
                }
                qe0 = _mm512_add_epi32(qe0, qe1);
                qo0 = _mm512_add_epi32(qo0, qo1);
                for (; p < pair_count; ++p) {
                    __m128i a0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr));
                    __m128i a1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + 16));
                    __m256i ua = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi8(a0, a1)),
                                                         _mm_unpackhi_epi8(a0, a1), 1);
                    __m512i wea = _mm512_cvtepu8_epi16(_mm256_and_si256(ua, mask_0f_256));
                    __m512i woa = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16(ua, 4), mask_0f_256));
                    __m512i vxa = _mm512_set1_epi32(xp[p]);
                    qe0 = detail::dp_i16_add(qe0, wea, vxa);
                    qo0 = detail::dp_i16_add(qo0, woa, vxa);
                    qptr += 32;
                }

                __m512 fe = _mm512_cvtepi32_ps(qe0);
                __m512 fo = _mm512_cvtepi32_ps(qo0);
                __m512 qacc_lo = _mm512_permutex2var_ps(fe, idx_lo, fo);
                __m512 qacc_hi = _mm512_permutex2var_ps(fe, idx_hi, fo);

                const uint8_t* sg = s8 + g * Q4NX_ROW_BLK;
                const uint8_t* mg = m8 + g * Q4NX_ROW_BLK;
                __m512 sg_lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg))));
                __m512 sg_hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg + 16))));
                __m512 mg_lo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg))));
                __m512 mg_hi = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg + 16))));

                __m512 vx_sc   = _mm512_set1_ps(x_sc[grp_idx]);
                __m512 vx_bias = _mm512_set1_ps(x_bias_arr[grp_idx]);
                __m512 vx_sum  = _mm512_set1_ps(x_sum_arr[grp_idx]);
                __m512 qf_lo   = _mm512_fmadd_ps(vx_sc, qacc_lo, vx_bias);
                __m512 qf_hi   = _mm512_fmadd_ps(vx_sc, qacc_hi, vx_bias);
                acc_lo = _mm512_fmadd_ps(_mm512_mul_ps(S_lo, sg_lo), qf_lo,
                                         _mm512_fmadd_ps(_mm512_mul_ps(M_lo, mg_lo), vx_sum, acc_lo));
                acc_hi = _mm512_fmadd_ps(_mm512_mul_ps(S_hi, sg_hi), qf_hi,
                                         _mm512_fmadd_ps(_mm512_mul_ps(M_hi, mg_hi), vx_sum, acc_hi));
            }
        }

        if (r_count == 32) {
            _mm512_storeu_ps(y + r_base,      acc_lo);
            _mm512_storeu_ps(y + r_base + 16, acc_hi);
        } else {
            if (r_count >= 16) {
                _mm512_storeu_ps(y + r_base, acc_lo);
                if (r_count > 16) {
                    const __mmask16 m = static_cast<__mmask16>((1u << (r_count - 16)) - 1u);
                    _mm512_mask_storeu_ps(y + r_base + 16, m, acc_hi);
                }
            } else {
                const __mmask16 m = static_cast<__mmask16>((1u << r_count) - 1u);
                _mm512_mask_storeu_ps(y + r_base, m, acc_lo);
            }
        }
    }
#else
    #pragma omp parallel for schedule(static) if (row_blocks >= 4)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const int r_base = rb * Q4NX_ROW_BLK;
        const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);
        float acc[Q4NX_ROW_BLK] = {};

        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q4K_BLK_BYTES;
            const int c_base = cb * Q4NX_COL_BLK;
            const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
            if (c_valid == 0) continue;

            const uint8_t* s8 = blk;
            const uint8_t* m8 = blk + 256;
            const uint8_t* qs = blk + 512;
            const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
            const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

            float S_f[Q4NX_ROW_BLK], M_f[Q4NX_ROW_BLK];
            for (int r = 0; r < Q4NX_ROW_BLK; ++r) {
                S_f[r] = bf16_to_f32(S_u16[r]);
                M_f[r] = bf16_to_f32(M_u16[r]);
            }

            for (int g = 0; g < 8; ++g) {
                const int gc_start = g * Q4NX_GRP_SIZE;
                const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                if (gc_start >= gc_end) break;

                float qacc[Q4NX_ROW_BLK] = {};
                float x_sum = 0.0f;
                for (int c = gc_start; c < gc_end; ++c) {
                    const float xc = x[c_base + c];
                    x_sum += xc;
                    const uint8_t* qcol = qs + static_cast<size_t>(c) * 16;
                    for (int b = 0; b < 16; ++b) {
                        uint8_t byte = qcol[b];
                        qacc[2 * b]     += xc * static_cast<float>(byte & 0x0Fu);
                        qacc[2 * b + 1] += xc * static_cast<float>(byte >> 4);
                    }
                }
                const uint8_t* sg = s8 + g * Q4NX_ROW_BLK;
                const uint8_t* mg = m8 + g * Q4NX_ROW_BLK;
                for (int r = 0; r < r_count; ++r) {
                    acc[r] += (S_f[r] * static_cast<float>(sg[r])) * qacc[r] +
                              (M_f[r] * static_cast<float>(mg[r])) * x_sum;
                }
            }
        }
        for (int r = 0; r < r_count; ++r) y[r_base + r] = acc[r];
    }
#endif
}

/// Multi-token Q4_K GEMM (dispatches to q4k_gemv_avx512 for seq_len == 1).
inline void q4k_gemm_avx512(
    float* y,
    const float* x,
    const uint8_t* w_data,
    int seq_len,
    int in_dim,
    int out_dim,
    int cols_padded = 0
) {
    if (seq_len <= 0 || in_dim <= 0 || out_dim <= 0) return;
    if (seq_len == 1) {
        q4k_gemv_avx512(y, x, w_data, in_dim, out_dim, cols_padded);
        return;
    }
    if (cols_padded <= 0) {
        cols_padded = ((in_dim + Q4NX_COL_BLK - 1) / Q4NX_COL_BLK) * Q4NX_COL_BLK;
    }
    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = cols_padded / Q4NX_COL_BLK;

#if defined(__AVX512F__)
    const __m128i mask_0f_128 = _mm_set1_epi8(0x0F);
    const __m512i idx_lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i idx_hi = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

    // Process 2 tokens per weight load when seq_len >= 2 to amortize dequantization by 2x
    const int t_pairs = seq_len / 2;
    #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * row_blocks >= 4)
    for (int rb = 0; rb < row_blocks; ++rb) {
        for (int tp = 0; tp < t_pairs; ++tp) {
            const int t0 = tp * 2;
            const int t1 = t0 + 1;
            const float* x0 = x + static_cast<size_t>(t0) * in_dim;
            const float* x1 = x + static_cast<size_t>(t1) * in_dim;
            const int r_base = rb * Q4NX_ROW_BLK;
            const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);

            __m512 acc0_lo = _mm512_setzero_ps(), acc0_hi = _mm512_setzero_ps();
            __m512 acc1_lo = _mm512_setzero_ps(), acc1_hi = _mm512_setzero_ps();

            for (int cb = 0; cb < col_blocks; ++cb) {
                const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q4K_BLK_BYTES;
                const int c_base = cb * Q4NX_COL_BLK;
                const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
                if (c_valid == 0) continue;

                const uint8_t* s8 = blk;
                const uint8_t* m8 = blk + 256;
                const uint8_t* qs = blk + 512;
                const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
                const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

                const __m512 S_lo = detail::load_bf16x16_to_f32(S_u16);
                const __m512 S_hi = detail::load_bf16x16_to_f32(S_u16 + 16);
                const __m512 M_lo = detail::load_bf16x16_to_f32(M_u16);
                const __m512 M_hi = detail::load_bf16x16_to_f32(M_u16 + 16);

                for (int g = 0; g < 8; ++g) {
                    const int gc_start = g * Q4NX_GRP_SIZE;
                    const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                    if (gc_start >= gc_end) break;

                    __m512 q0e = _mm512_setzero_ps(), q0o = _mm512_setzero_ps();
                    __m512 q1e = _mm512_setzero_ps(), q1o = _mm512_setzero_ps();
                    float xs0 = 0.0f, xs1 = 0.0f;

                    for (int c = gc_start; c < gc_end; ++c) {
                        const float v0 = x0[c_base + c];
                        const float v1 = x1[c_base + c];
                        xs0 += v0;
                        xs1 += v1;
                        __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + static_cast<size_t>(c) * 16));
                        __m512 fe = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(q16, mask_0f_128)));
                        __m512 fo = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f_128)));
                        __m512 vx0 = _mm512_set1_ps(v0);
                        __m512 vx1 = _mm512_set1_ps(v1);
                        q0e = _mm512_fmadd_ps(vx0, fe, q0e);
                        q0o = _mm512_fmadd_ps(vx0, fo, q0o);
                        q1e = _mm512_fmadd_ps(vx1, fe, q1e);
                        q1o = _mm512_fmadd_ps(vx1, fo, q1o);
                    }

                    const uint8_t* sg = s8 + g * Q4NX_ROW_BLK;
                    const uint8_t* mg = m8 + g * Q4NX_ROW_BLK;
                    __m512 eff_s_lo = _mm512_mul_ps(S_lo, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg)))));
                    __m512 eff_s_hi = _mm512_mul_ps(S_hi, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sg + 16)))));
                    __m512 eff_m_lo = _mm512_mul_ps(M_lo, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg)))));
                    __m512 eff_m_hi = _mm512_mul_ps(M_hi, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mg + 16)))));

                    acc0_lo = _mm512_fmadd_ps(eff_s_lo, _mm512_permutex2var_ps(q0e, idx_lo, q0o),
                                              _mm512_fmadd_ps(eff_m_lo, _mm512_set1_ps(xs0), acc0_lo));
                    acc0_hi = _mm512_fmadd_ps(eff_s_hi, _mm512_permutex2var_ps(q0e, idx_hi, q0o),
                                              _mm512_fmadd_ps(eff_m_hi, _mm512_set1_ps(xs0), acc0_hi));
                    acc1_lo = _mm512_fmadd_ps(eff_s_lo, _mm512_permutex2var_ps(q1e, idx_lo, q1o),
                                              _mm512_fmadd_ps(eff_m_lo, _mm512_set1_ps(xs1), acc1_lo));
                    acc1_hi = _mm512_fmadd_ps(eff_s_hi, _mm512_permutex2var_ps(q1e, idx_hi, q1o),
                                              _mm512_fmadd_ps(eff_m_hi, _mm512_set1_ps(xs1), acc1_hi));
                }
            }

            float* y0 = y + static_cast<size_t>(t0) * out_dim + r_base;
            float* y1 = y + static_cast<size_t>(t1) * out_dim + r_base;
            if (r_count == 32) {
                _mm512_storeu_ps(y0, acc0_lo); _mm512_storeu_ps(y0 + 16, acc0_hi);
                _mm512_storeu_ps(y1, acc1_lo); _mm512_storeu_ps(y1 + 16, acc1_hi);
            } else if (r_count >= 16) {
                _mm512_storeu_ps(y0, acc0_lo);
                _mm512_storeu_ps(y1, acc1_lo);
                if (r_count > 16) {
                    const __mmask16 m = static_cast<__mmask16>((1u << (r_count - 16)) - 1u);
                    _mm512_mask_storeu_ps(y0 + 16, m, acc0_hi);
                    _mm512_mask_storeu_ps(y1 + 16, m, acc1_hi);
                }
            } else {
                const __mmask16 m = static_cast<__mmask16>((1u << r_count) - 1u);
                _mm512_mask_storeu_ps(y0, m, acc0_lo);
                _mm512_mask_storeu_ps(y1, m, acc1_lo);
            }
        }
    }
    if (seq_len & 1) {
        const int t = seq_len - 1;
        q4k_gemv_avx512(y + static_cast<size_t>(t) * out_dim,
                        x + static_cast<size_t>(t) * in_dim,
                        w_data, in_dim, out_dim, cols_padded);
    }
#else
    for (int t = 0; t < seq_len; ++t) {
        q4k_gemv_avx512(y + static_cast<size_t>(t) * out_dim,
                        x + static_cast<size_t>(t) * in_dim,
                        w_data, in_dim, out_dim, cols_padded);
    }
#endif
}

/// Fast AVX-512 on-the-fly dequantized Q8_0 GEMV matching FLM's 32x256 (8704 B) block layout:
///   [0..511]    uint16_t sc_u16[8][32]  (BF16 per-group, per-row scales)
///   [512..8703] int8_t   qs[256][32]    (col-major signed int8 quants, rows 0..31)
///
/// Uses per-group 15-bit int16 activation quantization + vpmaddwd (_mm512_madd_epi16)
/// to process 64 int8 weights (2 columns x 32 rows) in 10 SIMD instructions with ~1e-5 accuracy.
inline void q80_gemv_avx512(
    float* y,
    const float* x,
    const uint8_t* w_data,
    int in_dim,
    int out_dim,
    int cols_padded = 0
) {
    if (in_dim <= 0 || out_dim <= 0) return;
    if (cols_padded <= 0) {
        cols_padded = ((in_dim + Q4NX_COL_BLK - 1) / Q4NX_COL_BLK) * Q4NX_COL_BLK;
    }
    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = cols_padded / Q4NX_COL_BLK;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    static constexpr int STACK_COLS = 8192;
    alignas(64) int16_t stack_xq[STACK_COLS];
    alignas(64) float stack_xsc[STACK_COLS / Q4NX_GRP_SIZE];
    std::vector<int16_t> heap_xq;
    std::vector<float> heap_xsc;

    int16_t* x_q = stack_xq;
    float* x_sc = stack_xsc;
    const int total_groups = cols_padded / Q4NX_GRP_SIZE;
    if (cols_padded > STACK_COLS) {
        heap_xq.resize(cols_padded);
        heap_xsc.resize(total_groups);
        x_q = heap_xq.data();
        x_sc = heap_xsc.data();
    }
    detail::quantize_x_groups_i16(x_q, x_sc, nullptr, nullptr, x, in_dim, cols_padded);
    const int32_t* x_pairs = reinterpret_cast<const int32_t*>(x_q);

    #pragma omp parallel for schedule(static) if (row_blocks >= 4 && static_cast<int64_t>(out_dim) * in_dim >= 65536)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const int r_base = rb * Q4NX_ROW_BLK;
        const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);

        __m512 acc_lo = _mm512_setzero_ps();  // rows 0..15
        __m512 acc_hi = _mm512_setzero_ps();  // rows 16..31

        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q80_BLK_BYTES;
            const int c_base = cb * Q4NX_COL_BLK;
            const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
            if (c_valid == 0) continue;

            const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);

            for (int g = 0; g < 8; ++g) {
                const int gc_start = g * Q4NX_GRP_SIZE;
                const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                if (gc_start >= gc_end) break;

                const int grp_idx = cb * 8 + g;
                const int32_t* xp = x_pairs + grp_idx * (Q4NX_GRP_SIZE / 2);
                const int pair_count = (gc_end - gc_start + 1) / 2;

                // ql holds rows [0..7, 16..23], qh holds rows [8..15, 24..31]
                // due to 128-bit lane-wise _mm256_unpacklo/hi_epi8.
                __m512i ql0 = _mm512_setzero_si512();
                __m512i qh0 = _mm512_setzero_si512();
                __m512i ql1 = _mm512_setzero_si512();
                __m512i qh1 = _mm512_setzero_si512();

                const int8_t* qptr = qs + static_cast<size_t>(gc_start) * Q4NX_ROW_BLK;
                int p = 0;
                for (; p + 2 <= pair_count; p += 2) {
                    __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr));
                    __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr + 32));
                    __m512i vxa = _mm512_set1_epi32(xp[p]);
                    ql0 = detail::dp_i16_add(ql0, _mm512_cvtepi8_epi16(_mm256_unpacklo_epi8(c0, c1)), vxa);
                    qh0 = detail::dp_i16_add(qh0, _mm512_cvtepi8_epi16(_mm256_unpackhi_epi8(c0, c1)), vxa);

                    __m256i c2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr + 64));
                    __m256i c3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr + 96));
                    __m512i vxb = _mm512_set1_epi32(xp[p + 1]);
                    ql1 = detail::dp_i16_add(ql1, _mm512_cvtepi8_epi16(_mm256_unpacklo_epi8(c2, c3)), vxb);
                    qh1 = detail::dp_i16_add(qh1, _mm512_cvtepi8_epi16(_mm256_unpackhi_epi8(c2, c3)), vxb);

                    qptr += 128;
                }
                ql0 = _mm512_add_epi32(ql0, ql1);
                qh0 = _mm512_add_epi32(qh0, qh1);
                for (; p < pair_count; ++p) {
                    __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr));
                    __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qptr + 32));
                    __m512i vxa = _mm512_set1_epi32(xp[p]);
                    ql0 = detail::dp_i16_add(ql0, _mm512_cvtepi8_epi16(_mm256_unpacklo_epi8(c0, c1)), vxa);
                    qh0 = detail::dp_i16_add(qh0, _mm512_cvtepi8_epi16(_mm256_unpackhi_epi8(c0, c1)), vxa);
                    qptr += 64;
                }

                // Restore natural row order [0..15] and [16..31] in 2 single-cycle shuffles
                __m512 q_0_15  = _mm512_cvtepi32_ps(_mm512_shuffle_i64x2(ql0, qh0, 0x44));
                __m512 q_16_31 = _mm512_cvtepi32_ps(_mm512_shuffle_i64x2(ql0, qh0, 0xEE));

                const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                __m512 vx_sc = _mm512_set1_ps(x_sc[grp_idx]);
                acc_lo = _mm512_fmadd_ps(_mm512_mul_ps(detail::load_bf16x16_to_f32(scg),      vx_sc), q_0_15,  acc_lo);
                acc_hi = _mm512_fmadd_ps(_mm512_mul_ps(detail::load_bf16x16_to_f32(scg + 16), vx_sc), q_16_31, acc_hi);
            }
        }

        if (r_count == 32) {
            _mm512_storeu_ps(y + r_base,      acc_lo);
            _mm512_storeu_ps(y + r_base + 16, acc_hi);
        } else if (r_count >= 16) {
            _mm512_storeu_ps(y + r_base, acc_lo);
            if (r_count > 16) {
                const __mmask16 m = static_cast<__mmask16>((1u << (r_count - 16)) - 1u);
                _mm512_mask_storeu_ps(y + r_base + 16, m, acc_hi);
            }
        } else {
            const __mmask16 m = static_cast<__mmask16>((1u << r_count) - 1u);
            _mm512_mask_storeu_ps(y + r_base, m, acc_lo);
        }
    }
#else
    #pragma omp parallel for schedule(static) if (row_blocks >= 4)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const int r_base = rb * Q4NX_ROW_BLK;
        const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);
        float acc[Q4NX_ROW_BLK] = {};

        for (int cb = 0; cb < col_blocks; ++cb) {
            const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q80_BLK_BYTES;
            const int c_base = cb * Q4NX_COL_BLK;
            const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
            if (c_valid == 0) continue;

            const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);

            for (int g = 0; g < 8; ++g) {
                const int gc_start = g * Q4NX_GRP_SIZE;
                const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                if (gc_start >= gc_end) break;

                float qacc[Q4NX_ROW_BLK] = {};
                for (int c = gc_start; c < gc_end; ++c) {
                    const float xc = x[c_base + c];
                    const int8_t* qcol = qs + static_cast<size_t>(c) * Q4NX_ROW_BLK;
                    for (int r = 0; r < r_count; ++r) {
                        qacc[r] += xc * static_cast<float>(qcol[r]);
                    }
                }
                const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                for (int r = 0; r < r_count; ++r) {
                    acc[r] += bf16_to_f32(scg[r]) * qacc[r];
                }
            }
        }
        for (int r = 0; r < r_count; ++r) y[r_base + r] = acc[r];
    }
#endif
}

/// Multi-token Q8_0 GEMM (dispatches to q80_gemv_avx512 for seq_len == 1).
inline void q80_gemm_avx512(
    float* y,
    const float* x,
    const uint8_t* w_data,
    int seq_len,
    int in_dim,
    int out_dim,
    int cols_padded = 0
) {
    if (seq_len <= 0 || in_dim <= 0 || out_dim <= 0) return;
    if (seq_len == 1) {
        q80_gemv_avx512(y, x, w_data, in_dim, out_dim, cols_padded);
        return;
    }
    if (cols_padded <= 0) {
        cols_padded = ((in_dim + Q4NX_COL_BLK - 1) / Q4NX_COL_BLK) * Q4NX_COL_BLK;
    }
    const int row_blocks = (out_dim + Q4NX_ROW_BLK - 1) / Q4NX_ROW_BLK;
    const int col_blocks = cols_padded / Q4NX_COL_BLK;

#if defined(__AVX512F__)
    const int t_pairs = seq_len / 2;
    #pragma omp parallel for schedule(static) collapse(2) if (static_cast<int64_t>(seq_len) * row_blocks >= 4)
    for (int rb = 0; rb < row_blocks; ++rb) {
        for (int tp = 0; tp < t_pairs; ++tp) {
            const int t0 = tp * 2;
            const int t1 = t0 + 1;
            const float* x0 = x + static_cast<size_t>(t0) * in_dim;
            const float* x1 = x + static_cast<size_t>(t1) * in_dim;
            const int r_base = rb * Q4NX_ROW_BLK;
            const int r_count = std::min(Q4NX_ROW_BLK, out_dim - r_base);

            __m512 acc0_lo = _mm512_setzero_ps(), acc0_hi = _mm512_setzero_ps();
            __m512 acc1_lo = _mm512_setzero_ps(), acc1_hi = _mm512_setzero_ps();

            for (int cb = 0; cb < col_blocks; ++cb) {
                const uint8_t* blk = w_data + (static_cast<size_t>(rb) * col_blocks + cb) * Q80_BLK_BYTES;
                const int c_base = cb * Q4NX_COL_BLK;
                const int c_valid = std::max(0, std::min(Q4NX_COL_BLK, in_dim - c_base));
                if (c_valid == 0) continue;

                const uint16_t* sc_u16 = reinterpret_cast<const uint16_t*>(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);

                for (int g = 0; g < 8; ++g) {
                    const int gc_start = g * Q4NX_GRP_SIZE;
                    const int gc_end = std::min(gc_start + Q4NX_GRP_SIZE, c_valid);
                    if (gc_start >= gc_end) break;

                    __m512 q0l = _mm512_setzero_ps(), q0h = _mm512_setzero_ps();
                    __m512 q1l = _mm512_setzero_ps(), q1h = _mm512_setzero_ps();

                    for (int c = gc_start; c < gc_end; ++c) {
                        const int8_t* qc = qs + static_cast<size_t>(c) * Q4NX_ROW_BLK;
                        __m512 fl = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc))));
                        __m512 fh = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qc + 16))));
                        __m512 vx0 = _mm512_set1_ps(x0[c_base + c]);
                        __m512 vx1 = _mm512_set1_ps(x1[c_base + c]);
                        q0l = _mm512_fmadd_ps(vx0, fl, q0l);
                        q0h = _mm512_fmadd_ps(vx0, fh, q0h);
                        q1l = _mm512_fmadd_ps(vx1, fl, q1l);
                        q1h = _mm512_fmadd_ps(vx1, fh, q1h);
                    }

                    const uint16_t* scg = sc_u16 + g * Q4NX_ROW_BLK;
                    __m512 sc_lo = detail::load_bf16x16_to_f32(scg);
                    __m512 sc_hi = detail::load_bf16x16_to_f32(scg + 16);
                    acc0_lo = _mm512_fmadd_ps(sc_lo, q0l, acc0_lo);
                    acc0_hi = _mm512_fmadd_ps(sc_hi, q0h, acc0_hi);
                    acc1_lo = _mm512_fmadd_ps(sc_lo, q1l, acc1_lo);
                    acc1_hi = _mm512_fmadd_ps(sc_hi, q1h, acc1_hi);
                }
            }

            float* y0 = y + static_cast<size_t>(t0) * out_dim + r_base;
            float* y1 = y + static_cast<size_t>(t1) * out_dim + r_base;
            if (r_count == 32) {
                _mm512_storeu_ps(y0, acc0_lo); _mm512_storeu_ps(y0 + 16, acc0_hi);
                _mm512_storeu_ps(y1, acc1_lo); _mm512_storeu_ps(y1 + 16, acc1_hi);
            } else if (r_count >= 16) {
                _mm512_storeu_ps(y0, acc0_lo);
                _mm512_storeu_ps(y1, acc1_lo);
                if (r_count > 16) {
                    const __mmask16 m = static_cast<__mmask16>((1u << (r_count - 16)) - 1u);
                    _mm512_mask_storeu_ps(y0 + 16, m, acc0_hi);
                    _mm512_mask_storeu_ps(y1 + 16, m, acc1_hi);
                }
            } else {
                const __mmask16 m = static_cast<__mmask16>((1u << r_count) - 1u);
                _mm512_mask_storeu_ps(y0, m, acc0_lo);
                _mm512_mask_storeu_ps(y1, m, acc1_lo);
            }
        }
    }
    if (seq_len & 1) {
        const int t = seq_len - 1;
        q80_gemv_avx512(y + static_cast<size_t>(t) * out_dim,
                        x + static_cast<size_t>(t) * in_dim,
                        w_data, in_dim, out_dim, cols_padded);
    }
#else
    for (int t = 0; t < seq_len; ++t) {
        q80_gemv_avx512(y + static_cast<size_t>(t) * out_dim,
                        x + static_cast<size_t>(t) * in_dim,
                        w_data, in_dim, out_dim, cols_padded);
    }
#endif
}

}  // namespace qwen4_avx512
