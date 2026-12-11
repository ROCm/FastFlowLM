// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_gemm.cpp
/// \brief Host matrix products (see the header).
#include "parakeet_tdt_gemm.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>

#include "parakeet_tdt_common.hpp"

namespace parakeet_tdt_cpu {

namespace {

constexpr int MT = 6;     // rows per tile: 6 x 4 vectors = 24 accumulators
constexpr int KB = 256;   // k per block (the panel's block stays in L1)
constexpr int MB = 96;    // rows per task

template <class T>
inline __m512 ldw(const T* p);
template <>
inline __m512 ldw<uint16_t>(const uint16_t* p) {
    return simd::load_bf16(p);
}
template <>
inline __m512 ldw<float>(const float* p) {
    return _mm512_loadu_ps(p);
}

inline __mmask16 col_mask(int ncols, int v) {
    const int left = ncols - 16 * v;
    if (left >= 16) return (__mmask16)0xFFFF;
    if (left <= 0) return (__mmask16)0;
    return (__mmask16)((1u << left) - 1);
}

/// rows [0, mt) of A (mt <= MT) times one panel (strips s, stride K * 16) over k in [k0, k1), into C's first ncols columns.
/// first: start from zero, else from C; bias (when given) is added after the sum.
template <class T>
inline void tile(const float* A, size_t lda, int mt, const T* s, int K, int k0, int k1, float* C, size_t ldc, int ncols, bool first,
                 const float* bias) {
    __mmask16 mk[4];
    for (int v = 0; v < 4; v++) mk[v] = col_mask(ncols, v);
    __m512 acc[MT][4];
    for (int i = 0; i < MT; i++)
        for (int v = 0; v < 4; v++)
            acc[i][v] = (first || i >= mt) ? _mm512_setzero_ps() : _mm512_maskz_loadu_ps(mk[v], C + (size_t)i * ldc + 16 * v);
    const float* a[MT];
    for (int i = 0; i < MT; i++) a[i] = A + (size_t)std::min(i, mt - 1) * lda;
    const T* s0 = s;
    const T* s1 = s + (size_t)K * 16;
    const T* s2 = s + (size_t)K * 32;
    const T* s3 = s + (size_t)K * 48;
    for (int k = k0; k < k1; k++) {
        const __m512 w0 = ldw(s0 + (size_t)k * 16);
        const __m512 w1 = ldw(s1 + (size_t)k * 16);
        const __m512 w2 = ldw(s2 + (size_t)k * 16);
        const __m512 w3 = ldw(s3 + (size_t)k * 16);
        for (int i = 0; i < MT; i++) {
            const __m512 b = _mm512_set1_ps(a[i][k]);
            acc[i][0] = _mm512_fmadd_ps(b, w0, acc[i][0]);
            acc[i][1] = _mm512_fmadd_ps(b, w1, acc[i][1]);
            acc[i][2] = _mm512_fmadd_ps(b, w2, acc[i][2]);
            acc[i][3] = _mm512_fmadd_ps(b, w3, acc[i][3]);
        }
    }
    for (int i = 0; i < mt; i++)
        for (int v = 0; v < 4; v++) {
            __m512 r = acc[i][v];
            if (bias) r = _mm512_add_ps(r, _mm512_maskz_loadu_ps(mk[v], bias + 16 * v));
            _mm512_mask_storeu_ps(C + (size_t)i * ldc + 16 * v, mk[v], r);
        }
}

}  // namespace

packed_bf16 pack_bf16(const uint16_t* B, size_t ldb, int N, int K) {
    packed_bf16 p;
    p.N = N;
    p.K = K;
    p.Np = round_up(N, PANEL);
    p.d.assign((size_t)p.Np * K, 0);
    const int strips = p.Np / 16;
#pragma omp parallel for num_threads(threads())
    for (int s = 0; s < strips; s++)
        for (int l = 0; l < 16; l++) {
            const int n = s * 16 + l;
            if (n >= N) continue;
            const uint16_t* row = B + (size_t)n * ldb;
            uint16_t* out = p.d.data() + (size_t)s * K * 16 + l;
            for (int k = 0; k < K; k++) out[(size_t)k * 16] = row[k];
        }
    return p;
}

void pack_f32(const float* B, size_t ldb, int N, int K, float* out) {
    const int strips = round_up(N, PANEL) / 16;
    for (int s = 0; s < strips; s++)
        for (int k = 0; k < K; k++) {
            float* o = out + ((size_t)s * K + k) * 16;
            for (int l = 0; l < 16; l++) {
                const int n = s * 16 + l;
                o[l] = n < N ? B[(size_t)n * ldb + k] : 0.f;
            }
        }
}

void pack_f32_t(const float* V, size_t ldv, int N, int K, float* out) {
    const int strips = round_up(N, PANEL) / 16;
    for (int s = 0; s < strips; s++)
        for (int k = 0; k < K; k++) {
            float* o = out + ((size_t)s * K + k) * 16;
            const float* v = V + (size_t)k * ldv + s * 16;
            const int left = std::min(16, N - s * 16);
            for (int l = 0; l < 16; l++) o[l] = l < left ? v[l] : 0.f;
        }
}

void gemm(const float* A, size_t lda, int M, const packed_bf16& B, const float* bias, float* C, size_t ldc) {
    const int K = B.K, N = B.N, panels = B.Np / PANEL;
    const int mblocks = (M + MB - 1) / MB;
    const int tasks = panels * mblocks;
#pragma omp parallel for num_threads(threads()) schedule(dynamic)
    for (int task = 0; task < tasks; task++) {
        const int p = task % panels, mb = task / panels;
        const int n0 = p * PANEL, ncols = std::min(PANEL, N - n0);
        const uint16_t* s = B.d.data() + (size_t)p * 4 * K * 16;
        const int m_end = std::min(M, (mb + 1) * MB);
        for (int k0 = 0; k0 < K; k0 += KB) {
            const int k1 = std::min(K, k0 + KB);
            const bool last = k1 == K;
            for (int m = mb * MB; m < m_end; m += MT)
                tile(A + (size_t)m * lda, lda, std::min(MT, m_end - m), s, K, k0, k1, C + (size_t)m * ldc + n0, ldc, ncols, k0 == 0,
                     last && bias ? bias + n0 : nullptr);
        }
    }
}

void gemm_f32_serial(const float* A, size_t lda, int M, const float* Bp, int K, int p0, int p1, float* C, size_t ldc) {
    for (int p = p0; p < p1; p++) {
        const float* s = Bp + (size_t)p * 4 * K * 16;
        float* c = C + (size_t)(p - p0) * PANEL;
        for (int m = 0; m < M; m += MT) tile(A + (size_t)m * lda, lda, std::min(MT, M - m), s, K, 0, K, c + (size_t)m * ldc, ldc, PANEL, true, nullptr);
    }
}

void gemv(const float* x, const packed_bf16& B, const float* bias, float* y) {
    const int K = B.K, N = B.N, panels = B.Np / PANEL;
    const bool par = (int64_t)B.Np * K >= (1 << 18);
#pragma omp parallel for num_threads(threads()) schedule(static) if (par)
    for (int p = 0; p < panels; p++) {
        const uint16_t* s = B.d.data() + (size_t)p * 4 * K * 16;
        const int n0 = p * PANEL, ncols = std::min(PANEL, N - n0);
        __m512 even[4], odd[4];
        for (int v = 0; v < 4; v++) even[v] = odd[v] = _mm512_setzero_ps();
        int k = 0;
        for (; k + 1 < K; k += 2) {
            const __m512 b0 = _mm512_set1_ps(x[k]), b1 = _mm512_set1_ps(x[k + 1]);
            for (int v = 0; v < 4; v++) {
                const uint16_t* sv = s + (size_t)v * K * 16;
                even[v] = _mm512_fmadd_ps(b0, simd::load_bf16(sv + (size_t)k * 16), even[v]);
                odd[v] = _mm512_fmadd_ps(b1, simd::load_bf16(sv + (size_t)(k + 1) * 16), odd[v]);
            }
        }
        if (k < K) {
            const __m512 b0 = _mm512_set1_ps(x[k]);
            for (int v = 0; v < 4; v++) even[v] = _mm512_fmadd_ps(b0, simd::load_bf16(s + (size_t)v * K * 16 + (size_t)k * 16), even[v]);
        }
        for (int v = 0; v < 4; v++) {
            const __mmask16 mk = col_mask(ncols, v);
            __m512 r = _mm512_add_ps(even[v], odd[v]);
            if (bias) r = _mm512_add_ps(r, _mm512_maskz_loadu_ps(mk, bias + n0 + 16 * v));
            _mm512_mask_storeu_ps(y + n0 + 16 * v, mk, r);
        }
    }
}

}  // namespace parakeet_tdt_cpu
