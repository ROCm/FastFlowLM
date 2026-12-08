// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file gemma_host_attention.hpp
/// \brief gemma3 prefill attention on the host, for short prompts (README "Host attention for short prompts (P3)"): fp32 math,
///        causal mask plus the sliding window per token, output rounded half to even to bf16.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace gemma_npu_hattn {

constexpr int HEAD_DIM = 256;
constexpr int KV_HEADS = 4;
constexpr int Q_PER_KV = 2;
constexpr int ROW_BLOCK = 8;                    // query rows that share one pass over the keys
constexpr int QV = ROW_BLOCK * Q_PER_KV;        // query vectors of a block: 8 rows x the 2 query heads of a K/V head
constexpr int KEY_BLOCK = 16;                   // keys per fp32 vector

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/// e^x for x <= 0: x log2(e) = n + f with |f| <= 1/2, 2^f by its degree-6 series (relative error ~1e-7), times 2^n
inline __m512 exp_ps(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f));
    const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(t, n);
    __m512 p = _mm512_set1_ps(1.540353040e-4f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.333355815e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.618129108e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.550410866e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.402265070e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.931471806e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

/// One layer's attention. Row j of K/V head g is at kv + k_off[g / 2] + j * 512 + (g % 2) * 256 (the engine's K/V layout,
/// heads in pairs); query head h of prompt row r is at q + r * q_pitch + h * 256, and its output at the same place of `out`.
struct layer_io {
    const uint16_t* q;
    size_t q_pitch;
    uint16_t* out;
    size_t out_pitch;
    const uint16_t* kv;
    size_t k_off[2];
    size_t v_off[2];
    int rows;        // prompt rows
    int pos0;        // position of prompt row 0
    int key_begin;   // first key row held at kv (every key a row needs is in [key_begin, pos0 + rows))
    int window;      // 0: global; else a key j is seen by position p when p - j < window
    float scale;
};

/// first key position that position p sees
inline int first_key(const layer_io& io, int p) {
    return io.window ? std::max(io.key_begin, p - io.window + 1) : io.key_begin;
}

inline void attention(const layer_io& io, int threads) {
    const int ctx = io.pos0 + io.rows - io.key_begin;
    const int ctx16 = (ctx + KEY_BLOCK - 1) / KEY_BLOCK * KEY_BLOCK;

    // fp32 copies of the keys, transposed (kt[g][c][j], zero past ctx), and of the values (v32[g][j][c])
    std::vector<float> kt((size_t)KV_HEADS * HEAD_DIM * ctx16, 0.0f);
    std::vector<float> v32((size_t)KV_HEADS * ctx * HEAD_DIM);
    #pragma omp parallel for num_threads(threads)
    for (int gj = 0; gj < KV_HEADS * ctx; gj++) {
        const int g = gj / ctx;
        const int j = gj % ctx;
        const size_t row = (size_t)(io.key_begin + j) * 512 + (size_t)(g % 2) * HEAD_DIM;
        const uint16_t* krow = io.kv + io.k_off[g / 2] + row;
        const uint16_t* vrow = io.kv + io.v_off[g / 2] + row;
        float* ktg = kt.data() + (size_t)g * HEAD_DIM * ctx16;
        float* vd = v32.data() + ((size_t)g * ctx + j) * HEAD_DIM;
        for (int c = 0; c < HEAD_DIM; c++) {
            ktg[(size_t)c * ctx16 + j] = bf16_to_f32(krow[c]);
            vd[c] = bf16_to_f32(vrow[c]);
        }
    }

    const int blocks = (io.rows + ROW_BLOCK - 1) / ROW_BLOCK;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> s((size_t)QV * ctx16);
        std::vector<float> qv((size_t)QV * HEAD_DIM);
        #pragma omp for schedule(dynamic)
        for (int task = 0; task < KV_HEADS * blocks; task++) {
            const int g = task % KV_HEADS;
            const int r0 = (task / KV_HEADS) * ROW_BLOCK;
            const int nr = std::min(ROW_BLOCK, io.rows - r0);

            // query vector v = row r * 2 + head hh (query head 2 g + hh), pre-scaled; missing rows are zeros
            for (int v = 0; v < QV; v++) {
                const int r = v / Q_PER_KV;
                const int head = g * Q_PER_KV + v % Q_PER_KV;
                float* dst = qv.data() + (size_t)v * HEAD_DIM;
                if (r >= nr) { std::fill(dst, dst + HEAD_DIM, 0.0f); continue; }
                const uint16_t* src = io.q + (size_t)(r0 + r) * io.q_pitch + (size_t)head * HEAD_DIM;
                for (int c = 0; c < HEAD_DIM; c++) dst[c] = bf16_to_f32(src[c]) * io.scale;
            }

            // the keys this block sees, from a 16-aligned start
            const int j_lo = first_key(io, io.pos0 + r0) - io.key_begin;
            const int j_hi = io.pos0 + r0 + nr - io.key_begin;   // exclusive
            const int jb0 = j_lo / KEY_BLOCK * KEY_BLOCK;
            const int nkb = (j_hi - jb0 + KEY_BLOCK - 1) / KEY_BLOCK * KEY_BLOCK;
            const float* ktg = kt.data() + (size_t)g * HEAD_DIM * ctx16 + jb0;

            // scores: 16 keys at a time against all 16 query vectors (one key load feeds 16 FMAs)
            for (int kb = 0; kb < nkb; kb += KEY_BLOCK) {
                __m512 acc[QV];
                for (int v = 0; v < QV; v++) acc[v] = _mm512_setzero_ps();
                for (int c = 0; c < HEAD_DIM; c++) {
                    const __m512 k16 = _mm512_loadu_ps(ktg + (size_t)c * ctx16 + kb);
                    for (int v = 0; v < QV; v++) {
                        acc[v] = _mm512_fmadd_ps(_mm512_set1_ps(qv[(size_t)v * HEAD_DIM + c]), k16, acc[v]);
                    }
                }
                for (int v = 0; v < QV; v++) _mm512_storeu_ps(s.data() + (size_t)v * ctx16 + kb, acc[v]);
            }

            for (int v = 0; v < nr * Q_PER_KV; v++) {
                const int r = v / Q_PER_KV;
                const int head = g * Q_PER_KV + v % Q_PER_KV;
                const int p = io.pos0 + r0 + r;
                const int a = first_key(io, p) - io.key_begin - jb0;   // first key of this row, inclusive
                const int b = p - io.key_begin - jb0;                  // last key (the row itself), inclusive
                float* sv = s.data() + (size_t)v * ctx16;

                // softmax over [a, b]
                float mx = std::numeric_limits<float>::lowest();   // not -inf: the engine builds with -ffast-math (no infinities)
                for (int j = a; j <= b; j++) mx = std::max(mx, sv[j]);
                const __m512 vmx = _mm512_set1_ps(mx);
                __m512 vsum = _mm512_setzero_ps();
                for (int j = a; j <= b; j += KEY_BLOCK) {
                    const int left = b - j + 1;
                    const __mmask16 m = left >= KEY_BLOCK ? (__mmask16)0xFFFF : (__mmask16)((1u << left) - 1u);
                    const __m512 e = exp_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(m, sv + j), vmx));
                    _mm512_mask_storeu_ps(sv + j, m, e);
                    vsum = _mm512_add_ps(vsum, _mm512_maskz_mov_ps(m, e));
                }
                const float inv_sum = 1.0f / _mm512_reduce_add_ps(vsum);

                // out = sum_j p_j v_j / sum
                __m512 o[HEAD_DIM / 16];
                for (int c = 0; c < HEAD_DIM / 16; c++) o[c] = _mm512_setzero_ps();
                const float* vbase = v32.data() + ((size_t)g * ctx + jb0) * HEAD_DIM;
                for (int j = a; j <= b; j++) {
                    const __m512 pj = _mm512_set1_ps(sv[j]);
                    const float* vrow = vbase + (size_t)j * HEAD_DIM;
                    for (int c = 0; c < HEAD_DIM / 16; c++) o[c] = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vrow + 16 * c), o[c]);
                }
                uint16_t* dst = io.out + (size_t)(r0 + r) * io.out_pitch + (size_t)head * HEAD_DIM;
                alignas(64) float tmp[HEAD_DIM];
                const __m512 vinv = _mm512_set1_ps(inv_sum);
                for (int c = 0; c < HEAD_DIM / 16; c++) _mm512_store_ps(tmp + 16 * c, _mm512_mul_ps(o[c], vinv));
                for (int c = 0; c < HEAD_DIM; c++) dst[c] = f32_to_bf16_rne(tmp[c]);
            }
        }
    }
}

/// fp64 reference of one (row, query head) for the accuracy check: same inputs, same mask
inline void reference_row(const layer_io& io, int r, int head, double* out) {
    const int g = head / Q_PER_KV;
    const int p = io.pos0 + r;
    const int lo = first_key(io, p);
    const uint16_t* q = io.q + (size_t)r * io.q_pitch + (size_t)head * HEAD_DIM;
    std::vector<double> sc((size_t)(p - lo + 1));
    double mx = -1e300;
    for (int j = lo; j <= p; j++) {
        const uint16_t* k = io.kv + io.k_off[g / 2] + (size_t)j * 512 + (size_t)(g % 2) * HEAD_DIM;
        double d = 0.0;
        for (int c = 0; c < HEAD_DIM; c++) d += (double)bf16_to_f32(q[c]) * bf16_to_f32(k[c]);
        sc[j - lo] = d * io.scale;
        mx = std::max(mx, sc[j - lo]);
    }
    double sum = 0.0;
    for (auto& v : sc) { v = std::exp(v - mx); sum += v; }
    for (int c = 0; c < HEAD_DIM; c++) out[c] = 0.0;
    for (int j = lo; j <= p; j++) {
        const uint16_t* vr = io.kv + io.v_off[g / 2] + (size_t)j * 512 + (size_t)(g % 2) * HEAD_DIM;
        const double w = sc[j - lo] / sum;
        for (int c = 0; c < HEAD_DIM; c++) out[c] += w * bf16_to_f32(vr[c]);
    }
}

}  // namespace gemma_npu_hattn
