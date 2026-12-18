// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_cpu.hpp
/// \brief host kernels of the Bonsai-8B engine (the host prefill, and the all-host reference build)
/// \note  Qwen3 math: RMSNorm rounds x * inv_rms to bf16 before the weight multiply; q/k norm runs
///        before RoPE; RoPE uses the bf16 cos/sin of the YaRN table (times its attention factor).
///        Every fp32 -> bf16 store rounds to nearest even. The 1-bit matmul reads the package's
///        block layout directly (bonsai_model_def.hpp), so host and array read the same bytes.
#ifndef __BONSAI_CPU_HPP__
#define __BONSAI_CPU_HPP__

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "typedef.hpp"
#include "bonsai_model_def.hpp"

namespace bonsai_cpu {

inline __m512 load_bf16x16(const bf16* p) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

/// @brief 16 fp32 -> 16 bf16, round to nearest even (no NaNs reach here)
inline __m256i rne_bf16x16(__m512 v) {
    const __m512i u = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb);
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16));
}

inline void store_bf16x16(bf16* p, __m512 v) { _mm256_storeu_si256((__m256i*)p, rne_bf16x16(v)); }

inline float bf(const bf16& v) { return static_cast<float>(v); }

/// @brief dst[i] = bf16(a[i] + b[i]); n % 16 == 0
inline void residual_add(bf16* dst, const bf16* a, const bf16* b, size_t n) {
    const int64_t blocks = (int64_t)(n / 16);
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t i = 0; i < blocks; i++) {
        store_bf16x16(dst + i * 16, _mm512_add_ps(load_bf16x16(a + i * 16), load_bf16x16(b + i * 16)));
    }
}

/// @brief Qwen3RMSNorm of one row: y = bf16(w * bf16(x * inv_rms)); n % 16 == 0
inline void rms_norm_row(bf16* y, const bf16* x, const bf16* w, int n, float eps) {
    __m512 ss = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        const __m512 v = load_bf16x16(x + i);
        ss = _mm512_fmadd_ps(v, v, ss);
    }
    const float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / (float)n + eps);
    const __m512 inv_v = _mm512_set1_ps(inv);
    for (int i = 0; i < n; i += 16) {
        const __m256i normed = rne_bf16x16(_mm512_mul_ps(load_bf16x16(x + i), inv_v));
        const __m512 nf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(normed), 16));
        store_bf16x16(y + i, _mm512_mul_ps(load_bf16x16(w + i), nf));
    }
}

inline void rms_norm(bf16* y, const bf16* x, const bf16* w, int D, int L, float eps) {
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        rms_norm_row(y + (size_t)l * D, x + (size_t)l * D, w, D, eps);
    }
}

/// @brief per-head q/k norm, then RoPE (rotate_half pairs j, j + DH/2) with bf16 cos/sin
inline void norm_rope_head(bf16* h, const bf16* norm_w, const bf16* cs, const bf16* sn, int DH, float eps) {
    alignas(64) bf16 normed[256];
    rms_norm_row(normed, h, norm_w, DH, eps);
    const int half = DH / 2;
    for (int i = 0; i < half; i += 16) {
        const __m512 a = load_bf16x16(normed + i);
        const __m512 b = load_bf16x16(normed + half + i);
        const __m512 c = load_bf16x16(cs + i);
        const __m512 s = load_bf16x16(sn + i);
        store_bf16x16(h + i, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
        store_bf16x16(h + half + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
    }
}

/// @brief SwiGLU on the interleaved up|gate output: hid = bf16(bf16(silu(gate)) * up)
inline void glu(bf16* hid, const bf16* upgate, int L, int I, int slab) {
    const int64_t total = (int64_t)L * I;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t t = 0; t < total; t += 16) {
        const int64_t l = t / I;
        const int j = (int)(t % I);
        const bf16* row = upgate + (size_t)l * 2 * I;
        const bf16* up = row + (size_t)(j / slab) * 2 * slab + j % slab;
        const bf16* gate = up + slab;
        float g[16];
        float u[16];
        for (int e = 0; e < 16; e++) {
            const float gv = bf(gate[e]);
            g[e] = bf(bonsai::to_bf16_rne(gv / (1.0f + std::exp(-gv))));
            u[e] = bf(up[e]);
        }
        store_bf16x16(hid + t, _mm512_mul_ps(_mm512_loadu_ps(g), _mm512_loadu_ps(u)));
    }
}

// ---------------------------------------------------------------------------
// 1-bit matmul. A block covers 32 rows x 256 columns (bonsai_model_def.hpp):
//   bytes 0..127     fp16 d[g][r], g = 0..1 (columns 128 g ..), r = 0..31
//   bytes 128..1151  uint32 words[p * 8 + g * 4 + q]; bit 4 i + j = sign of row 8 q + i,
//                    column 128 g + 4 p + j; 1 = +d
// and the blocks of a matrix sit at (band / 2) * col_blocks * 2 + col_block * 2 + band % 2.
// ---------------------------------------------------------------------------

inline const u8* q1_block(const u8* w, int band, int cblk, int col_blocks) {
    const size_t index = (size_t)(band / 2) * col_blocks * 2 + (size_t)cblk * 2 + (band % 2);
    return w + index * bonsai::Q1_BLOCK_BYTES;
}

/// @brief one block as fp32, column major: panel[k * 32 + r] = weight of row r, column k
inline void q1_panel(float* panel, const u8* blk) {
    const __m256i* d16 = (const __m256i*)blk;
    __m512 pos[2][2];
    __m512 neg[2][2];
    for (int g = 0; g < 2; g++) {
        for (int h = 0; h < 2; h++) {
            pos[g][h] = _mm512_cvtph_ps(_mm256_loadu_si256(d16 + g * 2 + h));
            neg[g][h] = _mm512_sub_ps(_mm512_setzero_ps(), pos[g][h]);
        }
    }
    const uint32_t* words = (const uint32_t*)(blk + 128);
    const __m512i words_lo = _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i words_hi = _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2);
    const __m512i nibble = _mm512_set_epi32(28, 24, 20, 16, 12, 8, 4, 0, 28, 24, 20, 16, 12, 8, 4, 0);
    const __m512i one = _mm512_set1_epi32(1);
    for (int p = 0; p < 32; p++) {
        for (int g = 0; g < 2; g++) {
            const __m512i four = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)(words + p * 8 + g * 4)));
            const __m512i lo = _mm512_permutexvar_epi32(words_lo, four);
            const __m512i hi = _mm512_permutexvar_epi32(words_hi, four);
            for (int j = 0; j < 4; j++) {
                const __m512i shift = _mm512_add_epi32(nibble, _mm512_set1_epi32(j));
                const __mmask16 m_lo = _mm512_test_epi32_mask(_mm512_srlv_epi32(lo, shift), one);
                const __mmask16 m_hi = _mm512_test_epi32_mask(_mm512_srlv_epi32(hi, shift), one);
                float* col = panel + (size_t)(128 * g + 4 * p + j) * 32;
                _mm512_store_ps(col, _mm512_mask_blend_ps(m_lo, neg[g][0], pos[g][0]));
                _mm512_store_ps(col + 16, _mm512_mask_blend_ps(m_hi, neg[g][1], pos[g][1]));
            }
        }
    }
}

/// @brief acc[r][0..31] += sum_k x[r][k] * panel[k][0..31] for LB rows of x (fp32, stride xs)
template <int LB>
inline void q1_panel_rows(float* acc_rows, const float* panel, const float* x, size_t xs) {
    __m512 acc[LB][2];
    for (int r = 0; r < LB; r++) {
        acc[r][0] = _mm512_loadu_ps(acc_rows + r * 32);
        acc[r][1] = _mm512_loadu_ps(acc_rows + r * 32 + 16);
    }
    for (int k = 0; k < bonsai::Q1_COLS; k++) {
        const __m512 w0 = _mm512_load_ps(panel + k * 32);
        const __m512 w1 = _mm512_load_ps(panel + k * 32 + 16);
        for (int r = 0; r < LB; r++) {
            const __m512 xv = _mm512_set1_ps(x[r * xs + k]);
            acc[r][0] = _mm512_fmadd_ps(xv, w0, acc[r][0]);
            acc[r][1] = _mm512_fmadd_ps(xv, w1, acc[r][1]);
        }
    }
    for (int r = 0; r < LB; r++) {
        _mm512_storeu_ps(acc_rows + r * 32, acc[r][0]);
        _mm512_storeu_ps(acc_rows + r * 32 + 16, acc[r][1]);
    }
}

inline void q1_rows_any(int lb, float* acc_rows, const float* panel, const float* x, size_t xs) {
    switch (lb) {
        case 8: q1_panel_rows<8>(acc_rows, panel, x, xs); break;
        case 7: q1_panel_rows<7>(acc_rows, panel, x, xs); break;
        case 6: q1_panel_rows<6>(acc_rows, panel, x, xs); break;
        case 5: q1_panel_rows<5>(acc_rows, panel, x, xs); break;
        case 4: q1_panel_rows<4>(acc_rows, panel, x, xs); break;
        case 3: q1_panel_rows<3>(acc_rows, panel, x, xs); break;
        case 2: q1_panel_rows<2>(acc_rows, panel, x, xs); break;
        default: q1_panel_rows<1>(acc_rows, panel, x, xs); break;
    }
}

/// @brief scratch that only grows, one per thread (no heap traffic per call)
inline std::vector<float>& thread_scratch(int which) {
    static thread_local std::vector<float> s[2];
    return s[which];
}

/// @brief one 32-row band of y = x W^T: every column block, every row of x
inline void q1_band(bf16* y, size_t y_stride, const u8* w, const float* xf, int L, int K, int band) {
    std::vector<float>& panel_v = thread_scratch(0);
    std::vector<float>& acc_v = thread_scratch(1);
    if (panel_v.size() < 256 * 32 + 16) panel_v.resize(256 * 32 + 16);
    if (acc_v.size() < (size_t)L * 32) acc_v.resize((size_t)L * 32);
    float* panel = (float*)(((uintptr_t)panel_v.data() + 63) & ~(uintptr_t)63);
    float* acc = acc_v.data();
    std::memset(acc, 0, (size_t)L * 32 * sizeof(float));
    const int col_blocks = K / bonsai::Q1_COLS;
    for (int c = 0; c < col_blocks; c++) {
        q1_panel(panel, q1_block(w, band, c, col_blocks));
        for (int l0 = 0; l0 < L; l0 += 8) {
            q1_rows_any(std::min(8, L - l0), acc + (size_t)l0 * 32, panel,
                        xf + (size_t)l0 * K + (size_t)c * bonsai::Q1_COLS, (size_t)K);
        }
    }
    for (int l = 0; l < L; l++) {
        bf16* out = y + (size_t)l * y_stride + (size_t)band * 32;
        store_bf16x16(out, _mm512_loadu_ps(acc + (size_t)l * 32));
        store_bf16x16(out + 16, _mm512_loadu_ps(acc + (size_t)l * 32 + 16));
    }
}

/// @brief y[l][0, N) = x[l] W^T for the N x K 1-bit matrix at w; y rows are y_stride apart
inline void q1_matmul(bf16* y, size_t y_stride, const u8* w, const bf16* x, int L, int K, int N) {
    static thread_local std::vector<float> xf;
    if (xf.size() < (size_t)L * K) xf.resize((size_t)L * K);
    float* xp = xf.data();
    const int64_t n16 = (int64_t)L * K / 16;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(static)
    for (int64_t i = 0; i < n16; i++) {
        _mm512_storeu_ps(xp + i * 16, load_bf16x16(x + i * 16));
    }
    const int bands = N / bonsai::Q1_ROWS;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(dynamic, 1)
    for (int b = 0; b < bands; b++) {
        q1_band(y, y_stride, w, xp, L, K, b);
    }
}

/// @brief causal GQA attention of L new rows against a cache of rows [0, L_begin + L)
/// @param k_cache, v_cache  row r of kv head h at [r * kv_stride + h * DH]
/// @param q, out            row l, head h at [l * q_stride + h * DH] and [l * o_stride + h * DH]
/// @note  fp32 scores, softmax and P.V; one flat parallel loop over (row, head)
inline void attention(bf16* out, size_t o_stride, const bf16* q, size_t q_stride, const bf16* k_cache,
                      const bf16* v_cache, int L, int L_begin, int num_heads, int num_kv_heads, int DH,
                      size_t kv_stride, float scale) {
    const int groups = num_heads / num_kv_heads;
    const int64_t total = (int64_t)L * num_heads;
    #pragma omp parallel for num_threads(bonsai::host_threads()) schedule(dynamic, 4)
    for (int64_t t = 0; t < total; t++) {
        const int l = (int)(t / num_heads);
        const int h = (int)(t % num_heads);
        const int kv_len = L_begin + l + 1;
        const int kvh = h / groups;
        static thread_local std::vector<float> scores;
        if (scores.size() < (size_t)kv_len) scores.resize(kv_len);
        alignas(64) float acc[256];
        const bf16* qh = q + (size_t)l * q_stride + (size_t)h * DH;
        float mx = -3.0e38f;
        for (int r = 0; r < kv_len; r++) {
            const bf16* kr = k_cache + (size_t)r * kv_stride + (size_t)kvh * DH;
            __m512 s = _mm512_setzero_ps();
            for (int d = 0; d < DH; d += 16) s = _mm512_fmadd_ps(load_bf16x16(qh + d), load_bf16x16(kr + d), s);
            scores[r] = _mm512_reduce_add_ps(s) * scale;
            mx = std::max(mx, scores[r]);
        }
        float sum = 0.0f;
        for (int r = 0; r < kv_len; r++) {
            scores[r] = std::exp(scores[r] - mx);
            sum += scores[r];
        }
        for (int d = 0; d < DH; d++) acc[d] = 0.0f;
        for (int r = 0; r < kv_len; r++) {
            const __m512 p = _mm512_set1_ps(scores[r] / sum);
            const bf16* vr = v_cache + (size_t)r * kv_stride + (size_t)kvh * DH;
            for (int d = 0; d < DH; d += 16) {
                _mm512_store_ps(acc + d, _mm512_fmadd_ps(p, load_bf16x16(vr + d), _mm512_load_ps(acc + d)));
            }
        }
        bf16* oh = out + (size_t)l * o_stride + (size_t)h * DH;
        for (int d = 0; d < DH; d += 16) store_bf16x16(oh + d, _mm512_load_ps(acc + d));
    }
}

}  // namespace bonsai_cpu

#endif  // __BONSAI_CPU_HPP__
