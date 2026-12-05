// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_vnni.hpp
/// \brief AVX-512BW + VNNI mixed-precision MoE expert engine (`Q3_A64` 3.50 bpw & `Q2_A32_256` 2.625 bpw)
///        plus `imatrix`-weighted MSE-ALS quantizers for Qwen4-35B-A3B (`q4m`).
///
/// Supports BOTH:
///   - Zero-copy mmap pointers into pre-quantized `.q3_a64` / `.q2_a32` tensors inside `model.q4nx`
///     (0 ms load time, 0 extra RAM copies, ~13-14 GiB total RAM for 16 GB laptops!), AND
///   - On-the-fly conversion from official FLM `Q4_K` routed expert blocks when running standard `model.q4nx`
///     on memory-constrained systems (or explicit `FLM_QWEN4_MOE_QUANT=q3|q2_hq|q2|q2_ultra`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace q4m {
namespace vnni {

static constexpr int MAX_BATCH = 8;
static constexpr size_t Q4K_BLK_BYTES = 4736;

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float silu_f32(float x) {
    const float c = std::max(-80.0f, std::min(80.0f, x));
    return x / (1.0f + std::exp(-c));
}

inline int host_moe_threads() {
    static const int n = [] {
        if (const char* env = std::getenv("FLM_QWEN4_MOE_THREADS")) {
            int v = std::atoi(env);
            if (v >= 1 && v <= 64) return v;
        }
#ifdef _OPENMP
        const int max_t = omp_get_max_threads();
        // Physical cores avoid SMT thrashing on memory-bound AVX-512 VNNI streams
        return std::max(1, std::min(max_t, (max_t >= 8) ? (max_t / 2) : max_t));
#else
        return 1;
#endif
    }();
    return n;
}

// ============================================================================
// Quantized activation vector (per-64 int8 + split-32 sums for Q3_A64 & Q2_A32)
// ============================================================================
struct QuantXGroup64I8 {
    static constexpr int MAX_GROUPS = 64;  // supports dim <= 4096
    alignas(64) int8_t q[MAX_GROUPS * 64];
    alignas(64) float sc[MAX_GROUPS];
    alignas(64) float sum_f[MAX_GROUPS];
    alignas(64) float sum_f0[MAX_GROUPS];  // elements [0..31]
    alignas(64) float sum_f1[MAX_GROUPS];  // elements [32..63]

    inline void quantize(const float* x, int dim) {
        const int n_grps = dim / 64;
        for (int g = 0; g < n_grps; ++g) {
            const float* xg = x + g * 64;
            float amax = 0.0f;
            float sf0 = 0.0f, sf1 = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = xg[i];
                const float av = std::fabs(v);
                if (av > amax) amax = av;
                sf0 += v;
            }
            for (int i = 32; i < 64; ++i) {
                const float v = xg[i];
                const float av = std::fabs(v);
                if (av > amax) amax = av;
                sf1 += v;
            }
            sum_f0[g] = sf0;
            sum_f1[g] = sf1;
            sum_f[g] = sf0 + sf1;
            const float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            sc[g] = s;
            int8_t* dst = q + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = static_cast<int>(std::lrintf(xg[i] * inv));
                dst[i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
        }
    }
};

// ============================================================================
// Asymmetric 3-bit Group-64 (`Q3_A64`, 28 bytes / 64 weights = 3.50 bpw)
// ============================================================================
#pragma pack(push, 1)
struct Q3A64Group {
    uint16_t scale_bf16;
    uint16_t min_bf16;
    uint8_t q_lo[16];  // bits 0..1: byte j holds w[j], w[j+16], w[j+32], w[j+48]
    uint64_t q_hi;     // bit 2 of 64 weights (directly usable as __mmask64!)
};
#pragma pack(pop)
static_assert(sizeof(Q3A64Group) == 28, "Q3A64Group must be 28 bytes (3.50 bpw)");

inline void quantize_row_q3_a64(Q3A64Group* dst, const float* row, int cols, const float* col_imp = nullptr) {
    const int n_grps = cols / 64;
    for (int g = 0; g < n_grps; ++g) {
        const float* x = row + g * 64;
        const float* w = (col_imp != nullptr) ? (col_imp + g * 64) : nullptr;
        float wmin = x[0], wmax = x[0];
        for (int i = 1; i < 64; ++i) {
            if (x[i] < wmin) wmin = x[i];
            if (x[i] > wmax) wmax = x[i];
        }
        float s = (wmax - wmin) / 7.0f;
        float a = wmin;
        if (w != nullptr && s > 1e-12f) {
            float W = 0.0f, wsum_x = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float wi = std::max(0.05f, w[i]);
                W += wi;
                wsum_x += wi * x[i];
            }
            const float mg = wsum_x / W;
            for (int it = 0; it < 4; ++it) {
                const float inv_s = 1.0f / s;
                float wsum_q = 0.0f;
                float qf[64];
                for (int i = 0; i < 64; ++i) {
                    int qi = static_cast<int>(std::lrintf((x[i] - a) * inv_s));
                    qi = std::max(0, std::min(7, qi));
                    qf[i] = static_cast<float>(qi);
                    wsum_q += std::max(0.05f, w[i]) * qf[i];
                }
                const float mq = wsum_q / W;
                float dq2 = 0.0f, dqg = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const float wi = std::max(0.05f, w[i]);
                    const float dq = qf[i] - mq;
                    dq2 += wi * dq * dq;
                    dqg += wi * dq * (x[i] - mg);
                }
                if (dq2 > 1e-6f && dqg > 0.0f) {
                    s = dqg / dq2;
                    a = mg - s * mq;
                } else {
                    break;
                }
            }
        }
        const uint16_t sc_b = f32_to_bf16_rne(std::max(0.0f, s));
        const uint16_t mn_b = f32_to_bf16_rne(a);
        const float sc_q = bf16_to_f32(sc_b);
        const float mn_q = bf16_to_f32(mn_b);
        const float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;

        uint8_t q[64];
        uint64_t hi = 0;
        for (int i = 0; i < 64; ++i) {
            int qi = static_cast<int>(std::lrintf((x[i] - mn_q) * inv_sc));
            qi = std::max(0, std::min(7, qi));
            q[i] = static_cast<uint8_t>(qi);
            if (qi & 4) hi |= (1ULL << i);
        }
        Q3A64Group& out = dst[g];
        out.scale_bf16 = sc_b;
        out.min_bf16 = mn_b;
        out.q_hi = hi;
        for (int j = 0; j < 16; ++j) {
            out.q_lo[j] = static_cast<uint8_t>(
                (q[j] & 3u) | ((q[j + 16] & 3u) << 2) | ((q[j + 32] & 3u) << 4) | ((q[j + 48] & 3u) << 6)
            );
        }
    }
}

// ============================================================================
// Asymmetric 2-bit Group-32 Super-Block (`Q2_A32_256`, 84 B / 256 w = 2.625 bpw)
// ============================================================================
#pragma pack(push, 1)
struct Q2A32SuperBlock {
    uint16_t super_s_bf16;
    uint16_t super_a_bf16;
    uint8_t sc[8];
    int8_t mn[8];
    uint8_t qs[64];
};
#pragma pack(pop)
static_assert(sizeof(Q2A32SuperBlock) == 84, "Q2A32SuperBlock must be 84 bytes (2.625 bpw)");

inline void quantize_row_q2_a32(Q2A32SuperBlock* dst, const float* row, int cols, const float* col_imp = nullptr) {
    const int n_sb = cols / 256;
    for (int b = 0; b < n_sb; ++b) {
        const float* x256 = row + b * 256;
        const float* w256 = (col_imp != nullptr) ? (col_imp + b * 256) : nullptr;
        float ss[8], aa[8];
        uint8_t q256[256];
        float max_s = 0.0f, max_abs_a = 0.0f;

        for (int k = 0; k < 8; ++k) {
            const float* g = x256 + k * 32;
            const float* wg = (w256 != nullptr) ? (w256 + k * 32) : nullptr;
#if defined(__AVX512F__)
            const __m512 v0 = _mm512_loadu_ps(g);
            const __m512 v1 = _mm512_loadu_ps(g + 16);
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_three = _mm512_set1_ps(3.0f);
            float mg = 0.0f, W_inv = 1.0f / 32.0f;
            __m512 wt0 = _mm512_set1_ps(1.0f), wt1 = _mm512_set1_ps(1.0f);
            if (wg != nullptr) {
                const __m512 v_floor = _mm512_set1_ps(0.05f);
                wt0 = _mm512_max_ps(v_floor, _mm512_loadu_ps(wg));
                wt1 = _mm512_max_ps(v_floor, _mm512_loadu_ps(wg + 16));
                W_inv = 1.0f / _mm512_reduce_add_ps(_mm512_add_ps(wt0, wt1));
                mg = _mm512_reduce_add_ps(_mm512_fmadd_ps(wt0, v0, _mm512_mul_ps(wt1, v1))) * W_inv;
            } else {
                mg = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1)) * W_inv;
            }
            const __m512 v_mg = _mm512_set1_ps(mg);
            const __m512 d0 = _mm512_sub_ps(v0, v_mg);
            const __m512 d1 = _mm512_sub_ps(v1, v_mg);
            const __m512 wd0 = _mm512_mul_ps(wt0, d0);
            const __m512 wd1 = _mm512_mul_ps(wt1, d1);
            const float var = _mm512_reduce_add_ps(_mm512_fmadd_ps(wd0, d0, _mm512_mul_ps(wd1, d1)));
            const float sd = std::sqrt(var * W_inv);
            float s = (sd > 1e-12f) ? (0.996f * sd) : 0.0f;
            float a = mg - 1.5f * s;
            const int n_iters = (wg != nullptr) ? 6 : 4;
            if (s > 0.0f) {
                for (int it = 0; it < n_iters; ++it) {
                    const __m512 v_invs = _mm512_set1_ps(1.0f / s);
                    const __m512 v_a = _mm512_set1_ps(a);
                    const __m512 q0 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                        _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(v0, v_a), v_invs), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                    const __m512 q1 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                        _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(v1, v_a), v_invs), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                    const float mq = (wg != nullptr)
                        ? (_mm512_reduce_add_ps(_mm512_fmadd_ps(wt0, q0, _mm512_mul_ps(wt1, q1))) * W_inv)
                        : (_mm512_reduce_add_ps(_mm512_add_ps(q0, q1)) * W_inv);
                    const __m512 v_mq = _mm512_set1_ps(mq);
                    const __m512 dq0 = _mm512_sub_ps(q0, v_mq);
                    const __m512 dq1 = _mm512_sub_ps(q1, v_mq);
                    const float dq2 = _mm512_reduce_add_ps(_mm512_fmadd_ps(_mm512_mul_ps(wt0, dq0), dq0, _mm512_mul_ps(_mm512_mul_ps(wt1, dq1), dq1)));
                    const float dqg = _mm512_reduce_add_ps(_mm512_fmadd_ps(dq0, wd0, _mm512_mul_ps(dq1, wd1)));
                    if (dq2 > 1e-6f && dqg > 0.0f) {
                        s = dqg / dq2;
                        a = mg - s * mq;
                    } else {
                        break;
                    }
                }
            }
#else
            float W = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                W += wi;
                sum += wi * g[i];
            }
            const float mg = sum / W;
            float var = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                const float d = g[i] - mg;
                var += wi * d * d;
            }
            const float sd = std::sqrt(var / W);
            float s = (sd > 1e-12f) ? (0.996f * sd) : 0.0f;
            float a = mg - 1.5f * s;
            const int n_iters = (wg != nullptr) ? 6 : 4;
            if (s > 0.0f) {
                for (int it = 0; it < n_iters; ++it) {
                    const float inv_s = 1.0f / s;
                    float sum_q = 0.0f;
                    uint8_t qt[32];
                    for (int i = 0; i < 32; ++i) {
                        const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                        int qi = std::max(0, std::min(3, static_cast<int>(std::lrintf((g[i] - a) * inv_s))));
                        qt[i] = static_cast<uint8_t>(qi);
                        sum_q += wi * static_cast<float>(qi);
                    }
                    const float mq = sum_q / W;
                    float dq2 = 0.0f, dqg = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                        const float dq = static_cast<float>(qt[i]) - mq;
                        dq2 += wi * dq * dq;
                        dqg += wi * dq * (g[i] - mg);
                    }
                    if (dq2 > 1e-6f && dqg > 0.0f) {
                        s = dqg / dq2;
                        a = mg - s * mq;
                    } else {
                        break;
                    }
                }
            }
#endif
            ss[k] = std::max(0.0f, s);
            aa[k] = a;
            if (ss[k] > max_s) max_s = ss[k];
            const float abs_a = std::fabs(aa[k]);
            if (abs_a > max_abs_a) max_abs_a = abs_a;
        }

        const uint16_t sup_s_b = f32_to_bf16_rne(max_s * (1.0f / 255.0f));
        const uint16_t sup_a_b = f32_to_bf16_rne(max_abs_a * (1.0f / 127.0f));
        const float sup_s = bf16_to_f32(sup_s_b);
        const float sup_a = bf16_to_f32(sup_a_b);
        const float inv_sup_s = (sup_s > 1e-12f) ? (1.0f / sup_s) : 0.0f;
        const float inv_sup_a = (sup_a > 1e-12f) ? (1.0f / sup_a) : 0.0f;

        Q2A32SuperBlock& out = dst[b];
        out.super_s_bf16 = sup_s_b;
        out.super_a_bf16 = sup_a_b;

        for (int k = 0; k < 8; ++k) {
            const int sqi = std::max(0, std::min(255, static_cast<int>(std::lrintf(ss[k] * inv_sup_s))));
            const int aqi = std::max(-127, std::min(127, static_cast<int>(std::lrintf(aa[k] * inv_sup_a))));
            out.sc[k] = static_cast<uint8_t>(sqi);
            out.mn[k] = static_cast<int8_t>(aqi);
            const float sq = sup_s * static_cast<float>(sqi);
            const float aq = sup_a * static_cast<float>(aqi);
            const float inv_sq = (sq > 1e-12f) ? (1.0f / sq) : 0.0f;
            const float* g = x256 + k * 32;
            uint8_t* qdst = q256 + k * 32;
#if defined(__AVX512F__)
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_three = _mm512_set1_ps(3.0f);
            const __m512 v_aq = _mm512_set1_ps(aq);
            const __m512 v_inv = _mm512_set1_ps(inv_sq);
            const __m512 q0 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(g), v_aq), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            const __m512 q1 = _mm512_min_ps(v_three, _mm512_max_ps(v_zero,
                _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(g + 16), v_aq), v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qdst), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(q0)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(qdst + 16), _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(q1)));
#else
            for (int i = 0; i < 32; ++i) {
                qdst[i] = static_cast<uint8_t>(std::max(0, std::min(3, static_cast<int>(std::lrintf((g[i] - aq) * inv_sq)))));
            }
#endif
        }
        for (int c = 0; c < 4; ++c) {
            const uint8_t* qc = q256 + c * 64;
            uint8_t* pdst = out.qs + c * 16;
            for (int j = 0; j < 16; ++j) {
                pdst[j] = static_cast<uint8_t>(
                    (qc[j] & 3u) | ((qc[j + 16] & 3u) << 2) | ((qc[j + 32] & 3u) << 4) | ((qc[j + 48] & 3u) << 6)
                );
            }
        }
    }
}

/// Decode one FLM Q4_K block (`32 rows x 256 cols`, 4736 B) into `tile[32][256]`.
inline void decode_flm_q4k_block(float tile[32][256], const uint8_t* blk) {
    const uint8_t* s8 = blk;
    const uint8_t* m8 = blk + 256;
    const uint8_t* qs = blk + 512;
    const uint16_t* S_u16 = reinterpret_cast<const uint16_t*>(blk + 4608);
    const uint16_t* M_u16 = reinterpret_cast<const uint16_t*>(blk + 4672);

    float S_f[32], M_f[32];
    for (int r = 0; r < 32; ++r) {
        S_f[r] = bf16_to_f32(S_u16[r]);
        M_f[r] = bf16_to_f32(M_u16[r]);
    }
    for (int g = 0; g < 8; ++g) {
        float d_g[32], dm_g[32];
        for (int r = 0; r < 32; ++r) {
            d_g[r]  = S_f[r] * static_cast<float>(s8[g * 32 + r]);
            dm_g[r] = M_f[r] * static_cast<float>(m8[g * 32 + r]);
        }
        const uint8_t* qs_g = qs + static_cast<size_t>(g) * 32 * 16;
        for (int k = 0; k < 32; ++k) {
            const uint8_t* qcol = qs_g + k * 16;
            const int col = g * 32 + k;
            for (int b = 0; b < 16; ++b) {
                const uint8_t packed = qcol[b];
                const int r0 = 2 * b;
                const int r1 = 2 * b + 1;
                tile[r0][col] = d_g[r0] * static_cast<float>(packed & 0x0Fu) + dm_g[r0];
                tile[r1][col] = d_g[r1] * static_cast<float>(packed >> 4) + dm_g[r1];
            }
        }
    }
}

inline void convert_flm_q4k_to_q3_a64(Q3A64Group* dst, const uint8_t* src, int rows, int cols, const float* col_imp = nullptr) {
    const int n_rb = rows / 32, n_cb = cols / 256, grps_per_row = cols / 64;
    alignas(64) float tile[32][256];
    for (int rb = 0; rb < n_rb; ++rb) {
        for (int cb = 0; cb < n_cb; ++cb) {
            decode_flm_q4k_block(tile, src + (static_cast<size_t>(rb) * n_cb + cb) * Q4K_BLK_BYTES);
            const float* imp_cb = (col_imp != nullptr) ? (col_imp + cb * 256) : nullptr;
            for (int r = 0; r < 32; ++r) {
                quantize_row_q3_a64(dst + static_cast<size_t>(rb * 32 + r) * grps_per_row + cb * 4, tile[r], 256, imp_cb);
            }
        }
    }
}

inline void convert_flm_q4k_to_q2_a32(Q2A32SuperBlock* dst, const uint8_t* src, int rows, int cols, const float* col_imp = nullptr) {
    const int n_rb = rows / 32, n_cb = cols / 256;
    alignas(64) float tile[32][256];
    for (int rb = 0; rb < n_rb; ++rb) {
        for (int cb = 0; cb < n_cb; ++cb) {
            decode_flm_q4k_block(tile, src + (static_cast<size_t>(rb) * n_cb + cb) * Q4K_BLK_BYTES);
            const float* imp_cb = (col_imp != nullptr) ? (col_imp + cb * 256) : nullptr;
            for (int r = 0; r < 32; ++r) {
                quantize_row_q2_a32(dst + static_cast<size_t>(rb * 32 + r) * n_cb + cb, tile[r], 256, imp_cb);
            }
        }
    }
}

// ============================================================================
// AVX-512BW + VNNI Row Evaluators (`Q3_A64` & `Q2_A32_256`)
// ============================================================================
template <int M_TOK>
inline void eval_q3_a64_row_vnni(float* out_m, const Q3A64Group* w_row, const QuantXGroup64I8* const xq[M_TOK], int cols) {
    const int n_grps = cols / 64;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(4);
    __m512 acc_v[M_TOK];
    float min_acc[M_TOK];
    for (int m = 0; m < M_TOK; ++m) { acc_v[m] = _mm512_setzero_ps(); min_acc[m] = 0.0f; }
    for (int g = 0; g < n_grps; ++g) {
        const Q3A64Group& grp = w_row[g];
        const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(grp.q_lo));
        const __m128i c0 = _mm_and_si128(v16, mask3);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
        const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
        const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
        __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
        w_u8 = _mm512_mask_add_epi8(w_u8, static_cast<__mmask64>(grp.q_hi), w_u8, v_four);
        const float sc_f = bf16_to_f32(grp.scale_bf16);
        const float mn_f = bf16_to_f32(grp.min_bf16);
        for (int m = 0; m < M_TOK; ++m) {
            const __m512i x_i8 = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
            const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
            acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), _mm512_set1_ps(sc_f * xq[m]->sc[g]), acc_v[m]);
            min_acc[m] += mn_f * xq[m]->sum_f[g];
        }
    }
    for (int m = 0; m < M_TOK; ++m) out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + min_acc[m];
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    for (int g = 0; g < n_grps; ++g) {
        const Q3A64Group& grp = w_row[g];
        const float sc_f = bf16_to_f32(grp.scale_bf16);
        const float mn_f = bf16_to_f32(grp.min_bf16);
        uint8_t w[64];
        for (int j = 0; j < 16; ++j) {
            w[j]      = (grp.q_lo[j] & 3u) | ((grp.q_hi >> j) & 1u ? 4u : 0u);
            w[j + 16] = ((grp.q_lo[j] >> 2) & 3u) | ((grp.q_hi >> (j + 16)) & 1u ? 4u : 0u);
            w[j + 32] = ((grp.q_lo[j] >> 4) & 3u) | ((grp.q_hi >> (j + 32)) & 1u ? 4u : 0u);
            w[j + 48] = ((grp.q_lo[j] >> 6) & 3u) | ((grp.q_hi >> (j + 48)) & 1u ? 4u : 0u);
        }
        for (int m = 0; m < M_TOK; ++m) {
            int32_t dot = 0;
            for (int i = 0; i < 64; ++i) dot += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
            out_m[m] += static_cast<float>(dot) * (sc_f * xq[m]->sc[g]) + mn_f * xq[m]->sum_f[g];
        }
    }
#endif
}

template <int M_TOK>
inline void eval_q2_a32_row_vnni(float* out_m, const Q2A32SuperBlock* w_row, const QuantXGroup64I8* const xq[M_TOK], int cols) {
    const int n_sb = cols / 256;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __mmask16 hi_half_mask = static_cast<__mmask16>(0xFF00);
    __m512 acc_v[M_TOK];
    float min_acc[M_TOK];
    for (int m = 0; m < M_TOK; ++m) { acc_v[m] = _mm512_setzero_ps(); min_acc[m] = 0.0f; }
    for (int b = 0; b < n_sb; ++b) {
        const Q2A32SuperBlock& sb = w_row[b];
        const float sup_s = bf16_to_f32(sb.super_s_bf16);
        const float sup_a = bf16_to_f32(sb.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
            const __m128i c0 = _mm_and_si128(v16, mask3);
            const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
            const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
            const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
            const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
            const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
            const __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
            const float s0 = sup_s * static_cast<float>(sb.sc[2 * c]);
            const float s1 = sup_s * static_cast<float>(sb.sc[2 * c + 1]);
            const float a0 = sup_a * static_cast<float>(sb.mn[2 * c]);
            const float a1 = sup_a * static_cast<float>(sb.mn[2 * c + 1]);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_load_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
                const float xsc = xq[m]->sc[g];
                const __m512 vsc = _mm512_mask_mov_ps(_mm512_set1_ps(s0 * xsc), hi_half_mask, _mm512_set1_ps(s1 * xsc));
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d16), vsc, acc_v[m]);
                min_acc[m] += a0 * xq[m]->sum_f0[g] + a1 * xq[m]->sum_f1[g];
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + min_acc[m];
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    for (int b = 0; b < n_sb; ++b) {
        const Q2A32SuperBlock& sb = w_row[b];
        const float sup_s = bf16_to_f32(sb.super_s_bf16);
        const float sup_a = bf16_to_f32(sb.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            const float s0 = sup_s * static_cast<float>(sb.sc[2 * c]);
            const float s1 = sup_s * static_cast<float>(sb.sc[2 * c + 1]);
            const float a0 = sup_a * static_cast<float>(sb.mn[2 * c]);
            const float a1 = sup_a * static_cast<float>(sb.mn[2 * c + 1]);
            uint8_t w[64];
            const uint8_t* p = sb.qs + c * 16;
            for (int j = 0; j < 16; ++j) {
                w[j] = p[j] & 3u;
                w[j + 16] = (p[j] >> 2) & 3u;
                w[j + 32] = (p[j] >> 4) & 3u;
                w[j + 48] = (p[j] >> 6) & 3u;
            }
            for (int m = 0; m < M_TOK; ++m) {
                int32_t d0 = 0, d1 = 0;
                for (int i = 0; i < 32; ++i) d0 += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
                for (int i = 32; i < 64; ++i) d1 += static_cast<int32_t>(w[i]) * static_cast<int32_t>(xq[m]->q[g * 64 + i]);
                const float xsc = xq[m]->sc[g];
                out_m[m] += static_cast<float>(d0) * (s0 * xsc) + a0 * xq[m]->sum_f0[g]
                          + static_cast<float>(d1) * (s1 * xsc) + a1 * xq[m]->sum_f1[g];
            }
        }
    }
#endif
}

// ============================================================================
// Unified Layer Host-MoE Container (zero-copy mmap OR owned on-the-fly vectors)
// ============================================================================
struct LayerHostMoe {
    bool up_is_q2 = false;
    bool down_is_q2 = false;
    // Non-owning view pointers (point either into mmap'd model.q4nx OR owned_* vectors below!)
    const Q3A64Group* up_q3 = nullptr;
    const Q3A64Group* gate_q3 = nullptr;
    const Q3A64Group* down_q3 = nullptr;
    const Q2A32SuperBlock* up_q2 = nullptr;
    const Q2A32SuperBlock* gate_q2 = nullptr;
    const Q2A32SuperBlock* down_q2 = nullptr;
    size_t up_stride_per_exp = 0;
    size_t dn_stride_per_exp = 0;

    // Owned storage (used ONLY when converting on-the-fly from Q4_K; empty for pre-quantized mmap!)
    std::vector<Q3A64Group> owned_up_q3, owned_gate_q3, owned_down_q3;
    std::vector<Q2A32SuperBlock> owned_up_q2, owned_gate_q2, owned_down_q2;

    bool valid() const {
        const bool ug_ok = up_is_q2 ? (up_q2 != nullptr && gate_q2 != nullptr) : (up_q3 != nullptr && gate_q3 != nullptr);
        const bool dn_ok = down_is_q2 ? (down_q2 != nullptr) : (down_q3 != nullptr);
        return ug_ok && dn_ok;
    }

    void bind_owned() {
        if (!owned_up_q3.empty()) up_q3 = owned_up_q3.data();
        if (!owned_gate_q3.empty()) gate_q3 = owned_gate_q3.data();
        if (!owned_down_q3.empty()) down_q3 = owned_down_q3.data();
        if (!owned_up_q2.empty()) up_q2 = owned_up_q2.data();
        if (!owned_gate_q2.empty()) gate_q2 = owned_gate_q2.data();
        if (!owned_down_q2.empty()) down_q2 = owned_down_q2.data();
    }
};

template <int M_TOK>
inline void eval_host_expert_m(
    const LayerHostMoe& exps,
    int eid,
    const QuantXGroup64I8* const xq_ptrs[M_TOK],
    const float* rws,
    const int* tok_ids,
    float* out_acc_thread,
    int D,
    int inter
) {
    alignas(64) float h_f32[M_TOK][512];  // inter == 512 on Qwen4-35B-A3B
    if (exps.up_is_q2) {
        const int d_sbs = D / 256;
        const Q2A32SuperBlock* u_base = exps.up_q2 + static_cast<size_t>(eid) * exps.up_stride_per_exp;
        const Q2A32SuperBlock* g_base = exps.gate_q2 + static_cast<size_t>(eid) * exps.up_stride_per_exp;
        for (int r = 0; r < inter; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_q2_a32_row_vnni<M_TOK>(u_m, u_base + static_cast<size_t>(r) * d_sbs, xq_ptrs, D);
            eval_q2_a32_row_vnni<M_TOK>(g_m, g_base + static_cast<size_t>(r) * d_sbs, xq_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[m][r] = u_m[m] * silu_f32(g_m[m]);
        }
    } else {
        const int d_grps = D / 64;
        const Q3A64Group* u_base = exps.up_q3 + static_cast<size_t>(eid) * exps.up_stride_per_exp;
        const Q3A64Group* g_base = exps.gate_q3 + static_cast<size_t>(eid) * exps.up_stride_per_exp;
        for (int r = 0; r < inter; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_q3_a64_row_vnni<M_TOK>(u_m, u_base + static_cast<size_t>(r) * d_grps, xq_ptrs, D);
            eval_q3_a64_row_vnni<M_TOK>(g_m, g_base + static_cast<size_t>(r) * d_grps, xq_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[m][r] = u_m[m] * silu_f32(g_m[m]);
        }
    }
    QuantXGroup64I8 hq[M_TOK];
    const QuantXGroup64I8* hq_ptrs[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        hq[m].quantize(h_f32[m], inter);
        hq_ptrs[m] = &hq[m];
    }
    if (exps.down_is_q2) {
        const int i_sbs = inter / 256;
        const Q2A32SuperBlock* d_base = exps.down_q2 + static_cast<size_t>(eid) * exps.dn_stride_per_exp;
        for (int r = 0; r < D; ++r) {
            float d_m[M_TOK];
            eval_q2_a32_row_vnni<M_TOK>(d_m, d_base + static_cast<size_t>(r) * i_sbs, hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) out_acc_thread[static_cast<size_t>(tok_ids[m]) * D + r] += rws[m] * d_m[m];
        }
    } else {
        const int i_grps = inter / 64;
        const Q3A64Group* d_base = exps.down_q3 + static_cast<size_t>(eid) * exps.dn_stride_per_exp;
        for (int r = 0; r < D; ++r) {
            float d_m[M_TOK];
            eval_q3_a64_row_vnni<M_TOK>(d_m, d_base + static_cast<size_t>(r) * i_grps, hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) out_acc_thread[static_cast<size_t>(tok_ids[m]) * D + r] += rws[m] * d_m[m];
        }
    }
}

/// Evaluate routed experts for a batch of T tokens (handles ANY T >= 1 in chunks of MAX_BATCH=8!),
/// grouping tokens by expert ID so each unique expert's weights are streamed from DRAM once.
/// `out` (`[T, D]`) is overwritten with the routed expert sum.
inline void eval_host_moe_batch(
    float* out,
    const float* X,
    const int* topk_ids,
    const float* topk_weights,
    const LayerHostMoe& exps,
    int T,
    int D,
    int inter,
    int num_experts,
    int top_k
) {
    std::memset(out, 0, static_cast<size_t>(T) * D * sizeof(float));
    if (T <= 0 || !exps.valid()) return;

    struct ExpertTask {
        int eid = 0;
        int count = 0;
        int toks[MAX_BATCH];
        float rws[MAX_BATCH];
    };

    const int n_threads = host_moe_threads();
    std::vector<int> eid_to_slot(num_experts, -1);
    std::vector<ExpertTask> tasks;
    std::vector<float> tls_acc;

    for (int t0 = 0; t0 < T; t0 += MAX_BATCH) {
        const int B = std::min(MAX_BATCH, T - t0);
        QuantXGroup64I8 xq[MAX_BATCH];
        for (int t = 0; t < B; ++t) xq[t].quantize(X + static_cast<size_t>(t0 + t) * D, D);

        std::fill(eid_to_slot.begin(), eid_to_slot.end(), -1);
        tasks.clear();
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < top_k; ++k) {
                const int eid = topk_ids[(t0 + t) * top_k + k];
                const float rw = topk_weights[(t0 + t) * top_k + k];
                int slot = eid_to_slot[eid];
                if (slot < 0) {
                    slot = static_cast<int>(tasks.size());
                    eid_to_slot[eid] = slot;
                    ExpertTask et;
                    et.eid = eid;
                    et.count = 0;
                    tasks.push_back(et);
                }
                auto& et = tasks[slot];
                et.toks[et.count] = t;
                et.rws[et.count] = rw;
                et.count++;
            }
        }
        tls_acc.assign(static_cast<size_t>(n_threads) * B * D, 0.0f);
        const int n_tasks = static_cast<int>(tasks.size());
        #pragma omp parallel num_threads(n_threads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            float* my_acc = tls_acc.data() + static_cast<size_t>(tid) * B * D;
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < n_tasks; ++ti) {
                const auto& task = tasks[ti];
                const QuantXGroup64I8* xptrs[MAX_BATCH];
                for (int m = 0; m < task.count; ++m) xptrs[m] = &xq[task.toks[m]];
                switch (task.count) {
                    case 1: eval_host_expert_m<1>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 2: eval_host_expert_m<2>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 3: eval_host_expert_m<3>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 4: eval_host_expert_m<4>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 5: eval_host_expert_m<5>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 6: eval_host_expert_m<6>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    case 7: eval_host_expert_m<7>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                    default: eval_host_expert_m<8>(exps, task.eid, xptrs, task.rws, task.toks, my_acc, D, inter); break;
                }
            }
        }
        float* out_blk = out + static_cast<size_t>(t0) * D;
        const int tot = B * D;
        for (int tid = 0; tid < n_threads; ++tid) {
            const float* src = tls_acc.data() + static_cast<size_t>(tid) * tot;
            for (int i = 0; i < tot; ++i) out_blk[i] += src[i];
        }
    }
}

/// Evaluate a range `[begin_k, end_k)` of top-K routed experts for ONE token (`T=1`) into `out[D]` (accumulated).
/// Used to overlap CPU routed experts with persistent NPU shared-expert phases in `npu_decode::moe`!
inline void eval_host_moe_single_range(
    float* out,
    const QuantXGroup64I8& xq,
    const int* topk_ids,
    const float* topk_weights,
    const LayerHostMoe& exps,
    int D,
    int inter,
    int begin_k,
    int end_k
) {
    if (begin_k >= end_k || !exps.valid()) return;
    const int n_threads = host_moe_threads();
    std::vector<float> tls(static_cast<size_t>(n_threads) * D, 0.0f);
    const QuantXGroup64I8* xptrs[1] = {&xq};
    #pragma omp parallel num_threads(n_threads)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        float* my_acc = tls.data() + static_cast<size_t>(tid) * D;
        #pragma omp for schedule(dynamic, 1)
        for (int k = begin_k; k < end_k; ++k) {
            const int tok0 = 0;
            const float rw = topk_weights[k];
            eval_host_expert_m<1>(exps, topk_ids[k], xptrs, &rw, &tok0, my_acc, D, inter);
        }
    }
    for (int tid = 0; tid < n_threads; ++tid) {
        const float* src = tls.data() + static_cast<size_t>(tid) * D;
        for (int d = 0; d < D; ++d) out[d] += src[d];
    }
}

}  // namespace vnni
}  // namespace q4m
