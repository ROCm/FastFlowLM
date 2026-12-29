// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_vnni.hpp
/// \brief AVX-512BW + VNNI mixed-precision MoE expert engine (`Q3_A32_256` 3.625 bpw & `Q2_A32_256` 2.625 bpw)
///        plus offline `imatrix`-weighted MSE-ALS quantizers for Qwen4-35B-A3B (`q4m`).
///
/// Zero-copy mmap view into pre-quantized `.q3_a32` / `.q2_a32` tensors inside `model.q4nx`
/// (0 ms conversion overhead, 0 extra RAM copies, ~14-17 GiB total RAM for 16-24 GB laptops).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

// Compiled with AVX-512BW + VNNI? Note: clang-cl defines both _MSC_VER and __clang__,
// so require __AVX512VNNI__ under clang/gcc and allow plain MSVC with /arch:AVX512.
#if defined(__AVX512F__) && defined(__AVX512BW__) && (defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__)))
#define Q4M_VNNI_AVX512 1
#else
#define Q4M_VNNI_AVX512 0
#endif

#include "qwen4_moe_iq_vnni.hpp"
#include "qwen4_moe_pool.hpp"

namespace q4m {
namespace vnni {

inline bool cpu_supports_avx512_vnni() {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    // Require XMM (1), YMM (2), opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7)
    if ((xcr0 & 0xE6ull) != 0xE6ull) return false;
    __cpuidex(info, 7, 0);
    const bool avx512f = (info[1] & (1 << 16)) != 0;
    const bool avx512bw = (info[1] & (1 << 30)) != 0;
    const bool avx512vnni = (info[2] & (1 << 11)) != 0;
    return avx512f && avx512bw && avx512vnni;
#elif defined(__x86_64__) || defined(_M_X64)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
}

inline void require_host_moe_cpu_support() {
#if Q4M_VNNI_AVX512
    if (!cpu_supports_avx512_vnni()) {
        throw std::runtime_error(
            "qwen4_moe: this CPU does not support AVX-512BW + AVX-512 VNNI required by the Host-MoE build");
    }
#endif
}

static constexpr int MAX_BATCH = 8;
static constexpr int MAX_INTER = 512;
static constexpr int EXPERT_TILE = 32;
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

// noinline: with -ffast-math, GCC vectorizes std::exp (libmvec) only in wider tile loops,
// rounding differently from scalar expf and making results depend on batch/chunk size.
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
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
// Quantized activation vector (per-64 int8 + split-32 sums for Q3_A32_256 & Q2_A32_256)
// ============================================================================
template <int MAX_G>
struct QuantXGroup64I8T {
    static constexpr int MAX_GROUPS = MAX_G;
    alignas(64) int8_t q[MAX_GROUPS * 64];
    float sc[MAX_GROUPS];
    float sum_f0[MAX_GROUPS];  // elements [0..31]
    float sum_f1[MAX_GROUPS];  // elements [32..63]

    inline void quantize(const float* x, int dim) {
        const int n_grps = dim / 64;
        for (int g = 0; g < n_grps; ++g) {
            const float* xg = x + g * 64;
#if defined(__AVX512F__)
            const __m512 v0 = _mm512_loadu_ps(xg);
            const __m512 v1 = _mm512_loadu_ps(xg + 16);
            const __m512 v2 = _mm512_loadu_ps(xg + 32);
            const __m512 v3 = _mm512_loadu_ps(xg + 48);
            const __m512 a01 = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
            const __m512 a23 = _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3));
            const float amax = _mm512_reduce_max_ps(_mm512_max_ps(a01, a23));
            const float sf0 = _mm512_reduce_add_ps(_mm512_add_ps(v0, v1));
            const float sf1 = _mm512_reduce_add_ps(_mm512_add_ps(v2, v3));
            sum_f0[g] = sf0;
            sum_f1[g] = sf1;
            const float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            sc[g] = s;
            const __m512 v_inv = _mm512_set1_ps(inv);
            const __m512 v_lo = _mm512_set1_ps(-127.0f);
            const __m512 v_hi = _mm512_set1_ps(127.0f);
            auto pack16 = [&](const __m512& v, int8_t* dst16) {
                const __m512 r = _mm512_min_ps(v_hi, _mm512_max_ps(v_lo,
                    _mm512_roundscale_ps(_mm512_mul_ps(v, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst16), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(r)));
            };
            int8_t* dst = q + g * 64;
            pack16(v0, dst);
            pack16(v1, dst + 16);
            pack16(v2, dst + 32);
            pack16(v3, dst + 48);
#else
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
            const float s = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
            sc[g] = s;
            int8_t* dst = q + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = static_cast<int>(std::lrintf(xg[i] * inv));
                dst[i] = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            }
#endif
        }
    }
};

using QuantXGroup64I8 = QuantXGroup64I8T<64>;              // supports dim <= 4096 (hidden state)
using QuantXInterI8 = QuantXGroup64I8T<MAX_INTER / 64>;    // supports inter <= 512 (640 B intermediate)

// ============================================================================
// Asymmetric 3-bit Group-32 Super-Block (`Q3_A32_256`, 116 B / 256 w = 3.625 bpw)
// ============================================================================
#pragma pack(push, 1)
struct Q3A32SuperBlock {
    uint16_t super_s_bf16;
    uint16_t super_a_bf16;
    uint8_t sc[8];
    int8_t mn[8];
    uint8_t qs[64];    // bits 0..1: 4 chunks x 16 bytes (same layout as Q2A32SuperBlock)
    uint64_t q_hi[4];  // bit 2 of each 64-weight chunk (directly usable as __mmask64!)
};
#pragma pack(pop)
static_assert(sizeof(Q3A32SuperBlock) == 116, "Q3A32SuperBlock must be 116 bytes (3.625 bpw)");

inline void quantize_row_q3_a32(Q3A32SuperBlock* dst, const float* row, int cols, const float* col_imp = nullptr) {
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
            float wmin = g[0], wmax = g[0];
            float W = 0.0f, wsum_x = 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (g[i] < wmin) wmin = g[i];
                if (g[i] > wmax) wmax = g[i];
                const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                W += wi;
                wsum_x += wi * g[i];
            }
            const float mg = wsum_x / W;
            float s = (wmax - wmin) / 7.0f;
            float a = wmin;
            if (s > 1e-12f) {
                for (int it = 0; it < 6; ++it) {
                    const float inv_s = 1.0f / s;
                    float sum_q = 0.0f;
                    uint8_t qt[32];
                    for (int i = 0; i < 32; ++i) {
                        const float wi = (wg != nullptr) ? std::max(0.05f, wg[i]) : 1.0f;
                        int qi = std::max(0, std::min(7, static_cast<int>(std::lrintf((g[i] - a) * inv_s))));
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
                    if (dq2 > 1e-6f && dqg > 1e-12f * dq2) {
                        s = dqg / dq2;
                        a = mg - s * mq;
                    } else {
                        break;
                    }
                }
            }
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

        Q3A32SuperBlock& out = dst[b];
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
            for (int i = 0; i < 32; ++i) {
                qdst[i] = static_cast<uint8_t>(std::max(0, std::min(7, static_cast<int>(std::lrintf((g[i] - aq) * inv_sq)))));
            }
        }
        for (int c = 0; c < 4; ++c) {
            const uint8_t* qc = q256 + c * 64;
            uint8_t* pdst = out.qs + c * 16;
            uint64_t hi = 0;
            for (int i = 0; i < 64; ++i) {
                if (qc[i] & 4u) hi |= (1ULL << i);
            }
            out.q_hi[c] = hi;
            for (int j = 0; j < 16; ++j) {
                pdst[j] = static_cast<uint8_t>(
                    (qc[j] & 3u) | ((qc[j + 16] & 3u) << 2) | ((qc[j + 32] & 3u) << 4) | ((qc[j + 48] & 3u) << 6)
                );
            }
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
                    if (dq2 > 1e-6f && dqg > 1e-12f * dq2) {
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
                    if (dq2 > 1e-6f && dqg > 1e-12f * dq2) {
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

inline void convert_flm_q4k_to_q3_a32(Q3A32SuperBlock* dst, const uint8_t* src, int rows, int cols, const float* col_imp = nullptr) {
    const int n_rb = rows / 32, n_cb = cols / 256;
    alignas(64) float tile[32][256];
    for (int rb = 0; rb < n_rb; ++rb) {
        for (int cb = 0; cb < n_cb; ++cb) {
            decode_flm_q4k_block(tile, src + (static_cast<size_t>(rb) * n_cb + cb) * Q4K_BLK_BYTES);
            const float* imp_cb = (col_imp != nullptr) ? (col_imp + cb * 256) : nullptr;
            for (int r = 0; r < 32; ++r) {
                quantize_row_q3_a32(dst + static_cast<size_t>(rb * 32 + r) * n_cb + cb, tile[r], 256, imp_cb);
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
// AVX-512BW + VNNI Row Evaluators (`Q3_A32_256` & `Q2_A32_256`)
// ============================================================================
template <int M_TOK, typename QuantX>
inline void eval_q3_a32_row_vnni(float* out_m, const Q3A32SuperBlock* w_row, const QuantX* const xq[M_TOK], int cols) {
    const int n_sb = cols / 256;
#if Q4M_VNNI_AVX512
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(4);
    const __mmask16 hi_half_mask = static_cast<__mmask16>(0xFF00);
    __m512 acc_v[M_TOK];
    float min_acc[M_TOK];
    for (int m = 0; m < M_TOK; ++m) { acc_v[m] = _mm512_setzero_ps(); min_acc[m] = 0.0f; }
    for (int b = 0; b < n_sb; ++b) {
        const Q3A32SuperBlock& sb = w_row[b];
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
            __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
            w_u8 = _mm512_mask_add_epi8(w_u8, static_cast<__mmask64>(sb.q_hi[c]), w_u8, v_four);
            const __m512i vsc_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb.sc[2 * c + 1])));
            const float m0 = static_cast<float>(sb.mn[2 * c]);
            const float m1 = static_cast<float>(sb.mn[2 * c + 1]);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
                const __m512i scaled = _mm512_mullo_epi32(d16, vsc_i32);
                const float ds = sup_s * xq[m]->sc[g];
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(scaled), _mm512_set1_ps(ds), acc_v[m]);
                const float mn_c = std::fma(m0, xq[m]->sum_f0[g], m1 * xq[m]->sum_f1[g]);
                min_acc[m] = std::fma(sup_a, mn_c, min_acc[m]);
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + min_acc[m];
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    for (int b = 0; b < n_sb; ++b) {
        const Q3A32SuperBlock& sb = w_row[b];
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
            const uint64_t hi = sb.q_hi[c];
            for (int j = 0; j < 16; ++j) {
                w[j]      = (p[j] & 3u) | ((hi >> j) & 1u ? 4u : 0u);
                w[j + 16] = ((p[j] >> 2) & 3u) | ((hi >> (j + 16)) & 1u ? 4u : 0u);
                w[j + 32] = ((p[j] >> 4) & 3u) | ((hi >> (j + 32)) & 1u ? 4u : 0u);
                w[j + 48] = ((p[j] >> 6) & 3u) | ((hi >> (j + 48)) & 1u ? 4u : 0u);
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

/// Evaluate two Q3_A32_256 rows (e.g. up & gate) in one pass over xq[0..M_TOK-1], halving activation loads.
template <int M_TOK, typename QuantX>
inline void eval_q3_a32_dual_row_vnni(
    float* out0_m, float* out1_m,
    const Q3A32SuperBlock* w0_row, const Q3A32SuperBlock* w1_row,
    const QuantX* const xq[M_TOK], int cols
) {
#if Q4M_VNNI_AVX512
    const int n_sb = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __m512i v_four = _mm512_set1_epi8(4);
    const __mmask16 hi_half_mask = static_cast<__mmask16>(0xFF00);
    __m512 acc0[M_TOK], acc1[M_TOK];
    float min0[M_TOK], min1[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
        min0[m] = 0.0f;
        min1[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const Q3A32SuperBlock& sb0 = w0_row[b];
        const Q3A32SuperBlock& sb1 = w1_row[b];
        const float sup_s0 = bf16_to_f32(sb0.super_s_bf16);
        const float sup_a0 = bf16_to_f32(sb0.super_a_bf16);
        const float sup_s1 = bf16_to_f32(sb1.super_s_bf16);
        const float sup_a1 = bf16_to_f32(sb1.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            auto unpack_q3 = [&](const Q3A32SuperBlock& sb) -> __m512i {
                const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
                const __m128i c0 = _mm_and_si128(v16, mask3);
                const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
                const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
                const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
                const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
                const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
                __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
                return _mm512_mask_add_epi8(w_u8, static_cast<__mmask64>(sb.q_hi[c]), w_u8, v_four);
            };
            const __m512i w0_u8 = unpack_q3(sb0);
            const __m512i w1_u8 = unpack_q3(sb1);
            const __m512i vsc0_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb0.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb0.sc[2 * c + 1])));
            const __m512i vsc1_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb1.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb1.sc[2 * c + 1])));
            const float m0_0 = static_cast<float>(sb0.mn[2 * c]);
            const float m0_1 = static_cast<float>(sb0.mn[2 * c + 1]);
            const float m1_0 = static_cast<float>(sb1.mn[2 * c]);
            const float m1_1 = static_cast<float>(sb1.mn[2 * c + 1]);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const float xsc = xq[m]->sc[g];
                const float sf0 = xq[m]->sum_f0[g];
                const float sf1 = xq[m]->sum_f1[g];
                const __m512i d0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_u8, x_i8), vsc0_i32);
                const __m512i d1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_u8, x_i8), vsc1_i32);
                acc0[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sup_s0 * xsc), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(sup_s1 * xsc), acc1[m]);
                min0[m] = std::fma(sup_a0, std::fma(m0_0, sf0, m0_1 * sf1), min0[m]);
                min1[m] = std::fma(sup_a1, std::fma(m1_0, sf0, m1_1 * sf1), min1[m]);
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        out0_m[m] = _mm512_reduce_add_ps(acc0[m]) + min0[m];
        out1_m[m] = _mm512_reduce_add_ps(acc1[m]) + min1[m];
    }
#else
    eval_q3_a32_row_vnni<M_TOK>(out0_m, w0_row, xq, cols);
    eval_q3_a32_row_vnni<M_TOK>(out1_m, w1_row, xq, cols);
#endif
}

template <int M_TOK, typename QuantX>
inline void eval_q2_a32_row_vnni(float* out_m, const Q2A32SuperBlock* w_row, const QuantX* const xq[M_TOK], int cols) {
    const int n_sb = cols / 256;
#if Q4M_VNNI_AVX512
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
            const __m512i vsc_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb.sc[2 * c + 1])));
            const float m0 = static_cast<float>(sb.mn[2 * c]);
            const float m1 = static_cast<float>(sb.mn[2 * c + 1]);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const __m512i d16 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w_u8, x_i8);
                const __m512i scaled = _mm512_mullo_epi32(d16, vsc_i32);
                const float ds = sup_s * xq[m]->sc[g];
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(scaled), _mm512_set1_ps(ds), acc_v[m]);
                const float mn_c = std::fma(m0, xq[m]->sum_f0[g], m1 * xq[m]->sum_f1[g]);
                min_acc[m] = std::fma(sup_a, mn_c, min_acc[m]);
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

/// Evaluate two Q2_A32_256 rows (e.g. up & gate) in one pass over xq[0..M_TOK-1], halving activation loads.
template <int M_TOK, typename QuantX>
inline void eval_q2_a32_dual_row_vnni(
    float* out0_m, float* out1_m,
    const Q2A32SuperBlock* w0_row, const Q2A32SuperBlock* w1_row,
    const QuantX* const xq[M_TOK], int cols
) {
#if Q4M_VNNI_AVX512
    const int n_sb = cols / 256;
    const __m128i mask3 = _mm_set1_epi8(0x03);
    const __mmask16 hi_half_mask = static_cast<__mmask16>(0xFF00);
    __m512 acc0[M_TOK], acc1[M_TOK];
    float min0[M_TOK], min1[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
        min0[m] = 0.0f;
        min1[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const Q2A32SuperBlock& sb0 = w0_row[b];
        const Q2A32SuperBlock& sb1 = w1_row[b];
        const float sup_s0 = bf16_to_f32(sb0.super_s_bf16);
        const float sup_a0 = bf16_to_f32(sb0.super_a_bf16);
        const float sup_s1 = bf16_to_f32(sb1.super_s_bf16);
        const float sup_a1 = bf16_to_f32(sb1.super_a_bf16);
        for (int c = 0; c < 4; ++c) {
            const int g = b * 4 + c;
            auto unpack_q2 = [&](const Q2A32SuperBlock& sb) -> __m512i {
                const __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
                const __m128i c0 = _mm_and_si128(v16, mask3);
                const __m128i c1 = _mm_and_si128(_mm_srli_epi16(v16, 2), mask3);
                const __m128i c2 = _mm_and_si128(_mm_srli_epi16(v16, 4), mask3);
                const __m128i c3 = _mm_and_si128(_mm_srli_epi16(v16, 6), mask3);
                const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);
                const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c3, 1);
                return _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
            };
            const __m512i w0_u8 = unpack_q2(sb0);
            const __m512i w1_u8 = unpack_q2(sb1);
            const __m512i vsc0_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb0.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb0.sc[2 * c + 1])));
            const __m512i vsc1_i32 = _mm512_mask_mov_epi32(
                _mm512_set1_epi32(static_cast<int32_t>(sb1.sc[2 * c])),
                hi_half_mask,
                _mm512_set1_epi32(static_cast<int32_t>(sb1.sc[2 * c + 1])));
            const float m0_0 = static_cast<float>(sb0.mn[2 * c]);
            const float m0_1 = static_cast<float>(sb0.mn[2 * c + 1]);
            const float m1_0 = static_cast<float>(sb1.mn[2 * c]);
            const float m1_1 = static_cast<float>(sb1.mn[2 * c + 1]);
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->q + g * 64));
                const float xsc = xq[m]->sc[g];
                const float sf0 = xq[m]->sum_f0[g];
                const float sf1 = xq[m]->sum_f1[g];
                const __m512i d0 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_u8, x_i8), vsc0_i32);
                const __m512i d1 = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_u8, x_i8), vsc1_i32);
                acc0[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), _mm512_set1_ps(sup_s0 * xsc), acc0[m]);
                acc1[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), _mm512_set1_ps(sup_s1 * xsc), acc1[m]);
                min0[m] = std::fma(sup_a0, std::fma(m0_0, sf0, m0_1 * sf1), min0[m]);
                min1[m] = std::fma(sup_a1, std::fma(m1_0, sf0, m1_1 * sf1), min1[m]);
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        out0_m[m] = _mm512_reduce_add_ps(acc0[m]) + min0[m];
        out1_m[m] = _mm512_reduce_add_ps(acc1[m]) + min1[m];
    }
#else
    eval_q2_a32_row_vnni<M_TOK>(out0_m, w0_row, xq, cols);
    eval_q2_a32_row_vnni<M_TOK>(out1_m, w1_row, xq, cols);
#endif
}

// ============================================================================
// Unified Layer Host-MoE Container (zero-copy mmap view into model.q4nx)
// Supports Q3_A32_256, Q2_A32_256, and all 7 ggml IQ* codebook formats.
// ============================================================================
struct LayerHostMoe {
    MoeWeightFmt up_fmt   = MoeWeightFmt::NONE;
    MoeWeightFmt gate_fmt = MoeWeightFmt::NONE;
    MoeWeightFmt down_fmt = MoeWeightFmt::NONE;
    // Non-owning view pointers into mmap'd model.q4nx
    const uint8_t* up_raw   = nullptr;
    const uint8_t* gate_raw = nullptr;
    const uint8_t* down_raw = nullptr;
    size_t up_row_bytes   = 0;
    size_t gate_row_bytes = 0;
    size_t dn_row_bytes   = 0;
    size_t up_exp_bytes   = 0;
    size_t gate_exp_bytes = 0;
    size_t dn_exp_bytes   = 0;

    bool valid() const {
        return up_fmt != MoeWeightFmt::NONE && gate_fmt != MoeWeightFmt::NONE && down_fmt != MoeWeightFmt::NONE &&
               up_raw != nullptr && gate_raw != nullptr && down_raw != nullptr &&
               up_row_bytes > 0 && gate_row_bytes > 0 && dn_row_bytes > 0 &&
               up_exp_bytes > 0 && gate_exp_bytes > 0 && dn_exp_bytes > 0;
    }

    bool up_uses_q8k()   const { return is_iq_fmt(up_fmt); }
    bool gate_uses_q8k() const { return is_iq_fmt(gate_fmt); }
    bool down_uses_q8k() const { return is_iq_fmt(down_fmt); }
    bool needs_q8k_in()  const { return up_uses_q8k() || gate_uses_q8k(); }
    bool needs_q64_in()  const { return !up_uses_q8k() || !gate_uses_q8k(); }
};

struct HostMoeQuantIn {
    QuantXGroup64I8 q64;
    QuantXQ8K       q8k;

    inline void quantize_for(const float* x, int dim, const LayerHostMoe& exps) {
        if (exps.needs_q64_in()) q64.quantize(x, dim);
        if (exps.needs_q8k_in()) q8k.quantize(x, dim);
    }
};

inline void validate_host_moe_dims(const LayerHostMoe& exps, int D, int inter) {
    if (!exps.valid())
        throw std::invalid_argument("qwen4_moe vnni: LayerHostMoe pointers/strides not initialized");
    if (D <= 0 || D > QuantXGroup64I8::MAX_GROUPS * 64 || (D % 256) != 0)
        throw std::invalid_argument("qwen4_moe vnni: invalid D=" + std::to_string(D));
    if (inter <= 0 || inter > MAX_INTER || (inter % 256) != 0)
        throw std::invalid_argument("qwen4_moe vnni: invalid inter=" + std::to_string(inter) +
                                    " (max " + std::to_string(MAX_INTER) + ")");
}

template <typename QuantX>
inline void eval_q3_row_dispatch(float* out_m, const Q3A32SuperBlock* w_row, const QuantX* const* xq_ptrs, int m, int cols) {
    switch (m) {
        case 1: eval_q3_a32_row_vnni<1>(out_m, w_row, xq_ptrs, cols); break;
        case 2: eval_q3_a32_row_vnni<2>(out_m, w_row, xq_ptrs, cols); break;
        case 3: eval_q3_a32_row_vnni<3>(out_m, w_row, xq_ptrs, cols); break;
        case 4: eval_q3_a32_row_vnni<4>(out_m, w_row, xq_ptrs, cols); break;
        case 5: eval_q3_a32_row_vnni<5>(out_m, w_row, xq_ptrs, cols); break;
        case 6: eval_q3_a32_row_vnni<6>(out_m, w_row, xq_ptrs, cols); break;
        case 7: eval_q3_a32_row_vnni<7>(out_m, w_row, xq_ptrs, cols); break;
        case 8: eval_q3_a32_row_vnni<8>(out_m, w_row, xq_ptrs, cols); break;
        default: break;
    }
}

template <typename QuantX>
inline void eval_q3_dual_row_dispatch(
    float* out0_m, float* out1_m,
    const Q3A32SuperBlock* w0_row, const Q3A32SuperBlock* w1_row,
    const QuantX* const* xq_ptrs, int m, int cols
) {
    switch (m) {
        case 1: eval_q3_a32_dual_row_vnni<1>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 2: eval_q3_a32_dual_row_vnni<2>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 3: eval_q3_a32_dual_row_vnni<3>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 4: eval_q3_a32_dual_row_vnni<4>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 5: eval_q3_a32_dual_row_vnni<5>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 6: eval_q3_a32_dual_row_vnni<6>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 7: eval_q3_a32_dual_row_vnni<7>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 8: eval_q3_a32_dual_row_vnni<8>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        default: break;
    }
}

template <typename QuantX>
inline void eval_q2_row_dispatch(float* out_m, const Q2A32SuperBlock* w_row, const QuantX* const* xq_ptrs, int m, int cols) {
    switch (m) {
        case 1: eval_q2_a32_row_vnni<1>(out_m, w_row, xq_ptrs, cols); break;
        case 2: eval_q2_a32_row_vnni<2>(out_m, w_row, xq_ptrs, cols); break;
        case 3: eval_q2_a32_row_vnni<3>(out_m, w_row, xq_ptrs, cols); break;
        case 4: eval_q2_a32_row_vnni<4>(out_m, w_row, xq_ptrs, cols); break;
        case 5: eval_q2_a32_row_vnni<5>(out_m, w_row, xq_ptrs, cols); break;
        case 6: eval_q2_a32_row_vnni<6>(out_m, w_row, xq_ptrs, cols); break;
        case 7: eval_q2_a32_row_vnni<7>(out_m, w_row, xq_ptrs, cols); break;
        case 8: eval_q2_a32_row_vnni<8>(out_m, w_row, xq_ptrs, cols); break;
        default: break;
    }
}

template <typename QuantX>
inline void eval_q2_dual_row_dispatch(
    float* out0_m, float* out1_m,
    const Q2A32SuperBlock* w0_row, const Q2A32SuperBlock* w1_row,
    const QuantX* const* xq_ptrs, int m, int cols
) {
    switch (m) {
        case 1: eval_q2_a32_dual_row_vnni<1>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 2: eval_q2_a32_dual_row_vnni<2>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 3: eval_q2_a32_dual_row_vnni<3>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 4: eval_q2_a32_dual_row_vnni<4>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 5: eval_q2_a32_dual_row_vnni<5>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 6: eval_q2_a32_dual_row_vnni<6>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 7: eval_q2_a32_dual_row_vnni<7>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 8: eval_q2_a32_dual_row_vnni<8>(out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        default: break;
    }
}

// Unified single-row & dual-row evaluators across Q3_A32, Q2_A32, and all 7 ggml IQ* formats.
template <int M_TOK>
inline void eval_any_row_m(
    MoeWeightFmt fmt, float* out_m, const uint8_t* w_row,
    const QuantXGroup64I8* const x64[M_TOK], const QuantXQ8K* const x8k[M_TOK], int cols
) {
    if (fmt == MoeWeightFmt::Q3_A32) {
        eval_q3_a32_row_vnni<M_TOK>(out_m, reinterpret_cast<const Q3A32SuperBlock*>(w_row), x64, cols);
    } else if (fmt == MoeWeightFmt::Q2_A32) {
        eval_q2_a32_row_vnni<M_TOK>(out_m, reinterpret_cast<const Q2A32SuperBlock*>(w_row), x64, cols);
    } else {
        eval_iq_row_m<M_TOK>(fmt, out_m, w_row, x8k, cols);
    }
}

template <int M_TOK>
inline void eval_any_dual_row_m(
    MoeWeightFmt fmt, float* out0_m, float* out1_m,
    const uint8_t* w0_row, const uint8_t* w1_row,
    const QuantXGroup64I8* const x64[M_TOK], const QuantXQ8K* const x8k[M_TOK], int cols
) {
    if (fmt == MoeWeightFmt::Q3_A32) {
        eval_q3_a32_dual_row_vnni<M_TOK>(out0_m, out1_m,
            reinterpret_cast<const Q3A32SuperBlock*>(w0_row),
            reinterpret_cast<const Q3A32SuperBlock*>(w1_row), x64, cols);
    } else if (fmt == MoeWeightFmt::Q2_A32) {
        eval_q2_a32_dual_row_vnni<M_TOK>(out0_m, out1_m,
            reinterpret_cast<const Q2A32SuperBlock*>(w0_row),
            reinterpret_cast<const Q2A32SuperBlock*>(w1_row), x64, cols);
    } else {
        eval_iq_dual_row_m<M_TOK>(fmt, out0_m, out1_m, w0_row, w1_row, x8k, cols);
    }
}

inline void eval_any_row_dispatch(
    MoeWeightFmt fmt, float* out_m, const uint8_t* w_row,
    const QuantXGroup64I8* const* x64, const QuantXQ8K* const* x8k, int m, int cols
) {
    if (fmt == MoeWeightFmt::Q3_A32) {
        eval_q3_row_dispatch(out_m, reinterpret_cast<const Q3A32SuperBlock*>(w_row), x64, m, cols);
    } else if (fmt == MoeWeightFmt::Q2_A32) {
        eval_q2_row_dispatch(out_m, reinterpret_cast<const Q2A32SuperBlock*>(w_row), x64, m, cols);
    } else {
        eval_iq_row_dispatch(fmt, out_m, w_row, x8k, m, cols);
    }
}

inline void eval_any_dual_row_dispatch(
    MoeWeightFmt fmt, float* out0_m, float* out1_m,
    const uint8_t* w0_row, const uint8_t* w1_row,
    const QuantXGroup64I8* const* x64, const QuantXQ8K* const* x8k, int m, int cols
) {
    if (fmt == MoeWeightFmt::Q3_A32) {
        eval_q3_dual_row_dispatch(out0_m, out1_m,
            reinterpret_cast<const Q3A32SuperBlock*>(w0_row),
            reinterpret_cast<const Q3A32SuperBlock*>(w1_row), x64, m, cols);
    } else if (fmt == MoeWeightFmt::Q2_A32) {
        eval_q2_dual_row_dispatch(out0_m, out1_m,
            reinterpret_cast<const Q2A32SuperBlock*>(w0_row),
            reinterpret_cast<const Q2A32SuperBlock*>(w1_row), x64, m, cols);
    } else {
        eval_iq_dual_row_dispatch(fmt, out0_m, out1_m, w0_row, w1_row, x8k, m, cols);
    }
}

// Caller must validate CPU support + dimensions once at load time via require_host_moe_cpu_support()
// and validate_host_moe_dims(). Writes unweighted expert outputs directly into disjoint per-(token, k)
// slots in `slot_out` (zero memset, race-free when splitting hot experts across threads).
template <int M_TOK>
inline void eval_host_expert_slots_m(
    const LayerHostMoe& exps,
    int eid,
    const QuantXGroup64I8* const x64_ptrs[M_TOK],
    const QuantXQ8K* const x8k_ptrs[M_TOK],
    const int* slot_ids,
    float* slot_out,
    int D,
    int inter
) {
    alignas(64) float h_f32[M_TOK][MAX_INTER];
    const uint8_t* u_base = exps.up_raw + static_cast<size_t>(eid) * exps.up_exp_bytes;
    const uint8_t* g_base = exps.gate_raw + static_cast<size_t>(eid) * exps.gate_exp_bytes;
    if (exps.up_fmt == exps.gate_fmt) {
        for (int r = 0; r < inter; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_any_dual_row_m<M_TOK>(exps.up_fmt, u_m, g_m,
                u_base + static_cast<size_t>(r) * exps.up_row_bytes,
                g_base + static_cast<size_t>(r) * exps.gate_row_bytes,
                x64_ptrs, x8k_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[m][r] = u_m[m] * silu_f32(g_m[m]);
        }
    } else {
        for (int r = 0; r < inter; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_any_row_m<M_TOK>(exps.up_fmt, u_m, u_base + static_cast<size_t>(r) * exps.up_row_bytes, x64_ptrs, x8k_ptrs, D);
            eval_any_row_m<M_TOK>(exps.gate_fmt, g_m, g_base + static_cast<size_t>(r) * exps.gate_row_bytes, x64_ptrs, x8k_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[m][r] = u_m[m] * silu_f32(g_m[m]);
        }
    }

    const uint8_t* d_base = exps.down_raw + static_cast<size_t>(eid) * exps.dn_exp_bytes;
    if (exps.down_uses_q8k()) {
        alignas(64) QuantXQ8KInter hq[M_TOK];
        const QuantXQ8KInter* hq_ptrs[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            hq[m].quantize(h_f32[m], inter);
            hq_ptrs[m] = &hq[m];
        }
        int r = 0;
        for (; r + 1 < D; r += 2) {
            float d0_m[M_TOK], d1_m[M_TOK];
            eval_iq_dual_row_m<M_TOK>(exps.down_fmt, d0_m, d1_m,
                d_base + static_cast<size_t>(r) * exps.dn_row_bytes,
                d_base + static_cast<size_t>(r + 1) * exps.dn_row_bytes,
                hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) {
                float* dst = slot_out + static_cast<size_t>(slot_ids[m]) * D;
                dst[r]     = d0_m[m];
                dst[r + 1] = d1_m[m];
            }
        }
        if (r < D) {
            float d_m[M_TOK];
            eval_iq_row_m<M_TOK>(exps.down_fmt, d_m, d_base + static_cast<size_t>(r) * exps.dn_row_bytes, hq_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
        }
    } else {
        alignas(64) QuantXInterI8 hq[M_TOK];
        const QuantXInterI8* hq_ptrs[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            hq[m].quantize(h_f32[m], inter);
            hq_ptrs[m] = &hq[m];
        }
        if (exps.down_fmt == MoeWeightFmt::Q2_A32) {
            const auto* db = reinterpret_cast<const Q2A32SuperBlock*>(d_base);
            const size_t i_sbs = static_cast<size_t>(inter / 256);
            for (int r = 0; r < D; ++r) {
                float d_m[M_TOK];
                eval_q2_a32_row_vnni<M_TOK>(d_m, db + static_cast<size_t>(r) * i_sbs, hq_ptrs, inter);
                for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
            }
        } else {
            const auto* db = reinterpret_cast<const Q3A32SuperBlock*>(d_base);
            const size_t i_sbs = static_cast<size_t>(inter / 256);
            for (int r = 0; r < D; ++r) {
                float d_m[M_TOK];
                eval_q3_a32_row_vnni<M_TOK>(d_m, db + static_cast<size_t>(r) * i_sbs, hq_ptrs, inter);
                for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
            }
        }
    }
}

/// Evaluate one expert across up to `EXPERT_TILE` tokens while streaming each weight row ONCE
/// across all tiles of `MAX_BATCH=8` tokens, writing directly to disjoint `slot_out[slot_ids[i] * D + r]`.
inline void eval_host_expert_tile_slots(
    const LayerHostMoe& exps,
    int eid,
    const QuantXGroup64I8* const* x64_ptrs,
    const QuantXQ8K* const* x8k_ptrs,
    const int* slot_ids,
    int n,
    float* slot_out,
    int D,
    int inter,
    float* h_rn,
    QuantXInterI8* hq64,
    QuantXQ8KInter* hq8k
) {
    if (n <= 0) return;
    if (n <= MAX_BATCH) {
        switch (n) {
            case 1: eval_host_expert_slots_m<1>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 2: eval_host_expert_slots_m<2>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 3: eval_host_expert_slots_m<3>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 4: eval_host_expert_slots_m<4>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 5: eval_host_expert_slots_m<5>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 6: eval_host_expert_slots_m<6>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 7: eval_host_expert_slots_m<7>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            case 8: eval_host_expert_slots_m<8>(exps, eid, x64_ptrs, x8k_ptrs, slot_ids, slot_out, D, inter); return;
            default: return;
        }
    }

    const uint8_t* u_base = exps.up_raw + static_cast<size_t>(eid) * exps.up_exp_bytes;
    const uint8_t* g_base = exps.gate_raw + static_cast<size_t>(eid) * exps.gate_exp_bytes;
    if (exps.up_fmt == exps.gate_fmt) {
        for (int r = 0; r < inter; ++r) {
            const uint8_t* u_row = u_base + static_cast<size_t>(r) * exps.up_row_bytes;
            const uint8_t* g_row = g_base + static_cast<size_t>(r) * exps.gate_row_bytes;
            float* hr = h_rn + static_cast<size_t>(r) * n;
            for (int off = 0; off < n; off += MAX_BATCH) {
                const int m = std::min(MAX_BATCH, n - off);
                float u_m[MAX_BATCH], g_m[MAX_BATCH];
                eval_any_dual_row_dispatch(exps.up_fmt, u_m, g_m, u_row, g_row,
                    x64_ptrs ? (x64_ptrs + off) : nullptr,
                    x8k_ptrs ? (x8k_ptrs + off) : nullptr, m, D);
                for (int j = 0; j < m; ++j) hr[off + j] = u_m[j] * silu_f32(g_m[j]);
            }
        }
    } else {
        for (int r = 0; r < inter; ++r) {
            const uint8_t* u_row = u_base + static_cast<size_t>(r) * exps.up_row_bytes;
            const uint8_t* g_row = g_base + static_cast<size_t>(r) * exps.gate_row_bytes;
            float* hr = h_rn + static_cast<size_t>(r) * n;
            for (int off = 0; off < n; off += MAX_BATCH) {
                const int m = std::min(MAX_BATCH, n - off);
                float u_m[MAX_BATCH], g_m[MAX_BATCH];
                eval_any_row_dispatch(exps.up_fmt, u_m, u_row,
                    x64_ptrs ? (x64_ptrs + off) : nullptr, x8k_ptrs ? (x8k_ptrs + off) : nullptr, m, D);
                eval_any_row_dispatch(exps.gate_fmt, g_m, g_row,
                    x64_ptrs ? (x64_ptrs + off) : nullptr, x8k_ptrs ? (x8k_ptrs + off) : nullptr, m, D);
                for (int j = 0; j < m; ++j) hr[off + j] = u_m[j] * silu_f32(g_m[j]);
            }
        }
    }

    alignas(64) float h_tok[MAX_INTER];
    const uint8_t* d_base = exps.down_raw + static_cast<size_t>(eid) * exps.dn_exp_bytes;
    if (exps.down_uses_q8k()) {
        const QuantXQ8KInter* hq_ptrs[EXPERT_TILE];
        for (int i = 0; i < n; ++i) {
            for (int r = 0; r < inter; ++r) h_tok[r] = h_rn[static_cast<size_t>(r) * n + i];
            hq8k[i].quantize(h_tok, inter);
            hq_ptrs[i] = &hq8k[i];
        }
        int r = 0;
        for (; r + 1 < D; r += 2) {
            const uint8_t* d0_row = d_base + static_cast<size_t>(r) * exps.dn_row_bytes;
            const uint8_t* d1_row = d_base + static_cast<size_t>(r + 1) * exps.dn_row_bytes;
            for (int off = 0; off < n; off += MAX_BATCH) {
                const int m = std::min(MAX_BATCH, n - off);
                float d0_m[MAX_BATCH], d1_m[MAX_BATCH];
                eval_iq_dual_row_dispatch(exps.down_fmt, d0_m, d1_m, d0_row, d1_row, hq_ptrs + off, m, inter);
                for (int j = 0; j < m; ++j) {
                    float* dst = slot_out + static_cast<size_t>(slot_ids[off + j]) * D;
                    dst[r]     = d0_m[j];
                    dst[r + 1] = d1_m[j];
                }
            }
        }
        if (r < D) {
            const uint8_t* d_row = d_base + static_cast<size_t>(r) * exps.dn_row_bytes;
            for (int off = 0; off < n; off += MAX_BATCH) {
                const int m = std::min(MAX_BATCH, n - off);
                float d_m[MAX_BATCH];
                eval_iq_row_dispatch(exps.down_fmt, d_m, d_row, hq_ptrs + off, m, inter);
                for (int j = 0; j < m; ++j) slot_out[static_cast<size_t>(slot_ids[off + j]) * D + r] = d_m[j];
            }
        }
    } else {
        const QuantXInterI8* hq_ptrs[EXPERT_TILE];
        for (int i = 0; i < n; ++i) {
            for (int r = 0; r < inter; ++r) h_tok[r] = h_rn[static_cast<size_t>(r) * n + i];
            hq64[i].quantize(h_tok, inter);
            hq_ptrs[i] = &hq64[i];
        }
        if (exps.down_fmt == MoeWeightFmt::Q2_A32) {
            const auto* db = reinterpret_cast<const Q2A32SuperBlock*>(d_base);
            const size_t i_sbs = static_cast<size_t>(inter / 256);
            for (int r = 0; r < D; ++r) {
                const Q2A32SuperBlock* d_row = db + static_cast<size_t>(r) * i_sbs;
                for (int off = 0; off < n; off += MAX_BATCH) {
                    const int m = std::min(MAX_BATCH, n - off);
                    float d_m[MAX_BATCH];
                    eval_q2_row_dispatch(d_m, d_row, hq_ptrs + off, m, inter);
                    for (int j = 0; j < m; ++j) slot_out[static_cast<size_t>(slot_ids[off + j]) * D + r] = d_m[j];
                }
            }
        } else {
            const auto* db = reinterpret_cast<const Q3A32SuperBlock*>(d_base);
            const size_t i_sbs = static_cast<size_t>(inter / 256);
            for (int r = 0; r < D; ++r) {
                const Q3A32SuperBlock* d_row = db + static_cast<size_t>(r) * i_sbs;
                for (int off = 0; off < n; off += MAX_BATCH) {
                    const int m = std::min(MAX_BATCH, n - off);
                    float d_m[MAX_BATCH];
                    eval_q3_row_dispatch(d_m, d_row, hq_ptrs + off, m, inter);
                    for (int j = 0; j < m; ++j) slot_out[static_cast<size_t>(slot_ids[off + j]) * D + r] = d_m[j];
                }
            }
        }
    }
}

struct HostMoeBatchScratch {
    std::vector<QuantXGroup64I8> xq;
    std::vector<QuantXQ8K> xq_iq;
    std::vector<int> first, fill, exp_toks, exp_slots;
    std::vector<float> slot_out;

    void release() {
        std::vector<QuantXGroup64I8>().swap(xq);
        std::vector<QuantXQ8K>().swap(xq_iq);
        std::vector<int>().swap(first);
        std::vector<int>().swap(fill);
        std::vector<int>().swap(exp_toks);
        std::vector<int>().swap(exp_slots);
        std::vector<float>().swap(slot_out);
    }
};

inline HostMoeBatchScratch& host_moe_batch_scratch() {
    thread_local HostMoeBatchScratch scratch;
    return scratch;
}

/// Release reusable thread-local prefill buffers (e.g. `slot_out`, up to 128 MiB at T=2048)
/// once a prefill pass completes so low-RAM hosts do not keep scratch resident during decode/idle.
inline void release_host_moe_batch_scratch() {
    host_moe_batch_scratch().release();
}

/// Persistent worker pool for Host-MoE (`eval_host_moe_batch` and `eval_host_moe_single_range`).
/// Keeping Host-MoE off OpenMP avoids libgomp/Windows OpenMP workers spinning through every NPU wait
/// (issue #1732) and avoids resizing OpenMP teams across layers, while preserving full physical-core
/// scaling and letting idle workers sleep via `atomic::wait`.
inline q4m::host_pool& host_moe_decode_pool() {
    static q4m::host_pool p(host_moe_threads());
    return p;
}

/// Evaluate routed experts for a full prefill/batch chunk of `T` tokens.
/// Groups the entire chunk `[0, T)` by expert ID, splits hot experts into independent tiles
/// (scheduled heaviest-first across threads), writes unweighted outputs directly into reusable
/// per-`(token, k)` slots (zero `memset`, zero `tls_acc` scaling with thread count), and
/// reduces in deterministic `k = 0..top_k-1` order into `out[T, D]`.
/// Caller must validate CPU support and dimensions once at load time, and should call
/// `release_host_moe_batch_scratch()` at the end of a prefill pass to return scratch memory.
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
    if (T <= 0 || top_k <= 0 || !exps.valid()) {
        if (T > 0) std::memset(out, 0, static_cast<size_t>(T) * D * sizeof(float));
        return;
    }

    q4m::host_pool& moe_pool = host_moe_decode_pool();
    const int n_threads = moe_pool.threads();
    HostMoeBatchScratch& sc = host_moe_batch_scratch();

    // 1. Quantize all T token activations once (reusable scratch avoids per-layer allocs).
    // Always pass raw `.data()` pointers into worker regions: referencing a `thread_local`
    // container directly inside a worker accesses that worker's own empty TLS instance!
    const bool need_q64 = exps.needs_q64_in();
    const bool need_q8k = exps.needs_q8k_in();
    QuantXGroup64I8* xq64_ptr = nullptr;
    QuantXQ8K* xq8k_ptr = nullptr;
    if (need_q64) {
        sc.xq.resize(static_cast<size_t>(T));
        xq64_ptr = sc.xq.data();
    }
    if (need_q8k) {
        sc.xq_iq.resize(static_cast<size_t>(T));
        xq8k_ptr = sc.xq_iq.data();
    }
    auto quant_range = [&](int64_t b, int64_t e, int) {
        for (int t = static_cast<int>(b); t < static_cast<int>(e); ++t) {
            const float* xt = X + static_cast<size_t>(t) * D;
            if (xq64_ptr) xq64_ptr[t].quantize(xt, D);
            if (xq8k_ptr) xq8k_ptr[t].quantize(xt, D);
        }
    };
    if (T >= 8) moe_pool.run(T, quant_range);
    else quant_range(0, T, 0);

    // 2. Group all T * top_k assignments by expert ID (CSR layout)
    const int total_pairs = T * top_k;
    sc.first.assign(static_cast<size_t>(num_experts) + 1, 0);
    for (int i = 0; i < total_pairs; ++i) sc.first[static_cast<size_t>(topk_ids[i]) + 1]++;
    for (int e = 0; e < num_experts; ++e) sc.first[static_cast<size_t>(e) + 1] += sc.first[e];

    sc.fill.assign(sc.first.begin(), sc.first.end() - 1);
    sc.exp_toks.resize(static_cast<size_t>(total_pairs));
    sc.exp_slots.resize(static_cast<size_t>(total_pairs));
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int slot = t * top_k + k;
            const int eid = topk_ids[slot];
            const int dst = sc.fill[eid]++;
            sc.exp_toks[dst] = t;
            sc.exp_slots[dst] = slot;
        }
    }

    // Build flat tile tasks so hot experts execute across multiple threads in parallel.
    struct ExpertTask {
        int eid;
        int beg;
        int n;
    };
    const int max_tile = std::max(MAX_BATCH, std::min(EXPERT_TILE, total_pairs / std::max(1, n_threads * 2)));
    std::vector<ExpertTask> tasks;
    tasks.reserve(static_cast<size_t>(num_experts) * 2);
    for (int e = 0; e < num_experts; ++e) {
        const int beg = sc.first[e];
        const int end = sc.first[e + 1];
        for (int off = beg; off < end; off += max_tile) {
            tasks.push_back({e, off, std::min(max_tile, end - off)});
        }
    }
    std::sort(tasks.begin(), tasks.end(), [](const ExpertTask& a, const ExpertTask& b) {
        return a.n != b.n ? a.n > b.n : a.eid < b.eid;
    });

    // 3. Single parallel sweep into disjoint per-(token, k) slots (no zeroing needed)
    const size_t slot_elems = static_cast<size_t>(total_pairs) * D;
    if (sc.slot_out.size() < slot_elems) sc.slot_out.resize(slot_elems);
    float* const slot_ptr = sc.slot_out.data();
    const int* const exp_toks_ptr = sc.exp_toks.data();
    const int* const exp_slots_ptr = sc.exp_slots.data();
    const ExpertTask* const tasks_ptr = tasks.data();
    const int n_tasks = static_cast<int>(tasks.size());
    std::atomic<int> next_task{0};
    moe_pool.run(std::min(n_tasks, n_threads), [&](int64_t, int64_t, int) {
        alignas(64) float h_rn[MAX_INTER * EXPERT_TILE];
        alignas(64) QuantXInterI8 hq64[EXPERT_TILE];
        alignas(64) QuantXQ8KInter hq8k[EXPERT_TILE];
        const QuantXGroup64I8* x64_ptrs[EXPERT_TILE];
        const QuantXQ8K* x8k_ptrs[EXPERT_TILE];

        for (int ti = next_task.fetch_add(1, std::memory_order_relaxed); ti < n_tasks;
             ti = next_task.fetch_add(1, std::memory_order_relaxed)) {
            const ExpertTask& tk = tasks_ptr[ti];
            if (xq64_ptr) {
                for (int i = 0; i < tk.n; ++i) x64_ptrs[i] = &xq64_ptr[exp_toks_ptr[tk.beg + i]];
            }
            if (xq8k_ptr) {
                for (int i = 0; i < tk.n; ++i) x8k_ptrs[i] = &xq8k_ptr[exp_toks_ptr[tk.beg + i]];
            }
            eval_host_expert_tile_slots(exps, tk.eid,
                xq64_ptr ? x64_ptrs : nullptr, xq8k_ptr ? x8k_ptrs : nullptr,
                exp_slots_ptr + tk.beg, tk.n, slot_ptr, D, inter, h_rn, hq64, hq8k);
        }
    });

    // 4. Deterministic weighted reduction over k = 0..top_k-1 into out[T, D]
    auto reduce_range = [&](int64_t b, int64_t e, int) {
        for (int t = static_cast<int>(b); t < static_cast<int>(e); ++t) {
            float* dst = out + static_cast<size_t>(t) * D;
            const int base_slot = t * top_k;
            const float w0 = topk_weights[base_slot];
            const float* s0 = slot_ptr + static_cast<size_t>(base_slot) * D;
#if defined(__AVX512F__)
            const __m512 vw0 = _mm512_set1_ps(w0);
            for (int d = 0; d < D; d += 16) {
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(vw0, _mm512_loadu_ps(s0 + d)));
            }
            for (int k = 1; k < top_k; ++k) {
                const __m512 wk = _mm512_set1_ps(topk_weights[base_slot + k]);
                const float* sk = slot_ptr + static_cast<size_t>(base_slot + k) * D;
                for (int d = 0; d < D; d += 16) {
                    _mm512_storeu_ps(dst + d, _mm512_fmadd_ps(wk, _mm512_loadu_ps(sk + d), _mm512_loadu_ps(dst + d)));
                }
            }
#else
            for (int d = 0; d < D; ++d) dst[d] = w0 * s0[d];
            for (int k = 1; k < top_k; ++k) {
                const float wk = topk_weights[base_slot + k];
                const float* sk = slot_ptr + static_cast<size_t>(base_slot + k) * D;
                for (int d = 0; d < D; ++d) dst[d] += wk * sk[d];
            }
#endif
        }
    };
    if (T >= 8) moe_pool.run(T, reduce_range);
    else reduce_range(0, T, 0);

    // Keep thread-local scratch bounded if called standalone with chunks larger than PREFILL_CHUNK=2048
    if (T > 2048) {
        sc.release();
    }
}

/// Evaluate a range `[begin_k, end_k)` of top-K routed experts for ONE token (`T=1`) into `out[D]` (accumulated).
/// Runs on the persistent `host_moe_decode_pool()` with zero heap allocations: partitions rows across all
/// pool threads so decode scales across 6-32+ cores even when `end_k - begin_k == 4` (overlapped with NPU
/// shared-expert phases) without resizing the OpenMP `DECODE_THREADS` team.
/// Caller must validate CPU support and dimensions once at load time.
inline void eval_host_moe_single_range(
    float* out,
    const HostMoeQuantIn& xq,
    const int* topk_ids,
    const float* topk_weights,
    const LayerHostMoe& exps,
    int D,
    int inter,
    int begin_k,
    int end_k
) {
    if (begin_k >= end_k || !exps.valid()) return;
    constexpr int MAX_RANGE = 8;
    constexpr int INTER_BLK = 32;
    constexpr int OUT_BLK = 32;

    q4m::host_pool& decode_pool = host_moe_decode_pool();
    const QuantXGroup64I8* const x64_ptrs[1] = {&xq.q64};
    const QuantXQ8K* const x8k_ptrs[1] = {&xq.q8k};
    const int n_inter_blks = (inter + INTER_BLK - 1) / INTER_BLK;
    const int n_out_blks = (D + OUT_BLK - 1) / OUT_BLK;
    const bool dn_iq = exps.down_uses_q8k();

    for (int k0 = begin_k; k0 < end_k; k0 += MAX_RANGE) {
        const int n_exp = std::min(MAX_RANGE, end_k - k0);
        alignas(64) float h_f32[MAX_RANGE][MAX_INTER];
        alignas(64) QuantXInterI8 hq64[MAX_RANGE];
        alignas(64) QuantXQ8KInter hq8k[MAX_RANGE];

        // Phase 1: Up + Gate (dual-row VNNI when formats match) + SwiGLU across persistent pool threads
        decode_pool.run(static_cast<int64_t>(n_exp) * n_inter_blks, [&](int64_t b, int64_t e, int) {
            for (int64_t blk = b; blk < e; ++blk) {
                const int blki = static_cast<int>(blk);
                const int ek = blki / n_inter_blks;
                const int r0 = (blki % n_inter_blks) * INTER_BLK;
                const int r1 = std::min(inter, r0 + INTER_BLK);
                const int eid = topk_ids[k0 + ek];
                float* dst_h = h_f32[ek];
                const uint8_t* u_base = exps.up_raw + static_cast<size_t>(eid) * exps.up_exp_bytes;
                const uint8_t* g_base = exps.gate_raw + static_cast<size_t>(eid) * exps.gate_exp_bytes;
                if (exps.up_fmt == exps.gate_fmt) {
                    for (int r = r0; r < r1; ++r) {
                        float u_v, g_v;
                        eval_any_dual_row_m<1>(exps.up_fmt, &u_v, &g_v,
                            u_base + static_cast<size_t>(r) * exps.up_row_bytes,
                            g_base + static_cast<size_t>(r) * exps.gate_row_bytes,
                            x64_ptrs, x8k_ptrs, D);
                        dst_h[r] = u_v * silu_f32(g_v);
                    }
                } else {
                    for (int r = r0; r < r1; ++r) {
                        float u_v, g_v;
                        eval_any_row_m<1>(exps.up_fmt, &u_v, u_base + static_cast<size_t>(r) * exps.up_row_bytes, x64_ptrs, x8k_ptrs, D);
                        eval_any_row_m<1>(exps.gate_fmt, &g_v, g_base + static_cast<size_t>(r) * exps.gate_row_bytes, x64_ptrs, x8k_ptrs, D);
                        dst_h[r] = u_v * silu_f32(g_v);
                    }
                }
            }
        });

        // Phase 2: Quantize compact intermediate activations on caller (n_exp <= 8, inter <= 512: avoids an extra wakeup)
        for (int ek = 0; ek < n_exp; ++ek) {
            if (dn_iq) hq8k[ek].quantize(h_f32[ek], inter);
            else hq64[ek].quantize(h_f32[ek], inter);
        }

        // Phase 3: Down projection directly into disjoint OUT_BLK output slices (deterministic order)
        decode_pool.run(static_cast<int64_t>(n_out_blks), [&](int64_t b, int64_t e, int) {
            for (int64_t ob = b; ob < e; ++ob) {
                const int r0 = static_cast<int>(ob) * OUT_BLK;
                const int r1 = std::min(D, r0 + OUT_BLK);
                const int nr = r1 - r0;
                alignas(64) float acc[OUT_BLK];
                for (int i = 0; i < nr; ++i) acc[i] = out[r0 + i];

                for (int ek = 0; ek < n_exp; ++ek) {
                    const int eid = topk_ids[k0 + ek];
                    const float rw = topk_weights[k0 + ek];
                    const uint8_t* d_base = exps.down_raw + static_cast<size_t>(eid) * exps.dn_exp_bytes;
                    if (dn_iq) {
                        const QuantXQ8KInter* const hq_ptr[1] = {&hq8k[ek]};
                        int i = 0;
                        for (; i + 1 < nr; i += 2) {
                            float dv0, dv1;
                            eval_iq_dual_row_m<1>(exps.down_fmt, &dv0, &dv1,
                                d_base + static_cast<size_t>(r0 + i) * exps.dn_row_bytes,
                                d_base + static_cast<size_t>(r0 + i + 1) * exps.dn_row_bytes,
                                hq_ptr, inter);
                            acc[i]     += rw * dv0;
                            acc[i + 1] += rw * dv1;
                        }
                        if (i < nr) {
                            float dv;
                            eval_iq_row_m<1>(exps.down_fmt, &dv,
                                d_base + static_cast<size_t>(r0 + i) * exps.dn_row_bytes, hq_ptr, inter);
                            acc[i] += rw * dv;
                        }
                    } else if (exps.down_fmt == MoeWeightFmt::Q2_A32) {
                        const QuantXInterI8* const hq_ptr[1] = {&hq64[ek]};
                        const auto* db = reinterpret_cast<const Q2A32SuperBlock*>(d_base);
                        const size_t i_sbs = static_cast<size_t>(inter / 256);
                        for (int i = 0; i < nr; ++i) {
                            float dv;
                            eval_q2_a32_row_vnni<1>(&dv, db + static_cast<size_t>(r0 + i) * i_sbs, hq_ptr, inter);
                            acc[i] += rw * dv;
                        }
                    } else {
                        const QuantXInterI8* const hq_ptr[1] = {&hq64[ek]};
                        const auto* db = reinterpret_cast<const Q3A32SuperBlock*>(d_base);
                        const size_t i_sbs = static_cast<size_t>(inter / 256);
                        for (int i = 0; i < nr; ++i) {
                            float dv;
                            eval_q3_a32_row_vnni<1>(&dv, db + static_cast<size_t>(r0 + i) * i_sbs, hq_ptr, inter);
                            acc[i] += rw * dv;
                        }
                    }
                }
                for (int i = 0; i < nr; ++i) out[r0 + i] = acc[i];
            }
        });
    }
}

/// Row-sliced up+gate+SiLU helper for verify8 Host-MoE: evaluates rows `[r0, r1)` of expert `eid`
/// across `M_TOK` tokens, writing directly into disjoint `h_f32[slot_ids[m]][r]`.
template <int M_TOK>
inline void eval_host_expert_upgate_rows_m(
    const LayerHostMoe& exps,
    int eid,
    const QuantXGroup64I8* const x64_ptrs[M_TOK],
    const QuantXQ8K* const x8k_ptrs[M_TOK],
    const int* slot_ids,
    float (*h_f32)[MAX_INTER],
    int D,
    int r0,
    int r1
) {
    const uint8_t* u_base = exps.up_raw + static_cast<size_t>(eid) * exps.up_exp_bytes;
    const uint8_t* g_base = exps.gate_raw + static_cast<size_t>(eid) * exps.gate_exp_bytes;
    if (exps.up_fmt == exps.gate_fmt) {
        for (int r = r0; r < r1; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_any_dual_row_m<M_TOK>(exps.up_fmt, u_m, g_m,
                u_base + static_cast<size_t>(r) * exps.up_row_bytes,
                g_base + static_cast<size_t>(r) * exps.gate_row_bytes,
                x64_ptrs, x8k_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[slot_ids[m]][r] = u_m[m] * silu_f32(g_m[m]);
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            float u_m[M_TOK], g_m[M_TOK];
            eval_any_row_m<M_TOK>(exps.up_fmt, u_m, u_base + static_cast<size_t>(r) * exps.up_row_bytes, x64_ptrs, x8k_ptrs, D);
            eval_any_row_m<M_TOK>(exps.gate_fmt, g_m, g_base + static_cast<size_t>(r) * exps.gate_row_bytes, x64_ptrs, x8k_ptrs, D);
            for (int m = 0; m < M_TOK; ++m) h_f32[slot_ids[m]][r] = u_m[m] * silu_f32(g_m[m]);
        }
    }
}

/// Row-sliced down-projection helper for verify8 Host-MoE: evaluates rows `[r0, r1)` of expert `eid`
/// across `M_TOK` pre-quantized intermediate slots, writing directly into `slot_out[slot_ids[m] * D + r]`.
template <int M_TOK>
inline void eval_host_expert_down_rows_m(
    const LayerHostMoe& exps,
    int eid,
    const QuantXInterI8* const hq64_ptrs[M_TOK],
    const QuantXQ8KInter* const hq8k_ptrs[M_TOK],
    const int* slot_ids,
    float* slot_out,
    int D,
    int inter,
    int r0,
    int r1
) {
    const uint8_t* d_base = exps.down_raw + static_cast<size_t>(eid) * exps.dn_exp_bytes;
    if (exps.down_uses_q8k()) {
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float d0_m[M_TOK], d1_m[M_TOK];
            eval_iq_dual_row_m<M_TOK>(exps.down_fmt, d0_m, d1_m,
                d_base + static_cast<size_t>(r) * exps.dn_row_bytes,
                d_base + static_cast<size_t>(r + 1) * exps.dn_row_bytes,
                hq8k_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) {
                float* dst = slot_out + static_cast<size_t>(slot_ids[m]) * D;
                dst[r]     = d0_m[m];
                dst[r + 1] = d1_m[m];
            }
        }
        if (r < r1) {
            float d_m[M_TOK];
            eval_iq_row_m<M_TOK>(exps.down_fmt, d_m, d_base + static_cast<size_t>(r) * exps.dn_row_bytes, hq8k_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
        }
    } else if (exps.down_fmt == MoeWeightFmt::Q2_A32) {
        const auto* db = reinterpret_cast<const Q2A32SuperBlock*>(d_base);
        const size_t i_sbs = static_cast<size_t>(inter / 256);
        for (int r = r0; r < r1; ++r) {
            float d_m[M_TOK];
            eval_q2_a32_row_vnni<M_TOK>(d_m, db + static_cast<size_t>(r) * i_sbs, hq64_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
        }
    } else {
        const auto* db = reinterpret_cast<const Q3A32SuperBlock*>(d_base);
        const size_t i_sbs = static_cast<size_t>(inter / 256);
        for (int r = r0; r < r1; ++r) {
            float d_m[M_TOK];
            eval_q3_a32_row_vnni<M_TOK>(d_m, db + static_cast<size_t>(r) * i_sbs, hq64_ptrs, inter);
            for (int m = 0; m < M_TOK; ++m) slot_out[static_cast<size_t>(slot_ids[m]) * D + r] = d_m[m];
        }
    }
}

/// Reusable scratch for DFlash2 verify8 Host-MoE (`T <= 8`, `topk <= 8`).
/// Allocated once inside `npu_verify8::Impl` when any layer uses Host-MoE so verify incurs zero
/// per-layer heap allocations and keeps worker stack frames tiny (< 1 KB, safe on Windows).
struct HostMoeVerify8Work {
    static constexpr int MAX_T = 8;
    static constexpr int MAX_TOPK = 8;
    static constexpr int MAX_PAIRS = MAX_T * MAX_TOPK;

    struct Task {
        int eid = 0;
        int count = 0;
        int tok_idx[MAX_T] = {};
        int slot_idx[MAX_T] = {};
    };

    alignas(64) HostMoeQuantIn xq[MAX_T];
    Task tasks[MAX_PAIRS];
    int n_tasks = 0;
    alignas(64) float h_f32[MAX_PAIRS][MAX_INTER];
    alignas(64) QuantXInterI8 hq64[MAX_PAIRS];
    alignas(64) QuantXQ8KInter hq8k[MAX_PAIRS];
    std::vector<float> slot_out;  // MAX_PAIRS * D, resized once at init
};

/// Quantize verify inputs `x[T, D]` and group `(t, k)` pairs by unique expert id, sorted heaviest-first.
/// Runs on the caller thread overlapped with the in-flight NPU shared-expert gate/up projection.
inline void prepare_host_moe_verify8(
    HostMoeVerify8Work& w,
    const float* x,
    const int* topk_ids,
    const LayerHostMoe& exps,
    int T,
    int D,
    int topk
) {
    w.n_tasks = 0;
    if (T <= 0 || topk <= 0 || !exps.valid()) return;
    for (int t = 0; t < T; ++t) {
        w.xq[t].quantize_for(x + static_cast<size_t>(t) * D, D, exps);
    }
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int slot = t * topk + k;
            const int eid = topk_ids[slot];
            int ti = -1;
            for (int i = 0; i < w.n_tasks; ++i) {
                if (w.tasks[i].eid == eid && w.tasks[i].count < HostMoeVerify8Work::MAX_T) {
                    ti = i;
                    break;
                }
            }
            if (ti < 0) {
                ti = w.n_tasks++;
                w.tasks[ti].eid = eid;
                w.tasks[ti].count = 0;
            }
            const int m = w.tasks[ti].count++;
            w.tasks[ti].tok_idx[m] = t;
            w.tasks[ti].slot_idx[m] = slot;
        }
    }
    // Heaviest experts first for balanced dynamic work-stealing; tie-break by eid for deterministic schedule
    std::sort(w.tasks, w.tasks + w.n_tasks, [](const HostMoeVerify8Work::Task& a, const HostMoeVerify8Work::Task& b) {
        return a.count != b.count ? a.count > b.count : a.eid < b.eid;
    });
}

/// Evaluate all grouped unique experts for verify8 (`T <= 8`) on the persistent sleeping `q4m::pool()`
/// (logical cores, pinned physical-core-first on Windows, capped by `FLM_QWEN4_MOE_THREADS` if set).
/// Two-phase row-sliced dynamic work-stealing:
///   Phase 1: parallel over `(expert, inter_row_slice)` for up+gate+SiLU, with the final slice of each
///            expert quantizing its `count` intermediate slots in-cache (zero extra barrier).
///   Phase 2: parallel over `(expert, out_row_slice)` for down-projection.
/// Each expert weight row is read once across all tokens hitting it; slices eliminate heavy-expert stragglers
/// while leaving OpenMP prefill's physical-core thread count untouched.
inline void eval_host_moe_verify8(
    HostMoeVerify8Work& w,
    const LayerHostMoe& exps,
    int D,
    int inter
) {
    if (w.n_tasks <= 0 || !exps.valid()) return;
    q4m::host_pool& pool = q4m::pool();
    static const int max_w = [&] {
        int n = pool.threads();
        if (const char* env = std::getenv("FLM_QWEN4_MOE_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = std::min(n, v);
        }
        return std::max(1, n);
    }();
    float* const slot_out = w.slot_out.data();
    const bool dn_iq = exps.down_uses_q8k();

    constexpr int INTER_BLK = 128;
    constexpr int OUT_BLK = 256;
    const int n_inter_blks = (inter + INTER_BLK - 1) / INTER_BLK;
    const int n_out_blks = (D + OUT_BLK - 1) / OUT_BLK;
    const int total_p1 = w.n_tasks * n_inter_blks;
    const int total_p2 = w.n_tasks * n_out_blks;

    std::atomic<int> rem[HostMoeVerify8Work::MAX_PAIRS];
    for (int i = 0; i < w.n_tasks; ++i) rem[i].store(n_inter_blks, std::memory_order_relaxed);

    const int n_workers = std::min(max_w, std::max(total_p1, total_p2));
    std::atomic<int> next_p1{0};
    std::atomic<int> p1_pending{n_workers};
    std::atomic<int> next_p2{0};

    pool.run(static_cast<int64_t>(n_workers), [&](int64_t, int64_t, int) {
        // Phase 1: up + gate + SiLU (+ in-cache quantize on each expert's final slice)
        for (;;) {
            const int blk = next_p1.fetch_add(1, std::memory_order_relaxed);
            if (blk >= total_p1) break;
            const int ti = blk / n_inter_blks;
            const int ib = blk - ti * n_inter_blks;
            const int r0 = ib * INTER_BLK;
            const int r1 = std::min(r0 + INTER_BLK, inter);
            const auto& task = w.tasks[ti];
            const QuantXGroup64I8* x64_ptrs[HostMoeVerify8Work::MAX_T];
            const QuantXQ8K* x8k_ptrs[HostMoeVerify8Work::MAX_T];
            for (int m = 0; m < task.count; ++m) {
                const int t = task.tok_idx[m];
                x64_ptrs[m] = &w.xq[t].q64;
                x8k_ptrs[m] = &w.xq[t].q8k;
            }
            switch (task.count) {
                case 1: eval_host_expert_upgate_rows_m<1>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 2: eval_host_expert_upgate_rows_m<2>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 3: eval_host_expert_upgate_rows_m<3>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 4: eval_host_expert_upgate_rows_m<4>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 5: eval_host_expert_upgate_rows_m<5>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 6: eval_host_expert_upgate_rows_m<6>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                case 7: eval_host_expert_upgate_rows_m<7>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
                default: eval_host_expert_upgate_rows_m<8>(exps, task.eid, x64_ptrs, x8k_ptrs, task.slot_idx, w.h_f32, D, r0, r1); break;
            }
            if (rem[ti].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int m = 0; m < task.count; ++m) {
                    const int s = task.slot_idx[m];
                    if (dn_iq) w.hq8k[s].quantize(w.h_f32[s], inter);
                    else       w.hq64[s].quantize(w.h_f32[s], inter);
                }
            }
        }

        // Single-shot barrier between Phase 1 and Phase 2 (avoids a second pool sleep/wake per layer)
        if (p1_pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            p1_pending.notify_all();
        } else {
            for (int spin = 0; spin < 512; ++spin) {
                if (p1_pending.load(std::memory_order_acquire) == 0) break;
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
                _mm_pause();
#endif
            }
            for (int left; (left = p1_pending.load(std::memory_order_acquire)) != 0;) {
                p1_pending.wait(left, std::memory_order_acquire);
            }
        }

        // Phase 2: down projection
        for (;;) {
            const int blk = next_p2.fetch_add(1, std::memory_order_relaxed);
            if (blk >= total_p2) break;
            const int ti = blk / n_out_blks;
            const int ob = blk - ti * n_out_blks;
            const int r0 = ob * OUT_BLK;
            const int r1 = std::min(r0 + OUT_BLK, D);
            const auto& task = w.tasks[ti];
            const QuantXInterI8* hq64_ptrs[HostMoeVerify8Work::MAX_T];
            const QuantXQ8KInter* hq8k_ptrs[HostMoeVerify8Work::MAX_T];
            for (int m = 0; m < task.count; ++m) {
                const int s = task.slot_idx[m];
                hq64_ptrs[m] = &w.hq64[s];
                hq8k_ptrs[m] = &w.hq8k[s];
            }
            switch (task.count) {
                case 1: eval_host_expert_down_rows_m<1>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 2: eval_host_expert_down_rows_m<2>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 3: eval_host_expert_down_rows_m<3>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 4: eval_host_expert_down_rows_m<4>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 5: eval_host_expert_down_rows_m<5>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 6: eval_host_expert_down_rows_m<6>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                case 7: eval_host_expert_down_rows_m<7>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
                default: eval_host_expert_down_rows_m<8>(exps, task.eid, hq64_ptrs, hq8k_ptrs, task.slot_idx, slot_out, D, inter, r0, r1); break;
            }
        }
    });
}

/// Deterministic reduction for verify8 Host-MoE:
/// `out[t, d] = sgate[t] * sd[t, d] + sum_{k=0..topk-1} topk_weights[t, k] * slot_out[(t * topk + k) * D + d]`.
inline void reduce_host_moe_verify8(
    float* out,
    const float* slot_out,
    const float* topk_weights,
    const float* sd,
    const float* sgate,
    int T,
    int D,
    int topk
) {
    for (int t = 0; t < T; ++t) {
        float* dst = out + static_cast<size_t>(t) * D;
        const float* s_row = sd + static_cast<size_t>(t) * D;
        const float sg = sgate[t];
        int d = 0;
#if defined(__AVX512F__)
        const __m512 vsg = _mm512_set1_ps(sg);
        for (; d + 15 < D; d += 16) {
            __m512 acc = _mm512_mul_ps(vsg, _mm512_loadu_ps(s_row + d));
            for (int k = 0; k < topk; ++k) {
                const __m512 vw = _mm512_set1_ps(topk_weights[t * topk + k]);
                const float* src = slot_out + static_cast<size_t>(t * topk + k) * D + d;
                acc = _mm512_fmadd_ps(vw, _mm512_loadu_ps(src), acc);
            }
            _mm512_storeu_ps(dst + d, acc);
        }
#endif
        for (; d < D; ++d) {
            float acc = sg * s_row[d];
            for (int k = 0; k < topk; ++k) {
                acc += topk_weights[t * topk + k] * slot_out[static_cast<size_t>(t * topk + k) * D + d];
            }
            dst[d] = acc;
        }
    }
}

}  // namespace vnni
}  // namespace q4m
