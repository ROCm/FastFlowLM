// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_forward.cpp
/// \brief Qwen4-35B-A3B on the host: the sequence state and the forward pass (fp32 activations)
/// \note  Semantics follow llama.cpp's qwen4exp graph (the Q-ref the E1 gate compares against):
///        attention: q/k rms-normed per head, NEOX rotation of the first 64 dims, scale 1/16, out * sigmoid(gate);
///                   past IDX_DENSE tokens a query keeps the IDX_TOPK pools of 4 keys the indexer scores best + the
///                   incomplete tail (QSA)
///        GDN:       short conv + silu, L2 norm of q and k, delta rule per v head (v head j reads k head j / 2),
///                   rms(o) * ssm_norm * sigmoid(z)
///        MoE:       softmax over 256 experts, top 8 renormalized, SiLU-GLU; shared expert * sigmoid(gate . x)
#include <algorithm>
#include <atomic>
#include <bit>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "qwen4_moe_gpu_attention.hpp"
#include "qwen4_moe_gpu_moe.hpp"
#include "qwen4_moe_host.hpp"
#include "qwen4_moe_pool.hpp"
#include "qwen4_moe_q4nx_file.hpp"
#include "qwen4_moe_res16.hpp"
#include "qwen4_moe_xbfp.hpp"

namespace q4m {

// =============================================================================
// small helpers
// =============================================================================
namespace {

inline float bf2f(u16 v) {
    const uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// \brief fp32 -> bf16, round to nearest even (values here are finite)
inline u16 f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (u16)(u >> 16);
}

/// \brief n % 16 == 0
inline float dot(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    return _mm512_reduce_add_ps(acc);
}

inline float dot_bf16(const u16* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) acc = _mm512_fmadd_ps(load_bf16x16(a + i), _mm512_loadu_ps(b + i), acc);
    return _mm512_reduce_add_ps(acc);
}

/// \brief y = x / rms(x) * g (g fp32 or bf16, or none); y may alias x; n % 16 == 0
template <typename G>
inline void rms_norm(float* y, const float* x, const G* g, int n) {
    const __m512 inv = _mm512_set1_ps(1.0f / std::sqrt(dot(x, x, n) / n + EPS));
    for (int i = 0; i < n; i += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(x + i), inv);
        if constexpr (std::is_same_v<G, u16>) v = g ? _mm512_mul_ps(v, load_bf16x16(g + i)) : v;
        else v = g ? _mm512_mul_ps(v, _mm512_loadu_ps(g + i)) : v;
        _mm512_storeu_ps(y + i, v);
    }
}

/// \brief clamped: -ffast-math assumes no infinities, so exp() must not overflow (mixer gates reach |x| > 100)
inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-std::clamp(x, -80.0f, 80.0f))); }
inline float silu(float x) { return x * sigmoid(x); }
inline float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

/// \brief exp of 16 lanes, |x| <= 87: x = n ln2 + r, a degree-6 polynomial of r (within about 1 ulp of std::exp)
inline __m512 exp16(__m512 x) {
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

/// \brief sigmoid of 16 lanes, clamped as sigmoid()
inline __m512 sigmoid16(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-80.0f)), _mm512_set1_ps(80.0f));
    const __m512 one = _mm512_set1_ps(1.0f);
    return _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

/// \brief silu of 16 lanes, as silu()
/// \note The host's exp() loops use these vectors: a compiler without a vector math library (MSVC) calls std::exp()
///       one value at a time (Windows 2K prefill: the GDN conv and gate about 3x slower than on Linux)
inline __m512 silu16(__m512 x) { return _mm512_mul_ps(x, sigmoid16(x)); }

/// \brief 16 fp32 -> bf16 as f2bf()
inline void store_bf16x16(u16* p, __m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

/// \brief NEOX rotation of the first ROPE_DIMS dims of one head: pairs (i, i + 32), angle pos[sec(i)] ROPE_THETA^(-2 i / 64)
///        with the interleaved M-RoPE sections: pair i takes h if i % 3 == 1 (i < 3 * 11), w if i % 3 == 2 (i < 3 * 10),
///        else t. pos = (t, h, w); a text position has t = h = w.
constexpr int ROPE_H = ROPE_DIMS / 2;

/// \brief the cos (c) and sin (s) of rope()'s ROPE_H angles at pos: the same for every head of a token
inline void rope_cs(const int* pos, float* c, float* s) {
    constexpr int H = ROPE_H;
    static const std::vector<double> inv = [] {
        std::vector<double> v(H);
        for (int i = 0; i < H; i++) v[i] = std::pow((double)ROPE_THETA, -2.0 * i / ROPE_DIMS);
        return v;
    }();
    static const std::array<int, H> sec = [] {
        std::array<int, H> v{};
        for (int i = 0; i < H; i++)
            v[i] = i % 3 == 1 && i < 3 * MROPE_SECTION[1] ? 1 : i % 3 == 2 && i < 3 * MROPE_SECTION[2] ? 2 : 0;
        return v;
    }();
    for (int i = 0; i < H; i++) {
        const double th = pos[sec[i]] * inv[i];
        c[i] = (float)std::cos(th);
        s[i] = (float)std::sin(th);
    }
}

/// \brief rope() with the angles' cos and sin from rope_cs()
inline void rope(float* x, const float* c, const float* s) {
    constexpr int H = ROPE_H;
    for (int i = 0; i < H; i++) {
        const float a = x[i], b = x[i + H];
        x[i] = a * c[i] - b * s[i];
        x[i + H] = a * s[i] + b * c[i];
    }
}

inline void rope(float* x, const int* pos) {
    float c[ROPE_H], s[ROPE_H];
    rope_cs(pos, c, s);
    rope(x, c, s);
}

/// \brief silu of the GDH channels v of a q or k head (or a quarter v head), then (l2) their L2 norm
///        x / sqrt(sum x^2 + eps), stored at y
inline void silu_l2_store(float* y, __m512* v, bool l2) {
    constexpr int NV = GDH / 16;
    __m512 acc = _mm512_setzero_ps();
    for (int q = 0; q < NV; q++) {
        v[q] = silu16(v[q]);
        acc = _mm512_fmadd_ps(v[q], v[q], acc);
    }
    const __m512 inv = _mm512_set1_ps(l2 ? 1.0f / std::sqrt(_mm512_reduce_add_ps(acc) + EPS) : 1.0f);
    for (int q = 0; q < NV; q++) _mm512_storeu_ps(y + q * 16, _mm512_mul_ps(v[q], inv));
}

}  // namespace

// =============================================================================
// quantized matmul: y[T][N] = x[T][K] W^T
// =============================================================================
// A 32-row block of W is decoded into a column-major fp32 tile [K][32] (one column = the 32 rows' values for one input
// channel), then each token is an outer-product walk over the columns: no horizontal sums, and the tile is read once
// per 8 tokens.
namespace {

/// \brief one q4nx block (32 rows x 256 columns) into tile[c * 32 + r]
void decode_block(float* tile, const u8* blk, qfmt fmt) {
    __m512 sc[2], mn[2];
    if (fmt == qfmt::q4k) {
        // s8[8][32], m8[8][32], q[256][16], bf16 S[32], bf16 M[32] (stored negated)
        const u8* s8 = blk;
        const u8* m8 = blk + 256;
        const u8* qs = blk + 512;
        const u16* S = reinterpret_cast<const u16*>(blk + 4608);
        const u16* M = reinterpret_cast<const u16*>(blk + 4672);
        const __m512 S0 = load_bf16x16(S), S1 = load_bf16x16(S + 16);
        const __m512 M0 = load_bf16x16(M), M1 = load_bf16x16(M + 16);
        for (int g = 0; g < 8; g++) {
            const __m128i* sp = reinterpret_cast<const __m128i*>(s8 + g * 32);
            const __m128i* mp = reinterpret_cast<const __m128i*>(m8 + g * 32);
            sc[0] = _mm512_mul_ps(S0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp))));
            sc[1] = _mm512_mul_ps(S1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp + 1))));
            mn[0] = _mm512_mul_ps(M0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp))));
            mn[1] = _mm512_mul_ps(M1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp + 1))));
            for (int c = g * 32; c < g * 32 + 32; c++) {
                const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + c * 16));
                const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
                // byte k of a column: rows 2k (low nibble), 2k + 1 (high)
                const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)));
                const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)));
                _mm512_storeu_ps(tile + c * 32, _mm512_fmadd_ps(q0, sc[0], mn[0]));
                _mm512_storeu_ps(tile + c * 32 + 16, _mm512_fmadd_ps(q1, sc[1], mn[1]));
            }
        }
    } else {
        // bf16 d[8][32], int8 q[256][32]
        const u16* d = reinterpret_cast<const u16*>(blk);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 512);
        for (int g = 0; g < 8; g++) {
            sc[0] = load_bf16x16(d + g * 32);
            sc[1] = load_bf16x16(d + g * 32 + 16);
            for (int c = g * 32; c < g * 32 + 32; c++) {
                const __m128i* p = reinterpret_cast<const __m128i*>(qs + c * 32);
                const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p)));
                const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p + 1)));
                _mm512_storeu_ps(tile + c * 32, _mm512_mul_ps(q0, sc[0]));
                _mm512_storeu_ps(tile + c * 32 + 16, _mm512_mul_ps(q1, sc[1]));
            }
        }
    }
}

/// \brief y[i][0 .. 31] = x[i] . tile, NT tokens
template <int NT>
inline void mm_rows(float* y, int ldy, const float* tile, int K, const float* x, int ldx) {
    __m512 acc[NT][2];
    for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = _mm512_setzero_ps();
    for (int c = 0; c < K; c++) {
        const __m512 w0 = _mm512_loadu_ps(tile + c * 32);
        const __m512 w1 = _mm512_loadu_ps(tile + c * 32 + 16);
        for (int i = 0; i < NT; i++) {
            const __m512 xb = _mm512_set1_ps(x[(size_t)i * ldx + c]);
            acc[i][0] = _mm512_fmadd_ps(xb, w0, acc[i][0]);
            acc[i][1] = _mm512_fmadd_ps(xb, w1, acc[i][1]);
        }
    }
    for (int i = 0; i < NT; i++) {
        _mm512_storeu_ps(y + (size_t)i * ldy, acc[i][0]);
        _mm512_storeu_ps(y + (size_t)i * ldy + 16, acc[i][1]);
    }
}

void mm_tile(float* y, int ldy, const float* tile, int K, const float* x, int ldx, int T) {
    int t = 0;
    for (; t + 8 <= T; t += 8) mm_rows<8>(y + (size_t)t * ldy, ldy, tile, K, x + (size_t)t * ldx, ldx);
    float* yt = y + (size_t)t * ldy;
    const float* xt = x + (size_t)t * ldx;
    switch (T - t) {
        case 7: mm_rows<7>(yt, ldy, tile, K, xt, ldx); break;
        case 6: mm_rows<6>(yt, ldy, tile, K, xt, ldx); break;
        case 5: mm_rows<5>(yt, ldy, tile, K, xt, ldx); break;
        case 4: mm_rows<4>(yt, ldy, tile, K, xt, ldx); break;
        case 3: mm_rows<3>(yt, ldy, tile, K, xt, ldx); break;
        case 2: mm_rows<2>(yt, ldy, tile, K, xt, ldx); break;
        case 1: mm_rows<1>(yt, ldy, tile, K, xt, ldx); break;
        default: break;
    }
}

/// \brief mm_tile() of one row block with the weights decoded in registers, not through the tile (a few tokens: the
///        tile's store and reload cost more than the products): the same values, summed in the same order
template <int NT, bool Q4K>
void mm_direct(float* y, int ldy, const qmat& w, int rb, const float* x, int ldx) {
    __m512 acc[NT][2];
    for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = _mm512_setzero_ps();
    for (int cb = 0; cb < w.col_blocks(); cb++) {
        const u8* blk = w.block(rb, cb);
        const float* xb = x + (size_t)cb * QCOLS;
        __m512 sc[2], mn[2];
        __m512 S0, S1, M0, M1;
        if constexpr (Q4K) {
            const u16* S = reinterpret_cast<const u16*>(blk + 4608);
            const u16* M = reinterpret_cast<const u16*>(blk + 4672);
            S0 = load_bf16x16(S), S1 = load_bf16x16(S + 16), M0 = load_bf16x16(M), M1 = load_bf16x16(M + 16);
        }
        for (int g = 0; g < 8; g++) {
            if constexpr (Q4K) {
                const __m128i* sp = reinterpret_cast<const __m128i*>(blk + g * 32);
                const __m128i* mp = reinterpret_cast<const __m128i*>(blk + 256 + g * 32);
                sc[0] = _mm512_mul_ps(S0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp))));
                sc[1] = _mm512_mul_ps(S1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp + 1))));
                mn[0] = _mm512_mul_ps(M0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp))));
                mn[1] = _mm512_mul_ps(M1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp + 1))));
            } else {
                const u16* d = reinterpret_cast<const u16*>(blk);
                sc[0] = load_bf16x16(d + g * 32);
                sc[1] = load_bf16x16(d + g * 32 + 16);
            }
            for (int c = g * 32; c < g * 32 + 32; c++) {
                __m512 w0, w1;
                if constexpr (Q4K) {
                    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 512 + c * 16));
                    const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
                    w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), sc[0], mn[0]);
                    w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), sc[1], mn[1]);
                } else {
                    const __m128i* p = reinterpret_cast<const __m128i*>(blk + 512 + c * 32);
                    w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p))), sc[0]);
                    w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p + 1))), sc[1]);
                }
                for (int i = 0; i < NT; i++) {
                    const __m512 xv = _mm512_set1_ps(xb[(size_t)i * ldx + c]);
                    acc[i][0] = _mm512_fmadd_ps(xv, w0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(xv, w1, acc[i][1]);
                }
            }
        }
    }
    for (int i = 0; i < NT; i++) {
        _mm512_storeu_ps(y + (size_t)i * ldy, acc[i][0]);
        _mm512_storeu_ps(y + (size_t)i * ldy + 16, acc[i][1]);
    }
}

template <bool Q4K>
void mm_direct_t(float* y, int ldy, const qmat& w, int rb, const float* x, int ldx, int T) {
    switch (T) {
        case 8: mm_direct<8, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 7: mm_direct<7, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 6: mm_direct<6, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 5: mm_direct<5, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 4: mm_direct<4, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 3: mm_direct<3, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 2: mm_direct<2, Q4K>(y, ldy, w, rb, x, ldx); break;
        case 1: mm_direct<1, Q4K>(y, ldy, w, rb, x, ldx); break;
        default: break;
    }
}

/// \brief one matmul of a batch: y[T][w.N] (row stride ldy) = x[T][w.K] (row stride ldx) W^T
struct mm_job {
    qmat w;
    const float* x;
    int ldx;
    int T;
    float* y;
    int ldy;
};

/// \brief the calling thread's tile, at least kmax x 32: it lives as long as the thread
float* qmm_tile(int kmax) {
    static thread_local std::vector<float> tile;
    if (tile.size() < (size_t)kmax * QROWS) tile.resize((size_t)kmax * QROWS);
    return tile.data();
}

/// \brief Q4M_ACTQ=1 (diagnostic): round the activations the way llama.cpp's CPU matmuls do before the dot products,
///        Q8_K (256 values, fp32 scale) for Q4_K weights, Q8_0 (32 values, fp16 scale) for Q8_0 weights
void fake_quant(float* x, int n, qfmt fmt) {
    const int blk = fmt == qfmt::q4k ? 256 : 32;
    for (int b = 0; b < n; b += blk) {
        float* v = x + b;
        float amax = 0.0f, mx = 0.0f;
        for (int j = 0; j < blk; j++)
            if (std::fabs(v[j]) > amax) amax = std::fabs(v[j]), mx = v[j];
        if (amax == 0.0f) continue;
        if (fmt == qfmt::q4k) {
            const float is = -127.0f / mx;
            for (int j = 0; j < blk; j++) v[j] = std::min(127.0f, std::nearbyint(is * v[j])) / is;
        } else {
            const float d = amax / 127.0f, d16 = _mm512_cvtss_f32(_mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_set1_ps(d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));  // fp16 round trip
            for (int j = 0; j < blk; j++) v[j] = std::round(v[j] / d) * d16;
        }
    }
}

/// \brief all jobs in one parallel region, one work item per 32-row block
void qmm(const std::vector<mm_job>& jobs_in) {
    static const bool actq = std::getenv("Q4M_ACTQ") != nullptr;
    std::vector<mm_job> jobs = jobs_in;
    std::vector<std::vector<float>> xq(actq ? jobs.size() : 0);
    for (size_t j = 0; j < xq.size(); j++) {
        mm_job& jb = jobs[j];
        xq[j].resize((size_t)jb.T * jb.w.K);
        for (int t = 0; t < jb.T; t++) {
            std::memcpy(xq[j].data() + (size_t)t * jb.w.K, jb.x + (size_t)t * jb.ldx, jb.w.K * sizeof(float));
            fake_quant(xq[j].data() + (size_t)t * jb.w.K, jb.w.K, jb.w.fmt);
        }
        jb.x = xq[j].data();
        jb.ldx = jb.w.K;
    }
    std::vector<std::pair<int, int>> work;
    int kmax = 0;
    for (int j = 0; j < (int)jobs.size(); j++) {
        if (jobs[j].T <= 0) continue;
        kmax = std::max(kmax, jobs[j].w.K);
        for (int rb = 0; rb < jobs[j].w.row_blocks(); rb++) work.emplace_back(j, rb);
    }
    if (work.empty()) return;
    // Q4M_QMM_DIRECT=0: every job through the tile
    static const bool direct = [] { const char* e = std::getenv("Q4M_QMM_DIRECT"); return !e || std::atoi(e) != 0; }();
    par_dynamic((int64_t)work.size(), [&](int64_t i, int) {
        const mm_job& jb = jobs[work[i].first];
        const int rb = work[i].second;
        if (direct && jb.T <= 8) {
            if (jb.w.fmt == qfmt::q4k) mm_direct_t<true>(jb.y + (size_t)rb * QROWS, jb.ldy, jb.w, rb, jb.x, jb.ldx, jb.T);
            else mm_direct_t<false>(jb.y + (size_t)rb * QROWS, jb.ldy, jb.w, rb, jb.x, jb.ldx, jb.T);
            return;
        }
        float* const tile = qmm_tile(kmax);
        for (int cb = 0; cb < jb.w.col_blocks(); cb++) decode_block(tile + (size_t)cb * QCOLS * QROWS, jb.w.block(rb, cb), jb.w.fmt);
        mm_tile(jb.y + (size_t)rb * QROWS, jb.ldy, tile, jb.w.K, jb.x, jb.ldx, jb.T);
    });
}

/// \brief y[T][w.N] = x[T][w.K] W^T, packed rows
void qmm1(const qmat& w, const float* x, int T, float* y) { qmm({{w, x, w.K, T, y, w.N}}); }

inline __m512 load16(const float* p) { return _mm512_loadu_ps(p); }
inline __m512 load16(const u16* p) { return load_bf16x16(p); }

/// \brief y[t * ldy + n] = x[t * ldx ..] . w[n * ldw ..] over K (a multiple of 16) for t < T, n < N; tiles of
///        6 tokens x 4 rows, so each weight row is read once per 6 tokens
template <typename W>
void gemm_nt(float* y, int ldy, const float* x, int ldx, const W* w, int ldw, int T, int N, int K) {
    constexpr int TB = 6, NB = 4;
    const int tb = (T + TB - 1) / TB, nb = (N + NB - 1) / NB;
    par_for((int64_t)tb * nb, [&](int64_t ib) {
        const int t0 = (int)(ib / nb) * TB, n0 = (int)(ib % nb) * NB;
        const float* xp[TB];
        const W* wp[NB];
        for (int i = 0; i < TB; i++) xp[i] = x + (size_t)std::min(t0 + i, T - 1) * ldx;
        for (int j = 0; j < NB; j++) wp[j] = w + (size_t)std::min(n0 + j, N - 1) * ldw;
        __m512 acc[TB][NB];
        for (int i = 0; i < TB; i++)
            for (int j = 0; j < NB; j++) acc[i][j] = _mm512_setzero_ps();
        for (int k = 0; k < K; k += 16) {
            __m512 wv[NB];
            for (int j = 0; j < NB; j++) wv[j] = load16(wp[j] + k);
            for (int i = 0; i < TB; i++) {
                const __m512 xv = _mm512_loadu_ps(xp[i] + k);
                for (int j = 0; j < NB; j++) acc[i][j] = _mm512_fmadd_ps(xv, wv[j], acc[i][j]);
            }
        }
        for (int i = 0; i < TB && t0 + i < T; i++)
            for (int j = 0; j < NB && n0 + j < N; j++) y[(size_t)(t0 + i) * ldy + n0 + j] = _mm512_reduce_add_ps(acc[i][j]);
    });
}

// threads of the host work in a pass of one token: the delta rule, attention and the small projections (the other
// loops run serial at T == 1). Runs on pool() capped to DECODE_THREADS (waking all pool threads costs more than the
// work: p128 decode, forward ms/token: all 32 threads 86, 8 threads 69, 4 threads 67, serial 106; keeping OpenMP here
// left 3 libgomp workers spinning through every NPU wait, burning ~2.5 cores / 6-8 W, issue #1732).
constexpr int DECODE_THREADS = 4;

/// \brief y[T][N] = x[T][K] W^T for a bf16 or fp32 [N][K] matrix (the small projections)
template <typename W>
void dense_mm(float* y, const W* w, int N, int K, const float* x, int T) {
    if (T >= 16 && K % 16 == 0) return gemm_nt(y, N, x, K, w, K, T, N, K);
    auto row = [&](int64_t i) {
        const int t = (int)(i / N), n = (int)(i % N);
        if constexpr (std::is_same_v<W, u16>)
            y[i] = dot_bf16(w + (size_t)n * K, x + (size_t)t * K, K);
        else
            y[i] = dot(w + (size_t)n * K, x + (size_t)t * K, K);
    };
    if (T > 1) return par_for((int64_t)T * N, row);
    pool().run((int64_t)N, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; i++) row(i);
    }, DECODE_THREADS);
}

}  // namespace

// =============================================================================
// the sequence state
// =============================================================================
struct model::state {
    int max_len = 0;
    int chunk = 512;                       // run() takes at most this many tokens per pass
    std::vector<int> tokens;               // the sequence so far (the n-gram hash reads the two before each token)
    std::vector<int> pos;                  // [max_len][3]: each token's M-RoPE (t, h, w) position
    int next_pos = 0;                      // the next text token's position
    // full-attention layers
    std::vector<u16> kc[N_ATTN], vc[N_ATTN];   // bf16 [max_len][KVD]; keys normed + rotated
    std::vector<float> idx_raw[N_ATTN];        // [max_len][IDX_DH]: the indexer's raw keys
    std::vector<float> idx_pool[N_ATTN];       // [max_len / IDX_POOL][IDX_DH]: complete pools' keys, normed + rotated
    // GDN layers (index il)
    std::vector<float> conv[NL];               // [GCONV - 1][GCONV_CH]: the raw q, k, v of position p at p % 3
    std::vector<float> ssm[NL];                // [GV_H][GDH (k)][GDH (v)]
    // layer PLE_LAYER: its conv's input of position p at p % PLE_HIST
    std::vector<float> ple_hist;               // [PLE_HIST][HCD]

    // a speculative pass (model::spec_begin): the recurrent state above stays as the pass found it; the pass records
    // its rows here, and the delta states it ends with (spec_commit keeps all T tokens: swapped in)
    struct spec_pass {
        bool armed = false, on = false;
        int P0 = 0, T = 0, next0 = 0;          // next0: next_pos before the pass
        std::vector<float> qkv[NL];           // [T][GCONV_CH]: the raw q, k, v (the conv ring's rows)
        std::vector<float> c[NL];              // [T][GCONV_CH]: the conv'd q, k, v (the delta rule's input)
        std::vector<float> al[NL], be[NL];     // [T][GV_H]
        std::vector<float> ssm[NL];            // the delta states after all T tokens
        std::vector<float> ple_nrm;            // [T][HCD]: the PLE history's rows
    } spec;

    // a pass's work buffers, not sequence state: grown to the largest pass and kept (a fresh 64 MB vector per block
    // costs its page faults every time), never cleared; every user writes what it reads
    enum { SC_RES, SC_X, SC_OUT, SC_XN, SC_GATE, SC_Y, SC_A, SC_B, SC_C, SC_D, SC_O, SC_NRM, SC_IQ, SC_N };
    std::vector<float> scratch[SC_N];
    // the PLE block's table rows and products of a pass (posted on side for a decode pass: they read the ids only)
    std::vector<float> ple_emb, ple_key, ple_value;
    side_thread side;
    float* buf(int k, size_t n) {
        if (scratch[k].size() < n) scratch[k].resize(n);
        return scratch[k].data();
    }

    void clear() {
        tokens.clear();
        next_pos = 0;
        spec.armed = spec.on = false;
        for (int il = 0; il < NL; il++) {
            std::fill(conv[il].begin(), conv[il].end(), 0.0f);
            std::fill(ssm[il].begin(), ssm[il].end(), 0.0f);
        }
        std::fill(ple_hist.begin(), ple_hist.end(), 0.0f);
    }

    std::vector<u16> res16;   // a long pass's bf16 residual (qwen4_moe_res16.hpp), a work buffer as scratch

    std::unique_ptr<gpu_attention> gpu;
    bool gpu_init = false, gpu_dual = false, gpu_auto = false;
    int gpu_heads = 0;
    int gpu_choice[2] = {-1, -1};   // unset until timed: dense and sparse have different costs
    bool gpu_used = false;

    std::unique_ptr<gpu_moe> gmoe;
    bool gmoe_init = false, gmoe_dual = false, gmoe_used = false;

    void init_gpu();
    void disable_gpu(const std::string& why);
    void init_gpu_moe(bool has_host_moe);
    void disable_gpu_moe(const std::string& why);
};

void model::state::disable_gpu(const std::string& why) {
    std::fprintf(stderr, "qwen4_moe: GPU prefill attention disabled (%s); using the NPU/host\n", why.c_str());
    gpu.reset();
}

void model::state::disable_gpu_moe(const std::string& why) {
    std::fprintf(stderr, "qwen4_moe: GPU routed MoE disabled (%s); using CPU VNNI\n", why.c_str());
    gmoe.reset();
    gmoe_dual = false;
}

void model::state::init_gpu_moe(bool has_host_moe) {
    if (std::exchange(gmoe_init, true)) return;
    if (!has_host_moe) return;
    const char* env = std::getenv("Q4M_GPU_MOE");
    if (env && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0)) return;
    std::string why;
    gmoe = gpu_moe::create(why);
    if (!gmoe) return disable_gpu_moe(why);
    const char* dual_env = std::getenv("Q4M_GPU_MOE_DUAL");
    gmoe_dual = dual_env ? (std::strcmp(dual_env, "0") != 0) : gmoe->policy().allow_dual_overlap;
    std::fprintf(stderr, "qwen4_moe: GPU routed MoE ready on %s (cus=%d, min_T=%d, dual=%d)\n",
                 gmoe->device().c_str(), gmoe->policy().physical_cus, gmoe->policy().min_tokens, gmoe_dual ? 1 : 0);
}

void model::state::init_gpu() {
    if (std::exchange(gpu_init, true)) return;
    const std::string share = std::getenv("Q4M_GPU_HEADS") ? std::getenv("Q4M_GPU_HEADS") : "0";
    if (share.empty() || share == "0") return;
    gpu_auto = share == "auto";
    if (gpu_auto) gpu_heads = NH / 2;
    else if (share == "4" || share == "8" || share == "12") gpu_heads = std::stoi(share);
    else return disable_gpu("Q4M_GPU_HEADS must be 0, 4, 8, 12 or auto");
    const char* dual = std::getenv("Q4M_GPU_DUAL_CHUNK");
    gpu_dual = dual && std::strcmp(dual, "1") == 0;
    std::string why;
    gpu = gpu_attention::create(why);
    if (!gpu) return disable_gpu(why);
    std::fprintf(stderr, "qwen4_moe: GPU prefill attention ready on %s (heads=%s, dual=%d)\n",
                 gpu->device().c_str(), share.c_str(), gpu_dual);
}

model::model() : w_(std::make_unique<weights>()), ple_(std::make_unique<ple_table>()), s_(std::make_unique<state>()) {}
model::~model() {
    try {
        if (imatrix_ && imatrix_->active && imatrix_->tokens_seen > 0 && !imatrix_->out_path.empty()) {
            std::ofstream ofs(imatrix_->out_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                std::fprintf(stderr, "[QWEN4_IMATRIX] ERROR: cannot open %s for writing\n", imatrix_->out_path.c_str());
                return;
            }
            // Magic IMT2 (0x32544D49): per-layer up_gate [D] + per-expert down [NE * FF]
            const uint32_t hdr[6] = {
                0x32544D49u, (uint32_t)NL, (uint32_t)D, (uint32_t)FF, (uint32_t)NE,
                (uint32_t)std::min<uint64_t>(imatrix_->tokens_seen, 0xFFFFFFFFull)
            };
            ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            std::vector<float> norm_ug(D), norm_dn((size_t)NE * FF);
            for (int il = 0; il < NL; ++il) {
                double m_ug = 0.0;
                for (int d = 0; d < D; ++d) m_ug += imatrix_->up_gate_sq[il][d];
                m_ug = (m_ug > 1e-12) ? (m_ug / D) : 1.0;
                for (int d = 0; d < D; ++d) norm_ug[d] = (float)std::min(100.0, imatrix_->up_gate_sq[il][d] / m_ug);
                for (int e = 0; e < NE; ++e) {
                    const double* src = imatrix_->down_sq[il].data() + (size_t)e * FF;
                    float* dst = norm_dn.data() + (size_t)e * FF;
                    double m_dn = 0.0;
                    for (int i = 0; i < FF; ++i) m_dn += src[i];
                    if (imatrix_->down_cnt[il][e] > 0 && m_dn > 1e-12) {
                        const double mean = m_dn / FF;
                        for (int i = 0; i < FF; ++i) dst[i] = (float)std::min(100.0, src[i] / mean);
                    } else {
                        for (int i = 0; i < FF; ++i) dst[i] = 1.0f;
                    }
                }
                ofs.write(reinterpret_cast<const char*>(norm_ug.data()), norm_ug.size() * sizeof(float));
                ofs.write(reinterpret_cast<const char*>(norm_dn.data()), norm_dn.size() * sizeof(float));
            }
            ofs.flush();
            if (ofs) {
                std::fprintf(stderr, "[QWEN4_IMATRIX] Saved IMT2 %s (%d layers, %d experts/layer, %llu tokens)\n",
                             imatrix_->out_path.c_str(), NL, NE, (unsigned long long)imatrix_->tokens_seen);
            } else {
                std::fprintf(stderr, "[QWEN4_IMATRIX] ERROR: failed writing %s (disk full or I/O error)\n",
                             imatrix_->out_path.c_str());
            }
        }
    } catch (...) {}
}

int model::max_length() const { return s_->max_len; }
int model::position() const { return (int)s_->tokens.size(); }
const std::vector<int>& model::tokens() const { return s_->tokens; }
int model::next_position() const { return s_->next_pos; }
const int* model::positions() const { return s_->pos.data(); }

void model::set_max_length(int max_len) {
    if (max_len <= 0) throw std::runtime_error("qwen4_moe: max length must be positive");
    state& s = *s_;
    if (s.ple_hist.empty()) {
        for (int il = 0; il < NL; il++)
            if (!is_attn(il)) {
                s.conv[il].assign((size_t)(GCONV - 1) * GCONV_CH, 0.0f);
                s.ssm[il].assign((size_t)GV_H * GDH * GDH, 0.0f);
            }
        s.ple_hist.assign((size_t)PLE_HIST * HCD, 0.0f);
    }
    if ((int)s.tokens.size() > max_len) s.clear();
    s.pos.resize((size_t)max_len * 3);
    for (int a = 0; a < N_ATTN; a++) {
        s.kc[a].resize((size_t)max_len * KVD);
        s.vc[a].resize((size_t)max_len * KVD);
        s.idx_raw[a].resize((size_t)max_len * IDX_DH);
        s.idx_pool[a].resize((size_t)(max_len / IDX_POOL + 1) * IDX_DH);
    }
    s.max_len = max_len;
}

void model::reset() { s_->clear(); }

// =============================================================================
// snapshots: the rows a token wrote are never written again, so a snapshot holds rows [kv_from, length) and the
// complete pools among them; the recurrent state (conv, ssm, ple_hist) is whole. Rows past the length are left as
// they are: every reader stops at position().
// =============================================================================
size_t snapshot::bytes(int length, int from) {
    const size_t rows = length > from ? (size_t)(length - from) : 0;
    const size_t pools = length > from ? (size_t)(length / IDX_POOL - from / IDX_POOL) : 0;
    size_t fixed = (size_t)PLE_HIST * HCD * sizeof(float);
    for (int il = 0; il < NL; il++)
        if (!is_attn(il)) fixed += ((size_t)(GCONV - 1) * GCONV_CH + (size_t)GV_H * GDH * GDH) * sizeof(float);
    const size_t row = 3 * sizeof(int) + (size_t)N_ATTN * (2 * KVD * sizeof(u16) + IDX_DH * sizeof(float));
    return fixed + (size_t)std::max(length, 0) * sizeof(int) + rows * row + pools * N_ATTN * IDX_DH * sizeof(float);
}

namespace {
/// \brief dst = src[r0, r1) of rows of n values
template <class T>
void copy_rows(std::vector<T>& dst, const std::vector<T>& src, int r0, int r1, int n) {
    dst.assign(src.begin() + (size_t)r0 * n, src.begin() + (size_t)r1 * n);
}
/// \brief rows [r0, r0 + rows) of dst = src (rows of n values)
template <class T>
void put_rows(std::vector<T>& dst, const std::vector<T>& src, int r0, int n) {
    std::copy(src.begin(), src.end(), dst.begin() + (size_t)r0 * n);
}
}  // namespace

int model::save(snapshot& out, int kv_from) const {
    const state& s = *s_;
    const int L = (int)s.tokens.size();
    const int from = std::clamp(kv_from, 0, L);
    out.length = L;
    out.kv_from = from;
    out.next_pos = s.next_pos;
    out.tokens = s.tokens;
    copy_rows(out.pos, s.pos, from, L, 3);
    for (int a = 0; a < N_ATTN; a++) {
        copy_rows(out.kc[a], s.kc[a], from, L, KVD);
        copy_rows(out.vc[a], s.vc[a], from, L, KVD);
        copy_rows(out.idx_raw[a], s.idx_raw[a], from, L, IDX_DH);
        copy_rows(out.idx_pool[a], s.idx_pool[a], from / IDX_POOL, std::max(from / IDX_POOL, L / IDX_POOL), IDX_DH);
    }
    for (int il = 0; il < NL; il++) {
        out.conv[il] = s.conv[il];
        out.ssm[il] = s.ssm[il];
    }
    out.ple_hist = s.ple_hist;
    out.filled = true;
    return L;
}

int model::load_rows(const snapshot& in) {
    state& s = *s_;
    if (!in.filled || in.length > s.max_len) return -1;
    put_rows(s.pos, in.pos, in.kv_from, 3);
    for (int a = 0; a < N_ATTN; a++) {
        put_rows(s.kc[a], in.kc[a], in.kv_from, KVD);
        put_rows(s.vc[a], in.vc[a], in.kv_from, KVD);
        put_rows(s.idx_raw[a], in.idx_raw[a], in.kv_from, IDX_DH);
        put_rows(s.idx_pool[a], in.idx_pool[a], in.kv_from / IDX_POOL, IDX_DH);
    }
    return in.length;
}

int model::load(const snapshot& in) {
    state& s = *s_;
    bool fits = in.filled && (int)in.tokens.size() == in.length && in.ple_hist.size() == s.ple_hist.size();
    for (int il = 0; il < NL && fits; il++)
        fits = s.conv[il].size() == in.conv[il].size() && s.ssm[il].size() == in.ssm[il].size();
    if (!fits || this->load_rows(in) < 0) return -1;
    s.spec.armed = s.spec.on = false;
    s.tokens = in.tokens;
    s.next_pos = in.next_pos;
    for (int il = 0; il < NL; il++) {
        std::copy(in.conv[il].begin(), in.conv[il].end(), s.conv[il].begin());
        std::copy(in.ssm[il].begin(), in.ssm[il].end(), s.ssm[il].begin());
    }
    std::copy(in.ple_hist.begin(), in.ple_hist.end(), s.ple_hist.begin());
    return in.length;
}

void model::set_chunk(int n) {
    if (n <= 0) throw std::runtime_error("qwen4_moe: chunk must be positive");
    s_->chunk = n;
}

// =============================================================================
// the forward pass
// =============================================================================
namespace {

using state = model::state;

/// \brief Q4M_TRACE=i: print the rms of token i's slice (n values, tokens n apart) of a tensor, to stderr
void trace(const char* what, int il, const float* v, int n, int T) {
    static const char* env = std::getenv("Q4M_TRACE");
    const int tt = env ? std::atoi(env) : -1;
    if (tt < 0 || tt >= T) return;
    v += (size_t)tt * n;
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)v[i] * v[i];
    std::fprintf(stderr, "L%02d %-6s rms %.6g  [0] %.6g [1] %.6g\n", il, what, std::sqrt(s / n), v[0], v[1]);
    // Q4M_TRACE_DIR: every token's slice too, as <dir>/L<il>_<what>.bin (fp32 [T][n])
    static const char* dir = std::getenv("Q4M_TRACE_DIR");
    if (dir) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/L%02d_%s.bin", dir, il, what);
        if (FILE* f = std::fopen(path, "wb")) {
            std::fwrite(v - (size_t)tt * n, sizeof(float), (size_t)n * T, f);
            std::fclose(f);
        }
    }
}

/// \brief Q4M_NPU_CHECK=1: backend results are checked against the host's
bool npu_checking() {
    static const bool on = std::getenv("Q4M_NPU_CHECK") && std::atoi(std::getenv("Q4M_NPU_CHECK")) > 0;
    return on;
}

/// \brief Q4M_HOST_PROF=1: wall time of the parts of the blocks of passes of more than one token, by name, printed and
///        cleared after every such pass (sub(T).start() at a block's entry, sub(T).lap("part") after each part);
///        Q4M_HOST_PROF=2 also of passes of one token, per token over 64
struct sub_prof {
    std::vector<std::pair<const char*, double>> ms;
    std::chrono::steady_clock::time_point t;
    bool on = false;
    int every = 1, passes = 0;
    void start() {
        if (on) t = std::chrono::steady_clock::now();
    }
    void lap(const char* k) {
        if (!on) return;
        const auto n = std::chrono::steady_clock::now();
        const double v = std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
        for (auto& p : ms)
            if (p.first == k) {
                p.second += v;
                return;
            }
        ms.push_back({k, v});
    }
    void print() {
        if (ms.empty() || ++passes < every) return;
        std::fprintf(stderr, every > 1 ? "host prof parts, ms per token:" : "host prof parts, ms:");
        for (const auto& p : ms) std::fprintf(stderr, " %s %.*f", p.first, every > 1 ? 3 : 1, p.second / passes);
        std::fprintf(stderr, "\n");
        ms.clear();
        passes = 0;
    }
};

sub_prof& sub(int T) {
    static sub_prof p, p1, off;
    static const char* const e = std::getenv("Q4M_HOST_PROF");
    p.on = e != nullptr;
    p1.on = e && std::atoi(e) == 2;
    p1.every = 64;
    return T > 1 ? p : p1.on ? p1 : off;
}

/// \brief the relative rms error of a backend result y against the host's ref, to stderr
void npu_check(const char* what, int il, const float* y, const float* ref, int n) {
    // inf / nan by their bits (-ffast-math folds std::isfinite away); skipped in the error, counted
    auto bad = [](float v) {
        uint32_t u;
        std::memcpy(&u, &v, 4);
        return (u & 0x7F800000u) == 0x7F800000u;
    };
    double e = 0, r = 0;
    int bad_y = 0, bad_ref = 0, first_bad = -1;
    for (int i = 0; i < n; i++) {
        const bool by = bad(y[i]), br = bad(ref[i]);
        bad_y += by;
        bad_ref += br;
        if ((by || br) && first_bad < 0) first_bad = i;
        if (by || br) continue;
        e += ((double)y[i] - ref[i]) * ((double)y[i] - ref[i]);
        r += (double)ref[i] * ref[i];
    }
    std::fprintf(stderr, "npu L%02d %-9s rel %.3e", il, what, std::sqrt(e / std::max(r, 1e-300)));
    if (bad_y || bad_ref) std::fprintf(stderr, " (inf/nan: %d in npu, %d in host, first at %d)", bad_y, bad_ref, first_bad);
    std::fprintf(stderr, "\n");
}

/// \brief one product of a decode step: y[off ..] = w . x
struct dm_part {
    qmat w;
    const float* x;
    int off;
};

/// \brief y[T][n] = the products of T tokens (x[T][K]), packed back to back in each row, from the backend's npu(y)
///        (Q4M_NPU_CHECK: checked against the host's)
void decode_mm(const char* what, int il, const std::function<void(float*)>& npu, std::initializer_list<dm_part> parts, float* y, int n,
               int T = 1) {
    npu(y);
    if (!npu_checking()) return;
    std::vector<float> ref((size_t)T * n);
    std::vector<mm_job> jobs;
    for (const dm_part& p : parts) jobs.push_back({p.w, p.x, p.w.K, T, ref.data() + p.off, n});
    qmm(jobs);
    npu_check(what, il, y, ref.data(), T * n);
}

/// \brief rows [t][off .. off + n) of y[T][ld] to dst[T][n]
void unpack_rows(float* dst, const float* y, int T, int ld, int off, int n) {
    par_for(T, [&](int t) { std::memcpy(dst + (size_t)t * n, y + (size_t)t * ld + off, n * sizeof(float)); }, T > 1);
}

/// \brief a run of n columns of in_proj's y, unpacked to dst[T][n]
struct unpack_part {
    float* dst;
    int off, n;
};

/// \brief the backend's in_proj of x[T][D] unpacked straight from its bf16 rows; false when it has no such path (or
///        Q4M_NPU_CHECK: the fp32 path is checked)
bool in_proj_unpacked(mm_backend* mm, int il, const float* x, int T, std::initializer_list<unpack_part> parts) {
    if (!mm || npu_checking()) return false;
    size_t ld = 0;
    const u16* y = mm->in_proj_bf16(il, x, T, ld);
    if (!y) return false;
    par_for(T, [&](int t) {
        for (const unpack_part& p : parts) {
            const u16* s = y + (size_t)t * ld + p.off;
            float* d = p.dst + (size_t)t * p.n;
            int i = 0;
            for (; i + 16 <= p.n; i += 16) _mm512_storeu_ps(d + i, load_bf16x16(s + i));
            for (; i < p.n; i++) d[i] = bf2f(s[i]);
        }
    }, T > 1);
    return true;
}

/// \brief y[T][n] = mm's in_proj (out: out_proj) of x[T][the parts' K] (the stacked parts), its host_rows on the host
///        meanwhile when mm shares it
void proj_mm(mm_backend* mm, bool out, int il, const float* x, int T, float* y, int n, std::initializer_list<qmat> parts) {
    std::vector<std::pair<int, int>> hr;
    if (!mm->proj_begin(out, il, x, T, hr)) {
        if (out) mm->out_proj(il, x, T, y);
        else mm->in_proj(il, x, T, y);
        return;
    }
    std::vector<mm_job> jobs;
    for (const auto& [r0, r1] : hr) {
        int off = 0;
        for (const qmat& w : parts) {
            const int a = std::max(r0, off), b = std::min(r1, off + w.N);
            if (a < b) jobs.push_back({w.rows((a - off) / QROWS, b - a), x, w.K, T, y + a, n});
            off += w.N;
        }
    }
    qmm(jobs);
    mm->proj_end(out, il, T, y);
}

/// \brief a hyper-connection mixer over T tokens: x[T][D] = the mixed stream, inj[T][HC] = the scatter logits
///        (none for the head mixer); be (single token only) or mm (a pass of T): the backend for its two products
void hc_mix(state& st, const hc_mixer& m, float* res, int T, float* x, float* inj, int il = -1, bool ffn = false,
            mv_backend* be = nullptr, mm_backend* mm = nullptr, const float* cout = nullptr, const float* cinj = nullptr) {
    sub_prof& sp = sub(T);
    sp.start();
    float* const xn = st.buf(state::SC_XN, (size_t)T * HCD);
    float* const gate = st.buf(state::SC_GATE, (size_t)T * HCD);
    // the backend's x as bfp16 A tiles (xq, nb 16-row blocks per k tile), else as bf16 (xb): no fp32 copies of x or the gate
    uint32_t nb = 0, rg = 16;
    u8* const xq = mm ? mm->hc_xq(T, nb, rg) : nullptr;
    // byte offset of token t, column col (a multiple of 8) in xq: k chunks of kc columns, each kc / 8 blocks of 8
    auto xq_off = [nb, rg](uint32_t t, uint32_t col) {
        const uint32_t kc = 32 * rg;
        return (((size_t)(col / kc) * nb + t / rg) * (kc / 8) + col % kc / 8) * (rg * q4m_xbfp::XB_ROW8) + t % rg * q4m_xbfp::XB_ROW8;
    };
    u16* const xb = mm && !xq ? mm->hc_x(T) : nullptr;
    static const bool tracing = std::getenv("Q4M_TRACE") != nullptr;
    // with the backend's bf16 x and gate, the mix reads res again (scaled by rinv) instead of an fp32 copy: a pass of
    // 2K tokens is memory bound here
    const bool lean = (xb || xq) && !npu_checking() && !tracing;
    std::vector<float> rinv(lean ? (size_t)T * HC : 0);
    const int bl = il < 0 ? NL : il, mx = il < 0 ? 2 : (int)ffn;
    // the backend's products in place (mm_backend::hc_begin): x as bf16 straight into its headers, the gate read from its y
    mm_backend::hc_xmap xm;
    mm_backend::hc_ymap ym;
    const bool fused = mm && !xb && !xq && !npu_checking() && !tracing && mm->hc_begin(bl, mx, T, xm);
    // rms_norm() per stream, and the backend's bf16 copy in the same sweep
    // cout, cinj: hc_combine(res, cout, cinj) first, row by row in the same sweep
    par_for((int64_t)T * HC, [&](int64_t i) {
        if (cout) {
            const float w = 2.0f * sigmoid(cinj[i]);
            float* r = res + i * D;
            const float* o = cout + (i / HC) * D;
            for (int d = 0; d < D; d++) r[d] += w * o[d];
        }
        const float* xr = res + i * D;
        const float* g = m.norm + (size_t)(i % HC) * D;
        const float r = 1.0f / std::sqrt(dot(xr, xr, D) / D + EPS);
        const __m512 inv = _mm512_set1_ps(r);
        if (lean) rinv[i] = r;
        const uint32_t qt = (uint32_t)(i / HC), qc = (uint32_t)(i % HC) * D;   // xq: token, first column
        for (int d = 0; d < D; d += 16) {
            const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(xr + d), inv), _mm512_loadu_ps(g + d));
            if (!lean) _mm512_storeu_ps(xn + i * D + d, v);
            if (xb) store_bf16x16(xb + i * D + d, v);
            if (xq) q4m_xbfp::put16_f32(v, xq + xq_off(qt, qc + d), xq + xq_off(qt, qc + d + 8));
            if (fused) {
                // column col of token t: split col / split_cols, its 64-column chunk row of 128 bytes (this part's alone)
                const int t = (int)(i / HC), col = (int)(i % HC) * D + d, cs = col % xm.split_cols;
                u8* p = xm.base + (size_t)(col / xm.split_cols) * xm.split_bytes + xm.x_off
                        + (((size_t)(cs / 64) * xm.tok + t) * 64 + cs % 64) * sizeof(u16);
                store_bf16x16(reinterpret_cast<u16*>(p), v);
                if (cs % 64 == 48) {
                    _mm_clflush(p - 96);
                    _mm_clflush(p - 32);
                }
            }
        }
        if (fused) _mm_mfence();
    }, T > 1);
    sp.lap("hc_norm");
    const u16* g16 = nullptr;
    if (fused) mm->hc_run(bl, mx, T, ym);
    else if (be) be->hc(bl, mx, xn, gate);
    else if (xb || xq) g16 = mm->hc_bf16(bl, mx, T);
    else if (mm) mm->hc(bl, mx, xn, T, gate);
    if (g16 && !lean) {
        par_for((int64_t)T * HCD, [&](int64_t i) { gate[i] = bf2f(g16[i]); }, T > 1);
        g16 = nullptr;
    }
    sp.lap("hc_mm");
    const bool dev = be || mm;
    if (!dev || npu_checking()) {
        std::vector<float> lo((size_t)T * HC_RANK), ref(dev ? (size_t)T * HCD : 0);
        qmm1(m.down, xn, T, lo.data());
        for (auto& v : lo) v = silu(v / HC);
        qmm1(m.up, lo.data(), T, dev ? ref.data() : gate);
        if (dev) npu_check("hc", bl, gate, ref.data(), T * HCD);
    }
    trace(ffn ? "norm_f" : "norm_a", il, xn, HCD, T);
    trace(ffn ? "gate_f" : "gate_a", il, gate, HCD, T);
    auto mix = [&](const auto* g) {   // g: the gate, fp32 or bf16
        par_for(T, [&](int t) {
            const float* xt = xn + (size_t)t * HCD;
            const auto* gt = g + (size_t)t * HCD;
            float* o = x + (size_t)t * D;
            for (int d = 0; d < D; d += 16) {
                __m512 acc = _mm512_setzero_ps();
                for (int s = 0; s < HC; s++)
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(xt + s * D + d), sigmoid16(load16(gt + s * D + d)), acc);
                _mm512_storeu_ps(o + d, _mm512_mul_ps(acc, _mm512_set1_ps(1.0f / HC)));
            }
            if (inj)
                for (int s = 0; s < HC; s++) inj[t * HC + s] = dot(m.inject + (size_t)s * HCD, xt, HCD) / HC;
        }, T > 1);
    };
    // a short pass (Q4M_MIX_SPLIT=0: off): a part per token and inject row k, which sums inj[t][k] over every (s, d) in
    // the order below and writes quarter k of x[t]
    static const bool msplit = !(std::getenv("Q4M_MIX_SPLIT") && std::atoi(std::getenv("Q4M_MIX_SPLIT")) == 0);
    if (fused) {
        // mix() with gate[t][r .. r + 16) from y unit u = r / 16: channel u / (G nb), group, block
        const int upc = ym.G * ym.nb;
        const size_t yrow = (size_t)ym.y_unit * sizeof(float);
        par_for(T, [&](int t) {
            for (int c = 0; c < ym.ch; c++)
                for (int g = 0; g < ym.G; g++) {
                    const u8* r = ym.base + c * ym.ch_bytes + (size_t)(ym.tok * g + t) * yrow;
                    for (size_t k = 0; k < yrow; k += 64) _mm_clflush(r + k);
                }
            _mm_mfence();
            auto gp = [&](int r) {
                const int u = r / 16, c = u / upc, g = u % upc / ym.nb, bb = u % ym.nb;
                return reinterpret_cast<const float*>(ym.base + c * ym.ch_bytes + (size_t)(ym.tok * g + t) * yrow) + 16 * bb;
            };
            const float* xt = xn + (size_t)t * HCD;
            float* o = x + (size_t)t * D;
            for (int d = 0; d < D; d += 16) {
                __m512 acc = _mm512_setzero_ps();
                for (int s = 0; s < HC; s++)
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(xt + s * D + d), sigmoid16(_mm512_loadu_ps(gp(s * D + d))), acc);
                _mm512_storeu_ps(o + d, _mm512_mul_ps(acc, _mm512_set1_ps(1.0f / HC)));
            }
            if (inj)
                for (int s = 0; s < HC; s++) inj[t * HC + s] = dot(m.inject + (size_t)s * HCD, xt, HCD) / HC;
        }, T > 1);
    } else if (lean && msplit && T > 1 && T < 64) {
        static_assert(D % (16 * HC) == 0, "quarters of 16-float vectors");
        par_for((int64_t)T * HC, [&](int64_t p) {
            const int t = (int)(p / HC), k = (int)(p % HC), q0 = k * (D / HC), q1 = q0 + D / HC;
            const float* rt = res + (size_t)t * HCD;
            const u16* gt = g16 + (size_t)t * HCD;
            float* o = x + (size_t)t * D;
            __m512 ia = _mm512_setzero_ps();
            for (int s = 0; s < HC; s++) {
                const __m512 inv = _mm512_set1_ps(rinv[(size_t)t * HC + s]);
                const float* nw = m.norm + (size_t)s * D;
                const int d0 = inj ? 0 : q0, d1 = inj ? D : q1;
                for (int d = d0; d < d1; d += 16) {
                    const __m512 xv = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(rt + s * D + d), inv), _mm512_loadu_ps(nw + d));
                    if (d >= q0 && d < q1) {
                        const __m512 prev = s ? _mm512_loadu_ps(o + d) : _mm512_setzero_ps();
                        _mm512_storeu_ps(o + d, _mm512_fmadd_ps(xv, sigmoid16(load_bf16x16(gt + s * D + d)), prev));
                    }
                    if (inj) ia = _mm512_fmadd_ps(_mm512_loadu_ps(m.inject + (size_t)k * HCD + s * D + d), xv, ia);
                }
            }
            for (int d = q0; d < q1; d += 16) _mm512_storeu_ps(o + d, _mm512_mul_ps(_mm512_loadu_ps(o + d), _mm512_set1_ps(1.0f / HC)));
            if (inj) inj[t * HC + k] = _mm512_reduce_add_ps(ia) / HC;
        });
    } else if (lean) {
        // the same operations as rms_norm() and mix(); stream by stream, so the inject dots sum in dot()'s order
        par_for(T, [&](int t) {
            const float* rt = res + (size_t)t * HCD;
            const u16* gt = g16 + (size_t)t * HCD;
            float* o = x + (size_t)t * D;
            __m512 ia[HC];
            for (int k = 0; k < HC; k++) ia[k] = _mm512_setzero_ps();
            for (int s = 0; s < HC; s++) {
                const __m512 inv = _mm512_set1_ps(rinv[(size_t)t * HC + s]);
                const float* nw = m.norm + (size_t)s * D;
                for (int d = 0; d < D; d += 16) {
                    const __m512 xv = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(rt + s * D + d), inv), _mm512_loadu_ps(nw + d));
                    const __m512 prev = s ? _mm512_loadu_ps(o + d) : _mm512_setzero_ps();
                    _mm512_storeu_ps(o + d, _mm512_fmadd_ps(xv, sigmoid16(load_bf16x16(gt + s * D + d)), prev));
                    if (inj)
                        for (int k = 0; k < HC; k++)
                            ia[k] = _mm512_fmadd_ps(_mm512_loadu_ps(m.inject + (size_t)k * HCD + s * D + d), xv, ia[k]);
                }
            }
            for (int d = 0; d < D; d += 16) _mm512_storeu_ps(o + d, _mm512_mul_ps(_mm512_loadu_ps(o + d), _mm512_set1_ps(1.0f / HC)));
            if (inj)
                for (int k = 0; k < HC; k++) inj[t * HC + k] = _mm512_reduce_add_ps(ia[k]) / HC;
        }, T > 1);
    } else if (g16) mix(g16);
    else mix(static_cast<const float*>(gate));
    sp.lap("hc_mix");
}

/// \brief res_s += 2 sigmoid(inj_s) out, every stream s
void hc_combine(float* res, const float* out, const float* inj, int T) {
    par_for((int64_t)T * HC, [&](int64_t i) {
        const float w = 2.0f * sigmoid(inj[i]);
        float* r = res + i * D;
        const float* o = out + (i / HC) * D;
        for (int d = 0; d < D; d++) r[d] += w * o[d];
    }, T > 1);
}

/// \brief res16::hc_mix with the pass's profile laps
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((noinline))
#endif
void hc_mix16(const hc_mixer& m, u16* res, int T, float* x, float* inj, int il, bool ffn,
                                        mm_backend* mm, const float* cout, const float* cinj, int done = 0,
                                        std::vector<float>* rinv_done = nullptr) {
    sub_prof& sp = sub(T);
    sp.start();
    res16::hc_mix(m, res, T, x, inj, il, ffn, mm, cout, cinj, [&sp](const char* part) { sp.lap(part); }, done, rinv_done);
}

/// \brief the PLE block's table rows of a pass and their key and value products, into s.ple_*: they read the ids and
///        the earlier tokens only, so a decode pass runs them on s.side while layer 0 runs; mm: the products on it
void ple_products(const layer_weights& L, const ple_table& tab, state& s, const int* ids, int P0, int T, mm_backend* mm = nullptr) {
    s.ple_emb.resize((size_t)T * PLE_DIM);
    s.ple_key.resize((size_t)T * HCD);
    s.ple_value.resize((size_t)T * D);
    par_for(T, [&](int t) {
        auto tok_at = [&](int p) { return p < 0 ? -1 : p < P0 ? s.tokens[p] : ids[p - P0]; };
        const int P = P0 + t;
        const int prev[PLE_NGRAM - 1] = {tok_at(P - 1), tok_at(P - 2)};
        int32_t rows[PLE_HEADS];
        tab.hash(ids[t], prev, rows);
        tab.gather(rows, s.ple_emb.data() + (size_t)t * PLE_DIM);
    }, T > 1);
    if (mm) return mm->ple(s.ple_emb.data(), T, s.ple_key.data(), s.ple_value.data());
    dense_mm(s.ple_key.data(), L.ple_key, HCD, PLE_DIM, s.ple_emb.data(), T);
    dense_mm(s.ple_value.data(), L.ple_value, D, PLE_DIM, s.ple_emb.data(), T);
}

/// \brief layer PLE_LAYER's n-gram block: adds the gated table rows and their dilated conv to every stream; posted: the
///        products run on s.side (waited for here)
void ple_block(const layer_weights& L, const ple_table& tab, state& s, const int* ids, int P0, int T, float* res, bool posted,
               mm_backend* mm) {
    sub_prof& sp = sub(T);
    sp.start();
    if (posted) s.side.wait();
    else ple_products(L, tab, s, ids, P0, T, mm);
    sp.lap(posted ? "ple_wait" : "ple_mm");
    float* const key = s.ple_key.data();
    const float* const value = s.ple_value.data();
    float* const nrm = s.buf(state::SC_NRM, (size_t)T * HCD);

    // every token's gated value (over its key, in place) and its normed copy, the conv's input
    const float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    par_for(T, [&](int t) {
        float q[D];
        float* kt = key + (size_t)t * HCD;
        const float* rt = res + (size_t)t * HCD;
        const float* vt = value + (size_t)t * D;
        float* nt = nrm + (size_t)t * HCD;
        for (int st = 0; st < HC; st++) {
            rms_norm(kt + st * D, kt + st * D, L.ple_norm_key + st * D, D);
            rms_norm(q, rt + st * D, L.ple_norm_query + st * D, D);
            const float sc = dot(kt + st * D, q, D) * inv_sqrt_d;
            const float mag = std::sqrt(std::max(std::fabs(sc), 1e-6f));
            const float g = sigmoid(sc > 0 ? mag : sc < 0 ? -mag : 0.0f);
            for (int d = 0; d < D; d++) kt[st * D + d] = vt[d] * g;
            rms_norm(nt + st * D, kt + st * D, L.ple_norm_conv + st * D, D);
        }
    }, T > 1);
    // out[c] = sum_k w[k][c] n[c] at P - (3 - k) 3: this pass's positions from nrm, earlier ones from the history
    par_for(T, [&](int t) {
        const int P = P0 + t;
        const float* h[PLE_CONV - 1];
        for (int k = 0; k < PLE_CONV - 1; k++) {
            const int pp = P - (PLE_CONV - 1 - k) * PLE_NGRAM;
            h[k] = pp >= P0 ? nrm + (size_t)(pp - P0) * HCD
                 : pp >= 0  ? s.ple_hist.data() + (size_t)(pp % PLE_HIST) * HCD
                            : nullptr;
        }
        const float* w = L.ple_conv;
        const float* n = nrm + (size_t)t * HCD;
        const float* gated = key + (size_t)t * HCD;
        float* rt = res + (size_t)t * HCD;
        for (int c = 0; c < HCD; c += 16) {
            __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(w + (size_t)(PLE_CONV - 1) * HCD + c), _mm512_loadu_ps(n + c));
            for (int k = 0; k < PLE_CONV - 1; k++)
                if (h[k]) acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + (size_t)k * HCD + c), _mm512_loadu_ps(h[k] + c), acc);
            _mm512_storeu_ps(rt + c, _mm512_add_ps(_mm512_loadu_ps(rt + c), _mm512_add_ps(_mm512_loadu_ps(gated + c), silu16(acc))));
        }
    }, T > 1);
    // the history: the normed rows of the last PLE_HIST positions (read above, so written after; a speculative pass's
    // by spec_commit)
    if (s.spec.on) s.spec.ple_nrm.assign(nrm, nrm + (size_t)T * HCD);
    else for (int t = std::max(0, T - PLE_HIST); t < T; t++)
        std::memcpy(s.ple_hist.data() + (size_t)((P0 + t) % PLE_HIST) * HCD, nrm + (size_t)t * HCD, HCD * sizeof(float));
    sp.lap("ple_mix");
}

// dense attention of a prefill pass in blocks: AB_Q tokens x the AB_G query heads of one kv head (AB_R rows, token
// major) against AB_K keys at a time, so a key block is widened once for all its rows (running max and sum per row)
constexpr int AB_Q = 16, AB_G = NH / NKV, AB_R = AB_Q * AB_G, AB_K = 64;
struct attn_scratch {
    alignas(64) float q[AB_R * DH];    // the rows' queries, scaled
    alignas(64) float kt[DH * AB_K];   // the key block, transposed: [d][j]
    alignas(64) float v[AB_K * DH];
    alignas(64) float p[AB_R * AB_K];  // scores, then their exponentials
    alignas(64) float o[AB_R * DH];
    float m[AB_R], l[AB_R];
};

/// \brief the R rows' scaled queries of tokens t0 .. and kv head kvh into w.q; w.o, running max and sum cleared
inline void block_begin(const float* qf, int t0, int R, int kvh, int G, float scale, attn_scratch& w) {
    for (int r = 0; r < R; r++) {
        const float* q = qf + (size_t)(t0 + r / G) * 2 * QD + (kvh * AB_G + r % G) * DH;
        const __m512 sc = _mm512_set1_ps(scale);
        for (int d = 0; d < DH; d += 16) {
            _mm512_store_ps(w.q + r * DH + d, _mm512_mul_ps(_mm512_loadu_ps(q + d), sc));
            _mm512_store_ps(w.o + r * DH + d, _mm512_setzero_ps());
        }
        w.m[r] = -1e30f;
        w.l[r] = 0.0f;
    }
}

/// \brief r[i] = column i of the 16 x 16 matrix of rows r
inline void transpose16(__m512 r[16]) {
    __m512 t[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i] = _mm512_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        r[4 * i + 0] = _mm512_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44);
        r[4 * i + 1] = _mm512_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
        r[4 * i + 2] = _mm512_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
        r[4 * i + 3] = _mm512_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
    }
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 4; i++) {
            t[8 * h + i] = _mm512_shuffle_f32x4(r[8 * h + i], r[8 * h + 4 + i], 0x88);
            t[8 * h + 4 + i] = _mm512_shuffle_f32x4(r[8 * h + i], r[8 * h + 4 + i], 0xDD);
        }
    for (int i = 0; i < 8; i++) {
        r[i] = _mm512_shuffle_f32x4(t[i], t[8 + i], 0x88);
        r[8 + i] = _mm512_shuffle_f32x4(t[i], t[8 + i], 0xDD);
    }
}

/// \brief keys j < nk of the block = cache rows pos[j], widened (k transposed 16 x 16 at a time); the rest zeroed
inline void block_load(const u16* kc, const u16* vc, int kvh, const int* pos, int nk, attn_scratch& w) {
    for (int j = 0; j < nk; j++) {
        const u16* v = vc + (size_t)pos[j] * KVD + kvh * DH;
        for (int d = 0; d < DH; d += 16) _mm512_store_ps(w.v + j * DH + d, load_bf16x16(v + d));
    }
    for (int jb = 0; jb < AB_K; jb += 16) {
        const u16* k[16];
        for (int i = 0; i < 16; i++) k[i] = jb + i < nk ? kc + (size_t)pos[jb + i] * KVD + kvh * DH : nullptr;
        for (int d0 = 0; d0 < DH; d0 += 16) {
            __m512 r[16];
            for (int i = 0; i < 16; i++) r[i] = k[i] ? load_bf16x16(k[i] + d0) : _mm512_setzero_ps();
            transpose16(r);
            for (int d = 0; d < 16; d++) _mm512_store_ps(w.kt + (d0 + d) * AB_K + jb, r[d]);
        }
    }
}

/// \brief w.p = scores of the R rows against the key block, 4 rows x 64 keys per step
inline void block_scores(attn_scratch& w, int R) {
    for (int r = 0; r < R; r += 4) {
        __m512 acc[4][AB_K / 16];
        for (int i = 0; i < 4; i++)
            for (int c = 0; c < AB_K / 16; c++) acc[i][c] = _mm512_setzero_ps();
        for (int d = 0; d < DH; d++) {
            const float* kr = w.kt + d * AB_K;
            const __m512 k0 = _mm512_load_ps(kr), k1 = _mm512_load_ps(kr + 16), k2 = _mm512_load_ps(kr + 32),
                         k3 = _mm512_load_ps(kr + 48);
            for (int i = 0; i < 4; i++) {
                const __m512 qv = _mm512_set1_ps(w.q[(r + i) * DH + d]);
                acc[i][0] = _mm512_fmadd_ps(qv, k0, acc[i][0]);
                acc[i][1] = _mm512_fmadd_ps(qv, k1, acc[i][1]);
                acc[i][2] = _mm512_fmadd_ps(qv, k2, acc[i][2]);
                acc[i][3] = _mm512_fmadd_ps(qv, k3, acc[i][3]);
            }
        }
        for (int i = 0; i < 4; i++)
            for (int c = 0; c < AB_K / 16; c++) _mm512_store_ps(w.p + (r + i) * AB_K + c * 16, acc[i][c]);
    }
}

/// \brief row r's running max and sum over its first nv scores (masked ones at -1e30, at least one not), the rest
///        zeroed; its earlier values rescaled when the max grows
inline void block_softmax(attn_scratch& w, int r, int nv) {
    float* pr = w.p + r * AB_K;
    float mx = w.m[r];
    for (int j = 0; j < nv; j++) mx = std::max(mx, pr[j]);
    const float alpha = std::exp(w.m[r] - mx);
    // scores more than 87 below the max (the masked ones) give 0, as their exp() underflows
    const __m512 mv = _mm512_set1_ps(mx), lo = _mm512_set1_ps(-87.0f);
    __m512 sv = _mm512_setzero_ps();
    for (int j = 0; j < AB_K; j += 16) {
        const __m512 x = _mm512_sub_ps(_mm512_load_ps(pr + j), mv);
        const __mmask16 in = (__mmask16)(nv >= j + 16 ? 0xFFFF : nv > j ? (1u << (nv - j)) - 1 : 0);
        const __m512 e = _mm512_maskz_mov_ps(in & _mm512_cmp_ps_mask(x, lo, _CMP_GE_OQ), exp16(_mm512_max_ps(x, lo)));
        _mm512_store_ps(pr + j, e);
        sv = _mm512_add_ps(sv, e);
    }
    const float sum = _mm512_reduce_add_ps(sv);
    w.l[r] = w.l[r] * alpha + sum;
    w.m[r] = mx;
    if (alpha != 1.0f) {
        const __m512 av = _mm512_set1_ps(alpha);
        for (int d = 0; d < DH; d += 16) _mm512_store_ps(w.o + r * DH + d, _mm512_mul_ps(_mm512_load_ps(w.o + r * DH + d), av));
    }
}

/// \brief o += p v over the block's nk keys, 4 rows x 64 columns per step
inline void block_pv(attn_scratch& w, int R, int nk) {
    for (int r = 0; r < R; r += 4)
        for (int d0 = 0; d0 < DH; d0 += 64) {
            __m512 acc[4][4];
            for (int i = 0; i < 4; i++)
                for (int c = 0; c < 4; c++) acc[i][c] = _mm512_load_ps(w.o + (r + i) * DH + d0 + c * 16);
            for (int j = 0; j < nk; j++) {
                const float* vr = w.v + j * DH + d0;
                const __m512 v0 = _mm512_load_ps(vr), v1 = _mm512_load_ps(vr + 16), v2 = _mm512_load_ps(vr + 32),
                             v3 = _mm512_load_ps(vr + 48);
                for (int i = 0; i < 4; i++) {
                    const __m512 pv = _mm512_set1_ps(w.p[(r + i) * AB_K + j]);
                    acc[i][0] = _mm512_fmadd_ps(pv, v0, acc[i][0]);
                    acc[i][1] = _mm512_fmadd_ps(pv, v1, acc[i][1]);
                    acc[i][2] = _mm512_fmadd_ps(pv, v2, acc[i][2]);
                    acc[i][3] = _mm512_fmadd_ps(pv, v3, acc[i][3]);
                }
            }
            for (int i = 0; i < 4; i++)
                for (int c = 0; c < 4; c++) _mm512_store_ps(w.o + (r + i) * DH + d0 + c * 16, acc[i][c]);
        }
}

/// \brief o of the R rows = gate * o / sum
inline void block_end(const float* qf, int t0, int R, int kvh, int G, float* o, attn_scratch& w) {
    for (int r = 0; r < R; r++) {
        const int t = t0 + r / G, h = kvh * AB_G + r % G;
        float* ot = o + (size_t)t * QD + h * DH;
        const float* g = qf + (size_t)t * 2 * QD + QD + h * DH;
        const __m512 inv = _mm512_set1_ps(1.0f / w.l[r]);
        for (int d = 0; d < DH; d += 16)
            _mm512_storeu_ps(ot + d, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(w.o + r * DH + d), inv), sigmoid16(_mm512_loadu_ps(g + d))));
    }
}

/// \brief o[t][h DH ..] (t in [t0, t0 + nq), h of kv head kvh) = gate * softmax(q k^T) v over every key up to P0 + t
void attn_dense(const float* qf, const u16* kc, const u16* vc, int P0, int t0, int nq, int kvh, int G, float scale,
                float* o, attn_scratch& w) {
    const int R = nq * G;
    block_begin(qf, t0, R, kvh, G, scale, w);
    const int last = P0 + t0 + nq - 1;
    for (int kb = 0; kb <= last; kb += AB_K) {
        const int nk = std::min(AB_K, last + 1 - kb);
        int pos[AB_K];
        for (int j = 0; j < nk; j++) pos[j] = kb + j;
        block_load(kc, vc, kvh, pos, nk, w);
        block_scores(w, R);
        for (int r = 0; r < R; r++) {
            const int nv = std::min(nk, P0 + t0 + r / G - kb + 1);
            if (nv <= 0) std::memset(w.p + r * AB_K, 0, AB_K * sizeof(float));
            else block_softmax(w, r, nv);
        }
        block_pv(w, R, nk);
    }
    block_end(qf, t0, R, kvh, G, o, w);
}

/// \brief the keys of a block of selecting tokens: the union of their selections, ascending, and per key the tokens
///        (bit t - t0) that selected it
struct sparse_keys {
    std::vector<int> pos;
    std::vector<uint16_t> who;
};
static_assert(AB_Q <= 16, "sparse_keys::who holds one bit per token of a block");

/// \brief u = the union of sel[t0 .. t0 + nq); mark: zeroed scratch of every cache position (left zeroed)
void sparse_union(const std::vector<std::vector<int>>& sel, int t0, int nq, std::vector<uint16_t>& mark, sparse_keys& u) {
    int last = 0;
    for (int i = 0; i < nq; i++) {
        for (int p : sel[t0 + i]) mark[p] |= (uint16_t)(1u << i);
        last = std::max(last, sel[t0 + i].back());
    }
    u.pos.clear();
    u.who.clear();
    for (int p = 0; p <= last; p++)
        if (mark[p]) {
            u.pos.push_back(p);
            u.who.push_back(mark[p]);
            mark[p] = 0;
        }
}

/// \brief attn_dense for tokens t0 .. t0 + nq - 1 that attend to their selections only: the block reads the union of
///        the selections once, each row masks the keys its token did not select
void attn_sparse(const float* qf, const u16* kc, const u16* vc, const sparse_keys& u, int t0, int nq, int kvh, int G,
                 float scale, float* o, attn_scratch& w) {
    const int R = nq * G;
    block_begin(qf, t0, R, kvh, G, scale, w);
    const int n = (int)u.pos.size();
    for (int kb = 0; kb < n; kb += AB_K) {
        const int nk = std::min(AB_K, n - kb);
        block_load(kc, vc, kvh, u.pos.data() + kb, nk, w);
        block_scores(w, R);
        for (int i = 0; i < nq; i++) {
            uint16_t any = 0;
            for (int j = 0; j < nk; j++) any |= u.who[kb + j];
            if (!(any >> i & 1)) {
                std::memset(w.p + i * G * AB_K, 0, (size_t)G * AB_K * sizeof(float));
                continue;
            }
            for (int g = 0; g < G; g++) {
                const int r = i * G + g;
                float* pr = w.p + r * AB_K;
                for (int j = 0; j < nk; j++)
                    if (!(u.who[kb + j] >> i & 1)) pr[j] = -1e30f;
                block_softmax(w, r, nk);
            }
        }
        block_pv(w, R, nk);
    }
    block_end(qf, t0, R, kvh, G, o, w);
}

/// \brief Fast path for SQ == 1: attends directly to one token's sorted `sel_row` without
///        O(P) sparse_union mark scans, who-bitmask checks, or 16x16 K transposes.
void attn_sparse_single(const float* qf, const u16* kc, const u16* vc, const std::vector<int>& sel_row,
                        int t0, int kvh, int G, float scale, float* o, attn_scratch& w) {
    block_begin(qf, t0, G, kvh, G, scale, w);
    const int n = (int)sel_row.size();
    const int* const pos = sel_row.data();
    for (int kb = 0; kb < n; kb += AB_K) {
        const int nk = std::min(AB_K, n - kb);
        for (int j = 0; j < nk; j++) {
            const size_t row_off = (size_t)pos[kb + j] * KVD + kvh * DH;
            const u16* k = kc + row_off;
            __m512 kv[DH / 16];
            for (int d = 0; d < DH / 16; d++) kv[d] = load_bf16x16(k + d * 16);
            for (int g = 0; g < G; g++) {
                const float* qg = w.q + g * DH;
                __m512 a0 = _mm512_mul_ps(kv[0], _mm512_load_ps(qg));
                __m512 a1 = _mm512_mul_ps(kv[1], _mm512_load_ps(qg + 16));
                for (int d = 2; d < DH / 16; d += 2) {
                    a0 = _mm512_fmadd_ps(kv[d],     _mm512_load_ps(qg + d * 16), a0);
                    a1 = _mm512_fmadd_ps(kv[d + 1], _mm512_load_ps(qg + d * 16 + 16), a1);
                }
                w.p[g * AB_K + j] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
            }
            const u16* v = vc + row_off;
            float* vw = w.v + j * DH;
            for (int d = 0; d < DH; d += 16) _mm512_store_ps(vw + d, load_bf16x16(v + d));
        }
        for (int g = 0; g < G; g++) block_softmax(w, g, nk);
        block_pv(w, G, nk);
    }
    block_end(qf, t0, G, kvh, G, o, w);
}

/// \brief one token's attention (decode): items (kv head, key chunk) over DECODE_THREADS threads, each scoring its kv
///        head's AB_G query heads per key read; the chunks merge per head by their max and sum. keys: n positions,
///        0 .. n - 1 (sel empty) or sel. o[QD] gets the gated output. Per-head work items read each key AB_G times with a
///        scalar exp per score: 139 us per layer at 1K keys
void attn_decode(const float* qf, const u16* kc, const u16* vc, const std::vector<int>& sel, int n, float scale, float* o) {
    const int NC = std::clamp(n / 128, 1, 4);   // chunks per kv head
    const int items = NKV * NC;
    static std::vector<float> part_o, part_m, part_l;   // [items][AB_G][DH], [items][AB_G]
    part_o.resize((size_t)items * AB_G * DH);
    part_m.resize((size_t)items * AB_G);
    part_l.resize((size_t)items * AB_G);
    static std::vector<float> scs[DECODE_THREADS];
    pool().run(items, [&](int64_t b, int64_t e, int part) {
        std::vector<float>& sc = scs[part];
        for (int it = (int)b; it < (int)e; it++) {
            const int kvh = it / NC, c = it % NC;
            const int j0 = (int)((int64_t)n * c / NC), j1 = (int)((int64_t)n * (c + 1) / NC), m = j1 - j0;
            const int ld = (m + 15) & ~15;
            sc.resize((size_t)AB_G * ld);
            const float* q = qf + (size_t)kvh * AB_G * DH;   // the kv head's query heads, contiguous in q
            auto pos = [&](int j) { return sel.empty() ? j : sel[j]; };
            for (int j = 0; j < m; j++) {
                const u16* k = kc + (size_t)pos(j0 + j) * KVD + kvh * DH;
                __m512 kv[DH / 16];
                for (int d = 0; d < DH / 16; d++) kv[d] = load_bf16x16(k + d * 16);
                for (int g = 0; g < AB_G; g++) {
                    const float* qg = q + g * DH;
                    __m512 a0 = _mm512_mul_ps(kv[0], _mm512_loadu_ps(qg)), a1 = _mm512_mul_ps(kv[1], _mm512_loadu_ps(qg + 16));
                    for (int d = 2; d < DH / 16; d += 2) {
                        a0 = _mm512_fmadd_ps(kv[d], _mm512_loadu_ps(qg + d * 16), a0);
                        a1 = _mm512_fmadd_ps(kv[d + 1], _mm512_loadu_ps(qg + d * 16 + 16), a1);
                    }
                    sc[(size_t)g * ld + j] = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * scale;
                }
            }
            for (int g = 0; g < AB_G; g++) {
                float* s = sc.data() + (size_t)g * ld;
                float mx = -1e30f;
                for (int j = 0; j < m; j++) mx = std::max(mx, s[j]);
                for (int j = m; j < ld; j++) s[j] = mx - 100.0f;   // pad: exp underflows to 0 below
                const __m512 mv = _mm512_set1_ps(mx), lo = _mm512_set1_ps(-87.0f);
                __m512 sum = _mm512_setzero_ps();
                for (int j = 0; j < ld; j += 16) {
                    const __m512 e = exp16(_mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(s + j), mv), lo));
                    _mm512_storeu_ps(s + j, e);
                    sum = _mm512_add_ps(sum, e);
                }
                __m512 acc[DH / 16];
                for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_setzero_ps();
                for (int j = 0; j < m; j++) {
                    const u16* v = vc + (size_t)pos(j0 + j) * KVD + kvh * DH;
                    const __m512 p = _mm512_set1_ps(s[j]);
                    for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_fmadd_ps(p, load_bf16x16(v + d * 16), acc[d]);
                }
                const size_t r = (size_t)it * AB_G + g;
                for (int d = 0; d < DH / 16; d++) _mm512_storeu_ps(part_o.data() + r * DH + d * 16, acc[d]);
                part_m[r] = mx;
                // the pad lanes hold exp(-87) or less: below a fp32 sum of at least 1
                part_l[r] = _mm512_reduce_add_ps(sum);
            }
        }
    }, DECODE_THREADS);
    pool().run(NH, [&](int64_t b, int64_t e, int) {
        for (int h = (int)b; h < (int)e; h++) {
            const int kvh = h / AB_G, g = h % AB_G;
            float mx = -1e30f;
            for (int c = 0; c < NC; c++) mx = std::max(mx, part_m[(size_t)(kvh * NC + c) * AB_G + g]);
            float l = 0.0f;
            __m512 acc[DH / 16];
            for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_setzero_ps();
            for (int c = 0; c < NC; c++) {
                const size_t r = (size_t)(kvh * NC + c) * AB_G + g;
                const float w = std::exp(part_m[r] - mx);
                l += w * part_l[r];
                const __m512 wv = _mm512_set1_ps(w);
                for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(part_o.data() + r * DH + d * 16), acc[d]);
            }
            const __m512 inv = _mm512_set1_ps(1.0f / l);
            const float* gate = qf + QD + h * DH;
            float* ot = o + h * DH;
            for (int d = 0; d < DH / 16; d++)
                _mm512_storeu_ps(ot + d * 16, _mm512_mul_ps(_mm512_mul_ps(acc[d], inv), sigmoid16(_mm512_loadu_ps(gate + d * 16))));
        }
    }, DECODE_THREADS);
}

struct attention_input {
    float* qf;
    std::vector<std::vector<int>> sel;  // empty row: dense; otherwise the original QSA key indices
    int dense;
};

/// \brief project Q/K/V, update the cache and pick the sparse keys (identical regardless of the attention device)
attention_input attn_input(const layer_weights& L, int il, state& s, const float* x, int P0, int T,
                           mv_backend* be, mm_backend* mm, bool pre_switch) {
    const int a = il / 4;
    sub_prof& sp = sub(T);
    sp.start();
    float* const qf = s.buf(state::SC_A, (size_t)T * 2 * QD);
    float* const kk = s.buf(state::SC_B, (size_t)T * KVD);
    float* const vv = s.buf(state::SC_C, (size_t)T * KVD);
    if (in_proj_unpacked(mm, il, x, T, {{qf, 0, 2 * QD}, {kk, 2 * QD, KVD}, {vv, 2 * QD + KVD, KVD}})) {
        // q | gate, k, v written
    } else if (be || mm) {
        float* const y = s.buf(state::SC_Y, (size_t)T * IN_ATTN);
        decode_mm("in_proj", il, [&](float* p) { be ? be->in_proj(il, x, p) : proj_mm(mm, false, il, x, T, p, IN_ATTN, {L.q, L.k, L.v}); },
                  {{L.q, x, 0}, {L.k, x, 2 * QD}, {L.v, x, 2 * QD + KVD}}, y, IN_ATTN, T);
        unpack_rows(qf, y, T, IN_ATTN, 0, 2 * QD);
        unpack_rows(kk, y, T, IN_ATTN, 2 * QD, KVD);
        unpack_rows(vv, y, T, IN_ATTN, 2 * QD + KVD, KVD);
    } else {
        qmm({{L.q, x, D, T, qf, 2 * QD}, {L.k, x, D, T, kk, KVD}, {L.v, x, D, T, vv, KVD}});
    }
    sp.lap("at_in");
    // the device's attention to come (its first token dense, see below): it may get ready during the host's steps
    if (pre_switch && mm && T > 1 && (P0 + 1) / IDX_POOL <= IDX_TOPK && !std::getenv("Q4M_ATTN_HEADS")) mm->attn_ahead(T);
    // the indexer's raw keys straight into the cache
    dense_mm(s.idx_raw[a].data() + (size_t)P0 * IDX_DH, L.idx_k, IDX_DH, D, x, T);
    sp.lap("at_idxk");

    par_for(T, [&](int t) {
        const int P = P0 + t;
        float rc[ROPE_H], rs[ROPE_H];
        rope_cs(s.pos.data() + (size_t)P * 3, rc, rs);
        for (int h = 0; h < NH; h++) {
            float* q = qf + (size_t)t * 2 * QD + h * DH;
            rms_norm(q, q, L.q_norm, DH);
            rope(q, rc, rs);
        }
        for (int h = 0; h < NKV; h++) {
            float* k = kk + (size_t)t * KVD + h * DH;
            rms_norm(k, k, L.k_norm, DH);
            rope(k, rc, rs);
        }
        u16* kc = s.kc[a].data() + (size_t)P * KVD;
        u16* vc = s.vc[a].data() + (size_t)P * KVD;
        const float* ks = kk + (size_t)t * KVD;
        const float* vs = vv + (size_t)t * KVD;
        for (int i = 0; i < KVD; i += 16) {
            store_bf16x16(kc + i, _mm512_loadu_ps(ks + i));
            store_bf16x16(vc + i, _mm512_loadu_ps(vs + i));
        }
    }, T > 1);

    // pools completed by this pass: the mean of 4 raw keys, normed, rotated to the pool's first position
    for (int b = P0 / IDX_POOL; b < (P0 + T) / IDX_POOL; b++) {
        float* pk = s.idx_pool[a].data() + (size_t)b * IDX_DH;
        for (int i = 0; i < IDX_DH; i++) {
            float acc = 0.0f;
            for (int m = 0; m < IDX_POOL; m++) acc += s.idx_raw[a][(size_t)(b * IDX_POOL + m) * IDX_DH + i];
            pk[i] = acc / IDX_POOL;
        }
        rms_norm(pk, pk, L.idx_k_norm, IDX_DH);
        rope(pk, s.pos.data() + (size_t)b * IDX_POOL * 3);
    }
    sp.lap("at_rope");

    // the selection of each query that sees more than IDX_TOPK complete pools
    std::vector<std::vector<int>> sel(T);
    if ((P0 + T) / IDX_POOL > IDX_TOPK) {
        float* const iq = s.buf(state::SC_IQ, (size_t)T * IDX_NH * IDX_DH);
        dense_mm(iq, L.idx_q, IDX_NH * IDX_DH, D, x, T);
        const float scale = 1.0f / std::sqrt((float)IDX_DH);
        // Find the first selecting query in [0, T).
        int t_first = 0;
        while (t_first < T && (P0 + t_first + 1) / IDX_POOL <= IDX_TOPK) ++t_first;
        const int n_sel = T - t_first;
        // 1. RMS-norm + M-RoPE all selecting queries.
        par_for(n_sel, [&](int i) {
            const int t = t_first + i;
            const int P = P0 + t;
            float* q = iq + (size_t)t * IDX_NH * IDX_DH;
            float rc[ROPE_H], rs[ROPE_H];
            rope_cs(s.pos.data() + (size_t)P * 3, rc, rs);
            for (int h = 0; h < IDX_NH; h++) {
                rms_norm(q + h * IDX_DH, q + h * IDX_DH, L.idx_q_norm, IDX_DH);
                rope(q + h * IDX_DH, rc, rs);
            }
        });
        // 2. Cache-tiled 4-query x 256-pool AVX-512 scoring: each pooled key is loaded once into
        //    8 ZMM registers and reused across up to 4 queries x 4 heads (16x less idx_pool bandwidth).
        constexpr int QB = 4;
        constexpr int PB = 256;
        const int n_qblk = (n_sel + QB - 1) / QB;
        struct sel_scratch {
            std::vector<float> scores[QB];
            std::vector<int> idx;
        };
        static std::vector<sel_scratch> sbuf(pool().threads());
        const float* const pool_base = s.idx_pool[a].data();
        par_dynamic(n_qblk, [&](int64_t qb, int part) {
            sel_scratch& sb = sbuf[part];
            const int i0 = (int)qb * QB;
            const int m = std::min(QB, n_sel - i0);
            int nvs[QB] = {};
            const float* qptrs[QB] = {};
            int max_nv = 0;
            for (int q = 0; q < m; ++q) {
                const int t = t_first + i0 + q;
                nvs[q] = (P0 + t + 1) / IDX_POOL;
                qptrs[q] = iq + (size_t)t * IDX_NH * IDX_DH;
                max_nv = std::max(max_nv, nvs[q]);
                if ((int)sb.scores[q].size() < nvs[q]) sb.scores[q].resize(nvs[q]);
            }
            if ((int)sb.idx.size() < max_nv) sb.idx.resize(max_nv);

            for (int b0 = 0; b0 < max_nv; b0 += PB) {
                const int b1 = std::min(max_nv, b0 + PB);
                for (int b = b0; b < b1; ++b) {
                    const float* pk = pool_base + (size_t)b * IDX_DH;
                    __m512 pv[IDX_DH / 16];
                    for (int d = 0; d < IDX_DH / 16; ++d) pv[d] = _mm512_loadu_ps(pk + d * 16);
                    for (int q = 0; q < m; ++q) {
                        if (b >= nvs[q]) continue;
                        const float* qt = qptrs[q];
                        float acc = 0.0f;
                        for (int h = 0; h < IDX_NH; ++h) {
                            const float* qh = qt + h * IDX_DH;
                            __m512 d0 = _mm512_mul_ps(pv[0], _mm512_loadu_ps(qh));
                            __m512 d1 = _mm512_mul_ps(pv[1], _mm512_loadu_ps(qh + 16));
                            for (int d = 2; d < IDX_DH / 16; d += 2) {
                                d0 = _mm512_fmadd_ps(pv[d],     _mm512_loadu_ps(qh + d * 16), d0);
                                d1 = _mm512_fmadd_ps(pv[d + 1], _mm512_loadu_ps(qh + d * 16 + 16), d1);
                            }
                            const float dp = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1));
                            if (dp > 0.0f) acc += dp;
                        }
                        sb.scores[q][b] = acc * scale;
                    }
                }
            }

            for (int q = 0; q < m; ++q) {
                const int t = t_first + i0 + q;
                const int P = P0 + t;
                const int nv = nvs[q];
                const float* sc = sb.scores[q].data();
                int* idx = sb.idx.data();
                for (int b = 0; b < nv; ++b) idx[b] = b;
                std::nth_element(idx, idx + IDX_TOPK, idx + nv, [&](int u, int v) {
                    return sc[u] != sc[v] ? sc[u] > sc[v] : u < v;
                });
                std::sort(idx, idx + IDX_TOPK);
                std::vector<int>& p = sel[t];
                p.reserve(IDX_DENSE);
                for (int k = 0; k < IDX_TOPK; ++k) {
                    const int base_p = idx[k] * IDX_POOL;
                    for (int mm_i = 0; mm_i < IDX_POOL; ++mm_i) p.push_back(base_p + mm_i);
                }
                for (int j = nv * IDX_POOL; j <= P; ++j) p.push_back(j);
            }
        });
    }
    sp.lap("at_sel");
    int td = 0;
    while (td < T && sel[td].empty()) td++;
    return {qf, std::move(sel), td};
}

void attn_core(const attention_input& in, int il, state& s, int P0, int T, float* o, mm_backend* mm, int heads = NH) {
    if (heads == 0) return;
    const int a = il / 4, td = in.dense, kv_heads = (heads + AB_G - 1) / AB_G;
    const float* const qf = in.qf;
    const auto& sel = in.sel;
    const float scale = 1.0f / std::sqrt((float)DH);
    // one (token, head) per work item; sc: the caller thread's scores
    auto head = [&](int64_t i, std::vector<float>& sc) {
        const int t = (int)(i / NH), h = (int)(i % NH);
        const int P = P0 + t;
        const int kvh = h / (NH / NKV);
        const float* q = qf + (size_t)t * 2 * QD + h * DH;
        const bool dense = sel[t].empty();
        const int n = dense ? P + 1 : (int)sel[t].size();
        sc.resize(n);
        float mx = -1e30f;
        for (int j = 0; j < n; j++) {
            const int pj = dense ? j : sel[t][j];
            sc[j] = dot_bf16(s.kc[a].data() + (size_t)pj * KVD + kvh * DH, q, DH) * scale;
            mx = std::max(mx, sc[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < n; j++) sum += (sc[j] = std::exp(sc[j] - mx));
        __m512 acc[DH / 16];
        for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_setzero_ps();
        for (int j = 0; j < n; j++) {
            const int pj = dense ? j : sel[t][j];
            const u16* v = s.vc[a].data() + (size_t)pj * KVD + kvh * DH;
            const __m512 p = _mm512_set1_ps(sc[j] / sum);
            for (int d = 0; d < DH / 16; d++) acc[d] = _mm512_fmadd_ps(p, load_bf16x16(v + d * 16), acc[d]);
        }
        float* ot = o + (size_t)t * QD + h * DH;
        const float* g = qf + (size_t)t * 2 * QD + QD + h * DH;
        for (int d = 0; d < DH / 16; d++) _mm512_storeu_ps(ot + d * 16, _mm512_mul_ps(acc[d], sigmoid16(_mm512_loadu_ps(g + d * 16))));
    };
    // the dense tokens (those before the first selection) in blocks, the latest (most keys) first; then the selecting
    // ones in blocks over the union of their selections; one token: attn_decode() (Q4M_ATTN_HEADS=1: by (token, head))
    static const bool per_head = std::getenv("Q4M_ATTN_HEADS") != nullptr;
    if (T == 1 && !per_head) {
        attn_decode(qf, s.kc[a].data(), s.vc[a].data(), sel[0], sel[0].empty() ? P0 + 1 : (int)sel[0].size(), scale, o);
    } else if (T > 1) {
        const bool dev = mm && !per_head && td > 0 && mm->attn(qf, s.kc[a].data(), s.vc[a].data(), P0, td, o, heads);
        const int nb = dev ? 0 : (td + AB_Q - 1) / AB_Q;
        const int64_t blocks = (int64_t)nb * kv_heads;
        const auto group = [heads](int h) { return std::min(AB_G, heads - h * AB_G); };
        static std::vector<std::unique_ptr<attn_scratch>> scratch(pool().threads());
        if (per_head) {
            std::vector<std::vector<float>> scs(pool().threads());
            par_dynamic(blocks + (int64_t)(T - td) * heads, [&](int64_t i, int part) {
                if (i >= blocks) return head((td + (i - blocks) / heads) * NH + (i - blocks) % heads, scs[part]);
                const int b = nb - 1 - (int)(i / kv_heads), h = (int)(i % kv_heads);
                if (!scratch[part]) scratch[part] = std::make_unique<attn_scratch>();
                attn_dense(qf, s.kc[a].data(), s.vc[a].data(), P0, b * AB_Q, std::min(AB_Q, td - b * AB_Q), h, group(h),
                           scale, o, *scratch[part]);
            });
        } else {
            // SQ selecting tokens per block (Q4M_SPARSE_Q): 1 by default, as the selections of nearby tokens differ
            // enough that a block's union costs more than reading each token's keys alone (32K prefill: 48.2 s at 1,
            // 50.6 s at 4, 57.4 s at 16)
            static const int SQ = std::clamp(std::getenv("Q4M_SPARSE_Q") ? std::atoi(std::getenv("Q4M_SPARSE_Q")) : 1, 1, AB_Q);
            const int ns = (T - td + SQ - 1) / SQ;
            if (SQ == 1) {
                const int64_t sblocks = (int64_t)ns * kv_heads;
                par_dynamic(sblocks + blocks, [&](int64_t i, int part) {
                    if (!scratch[part]) scratch[part] = std::make_unique<attn_scratch>();
                    if (i < sblocks) {
                        const int b = (int)(i / kv_heads), h = (int)(i % kv_heads);
                        attn_sparse_single(qf, s.kc[a].data(), s.vc[a].data(), sel[td + b], td + b, h, group(h),
                                           scale, o, *scratch[part]);
                        return;
                    }
                    i -= sblocks;
                    const int b = nb - 1 - (int)(i / kv_heads), h = (int)(i % kv_heads);
                    attn_dense(qf, s.kc[a].data(), s.vc[a].data(), P0, b * AB_Q, std::min(AB_Q, td - b * AB_Q), h, group(h),
                               scale, o, *scratch[part]);
                });
            } else {
                std::vector<sparse_keys> keys(ns);
                static std::vector<std::vector<uint16_t>> marks(pool().threads());
                par_dynamic(ns, [&](int64_t b, int part) {
                    if (marks[part].size() < (size_t)(P0 + T)) marks[part].assign(std::max(P0 + T, s.max_len), 0);
                    sparse_union(sel, td + (int)b * SQ, std::min(SQ, T - td - (int)b * SQ), marks[part], keys[b]);
                });
                const int64_t sblocks = (int64_t)ns * kv_heads;
                par_dynamic(sblocks + blocks, [&](int64_t i, int part) {
                    if (!scratch[part]) scratch[part] = std::make_unique<attn_scratch>();
                    if (i < sblocks) {
                        const int b = (int)(i / kv_heads), h = (int)(i % kv_heads);
                        attn_sparse(qf, s.kc[a].data(), s.vc[a].data(), keys[b], td + b * SQ, std::min(SQ, T - td - b * SQ),
                                    h, group(h), scale, o, *scratch[part]);
                        return;
                    }
                    i -= sblocks;
                    const int b = nb - 1 - (int)(i / kv_heads), h = (int)(i % kv_heads);
                    attn_dense(qf, s.kc[a].data(), s.vc[a].data(), P0, b * AB_Q, std::min(AB_Q, td - b * AB_Q), h, group(h),
                               scale, o, *scratch[part]);
                });
            }
        }
    } else {
        static std::vector<float> scs[DECODE_THREADS];
        std::atomic<int> next{0};
        pool().run(std::min(NH, DECODE_THREADS), [&](int64_t, int64_t, int part) {
            for (int i = next.fetch_add(1); i < NH; i = next.fetch_add(1)) head(i, scs[part]);
        }, DECODE_THREADS);
    }
}

void attn_project(const layer_weights& L, int il, int T, float* o, float* out, mv_backend* be, mm_backend* mm) {
    trace("attn_o", il, o, QD, T);
    if (be || mm)
        decode_mm("out_proj", il, [&](float* p) { be ? be->out_proj(il, o, p) : proj_mm(mm, true, il, o, T, p, D, {L.o}); },
                  {{L.o, o, 0}}, out, D, T);
    else qmm1(L.o, o, T, out);
    sub(T).lap("at_out");
}

bool gpu_start(state& s, const attention_input& in, int il, int P0, int T, int first_head) {
    const int a = il / 4;
    if (!s.gpu) return false;
    if (!s.gpu->start(in.qf, s.kc[a].data(), s.vc[a].data(), P0, T, first_head, in.sel)) {
        const std::string why = s.gpu->error();
        s.disable_gpu(why);
        return false;
    }
    s.gpu_used = true;
    return true;
}

bool gpu_finish(state& s, const attention_input& in, float* o, int il, int P0, int T, int heads, bool pair = false) {
    if (!s.gpu->finish(o, in.qf)) {
        const std::string why = s.gpu->error();
        s.disable_gpu(why);
        return false;
    }
    if (std::getenv("Q4M_GPU_ATTN_PROF"))
        std::fprintf(stderr, "qwen4_moe: GPU attention mode=%s layer=%d pos=%d rows=%d dense=%d heads=%d\n",
                     pair ? "dual" : "hybrid", il, P0, T, in.dense, heads);
    return true;
}

bool gpu_worthwhile(int P0, int T) {
    return T > 8 && (int64_t)T * std::min(P0 + T, IDX_DENSE) >= 2'000'000;
}

void attn_block(const layer_weights& L, int il, state& s, const float* x, int P0, int T, float* out, mv_backend* be, mm_backend* mm) {
    const attention_input in = attn_input(L, il, s, x, P0, T, be, mm, true);
    float* const o = s.buf(state::SC_O, (size_t)T * QD);
    const bool eligible = mm && s.gpu && gpu_worthwhile(P0, T) && !s.spec.on && !npu_checking() &&
                          !std::getenv("Q4M_ATTN_HEADS") && !std::getenv("Q4M_TRACE");
    int& choice = s.gpu_choice[in.dense != T];
    const bool probe = eligible && s.gpu_auto && choice < 0;
    const int share = !eligible ? 0 : !s.gpu_auto ? s.gpu_heads : probe ? (in.dense == T ? 8 : 12) : choice;
    bool ready = false;
    if (probe) {
        // Measure this layer once per mask kind. Keep the baseline output if the split does not pay for staging.
        using clock = std::chrono::steady_clock;
        const auto t0 = clock::now();
        attn_core(in, il, s, P0, T, o, mm);
        const auto baseline = clock::now() - t0;
        std::vector<float> split((size_t)T * QD);
        const auto t1 = clock::now();
        const bool started = gpu_start(s, in, il, P0, T, NH - share);
        if (started) attn_core(in, il, s, P0, T, split.data(), mm, NH - share);
        const bool finished = started && gpu_finish(s, in, split.data(), il, P0, T, share);
        const auto hybrid = clock::now() - t1;
        choice = finished && hybrid < baseline * 0.97 ? share : 0;
        if (choice) std::memcpy(o, split.data(), split.size() * sizeof(float));
        std::fprintf(stderr, "qwen4_moe: GPU attention auto (%s) chose %d heads\n", in.dense == T ? "dense" : "sparse", choice);
        ready = true;
    } else if (share && gpu_start(s, in, il, P0, T, NH - share)) {
        attn_core(in, il, s, P0, T, o, mm, NH - share);
        ready = gpu_finish(s, in, o, il, P0, T, share);
    }
    if (!ready) attn_core(in, il, s, P0, T, o, mm);
    sub(T).lap("at_core");
    attn_project(L, il, T, o, out, be, mm);
}

/// \brief gated delta net
/// \brief the delta rule of v head j over T tokens on its state S (in place): S *= exp(g); d = (v - S^T k) beta;
///        S += k d^T; o = S^T q / sqrt(128). One sweep of S per token: token t's update and read-out, then token t + 1's
///        decay and S^T k (the same operations on every element, in the same order, as a sweep for each; spec_commit
///        replays a block's first tokens with it). c: [T][GCONV_CH] conv'd q, k, v; al, be: [T][GV_H]; o (if not null):
///        [T][GVD]
void delta_head(const layer_weights& L, int j, float* S, const float* c, const float* al, const float* be, int T, float* o) {
    const float qscale = 1.0f / std::sqrt((float)GDH);
    constexpr int NV = GDH / 16;
    auto key = [&](int t) { return c + (size_t)t * GCONV_CH + GQKD + (j / 2) * GDH; };
    auto decay = [&](int t) { return std::exp(softplus(al[(size_t)t * GV_H + j] + L.dt_bias[j]) * L.ssm_a[j]); };
    __m512 mem[NV];
    for (int e = 0; e < NV; e++) mem[e] = _mm512_setzero_ps();
    {
        const float* k = key(0);
        const __m512 dv = _mm512_set1_ps(decay(0));
        for (int i = 0; i < GDH; i++) {
            float* Si = S + (size_t)i * GDH;
            const __m512 ki = _mm512_set1_ps(k[i]);
            for (int e = 0; e < NV; e++) {
                const __m512 sv = _mm512_mul_ps(_mm512_loadu_ps(Si + e * 16), dv);
                _mm512_storeu_ps(Si + e * 16, sv);
                mem[e] = _mm512_fmadd_ps(ki, sv, mem[e]);
            }
        }
    }
    for (int t = 0; t < T; t++) {
        const float* ct = c + (size_t)t * GCONV_CH;
        const float* q = ct + (j / 2) * GDH;
        const float* k = ct + GQKD + (j / 2) * GDH;
        const float* v = ct + 2 * GQKD + j * GDH;
        const __m512 bv = _mm512_set1_ps(sigmoid(be[(size_t)t * GV_H + j]));
        __m512 d[NV], acc[NV];
        for (int e = 0; e < NV; e++) {
            d[e] = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + e * 16), mem[e]), bv);
            acc[e] = _mm512_setzero_ps();
        }
        if (t + 1 < T) {
            const float* kn = key(t + 1);
            const __m512 dn = _mm512_set1_ps(decay(t + 1));
            for (int e = 0; e < NV; e++) mem[e] = _mm512_setzero_ps();
            for (int i = 0; i < GDH; i++) {
                float* Si = S + (size_t)i * GDH;
                const __m512 ki = _mm512_set1_ps(k[i]), qi = _mm512_set1_ps(q[i] * qscale), kni = _mm512_set1_ps(kn[i]);
                for (int e = 0; e < NV; e++) {
                    const __m512 sv = _mm512_fmadd_ps(ki, d[e], _mm512_loadu_ps(Si + e * 16));
                    acc[e] = _mm512_fmadd_ps(qi, sv, acc[e]);
                    const __m512 sn = _mm512_mul_ps(sv, dn);
                    _mm512_storeu_ps(Si + e * 16, sn);
                    mem[e] = _mm512_fmadd_ps(kni, sn, mem[e]);
                }
            }
        } else {
            for (int i = 0; i < GDH; i++) {
                float* Si = S + (size_t)i * GDH;
                const __m512 ki = _mm512_set1_ps(k[i]), qi = _mm512_set1_ps(q[i] * qscale);
                for (int e = 0; e < NV; e++) {
                    const __m512 sv = _mm512_fmadd_ps(ki, d[e], _mm512_loadu_ps(Si + e * 16));
                    _mm512_storeu_ps(Si + e * 16, sv);
                    acc[e] = _mm512_fmadd_ps(qi, sv, acc[e]);
                }
            }
        }
        if (!o) continue;
        float* ot = o + (size_t)t * GVD + j * GDH;
        for (int e = 0; e < NV; e++) _mm512_storeu_ps(ot + e * 16, acc[e]);
    }
}

/// \brief delta_head() in chunks of C tokens: one sweep of S per chunk, not per token. With S0 the state before the
///        chunk, G_c the decay from the chunk's start to token c and R_mc = G_c / G_m (products of the decays):
///        mem_c = G_c S0^T k_c + sum_{m<c} R_mc (k_m.k_c) d_m, d_c = (v_c - mem_c) beta_c,
///        o_c = G_c S0^T q_c + sum_{m<=c} R_mc (k_m.q_c) d_m, S = G_{C-1} S0 + sum_m R_m,C-1 k_m d_m^T.
///        The sweep that writes a chunk's S also forms the next chunk's S^T k and S^T q. The same values as
///        delta_head() up to fp32 rounding (sums in another order); o not null
template <int C>
void delta_head_chunk(const layer_weights& L, int j, float* S, const float* c, const float* al, const float* be, int T, float* o) {
    const float qscale = 1.0f / std::sqrt((float)GDH);
    constexpr int NV = GDH / 16;
    auto decay = [&](int t) { return std::exp(softplus(al[(size_t)t * GV_H + j] + L.dt_bias[j]) * L.ssm_a[j]); };
    // the chunk's k and q * qscale (zero past the pass's end), a chunk's S^T k and S^T q
    alignas(64) float kc[2][C][GDH], qc[2][C][GDH], SK[C][GDH], SQ[C][GDH], dm[C][GDH], W[C][GDH];
    auto load = [&](int b, int t0) {
        for (int m = 0; m < C; m++) {
            const int t = t0 + m;
            if (t < T) {
                const float* ct = c + (size_t)t * GCONV_CH;
                std::memcpy(kc[b][m], ct + GQKD + (j / 2) * GDH, GDH * sizeof(float));
                const float* q = ct + (j / 2) * GDH;
                for (int i = 0; i < GDH; i++) qc[b][m][i] = q[i] * qscale;
            } else {
                std::memset(kc[b][m], 0, sizeof(kc[b][m]));
                std::memset(qc[b][m], 0, sizeof(qc[b][m]));
            }
        }
    };
    load(0, 0);
    for (int e = 0; e < NV; e++) {
        __m512 ak[C], aq[C];
        for (int m = 0; m < C; m++) ak[m] = aq[m] = _mm512_setzero_ps();
        for (int i = 0; i < GDH; i++) {
            const __m512 sv = _mm512_loadu_ps(S + (size_t)i * GDH + e * 16);
            for (int m = 0; m < C; m++) {
                ak[m] = _mm512_fmadd_ps(_mm512_set1_ps(kc[0][m][i]), sv, ak[m]);
                aq[m] = _mm512_fmadd_ps(_mm512_set1_ps(qc[0][m][i]), sv, aq[m]);
            }
        }
        for (int m = 0; m < C; m++) {
            _mm512_store_ps(SK[m] + e * 16, ak[m]);
            _mm512_store_ps(SQ[m] + e * 16, aq[m]);
        }
    }
    for (int t0 = 0, b = 0; t0 < T; t0 += C, b ^= 1) {
        const int n = std::min(C, T - t0);
        float g[C], G[C], R[C][C];
        for (int m = 0; m < C; m++) g[m] = m < n ? decay(t0 + m) : 1.0f;
        for (int m = 0; m < C; m++) G[m] = m ? G[m - 1] * g[m] : g[m];
        for (int m = 0; m < C; m++) {
            R[m][m] = 1.0f;
            for (int x = m + 1; x < C; x++) R[m][x] = R[m][x - 1] * g[x];
        }
        // d and o of the chunk's tokens, one after the other
        for (int x = 0; x < n; x++) {
            const int t = t0 + x;
            const float bt = sigmoid(be[(size_t)t * GV_H + j]);
            const float* v = c + (size_t)t * GCONV_CH + 2 * GQKD + j * GDH;
            __m512 mem[NV], acc[NV];
            const __m512 gx = _mm512_set1_ps(G[x]);
            for (int e = 0; e < NV; e++) {
                mem[e] = _mm512_mul_ps(gx, _mm512_load_ps(SK[x] + e * 16));
                acc[e] = _mm512_mul_ps(gx, _mm512_load_ps(SQ[x] + e * 16));
            }
            for (int m = 0; m < x; m++) {
                const __m512 wk = _mm512_set1_ps(R[m][x] * dot(kc[b][m], kc[b][x], GDH));
                const __m512 wq = _mm512_set1_ps(R[m][x] * dot(kc[b][m], qc[b][x], GDH));
                for (int e = 0; e < NV; e++) {
                    const __m512 dv = _mm512_load_ps(dm[m] + e * 16);
                    mem[e] = _mm512_fmadd_ps(wk, dv, mem[e]);
                    acc[e] = _mm512_fmadd_ps(wq, dv, acc[e]);
                }
            }
            const __m512 bv = _mm512_set1_ps(bt);
            const __m512 wq = _mm512_set1_ps(dot(kc[b][x], qc[b][x], GDH));
            float* ot = o + (size_t)t * GVD + j * GDH;
            for (int e = 0; e < NV; e++) {
                const __m512 dv = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + e * 16), mem[e]), bv);
                _mm512_store_ps(dm[x] + e * 16, dv);
                _mm512_storeu_ps(ot + e * 16, _mm512_fmadd_ps(wq, dv, acc[e]));
            }
        }
        for (int m = n; m < C; m++) std::memset(dm[m], 0, sizeof(dm[m]));
        // S = G_{n-1} S + sum_m R_m,n-1 k_m d_m^T, and the next chunk's S^T k and S^T q
        for (int m = 0; m < C; m++)
            for (int i = 0; i < GDH; i++) W[m][i] = m < n ? R[m][n - 1] * kc[b][m][i] : 0.0f;
        const __m512 gl = _mm512_set1_ps(G[n - 1]);
        const bool next = t0 + C < T;
        if (next) load(b ^ 1, t0 + C);
        for (int e = 0; e < NV; e++) {
            __m512 dv[C], ak[C], aq[C];
            for (int m = 0; m < C; m++) {
                dv[m] = _mm512_load_ps(dm[m] + e * 16);
                ak[m] = aq[m] = _mm512_setzero_ps();
            }
            for (int i = 0; i < GDH; i++) {
                float* Si = S + (size_t)i * GDH + e * 16;
                __m512 sv = _mm512_mul_ps(gl, _mm512_loadu_ps(Si));
                for (int m = 0; m < C; m++) sv = _mm512_fmadd_ps(_mm512_set1_ps(W[m][i]), dv[m], sv);
                _mm512_storeu_ps(Si, sv);
                if (next)
                    for (int m = 0; m < C; m++) {
                        ak[m] = _mm512_fmadd_ps(_mm512_set1_ps(kc[b ^ 1][m][i]), sv, ak[m]);
                        aq[m] = _mm512_fmadd_ps(_mm512_set1_ps(qc[b ^ 1][m][i]), sv, aq[m]);
                    }
            }
            if (next)
                for (int m = 0; m < C; m++) {
                    _mm512_store_ps(SK[m] + e * 16, ak[m]);
                    _mm512_store_ps(SQ[m] + e * 16, aq[m]);
                }
        }
    }
}

void gdn_block(const layer_weights& L, int il, state& s, const float* x, int P0, int T, float* out, mv_backend* bk, mm_backend* mm,
               const std::function<void(int)>* tail = nullptr) {
    sub_prof& sp = sub(T);
    sp.start();
    float* const qkv = s.buf(state::SC_A, (size_t)T * GCONV_CH);
    float* const z = s.buf(state::SC_B, (size_t)T * GVD);
    std::vector<float> al((size_t)T * GV_H), be((size_t)T * GV_H);
    // a decode step: s.side reads the layer's delta state (2 MB) into the caches while the NPU runs in_proj, and the
    // delta rule below finds it there (p1k decode: 1.20 -> 0.97 ms per token for the delta rule; Q4M_SSM_TOUCH=0: off).
    // After the PLE layer, whose products s.side runs before it
    static const bool touch = !(std::getenv("Q4M_SSM_TOUCH") && std::atoi(std::getenv("Q4M_SSM_TOUCH")) == 0);
    const bool touching = touch && bk && il > PLE_LAYER;
    if (touching)
        s.side.post([&s, il] {
            const float* S = s.ssm[il].data();
            __m512 a = _mm512_setzero_ps();
            for (size_t i = 0; i < s.ssm[il].size(); i += 16) a = _mm512_add_ps(a, _mm512_loadu_ps(S + i));
            volatile float sink = _mm512_reduce_add_ps(a);
            (void)sink;
        });
    // short conv over the raw q, k, v (taps 0 .. 2 read positions P - 3 .. P - 1, tap 3 this one), then silu
    constexpr int CH = GCONV_CH;
    float* const c = s.buf(state::SC_C, (size_t)T * CH);
    float* const ring = s.conv[il].data();
    float* const o = s.buf(state::SC_O, (size_t)T * GVD);
    // the host steps of tokens [a, a + n) of the pass, each token's alone but the delta rule's (whose state carries
    // from one range to the next, the same operations as one range)
    auto conv = [&](int a, int n) {
        par_for(n, [&](int i) {
            const int t = a + i, P = P0 + t;
            float* ct = c + (size_t)t * CH;
            const float* xt = qkv + (size_t)t * CH;
            const u16* w3 = L.conv + (size_t)(GCONV - 1) * CH;
            for (int ch = 0; ch < CH; ch += 16)
                _mm512_storeu_ps(ct + ch, _mm512_mul_ps(load_bf16x16(w3 + ch), _mm512_loadu_ps(xt + ch)));
            for (int j = 1; j < GCONV; j++) {
                const int pj = P - j;
                if (pj < 0) break;
                const float* xj = pj >= P0 ? qkv + (size_t)(pj - P0) * CH : ring + (size_t)(pj % (GCONV - 1)) * CH;
                const u16* wj = L.conv + (size_t)(GCONV - 1 - j) * CH;
                for (int ch = 0; ch < CH; ch += 16)
                    _mm512_storeu_ps(ct + ch, _mm512_fmadd_ps(load_bf16x16(wj + ch), _mm512_loadu_ps(xj + ch), _mm512_loadu_ps(ct + ch)));
            }
        }, n > 1);
    };
    // silu, then the L2 norm of every q and k head: x / sqrt(sum x^2 + eps)
    auto silu_l2 = [&](int a, int n) {
        par_for(n, [&](int i) {
            float* ct = c + (size_t)(a + i) * CH;
            for (int ch = 0; ch < CH; ch += 16) _mm512_storeu_ps(ct + ch, silu16(_mm512_loadu_ps(ct + ch)));
            for (int h = 0; h < 2 * GK_H; h++) {
                float* v = ct + h * GDH;
                const float inv = 1.0f / std::sqrt(dot(v, v, GDH) + EPS);
                for (int d = 0; d < GDH; d++) v[d] *= inv;
            }
        }, n > 1);
    };
    // rms(o) * ssm_norm * sigmoid(z)
    auto gate_one = [&](int64_t i) {
        float* ot = o + i * GDH;
        const float* zt = z + i * GDH;
        rms_norm(ot, ot, L.ssm_norm, GDH);
        for (int d = 0; d < GDH; d += 16)
            _mm512_storeu_ps(ot + d, _mm512_mul_ps(_mm512_loadu_ps(ot + d), sigmoid16(_mm512_loadu_ps(zt + d))));
    };
    // gate_one with z read from the in_proj's y (zt: bf16 z of the head)
    auto gate_y = [&](int64_t i, const u16* zt) {
        float* ot = o + i * GDH;
        rms_norm(ot, ot, L.ssm_norm, GDH);
        for (int d = 0; d < GDH; d += 16)
            _mm512_storeu_ps(ot + d, _mm512_mul_ps(_mm512_loadu_ps(ot + d), sigmoid16(load_bf16x16(zt + d))));
    };
    // the delta rule, one v head per work item; yr (if not null): the gate's z of tokens [a, a + n) in the in_proj's y
    // (pitch ld). A pass of 16 tokens or more: in chunks of Q4M_GDN_CHUNK tokens (8 or 4, default 8; 0: token by token),
    // one sweep of the state per chunk
    static const int chunk = [] { const char* e = std::getenv("Q4M_GDN_CHUNK"); return e ? std::atoi(e) : 8; }();    auto delta =[&](int a, int n, bool gated = false, const u16* yr = nullptr, size_t ld = 0) {
        auto vhead = [&](int j) {
            const size_t h = (size_t)j * GDH * GDH;
            float* S = s.ssm[il].data() + h;
            if (s.spec.on) {   // the state stays: the head works on the pass's copy
                float* Sp = s.spec.ssm[il].data() + h;
                std::memcpy(Sp, S, (size_t)GDH * GDH * sizeof(float));
                S = Sp;
            }
            const float *ca = c + (size_t)a * CH, *ala = al.data() + (size_t)a * GV_H, *bea = be.data() + (size_t)a * GV_H;
            if (chunk == 8 && !s.spec.on && n >= 16) delta_head_chunk<8>(L, j, S, ca, ala, bea, n, o + (size_t)a * GVD);
            else if (chunk == 4 && !s.spec.on && n >= 16) delta_head_chunk<4>(L, j, S, ca, ala, bea, n, o + (size_t)a * GVD);
            else delta_head(L, j, S, ca, ala, bea, n, o + (size_t)a * GVD);
            if (gated && yr)
                for (int t = a; t < a + n; t++) gate_y((int64_t)t * GV_H + j, yr + (size_t)(t - a) * ld + CH + (size_t)j * GDH);
            else if (gated)
                for (int t = a; t < a + n; t++) gate_one((int64_t)t * GV_H + j);
        };
        if (T > 1) par_for(GV_H, vhead);
        else {
            pool().run(GV_H, [&](int64_t b, int64_t e, int) {
                for (int j = (int)b; j < (int)e; j++) vhead(j);
            }, DECODE_THREADS);
        }
    };
    auto gate = [&](int a, int n) { par_for((int64_t)n * GV_H, [&](int64_t k) { gate_one((int64_t)a * GV_H + k); }, n > 1); };
    // a short pass (Q4M_GDN_FUSE=0: off): conv, silu and the L2 norms in one round of token x 128-channel blocks (a block
    // is a q or k head, or a quarter v head), the gate inside each v head's delta rule; the same operations per element
    static const bool fuse = !(std::getenv("Q4M_GDN_FUSE") && std::atoi(std::getenv("Q4M_GDN_FUSE")) == 0);
    auto conv_silu_l2 = [&](int a, int n) {
        constexpr int NB = CH / GDH;
        static_assert(CH % GDH == 0, "128-channel blocks");
        par_for((int64_t)n * NB, [&](int64_t k) {
            const int t = a + (int)(k / NB), b = (int)(k % NB), P = P0 + t, c0 = b * GDH;
            const float* xt = qkv + (size_t)t * CH + c0;
            const u16* w3 = L.conv + (size_t)(GCONV - 1) * CH + c0;
            __m512 v[GDH / 16];
            for (int q = 0; q < GDH / 16; q++) v[q] = _mm512_mul_ps(load_bf16x16(w3 + q * 16), _mm512_loadu_ps(xt + q * 16));
            for (int j = 1; j < GCONV; j++) {
                const int pj = P - j;
                if (pj < 0) break;
                const float* xj = (pj >= P0 ? qkv + (size_t)(pj - P0) * CH : ring + (size_t)(pj % (GCONV - 1)) * CH) + c0;
                const u16* wj = L.conv + (size_t)(GCONV - 1 - j) * CH + c0;
                for (int q = 0; q < GDH / 16; q++)
                    v[q] = _mm512_fmadd_ps(load_bf16x16(wj + q * 16), _mm512_loadu_ps(xj + q * 16), v[q]);
            }
            silu_l2_store(c + (size_t)t * CH + c0, v, b < 2 * GK_H);
        });
    };
    // conv_silu_l2 with the q, k, v of tokens [a, a + n) read from the in_proj's y (pitch ld); qkv then holds only the
    // range's last GCONV - 1 tokens (the next range's and the ring's)
    auto conv_silu_l2_y = [&](int a, int n, const u16* yr, size_t ld) {
        constexpr int NB = CH / GDH;
        par_for((int64_t)n * NB, [&](int64_t k) {
            const int t = a + (int)(k / NB), b = (int)(k % NB), P = P0 + t, c0 = b * GDH;
            const u16* xt = yr + (size_t)(t - a) * ld + c0;
            const u16* w3 = L.conv + (size_t)(GCONV - 1) * CH + c0;
            __m512 v[GDH / 16];
            for (int q = 0; q < GDH / 16; q++) v[q] = _mm512_mul_ps(load_bf16x16(w3 + q * 16), load_bf16x16(xt + q * 16));
            for (int j = 1; j < GCONV; j++) {
                const int pj = P - j;
                if (pj < 0) break;
                const u16* wj = L.conv + (size_t)(GCONV - 1 - j) * CH + c0;
                if (pj - P0 >= a) {
                    const u16* xj = yr + (size_t)(pj - P0 - a) * ld + c0;
                    for (int q = 0; q < GDH / 16; q++)
                        v[q] = _mm512_fmadd_ps(load_bf16x16(wj + q * 16), load_bf16x16(xj + q * 16), v[q]);
                } else {
                    const float* xj = (pj >= P0 ? qkv + (size_t)(pj - P0) * CH : ring + (size_t)(pj % (GCONV - 1)) * CH) + c0;
                    for (int q = 0; q < GDH / 16; q++)
                        v[q] = _mm512_fmadd_ps(load_bf16x16(wj + q * 16), _mm512_loadu_ps(xj + q * 16), v[q]);
                }
            }
            silu_l2_store(c + (size_t)t * CH + c0, v, b < 2 * GK_H);
        });
    };
    // direct: q, k, v of the range's last GCONV - 1 tokens only, no z (conv_silu_l2_y and gate_y read them from y)
    auto unpack = [&](const u16* y, size_t ld, int a, int n, bool direct = false) {
        par_for(n, [&](int i) {
            const int t = a + i;
            const u16* yt = y + (size_t)i * ld;
            if (!direct || i >= n - (GCONV - 1)) {
                float* d = qkv + (size_t)t * CH;
                for (int k = 0; k < CH; k += 16) _mm512_storeu_ps(d + k, load_bf16x16(yt + k));
            }
            if (!direct) {
                float* d = z + (size_t)t * GVD;
                for (int k = 0; k < GVD; k += 16) _mm512_storeu_ps(d + k, load_bf16x16(yt + CH + k));
            }
            for (int k = 0; k < GV_H; k += 16) _mm512_storeu_ps(al.data() + (size_t)t * GV_H + k, load_bf16x16(yt + CH + GVD + k));
            for (int k = 0; k < GV_H; k += 16) _mm512_storeu_ps(be.data() + (size_t)t * GV_H + k, load_bf16x16(yt + CH + GVD + GV_H + k));
        }, n > 1);
    };
    // Full-T NPU causal conv1d + gated delta net (fused in_proj -> zero-copy convb+gdn -> sx gate -> out_proj).
    if (mm && mm->steps() && mm->gdn_on(T) && !s.spec.on && !npu_checking() && std::getenv("Q4M_TRACE") == nullptr) {
        if (touching) s.side.wait();
        if (mm->gdn_layer(il, L, P0, T, x, ring, s.ssm[il].data(), out)) {
            sp.lap("gd_delta");
            return;
        }
    }
    // a prefill pass in Q4M_GDN_SPLIT ranges (default 4, at most T / 128; 0: one range): the NPU's out_proj of range
    // k - 1 and in_proj of range k + 1 (one job, slots k % 3) overlap the host steps of range k. The same host
    // operations for any number of ranges; the NPU's out_proj rows can move by a bf16 ulp with the run's tile height
    // (ranges of 512 rows: 128 as in one 2048-row run, the same results)
    static const int split = [] { const char* e = std::getenv("Q4M_GDN_SPLIT"); return e ? std::atoi(e) : 4; }();
    if (split > 1 && mm && mm->steps() && T >= 256 && !s.spec.on && !npu_checking() && std::getenv("Q4M_TRACE") == nullptr) {
        if (touching) s.side.wait();   // s.side takes one job at a time
        const int N = std::min(split, T / 128);
        std::vector<int> ra(N + 1);
        for (int k = 0; k < N; k++) ra[k] = T * k / N / 64 * 64;
        ra[N] = T;
        auto rn = [&](int k) { return ra[k + 1] - ra[k]; };
        struct waiter {
            mm_backend* m;
            ~waiter() {
                try { m->wait(); } catch (...) {}
            }
        } guard{mm};
        size_t ld = 0;
        // the range's q, k, v and z read from the in_proj's y (valid until its slot is put again, after the gate), not
        // from an fp32 copy: the same values, about 96 MB per layer less written and read (Q4M_GDN_DIRECT=0: off)
        static const bool direct_env = !(std::getenv("Q4M_GDN_DIRECT") && std::atoi(std::getenv("Q4M_GDN_DIRECT")) == 0);
        const bool direct = direct_env && fuse;
        mm->in_put(0, il, x, rn(0));
        mm->start(0, false, il, rn(0));
        for (int k = 0; k < N; k++) {
            const int a = ra[k], n = rn(k), sk = k % 3;
            mm->wait();
            sp.lap("gd_npu");
            if (k >= 2) mm->out_take((k - 2) % 3, il, rn(k - 2), out + (size_t)ra[k - 2] * D);
            const u16* y = mm->in_take(sk, il, n, ld);   // (ld is set by the call: not an argument beside it)
            unpack(y, ld, a, n, direct);
            if (k + 1 < N) mm->in_put((k + 1) % 3, il, x + (size_t)ra[k + 1] * D, rn(k + 1));
            if (k >= 1 && k + 1 < N) mm->start_pair((k - 1) % 3, true, rn(k - 1), (k + 1) % 3, false, rn(k + 1), il);
            else if (k >= 1) mm->start((k - 1) % 3, true, il, rn(k - 1));
            else if (k + 1 < N) mm->start((k + 1) % 3, false, il, rn(k + 1));
            sp.lap("gd_in");
            if (direct) conv_silu_l2_y(a, n, y, ld);
            else if (fuse) conv_silu_l2(a, n);
            else {
                conv(a, n);
                silu_l2(a, n);
            }
            sp.lap("gd_conv");
            delta(a, n, fuse, direct ? y : nullptr, ld);
            sp.lap("gd_delta");
            if (!fuse) gate(a, n);
            mm->out_put(sk, il, o + (size_t)a * GVD, n);
            sp.lap("gd_gate");
        }
        mm->wait();
        if (N >= 2) mm->out_take((N - 2) % 3, il, rn(N - 2), out + (size_t)ra[N - 2] * D);
        mm->start((N - 1) % 3, true, il, rn(N - 1));
        if (tail && *tail) {   // out's rows [0, ra[N - 1]) are final: the caller's work on them during the last out_proj
            sp.lap("gd_npu");
            (*tail)(ra[N - 1]);
            sp.lap("gd_tail");
        }
        mm->wait();
        sp.lap("gd_npu");
        mm->out_take((N - 1) % 3, il, rn(N - 1), out + (size_t)ra[N - 1] * D);
        for (int t = std::max(0, T - (GCONV - 1)); t < T; t++)
            std::memcpy(ring + (size_t)((P0 + t) % (GCONV - 1)) * CH, qkv + (size_t)t * CH, CH * sizeof(float));
        sp.lap("gd_out");
        return;
    }
    if (in_proj_unpacked(mm, il, x, T,
                         {{qkv, 0, GCONV_CH}, {z, GCONV_CH, GVD}, {al.data(), GCONV_CH + GVD, GV_H}, {be.data(), GCONV_CH + GVD + GV_H, GV_H}})) {
        // q k v, z, alpha, beta written
    } else if (bk || mm) {
        float* const y = s.buf(state::SC_Y, (size_t)T * IN_GDN);
        decode_mm("in_proj", il, [&](float* p) { bk ? bk->in_proj(il, x, p) : proj_mm(mm, false, il, x, T, p, IN_GDN, {L.qkv, L.z, L.alpha, L.beta}); },
                  {{L.qkv, x, 0}, {L.z, x, GCONV_CH}, {L.alpha, x, GCONV_CH + GVD}, {L.beta, x, GCONV_CH + GVD + GV_H}}, y, IN_GDN, T);
        unpack_rows(qkv, y, T, IN_GDN, 0, GCONV_CH);
        unpack_rows(z, y, T, IN_GDN, GCONV_CH, GVD);
        unpack_rows(al.data(), y, T, IN_GDN, GCONV_CH + GVD, GV_H);
        unpack_rows(be.data(), y, T, IN_GDN, GCONV_CH + GVD + GV_H, GV_H);
    } else {
        qmm({{L.qkv, x, D, T, qkv, GCONV_CH},
             {L.z, x, D, T, z, GVD},
             {L.alpha, x, D, T, al.data(), GV_H},
             {L.beta, x, D, T, be.data(), GV_H}});
    }
    if (touching) s.side.wait();
    sp.lap("gd_in");

    const bool fused = fuse && T > 1 && std::getenv("Q4M_TRACE") == nullptr;
    if (fused) conv_silu_l2(0, T);
    else conv(0, T);
    // the ring: the raw q, k, v of the last GCONV - 1 positions (read above, so written after; a speculative pass's
    // by spec_commit)
    if (s.spec.on) s.spec.qkv[il].assign(qkv, qkv + (size_t)T * CH);
    else for (int t = std::max(0, T - (GCONV - 1)); t < T; t++)
        std::memcpy(ring + (size_t)((P0 + t) % (GCONV - 1)) * CH, qkv + (size_t)t * CH, CH * sizeof(float));
    trace("qkv", il, qkv, CH, T);
    trace("conv_raw", il, c, CH, T);
    sp.lap("gd_conv");
    if (!fused) silu_l2(0, T);
    trace("conv", il, c, CH, T);
    if (s.spec.on) {
        s.spec.c[il].assign(c, c + (size_t)T * CH);
        s.spec.al[il] = al;
        s.spec.be[il] = be;
        s.spec.ssm[il].resize(s.ssm[il].size());
    }
    sp.lap("gd_silu_l2");
    delta(0, T, fused);
    trace("delta", il, o, GVD, T);
    sp.lap("gd_delta");
    if (!fused) gate(0, T);
    sp.lap("gd_gate");
    if (bk || mm)
        decode_mm("out_proj", il, [&](float* p) { bk ? bk->out_proj(il, o, p) : proj_mm(mm, true, il, o, T, p, D, {L.ssm_out}); },
                  {{L.ssm_out, o, 0}}, out, D, T);
    else qmm1(L.ssm_out, o, T, out);
    sp.lap("gd_out");
}

/// \brief the router: top[t][k] = the top 8 experts of token t, topw their renormalized softmax weights
void route(const layer_weights& L, const float* x, int T, int* top, float* topw) {
    // logits[t][e] = sum_d x[t][d] router[d][e]. A pass of many tokens: RB tokens x 64 experts at a time, every router
    // row read and widened once for the RB tokens (the same sums, d in order; Q4M_ROUTE_BLK=0: token by token)
    constexpr int RB = 4, EB = 4;   // tokens, 16-expert vectors
    static const bool blk = [] { const char* e = std::getenv("Q4M_ROUTE_BLK"); return !e || std::atoi(e) != 0; }();
    // the logits of a blocked pass (null: token by token), in the calling thread's buffer: grown to the largest pass
    // and kept (a fresh 2 MB block per layer costs a heap round trip and its page faults on Windows)
    static thread_local std::vector<float> lgs_buf;
    float* lgs = nullptr;
    if (blk && T >= 2 * RB) {
        if (lgs_buf.size() < (size_t)T * NE) lgs_buf.resize((size_t)T * NE);
        lgs = lgs_buf.data();
    }
    // parts: a block of RB tokens x a block of EB vectors (Q4M_ROUTE_SPLIT=0: a part per token block, every expert)
    static const bool split = [] { const char* e = std::getenv("Q4M_ROUTE_SPLIT"); return !e || std::atoi(e) != 0; }();
    constexpr int NEB = NE / 16 / EB;
    if (lgs)
        par_for((T + RB - 1) / RB * (split ? NEB : 1), [&](int p) {
            const int b = split ? p / NEB : p, t0 = b * RB, nt = std::min(RB, T - t0);
            const int e_lo = split ? p % NEB * EB : 0, e_hi = split ? e_lo + EB : NE / 16;
            for (int e0 = e_lo; e0 < e_hi; e0 += EB) {
                __m512 acc[RB][EB];
                for (int i = 0; i < RB; i++)
                    for (int e = 0; e < EB; e++) acc[i][e] = _mm512_setzero_ps();
                for (int d = 0; d < D; d++) {
                    const u16* r = L.router + (size_t)d * NE + e0 * 16;
                    __m512 rv[EB];
                    for (int e = 0; e < EB; e++) rv[e] = load_bf16x16(r + e * 16);
                    for (int i = 0; i < RB; i++) {
                        const __m512 xv = _mm512_set1_ps(x[(size_t)(t0 + std::min(i, nt - 1)) * D + d]);
                        for (int e = 0; e < EB; e++) acc[i][e] = _mm512_fmadd_ps(xv, rv[e], acc[i][e]);
                    }
                }
                for (int i = 0; i < nt; i++)
                    for (int e = 0; e < EB; e++) _mm512_storeu_ps(lgs + (size_t)(t0 + i) * NE + (e0 + e) * 16, acc[i][e]);
            }
        });
    par_for(T, [&](int t) {
        float lg[NE];
        if (lgs) std::memcpy(lg, lgs + (size_t)t * NE, sizeof(lg));
        else {
            __m512 acc[NE / 16];
            for (int e = 0; e < NE / 16; e++) acc[e] = _mm512_setzero_ps();
            const float* xt = x + (size_t)t * D;
            for (int d = 0; d < D; d++) {
                const __m512 xv = _mm512_set1_ps(xt[d]);
                const u16* r = L.router + (size_t)d * NE;
                for (int e = 0; e < NE / 16; e++) acc[e] = _mm512_fmadd_ps(xv, load_bf16x16(r + e * 16), acc[e]);
            }
            for (int e = 0; e < NE / 16; e++) _mm512_storeu_ps(lg + e * 16, acc[e]);
        }
        const float* lgp = lgs ? lgs + (size_t)t * NE : lg;
        __m512 mv = _mm512_loadu_ps(lgp);
        for (int e = 16; e < NE; e += 16) mv = _mm512_max_ps(mv, _mm512_loadu_ps(lgp + e));
        const __m512 mxv = _mm512_set1_ps(_mm512_reduce_max_ps(mv)), lo = _mm512_set1_ps(-87.0f);
        float sh[NE];
        for (int e = 0; e < NE; e += 16) _mm512_storeu_ps(sh + e, _mm512_max_ps(_mm512_sub_ps(_mm512_loadu_ps(lgp + e), mxv), lo));
        int idx[NE];
        for (int e = 0; e < NE; e++) idx[e] = e;
        std::partial_sort(idx, idx + TOPK, idx + NE, [&](int u, int v) { return sh[u] != sh[v] ? sh[u] > sh[v] : u < v; });
        alignas(64) float win[16] = {};
        for (int k = 0; k < TOPK; k++) win[k] = sh[idx[k]];
        _mm512_store_ps(win, exp16(_mm512_load_ps(win)));
        float ws = 0.0f;
        for (int k = 0; k < TOPK; k++) ws += win[k];
        for (int k = 0; k < TOPK; k++) {
            top[(size_t)t * TOPK + k] = idx[k];
            topw[(size_t)t * TOPK + k] = win[k] / ws;
        }
    });
}

/// \brief routed experts (top 8 of 256, renormalized softmax weights) + the gated shared expert; be (single token) or
///        mm (a pass of T, the router and the shared expert's gate on the host): the backend
void moe_block(const layer_weights& L, int il, const float* x, int T, float* out, mv_backend* be, mm_backend* mm,
               model::imatrix_collector* im = nullptr, bool collect_im = false,
               const std::function<void()>& before_experts = {}, model::state* gstate = nullptr) {
    // Collect imatrix strictly when requested by a prompt-prefill caller and on Q4_K (non-Host-MoE) layers,
    // avoiding generated decode tokens (including 1-token final chunks of multi-token prefills being dropped).
    const bool do_im = (collect_im && im && im->active && !L.host_moe.valid());
    if (do_im) {
        double* ug = im->up_gate_sq[il].data();
        for (int t = 0; t < T; ++t) {
            const float* xt = x + (size_t)t * D;
            for (int d = 0; d < D; ++d) { const double v = xt[d]; ug[d] += v * v; }
        }
        if (il == 0) im->tokens_seen += (uint64_t)T;
        // Collect exact down_proj SwiGLU input variances on host path when imatrix is active
        be = nullptr;
        mm = nullptr;
    }
    if (be) {
        be->moe(il, x, out);
        if (npu_checking()) {
            std::vector<float> ref(D);
            moe_block(L, il, x, 1, ref.data(), nullptr, nullptr);
            npu_check("moe", il, out, ref.data(), D);
        }
        return;
    }
    sub_prof& sp = sub(T);
    sp.start();
    std::vector<int> top((size_t)T * TOPK);
    std::vector<float> topw((size_t)T * TOPK);
    if (!mm || !mm->route_npu(il, x, T, top.data(), topw.data())) {
        if (mm) mm->moe_begin(il, x, T);   // the shared expert runs while the host routes
        route(L, x, T, top.data(), topw.data());
    }
    sp.lap("moe_route");
    if (T == 8 && std::getenv("Q4M_ROUTE_STATS")) {  // distinct experts of an 8-token pass, per layer
        bool seen[NE] = {};
        int u = 0;
        for (int i = 0; i < T * TOPK; i++) u += !seen[top[i]] && (seen[top[i]] = true);
        std::fprintf(stderr, "route8 layer %d unique %d\n", il, u);
    }
    if (mm) {
        std::vector<float> sgate(T);
        par_for(T, [&](int t) { sgate[t] = sigmoid(dot_bf16(L.shexp_gate, x + (size_t)t * D, D)); });
        if (before_experts) before_experts();
        if (gstate && gstate->gmoe && L.host_moe.valid() && gstate->gmoe->worthwhile(T) &&
            gpu_moe::supports(L.host_moe) && !npu_checking() && !std::getenv("Q4M_TRACE")) {
            if (gstate->gmoe->start(x, top.data(), topw.data(), L.host_moe, T)) {
                gstate->gmoe_used = true;
                const bool sh_ok = mm->moe_shared(il, x, T, sgate.data(), out);
                std::vector<float> routed((size_t)T * D);
                if (gstate->gmoe->finish(routed.data())) {
                    if (sh_ok) {
                        par_for(T, [&](int t) {
                            float* o = out + (size_t)t * D;
                            const float* r = routed.data() + (size_t)t * D;
                            for (int d = 0; d < D; d += 16)
                                _mm512_storeu_ps(o + d, _mm512_add_ps(_mm512_loadu_ps(o + d), _mm512_loadu_ps(r + d)));
                        });
                    } else {
                        std::vector<float> sg((size_t)T * SFF), su((size_t)T * SFF), sd((size_t)T * D);
                        std::vector<mm_job> jobs = {{L.sh_gate, x, D, T, sg.data(), SFF}, {L.sh_up, x, D, T, su.data(), SFF}};
                        qmm(jobs);
                        for (size_t i = 0; i < sg.size(); i++) sg[i] = silu(sg[i]) * su[i];
                        jobs = {{L.sh_down, sg.data(), SFF, T, sd.data(), D}};
                        qmm(jobs);
                        par_for(T, [&](int t) {
                            float* o = out + (size_t)t * D;
                            const float* st = sd.data() + (size_t)t * D;
                            const float* rt = routed.data() + (size_t)t * D;
                            const float sgt = sgate[t];
                            for (int d = 0; d < D; d++) o[d] = sgt * st[d] + rt[d];
                        });
                    }
                    sp.lap("moe_mm");
                    return;
                }
                gstate->disable_gpu_moe(gstate->gmoe->error());
            } else {
                gstate->disable_gpu_moe(gstate->gmoe->error());
            }
        }
        mm->moe(il, x, T, top.data(), topw.data(), sgate.data(), out);
        sp.lap("moe_mm");
        if (npu_checking()) {
            std::vector<float> ref((size_t)T * D);
            moe_block(L, il, x, T, ref.data(), nullptr, nullptr);
            npu_check("moe", il, out, ref.data(), T * D);
        }
        return;
    }
    if (L.host_moe.valid()) {
        std::vector<float> routed((size_t)T * D);
        vnni::eval_host_moe_batch(routed.data(), x, top.data(), topw.data(), L.host_moe, T, D, FF, NE, TOPK);
        std::vector<float> sg((size_t)T * SFF), su((size_t)T * SFF), sd((size_t)T * D);
        std::vector<mm_job> jobs = {{L.sh_gate, x, D, T, sg.data(), SFF}, {L.sh_up, x, D, T, su.data(), SFF}};
        qmm(jobs);
        for (size_t i = 0; i < sg.size(); i++) sg[i] = silu(sg[i]) * su[i];
        jobs = {{L.sh_down, sg.data(), SFF, T, sd.data(), D}};
        qmm(jobs);
        par_for(T, [&](int t) {
            float* o = out + (size_t)t * D;
            const float* st = sd.data() + (size_t)t * D;
            const float* rt = routed.data() + (size_t)t * D;
            const float sgate = sigmoid(dot_bf16(L.shexp_gate, x + (size_t)t * D, D));
            for (int d = 0; d < D; d++) o[d] = sgate * st[d] + rt[d];
        });
        return;
    }

    // tokens grouped by expert: rows [first[e], first[e + 1]) of xe, slot[t][k] = the row of (t, k)
    std::vector<int> first(NE + 1, 0), slot((size_t)T * TOPK);
    for (int i = 0; i < T * TOPK; i++) first[top[i] + 1]++;
    for (int e = 0; e < NE; e++) first[e + 1] += first[e];
    {
        std::vector<int> fill(first.begin(), first.end() - 1);
        for (int i = 0; i < T * TOPK; i++) slot[i] = fill[top[i]]++;
    }
    const int R = T * TOPK;
    std::vector<float> xe((size_t)R * D), g((size_t)R * FF), u((size_t)R * FF), dn((size_t)R * D);
    par_for(R, [&](int i) { std::memcpy(xe.data() + (size_t)slot[i] * D, x + (size_t)(i / TOPK) * D, D * sizeof(float)); });

    std::vector<float> sg((size_t)T * SFF), su((size_t)T * SFF), sd((size_t)T * D);
    std::vector<mm_job> jobs;
    for (int e = 0; e < NE; e++) {
        const int n = first[e + 1] - first[e];
        if (!n) continue;
        const size_t r0 = first[e];
        jobs.push_back({L.gate_exps.rows(e * FF / QROWS, FF), xe.data() + r0 * D, D, n, g.data() + r0 * FF, FF});
        jobs.push_back({L.up_exps.rows(e * FF / QROWS, FF), xe.data() + r0 * D, D, n, u.data() + r0 * FF, FF});
    }
    jobs.push_back({L.sh_gate, x, D, T, sg.data(), SFF});
    jobs.push_back({L.sh_up, x, D, T, su.data(), SFF});
    qmm(jobs);
    for (size_t i = 0; i < g.size(); i++) g[i] = silu(g[i]) * u[i];
    if (do_im) {
        double* dn_sq = im->down_sq[il].data();
        uint64_t* dn_cnt = im->down_cnt[il].data();
        for (int e = 0; e < NE; ++e) {
            const int r0 = first[e], r1 = first[e + 1];
            if (r0 == r1) continue;
            double* dst = dn_sq + (size_t)e * FF;
            dn_cnt[e] += (uint64_t)(r1 - r0);
            for (int r = r0; r < r1; ++r) {
                const float* gr = g.data() + (size_t)r * FF;
                for (int i = 0; i < FF; ++i) { const double v = gr[i]; dst[i] += v * v; }
            }
        }
    }
    for (size_t i = 0; i < sg.size(); i++) sg[i] = silu(sg[i]) * su[i];

    jobs.clear();
    for (int e = 0; e < NE; e++) {
        const int n = first[e + 1] - first[e];
        if (!n) continue;
        const size_t r0 = first[e];
        jobs.push_back({L.down_exps.rows(e * D / QROWS, D), g.data() + r0 * FF, FF, n, dn.data() + r0 * D, D});
    }
    jobs.push_back({L.sh_down, sg.data(), SFF, T, sd.data(), D});
    qmm(jobs);

    par_for(T, [&](int t) {
        float* o = out + (size_t)t * D;
        const float* st = sd.data() + (size_t)t * D;
        const float sgate = sigmoid(dot_bf16(L.shexp_gate, x + (size_t)t * D, D));
        for (int d = 0; d < D; d++) o[d] = 0.0f;
        for (int k = 0; k < TOPK; k++) {
            const float w = topw[(size_t)t * TOPK + k];
            const float* r = dn.data() + (size_t)slot[(size_t)t * TOPK + k] * D;
            for (int d = 0; d < D; d++) o[d] += w * r[d];
        }
        for (int d = 0; d < D; d++) o[d] += sgate * st[d];
    });
}

/// \brief Q4M_HOST_PROF=1: wall time per forward section (backend calls included), printed every 64 passes of one token
///        and after every pass of more
struct host_prof {
    enum { PLE, MIX_A, MIXER, COMB_A, MIX_F, MOE, COMB_F, HEAD, N };
    static constexpr const char* name[N] = {"ple", "mix_a", "attn/gdn", "comb_a", "mix_f", "moe", "comb_f", "head_mix"};
    double ms[N] = {};
    int passes = 0;
    std::chrono::steady_clock::time_point t;
    static bool on() {
        static const bool v = std::getenv("Q4M_HOST_PROF") != nullptr;
        return v;
    }
    void start() { t = std::chrono::steady_clock::now(); }
    void lap(int k) {
        const auto n = std::chrono::steady_clock::now();
        ms[k] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    }
    void pass(int T) {
        if (++passes < (T == 1 ? 64 : 1)) return;
        double sum = 0;
        for (double v : ms) sum += v;
        if (T == 1) std::fprintf(stderr, "host prof, ms per token over %d:", passes);
        else std::fprintf(stderr, "host prof, ms of a pass of %d tokens:", T);
        for (int k = 0; k < N; k++) std::fprintf(stderr, " %s %.2f", name[k], ms[k] / passes);
        std::fprintf(stderr, " | sum %.2f\n", sum / passes);
        *this = host_prof();
    }
};

}  // namespace

void qmm_host(const qmat& w, const float* x, int T, float* y, int ldy) { qmm({{w, x, w.K, T, y, ldy}}); }

void argmax_rows(const float* l, int rows, int n, int* out) {
    // P parts per row: each part's maximum and its first index, then the parts in order (a later part wins only above)
    constexpr int P = 4;
    const int part = (n / P + 15) & ~15;
    std::vector<float> pm((size_t)rows * P);
    std::vector<int> pi((size_t)rows * P);
    par_dynamic((int64_t)rows * P, [&](int64_t i, int) {
        const float* r = l + (size_t)(i / P) * n;
        const int b = (int)(i % P) * part, e = std::min(n, b + part);
        float m = std::numeric_limits<float>::lowest();
        int j = b;
        __m512 mv = _mm512_set1_ps(m);
        for (; j + 16 <= e; j += 16) mv = _mm512_max_ps(mv, _mm512_loadu_ps(r + j));
        m = _mm512_reduce_max_ps(mv);
        for (; j < e; j++) m = std::max(m, r[j]);
        int at = b;
        for (j = b; j + 16 <= e; j += 16)
            if (const __mmask16 k = _mm512_cmp_ps_mask(_mm512_loadu_ps(r + j), _mm512_set1_ps(m), _CMP_EQ_OQ)) { at = j + std::countr_zero((unsigned)k); break; }
        if (j + 16 > e)
            for (at = j; at < e && r[at] != m; at++) {}
        pm[i] = b < e ? m : std::numeric_limits<float>::lowest();
        pi[i] = b < e ? at : n;
    });
    for (int t = 0; t < rows; t++) {
        int best = t * P;
        for (int p = 1; p < P; p++)
            if (pm[(size_t)t * P + p] > pm[best]) best = t * P + p;
        out[t] = pi[best];
    }
}

void model::spec_begin() { s_->spec.armed = true; }

void model::spec_commit(int keep) {
    state& s = *s_;
    state::spec_pass& sp = s.spec;
    if (!sp.on) throw std::runtime_error("qwen4_moe: spec_commit without a speculative pass");
    if (keep < 1 || keep > sp.T) throw std::runtime_error("qwen4_moe: spec_commit keeps " + std::to_string(keep) + " of " + std::to_string(sp.T));
    sp.on = false;
    const int P0 = sp.P0;
    // the delta states: the pass's when it keeps every token, else its first keep tokens replayed on the state it found
    // (the pass's operations, in its order: the same values)
    if (keep == sp.T) {
        for (int il = 0; il < NL; il++)
            if (!is_attn(il)) std::swap(s.ssm[il], sp.ssm[il]);
    } else {
        par_for((int64_t)NL * GV_H, [&](int64_t i) {
            const int il = (int)(i / GV_H), j = (int)(i % GV_H);
            if (is_attn(il)) return;
            delta_head(w_->layer[il], j, s.ssm[il].data() + (size_t)j * GDH * GDH, sp.c[il].data(), sp.al[il].data(), sp.be[il].data(),
                       keep, nullptr);
        });
    }
    // the conv rings and the PLE history: the rows of the last kept positions
    for (int il = 0; il < NL; il++)
        if (!is_attn(il))
            for (int t = std::max(0, keep - (GCONV - 1)); t < keep; t++)
                std::memcpy(s.conv[il].data() + (size_t)((P0 + t) % (GCONV - 1)) * GCONV_CH, sp.qkv[il].data() + (size_t)t * GCONV_CH,
                            GCONV_CH * sizeof(float));
    for (int t = std::max(0, keep - PLE_HIST); t < keep; t++)
        std::memcpy(s.ple_hist.data() + (size_t)((P0 + t) % PLE_HIST) * HCD, sp.ple_nrm.data() + (size_t)t * HCD, HCD * sizeof(float));
    // the rest is rows past the kept length (keys, values, indexer keys, positions), which every reader ignores, and the
    // pools they completed, which the pass that completes them again rewrites
    s.tokens.resize((size_t)P0 + keep);
    s.next_pos = s.pos[(size_t)(P0 + keep - 1) * 3] + 1;
}

void model::spec_cancel() {
    state& s = *s_;
    s.spec.armed = false;
    if (!s.spec.on) return;
    // the recurrent state is the one the pass found; its rows are past the length again
    s.spec.on = false;
    s.tokens.resize((size_t)s.spec.P0);
    s.next_pos = s.spec.next0;
}

void model::forward(const int* ids, int T, float* head, const inputs& in, bool collect_im) {
    static host_prof hp1, hpn;
    host_prof& hp = T == 1 ? hp1 : hpn;
    const bool prof = host_prof::on();
    if (prof) hp.start();
    auto lap = [&](int k) { if (prof) hp.lap(k); };
    state& s = *s_;
    const weights& w = *w_;
    if (s.spec.on) spec_commit(s.spec.T);   // a speculative pass not committed: keep it whole
    const int P0 = (int)s.tokens.size();
    if (P0 + T > s.max_len)
        throw std::runtime_error("qwen4_moe: " + std::to_string(P0 + T) + " tokens exceed the max length " + std::to_string(s.max_len));
    for (int t = 0; t < T; t++)
        if (ids[t] < 0 || ids[t] >= VOCAB) throw std::runtime_error("qwen4_moe: token id out of range");

    s.spec.on = s.spec.armed;
    s.spec.armed = false;
    s.spec.P0 = P0;
    s.spec.T = T;
    s.spec.next0 = s.next_pos;
    // the pass's positions (rope reads them from the state)
    int* const pos = s.pos.data() + (size_t)P0 * 3;
    for (int t = 0; t < T; t++)
        for (int k = 0; k < 3; k++) pos[t * 3 + k] = in.pos ? in.pos[t * 3 + k] : s.next_pos + t;

    // every stream starts as the input row: embed[id], or an image token's row
    std::vector<int> img_row(T, -1);
    if (in.rows)
        for (int t = 0, n = 0; t < T; t++)
            if (ids[t] == IMAGE_ID) img_row[t] = n++;
    float* const res = s.buf(state::SC_RES, (size_t)T * HCD);
    float* const x = s.buf(state::SC_X, (size_t)T * D);
    float* const out = s.buf(state::SC_OUT, (size_t)T * D);
    std::vector<float> inj((size_t)T * HC);
    par_for(T, [&](int t) {
        if (img_row[t] >= 0) {
            const u16* e = in.rows + (size_t)img_row[t] * D;
            for (int i = 0; i < D; i += 16) _mm512_storeu_ps(res + (size_t)t * HCD + i, load_bf16x16(e + i));
        } else {
            embed_token(ids[t], res + (size_t)t * HCD);
        }
        for (int st = 1; st < HC; st++) std::memcpy(res + (size_t)t * HCD + st * D, res + (size_t)t * HCD, D * sizeof(float));
    }, T > 1);
    // a long pass on the prefill backend: the residual as bf16 from here (res: the PLE block's fp32 copy)
    const bool r16 = res16::on() && mm_ && (T >= res16::min_t() || head_pass(P0, T)) && !npu_checking() && std::getenv("Q4M_TRACE") == nullptr;
    if (r16 && s.res16.size() < (size_t)T * HCD) s.res16.resize((size_t)T * HCD);
    u16* const res16 = r16 ? s.res16.data() : nullptr;
    if (r16) res16::narrow(res16, res, T);
    auto tr = [&](const char* what, int il, const float* v, int n) { trace(what, il, v, n, T); };
    mv_backend* const be = T == 1 ? be_ : nullptr;
    mm_backend* const mm = T > 1 ? (T <= 8 && vb_ ? vb_ : mm_) : nullptr;
    if (be_ && T > 1) be_->idle();
    if (vb_ && mm != vb_) vb_->idle();
    if (mm) mm->begin(P0);
    struct mm_end_guard {
        mm_backend* m;
        ~mm_end_guard() {
            if (m) m->end();
        }
    } mm_guard{mm};
    // a decode pass: the PLE products on the side thread during layer 0 (1K decode: 0.73 ms per token off the host
    // path); a pass that throws waits for its side job (these or gdn_block's) before the ids go away
    // and a pass on the NPU's products too (2K prefill: ~135 ms beside layer 0; Q4M_PLE_SIDE_PF=0: inline)
    static const bool side_off = std::getenv("Q4M_PLE_SIDE") && std::atoi(std::getenv("Q4M_PLE_SIDE")) == 0;
    static const bool side_pf_off = std::getenv("Q4M_PLE_SIDE_PF") && std::atoi(std::getenv("Q4M_PLE_SIDE_PF")) == 0;
    // ple_mm: the products on the prefill backend, in the block (they would hold the host pool on the side)
    mm_backend* const ple_mm = mm && mm->ple_on(T) ? mm : nullptr;
    const bool posted = (be || (mm && !ple_mm && !side_pf_off)) && PLE_LAYER > 0 && !side_off;
    struct side_guard {
        state* s;
        ~side_guard() {
            try { s->side.wait(); } catch (...) {}
        }
    } guard{&s};
    // Release reusable Host-MoE prefill scratch (up to 128 MiB at T=2048) when a prefill pass ends
    // so low-RAM hosts do not keep it resident across decode/idle.
    bool any_host_moe = false;
    if (T > 1) {
        for (int il = 0; il < NL; ++il) {
            if (w.layer[il].host_moe.valid()) { any_host_moe = true; break; }
        }
    }
    struct moe_scratch_guard {
        bool active;
        ~moe_scratch_guard() {
            if (active) vnni::release_host_moe_batch_scratch();
        }
    } scratch_guard{any_host_moe};
    if (posted) s.side.post([&] { ple_products(w.layer[PLE_LAYER], *ple_, s, ids, P0, T); });
    // a pass of several tokens (Q4M_COMB_FUSE=0: off): each hc_combine runs inside the next mixer's norm sweep (pend:
    // the output it adds, with inj's weights)
    static const bool comb_fuse = !(std::getenv("Q4M_COMB_FUSE") && std::atoi(std::getenv("Q4M_COMB_FUSE")) == 0);
    const bool cf = comb_fuse && T > 1 && std::getenv("Q4M_TRACE") == nullptr;
    const float* pend = nullptr;
    auto combine = [&] {
        if (cf) pend = out;
        else if (r16) res16::combine(res16, out, inj.data(), T);
        else hc_combine(res, out, inj.data(), T);
    };
    auto take = [&] { return std::exchange(pend, nullptr); };
    static const bool tail_norm = !(std::getenv("Q4M_TAIL_NORM") && std::atoi(std::getenv("Q4M_TAIL_NORM")) == 0);
    std::vector<float> tail_rinv;
    for (int il = 0; il < NL; il++) {
        const layer_weights& L = w.layer[il];
        if (il == PLE_LAYER) {
            // r16: the PLE block on an fp32 copy of the residual, rounded back
            const float* p = take();
            if (r16 && p) res16::combine(res16, p, inj.data(), T);
            else if (p) hc_combine(res, p, inj.data(), T);
            if (r16) res16::widen(res, res16, T);
            ple_block(L, *ple_, s, ids, P0, T, res, posted, ple_mm);
            if (r16) res16::narrow(res16, res, T);
            tr("ple", il, res, HCD);
            lap(host_prof::PLE);
        }
        if (r16) {
            const float* p = take();
            hc_mix16(L.hc_attn, res16, T, x, inj.data(), il, false, mm, p, p ? inj.data() : nullptr);
        } else {
            const float* p = take();
            hc_mix(s, L.hc_attn, res, T, x, inj.data(), il, false, be, mm, p, p ? inj.data() : nullptr);
        }
        // DFlash2 taps: the hidden state of layer TAP_LAYERS[k] is the next layer's learned attention mix of the 4 streams
        // (the mean of the streams loses about 30% of the acceptance length)
        if (tap_)
            for (int k = 0; k < N_TAP; k++)
                if (TAP_LAYERS[k] + 1 == il)
                    for (int t = 0; t < T; t++)
                        std::memcpy(tap_ + ((size_t)t * N_TAP + k) * D, x + (size_t)t * D, D * sizeof(float));
        tr("mix_a", il, x, D);
        tr("inj_a", il, inj.data(), HC);
        lap(host_prof::MIX_A);
        // a GDN layer's split pass: the ffn mixer's norm sweep (with the combine) of the rows whose out is final runs
        // during the last out_proj (Q4M_TAIL_NORM=0: off; the same values)
        int done = 0;
        const std::function<void(int)> tail_fn = [&](int rows) {
            if (res16::hc_norm_ahead(L.hc_ffn, res16, T, mm, out, inj.data(), rows, tail_rinv)) done = rows;
        };
        if (is_attn(il)) attn_block(L, il, s, x, P0, T, out, be, mm);
        else gdn_block(L, il, s, x, P0, T, out, be, mm, r16 && cf && tail_norm ? &tail_fn : nullptr);
        tr(is_attn(il) ? "attn" : "gdn", il, out, D);
        lap(host_prof::MIXER);
        combine();
        tr("res_a", il, res, HCD);
        lap(host_prof::COMB_A);
        if (r16) {
            const float* p = take();
            hc_mix16(L.hc_ffn, res16, T, x, inj.data(), il, true, mm, p, p ? inj.data() : nullptr, p ? done : 0, &tail_rinv);
        } else {
            const float* p = take();
            hc_mix(s, L.hc_ffn, res, T, x, inj.data(), il, true, be, mm, p, p ? inj.data() : nullptr);
        }
        tr("mix_f", il, x, D);
        lap(host_prof::MIX_F);
        moe_block(L, il, x, T, out, be, mm, imatrix_.get(), collect_im, {}, &s);
        tr("moe", il, out, D);
        lap(host_prof::MOE);
        combine();
        tr("res", il, res, HCD);
        lap(host_prof::COMB_F);
    }
    if (r16) {
        const float* p = take();
        hc_mix16(w.hc_head, res16, T, head, nullptr, -1, false, mm, p, p ? inj.data() : nullptr);
    } else {
        const float* p = take();
        hc_mix(s, w.hc_head, res, T, head, nullptr, -1, false, be, mm, p, p ? inj.data() : nullptr);
    }
    // the verify's last product: end its resident run, as a decode token does (a run left polling through the host's
    // draft and the server's work between cycles outlived the driver's wait on Windows)
    if (vb_ && mm == vb_) vb_->idle();
    lap(host_prof::HEAD);
    if (prof) hp.pass(T);
    sub(T).print();
    s.tokens.insert(s.tokens.end(), ids, ids + T);
    s.next_pos = in.next >= 0 ? in.next : pos[(T - 1) * 3] + 1;
}

void model::lm_head(const float* head, int T, float* logits) const {
    if (be_ && T == 1) {
        decode_mm("lm_head", NL, [&](float* y) { be_->lm_head(head, y); }, {{w_->lm_head, head, 0}}, logits, VOCAB);
        return;
    }
    // a verify's or a draft's rows: the device's part (a prefix of each of its channels' rows) beside the host's
    std::vector<std::pair<int, int>> hr;
    if (vb_ && T <= 8 && vb_->lm_begin(head, T, hr)) {
        std::vector<mm_job> jobs;
        for (const auto& [r0, r1] : hr) jobs.push_back({w_->lm_head.rows(r0 / QROWS, r1 - r0), head, D, T, logits + r0, VOCAB});
        qmm(jobs);
        vb_->lm_end(T, logits);
        return;
    }
    qmm1(w_->lm_head, head, T, logits);
}

void model::forward_pair(const int* ids, int A, int B, float* head, const inputs& in) {
    state& s = *s_;
    const weights& w = *w_;
    mm_backend* const mm = mm_;
    const int P0 = (int)s.tokens.size();
    if (P0 + A + B > s.max_len) throw std::runtime_error("qwen4_moe: paired prefill exceeds the max length");
    for (int t = 0; t < A + B; t++)
        if (ids[t] < 0 || ids[t] >= VOCAB) throw std::runtime_error("qwen4_moe: token id out of range");
    if (be_) be_->idle();
    if (vb_) vb_->idle();
    mm->begin(P0);
    struct pair_guard {
        state& s;
        mm_backend* mm;
        int old_size;
        bool complete = false;
        ~pair_guard() {
            mm->end();
            vnni::release_host_moe_batch_scratch();
            if (!complete) s.tokens.resize(old_size);
        }
    } guard{s, mm, P0};
    const bool cf = !(std::getenv("Q4M_COMB_FUSE") && std::atoi(std::getenv("Q4M_COMB_FUSE")) == 0);
    static const bool tail_norm = !(std::getenv("Q4M_TAIL_NORM") && std::atoi(std::getenv("Q4M_TAIL_NORM")) == 0);
    const auto use_r16 = [](int p, int t) { return res16::on() && (t >= res16::min_t() || head_pass(p, t)); };
    struct chunk {
        const int* ids;
        int p, t;
        float *res, *x, *out;
        u16* r;
        std::vector<float> inj, rinv;
        const float* pend = nullptr;
    };
    const bool a16 = use_r16(P0, A), b16 = use_r16(P0 + A, B);
    if (a16 && s.res16.size() < (size_t)A * HCD) s.res16.resize((size_t)A * HCD);
    std::vector<u16> res_b16(b16 ? (size_t)B * HCD : 0);
    std::vector<float> res_b(a16 && b16 ? 0 : (size_t)B * HCD), x_b((size_t)B * D), out_b((size_t)B * D);
    chunk a{ids, P0, A, s.buf(state::SC_RES, (size_t)A * HCD), s.buf(state::SC_X, (size_t)A * D),
            s.buf(state::SC_OUT, (size_t)A * D), a16 ? s.res16.data() : nullptr, std::vector<float>((size_t)A * HC)};
    chunk b{ids + A, P0 + A, B, res_b.empty() ? a.res : res_b.data(), x_b.data(), out_b.data(),
            b16 ? res_b16.data() : nullptr, std::vector<float>((size_t)B * HC)};
    auto embed = [&](chunk& c) {
        par_for(c.t, [&](int t) {
            float* row = c.res + (size_t)t * HCD;
            embed_token(c.ids[t], row);
            for (int st = 1; st < HC; st++) std::memcpy(row + st * D, row, D * sizeof(float));
        });
        if (c.r) res16::narrow(c.r, c.res, c.t);
    };
    embed(a);
    embed(b);
    for (int t = 0; t < A + B; t++)
        for (int k = 0; k < 3; k++) s.pos[(size_t)(P0 + t) * 3 + k] = s.next_pos + t;
    s.tokens.insert(s.tokens.end(), ids, ids + A);  // B's PLE hash sees the immediately preceding ids
    auto mix = [&](chunk& c, const hc_mixer& m, int il, bool ffn, int done = 0) {
        const float* p = std::exchange(c.pend, nullptr);
        if (c.r) hc_mix16(m, c.r, c.t, c.x, c.inj.data(), il, ffn, mm, p, p ? c.inj.data() : nullptr, p ? done : 0, &c.rinv);
        else hc_mix(s, m, c.res, c.t, c.x, c.inj.data(), il, ffn, nullptr, mm, p, p ? c.inj.data() : nullptr);
    };
    auto combine = [&](chunk& c, bool defer) {
        if (defer) c.pend = c.out;
        else if (c.r) res16::combine(c.r, c.out, c.inj.data(), c.t);
        else hc_combine(c.res, c.out, c.inj.data(), c.t);
    };
    auto mlp = [&](chunk& c, const layer_weights& L, int il, const std::function<void()>& launch = {}) {
        moe_block(L, il, c.x, c.t, c.out, nullptr, mm, nullptr, false, launch);
        combine(c, cf);
    };
    using clock = std::chrono::steady_clock;
    double expert_us = 0;
    const double wait0 = s.gpu->wait_us;
    for (int il = 0; il < NL; il++) {
        const layer_weights& L = w.layer[il];
        if (!is_attn(il)) {
            // Each recurrent layer consumes A then B, and PLE's history follows that same order.
            for (chunk* ptr : {&a, &b}) {
                chunk& c = *ptr;
                mm->chunk_position(c.p);
                if (il == PLE_LAYER) {
                    if (std::exchange(c.pend, nullptr)) combine(c, false);
                    if (c.r) res16::widen(c.res, c.r, c.t);
                    ple_block(L, *ple_, s, c.ids, c.p, c.t, c.res, false, mm->ple_on(c.t) ? mm : nullptr);
                    if (c.r) res16::narrow(c.r, c.res, c.t);
                }
                mix(c, L.hc_attn, il, false);
                int done = 0;
                const std::function<void(int)> tail = [&](int rows) {
                    if (res16::hc_norm_ahead(L.hc_ffn, c.r, c.t, mm, c.out, c.inj.data(), rows, c.rinv)) done = rows;
                };
                gdn_block(L, il, s, c.x, c.p, c.t, c.out, nullptr, mm, c.r && cf && tail_norm ? &tail : nullptr);
                combine(c, cf);
                mix(c, L.hc_ffn, il, true, done);
                mlp(c, L, il);
            }
            continue;
        }
        // B's KV and index rows must not be visible before A finishes this layer's attention.
        mm->chunk_position(a.p);
        mix(a, L.hc_attn, il, false);
        attn_block(L, il, s, a.x, a.p, a.t, a.out, nullptr, mm);
        combine(a, cf);
        mix(a, L.hc_ffn, il, true);
        mm->chunk_position(b.p);
        mix(b, L.hc_attn, il, false);
        const attention_input att = attn_input(L, il, s, b.x, b.p, b.t, nullptr, mm, false);
        mm->chunk_position(a.p);
        bool started = false;
        clock::time_point expert_start;
        mlp(a, L, il, [&] {
            started = gpu_start(s, att, il, b.p, b.t, 0);  // after the router; no NPU work is issued for B here
            expert_start = clock::now();
        });
        if (started) expert_us += std::chrono::duration<double, std::micro>(clock::now() - expert_start).count();
        mm->chunk_position(b.p);
        float* o = s.buf(state::SC_O, (size_t)b.t * QD);
        sub(b.t).start();
        if (!started || !gpu_finish(s, att, o, il, b.p, b.t, NH, true)) attn_core(att, il, s, b.p, b.t, o, mm);
        sub(b.t).lap("at_core");
        attn_project(L, il, b.t, o, b.out, nullptr, mm);
        combine(b, cf);
        mix(b, L.hc_ffn, il, true);
        mlp(b, L, il);
    }
    // The engine only requests the next-token logits; A's head mixer is not needed.
    const float* p = b.pend;
    if (b.r) hc_mix16(w.hc_head, b.r, B, head, nullptr, -1, false, mm, p, p ? b.inj.data() : nullptr);
    else hc_mix(s, w.hc_head, b.res, B, head, nullptr, -1, false, nullptr, mm, p, p ? b.inj.data() : nullptr);
    s.tokens.insert(s.tokens.end(), ids + A, ids + A + B);
    s.next_pos = in.next >= 0 ? in.next : s.next_pos + A + B;
    guard.complete = true;
    if (s.gpu && s.gpu_auto && s.gpu->wait_us - wait0 > expert_us + 20'000.0) {
        s.gpu_dual = false;
        std::fprintf(stderr, "qwen4_moe: GPU did not keep up with paired chunks; using single chunks\n");
    }
}

void model::forward_pair_moe(const int* ids, int A, int B, float* head, const inputs& in) {
    state& s = *s_;
    const weights& w = *w_;
    mm_backend* const mm = mm_;
    const int P0 = (int)s.tokens.size();
    if (P0 + A + B > s.max_len) throw std::runtime_error("qwen4_moe: paired MoE prefill exceeds the max length");
    for (int t = 0; t < A + B; t++)
        if (ids[t] < 0 || ids[t] >= VOCAB) throw std::runtime_error("qwen4_moe: token id out of range");
    if (be_) be_->idle();
    if (vb_) vb_->idle();
    mm->begin(P0);
    struct pair_guard {
        state& s;
        mm_backend* mm;
        int old_size;
        bool complete = false;
        ~pair_guard() {
            mm->end();
            vnni::release_host_moe_batch_scratch();
            if (!complete) s.tokens.resize(old_size);
        }
    } guard{s, mm, P0};
    const bool cf = !(std::getenv("Q4M_COMB_FUSE") && std::atoi(std::getenv("Q4M_COMB_FUSE")) == 0);
    static const bool tail_norm = !(std::getenv("Q4M_TAIL_NORM") && std::atoi(std::getenv("Q4M_TAIL_NORM")) == 0);
    const auto use_r16 = [](int p, int t) { return res16::on() && (t >= res16::min_t() || head_pass(p, t)); };
    struct chunk {
        const int* ids;
        int p, t;
        float *res, *x, *out;
        u16* r;
        std::vector<float> inj, rinv, topw, sgate, routed;
        std::vector<int> top;
        const float* pend = nullptr;
        bool gpu_started = false;
        bool sh_ok = false;
    };
    const bool a16 = use_r16(P0, A), b16 = use_r16(P0 + A, B);
    if (a16 && s.res16.size() < (size_t)A * HCD) s.res16.resize((size_t)A * HCD);
    std::vector<u16> res_b16(b16 ? (size_t)B * HCD : 0);
    std::vector<float> res_b(a16 && b16 ? 0 : (size_t)B * HCD), x_b((size_t)B * D), out_b((size_t)B * D);
    chunk a{ids, P0, A, s.buf(state::SC_RES, (size_t)A * HCD), s.buf(state::SC_X, (size_t)A * D),
            s.buf(state::SC_OUT, (size_t)A * D), a16 ? s.res16.data() : nullptr,
            std::vector<float>((size_t)A * HC), {}, std::vector<float>((size_t)A * TOPK),
            std::vector<float>((size_t)A), std::vector<float>((size_t)A * D), std::vector<int>((size_t)A * TOPK)};
    chunk b{ids + A, P0 + A, B, res_b.empty() ? a.res : res_b.data(), x_b.data(), out_b.data(),
            b16 ? res_b16.data() : nullptr,
            std::vector<float>((size_t)B * HC), {}, std::vector<float>((size_t)B * TOPK),
            std::vector<float>((size_t)B), std::vector<float>((size_t)B * D), std::vector<int>((size_t)B * TOPK)};
    auto embed = [&](chunk& c) {
        par_for(c.t, [&](int t) {
            float* row = c.res + (size_t)t * HCD;
            embed_token(c.ids[t], row);
            for (int st = 1; st < HC; st++) std::memcpy(row + st * D, row, D * sizeof(float));
        });
        if (c.r) res16::narrow(c.r, c.res, c.t);
    };
    embed(a);
    embed(b);
    for (int t = 0; t < A + B; t++)
        for (int k = 0; k < 3; k++) s.pos[(size_t)(P0 + t) * 3 + k] = s.next_pos + t;
    s.tokens.insert(s.tokens.end(), ids, ids + A);
    auto mix = [&](chunk& c, const hc_mixer& m, int il, bool ffn, int done = 0) {
        const float* p = std::exchange(c.pend, nullptr);
        if (c.r) hc_mix16(m, c.r, c.t, c.x, c.inj.data(), il, ffn, mm, p, p ? c.inj.data() : nullptr, p ? done : 0, &c.rinv);
        else hc_mix(s, m, c.res, c.t, c.x, c.inj.data(), il, ffn, nullptr, mm, p, p ? c.inj.data() : nullptr);
    };
    auto combine = [&](chunk& c, bool defer) {
        if (defer) c.pend = c.out;
        else if (c.r) res16::combine(c.r, c.out, c.inj.data(), c.t);
        else hc_combine(c.res, c.out, c.inj.data(), c.t);
    };

    // Everything before routed MoE for chunk c in layer il (runs strictly on NPU + CPU, never touches GPU).
    auto run_pre_moe = [&](chunk& c, int il) {
        const layer_weights& L = w.layer[il];
        mm->chunk_position(c.p);
        if (il == PLE_LAYER) {
            if (std::exchange(c.pend, nullptr)) combine(c, false);
            if (c.r) res16::widen(c.res, c.r, c.t);
            ple_block(L, *ple_, s, c.ids, c.p, c.t, c.res, false, mm->ple_on(c.t) ? mm : nullptr);
            if (c.r) res16::narrow(c.r, c.res, c.t);
        }
        mix(c, L.hc_attn, il, false);
        int done = 0;
        if (is_attn(il)) {
            attn_block(L, il, s, c.x, c.p, c.t, c.out, nullptr, mm);
        } else {
            const std::function<void(int)> tail = [&](int rows) {
                if (res16::hc_norm_ahead(L.hc_ffn, c.r, c.t, mm, c.out, c.inj.data(), rows, c.rinv)) done = rows;
            };
            gdn_block(L, il, s, c.x, c.p, c.t, c.out, nullptr, mm, c.r && cf && tail_norm ? &tail : nullptr);
        }
        combine(c, cf);
        mix(c, L.hc_ffn, il, true, done);
        if (!mm->route_npu(il, c.x, c.t, c.top.data(), c.topw.data())) {
            route(L, c.x, c.t, c.top.data(), c.topw.data());
        }
        par_for(c.t, [&](int t) { c.sgate[t] = sigmoid(dot_bf16(L.shexp_gate, c.x + (size_t)t * D, D)); });
    };

    auto launch_moe = [&](chunk& c, int il) {
        const layer_weights& L = w.layer[il];
        c.gpu_started = false;
        c.sh_ok = false;
        if (s.gmoe && L.host_moe.valid() && s.gmoe->worthwhile(c.t) && gpu_moe::supports(L.host_moe)) {
            if (s.gmoe->start(c.x, c.top.data(), c.topw.data(), L.host_moe, c.t)) {
                c.gpu_started = true;
                s.gmoe_used = true;
                mm->chunk_position(c.p);
                c.sh_ok = mm->moe_shared(il, c.x, c.t, c.sgate.data(), c.out);
            } else {
                s.disable_gpu_moe(s.gmoe->error());
            }
        }
    };

    auto finish_moe = [&](chunk& c, int il) {
        const layer_weights& L = w.layer[il];
        if (c.gpu_started) {
            if (s.gmoe && s.gmoe->finish(c.routed.data())) {
                if (c.sh_ok) {
                    par_for(c.t, [&](int t) {
                        float* o = c.out + (size_t)t * D;
                        const float* r = c.routed.data() + (size_t)t * D;
                        for (int d = 0; d < D; d += 16)
                            _mm512_storeu_ps(o + d, _mm512_add_ps(_mm512_loadu_ps(o + d), _mm512_loadu_ps(r + d)));
                    });
                } else {
                    std::vector<float> sg((size_t)c.t * SFF), su((size_t)c.t * SFF), sd((size_t)c.t * D);
                    std::vector<mm_job> jobs = {{L.sh_gate, c.x, D, c.t, sg.data(), SFF}, {L.sh_up, c.x, D, c.t, su.data(), SFF}};
                    qmm(jobs);
                    for (size_t i = 0; i < sg.size(); i++) sg[i] = silu(sg[i]) * su[i];
                    jobs = {{L.sh_down, sg.data(), SFF, c.t, sd.data(), D}};
                    qmm(jobs);
                    par_for(c.t, [&](int t) {
                        float* o = c.out + (size_t)t * D;
                        const float* st = sd.data() + (size_t)t * D;
                        const float* rt = c.routed.data() + (size_t)t * D;
                        const float sgt = c.sgate[t];
                        for (int d = 0; d < D; d++) o[d] = sgt * st[d] + rt[d];
                    });
                }
                combine(c, cf);
                return;
            }
            if (s.gmoe) s.disable_gpu_moe(s.gmoe->error());
        }
        mm->chunk_position(c.p);
        mm->moe(il, c.x, c.t, c.top.data(), c.topw.data(), c.sgate.data(), c.out);
        combine(c, cf);
    };

    // 40-layer bidirectional ping-pong:
    //   GPU: Routed MoE(A, il) || NPU+CPU: GDN/Attn(B, il)
    //   GPU: Routed MoE(B, il) || NPU+CPU: GDN/Attn(A, il + 1)
    run_pre_moe(a, 0);
    for (int il = 0; il < NL; ++il) {
        launch_moe(a, il);
        run_pre_moe(b, il);
        finish_moe(a, il);

        launch_moe(b, il);
        if (il + 1 < NL) run_pre_moe(a, il + 1);
        finish_moe(b, il);
    }

    const float* p = b.pend;
    if (b.r) hc_mix16(w.hc_head, b.r, B, head, nullptr, -1, false, mm, p, p ? b.inj.data() : nullptr);
    else hc_mix(s, w.hc_head, b.res, B, head, nullptr, -1, false, nullptr, mm, p, p ? b.inj.data() : nullptr);
    s.tokens.insert(s.tokens.end(), ids + A, ids + A + B);
    s.next_pos = in.next >= 0 ? in.next : s.next_pos + A + B;
    guard.complete = true;
}

void model::run(const int* ids, int n, float* logits, const inputs& in) {
    std::vector<float> head;
    inputs pass = in;
    const bool collect_im = (n > 1);
    state& s = *s_;
    bool has_host_moe = false;
    for (int il = 0; il < NL; ++il) {
        if (w_->layer[il].host_moe.valid()) { has_host_moe = true; break; }
    }
    if (mm_ && n > 8) {
        s.init_gpu();
        s.init_gpu_moe(has_host_moe);
    }
    s.gpu_used = false;
    s.gmoe_used = false;
    if (s.gpu) s.gpu->copy_us = s.gpu->wait_us = 0.0;
    if (s.gmoe) { s.gmoe->pack_us = s.gmoe->gpu_us = s.gmoe->wait_us = 0.0; s.gmoe->layers_run = 0; }
    struct gpu_scratch_guard {
        state& s;
        ~gpu_scratch_guard() {
            if (s.gpu && s.gpu_used && std::getenv("Q4M_GPU_ATTN_PROF"))
                std::fprintf(stderr, "qwen4_moe: GPU attention copies %.2f ms, waits %.2f ms\n",
                             s.gpu->copy_us / 1000.0, s.gpu->wait_us / 1000.0);
            if (s.gmoe && s.gmoe_used && std::getenv("Q4M_GPU_MOE_PROF"))
                std::fprintf(stderr, "qwen4_moe: GPU MoE layers=%lld pack=%.1f ms gpu=%.1f ms wait=%.1f ms\n",
                             (long long)s.gmoe->layers_run, s.gmoe->pack_us / 1000.0,
                             s.gmoe->gpu_us / 1000.0, s.gmoe->wait_us / 1000.0);
        }
    } gpu_guard{s};
    for (int i = 0; i < n;) {
        const int T = std::min(s.chunk, n - i);
        const int B = std::min(s.chunk, n - i - T);
        const int p = position();
        const bool pair_ok = mm_ && B >= T / 2 && !tap_ && !pass.pos && !s.spec.armed && !s.spec.on &&
                             !(imatrix_ && imatrix_->active) && !npu_checking() && !std::getenv("Q4M_TRACE") &&
                             !std::getenv("Q4M_ATTN_HEADS") &&
                             std::find(ids + i, ids + i + T + B, IMAGE_ID) == ids + i + T + B;
        const bool pair_moe = pair_ok && s.gmoe && s.gmoe_dual && has_host_moe &&
                              s.gmoe->worthwhile(T) && s.gmoe->worthwhile(B);
        const bool pair_attn = !pair_moe && pair_ok && s.gpu && s.gpu_dual &&
                               gpu_worthwhile(p, T) && gpu_worthwhile(p + T, B);
        const bool pair = pair_moe || pair_attn;
        const int used = pair ? T + B : T;
        const int last = pair ? B : T;
        head.resize((size_t)last * D);
        pass.next = i + used == n ? in.next : -1;
        if (pair_moe) forward_pair_moe(ids + i, T, B, head.data(), pass);
        else if (pair_attn) forward_pair(ids + i, T, B, head.data(), pass);
        else forward(ids + i, T, head.data(), pass, collect_im);
        if (pass.pos) pass.pos += (size_t)used * 3;
        if (pass.rows) pass.rows += (size_t)std::count(ids + i, ids + i + used, IMAGE_ID) * D;
        i += used;
        if (logits && i == n) lm_head(head.data() + (size_t)(last - 1) * D, 1, logits);
    }
}

void model::run_all(const int* ids, int n, const std::function<void(int, const float*)>& each) {
    constexpr int LM_ROWS = 64;   // logits rows per lm_head pass (64 x VOCAB fp32 = 64 MB)
    std::vector<float> head, logits;
    const bool collect_im = (n > 1 && s_->chunk > 1);
    for (int i = 0; i < n; i += s_->chunk) {
        const int T = std::min(s_->chunk, n - i);
        head.resize((size_t)T * D);
        forward(ids + i, T, head.data(), {}, collect_im);
        for (int r = 0; r < T; r += LM_ROWS) {
            const int m = std::min(LM_ROWS, T - r);
            logits.resize((size_t)m * VOCAB);
            lm_head(head.data() + (size_t)r * D, m, logits.data());
            for (int j = 0; j < m; j++) each(i + r + j, logits.data() + (size_t)j * VOCAB);
        }
    }
}

}  // namespace q4m
