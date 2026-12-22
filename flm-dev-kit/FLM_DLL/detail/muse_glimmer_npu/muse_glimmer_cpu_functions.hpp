// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_cpu_functions.hpp
/// \brief The small per-row prefill steps of Muse-Glimmer-1.5-30B, on the host
/// \note Norms (input, post with their own eps, the weightless embedding norm),
///       the per-head q/k norms and RoPE, the K/V rows into the decode cache, the
///       attention output gate, SiLU-GLU and the residual. Every step reads and
///       writes bf16, fp32 inside (as the decode overlay does).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "muse_glimmer_prefill_ops.hpp"

namespace muse_cpu {

// =============================================================================
// bf16 rounding, 16 lanes at a time
// =============================================================================
/// \brief the bf16 bits of 16 floats, rounded as bf16(float) rounds them: to nearest
///        even, zero and subnormals to a signed zero (NaN aside, which never occurs)
inline __m512i bf16_bits(__m512 v) {
    const __m512i i = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_srli_epi32(_mm512_add_epi32(i, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7FFF))), 16);
    const __mmask16 tiny = _mm512_testn_epi32_mask(i, _mm512_set1_epi32(0x7F800000));
    return _mm512_mask_and_epi32(r, tiny, _mm512_srli_epi32(i, 16), _mm512_set1_epi32(0x8000));
}
/// \brief (float)(bf16)v per lane
inline __m512 round_bf16(__m512 v) { return _mm512_castsi512_ps(_mm512_slli_epi32(bf16_bits(v), 16)); }
/// \brief 16 x (bf16)v
inline void store_bf16(bf16* p, __m512 v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(bf16_bits(v)));
}

/// \brief horizontal sum of 8 doubles (portable across MSVC and GCC)
inline double hsum_pd(__m512d v) {
    const __m256d lo = _mm512_castpd512_pd256(v);
    const __m256d hi = _mm512_extractf64x4_pd(v, 1);
    const __m256d s4 = _mm256_add_pd(lo, hi);
    const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
    return _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
}

/// \brief 1 / sqrt(mean(x^2) + eps) of one bf16 row, accumulated in double
inline float rms_scale(const bf16* xr, int D, float eps) {
    static const bool no_host_opt = std::getenv("MUSE_NO_HOST_OPT") != nullptr;
    double ss = 0.0;
    if (!no_host_opt && (D & 15) == 0) {
        __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
        for (int d = 0; d < D; d += 16) {
            const __m512 xf = load_bfloat16_to_m512(xr + d);
            const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(xf));
            const __m512d hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(xf, 1));
            acc0 = _mm512_fmadd_pd(lo, lo, acc0);
            acc1 = _mm512_fmadd_pd(hi, hi, acc1);
        }
        ss = hsum_pd(_mm512_add_pd(acc0, acc1));
    } else {
        for (int d = 0; d < D; d++) ss += (double)(float)xr[d] * (float)xr[d];
    }
    return 1.0f / std::sqrt((float)(ss / D) + eps);
}

/// \brief one row: out = w * bf16(x * rsqrt(mean(x^2) + eps)); w nullptr: no weight
///        (the embedding norm); out may be x
inline void rms_norm_row(bf16* o, const bf16* xr, const bf16* w, int D, float eps) {
    const __m512 rv = _mm512_set1_ps(rms_scale(xr, D, eps));
    for (int d = 0; d < D; d += 16) {
        const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(xr + d), rv));
        store_bf16(o + d, w ? _mm512_mul_ps(n, load_bfloat16_to_m512(w + d)) : n);
    }
}

/// \brief out[l] = w * bf16(x[l] * rsqrt(mean(x[l]^2) + eps)); w nullptr: no weight
inline void rms_norm(bf16* out, const bf16* x, const bf16* w, int L, int D, float eps) {
    assert(D % 16 == 0);
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) rms_norm_row(out + (size_t)l * D, x + (size_t)l * D, w, D, eps);
    });
}

/// \brief x[l] += w * bf16(y[l] * rsqrt(mean(y[l]^2) + eps)), rounded to bf16 (the
///        post-attention / post-ffn norm joining the residual)
inline void add_rms_norm(bf16* x, const bf16* y, const bf16* w, int L, int D, float eps) {
    assert(D % 16 == 0);
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) {
            bf16* xr = x + (size_t)l * D;
            const bf16* yr = y + (size_t)l * D;
            const __m512 rv = _mm512_set1_ps(rms_scale(yr, D, eps));
            for (int d = 0; d < D; d += 16) {
                const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(yr + d), rv));
                const __m512 nw = round_bf16(_mm512_mul_ps(n, load_bfloat16_to_m512(w + d)));
                store_bf16(xr + d, _mm512_add_ps(load_bfloat16_to_m512(xr + d), nw));
            }
        }
    });
}

/// \brief cos / sin of every position of a chunk, [L][RoPE_DIM / 2] each, bf16 values
///        as in the decode overlay's RoPE table; the angle is fp32 inv_freq * pos.
///        The same for every RoPE layer: built once per chunk.
struct rope_table {
    int half = 0;
    std::vector<float> cos_t, sin_t;
    void build(int L, const muse_glimmer_desc& desc, int pos0) {
        half = desc.RoPE_DIM / 2;
        cos_t.resize((size_t)L * half);
        sin_t.resize((size_t)L * half);
        prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
            for (int64_t l = l0; l < l1; l++) {
                for (int i = 0; i < half; i++) {
                    const float angle = desc.inv_freq[i] * (float)(pos0 + l);
                    cos_t[(size_t)l * half + i] = (float)(bf16)std::cos(angle);
                    sin_t[(size_t)l * half + i] = (float)(bf16)std::sin(angle);
                }
            }
        });
    }
};

/// \brief RoPE (NEOX rotate_half, the whole head), in place on one head:
///        x * cos + rotate_half(x) * sin, rotate_half(x) = [-x2, x1]
/// \note half % 16 == 0.
inline void head_rope(bf16* h, int half, const float* cos_t, const float* sin_t) {
    for (int i = 0; i < half; i += 16) {
        const __m512 x1 = load_bfloat16_to_m512(h + i), x2 = load_bfloat16_to_m512(h + i + half);
        const __m512 c = _mm512_loadu_ps(cos_t + i), s = _mm512_loadu_ps(sin_t + i);
        store_bf16(h + i, _mm512_fmsub_ps(x1, c, _mm512_mul_ps(x2, s)));
        store_bf16(h + i + half, _mm512_fmadd_ps(x2, c, _mm512_mul_ps(x1, s)));
    }
}

/// \brief the per-head q / k RMS norms, then RoPE (RoPE layers only) on the k and q
///        heads of the k|v|q|gate projection rows, in place, and the new K and V rows
///        into the decode KV cache, rows pos0 .. pos0 + L - 1 (V is not normed, the
///        gate is left alone)
/// \param kvqg [L][kvqg_stride]: k, v, q, gate back to back
/// \param q_norm, k_norm DH weights each
/// \param rope the chunk's table (row l = position pos0 + l); unused when !rope_on
inline void rope_store_kv(bf16* kvqg, int L, const muse_glimmer_desc& desc, const rope_table& rope,
                          const kv_cache_view& kv, int pos0, const bf16* q_norm, const bf16* k_norm,
                          bool rope_on) {
    const int DH = desc.DH, half = desc.RoPE_DIM / 2;
    assert(half * 2 == DH && half % 16 == 0);
    const int stride = desc.kvqg_stride();
    const float eps = desc.rms_norm_eps;
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int l = (int)l0; l < (int)l1; l++) {
            const float* c = rope_on ? rope.cos_t.data() + (size_t)l * half : nullptr;
            const float* s = rope_on ? rope.sin_t.data() + (size_t)l * half : nullptr;
            bf16* row = kvqg + (size_t)l * stride;
            for (uint32_t h = 0; h < desc.num_kv_heads; h++) {
                bf16* k = row + h * DH;
                rms_norm_row(k, k, k_norm, DH, eps);
                if (rope_on) head_rope(k, half, c, s);
                memcpy(kv.row(0, h, pos0 + l), k, DH * sizeof(bf16));
                memcpy(kv.row(1, h, pos0 + l), row + desc.DK + h * DH, DH * sizeof(bf16));
            }
            for (uint32_t h = 0; h < desc.num_heads; h++) {
                bf16* q = row + desc.DK + desc.DV + h * DH;
                rms_norm_row(q, q, q_norm, DH, eps);
                if (rope_on) head_rope(q, half, c, s);
            }
        }
    });
}

/// \brief o[l] *= sigmoid(g[l]), the attention output gate; g is the gate part of the
///        k|v|q|gate rows (row stride g_stride), o is [L][n]
inline void sigmoid_gate(bf16* o, const bf16* g, int g_stride, int L, int n) {
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) {
            bf16* orow = o + (size_t)l * n;
            const bf16* grow = g + (size_t)l * g_stride;
            for (int i = 0; i < n; i++) {
                const float sg = (float)(bf16)(1.0f / (1.0f + std::exp(-(float)grow[i])));
                orow[i] = (bf16)(sg * (float)orow[i]);
            }
        }
    });
}

/// \brief hid[l] = silu(gate) * up, from rows stored as the decode GLU reads them:
///        [up slab | gate slab] repeated (muse_glimmer_model_def.cpp interleave_up_gate)
/// \param width the MLP width; fused rows are 2 * width
/// \param slab rows per [up | gate] piece
inline void silu_glu_row(bf16* o, const bf16* f, int width, int slab) {
    for (int s = 0; s < width / slab; s++) {
        const bf16* up = f + (size_t)s * 2 * slab;
        const bf16* gate = up + slab;
        for (int i = 0; i < slab; i++) {
            const float g = (float)gate[i];
            const float silu = (float)(bf16)(g / (1.0f + std::exp(-g)));
            o[s * slab + i] = (bf16)(silu * (float)up[i]);
        }
    }
}

/// \brief silu_glu_row over L rows
inline void silu_glu(bf16* hid, const bf16* fused, int L, int width, int slab) {
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) silu_glu_row(hid + (size_t)l * width, fused + (size_t)l * 2 * width, width, slab);
    });
}

}  // namespace muse_cpu
