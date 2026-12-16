// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_cpu_functions.hpp
/// \brief The small per-row prefill steps of Gemma 4 MoE, on the host
/// \note Norms (x * w, no 1 + w), q / k norm + NEOX RoPE, v_norm, GELU-tanh GLU,
///       residual, and the softmax top-k router. fp32 inside; the residual stream and
///       every matmul input are bf16, as in the decode layer.
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <vector>
#include "gemma4_moe_prefill_ops.hpp"

namespace gemma4_moe_cpu {

/// \brief 16 lanes of bf16 or fp32 as fp32
inline __m512 load16(const bf16* p) { return load_bfloat16_to_m512(p); }
inline __m512 load16(const float* p) { return _mm512_loadu_ps(p); }
/// \brief 16 fp32 lanes stored as bf16 (rounded to nearest even, as bf16(float)) or fp32
inline void store16(bf16* p, __m512 v) {
    const __m512i i = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(i, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
}
inline void store16(float* p, __m512 v) { _mm512_storeu_ps(p, v); }
/// \brief store16 as a streaming store (p 32-byte aligned): for rows the NPU reads next
///        and the host does not, so that they cost no read for ownership and their
///        flush finds no dirty line. The writer fences (_mm_sfence) before the flush.
inline void store16_nt(bf16* p, __m512 v) {
    const __m512i i = _mm512_castps_si512(v);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    const __m512i r = _mm512_add_epi32(i, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(p), _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
}
template <bool NT>
inline void store16_to(bf16* p, __m512 v) {
    if constexpr (NT) store16_nt(p, v); else store16(p, v);
}

/// \brief sum of x[d]^2 over D (a multiple of 16), fp32 lanes
template <typename T>
inline float sum_squares(const T* x, int D) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    int d = 0;
    for (; d + 32 <= D; d += 32) {
        const __m512 a = load16(x + d), b = load16(x + d + 16);
        s0 = _mm512_fmadd_ps(a, a, s0);
        s1 = _mm512_fmadd_ps(b, b, s1);
    }
    for (; d < D; d += 16) {
        const __m512 a = load16(x + d);
        s0 = _mm512_fmadd_ps(a, a, s0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

/// \brief out[l] = x[l] * rsqrt(mean(x[l]^2) + eps) (* w, if w is not null); D a
///        multiple of 16, out may be x
/// \param ldx, ldo row strides of x and out (elements)
template <typename TI, typename TO>
inline void rms_norm(TO* out, size_t ldo, const TI* x, size_t ldx, const bf16* w, int L, int D, float eps) {
    assert(D % 16 == 0);
    for_rows(0, L, [&](int l) {
        const TI* xr = x + (size_t)l * ldx;
        TO* o = out + (size_t)l * ldo;
        const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(xr, D) / D + eps));
        for (int d = 0; d < D; d += 16) {
            const __m512 n = _mm512_mul_ps(load16(xr + d), r);
            store16(o + d, w ? _mm512_mul_ps(n, load16(w + d)) : n);
        }
    });
}

/// \brief one head: rms norm (weighted when w is not null), then NEOX RoPE when cos_t
///        is not null, into `out` (may be `h`); DH a multiple of 32
/// \note x * cos + rotate_half(x) * sin, rotate_half(x) = [-x2, x1]; cos / sin fp32 as
///       transformers. The pairs past the rotated part have inv_freq 0: cos 1, sin 0.
/// \tparam NT streaming stores into `out` (32-byte aligned)
template <bool NT = false>
inline void head_norm_rope(bf16* out, const bf16* h, const bf16* w, int DH, float eps,
                           const float* cos_t, const float* sin_t, float* n) {
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(sum_squares(h, DH) / DH + eps));
    for (int d = 0; d < DH; d += 16) {
        const __m512 v = _mm512_mul_ps(load16(h + d), r);
        _mm512_storeu_ps(n + d, w ? _mm512_mul_ps(v, load16(w + d)) : v);
    }
    if (!cos_t) {
        for (int d = 0; d < DH; d += 16) store16_to<NT>(out + d, _mm512_loadu_ps(n + d));
        return;
    }
    const int half = DH / 2;
    for (int i = 0; i < half; i += 16) {
        const __m512 x1 = _mm512_loadu_ps(n + i), x2 = _mm512_loadu_ps(n + i + half);
        const __m512 c = _mm512_loadu_ps(cos_t + i), sn = _mm512_loadu_ps(sin_t + i);
        store16_to<NT>(out + i, _mm512_fmsub_ps(x1, c, _mm512_mul_ps(x2, sn)));
        store16_to<NT>(out + i + half, _mm512_fmadd_ps(x2, c, _mm512_mul_ps(x1, sn)));
    }
}

/// \brief cos / sin of positions pos0 .. pos0 + L - 1, [L][inv_freq.size()] each
inline void rope_table(std::vector<float>& cos_t, std::vector<float>& sin_t, const std::vector<float>& inv_freq,
                       int L, int pos0) {
    const int half = (int)inv_freq.size();
    cos_t.resize((size_t)L * half);
    sin_t.resize((size_t)L * half);
    for_rows(0, L, [&](int l) {
        for (int i = 0; i < half; i++) {
            const float angle = inv_freq[i] * (float)(pos0 + l);
            cos_t[(size_t)l * half + i] = std::cos(angle);
            sin_t[(size_t)l * half + i] = std::sin(angle);
        }
    });
}

/// \brief q / k / v of one layer from the projection rows
/// \param qkv [L][q_dim + k_dim (+ k_dim)]: q, k, then v on a sliding layer; a global
///            layer has no v_proj (attention_k_eq_v) and takes V from k_proj's output
/// \param q_out k_out v_out: q normed + roped (in place in qkv), K normed + roped, V
///        v_normed (unweighted), [L][k_dim] each
/// \param cos_t sin_t the chunk's rope_table, [L][DH / 2]
/// \param stream q, K and V with streaming stores (store16_nt), when the NPU reads them
///        next (taken only when every output row is 32-byte aligned)
inline void qkv_norm_rope(bf16* qkv, bf16* k_out, bf16* v_out, int L, int num_heads, int num_kv_heads, int DH,
                          bool k_eq_v, const float* cos_t, const float* sin_t, const bf16* q_norm_w,
                          const bf16* k_norm_w, float eps, bool stream = false) {
    const int q_dim = num_heads * DH, k_dim = num_kv_heads * DH;
    const int stride = q_dim + k_dim + (k_eq_v ? 0 : k_dim);
    const int half = DH / 2;
    auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 32 == 0; };
    stream = stream && aligned(qkv) && aligned(k_out) && aligned(v_out) && (stride * sizeof(bf16)) % 32 == 0
          && (DH * sizeof(bf16)) % 32 == 0;
    auto rows = [&](auto nt, int64_t l0, int64_t l1) {
        constexpr bool NT = decltype(nt)::value;
        std::vector<float> n(DH);
        for (int l = (int)l0; l < (int)l1; l++) {
            const float* c = cos_t + (size_t)l * half;
            const float* sn = sin_t + (size_t)l * half;
            bf16* row = qkv + (size_t)l * stride;
            const bf16* k_raw = row + q_dim;
            const bf16* v_raw = k_eq_v ? k_raw : k_raw + k_dim;
            for (int h = 0; h < num_kv_heads; h++) {
                head_norm_rope<NT>(k_out + (size_t)l * k_dim + h * DH, k_raw + h * DH, k_norm_w, DH, eps, c, sn, n.data());
                head_norm_rope<NT>(v_out + (size_t)l * k_dim + h * DH, v_raw + h * DH, nullptr, DH, eps, nullptr,
                                   nullptr, n.data());
            }
            for (int h = 0; h < num_heads; h++) {
                head_norm_rope<NT>(row + h * DH, row + h * DH, q_norm_w, DH, eps, c, sn, n.data());
            }
        }
        if (NT) _mm_sfence();
    };
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        if (stream) rows(std::true_type{}, l0, l1); else rows(std::false_type{}, l0, l1);
    });
}

/// \brief gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

/// \brief hid[l] = gelu_tanh(gate) * up, from rows stored as the decode GLU reads them:
///        [up slab | gate slab] repeated (gemma4_moe_detail::interleave_rows)
/// \param width the padded MLP width (dense_size or expert_size); fused rows are 2 * width
inline void gelu_glu(bf16* hid, const bf16* fused, int L, int width, int slab) {
    for_rows(0, L, [&](int l) {
        const bf16* f = fused + (size_t)l * 2 * width;
        bf16* o = hid + (size_t)l * width;
        for (int s = 0; s < width / slab; s++) {
            const bf16* up = f + (size_t)s * 2 * slab;
            const bf16* gate = up + slab;
            for (int i = 0; i < slab; i++) {
                o[s * slab + i] = (bf16)(gelu_tanh((float)gate[i]) * (float)up[i]);
            }
        }
    });
}

/// \brief x[l] += y[l] over D columns (a multiple of 16), y with row stride ldy, rounded to bf16
inline void add_rows(bf16* x, const bf16* y, size_t ldy, int L, int D) {
    for_rows(0, L, [&](int l) {
        bf16* xr = x + (size_t)l * D;
        const bf16* yr = y + (size_t)l * ldy;
        for (int d = 0; d < D; d += 16) store16(xr + d, _mm512_add_ps(load16(xr + d), load16(yr + d)));
    });
}

// =============================================================================
// MoE router
// =============================================================================
/// \brief logits[l][e] = x[l] . W'[e] in fp32, W' in the router's read order
///        (gemma4_moe_desc::load_layer_weights: 32-expert x 256-input blocks,
///        expert-block major, each block input-major with its 32 experts adjacent;
///        experts 0..E/2 at w0, E/2..E at w1)
inline void router_logits(float* logits, const bf16* x, const bf16* w0, const bf16* w1, int L, int D, int E) {
    constexpr int ROW = 32, COL = 256, T = 4;   // T tokens share each weight load
    prefill_pool().run((L + T - 1) / T, [&](int64_t g0, int64_t g1, int) {
        std::vector<float> xf((size_t)T * D);
        for (int l0 = (int)g0 * T; l0 < std::min(L, (int)g1 * T); l0 += T) {
            const int nt = std::min(T, L - l0);
            for (int t = 0; t < T; t++) {   // past the last token: a copy of it, not stored
                const bf16* xr = x + (size_t)(l0 + std::min(t, nt - 1)) * D;
                for (int d = 0; d < D; d += 16) _mm512_storeu_ps(xf.data() + (size_t)t * D + d, load16(xr + d));
            }
            for (int eb = 0; eb < E; eb += ROW) {
                const bf16* w = eb < E / 2 ? w0 : w1;
                const int ebl = eb < E / 2 ? eb : eb - E / 2;
                __m512 a[T][2];
                for (int t = 0; t < T; t++) a[t][0] = a[t][1] = _mm512_setzero_ps();
                for (int db = 0; db < D; db += COL) {
                    const bf16* blk = w + ((size_t)(ebl / ROW) * (D / COL) + db / COL) * ROW * COL;
                    for (int d = 0; d < COL; d++) {
                        const __m512 wa = load16(blk + d * ROW), wb = load16(blk + d * ROW + 16);
                        for (int t = 0; t < T; t++) {
                            const __m512 xv = _mm512_set1_ps(xf[(size_t)t * D + db + d]);
                            a[t][0] = _mm512_fmadd_ps(xv, wa, a[t][0]);
                            a[t][1] = _mm512_fmadd_ps(xv, wb, a[t][1]);
                        }
                    }
                }
                for (int t = 0; t < nt; t++) {
                    _mm512_storeu_ps(logits + (size_t)(l0 + t) * E + eb, a[t][0]);
                    _mm512_storeu_ps(logits + (size_t)(l0 + t) * E + eb + 16, a[t][1]);
                }
            }
        }
    });
}

/// \brief tokens routed to one expert, with their routing weights
struct expert_task {
    int expert;
    std::vector<int> tokens;
    std::vector<float> weights;
};

/// \brief softmax, top k, renormalised over the k, times the expert's output scale;
///        grouped into one task per used expert
/// \note Ties go to the lower expert index (torch.topk).
inline std::vector<expert_task> route(const float* logits, const std::vector<float>& expert_scale, int L, int E, int top_k) {
    std::vector<int> ids((size_t)L * top_k);
    std::vector<float> wts((size_t)L * top_k);
    for_rows(0, L, [&](int l) {
        const float* lg = logits + (size_t)l * E;
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int a, int b) {
            return lg[a] > lg[b] || (lg[a] == lg[b] && a < b);
        });
        // softmax then renormalise over the top k = softmax over the top k
        const float m = lg[order[0]];
        float sum = 0.0f;
        for (int k = 0; k < top_k; k++) sum += std::exp(lg[order[k]] - m);
        for (int k = 0; k < top_k; k++) {
            const int e = order[k];
            ids[(size_t)l * top_k + k] = e;
            wts[(size_t)l * top_k + k] = std::exp(lg[e] - m) / sum * expert_scale[e];
        }
    });
    std::vector<expert_task> by_expert(E);
    for (int e = 0; e < E; e++) by_expert[e].expert = e;
    for (int l = 0; l < L; l++) {
        for (int k = 0; k < top_k; k++) {
            expert_task& t = by_expert[ids[(size_t)l * top_k + k]];
            t.tokens.push_back(l);
            t.weights.push_back(wts[(size_t)l * top_k + k]);
        }
    }
    std::vector<expert_task> tasks;
    for (auto& t : by_expert)
        if (!t.tokens.empty()) tasks.push_back(std::move(t));
    return tasks;
}

}  // namespace gemma4_moe_cpu
