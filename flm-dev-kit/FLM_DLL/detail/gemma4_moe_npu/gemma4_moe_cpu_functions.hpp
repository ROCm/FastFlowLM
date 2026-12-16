// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_cpu_functions.hpp
/// \brief The small per-row prefill steps of Gemma 4 MoE, on the host
/// \note Norms (x * w, no 1 + w), q / k norm + NEOX RoPE, v_norm, GELU-tanh GLU,
///       residual, and the softmax top-k router. fp32 inside; the residual stream and
///       every matmul input are bf16, as in the decode layer.
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include "gemma4_moe_prefill_ops.hpp"

namespace gemma4_moe_cpu {

/// \brief out[l] = x[l] * rsqrt(mean(x[l]^2) + eps) (* w, if w is not null)
/// \param ldx, ldo row strides of x and out (elements)
template <typename TI, typename TO>
inline void rms_norm(TO* out, size_t ldo, const TI* x, size_t ldx, const bf16* w, int L, int D, float eps) {
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        const TI* xr = x + (size_t)l * ldx;
        TO* o = out + (size_t)l * ldo;
        double ss = 0.0;
        for (int d = 0; d < D; d++) ss += (double)(float)xr[d] * (float)xr[d];
        const float r = 1.0f / std::sqrt((float)(ss / D) + eps);
        for (int d = 0; d < D; d++) {
            const float n = (float)xr[d] * r;
            o[d] = (TO)(w ? n * (float)w[d] : n);
        }
    }
}

/// \brief one head: rms norm (weighted when w is not null), then NEOX RoPE when cos_t
///        is not null, into `out` (may be `h`)
/// \note x * cos + rotate_half(x) * sin, rotate_half(x) = [-x2, x1]; cos / sin fp32 as
///       transformers. The pairs past the rotated part have inv_freq 0: cos 1, sin 0.
inline void head_norm_rope(bf16* out, const bf16* h, const bf16* w, int DH, float eps,
                           const float* cos_t, const float* sin_t, float* n) {
    double ss = 0.0;
    for (int d = 0; d < DH; d++) ss += (double)(float)h[d] * (float)h[d];
    const float r = 1.0f / std::sqrt((float)(ss / DH) + eps);
    for (int d = 0; d < DH; d++) n[d] = (float)h[d] * r * (w ? (float)w[d] : 1.0f);
    if (!cos_t) {
        for (int d = 0; d < DH; d++) out[d] = (bf16)n[d];
        return;
    }
    const int half = DH / 2;
    for (int i = 0; i < half; i++) {
        out[i] = (bf16)(n[i] * cos_t[i] - n[i + half] * sin_t[i]);
        out[i + half] = (bf16)(n[i + half] * cos_t[i] + n[i] * sin_t[i]);
    }
}

/// \brief q / k / v of one layer from the projection rows
/// \param qkv [L][q_dim + k_dim (+ k_dim)]: q, k, then v on a sliding layer; a global
///            layer has no v_proj (attention_k_eq_v) and takes V from k_proj's output
/// \param q_out k_out v_out: q normed + roped (in place in qkv), K normed + roped, V
///        v_normed (unweighted), [L][k_dim] each
inline void qkv_norm_rope(bf16* qkv, bf16* k_out, bf16* v_out, int L, int pos0, int num_heads, int num_kv_heads,
                          int DH, bool k_eq_v, const std::vector<float>& inv_freq, const bf16* q_norm_w,
                          const bf16* k_norm_w, float eps) {
    const int q_dim = num_heads * DH, k_dim = num_kv_heads * DH;
    const int stride = q_dim + k_dim + (k_eq_v ? 0 : k_dim);
    const int half = DH / 2;
    #pragma omp parallel num_threads(prefill_threads())
    {
        std::vector<float> cos_t(half), sin_t(half), n(DH);
        #pragma omp for schedule(static)
        for (int l = 0; l < L; l++) {
            for (int i = 0; i < half; i++) {
                const float angle = inv_freq[i] * (float)(pos0 + l);
                cos_t[i] = std::cos(angle);
                sin_t[i] = std::sin(angle);
            }
            bf16* row = qkv + (size_t)l * stride;
            const bf16* k_raw = row + q_dim;
            const bf16* v_raw = k_eq_v ? k_raw : k_raw + k_dim;
            for (int h = 0; h < num_kv_heads; h++) {
                head_norm_rope(k_out + (size_t)l * k_dim + h * DH, k_raw + h * DH, k_norm_w, DH, eps,
                               cos_t.data(), sin_t.data(), n.data());
                head_norm_rope(v_out + (size_t)l * k_dim + h * DH, v_raw + h * DH, nullptr, DH, eps,
                               nullptr, nullptr, n.data());
            }
            for (int h = 0; h < num_heads; h++) {
                head_norm_rope(row + h * DH, row + h * DH, q_norm_w, DH, eps, cos_t.data(), sin_t.data(), n.data());
            }
        }
    }
}

/// \brief gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))
inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
}

/// \brief hid[l] = gelu_tanh(gate) * up, from rows stored as the decode GLU reads them:
///        [up slab | gate slab] repeated (gemma4_moe_detail::interleave_rows)
/// \param width the padded MLP width (dense_size or expert_size); fused rows are 2 * width
inline void gelu_glu(bf16* hid, const bf16* fused, int L, int width, int slab) {
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        const bf16* f = fused + (size_t)l * 2 * width;
        bf16* o = hid + (size_t)l * width;
        for (int s = 0; s < width / slab; s++) {
            const bf16* up = f + (size_t)s * 2 * slab;
            const bf16* gate = up + slab;
            for (int i = 0; i < slab; i++) {
                o[s * slab + i] = (bf16)(gelu_tanh((float)gate[i]) * (float)up[i]);
            }
        }
    }
}

/// \brief x[l] += y[l] over D columns, y with row stride ldy, rounded to bf16
inline void add_rows(bf16* x, const bf16* y, size_t ldy, int L, int D) {
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        for (int d = 0; d < D; d++) {
            x[(size_t)l * D + d] = (bf16)((float)x[(size_t)l * D + d] + (float)y[(size_t)l * ldy + d]);
        }
    }
}

// =============================================================================
// MoE router
// =============================================================================
/// \brief logits[l][e] = x[l] . W'[e] in fp32, W' in the router's read order
///        (gemma4_moe_desc::load_layer_weights: 32-expert x 256-input blocks,
///        expert-block major, each block input-major with its 32 experts adjacent;
///        experts 0..E/2 at w0, E/2..E at w1)
inline void router_logits(float* logits, const bf16* x, const bf16* w0, const bf16* w1, int L, int D, int E) {
    constexpr int ROW = 32, COL = 256;
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
        const bf16* xr = x + (size_t)l * D;
        for (int eb = 0; eb < E; eb += ROW) {
            const bf16* w = eb < E / 2 ? w0 : w1;
            const int ebl = eb < E / 2 ? eb : eb - E / 2;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            for (int db = 0; db < D; db += COL) {
                const bf16* blk = w + ((size_t)(ebl / ROW) * (D / COL) + db / COL) * ROW * COL;
                for (int d = 0; d < COL; d++) {
                    const __m512 xv = _mm512_set1_ps((float)xr[db + d]);
                    a0 = _mm512_fmadd_ps(xv, load_bfloat16_to_m512(blk + d * ROW), a0);
                    a1 = _mm512_fmadd_ps(xv, load_bfloat16_to_m512(blk + d * ROW + 16), a1);
                }
            }
            _mm512_storeu_ps(logits + (size_t)l * E + eb, a0);
            _mm512_storeu_ps(logits + (size_t)l * E + eb + 16, a1);
        }
    }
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
    #pragma omp parallel for num_threads(prefill_threads()) schedule(static)
    for (int l = 0; l < L; l++) {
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
    }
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
