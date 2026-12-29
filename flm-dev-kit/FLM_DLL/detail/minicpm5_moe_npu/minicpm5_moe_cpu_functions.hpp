// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_cpu_functions.hpp
/// \brief The small per-row prefill steps of MiniCPM5-15B-A2.5B, on the host
/// \note Norms, RoPE, the K/V rows into the decode cache, the attention output
///       gate, SiLU-GLU, residual, and the MoE router. Every step reads and
///       writes bf16, fp32 inside (as the decode overlay does).
#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include "minicpm5_moe_prefill_ops.hpp"

namespace minicpm5_moe_cpu {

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

/// \brief out[l] = w * bf16(x[l] * rsqrt(mean(x[l]^2) + eps))
inline void rms_norm(bf16* out, const bf16* x, const bf16* w, int L, int D, float eps) {
    assert(D % 16 == 0);
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) {
            const bf16* xr = x + (size_t)l * D;
            bf16* o = out + (size_t)l * D;
            __m512d ss0 = _mm512_setzero_pd();
            __m512d ss1 = _mm512_setzero_pd();
            for (int d = 0; d < D; d += 16) {
                const __m512 v = load_bfloat16_to_m512(xr + d);
                const __m512d lo = _mm512_cvtps_pd(_mm512_castps512_ps256(v));
                const __m512d hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1));
                ss0 = _mm512_fmadd_pd(lo, lo, ss0);
                ss1 = _mm512_fmadd_pd(hi, hi, ss1);
            }
            const double ss = _mm512_reduce_add_pd(_mm512_add_pd(ss0, ss1));
            const float r = 1.0f / std::sqrt((float)(ss / D) + eps);
            const __m512 rv = _mm512_set1_ps(r);
            for (int d = 0; d < D; d += 16) {
                const __m512 n = round_bf16(_mm512_mul_ps(load_bfloat16_to_m512(xr + d), rv));
                store_bf16(o + d, _mm512_mul_ps(n, load_bfloat16_to_m512(w + d)));
            }
        }
    });
}

/// \brief elements of one k|v|q|gate projection row (the decode proj order)
inline int kvqg_stride(const minicpm5_moe_desc& desc) { return desc.DK + desc.DV + 2 * desc.DQ; }

/// \brief cos / sin of every position of a chunk, [L][RoPE_DIM / 2] each, bf16 values
///        as in the decode overlay's RoPE table; the angle is fp32 inv_freq * pos.
///        The same for every layer: built once per chunk.
struct rope_table {
    int half = 0;
    std::vector<float> cos_t, sin_t;
    void build(int L, const minicpm5_moe_desc& desc, int pos0) {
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
/// \note No q/k norm in this model. half % 16 == 0.
inline void head_rope(bf16* h, int half, const float* cos_t, const float* sin_t) {
    for (int i = 0; i < half; i += 16) {
        const __m512 x1 = load_bfloat16_to_m512(h + i), x2 = load_bfloat16_to_m512(h + i + half);
        const __m512 c = _mm512_loadu_ps(cos_t + i), s = _mm512_loadu_ps(sin_t + i);
        store_bf16(h + i, _mm512_fmsub_ps(x1, c, _mm512_mul_ps(x2, s)));
        store_bf16(h + i + half, _mm512_fmadd_ps(x2, c, _mm512_mul_ps(x1, s)));
    }
}

/// \brief RoPE on the k and q heads of the k|v|q|gate projection rows, in place, and the
///        new K (roped) and V rows into the decode KV cache, rows pos0 .. pos0 + L - 1
/// \param kvqg [L][kvqg_stride]: k, v, q, gate back to back
/// \param rope the chunk's table (row l = position pos0 + l)
inline void rope_store_kv(bf16* kvqg, int L, const minicpm5_moe_desc& desc, const rope_table& rope,
                          const kv_cache_view& kv, int pos0) {
    const int DH = desc.DH, half = rope.half;
    assert(half * 2 == DH && half % 16 == 0);
    const int stride = kvqg_stride(desc);
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int l = (int)l0; l < (int)l1; l++) {
            const float* c = rope.cos_t.data() + (size_t)l * half;
            const float* s = rope.sin_t.data() + (size_t)l * half;
            bf16* row = kvqg + (size_t)l * stride;
            const uint32_t dup = desc.num_kv_heads / desc.model_kv_heads;
            for (uint32_t h = 0; h < desc.model_kv_heads; h++) {
                head_rope(row + (h * dup) * DH, half, c, s);
                memcpy(kv.row(0, h, pos0 + l), row + (h * dup) * DH, DH * sizeof(bf16));
                memcpy(kv.row(1, h, pos0 + l), row + desc.DK + (h * dup) * DH, DH * sizeof(bf16));
            }
            for (uint32_t h = 0; h < desc.num_heads; h++) head_rope(row + desc.DK + desc.DV + h * DH, half, c, s);
        }
    });
}

/// \brief (float)(bf16)sigmoid(g) for every bf16 g, indexed by its bits
inline const float* sigmoid_bf16_table() {
    static const std::vector<float> table = [] {
        std::vector<float> t(65536);
        for (uint32_t b = 0; b < 65536; b++) {
            const float g = (float)bf16((uint16_t)b, true);
            t[b] = (float)(bf16)(1.0f / (1.0f + std::exp(-g)));
        }
        return t;
    }();
    return table.data();
}

/// \brief attn[l] *= sigmoid(gate[l]), the gate being the last DQ of each k|v|q|gate row
inline void attn_gate(bf16* attn, const bf16* kvqg, int L, const minicpm5_moe_desc& desc) {
    const int stride = kvqg_stride(desc), DQ = desc.DQ;
    assert(DQ % 16 == 0);
    const float* sig = sigmoid_bf16_table();
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        for (int64_t l = l0; l < l1; l++) {
            const bf16* g = kvqg + (size_t)l * stride + desc.DK + desc.DV + DQ;
            bf16* a = attn + (size_t)l * DQ;
            for (int i = 0; i < DQ; i += 16) {
                const __m512i gi = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g + i)));
                store_bf16(a + i, _mm512_mul_ps(load_bfloat16_to_m512(a + i), _mm512_i32gather_ps(gi, sig, 4)));
            }
        }
    });
}

/// \brief hid[l] = silu(gate) * up, from rows stored as the decode GLU reads them:
///        [up slab | gate slab] repeated (minicpm5_moe_model_def.cpp interleave_up_gate)
/// \param width the MLP width (512, shared and routed experts); fused rows are 2 * width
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

/// \brief x += y, rows of D, rounded to bf16 (the residual stream is bf16)
inline void add_rows(bf16* x, const bf16* y, size_t n) {
    assert(n % 16 == 0);
    prefill_pool().run((int64_t)n / 16, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b * 16; i < e * 16; i += 16)
            store_bf16(x + i, _mm512_add_ps(load_bfloat16_to_m512(x + i), load_bfloat16_to_m512(y + i)));
    });
}

/// \brief x += bf16(y), y fp32 (the MoE sum is kept in fp32 until it joins the residual)
inline void add_rows_f32(bf16* x, const float* y, size_t n) {
    assert(n % 16 == 0);
    prefill_pool().run((int64_t)n / 16, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b * 16; i < e * 16; i += 16)
            store_bf16(x + i, _mm512_add_ps(load_bfloat16_to_m512(x + i), round_bf16(_mm512_loadu_ps(y + i))));
    });
}

// =============================================================================
// MoE router
// =============================================================================
/// \brief logits[l][e] = x[l] . W[e] in fp32, W in the router's read order
///        (minicpm5_moe_model_def.cpp: 32-expert x 256-input blocks, expert-block major,
///        each block input-major with its 32 experts adjacent)
/// \note Rows go 8 at a time, so each weight vector is loaded once per 8 rows; every
///       logit is still one chain of fmas over d in order, as with one row at a time.
#if defined(__GNUC__) && defined(__x86_64__)
// Pre-pack router weights [E/32][D/256][256][32] bf16 -> [E/32][D/256][128 pairs][2 halves][16 experts x 2 bf16]
// so router_logits_bf16_prepacked needs zero unpack/shuffle instructions in its inner loop!
inline void prepack_router_w_bf16(const bf16* w, uint16_t* dst, int D, int E) {
    constexpr int ROW = minicpm5_moe_desc::ROUTER_ROW_BLOCK, COL = minicpm5_moe_desc::ROUTER_COL_BLOCK;
    const int n_eb = E / ROW, n_db = D / COL;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(w);
    uint16_t* out = dst;
    for (int eb = 0; eb < n_eb; eb++) {
        for (int db = 0; db < n_db; db++) {
            const uint16_t* blk = src + ((size_t)eb * n_db + db) * ROW * COL;
            for (int d = 0; d < COL; d += 2) {
                for (int e = 0; e < 16; e++) {
                    *out++ = blk[d * ROW + e];
                    *out++ = blk[(d + 1) * ROW + e];
                }
                for (int e = 16; e < 32; e++) {
                    *out++ = blk[d * ROW + e];
                    *out++ = blk[(d + 1) * ROW + e];
                }
            }
        }
    }
}

__attribute__((target("avx512f,avx512vl,avx512bw,avx512bf16")))
inline void router_logits_bf16_prepacked_range(float* logits, const bf16* x, const uint16_t* wp, int L, int D, int E, int64_t st0, int64_t st1) {
    constexpr int ROW = minicpm5_moe_desc::ROUTER_ROW_BLOCK, COL = minicpm5_moe_desc::ROUTER_COL_BLOCK;
    constexpr int R = 8;
    const int n_eb = E / ROW, n_db = D / COL;
    alignas(64) uint32_t xp[R * (COL / 2)];
    alignas(64) float acc[R * 160];
    for (int st = (int)st0; st < (int)st1; st++) {
        const int l0 = st * R, rows = std::min(R, L - l0);
        std::memset(acc, 0, sizeof(acc));
        for (int db = 0; db < n_db; db++) {
            for (int r = 0; r < R; r++) {
                const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + (size_t)(l0 + std::min(r, rows - 1)) * D + db * COL);
                std::memcpy(xp + r * (COL / 2), xr, (COL / 2) * sizeof(uint32_t));
            }
            for (int eb = 0; eb < n_eb; eb++) {
                __m512 a0[R], a1[R];
                for (int r = 0; r < R; r++) {
                    a0[r] = _mm512_load_ps(acc + r * 160 + eb * ROW);
                    a1[r] = _mm512_load_ps(acc + r * 160 + eb * ROW + 16);
                }
                const uint16_t* blk = wp + ((size_t)eb * n_db + db) * ROW * COL;
                for (int dp = 0; dp < COL / 2; dp++) {
                    const __m512bh bw0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(blk + dp * 64));
                    const __m512bh bw1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(blk + dp * 64 + 32));
                    for (int r = 0; r < R; r++) {
                        const __m512bh xv = reinterpret_cast<__m512bh>(_mm512_set1_epi32((int)xp[r * (COL / 2) + dp]));
                        a0[r] = _mm512_dpbf16_ps(a0[r], xv, bw0);
                        a1[r] = _mm512_dpbf16_ps(a1[r], xv, bw1);
                    }
                }
                for (int r = 0; r < R; r++) {
                    _mm512_store_ps(acc + r * 160 + eb * ROW, a0[r]);
                    _mm512_store_ps(acc + r * 160 + eb * ROW + 16, a1[r]);
                }
            }
        }
        for (int r = 0; r < rows; r++) {
            std::memcpy(logits + (size_t)(l0 + r) * E, acc + r * 160, (size_t)E * sizeof(float));
        }
    }
}

inline void router_logits_bf16_prepacked(float* logits, const bf16* x, const uint16_t* wp, int L, int D, int E) {
    constexpr int R = 8;
    const int steps = (L + R - 1) / R;
    prefill_pool().run(steps, [&](int64_t st0, int64_t st1, int) {
        router_logits_bf16_prepacked_range(logits, x, wp, L, D, E, st0, st1);
    });
}
#endif

inline void router_logits(float* logits, const bf16* x, const bf16* w, int L, int D, int E) {
    constexpr int ROW = minicpm5_moe_desc::ROUTER_ROW_BLOCK, COL = minicpm5_moe_desc::ROUTER_COL_BLOCK;
    static_assert(ROW == 32, "two 16-lane accumulators per expert block");
    // L1-resident K-tiling: keep [R x 256] fp32 x-tile (8 KB) in L1D and accumulate all E=160 experts per tile
    constexpr int R = 8;
    const int steps = (L + R - 1) / R;
    const int n_eb = E / ROW;
    prefill_pool().run(steps, [&](int64_t st0, int64_t st1, int) {
        alignas(64) float xt[R * COL];
        alignas(64) float acc[R * 160];
        for (int st = (int)st0; st < (int)st1; st++) {
            const int l0 = st * R, rows = std::min(R, L - l0);
            std::memset(acc, 0, sizeof(acc));
            for (int db = 0; db < D; db += COL) {
                for (int r = 0; r < R; r++) {
                    const bf16* xr = x + (size_t)(l0 + std::min(r, rows - 1)) * D + db;
                    float* xd = xt + (size_t)r * COL;
                    for (int d = 0; d < COL; d += 16) _mm512_store_ps(xd + d, load_bfloat16_to_m512(xr + d));
                }
                for (int eb = 0; eb < n_eb; eb++) {
                    __m512 a0[R], a1[R];
                    for (int r = 0; r < R; r++) {
                        a0[r] = _mm512_load_ps(acc + r * 160 + eb * ROW);
                        a1[r] = _mm512_load_ps(acc + r * 160 + eb * ROW + 16);
                    }
                    const bf16* blk = w + ((size_t)eb * (D / COL) + db / COL) * ROW * COL;
                    for (int d = 0; d < COL; d++) {
                        const __m512 w0 = load_bfloat16_to_m512(blk + d * ROW);
                        const __m512 w1 = load_bfloat16_to_m512(blk + d * ROW + 16);
                        for (int r = 0; r < R; r++) {
                            const __m512 xv = _mm512_set1_ps(xt[(size_t)r * COL + d]);
                            a0[r] = _mm512_fmadd_ps(xv, w0, a0[r]);
                            a1[r] = _mm512_fmadd_ps(xv, w1, a1[r]);
                        }
                    }
                    for (int r = 0; r < R; r++) {
                        _mm512_store_ps(acc + r * 160 + eb * ROW, a0[r]);
                        _mm512_store_ps(acc + r * 160 + eb * ROW + 16, a1[r]);
                    }
                }
            }
            for (int r = 0; r < rows; r++) {
                std::memcpy(logits + (size_t)(l0 + r) * E, acc + r * 160, (size_t)E * sizeof(float));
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

/// \brief sigmoid scores, top k of (score + bias), weight = score / sum * scaling
///        (the bias only picks); grouped into one task per used expert
/// \note Ties in score + bias go to the lower expert index.
inline std::vector<expert_task> route(const float* logits, const std::vector<float>& bias, int L, int E, int top_k, float scaling) {
    std::vector<int> ids((size_t)L * top_k);
    std::vector<float> wts((size_t)L * top_k);
    const float* sig_lut = sigmoid_bf16_table();
    prefill_pool().run(L, [&](int64_t l0, int64_t l1, int) {
        alignas(64) float score_s[256], choice_s[256];
        int order_s[256];
        std::vector<float> score_d, choice_d;
        std::vector<int> order_d;
        float* score = (E <= 256) ? score_s : (score_d.resize(E), score_d.data());
        float* choice = (E <= 256) ? choice_s : (choice_d.resize(E), choice_d.data());
        int* order = (E <= 256) ? order_s : (order_d.resize(E), order_d.data());
        for (int64_t l = l0; l < l1; l++) {
            const float* lr = logits + (size_t)l * E;
            int e = 0;
            for (; e + 16 <= E; e += 16) {
                const __m512 lv = _mm512_loadu_ps(lr + e);
                const __m512i bi = bf16_bits(lv);
                const __m512 sv = _mm512_i32gather_ps(bi, sig_lut, 4);
                _mm512_storeu_ps(score + e, sv);
                _mm512_storeu_ps(choice + e, _mm512_add_ps(sv, _mm512_loadu_ps(bias.data() + e)));
            }
            for (; e < E; e++) {
                score[e] = 1.0f / (1.0f + std::exp(-lr[e]));
                choice[e] = score[e] + bias[e];
            }
            for (int i = 0; i < E; i++) order[i] = i;
            std::partial_sort(order, order + top_k, order + E, [&](int a, int b) {
                return choice[a] > choice[b] || (choice[a] == choice[b] && a < b);
            });
            float sum = 0.0f;
            for (int k = 0; k < top_k; k++) sum += score[order[k]];
            const float inv_sum = scaling / (sum + 1e-20f);
            for (int k = 0; k < top_k; k++) {
                ids[(size_t)l * top_k + k] = order[k];
                wts[(size_t)l * top_k + k] = score[order[k]] * inv_sum;
            }
        }
    });
    // one task per expert, tokens in order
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

}  // namespace minicpm5_moe_cpu
