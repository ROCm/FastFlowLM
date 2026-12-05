// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_mtp.cpp
/// \brief Native MTP (`blk.40`) speculative decoding engine for Qwen4-35B-A3B (`q4m`).
#include "qwen4_moe_mtp.hpp"
#include "qwen4_moe_q4nx_file.hpp"
#include "qwen4_moe_vnni.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <immintrin.h>
#include <numeric>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace q4m {
namespace {

using clk = std::chrono::steady_clock;

inline float bf2f(u16 v) { return vnni::bf16_to_f32(v); }
inline u16 f2bf(float f) { return vnni::f32_to_bf16_rne(f); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-std::clamp(x, -80.0f, 80.0f))); }
inline float silu_f(float x) { return x * sigmoid_f(x); }

inline float dot_f32(const float* a, const float* b, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline float dot_bf16_f32(const u16* w, const float* x, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(load_bf16x16(w + i), _mm512_loadu_ps(x + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; ++i) s += bf2f(w[i]) * x[i];
    return s;
}

inline void rms_norm_bf16w(float* y, const float* x, const u16* w, int n) {
    const float inv = 1.0f / std::sqrt(dot_f32(x, x, n) / (float)n + EPS);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? bf2f(w[i]) : 1.0f);
}

inline void linear_bf16_f32(float* y, const float* x, const u16* W, int T, int out_dim, int in_dim) {
    const int nt = vnni::host_moe_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) if (out_dim >= 256)
    for (int r = 0; r < out_dim; ++r) {
        const u16* wr = W + (size_t)r * in_dim;
        for (int t = 0; t < T; ++t) {
            y[(size_t)t * out_dim + r] = dot_bf16_f32(wr, x + (size_t)t * in_dim, in_dim);
        }
    }
}

/// Fast AVX-512 FLM Q4_K matmul for un-reordered `[rows/32, cols/256]` blocks (4736 B each) against T tokens (1..8).
inline void linear_q4k_f32(float* y, const float* x, const u8* w_base, int T, int rows, int cols) {
    const int n_rb = rows / QROWS;
    const int n_cb = cols / QCOLS;
    const int nt = vnni::host_moe_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rb >= 8)
    for (int rb = 0; rb < n_rb; ++rb) {
        __m512 acc0[8], acc1[8];
        for (int t = 0; t < T; ++t) { acc0[t] = _mm512_setzero_ps(); acc1[t] = _mm512_setzero_ps(); }
        for (int cb = 0; cb < n_cb; ++cb) {
            const u8* blk = w_base + ((size_t)rb * n_cb + cb) * Q4K_BYTES;
            const u8* s8 = blk;
            const u8* m8 = blk + 256;
            const u8* qs = blk + 512;
            const u16* S = reinterpret_cast<const u16*>(blk + 4608);
            const u16* M = reinterpret_cast<const u16*>(blk + 4672);
            const __m512 S0 = load_bf16x16(S), S1 = load_bf16x16(S + 16);
            const __m512 M0 = load_bf16x16(M), M1 = load_bf16x16(M + 16);
            for (int g = 0; g < 8; ++g) {
                const __m128i* sp = reinterpret_cast<const __m128i*>(s8 + g * 32);
                const __m128i* mp = reinterpret_cast<const __m128i*>(m8 + g * 32);
                const __m512 sc0 = _mm512_mul_ps(S0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp))));
                const __m512 sc1 = _mm512_mul_ps(S1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(sp + 1))));
                const __m512 mn0 = _mm512_mul_ps(M0, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp))));
                const __m512 mn1 = _mm512_mul_ps(M1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(mp + 1))));
                for (int k = 0; k < 32; ++k) {
                    const int col = cb * 256 + g * 32 + k;
                    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + (g * 32 + k) * 16));
                    const __m128i lo = _mm_and_si128(b, _mm_set1_epi8(0x0F));
                    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b, 4), _mm_set1_epi8(0x0F));
                    const __m512 w0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi))), sc0, mn0);
                    const __m512 w1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi))), sc1, mn1);
                    for (int t = 0; t < T; ++t) {
                        const __m512 xv = _mm512_set1_ps(x[(size_t)t * cols + col]);
                        acc0[t] = _mm512_fmadd_ps(xv, w0, acc0[t]);
                        acc1[t] = _mm512_fmadd_ps(xv, w1, acc1[t]);
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            _mm512_storeu_ps(y + (size_t)t * rows + rb * 32, acc0[t]);
            _mm512_storeu_ps(y + (size_t)t * rows + rb * 32 + 16, acc1[t]);
        }
    }
}

inline void rope_neox_text(float* head, int pos) {
    constexpr int H = ROPE_DIMS / 2;
    static const std::array<double, H> inv = [] {
        std::array<double, H> v{};
        for (int i = 0; i < H; ++i) v[i] = std::pow((double)ROPE_THETA, -2.0 * i / ROPE_DIMS);
        return v;
    }();
    for (int i = 0; i < H; ++i) {
        const double th = pos * inv[i];
        const float c = (float)std::cos(th), s = (float)std::sin(th);
        const float a = head[i], b = head[i + H];
        head[i] = a * c - b * s;
        head[i + H] = a * s + b * c;
    }
}

struct mtp_hc_weights {
    const u16* norm = nullptr;    // [HCD]
    const u16* down = nullptr;    // [HC_RANK, HCD]
    const u16* up = nullptr;      // [HCD, HC_RANK]
    const u16* inject = nullptr;  // [HC, HCD] (null for hc_head)
};

void run_mtp_hc_mix(const mtp_hc_weights& hc, const float* res, int T, float* x_out, float* inj_out) {
    std::vector<float> xn((size_t)T * HCD), lo((size_t)T * HC_RANK), gate((size_t)T * HCD);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < HC; ++s) {
            rms_norm_bf16w(xn.data() + (size_t)t * HCD + s * D, res + (size_t)t * HCD + s * D, hc.norm + s * D, D);
        }
    }
    linear_bf16_f32(lo.data(), xn.data(), hc.down, T, HC_RANK, HCD);
    for (float& v : lo) v = silu_f(v * (1.0f / (float)HC));
    linear_bf16_f32(gate.data(), lo.data(), hc.up, T, HCD, HC_RANK);
    if (inj_out && hc.inject) {
        for (int t = 0; t < T; ++t) {
            const float* xt = xn.data() + (size_t)t * HCD;
            for (int s = 0; s < HC; ++s) {
                inj_out[(size_t)t * HC + s] = dot_bf16_f32(hc.inject + (size_t)s * HCD, xt, HCD) * (1.0f / (float)HC);
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        float* xo = x_out + (size_t)t * D;
        std::fill(xo, xo + D, 0.0f);
        for (int s = 0; s < HC; ++s) {
            const float* xs = xn.data() + (size_t)t * HCD + s * D;
            const float* gs = gate.data() + (size_t)t * HCD + s * D;
            for (int d = 0; d < D; ++d) xo[d] += xs[d] * sigmoid_f(gs[d]);
        }
        for (int d = 0; d < D; ++d) xo[d] *= (1.0f / (float)HC);
    }
}

void run_mtp_hc_combine(float* res, const float* block_out, const float* inj, int T) {
    for (int t = 0; t < T; ++t) {
        const float* bo = block_out + (size_t)t * D;
        for (int s = 0; s < HC; ++s) {
            const float w = 2.0f * sigmoid_f(inj[(size_t)t * HC + s]);
            float* rs = res + (size_t)t * HCD + s * D;
            for (int d = 0; d < D; ++d) rs[d] += w * bo[d];
        }
    }
}

// Sparse top-K/top-P/min-P probability builder for exact Leviathan et al. speculative rejection sampling
struct sparse_dist {
    std::vector<int> ids;
    std::vector<float> probs;
    float prob_of(int id) const {
        for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == id) return probs[i];
        return 0.0f;
    }
};

sparse_dist build_sparse_dist(const float* logits, int n, const int* vocab_map, const mtp_sampling_params& sp) {
    const float inv_t = 1.0f / std::max(sp.temperature, 1e-6f);
    const int k_cap = (sp.top_k > 0 && sp.top_k < n) ? sp.top_k : std::min(n, 256);
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k_cap, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    const float max_l = logits[idx[0]];
    sparse_dist dist;
    dist.ids.reserve(k_cap);
    dist.probs.reserve(k_cap);
    float sum = 0.0f;
    for (int i = 0; i < k_cap; ++i) {
        const float p = std::exp((logits[idx[i]] - max_l) * inv_t);
        dist.ids.push_back(vocab_map ? vocab_map[idx[i]] : idx[i]);
        dist.probs.push_back(p);
        sum += p;
    }
    if (sum <= 0.0f) { dist.ids = {vocab_map ? vocab_map[idx[0]] : idx[0]}; dist.probs = {1.0f}; return dist; }
    for (float& p : dist.probs) p /= sum;
    if (sp.min_p > 0.0f) {
        const float thr = sp.min_p * dist.probs[0];
        size_t keep = 1;
        while (keep < dist.probs.size() && dist.probs[keep] >= thr) keep++;
        dist.ids.resize(keep);
        dist.probs.resize(keep);
    }
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 0;
        while (keep < dist.probs.size()) {
            cum += dist.probs[keep++];
            if (cum >= sp.top_p) break;
        }
        dist.ids.resize(keep);
        dist.probs.resize(keep);
    }
    float renorm = 0.0f;
    for (float p : dist.probs) renorm += p;
    if (renorm > 0.0f) for (float& p : dist.probs) p /= renorm;
    return dist;
}

inline double rng_u01(uint64_t& st) {
    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
    return (double)((st * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

int sample_from_dist(const sparse_dist& d, uint64_t& rng) {
    const double u = rng_u01(rng);
    double cum = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        cum += d.probs[i];
        if (u <= cum) return d.ids[i];
    }
    return d.ids.back();
}

int sample_residual(const sparse_dist& p, const sparse_dist& q, uint64_t& rng) {
    std::vector<int> ids;
    std::vector<float> res;
    ids.reserve(p.ids.size());
    res.reserve(p.ids.size());
    float sum = 0.0f;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        const float r = std::max(0.0f, p.probs[i] - q.prob_of(p.ids[i]));
        if (r > 0.0f) { ids.push_back(p.ids[i]); res.push_back(r); sum += r; }
    }
    if (sum <= 1e-12f || ids.empty()) return sample_from_dist(p, rng);
    const double u = rng_u01(rng) * sum;
    double cum = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        cum += res[i];
        if (u <= cum) return ids[i];
    }
    return ids.back();
}

}  // namespace

struct mtp_engine::Impl {
    bool loaded = false;
    q4nx_file file;

    const u16* enorm = nullptr;
    const u16* hnorm = nullptr;
    const u16* eh_proj = nullptr;  // [D, 2*D]
    mtp_hc_weights hc_attn, hc_ffn, hc_head;

    const u8* q_proj = nullptr;    // Q4_K [2*QD, D]
    const u8* k_proj = nullptr;    // Q4_K [KVD, D]
    const u8* v_proj = nullptr;    // Q4_K [KVD, D]
    const u8* o_proj = nullptr;    // Q4_K [D, QD]
    const u16* q_norm = nullptr;   // [DH]
    const u16* k_norm = nullptr;   // [DH]

    const u16* router = nullptr;     // [D, NE]
    const u16* shexp_gate = nullptr; // [D]
    const u8* sh_gate = nullptr;     // Q4_K [SFF, D]
    const u8* sh_up = nullptr;       // Q4_K [SFF, D]
    const u8* sh_down = nullptr;     // Q4_K [D, SFF]
    vnni::LayerHostMoe routed_exps;  // Q3_A64 host-VNNI experts (~336 MiB swappable host RAM or zero-copy mmap!)

    // Optional multilingual top-64K Q4_K draft LM head (~74 MiB mmap'd -> ~2.5 ms/draft!)
    const u8* draft_lm_head = nullptr;
    const int32_t* draft_vocab_ids = nullptr;
    int draft_vocab_size = 0;

    // Host BF16 KV cache (O(1) rollback via kv_len)
    int max_len = 4096;
    std::vector<u16> k_cache, v_cache;
    int kv_len = 0;
    int pos_base = 1;

    // Pending (token_id, h_trunk) history for lazy prime
    std::vector<int> pending_ids;
    std::vector<float> pending_h;
    std::vector<float> last_h;

    // Speculation hooks & telemetry
    std::vector<int> stop_tokens;
    mtp_chooser_t chooser;
    mtp_sampling_params sampling;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    uint64_t n_cycles = 0, n_drafted = 0, n_accepted = 0, n_committed = 0;
    uint64_t last_prime_us = 0;
    double draft_ms = 0.0, verify_ms = 0.0;

    // Reusable step snapshots for O(1) rollback in batch-K verify
    std::vector<snapshot> step_snaps;

    bool is_stop(int tok) const {
        for (int s : stop_tokens) if (s == tok) return true;
        return tok == EOS_ID;
    }

    void run_mtp_batch(const model& m, const int* toks, const float* h_prev, int T, int kv_pos0, int rope_pos0,
                       float* h_out, float* embd_out) {
        std::vector<float> tok_emb((size_t)T * D), e_n((size_t)T * D), h_n((size_t)T * HCD);
        std::vector<float> eh_in((size_t)T * HC * 2 * D), res_hc((size_t)T * HCD);
        for (int t = 0; t < T; ++t) {
            m.embed_token(toks[t], tok_emb.data() + (size_t)t * D);
            rms_norm_bf16w(e_n.data() + (size_t)t * D, tok_emb.data() + (size_t)t * D, enorm, D);
            for (int s = 0; s < HC; ++s) {
                rms_norm_bf16w(h_n.data() + (size_t)t * HCD + s * D, h_prev + (size_t)t * HCD + s * D, hnorm + s * D, D);
                float* dst = eh_in.data() + ((size_t)t * HC + s) * (2 * D);
                std::memcpy(dst, e_n.data() + (size_t)t * D, D * sizeof(float));
                std::memcpy(dst + D, h_n.data() + (size_t)t * HCD + s * D, D * sizeof(float));
            }
        }
        linear_bf16_f32(res_hc.data(), eh_in.data(), eh_proj, T * HC, D, 2 * D);

        // 1. Attention block
        std::vector<float> mixed((size_t)T * D), inj((size_t)T * HC), block_out((size_t)T * D);
        run_mtp_hc_mix(hc_attn, res_hc.data(), T, mixed.data(), inj.data());

        std::vector<float> qg((size_t)T * 2 * QD), kb((size_t)T * KVD), vb((size_t)T * KVD), attn_out((size_t)T * QD, 0.0f);
        linear_q4k_f32(qg.data(), mixed.data(), q_proj, T, 2 * QD, D);
        linear_q4k_f32(kb.data(), mixed.data(), k_proj, T, KVD, D);
        linear_q4k_f32(vb.data(), mixed.data(), v_proj, T, KVD, D);

        const float inv_sqrt_dh = 1.0f / std::sqrt((float)DH);
        const int gqa = NH / NKV;
        for (int t = 0; t < T; ++t) {
            const int kvp = kv_pos0 + t;
            const int rp = rope_pos0 + t;
            if (kvp >= max_len) throw std::runtime_error("qwen4_mtp: KV cache overflow");
            float* qt = qg.data() + (size_t)t * 2 * QD;
            float* gt = qt + QD;
            float* kt = kb.data() + (size_t)t * KVD;
            const float* vt = vb.data() + (size_t)t * KVD;
            for (int h = 0; h < NH; ++h) {
                rms_norm_bf16w(qt + h * DH, qt + h * DH, q_norm, DH);
                rope_neox_text(qt + h * DH, rp);
            }
            for (int h = 0; h < NKV; ++h) {
                rms_norm_bf16w(kt + h * DH, kt + h * DH, k_norm, DH);
                rope_neox_text(kt + h * DH, rp);
            }
            u16* kc_dst = k_cache.data() + (size_t)kvp * KVD;
            u16* vc_dst = v_cache.data() + (size_t)kvp * KVD;
            for (int i = 0; i < KVD; ++i) { kc_dst[i] = f2bf(kt[i]); vc_dst[i] = f2bf(vt[i]); }

            const int len = kvp + 1;
            float* ao = attn_out.data() + (size_t)t * QD;
            #pragma omp parallel for schedule(static) num_threads(vnni::host_moe_threads())
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / gqa;
                const float* qh = qt + h * DH;
                const float* gh = gt + h * DH;
                float* oh = ao + h * DH;
                std::vector<float> scores(len);
                float mx = -1e30f;
                for (int j = 0; j < len; ++j) {
                    const float sc = dot_bf16_f32(k_cache.data() + (size_t)j * KVD + kvh * DH, qh, DH) * inv_sqrt_dh;
                    scores[j] = sc;
                    if (sc > mx) mx = sc;
                }
                float sum = 0.0f;
                for (int j = 0; j < len; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                const float inv_s = 1.0f / sum;
                std::fill(oh, oh + DH, 0.0f);
                for (int j = 0; j < len; ++j) {
                    const float w = scores[j] * inv_s;
                    const u16* vj = v_cache.data() + (size_t)j * KVD + kvh * DH;
                    const __m512 wv = _mm512_set1_ps(w);
                    for (int d = 0; d < DH; d += 16)
                        _mm512_storeu_ps(oh + d, _mm512_fmadd_ps(wv, load_bf16x16(vj + d), _mm512_loadu_ps(oh + d)));
                }
                for (int d = 0; d < DH; ++d) oh[d] *= sigmoid_f(gh[d]);
            }
        }
        linear_q4k_f32(block_out.data(), attn_out.data(), o_proj, T, D, QD);
        run_mtp_hc_combine(res_hc.data(), block_out.data(), inj.data(), T);

        // 2. MoE block (Q4_K shared expert + Q3_A64 AVX512-VNNI routed experts!)
        run_mtp_hc_mix(hc_ffn, res_hc.data(), T, mixed.data(), inj.data());

        std::vector<int> top_ids((size_t)T * TOPK);
        std::vector<float> top_w((size_t)T * TOPK);
        for (int t = 0; t < T; ++t) {
            const float* xt = mixed.data() + (size_t)t * D;
            __m512 acc[NE / 16];
            for (int e = 0; e < NE / 16; ++e) acc[e] = _mm512_setzero_ps();
            for (int d = 0; d < D; ++d) {
                const __m512 xv = _mm512_set1_ps(xt[d]);
                const u16* r = router + (size_t)d * NE;
                for (int e = 0; e < NE / 16; ++e) acc[e] = _mm512_fmadd_ps(xv, load_bf16x16(r + e * 16), acc[e]);
            }
            float lg[NE], p[NE];
            for (int e = 0; e < NE / 16; ++e) _mm512_storeu_ps(lg + e * 16, acc[e]);
            float mx = lg[0];
            for (int e = 1; e < NE; ++e) mx = std::max(mx, lg[e]);
            for (int e = 0; e < NE; ++e) p[e] = std::exp(lg[e] - mx);
            int idx[NE];
            std::iota(idx, idx + NE, 0);
            std::partial_sort(idx, idx + TOPK, idx + NE, [&](int a, int b) { return p[a] != p[b] ? p[a] > p[b] : a < b; });
            float ws = 0.0f;
            for (int k = 0; k < TOPK; ++k) ws += p[idx[k]];
            for (int k = 0; k < TOPK; ++k) { top_ids[(size_t)t * TOPK + k] = idx[k]; top_w[(size_t)t * TOPK + k] = p[idx[k]] / ws; }
        }

        std::vector<float> sg((size_t)T * SFF), su((size_t)T * SFF), sd((size_t)T * D);
        linear_q4k_f32(sg.data(), mixed.data(), sh_gate, T, SFF, D);
        linear_q4k_f32(su.data(), mixed.data(), sh_up, T, SFF, D);
        for (size_t i = 0; i < sg.size(); ++i) sg[i] = silu_f(sg[i]) * su[i];
        linear_q4k_f32(sd.data(), sg.data(), sh_down, T, D, SFF);

        vnni::eval_host_moe_batch(block_out.data(), mixed.data(), top_ids.data(), top_w.data(), routed_exps, T, D, FF, NE, TOPK);
        for (int t = 0; t < T; ++t) {
            const float scale = sigmoid_f(dot_bf16_f32(shexp_gate, mixed.data() + (size_t)t * D, D));
            float* bo = block_out.data() + (size_t)t * D;
            const float* st = sd.data() + (size_t)t * D;
            for (int d = 0; d < D; ++d) bo[d] += scale * st[d];
        }
        run_mtp_hc_combine(res_hc.data(), block_out.data(), inj.data(), T);

        if (h_out) std::memcpy(h_out, res_hc.data(), (size_t)T * HCD * sizeof(float));
        if (embd_out) run_mtp_hc_mix(hc_head, res_hc.data(), T, embd_out, nullptr);
    }

    void prime(const model& m) {
        if (pending_ids.size() < 2) return;
        const int n_pairs = (int)pending_ids.size() - 1;
        constexpr int CHUNK = 8;
        for (int off = 0; off < n_pairs; off += CHUNK) {
            const int B = std::min(CHUNK, n_pairs - off);
            run_mtp_batch(m, pending_ids.data() + off + 1, pending_h.data() + (size_t)off * HCD,
                          B, kv_len, pos_base + kv_len, nullptr, nullptr);
            kv_len += B;
        }
        // Keep last element so next commit pairs seamlessly
        const int last_id = pending_ids.back();
        std::vector<float> lh(pending_h.end() - HCD, pending_h.end());
        pending_ids = {last_id};
        pending_h = std::move(lh);
    }

    void eval_draft_logits(const model& m, const float* embd, std::vector<float>& logits, const int32_t*& vmap, int& vlen) {
        static const bool force_full = [] {
            const char* e = std::getenv("FLM_QWEN4_MTP_DRAFT_VOCAB");
            return e && (std::string(e) == "full" || std::string(e) == "FULL");
        }();
        if (!force_full && draft_lm_head && draft_vocab_ids && draft_vocab_size > 0) {
            logits.resize(draft_vocab_size);
            linear_q4k_f32(logits.data(), embd, draft_lm_head, 1, draft_vocab_size, D);
            vmap = draft_vocab_ids;
            vlen = draft_vocab_size;
        } else {
            logits.resize(VOCAB);
            m.lm_head(embd, 1, logits.data());
            vmap = nullptr;
            vlen = VOCAB;
        }
    }
};

mtp_engine::mtp_engine() : p_(std::make_unique<Impl>()) {}
mtp_engine::~mtp_engine() = default;

bool mtp_engine::load(const std::string& model_dir, int max_len) {
    Impl& P = *p_;
    P.loaded = false;
    const std::string path = (std::filesystem::path(model_dir) / "mtp.q4nx").string();
    if (!std::filesystem::exists(path)) return false;
    try {
        P.file.open(path);
        const auto& f = P.file;
        P.enorm = f.bf16("model.mtp.enorm.weight", {D});
        P.hnorm = f.bf16("model.mtp.hnorm.weight", {HCD});
        P.eh_proj = f.bf16("model.mtp.eh_proj.weight", {D, 2 * D});

        auto load_hc = [&](const std::string& pref, bool has_inj) -> mtp_hc_weights {
            mtp_hc_weights hc;
            hc.norm = f.bf16(pref + ".hc_norm.weight", {HCD});
            hc.down = f.bf16(pref + ".input_mix_weight_down.weight", {HC_RANK, HCD});
            hc.up = f.bf16(pref + ".input_mix_weight_up.weight", {HCD, HC_RANK});
            if (has_inj) hc.inject = f.bf16(pref + ".block_inject_weight.weight", {HC, HCD});
            return hc;
        };
        P.hc_attn = load_hc("model.mtp.layer.attn_hyper_connection", true);
        P.hc_ffn = load_hc("model.mtp.layer.mlp_hyper_connection", true);
        P.hc_head = load_hc("model.mtp.hc_head", false);

        auto load_q4k_raw = [&](const std::string& name, int rows, int cols) -> const u8* {
            return f.raw_u8(name, (size_t)(rows / QROWS) * (cols / QCOLS) * Q4K_BYTES);
        };
        P.q_proj = load_q4k_raw("model.mtp.layer.self_attn.q_proj.weight", 2 * QD, D);
        P.k_proj = load_q4k_raw("model.mtp.layer.self_attn.k_proj.weight", KVD, D);
        P.v_proj = load_q4k_raw("model.mtp.layer.self_attn.v_proj.weight", KVD, D);
        P.o_proj = load_q4k_raw("model.mtp.layer.self_attn.o_proj.weight", D, QD);
        P.q_norm = f.bf16("model.mtp.layer.self_attn.q_norm.weight", {DH});
        P.k_norm = f.bf16("model.mtp.layer.self_attn.k_norm.weight", {DH});

        P.router = f.bf16("model.mtp.layer.moe_router.weight", {D, NE});
        P.shexp_gate = f.bf16("model.mtp.layer.shared_expert_gate.weight", {D});
        P.sh_gate = load_q4k_raw("model.mtp.layer.mlp.share_gate_exps_proj.weight", SFF, D);
        P.sh_up = load_q4k_raw("model.mtp.layer.mlp.share_up_exps_proj.weight", SFF, D);
        P.sh_down = load_q4k_raw("model.mtp.layer.mlp.share_down_exps_proj.weight", D, SFF);

        // Routed experts: zero-copy mmap if `.q3_a64`, else convert once from Q4_K -> Q3_A64 (~336 MiB host RAM)
        auto& hm = P.routed_exps;
        hm.up_is_q2 = false; hm.down_is_q2 = false;
        hm.up_stride_per_exp = (size_t)FF * (D / 64);
        hm.dn_stride_per_exp = (size_t)D * (FF / 64);
        const size_t ug_q3_bytes = (size_t)NE * hm.up_stride_per_exp * sizeof(vnni::Q3A64Group);
        const size_t dn_q3_bytes = (size_t)NE * hm.dn_stride_per_exp * sizeof(vnni::Q3A64Group);
        if (f.has("model.mtp.layer.mlp.up_exps_proj.q3_a64")) {
            hm.up_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8("model.mtp.layer.mlp.up_exps_proj.q3_a64", ug_q3_bytes));
            hm.gate_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8("model.mtp.layer.mlp.gate_exps_proj.q3_a64", ug_q3_bytes));
            hm.down_q3 = reinterpret_cast<const vnni::Q3A64Group*>(f.raw_u8("model.mtp.layer.mlp.down_exps_proj.q3_a64", dn_q3_bytes));
        } else {
            const u8* w_up = load_q4k_raw("model.mtp.layer.mlp.up_exps_proj.weight", NE * FF, D);
            const u8* w_gt = load_q4k_raw("model.mtp.layer.mlp.gate_exps_proj.weight", NE * FF, D);
            const u8* w_dn = load_q4k_raw("model.mtp.layer.mlp.down_exps_proj.weight", NE * D, FF);
            const size_t ug_exp_bytes = (size_t)(FF / QROWS) * (D / QCOLS) * Q4K_BYTES;
            const size_t dn_exp_bytes = (size_t)(D / QROWS) * (FF / QCOLS) * Q4K_BYTES;
            hm.owned_up_q3.resize((size_t)NE * hm.up_stride_per_exp);
            hm.owned_gate_q3.resize((size_t)NE * hm.up_stride_per_exp);
            hm.owned_down_q3.resize((size_t)NE * hm.dn_stride_per_exp);
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < NE; ++e) {
                vnni::convert_flm_q4k_to_q3_a64(hm.owned_up_q3.data() + (size_t)e * hm.up_stride_per_exp, w_up + (size_t)e * ug_exp_bytes, FF, D);
                vnni::convert_flm_q4k_to_q3_a64(hm.owned_gate_q3.data() + (size_t)e * hm.up_stride_per_exp, w_gt + (size_t)e * ug_exp_bytes, FF, D);
                vnni::convert_flm_q4k_to_q3_a64(hm.owned_down_q3.data() + (size_t)e * hm.dn_stride_per_exp, w_dn + (size_t)e * dn_exp_bytes, D, FF);
            }
            hm.bind_owned();
        }

        if (f.has("model.mtp.draft_lm_head.weight") && f.has("model.mtp.draft_vocab_ids")) {
            const int dv = (int)f.meta_int("draft_vocab_size");
            if (dv > 0 && dv % 32 == 0) {
                P.draft_lm_head = load_q4k_raw("model.mtp.draft_lm_head.weight", dv, D);
                P.draft_vocab_ids = reinterpret_cast<const int32_t*>(f.raw_u8("model.mtp.draft_vocab_ids", (size_t)dv * sizeof(int32_t)));
                P.draft_vocab_size = dv;
            }
        }

        P.max_len = std::max(max_len, 64);
        P.k_cache.assign((size_t)P.max_len * KVD, 0);
        P.v_cache.assign((size_t)P.max_len * KVD, 0);
        P.loaded = true;
        std::fprintf(stderr, "qwen4_moe: loaded MTP blk.40 (%s, draft_vocab=%d)\n",
                     path.c_str(), P.draft_vocab_size ? P.draft_vocab_size : VOCAB);
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "qwen4_moe: failed to load %s (%s); speculation disabled\n", path.c_str(), e.what());
        P.loaded = false;
        return false;
    }
}

bool mtp_engine::is_loaded() const { return p_->loaded; }

void mtp_engine::reset() {
    Impl& P = *p_;
    P.kv_len = 0;
    P.pos_base = 1;
    P.last_prime_us = 0;
    P.pending_ids.clear();
    P.pending_h.clear();
    P.last_h.clear();
}

void mtp_engine::reset_stats() {
    Impl& P = *p_;
    P.n_cycles = P.n_drafted = P.n_accepted = P.n_committed = 0;
    P.last_prime_us = 0;
    P.draft_ms = P.verify_ms = 0.0;
}

void mtp_engine::record_trunk(const int* ids, const float* res_hc, int T) {
    Impl& P = *p_;
    if (!P.loaded || T <= 0 || !ids || !res_hc) return;
    constexpr int MAX_HIST = 128;
    const int start = (T > MAX_HIST) ? (T - MAX_HIST) : 0;
    if (start > 0) { P.pending_ids.clear(); P.pending_h.clear(); P.pos_base += start; }
    for (int t = start; t < T; ++t) {
        P.pending_ids.push_back(ids[t]);
        const float* src = res_hc + (size_t)t * HCD;
        P.pending_h.insert(P.pending_h.end(), src, src + HCD);
    }
    while ((int)P.pending_ids.size() > MAX_HIST) {
        P.pending_ids.erase(P.pending_ids.begin());
        P.pending_h.erase(P.pending_h.begin(), P.pending_h.begin() + HCD);
        P.pos_base += 1;
    }
    P.last_h.assign(res_hc + (size_t)(T - 1) * HCD, res_hc + (size_t)T * HCD);
}

void mtp_engine::set_stop_tokens(const std::vector<int>& stops) { p_->stop_tokens = stops; }
void mtp_engine::set_chooser(mtp_chooser_t fn) { p_->chooser = std::move(fn); }
void mtp_engine::set_sampling(const mtp_sampling_params& params) {
    p_->sampling = params;
    if (params.seed != 0) p_->rng = params.seed;
}

int mtp_engine::speculate(model& m, int seed_token, int max_draft, std::vector<int>& out_tokens, float* out_logits) {
    Impl& P = *p_;
    P.last_prime_us = 0;
    if (!P.loaded || P.last_h.size() != HCD || max_draft < 1 || P.kv_len + 2 >= P.max_len || m.position() + 2 > m.max_length()) {
        return 0;
    }

    // Prime MTP KV cache lazily on first speculate cycle after prefill
    if (P.pending_ids.size() >= 2) {
        const auto tp0 = clk::now();
        P.prime(m);
        P.last_prime_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tp0).count();
        if (P.kv_len + 2 >= P.max_len) return 0;
    }

    const bool stochastic = !P.chooser && P.sampling.temperature >= 1e-6f && P.sampling.top_k != 1;
    int fixed_k = 0;
    if (const char* env_k = std::getenv("FLM_QWEN4_MTP_DRAFT_K")) fixed_k = std::atoi(env_k);
    const bool adaptive = (fixed_k <= 0) && !(std::getenv("FLM_QWEN4_MTP_ADAPTIVE") && std::strcmp(std::getenv("FLM_QWEN4_MTP_ADAPTIVE"), "0") == 0);
    const int room_m = std::max(0, m.max_length() - m.position() - 1);
    const int room_k = std::max(0, P.max_len - P.kv_len - 1);
    const int k_limit = std::min({std::max(1, max_draft), fixed_k > 0 ? fixed_k : 4, room_m, room_k});
    if (k_limit < 1) return 0;

    // 1. Draft up to `k_limit` tokens using blk.40 + top-64K draft LM head!
    const auto td0 = clk::now();
    const int kv0 = P.kv_len;
    std::vector<int> drafts;
    std::vector<sparse_dist> draft_dists;
    std::vector<float> h_cur = P.last_h, h_next(HCD), embd(D), d_logits;
    int cur_tok = seed_token;
    float first_conf = 0.0f;

    for (int step = 0; step < k_limit; ++step) {
        if (P.kv_len >= P.max_len - 1) break;
        P.run_mtp_batch(m, &cur_tok, h_cur.data(), 1, P.kv_len, P.pos_base + P.kv_len, h_next.data(), embd.data());
        P.kv_len += 1;

        const int32_t* vmap = nullptr;
        int vlen = 0;
        P.eval_draft_logits(m, embd.data(), d_logits, vmap, vlen);

        int d_tok = 0;
        float conf = 0.0f;
        if (stochastic) {
            sparse_dist qd = build_sparse_dist(d_logits.data(), vlen, vmap, P.sampling);
            d_tok = sample_from_dist(qd, P.rng);
            conf = qd.prob_of(d_tok);
            draft_dists.push_back(std::move(qd));
        } else {
            int b1 = 0, b2 = 1;
            if (d_logits[b2] > d_logits[b1]) std::swap(b1, b2);
            for (int i = 2; i < vlen; ++i) {
                if (d_logits[i] > d_logits[b1]) { b2 = b1; b1 = i; }
                else if (d_logits[i] > d_logits[b2]) { b2 = i; }
            }
            d_tok = vmap ? vmap[b1] : b1;
            conf = d_logits[b1] - d_logits[b2];
        }
        drafts.push_back(d_tok);
        if (step == 0) first_conf = conf;
        h_cur.swap(h_next);
        cur_tok = d_tok;

        if (P.is_stop(d_tok)) break;
        if (adaptive) {
            if (step == 0 && (stochastic ? (conf < 0.55f) : (conf < 1.2f))) break;
            if (step == 1 && (stochastic ? (first_conf < 0.85f || conf < 0.85f) : (first_conf < 3.0f || conf < 3.0f))) break;
        }
    }
    P.draft_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
    // Rewind MTP speculative KV entries past step 0 (step 0 paired real seed_token with real last_h!)
    const int n_draft = (int)drafts.size();
    P.kv_len = kv0 + 1;

    // 2. Verify batch `[seed_token, drafts[0..n_draft-1]]` in ONE pass on official `prefill_overlay.xclbin` + `decode.xclbin`!
    const auto tv0 = clk::now();
    const int K = 1 + n_draft;
    std::vector<int> batch(K);
    batch[0] = seed_token;
    for (int i = 0; i < n_draft; ++i) batch[i + 1] = drafts[i];

    if ((int)P.step_snaps.size() < K - 1) P.step_snaps.resize(K - 1);
    const int P0 = m.position();
    std::vector<float> heads((size_t)K * D), res_hc((size_t)K * HCD), logits((size_t)K * VOCAB);
    m.forward(batch.data(), K, heads.data(), {}, res_hc.data(), K > 1 ? P.step_snaps.data() : nullptr);
    m.lm_head(heads.data(), K, logits.data());
    P.verify_ms += std::chrono::duration<double, std::milli>(clk::now() - tv0).count();

    // 3. Evaluate acceptance (exact Leviathan et al. rejection sampling for temp>0, chooser for grammar, argmax for greedy)
    int accepted = 0;
    int bonus_tok = -1;
    std::vector<int> committed;
    committed.reserve(K);

    for (int i = 0; i < n_draft; ++i) {
        const float* row = logits.data() + (size_t)i * VOCAB;
        const int d_tok = drafts[i];
        if (P.chooser) {
            const int chosen = P.chooser(i, row, VOCAB);
            committed.push_back(chosen);
            if (chosen == d_tok && !P.is_stop(chosen)) { accepted++; }
            else { bonus_tok = chosen; break; }
        } else if (stochastic) {
            const sparse_dist pd = build_sparse_dist(row, VOCAB, nullptr, P.sampling);
            const float p_d = pd.prob_of(d_tok);
            const float q_d = draft_dists[i].prob_of(d_tok);
            const float alpha = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
            if (rng_u01(P.rng) < alpha) {
                committed.push_back(d_tok);
                if (P.is_stop(d_tok)) { bonus_tok = d_tok; break; }
                accepted++;
            } else {
                bonus_tok = sample_residual(pd, draft_dists[i], P.rng);
                committed.push_back(bonus_tok);
                break;
            }
        } else {
            int best = 0;
            for (int v = 1; v < VOCAB; ++v) if (row[v] > row[best]) best = v;
            committed.push_back(best);
            if (best == d_tok && !P.is_stop(best)) { accepted++; }
            else { bonus_tok = best; break; }
        }
    }

    // All drafts accepted (and no stop token): sample bonus token from row `n_draft`!
    if (accepted == n_draft && (committed.empty() || !P.is_stop(committed.back()))) {
        const float* last_row = logits.data() + (size_t)n_draft * VOCAB;
        int btok = 0;
        if (P.chooser) btok = P.chooser(n_draft, last_row, VOCAB);
        else if (stochastic) btok = sample_from_dist(build_sparse_dist(last_row, VOCAB, nullptr, P.sampling), P.rng);
        else { for (int v = 1; v < VOCAB; ++v) if (last_row[v] > last_row[btok]) btok = v; }
        committed.push_back(btok);
    }

    // 4. O(1) rollback of rejected suffix `[accepted + 1 .. K - 1]`!
    const int n_keep = accepted + 1;  // batch[0..accepted] stay committed in `m`
    if (n_keep < K) {
        m.rewind_speculate(P0 + n_keep, P.step_snaps[n_keep - 1]);
    }

    // Keep MTP KV cache aligned with accepted trunk pairs (batch[1..accepted] paired with res_hc[0..accepted-1])
    if (accepted > 0) {
        P.run_mtp_batch(m, batch.data() + 1, res_hc.data(), accepted, P.kv_len, P.pos_base + P.kv_len, nullptr, nullptr);
        P.kv_len += accepted;
    }
    P.last_h.assign(res_hc.data() + (size_t)accepted * HCD, res_hc.data() + (size_t)(accepted + 1) * HCD);

    const int n_out = (int)committed.size();
    for (int t : committed) out_tokens.push_back(t);
    if (out_logits) {
        const int last_row_idx = std::min(n_out - 1, K - 1);
        std::memcpy(out_logits, logits.data() + (size_t)last_row_idx * VOCAB, VOCAB * sizeof(float));
    }

    P.n_cycles++;
    P.n_drafted += (uint64_t)n_draft;
    P.n_accepted += (uint64_t)accepted;
    P.n_committed += (uint64_t)n_out;
    return n_out;
}

uint64_t mtp_engine::last_prime_us() const { return p_->last_prime_us; }
uint64_t mtp_engine::cycles() const { return p_->n_cycles; }

std::string mtp_engine::stats() const {
    const Impl& P = *p_;
    std::ostringstream oss;
    const double avg_tok = P.n_cycles ? (double)P.n_committed / (double)P.n_cycles : 0.0;
    const double hit = P.n_drafted ? 100.0 * (double)P.n_accepted / (double)P.n_drafted : 0.0;
    const double ad = P.n_cycles ? P.draft_ms / (double)P.n_cycles : 0.0;
    const double av = P.n_cycles ? P.verify_ms / (double)P.n_cycles : 0.0;
    oss << "MTP speculation: " << P.n_cycles << " cycles, " << P.n_accepted << "/" << P.n_drafted
        << " drafts accepted (" << std::fixed << std::setprecision(1) << hit << "%), "
        << std::setprecision(2) << avg_tok << " tok/cycle, avg draft="
        << std::setprecision(1) << ad << "ms verify=" << av << "ms";
    return oss.str();
}

}  // namespace q4m
