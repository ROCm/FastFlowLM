// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_decoder.cpp
/// \brief Host decoder of Cohere Transcribe 2 Nano (see the header).
#include "cohere_asr_decoder.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "../audio/cohere_asr_common.hpp"

namespace simd = cohere_asr_simd;
using namespace cohere_asr_cpu;

namespace {
using clk = std::chrono::steady_clock;
double since(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

/// one head's attention of one query over m keys / values (rows of stride rs, bf16 values), the reference's CPU numerics:
/// fp32 scores times scale, e = exp(s - max), rbf(e) times v summed in fp32, times 1 / sum(e), rbf. hd a multiple of 16.
void attend(const float* q, const float* k, const float* v, size_t rs, int m, int hd, float scale, float* o, std::vector<float>& s) {
    s.resize(m);
    float mx = -INFINITY;
    for (int j = 0; j < m; j++) {
        const float* kj = k + (size_t)j * rs;
        __m512 acc = _mm512_setzero_ps();
        for (int d = 0; d < hd; d += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(kj + d), acc);
        s[j] = _mm512_reduce_add_ps(acc) * scale;
        mx = std::max(mx, s[j]);
    }
    float sum = 0.f;
    for (int j = 0; j < m; j++) {
        const float e = std::exp(s[j] - mx);
        sum += e;
        s[j] = rbf(e);
    }
    const float r = 1.0f / sum;
    for (int d = 0; d < hd; d += 16) {
        __m512 acc = _mm512_setzero_ps();
        for (int j = 0; j < m; j++) acc = _mm512_fmadd_ps(_mm512_set1_ps(s[j]), _mm512_loadu_ps(v + (size_t)j * rs + d), acc);
        _mm512_storeu_ps(o + d, simd::round_bf16(_mm512_mul_ps(acc, _mm512_set1_ps(r))));
    }
}
inline __m512 load_bf16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/// attend() over keys / values stored as bf16 bits, rows of hd contiguous (one head's cross-attention cache): the same
/// operations in the same order, so the same results; hd = 128
void attend_bf16(const float* q, const uint16_t* k, const uint16_t* v, int m, float scale, float* o, std::vector<float>& s) {
    constexpr int hd = 128;
    s.resize(m);
    __m512 qv[8];
    for (int c = 0; c < 8; c++) qv[c] = _mm512_loadu_ps(q + 16 * c);
    float mx = -INFINITY;
    int j = 0;
    for (; j + 4 <= m; j += 4) {   // four keys' chains interleaved (each key's sum in the same order as below)
        const uint16_t* kj = k + (size_t)j * hd;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int c = 0; c < 8; c++) {
            a0 = _mm512_fmadd_ps(qv[c], load_bf16(kj + 16 * c), a0);
            a1 = _mm512_fmadd_ps(qv[c], load_bf16(kj + hd + 16 * c), a1);
            a2 = _mm512_fmadd_ps(qv[c], load_bf16(kj + 2 * hd + 16 * c), a2);
            a3 = _mm512_fmadd_ps(qv[c], load_bf16(kj + 3 * hd + 16 * c), a3);
        }
        s[j] = _mm512_reduce_add_ps(a0) * scale;
        s[j + 1] = _mm512_reduce_add_ps(a1) * scale;
        s[j + 2] = _mm512_reduce_add_ps(a2) * scale;
        s[j + 3] = _mm512_reduce_add_ps(a3) * scale;
        mx = std::max(mx, std::max(std::max(s[j], s[j + 1]), std::max(s[j + 2], s[j + 3])));
    }
    for (; j < m; j++) {
        const uint16_t* kj = k + (size_t)j * hd;
        __m512 acc = _mm512_setzero_ps();
        for (int c = 0; c < 8; c++) acc = _mm512_fmadd_ps(qv[c], load_bf16(kj + 16 * c), acc);
        s[j] = _mm512_reduce_add_ps(acc) * scale;
        mx = std::max(mx, s[j]);
    }
    float sum = 0.f;
    for (j = 0; j < m; j++) {
        const float e = std::exp(s[j] - mx);
        sum += e;
        s[j] = rbf(e);
    }
    __m512 acc[8];
    for (int c = 0; c < 8; c++) acc[c] = _mm512_setzero_ps();
    for (j = 0; j < m; j++) {
        const __m512 sj = _mm512_set1_ps(s[j]);
        const uint16_t* vj = v + (size_t)j * hd;
        for (int c = 0; c < 8; c++) acc[c] = _mm512_fmadd_ps(sj, load_bf16(vj + 16 * c), acc[c]);
    }
    const __m512 r = _mm512_set1_ps(1.0f / sum);
    for (int c = 0; c < 8; c++) _mm512_storeu_ps(o + 16 * c, simd::round_bf16(_mm512_mul_ps(acc[c], r)));
}

/// RoPE of one head of 128 (rotate_half): rbf(rbf(v cos) + rbf(rot(v) sin)), as the scalar loop of step()
inline void rope128(float* v, const float* cs, const float* sn) {
    __m512 a[8];
    for (int c = 0; c < 8; c++) a[c] = _mm512_loadu_ps(v + 16 * c);
    for (int c = 0; c < 8; c++) {
        const __m512 rot = c < 4 ? _mm512_xor_ps(a[c + 4], _mm512_set1_ps(-0.f)) : a[c - 4];   // -x, as the scalar negation
        const __m512 x = simd::round_bf16(_mm512_mul_ps(a[c], _mm512_loadu_ps(cs + 16 * c)));
        const __m512 y = simd::round_bf16(_mm512_mul_ps(rot, _mm512_loadu_ps(sn + 16 * c)));
        _mm512_storeu_ps(v + 16 * c, simd::round_bf16(_mm512_add_ps(x, y)));
    }
}

/// 16 floats holding bf16 values -> their bits
inline void store_bf16(uint16_t* d, const float* x) {
    _mm256_storeu_si256((__m256i*)d, _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(_mm512_loadu_ps(x)), 16)));
}
}  // namespace

struct cohere_asr_decoder::Impl {
    struct layer_w {
        std::vector<float> self_norm, cross_norm, ffn_norm, sq_norm, sk_norm, cq_norm, ck_norm;
        packed_w qkv, o, cq, co, gu, down;   // per-token products
        packed_w ck, cv;                     // per-chunk products
    };
    std::vector<layer_w> layers;
    std::vector<uint16_t> embed;   // [vocab][d] bf16 bits
    packed_w lm_head;
    packed_w bridge;
    std::vector<float> final_norm;
    std::vector<float> rope_cos, rope_sin;   // [max_positions][head_dim] bf16 values

    // per chunk
    int n = 0;
    std::vector<uint16_t> ck, cv;              // cross keys (normed) / values, bf16 bits [layer][head][n][head_dim]
    std::vector<float> kc, vc;                 // self cache [layer][max_positions][kv_heads * head_dim]
    int pos = 0;
    std::vector<float> x, h, qkv, att, t, gu, g, logits, s;
    double t_audio = 0, t_steps = 0;

    static void mm(const packed_w& W, const float* A, int M, float* C) { gemm_bias(A, M, W.K, W, nullptr, W.N, C, false); }

    /// a chunk's cross-attention keys (normed) and values, bf16 bits [layer][head][n][head_dim]
    void cross(const cohere_asr_decoder_config& c, const float* enc, int n, std::vector<uint16_t>& ck_out, std::vector<uint16_t>& cv_out) const;

    /// greedy_batch()'s rows
    struct row {
        int id = -1, n = 0, pos = 0, cap = 0;
        size_t next = 0;   // index in ids of the token to feed
        std::vector<int> ids;
        std::vector<uint16_t> ck, cv;   // cross keys / values [layer][head][n][head_dim]
        std::vector<uint16_t> kc, vc;   // self keys / values [layer][kv_head][cap][head_dim]
    };
    std::vector<std::unique_ptr<row>> pool;
    std::vector<float> bx, bh, bqkv, batt, bt, bgu, bg, blogits;   // [rows][...]
    double p_mm = 0, p_self = 0, p_cross = 0;                       // greedy_batch()'s steps: products, attention (COHERE_ASR_DEC_PROF)
    void step_rows(const cohere_asr_decoder_config& c, const std::vector<row*>& R);
};

void cohere_asr_decoder::Impl::cross(const cohere_asr_decoder_config& c, const float* enc, int n, std::vector<uint16_t>& ck_out,
                                     std::vector<uint16_t>& cv_out) const {
    const int D = c.d_model, hd = c.head_dim, H = c.heads;
    std::vector<float> br((size_t)n * D), k((size_t)n * D), v((size_t)n * D);
    mm(bridge, enc, n, br.data());
    ck_out.resize((size_t)c.layers * n * D);
    cv_out.resize((size_t)c.layers * n * D);
    for (int l = 0; l < c.layers; l++) {
        const layer_w& L = layers[l];
        mm(L.ck, br.data(), n, k.data());
        mm(L.cv, br.data(), n, v.data());
        uint16_t* kb = ck_out.data() + (size_t)l * n * D;
        uint16_t* vb = cv_out.data() + (size_t)l * n * D;
#pragma omp parallel for num_threads(threads())
        for (int r = 0; r < n; r++)
            for (int h = 0; h < H; h++) {
                float* kr = k.data() + (size_t)r * D + h * hd;
                rms_row(kr, hd, L.ck_norm.data(), c.rms_eps, kr);
                const size_t o = ((size_t)h * n + r) * hd;
                for (int i = 0; i < hd; i++) {
                    kb[o + i] = f2bf(kr[i]);
                    vb[o + i] = f2bf(v[(size_t)r * D + h * hd + i]);
                }
            }
    }
}

cohere_asr_decoder::cohere_asr_decoder(const std::string& path, const cohere_asr_decoder_config& cfg) : cfg_(cfg) {
    impl_ = new Impl();
    Impl& I = *impl_;
    safetensors_file f(path);
    const int D = cfg_.d_model, hd = cfg_.head_dim, KV = cfg_.kv_heads * hd, FF = cfg_.ffn_dim;
    const std::string p0 = "transf_decoder._decoder.";
    {
        const auto& e = f.get(p0 + "embedding.token_embedding.weight");
        if ((int)e.shape[0] != cfg_.vocab || (int)e.shape[1] != D) throw std::runtime_error("unexpected embedding shape");
        I.embed.assign(e.data, e.data + e.numel());
        I.lm_head = pack_bf16(to_f32(e), cfg_.vocab, D);
    }
    I.bridge = pack_bf16(to_f32(f.get(p0 + "encoder_bridge.weight")), D, cfg_.enc_dim);
    I.final_norm = to_f32(f.get(p0 + "final_norm.weight"));
    auto cat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    I.layers.resize(cfg_.layers);
    for (int l = 0; l < cfg_.layers; l++) {
        const std::string p = p0 + "layers." + std::to_string(l) + ".";
        Impl::layer_w& L = I.layers[l];
        L.self_norm = to_f32(f.get(p + "self_norm.weight"));
        L.cross_norm = to_f32(f.get(p + "cross_norm.weight"));
        L.ffn_norm = to_f32(f.get(p + "ffn_norm.weight"));
        const std::string sa = p + "self_attention.", ca = p + "cross_attention.";
        L.sq_norm = to_f32(f.get(sa + "q_norm.weight"));
        L.sk_norm = to_f32(f.get(sa + "k_norm.weight"));
        L.cq_norm = to_f32(f.get(ca + "q_norm.weight"));
        L.ck_norm = to_f32(f.get(ca + "k_norm.weight"));
        L.qkv = pack_bf16(cat(cat(to_f32(f.get(sa + "q_proj.weight")), to_f32(f.get(sa + "k_proj.weight"))), to_f32(f.get(sa + "v_proj.weight"))),
                          D + 2 * KV, D);
        L.o = pack_bf16(to_f32(f.get(sa + "o_proj.weight")), D, D);
        L.cq = pack_bf16(to_f32(f.get(ca + "q_proj.weight")), D, D);
        L.co = pack_bf16(to_f32(f.get(ca + "o_proj.weight")), D, D);
        L.ck = pack_bf16(to_f32(f.get(ca + "k_proj.weight")), D, D);
        L.cv = pack_bf16(to_f32(f.get(ca + "v_proj.weight")), D, D);
        L.gu = pack_bf16(cat(to_f32(f.get(p + "ffn.gate_proj.weight")), to_f32(f.get(p + "ffn.up_proj.weight"))), 2 * FF, D);
        L.down = pack_bf16(to_f32(f.get(p + "ffn.down_proj.weight")), D, FF);
    }
    // RoPE (cos, sin cast to bf16 as the reference's rotary embedding returns them in the model dtype)
    I.rope_cos.resize((size_t)cfg_.max_positions * hd);
    I.rope_sin.resize((size_t)cfg_.max_positions * hd);
    for (int i = 0; i < hd / 2; i++) {
        const float inv = 1.0f / std::pow(cfg_.rope_theta, (float)(2 * i) / (float)hd);
        for (int ps = 0; ps < cfg_.max_positions; ps++) {
            const float a = (float)ps * inv;
            for (int j : {i, i + hd / 2}) {
                I.rope_cos[(size_t)ps * hd + j] = rbf(std::cos(a));
                I.rope_sin[(size_t)ps * hd + j] = rbf(std::sin(a));
            }
        }
    }
    I.kc.assign((size_t)cfg_.layers * cfg_.max_positions * KV, 0.f);
    I.vc.assign((size_t)cfg_.layers * cfg_.max_positions * KV, 0.f);
    I.x.resize(D);
    I.h.resize(D);
    I.qkv.resize(D + 2 * KV);
    I.att.resize(D);
    I.t.resize(D);
    I.gu.resize(2 * FF);
    I.g.resize(FF);
    I.logits.resize(cfg_.vocab);
}

cohere_asr_decoder::~cohere_asr_decoder() { delete impl_; }

double cohere_asr_decoder::audio_seconds() const { return impl_->t_audio; }
double cohere_asr_decoder::step_seconds() const { return impl_->t_steps; }

void cohere_asr_decoder::set_audio(const float* enc, int n) {
    Impl& I = *impl_;
    auto t0 = clk::now();
    I.n = n;
    I.pos = 0;
    I.t_steps = 0;
    if (cfg_.head_dim != 128) throw std::runtime_error("cohere_asr_decoder: head_dim 128 only");
    I.cross(cfg_, enc, n, I.ck, I.cv);
    I.t_audio = since(t0);
}

void cohere_asr_decoder::set_audio(const uint16_t* ck, const uint16_t* cv, int n) {
    Impl& I = *impl_;
    I.n = n;
    I.pos = 0;
    I.t_steps = 0;
    const size_t m = (size_t)cfg_.layers * n * cfg_.d_model;
    I.ck.assign(ck, ck + m);
    I.cv.assign(cv, cv + m);
    I.t_audio = 0;
}

const float* cohere_asr_decoder::step(int token) {
    Impl& I = *impl_;
    auto t0 = clk::now();
    const int D = cfg_.d_model, hd = cfg_.head_dim, H = cfg_.heads, KVH = cfg_.kv_heads, KV = KVH * hd, FF = cfg_.ffn_dim;
    const float eps = cfg_.rms_eps, scale = 1.0f / std::sqrt((float)hd);
    if (I.pos >= cfg_.max_positions) throw std::runtime_error("cohere_asr_decoder: past max_positions");
    if (token < 0 || token >= cfg_.vocab) throw std::runtime_error("cohere_asr_decoder: token out of range");
    for (int i = 0; i < D; i++) I.x[i] = bf2f(I.embed[(size_t)token * D + i]);
    const float* cs = I.rope_cos.data() + (size_t)I.pos * hd;
    const float* sn = I.rope_sin.data() + (size_t)I.pos * hd;
    auto rope = [&](float* v) {
        float tmp[256];
        for (int i = 0; i < hd; i++) tmp[i] = i < hd / 2 ? -v[i + hd / 2] : v[i - hd / 2];
        for (int i = 0; i < hd; i++) v[i] = rbf(rbf(v[i] * cs[i]) + rbf(tmp[i] * sn[i]));
    };
    for (int l = 0; l < cfg_.layers; l++) {
        Impl::layer_w& L = I.layers[l];
        // self-attention
        rms_row(I.x.data(), D, L.self_norm.data(), eps, I.h.data());
        gemv_bf16(I.h.data(), L.qkv, I.qkv.data());
        float* q = I.qkv.data();
        float* k = q + D;
        float* v = k + KV;
        for (int h = 0; h < H; h++) {
            rms_row(q + h * hd, hd, L.sq_norm.data(), eps, q + h * hd);
            rope(q + h * hd);
        }
        for (int h = 0; h < KVH; h++) {
            rms_row(k + h * hd, hd, L.sk_norm.data(), eps, k + h * hd);
            rope(k + h * hd);
        }
        float* kc = I.kc.data() + (size_t)l * cfg_.max_positions * KV;
        float* vc = I.vc.data() + (size_t)l * cfg_.max_positions * KV;
        std::memcpy(kc + (size_t)I.pos * KV, k, sizeof(float) * KV);
        std::memcpy(vc + (size_t)I.pos * KV, v, sizeof(float) * KV);
        const int rep = H / KVH;
        for (int h = 0; h < H; h++)
            attend(q + h * hd, kc + (h / rep) * hd, vc + (h / rep) * hd, KV, I.pos + 1, hd, scale, I.att.data() + h * hd, I.s);
        gemv_bf16(I.att.data(), L.o, I.t.data());
        for (int i = 0; i < D; i++) I.x[i] = rbf(I.x[i] + I.t[i]);
        // cross-attention
        rms_row(I.x.data(), D, L.cross_norm.data(), eps, I.h.data());
        gemv_bf16(I.h.data(), L.cq, I.qkv.data());
        const uint16_t* ck = I.ck.data() + (size_t)l * I.n * D;
        const uint16_t* cv = I.cv.data() + (size_t)l * I.n * D;
#pragma omp parallel for num_threads(std::min(H, threads()))
        for (int h = 0; h < H; h++) {
            thread_local std::vector<float> s;
            rms_row(q + h * hd, hd, L.cq_norm.data(), eps, q + h * hd);
            attend_bf16(q + h * hd, ck + (size_t)h * I.n * hd, cv + (size_t)h * I.n * hd, I.n, scale, I.att.data() + h * hd, s);
        }
        gemv_bf16(I.att.data(), L.co, I.t.data());
        for (int i = 0; i < D; i++) I.x[i] = rbf(I.x[i] + I.t[i]);
        // SwiGLU
        rms_row(I.x.data(), D, L.ffn_norm.data(), eps, I.h.data());
        gemv_bf16(I.h.data(), L.gu, I.gu.data());
        for (int i = 0; i < FF; i += 16)
            _mm512_storeu_ps(I.g.data() + i, simd::round_bf16(_mm512_mul_ps(silu(_mm512_loadu_ps(I.gu.data() + i)), _mm512_loadu_ps(I.gu.data() + FF + i))));
        gemv_bf16(I.g.data(), L.down, I.t.data());
        for (int i = 0; i < D; i++) I.x[i] = rbf(I.x[i] + I.t[i]);
    }
    rms_row(I.x.data(), D, I.final_norm.data(), eps, I.h.data());
    gemv_bf16(I.h.data(), I.lm_head, I.logits.data());
    I.pos++;
    I.t_steps += since(t0);
    return I.logits.data();
}

std::vector<int> cohere_asr_decoder::greedy(const std::vector<int>& prompt, int max_new, std::vector<float>* first_logits,
                                           const std::function<bool()>& cancelled) {
    std::vector<int> ids = prompt;
    const float* lg = nullptr;
    for (int t : prompt) lg = step(t);
    if (first_logits) first_logits->assign(lg, lg + cfg_.vocab);
    for (int i = 0; i < max_new; i++) {
        if (cancelled && cancelled()) break;
        const int best = (int)(std::max_element(lg, lg + cfg_.vocab) - lg);   // the first of equal maxima, as torch.argmax
        ids.push_back(best);
        if (best == cfg_.eos) break;
        lg = step(best);
    }
    return ids;
}

void cohere_asr_decoder::Impl::step_rows(const cohere_asr_decoder_config& c, const std::vector<row*>& R) {
    const int M = (int)R.size(), D = c.d_model, hd = c.head_dim, H = c.heads, KVH = c.kv_heads, KV = KVH * hd, FF = c.ffn_dim,
              QKV = D + 2 * KV, rep = H / KVH;
    const float eps = c.rms_eps, scale = 1.0f / std::sqrt((float)hd);
    bx.resize((size_t)M * D), bh.resize((size_t)M * D), bqkv.resize((size_t)M * QKV), batt.resize((size_t)M * D), bt.resize((size_t)M * D);
    bgu.resize((size_t)M * 2 * FF), bg.resize((size_t)M * FF), blogits.resize((size_t)M * c.vocab);
    float *x = bx.data(), *h = bh.data(), *qkv = bqkv.data(), *att = batt.data(), *t = bt.data();
    for (int r = 0; r < M; r++) {
        const uint16_t* e = embed.data() + (size_t)R[r]->ids[R[r]->next] * D;
        for (int i = 0; i < D; i++) x[(size_t)r * D + i] = bf2f(e[i]);
    }
    auto norm = [&](const std::vector<float>& w) {
        for (int r = 0; r < M; r++) rms_row(x + (size_t)r * D, D, w.data(), eps, h + (size_t)r * D);
    };
    auto residual = [&] {
        for (size_t i = 0; i < (size_t)M * D; i += 16)
            _mm512_storeu_ps(x + i, simd::round_bf16(_mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(t + i))));
    };
    const int nt = std::min(threads(), M * H);
    auto mm = [this](const packed_w& W, const float* A, int M, float* C) {
        const auto t0 = clk::now();
        Impl::mm(W, A, M, C);
        p_mm += since(t0);
    };
    for (int l = 0; l < c.layers; l++) {
        const layer_w& L = layers[l];
        // self-attention: q / k norms and RoPE per row, the row's key and value into its cache, then one task per (row, head)
        norm(L.self_norm);
        mm(L.qkv, h, M, qkv);
        auto t0 = clk::now();
#pragma omp parallel num_threads(nt)
        {
#pragma omp for schedule(static)
            for (int r = 0; r < M; r++) {
                row& s = *R[r];
                float* q = qkv + (size_t)r * QKV;
                float *k = q + D, *v = k + KV;
                const float* cs = rope_cos.data() + (size_t)s.pos * hd;
                const float* sn = rope_sin.data() + (size_t)s.pos * hd;
                for (int i = 0; i < H; i++) {
                    rms_row(q + i * hd, hd, L.sq_norm.data(), eps, q + i * hd);
                    rope128(q + i * hd, cs, sn);
                }
                for (int i = 0; i < KVH; i++) {
                    rms_row(k + i * hd, hd, L.sk_norm.data(), eps, k + i * hd);
                    rope128(k + i * hd, cs, sn);
                    const size_t o = (((size_t)l * KVH + i) * s.cap + s.pos) * hd;
                    for (int j = 0; j < hd; j += 16) {
                        store_bf16(s.kc.data() + o + j, k + i * hd + j);
                        store_bf16(s.vc.data() + o + j, v + i * hd + j);
                    }
                }
            }
            // one flat loop over (row, head): MSVC's OpenMP ignores collapse()
#pragma omp for schedule(dynamic)
            for (int ri = 0; ri < M * H; ri++) {
                    const int r = ri / H, i = ri % H;
                    thread_local std::vector<float> sc;
                    const row& s = *R[r];
                    const size_t o = ((size_t)l * KVH + i / rep) * s.cap * hd;
                    attend_bf16(qkv + (size_t)r * QKV + i * hd, s.kc.data() + o, s.vc.data() + o, s.pos + 1, scale,
                                att + (size_t)r * D + i * hd, sc);
                }
        }
        p_self += since(t0);
        mm(L.o, att, M, t);
        residual();
        // cross-attention: one task per (row, head)
        norm(L.cross_norm);
        mm(L.cq, h, M, qkv);   // [M][D]
        t0 = clk::now();
#pragma omp parallel for schedule(dynamic) num_threads(nt)
        for (int ri = 0; ri < M * H; ri++) {
                const int r = ri / H, i = ri % H;
                thread_local std::vector<float> sc;
                const row& s = *R[r];
                float* q = qkv + (size_t)r * D + i * hd;
                rms_row(q, hd, L.cq_norm.data(), eps, q);
                const size_t o = ((size_t)l * H + i) * s.n * hd;
                attend_bf16(q, s.ck.data() + o, s.cv.data() + o, s.n, scale, att + (size_t)r * D + i * hd, sc);
            }
        p_cross += since(t0);
        mm(L.co, att, M, t);
        residual();
        // SwiGLU
        norm(L.ffn_norm);
        mm(L.gu, h, M, bgu.data());
        for (int r = 0; r < M; r++) {
            const float* gu = bgu.data() + (size_t)r * 2 * FF;
            float* g = bg.data() + (size_t)r * FF;
            for (int i = 0; i < FF; i += 16)
                _mm512_storeu_ps(g + i, simd::round_bf16(_mm512_mul_ps(silu(_mm512_loadu_ps(gu + i)), _mm512_loadu_ps(gu + FF + i))));
        }
        mm(L.down, bg.data(), M, t);
        residual();
    }
    norm(final_norm);
    mm(lm_head, h, M, blogits.data());
}

void cohere_asr_decoder::greedy_batch(int batch, const std::vector<int>& prompt, int max_new,
                                      const std::function<bool(bool, chunk_in&)>& pull,
                                      const std::function<void(int, std::vector<int>)>& done, const std::function<bool()>& cancelled) {
    Impl& I = *impl_;
    if (cfg_.head_dim != 128) throw std::runtime_error("cohere_asr_decoder: head_dim 128 only");
    batch = std::max(1, batch);
    I.t_audio = I.t_steps = 0;
    I.p_mm = I.p_self = I.p_cross = 0;
    long steps = 0, rows = 0;
    const int cap = std::min(cfg_.max_positions, (int)prompt.size() + max_new + 1);
    std::vector<Impl::row*> R;
    std::vector<std::unique_ptr<Impl::row>> taken;   // the rows in use (R points into them)
    auto release = [&](Impl::row* s) {
        for (auto& p : taken)
            if (p.get() == s) {
                I.pool.push_back(std::move(p));
                p = std::move(taken.back());
                taken.pop_back();
                return;
            }
    };
    struct guard {   // rows go back to the pool however this ends
        Impl& I;
        std::vector<std::unique_ptr<Impl::row>>& taken;
        ~guard() {
            for (auto& p : taken) I.pool.push_back(std::move(p));
        }
    } g{I, taken};
    std::vector<int> best;
    while (true) {
        // free rows take the chunks that are ready; with no row left, wait for one (or the end)
        while ((int)R.size() < batch) {
            chunk_in c;
            if (!pull(R.empty(), c)) break;
            const auto t0 = clk::now();
            std::unique_ptr<Impl::row> s;
            if (!I.pool.empty()) {
                s = std::move(I.pool.back());
                I.pool.pop_back();
            } else {
                s = std::make_unique<Impl::row>();
            }
            s->id = c.id;
            s->n = c.n;
            s->pos = 0;
            s->next = 0;
            s->cap = cap;
            s->ids = prompt;
            if (c.ck) {
                const size_t m = (size_t)cfg_.layers * c.n * cfg_.d_model;
                s->ck.assign(c.ck, c.ck + m);
                s->cv.assign(c.cv, c.cv + m);
            } else {
                I.cross(cfg_, c.enc, c.n, s->ck, s->cv);
            }
            const size_t self = (size_t)cfg_.layers * cfg_.kv_heads * cap * cfg_.head_dim;
            s->kc.resize(self);
            s->vc.resize(self);
            R.push_back(s.get());
            taken.push_back(std::move(s));
            I.t_audio += since(t0);
        }
        if (R.empty()) break;
        if (cancelled && cancelled()) break;
        const auto t0 = clk::now();
        I.step_rows(cfg_, R);
        const int M = (int)R.size();
        steps++;
        rows += M;
        best.assign(M, 0);
#pragma omp parallel for num_threads(std::min(threads(), M))
        for (int r = 0; r < M; r++) {
            const float* lg = I.blogits.data() + (size_t)r * cfg_.vocab;
            best[r] = (int)(std::max_element(lg, lg + cfg_.vocab) - lg);   // the first of equal maxima, as torch.argmax
        }
        I.t_steps += since(t0);
        for (int r = M - 1; r >= 0; r--) {
            Impl::row& s = *R[r];
            s.pos++;
            s.next++;
            if (s.next < s.ids.size()) continue;   // still in the prompt
            s.ids.push_back(best[r]);
            if (best[r] != cfg_.eos && (int)(s.ids.size() - prompt.size()) < max_new) continue;
            const int id = s.id;
            std::vector<int> ids = std::move(s.ids);
            R.erase(R.begin() + r);
            release(&s);
            done(id, std::move(ids));
        }
    }
    if (std::getenv("COHERE_ASR_DEC_PROF") && steps)
        std::fprintf(stderr, "[decoder] batch %d: %ld steps, %.1f rows per step, %.2f ms per step: products %.2f, self-attention %.2f, "
                     "cross-attention %.2f, rest %.2f; chunk setups %.0f ms\n", batch, steps, (double)rows / steps, I.t_steps * 1e3 / steps,
                     I.p_mm * 1e3 / steps, I.p_self * 1e3 / steps, I.p_cross * 1e3 / steps,
                     (I.t_steps - I.p_mm - I.p_self - I.p_cross) * 1e3 / steps, I.t_audio * 1e3);
}
