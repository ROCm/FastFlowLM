// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_encoder.cpp
/// \brief Host implementation of the Cohere Transcribe 2 Nano encoder (see the header for the numerics contract).
#include "cohere_asr_encoder.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

#include "cohere_asr_simd.hpp"
#include "cohere_asr_common.hpp"

namespace simd = cohere_asr_simd;
using namespace cohere_asr_cpu;

int cohere_asr_tokens(int L) {
    for (int i = 0; i < 3; i++) L = L > 0 ? (L - 1) / 2 + 1 : 0;
    return L;
}

namespace {

void rms_norm(const float* x, int rows, int D, const float* w, float eps, float* y) {
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < rows; r++) rms_row(x + (size_t)r * D, D, w, eps, y + (size_t)r * D);
}

/// x = rbf(x + scale * t) (scale 0.5 or 1: exact in bf16, as the reference's `residual + 0.5 * h`)
void add_residual(float* x, const float* t, size_t n, float scale) {
    const __m512 s = _mm512_set1_ps(scale);
#pragma omp parallel for num_threads(threads())
    for (int64_t i = 0; i < (int64_t)n; i += 16)
        _mm512_storeu_ps(x + i, simd::round_bf16(_mm512_fmadd_ps(_mm512_loadu_ps(t + i), s, _mm512_loadu_ps(x + i))));
}

}  // namespace

struct cohere_asr_encoder::Impl {
    gemm_t* gemm = nullptr;
    cohere_asr_blocks* blocks_backend = nullptr;   // the blocks run there whole (no block weights here)
    bool host_copy = false;
    bool exact_a = false, exact_w = false;   // what the backend is asked to keep (COHERE_ASR_EXACT_A / _W)
    bool f32_attention = false;              // COHERE_ASR_F32_ATTN=1: attention with fp32 FMAs (attention_head), else vdpbf16ps
    timing t;

    struct conv_dw {                        // depthwise 3x3 stride 2 conv, weights [9][C], bias [C]
        std::vector<float> w, b;
    };
    std::vector<float> conv0_w, conv0_b;     // [9][256], [256]
    conv_dw dw[2];
    linear pw[2];                            // 1x1 convs 256 -> 256
    linear sub_out;                          // 4096 -> 768

    struct block_w {
        std::vector<float> n_ff1, n_att, n_conv, n_ff2, q_norm, k_norm;
        linear ff1_gu, ff1_down, ff2_gu, ff2_down;   // gu: [gate; up] stacked, 2 * ffn outputs
        linear qkv, o;                               // qkv: [q; k; v] stacked, no bias
        linear pw1, pw2;
        std::vector<float> dw_w, dw_b;               // [9][768] taps, [768]
        std::vector<float> bn_a, bn_b;               // BatchNorm as y = x * a + b (from bf16 running stats, fp32)
    };
    std::vector<block_w> blocks;
    std::vector<float> final_w;
    std::vector<float> rope_cos, rope_sin;   // [max_pos][head_dim] bf16 values, grown on demand

    /// The backend's call takes at most MAX_COLS padded output columns (the bfp16 GEMM's y row pitch), counting W's rest when
    /// exact_w doubles them: wider products are cut into parts.
    static constexpr int MAX_COLS = 8192;
    /// where each kind of product runs: COHERE_ASR_MODE="kind=mode,..." with kind sub_pw, sub_out, gu, down, qkv, o, pw1, pw2
    /// and mode host, npu, npu_a, npu_w or npu_aw (the backend's exact_a / exact_w); unlisted kinds: npu with exact_a, exact_w.
    std::unordered_map<std::string, std::string> modes;
    linear make(const std::string& kind, const std::vector<float>& W, int N, int K, std::vector<float> b) {
        linear L;
        L.N = N;
        L.K = K;
        bool dev = gemm != nullptr, ea = exact_a, ew = exact_w;
        if (auto it = modes.find(kind); it != modes.end()) {
            const std::string& m = it->second;
            dev = dev && m != "host";
            ea = m == "npu_a" || m == "npu_aw";
            ew = m == "npu_w" || m == "npu_aw";
        }
        if (dev) {
            const int per = (MAX_COLS / (ew ? 2 : 1)) / 16 * 16;
            for (int n0 = 0; n0 < N; n0 += per) {
                const int n = std::min(per, N - n0);
                const int id = gemm->add_weight(W.data() + (size_t)n0 * K, n, K, b.empty() ? nullptr : b.data() + n0, ea, ew);
                L.parts.push_back({id, n0, n});
            }
        }
        if (!dev || host_copy) {
            L.w = pack_bf16(W, N, K);
            L.b = std::move(b);
        }
        return L;
    }
    /// the backend's product, part by part (a part's columns go through `cols` into C)
    void dev_run(const linear& L, const gemm_t::rows_fn& A, int M, float* C) {
        if (L.parts.size() == 1) return gemm->run(L.parts[0].id, A, M, C, false);
        thread_local std::vector<float> cols;
        for (const auto& p : L.parts) {
            cols.resize((size_t)M * p.n);
            gemm->run(p.id, A, M, cols.data(), false);
            float* dst = C;
            const float* src = cols.data();
#pragma omp parallel for num_threads(threads())
            for (int r = 0; r < M; r++) std::memcpy(dst + (size_t)r * L.N + p.n0, src + (size_t)r * p.n, sizeof(float) * p.n);
        }
    }
    void mm(const linear& L, const float* A, int M, float* C) {
        if (L.on_device() && !tl_host) dev_run(L, [A, K = L.K](int r, float*) { return A + (size_t)r * K; }, M, C);
        else gemm_bias(A, M, L.K, L.w, L.b.empty() ? nullptr : L.b.data(), L.N, C, false);
    }
    void mm_rows(const linear& L, const gemm_t::rows_fn& A, int M, float* C, std::vector<float>& buf) {
        if (L.on_device() && !tl_host) return dev_run(L, A, M, C);
        buf.resize((size_t)M * L.K);
#pragma omp parallel for num_threads(threads())
        for (int r = 0; r < M; r++) {
            float* dst = buf.data() + (size_t)r * L.K;
            const float* p = A(r, dst);
            if (p != dst) std::memcpy(dst, p, sizeof(float) * L.K);
        }
        gemm_bias(buf.data(), M, L.K, L.w, L.b.empty() ? nullptr : L.b.data(), L.N, C, false);
    }
    void rope(int n, int hd, float theta) {
        if ((int)(rope_cos.size() / hd) >= n) return;
        const int cap = std::max(n, 512);
        rope_cos.resize((size_t)cap * hd);
        rope_sin.resize((size_t)cap * hd);
        std::vector<float> inv(hd / 2);
        for (int i = 0; i < hd / 2; i++) inv[i] = 1.0f / std::pow(theta, (float)(2 * i) / (float)hd);   // as the reference, in fp32
        for (int p = 0; p < cap; p++)
            for (int i = 0; i < hd; i++) {
                const float a = (float)p * inv[i % (hd / 2)];
                rope_cos[(size_t)p * hd + i] = rbf(std::cos(a));
                rope_sin[(size_t)p * hd + i] = rbf(std::sin(a));
            }
    }
};

const cohere_asr_encoder::timing& cohere_asr_encoder::last_timing() const { return impl_->t; }

cohere_asr_encoder::cohere_asr_encoder(const std::string& path, const cohere_asr_encoder_config& cfg, gemm_t* gemm, bool host_copy,
                                       cohere_asr_blocks* blocks)
    : cfg_(cfg) {
    impl_ = new Impl();
    Impl& I = *impl_;
    I.gemm = gemm;
    I.blocks_backend = blocks;
    I.host_copy = gemm && host_copy;
    if (const char* e = std::getenv("COHERE_ASR_EXACT_A")) I.exact_a = std::atoi(e) != 0;
    if (const char* e = std::getenv("COHERE_ASR_EXACT_W")) I.exact_w = std::atoi(e) != 0;
    if (const char* e = std::getenv("COHERE_ASR_F32_ATTN")) I.f32_attention = std::atoi(e) != 0;
    if (const char* e = std::getenv("COHERE_ASR_MODE")) {
        std::string spec = e;
        size_t pos = 0;
        while (pos < spec.size()) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) end = spec.size();
            const std::string item = spec.substr(pos, end - pos);
            const size_t eq = item.find('=');
            if (eq != std::string::npos) I.modes[item.substr(0, eq)] = item.substr(eq + 1);
            pos = end + 1;
        }
    }
    safetensors_file f(path);
    const int D = cfg_.d_model, C = cfg_.sub_channels, FF = cfg_.ffn_dim, KS = cfg_.conv_kernel;
    const std::string pe = "encoder.pre_encode.";

    // subsampler: conv.0 (1 -> C, 3x3), conv.2 / conv.5 depthwise 3x3, conv.3 / conv.6 pointwise
    {
        const auto& w = f.get(pe + "conv.0.weight");   // [C][1][3][3]
        I.conv0_w.resize((size_t)9 * C);
        for (int c = 0; c < C; c++)
            for (int k = 0; k < 9; k++) I.conv0_w[(size_t)k * C + c] = bf2f(w.data[(size_t)c * 9 + k]);
        I.conv0_b = to_f32(f.get(pe + "conv.0.bias"));
    }
    for (int i = 0; i < 2; i++) {
        const std::string dwn = pe + "conv." + std::to_string(2 + 3 * i) + ".", pwn = pe + "conv." + std::to_string(3 + 3 * i) + ".";
        const auto& w = f.get(dwn + "weight");   // [C][1][3][3]
        I.dw[i].w.resize((size_t)9 * C);
        for (int c = 0; c < C; c++)
            for (int k = 0; k < 9; k++) I.dw[i].w[(size_t)k * C + c] = bf2f(w.data[(size_t)c * 9 + k]);
        I.dw[i].b = to_f32(f.get(dwn + "bias"));
        I.pw[i] = I.make("sub_pw", to_f32(f.get(pwn + "weight")), C, C, to_f32(f.get(pwn + "bias")));
    }
    const int sub_k = C * (cfg_.num_mel_bins / 8);
    I.sub_out = I.make("sub_out", to_f32(f.get(pe + "out.weight")), D, sub_k, to_f32(f.get(pe + "out.bias")));

    auto cat = [](std::vector<float> a, const std::vector<float>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    I.blocks.resize(blocks ? 0 : cfg_.layers);
    for (int l = 0; l < (int)I.blocks.size(); l++) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        Impl::block_w& B = I.blocks[l];
        B.n_ff1 = to_f32(f.get(p + "norm_feed_forward1.weight"));
        B.n_att = to_f32(f.get(p + "norm_self_att.weight"));
        B.n_conv = to_f32(f.get(p + "norm_conv.weight"));
        B.n_ff2 = to_f32(f.get(p + "norm_feed_forward2.weight"));
        for (int j = 0; j < 2; j++) {
            const std::string ff = p + (j ? "feed_forward2." : "feed_forward1.");
            linear gu = I.make("gu", cat(to_f32(f.get(ff + "gate_proj.weight")), to_f32(f.get(ff + "up_proj.weight"))), 2 * FF, D,
                               cat(to_f32(f.get(ff + "gate_proj.bias")), to_f32(f.get(ff + "up_proj.bias"))));
            linear dn = I.make("down", to_f32(f.get(ff + "down_proj.weight")), D, FF, to_f32(f.get(ff + "down_proj.bias")));
            (j ? B.ff2_gu : B.ff1_gu) = std::move(gu);
            (j ? B.ff2_down : B.ff1_down) = std::move(dn);
        }
        const std::string a = p + "self_attn.";
        B.qkv = I.make("qkv", cat(cat(to_f32(f.get(a + "linear_q.weight")), to_f32(f.get(a + "linear_k.weight"))), to_f32(f.get(a + "linear_v.weight"))),
                       3 * D, D, {});
        B.o = I.make("o", to_f32(f.get(a + "linear_out.weight")), D, D, to_f32(f.get(a + "linear_out.bias")));
        B.q_norm = to_f32(f.get(a + "q_norm.weight"));
        B.k_norm = to_f32(f.get(a + "k_norm.weight"));
        const std::string cv = p + "conv.";
        B.pw1 = I.make("pw1", to_f32(f.get(cv + "pointwise_conv1.weight")), 2 * D, D, to_f32(f.get(cv + "pointwise_conv1.bias")));
        B.pw2 = I.make("pw2", to_f32(f.get(cv + "pointwise_conv2.weight")), D, D, to_f32(f.get(cv + "pointwise_conv2.bias")));
        {
            const auto& w = f.get(cv + "depthwise_conv.weight");   // [D][1][KS]
            B.dw_w.resize((size_t)KS * D);
            for (int c = 0; c < D; c++)
                for (int k = 0; k < KS; k++) B.dw_w[(size_t)k * D + c] = bf2f(w.data[(size_t)c * KS + k]);
            B.dw_b = to_f32(f.get(cv + "depthwise_conv.bias"));
        }
        {
            const auto w = to_f32(f.get(cv + "batch_norm.weight")), b = to_f32(f.get(cv + "batch_norm.bias"));
            const auto m = to_f32(f.get(cv + "batch_norm.running_mean")), v = to_f32(f.get(cv + "batch_norm.running_var"));
            B.bn_a.resize(D);
            B.bn_b.resize(D);
            for (int c = 0; c < D; c++) {
                B.bn_a[c] = w[c] * (1.0f / std::sqrt(v[c] + cfg_.bn_eps));
                B.bn_b[c] = b[c] - m[c] * B.bn_a[c];
            }
        }
    }
    I.final_w = to_f32(f.get("encoder.final_norm.weight"));
    I.rope(512, cfg_.head_dim(), cfg_.rope_theta);
}

cohere_asr_encoder::~cohere_asr_encoder() { delete impl_; }

namespace {
/// depthwise 3x3 stride 2 pad 1 on NHWC [H][W][C] -> [(H+1)/2][(W+1)/2][C]; out = rbf(b + sum w x), then rbf(SiLU) when `act`
void dw3x3s2(const float* in, int H, int W, int C, const float* w, const float* b, float* out, bool act) {
    const int Ho = (H + 1) / 2, Wo = (W + 1) / 2;
#pragma omp parallel for num_threads(threads()) schedule(static)
    for (int p = 0; p < Ho * Wo; p++) {
        const int ho = p / Wo, wo = p % Wo;
        for (int c = 0; c < C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int kh = 0; kh < 3; kh++) {
                const int h = 2 * ho - 1 + kh;
                if (h < 0 || h >= H) continue;
                for (int kw = 0; kw < 3; kw++) {
                    const int x = 2 * wo - 1 + kw;
                    if (x < 0 || x >= W) continue;
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(in + ((size_t)h * W + x) * C + c), _mm512_loadu_ps(w + (size_t)(kh * 3 + kw) * C + c), acc);
                }
            }
            __m512 v = simd::round_bf16(_mm512_add_ps(acc, _mm512_loadu_ps(b + c)));
            if (act) v = silu(v);
            _mm512_storeu_ps(out + (size_t)p * C + c, v);
        }
    }
}
}  // namespace

void cohere_asr_encoder::subsample(const float* mel, int frames, float* out) {
    Impl& I = *impl_;
    const int C = cfg_.sub_channels, F = cfg_.num_mel_bins;
    // conv.0 on [H = frames][W = 128] (1 channel), bf16 mel, -> NHWC [H1][W1][C], SiLU
    const int H1 = (frames + 1) / 2, W1 = (F + 1) / 2;
    std::vector<float> a((size_t)H1 * W1 * C);
#pragma omp parallel for num_threads(threads()) schedule(static)
    for (int p = 0; p < H1 * W1; p++) {
        const int ho = p / W1, wo = p % W1;
        float xin[9];
        for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++) {
                const int h = 2 * ho - 1 + kh, x = 2 * wo - 1 + kw;
                xin[kh * 3 + kw] = (h < 0 || h >= frames || x < 0 || x >= F) ? 0.f : rbf(mel[(size_t)h * F + x]);
            }
        for (int c = 0; c < C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < 9; k++) acc = _mm512_fmadd_ps(_mm512_set1_ps(xin[k]), _mm512_loadu_ps(I.conv0_w.data() + (size_t)k * C + c), acc);
            _mm512_storeu_ps(a.data() + (size_t)p * C + c, silu(simd::round_bf16(_mm512_add_ps(acc, _mm512_loadu_ps(I.conv0_b.data() + c)))));
        }
    }
    int H = H1, W = W1;
    std::vector<float> d, buf;
    for (int i = 0; i < 2; i++) {
        const int Ho = (H + 1) / 2, Wo = (W + 1) / 2, rows = Ho * Wo;
        d.resize((size_t)rows * C);
        dw3x3s2(a.data(), H, W, C, I.dw[i].w.data(), I.dw[i].b.data(), d.data(), false);
        a.resize((size_t)rows * C);
        I.mm(I.pw[i], d.data(), rows, a.data());
#pragma omp parallel for num_threads(threads())
        for (int64_t j = 0; j < (int64_t)rows * C; j += 16) _mm512_storeu_ps(a.data() + j, silu(_mm512_loadu_ps(a.data() + j)));
        H = Ho;
        W = Wo;
    }
    // [T][Fq = 16][C] -> token rows (c, f) c-major (the reference's transpose(1, 2).reshape), Linear -> d_model
    const int T = H, Fq = W;
    const float* src = a.data();
    I.mm_rows(I.sub_out, [=](int t, float* tmp) {
            const float* r = src + (size_t)t * Fq * C;
            for (int fq = 0; fq < Fq; fq++)
                for (int c = 0; c < C; c++) tmp[(size_t)c * Fq + fq] = r[(size_t)fq * C + c];
            return (const float*)tmp;
        }, T, out, buf);
}

namespace {
/// bidirectional attention of one head over n tokens: q, k, v rows of stride rs (bf16 values, q and k normed and rotated),
/// o rows of stride os. PyTorch's CPU flash kernel for bf16 (one key block when n <= 512): fp32 scores times scale, e = exp(s - max)
/// summed in fp32, rbf(e) times V accumulated in fp32, times 1 / sum, rbf.
void attention_head(const float* q, const float* k, const float* v, size_t rs, int n, int hd, float scale, float* o, size_t os,
                    int i0, int i1, std::vector<float>& kt, std::vector<float>& s) {
    constexpr int G = 8;
    const int mv = (n + 15) / 16, ld = mv * 16;
    kt.assign((size_t)hd * ld, 0.f);
    s.resize(ld);
    for (int j = 0; j < n; j++)
        for (int d = 0; d < hd; d++) kt[(size_t)d * ld + j] = k[(size_t)j * rs + d];
    const __mmask16 tail = (__mmask16)((1u << (n - (mv - 1) * 16)) - 1);
    const __m512 vscale = _mm512_set1_ps(scale), ninf = _mm512_set1_ps(-INFINITY);
    for (int i = i0; i < i1; i++) {
        const float* qi = q + (size_t)i * rs;
        __m512 mx = ninf;
        for (int g0 = 0; g0 < mv; g0 += G) {
            const int gn = std::min(G, mv - g0);
            __m512 acc[G];
            for (int t = 0; t < G; t++) acc[t] = _mm512_setzero_ps();
            for (int d = 0; d < hd; d++) {
                const __m512 qd = _mm512_set1_ps(qi[d]);
                const float* kd = kt.data() + (size_t)d * ld + g0 * 16;
                for (int t = 0; t < gn; t++) acc[t] = _mm512_fmadd_ps(qd, _mm512_loadu_ps(kd + t * 16), acc[t]);
            }
            for (int t = 0; t < gn; t++) {
                __m512 a = _mm512_mul_ps(acc[t], vscale);
                if (g0 + t == mv - 1) a = _mm512_mask_mov_ps(ninf, tail, a);
                _mm512_storeu_ps(s.data() + (g0 + t) * 16, a);
                mx = _mm512_max_ps(mx, a);
            }
        }
        const __m512 vmx = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
        __m512 sum = _mm512_setzero_ps();
        for (int jv = 0; jv < mv; jv++) {
            __m512 e = simd::exp(_mm512_sub_ps(_mm512_loadu_ps(s.data() + jv * 16), vmx));
            if (jv == mv - 1) e = _mm512_maskz_mov_ps(tail, e);
            sum = _mm512_add_ps(sum, e);
            _mm512_storeu_ps(s.data() + jv * 16, simd::round_bf16(e));
        }
        const __m512 rsum = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(sum));
        float* oi = o + (size_t)i * os;
        for (int d0 = 0; d0 < hd; d0 += 64) {
            const int dn = std::min(4, (hd - d0) / 16);
            __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int j = 0; j < n; j++) {
                const __m512 p = _mm512_set1_ps(s[j]);
                const float* vj = v + (size_t)j * rs + d0;
                for (int t = 0; t < dn; t++) acc[t] = _mm512_fmadd_ps(p, _mm512_loadu_ps(vj + t * 16), acc[t]);
            }
            for (int t = 0; t < dn; t++) _mm512_storeu_ps(oi + d0 + t * 16, simd::round_bf16(_mm512_mul_ps(acc[t], rsum)));
        }
    }
}

struct att_scratch {
    std::vector<uint16_t> qb, kp, vp;   // q rows, K packed, V^T packed, per head (bf16 bits)
};

/// Bidirectional multi-head attention, every product on vdpbf16ps (q, k, v and the rounded probabilities are bf16, so its
/// products are exact; sums in fp32): the same numbers as attention_head but for the summation order. qkv [n][3 D] (q, k, v),
/// o [n][D].
void attention_bf16(const float* qkv, int n, int D, int H, int hd, float* o, att_scratch& A) {
    const int Np = (n + 31) / 32 * 32, QB = 32, nq = (n + QB - 1) / QB;
    const float scale = 1.0f / std::sqrt((float)hd);
    A.qb.resize((size_t)H * n * hd);
    A.kp.resize((size_t)H * Np * hd);
    A.vp.resize((size_t)H * hd * Np);
    uint16_t *qb = A.qb.data(), *kp = A.kp.data(), *vp = A.vp.data();
#pragma omp parallel for num_threads(threads())
    for (int h = 0; h < H; h++) {
        thread_local std::vector<uint16_t> kb, vt;
        kb.assign((size_t)n * hd, 0);
        vt.assign((size_t)hd * Np, 0);
        for (int j = 0; j < n; j++) {
            const float* r = qkv + (size_t)j * 3 * D + h * hd;
            for (int d = 0; d < hd; d++) {
                qb[((size_t)h * n + j) * hd + d] = f2bf(r[d]);
                kb[(size_t)j * hd + d] = f2bf(r[D + d]);
                vt[(size_t)d * Np + j] = f2bf(r[2 * D + d]);
            }
        }
        pack_bf16_bits(kb.data(), hd, n, Np, hd, kp + (size_t)h * Np * hd);
        pack_bf16_bits(vt.data(), Np, hd, hd, Np, vp + (size_t)h * hd * Np);
    }
#pragma omp parallel for num_threads(threads()) schedule(dynamic)
    for (int hq = 0; hq < H * nq; hq++) {
        thread_local std::vector<float> sc, ov;
        thread_local std::vector<uint16_t> pb;
        const int h = hq / nq, i0 = (hq % nq) * QB, m = std::min(n, i0 + QB) - i0;
        sc.resize((size_t)QB * Np);
        pb.resize((size_t)QB * Np);
        ov.resize((size_t)QB * hd);
        dot_bf16_f32(qb + ((size_t)h * n + i0) * hd, hd, m, hd, kp + (size_t)h * Np * hd, Np, sc.data(), Np);
        std::vector<float> rsum(m);
        for (int i = 0; i < m; i++) {
            float* s = sc.data() + (size_t)i * Np;
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) mx = std::max(mx, s[j] *= scale);
            const __m512 vmx = _mm512_set1_ps(mx);
            __m512 sum = _mm512_setzero_ps();
            uint16_t* p = pb.data() + (size_t)i * Np;
            for (int j = 0; j < Np; j += 16) {
                const __mmask16 k = j + 16 <= n ? (__mmask16)0xFFFF : j >= n ? (__mmask16)0 : (__mmask16)((1u << (n - j)) - 1);
                const __m512 e = _mm512_maskz_mov_ps(k, simd::exp(_mm512_sub_ps(_mm512_loadu_ps(s + j), vmx)));
                sum = _mm512_add_ps(sum, e);
                const __m512i u = _mm512_castps_si512(simd::round_bf16(e));
                _mm256_storeu_si256((__m256i*)(p + j), _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
            }
            rsum[i] = 1.0f / _mm512_reduce_add_ps(sum);
        }
        dot_bf16_f32(pb.data(), Np, m, Np, vp + (size_t)h * hd * Np, hd, ov.data(), hd);
        for (int i = 0; i < m; i++)
            for (int d = 0; d < hd; d += 16)
                _mm512_storeu_ps(o + (size_t)(i0 + i) * D + h * hd + d,
                                 simd::round_bf16(_mm512_mul_ps(_mm512_loadu_ps(ov.data() + (size_t)i * hd + d), _mm512_set1_ps(rsum[i]))));
    }
}

struct block_scratch {
    std::vector<float> a, big, t1, qkv, o, g, buf;
    att_scratch att;
};

block_scratch& scratch() {
    thread_local block_scratch s;
    return s;
}

using clk = std::chrono::steady_clock;
inline double since(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }
}  // namespace

void cohere_asr_encoder::block(int layer, float* x, int n) {
    Impl& I = *impl_;
    if (I.blocks_backend) {
        std::vector<std::vector<float>> none;
        return I.blocks_backend->run(x, n, layer, layer, {}, none);
    }
    const Impl::block_w& B = I.blocks[layer];
    const int D = cfg_.d_model, FF = cfg_.ffn_dim, H = cfg_.heads, hd = cfg_.head_dim(), KS = cfg_.conv_kernel;
    const float eps = cfg_.rms_eps;
    block_scratch& S = scratch();   // a plain reference: the OpenMP threads below share the caller's scratch
    S.a.resize((size_t)n * D);
    S.t1.resize((size_t)n * D);
    S.big.resize((size_t)n * 2 * FF);
    S.g.resize((size_t)n * FF);

    auto ffn = [&](const std::vector<float>& nw, const linear& gu, const linear& down) {
        rms_norm(x, n, D, nw.data(), eps, S.a.data());
        I.mm(gu, S.a.data(), n, S.big.data());
#pragma omp parallel for num_threads(threads())
        for (int r = 0; r < n; r++) {
            const float* g = S.big.data() + (size_t)r * 2 * FF;
            float* h = S.g.data() + (size_t)r * FF;
            for (int i = 0; i < FF; i += 16)
                _mm512_storeu_ps(h + i, simd::round_bf16(_mm512_mul_ps(silu(_mm512_loadu_ps(g + i)), _mm512_loadu_ps(g + FF + i))));
        }
        I.mm(down, S.g.data(), n, S.t1.data());
        add_residual(x, S.t1.data(), (size_t)n * D, 0.5f);
    };

    auto t0 = clk::now();
    ffn(B.n_ff1, B.ff1_gu, B.ff1_down);
    I.t.ffn += since(t0);

    // self-attention
    t0 = clk::now();
    rms_norm(x, n, D, B.n_att.data(), eps, S.a.data());
    S.qkv.resize((size_t)n * 3 * D);
    I.mm(B.qkv, S.a.data(), n, S.qkv.data());
    I.rope(n, hd, cfg_.rope_theta);
    I.t.attn_mm += since(t0);
    t0 = clk::now();
    // per head: q_norm / k_norm over head_dim, then RoPE (cos, sin in bf16): rbf(rbf(x cos) + rbf(rotate_half(x) sin))
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < n; r++) {
        float* row = S.qkv.data() + (size_t)r * 3 * D;
        const float* cs = I.rope_cos.data() + (size_t)r * hd;
        const float* sn = I.rope_sin.data() + (size_t)r * hd;
        float tmp[128];
        for (int part = 0; part < 2; part++)
            for (int h = 0; h < H; h++) {
                float* xh = row + part * D + h * hd;
                rms_row(xh, hd, part ? B.k_norm.data() : B.q_norm.data(), eps, xh);
                for (int i = 0; i < hd; i++) tmp[i] = i < hd / 2 ? -xh[i + hd / 2] : xh[i - hd / 2];
                for (int i = 0; i < hd; i++) xh[i] = rbf(rbf(xh[i] * cs[i]) + rbf(tmp[i] * sn[i]));
            }
    }
    S.o.resize((size_t)n * D);
    if (I.f32_attention) {
        const int QB = 32, nq = (n + QB - 1) / QB;
        const float scale = 1.0f / std::sqrt((float)hd);
        const size_t RS = (size_t)3 * D;
#pragma omp parallel for num_threads(threads()) schedule(dynamic)
        for (int hq = 0; hq < H * nq; hq++) {
            thread_local std::vector<float> kt, s;
            const int h = hq / nq, b = hq % nq;
            const float* q = S.qkv.data() + h * hd;
            attention_head(q, q + D, q + 2 * D, RS, n, hd, scale, S.o.data() + h * hd, D, b * QB, std::min(n, (b + 1) * QB), kt, s);
        }
    } else {
        attention_bf16(S.qkv.data(), n, D, H, hd, S.o.data(), S.att);
    }
    I.t.attn += since(t0);
    t0 = clk::now();
    I.mm(B.o, S.o.data(), n, S.t1.data());
    add_residual(x, S.t1.data(), (size_t)n * D, 1.f);
    I.t.attn_mm += since(t0);

    // conv module: pointwise 768 -> 1536, GLU, depthwise k=9 'same', BatchNorm, SiLU, pointwise 768 -> 768
    t0 = clk::now();
    rms_norm(x, n, D, B.n_conv.data(), eps, S.a.data());
    I.mm(B.pw1, S.a.data(), n, S.big.data());
    float* glu = S.g.data();   // [n][D]
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < n; r++) {
        const float* p = S.big.data() + (size_t)r * 2 * D;
        for (int i = 0; i < D; i += 16)
            _mm512_storeu_ps(glu + (size_t)r * D + i, simd::round_bf16(_mm512_mul_ps(_mm512_loadu_ps(p + i), sigmoid(_mm512_loadu_ps(p + D + i)))));
    }
    float* dwo = S.a.data();
    const int pad = (KS - 1) / 2;
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < D; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < KS; k++) {
                const int t = r - pad + k;
                if (t < 0 || t >= n) continue;
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(glu + (size_t)t * D + c), _mm512_loadu_ps(B.dw_w.data() + (size_t)k * D + c), acc);
            }
            __m512 v = simd::round_bf16(_mm512_add_ps(acc, _mm512_loadu_ps(B.dw_b.data() + c)));
            v = simd::round_bf16(_mm512_fmadd_ps(v, _mm512_loadu_ps(B.bn_a.data() + c), _mm512_loadu_ps(B.bn_b.data() + c)));
            _mm512_storeu_ps(dwo + (size_t)r * D + c, silu(v));
        }
    }
    I.mm(B.pw2, dwo, n, S.t1.data());
    add_residual(x, S.t1.data(), (size_t)n * D, 1.f);
    I.t.conv += since(t0);

    t0 = clk::now();
    ffn(B.n_ff2, B.ff2_gu, B.ff2_down);
    I.t.ffn += since(t0);
}

void cohere_asr_encoder::final_norm(const float* x, int n, float* out) {
    rms_norm(x, n, cfg_.d_model, impl_->final_w.data(), cfg_.rms_eps, out);
}

void cohere_asr_encoder::encode(const float* mel, int frames, output& out, const std::vector<int>& keep_blocks, bool host) {
    struct host_scope {
        explicit host_scope(bool on) { tl_host = on; }
        ~host_scope() { tl_host = false; }
    } on_host(host && (impl_->host_copy || !impl_->gemm));
    Impl& I = *impl_;
    if (host && I.blocks_backend) throw std::runtime_error("cohere_asr_encoder: the blocks run on their backend (no host weights)");
    I.t = {};
    const int D = cfg_.d_model, n = cohere_asr_tokens(frames);
    out.tokens = n;
    std::vector<float> x((size_t)n * D);
    auto t0 = clk::now();
    subsample(mel, frames, x.data());
    I.t.sub = since(t0);
    out.keep.assign(keep_blocks.size(), {});
    if (I.blocks_backend) {
        if (n > I.blocks_backend->max_tokens())
            throw std::runtime_error("cohere_asr_encoder: " + std::to_string(n) + " tokens, more than the blocks backend takes");
        t0 = clk::now();
        I.blocks_backend->run(x.data(), n, 0, cfg_.layers - 1, keep_blocks, out.keep);
        I.t.blocks = since(t0);
    } else {
        for (int l = 0; l < cfg_.layers; l++) {
            block(l, x.data(), n);
            for (size_t k = 0; k < keep_blocks.size(); k++)
                if (keep_blocks[k] == l) out.keep[k] = x;
        }
    }
    out.enc.resize((size_t)n * D);
    t0 = clk::now();
    final_norm(x.data(), n, out.enc.data());
    I.t.other = since(t0);
}
