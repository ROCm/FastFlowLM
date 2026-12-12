// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_encoder.cpp
/// \brief Host implementation of the Parakeet-TDT encoder (see the header for the numerics contract).
#include "parakeet_tdt_encoder.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"
#include "parakeet_tdt_common.hpp"
#include "parakeet_tdt_gemm.hpp"

using namespace parakeet_tdt_cpu;

int parakeet_tdt_frames(int L) {
    for (int i = 0; i < 3; i++) L = L > 0 ? (L - 1) / 2 + 1 : 0;
    return L;
}

parakeet_tdt_encoder_config parakeet_tdt_encoder_config::load(const std::string& path) {
    parakeet_tdt_encoder_config c;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("parakeet_tdt: cannot open " + path);
    const nlohmann::json j = nlohmann::json::parse(in);
    const nlohmann::json e = j.contains("encoder_config") ? j["encoder_config"] : j;
    c.d_model = e.value("hidden_size", c.d_model);
    c.heads = e.value("num_attention_heads", c.heads);
    c.ffn_dim = e.value("intermediate_size", c.ffn_dim);
    c.layers = e.value("num_hidden_layers", c.layers);
    c.num_mel_bins = e.value("num_mel_bins", c.num_mel_bins);
    c.sub_channels = e.value("subsampling_conv_channels", c.sub_channels);
    c.conv_kernel = e.value("conv_kernel_size", c.conv_kernel);
    c.joint_dim = j.value("decoder_hidden_size", c.joint_dim);
    if (e.value("subsampling_factor", 8) != 8 || e.value("subsampling_conv_kernel_size", 3) != 3 ||
        e.value("subsampling_conv_stride", 2) != 2)
        throw std::runtime_error("parakeet_tdt: only dw_striding subsampling by 8 with 3x3 stride 2 convolutions");
    if (e.value("scale_input", false)) throw std::runtime_error("parakeet_tdt: scale_input (xscaling) is not supported");
    if (e.value("attention_bias", false) || e.value("convolution_bias", false))
        throw std::runtime_error("parakeet_tdt: attention / convolution biases are not supported");
    if (e.value("hidden_act", std::string("silu")) != "silu") throw std::runtime_error("parakeet_tdt: encoder activation must be silu");
    if (c.d_model % c.heads || c.head_dim() % 64 || c.num_mel_bins % 8 || c.sub_channels % 16 || c.d_model % 64)
        throw std::runtime_error("parakeet_tdt: unsupported encoder shape");
    return c;
}

namespace {

using clk = std::chrono::steady_clock;
inline double since(clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); }

/// y = (x - mean) / sqrt(var + eps) * w + b per row of D; mean and variance in double. y may be x.
void layer_norm(const float* x, int rows, int D, const float* w, const float* b, float eps, float* y) {
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < rows; r++) {
        const float* xr = x + (size_t)r * D;
        double s = 0;
        for (int i = 0; i < D; i++) s += xr[i];
        const double mean = s / D;
        double v = 0;
        for (int i = 0; i < D; i++) {
            const double d = xr[i] - mean;
            v += d * d;
        }
        const float rstd = (float)(1.0 / std::sqrt(v / D + eps));
        const __m512 vm = _mm512_set1_ps((float)mean), vr = _mm512_set1_ps(rstd);
        float* yr = y + (size_t)r * D;
        for (int i = 0; i < D; i += 16) {
            const __m512 n = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xr + i), vm), vr);
            _mm512_storeu_ps(yr + i, _mm512_fmadd_ps(n, _mm512_loadu_ps(w + i), _mm512_loadu_ps(b + i)));
        }
    }
}

/// x += scale * t (scale 0.5 or 1: the product is exact, so this is the reference's residual + scale * t)
void add_residual(float* x, const float* t, size_t n, float scale) {
    const __m512 s = _mm512_set1_ps(scale);
#pragma omp parallel for num_threads(threads())
    for (int64_t i = 0; i < (int64_t)n; i += 16)
        _mm512_storeu_ps(x + i, _mm512_fmadd_ps(_mm512_loadu_ps(t + i), s, _mm512_loadu_ps(x + i)));
}

void silu_inplace(float* x, size_t n) {
#pragma omp parallel for num_threads(threads())
    for (int64_t i = 0; i < (int64_t)n; i += 16) _mm512_storeu_ps(x + i, simd::silu(_mm512_loadu_ps(x + i)));
}

void relu_inplace(float* x, size_t n) {
#pragma omp parallel for num_threads(threads())
    for (int64_t i = 0; i < (int64_t)n; i += 16) _mm512_storeu_ps(x + i, _mm512_max_ps(_mm512_loadu_ps(x + i), _mm512_setzero_ps()));
}

/// depthwise 3x3 stride 2 pad 1 on NHWC [H][W][C] -> [(H+1)/2][(W+1)/2][C], plus bias; w [9][C]
void dw3x3s2(const float* in, int H, int W, int C, const float* w, const float* b, float* out) {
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
            _mm512_storeu_ps(out + (size_t)p * C + c, _mm512_add_ps(acc, _mm512_loadu_ps(b + c)));
        }
    }
}

/// [C][1][kh][kw] -> [kh * kw][C]
std::vector<float> taps_by_channel(const std::vector<float>& w, int C, int taps) {
    std::vector<float> r((size_t)taps * C);
    for (int c = 0; c < C; c++)
        for (int k = 0; k < taps; k++) r[(size_t)k * C + c] = w[(size_t)c * taps + k];
    return r;
}

template <class T>
T* grow(std::vector<T>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

}  // namespace

struct parakeet_tdt_encoder::Impl {
    timing t;

    struct conv_dw {
        std::vector<float> w, b;   // [9][C], [C]
    };
    std::vector<float> conv0_w, conv0_b;   // [9][C], [C]
    conv_dw dw[2];
    packed_bf16 pw[2];
    std::vector<float> pw_b[2];
    packed_bf16 sub_out;
    std::vector<float> sub_out_b;

    struct ln {
        std::vector<float> w, b;
    };
    struct block_w {
        ln n_ff1, n_att, n_conv, n_ff2, n_out;
        packed_bf16 ff1_1, ff1_2, ff2_1, ff2_2;
        packed_bf16 qkv, pos, o;
        std::vector<float> bias_u, bias_v;   // [heads][head_dim]
        packed_bf16 pw1, pw2;
        std::vector<float> dw_w;             // [K][D]
        std::vector<float> bn_a, bn_b;       // BatchNorm as y = x a + b
    };
    std::vector<block_w> blocks;
    packed_bf16 proj;
    std::vector<float> proj_b;

    // activations, reused between calls
    std::vector<float> a, big, t1, qkv, P, ctx, g;
    std::vector<float> kp, rp, vp;   // attention: K, R, V^T per head, packed
};

const parakeet_tdt_encoder::timing& parakeet_tdt_encoder::last_timing() const { return impl_->t; }

parakeet_tdt_encoder::parakeet_tdt_encoder(const safetensors_file& f, const parakeet_tdt_encoder_config& cfg) : cfg_(cfg) {
    impl_ = new Impl();
    Impl& I = *impl_;
    const int D = cfg_.d_model, C = cfg_.sub_channels, FF = cfg_.ffn_dim, KS = cfg_.conv_kernel;
    auto matrix = [&f](const std::string& name, int N, int K) {
        const st_tensor& t = f.get(name);
        if (t.numel() != (size_t)N * K) throw std::runtime_error("parakeet_tdt: " + name + " has the wrong size");
        return pack_bf16(t.bits(), K, N, K);
    };
    auto stacked = [&f](const std::vector<std::string>& names, int n, int K) {
        std::vector<uint16_t> bits;
        bits.reserve((size_t)names.size() * n * K);
        for (const auto& name : names) {
            const st_tensor& t = f.get(name);
            if (t.numel() != (size_t)n * K) throw std::runtime_error("parakeet_tdt: " + name + " has the wrong size");
            bits.insert(bits.end(), t.bits(), t.bits() + t.numel());
        }
        return pack_bf16(bits.data(), K, (int)names.size() * n, K);
    };
    const std::string s = "encoder.subsampling.";
    I.conv0_w = taps_by_channel(f.f32(s + "layers.0.weight"), C, 9);
    I.conv0_b = f.f32(s + "layers.0.bias");
    for (int i = 0; i < 2; i++) {
        const std::string dwn = s + "layers." + std::to_string(2 + 3 * i) + ".", pwn = s + "layers." + std::to_string(3 + 3 * i) + ".";
        I.dw[i].w = taps_by_channel(f.f32(dwn + "weight"), C, 9);
        I.dw[i].b = f.f32(dwn + "bias");
        I.pw[i] = matrix(pwn + "weight", C, C);
        I.pw_b[i] = f.f32(pwn + "bias");
    }
    I.sub_out = matrix(s + "linear.weight", D, C * (cfg_.num_mel_bins / 8));
    I.sub_out_b = f.f32(s + "linear.bias");

    I.blocks.resize(cfg_.layers);
    for (int l = 0; l < cfg_.layers; l++) {
        const std::string p = "encoder.layers." + std::to_string(l) + ".";
        Impl::block_w& B = I.blocks[l];
        auto norm = [&](const std::string& n) { return Impl::ln{f.f32(p + n + ".weight"), f.f32(p + n + ".bias")}; };
        B.n_ff1 = norm("norm_feed_forward1");
        B.n_att = norm("norm_self_att");
        B.n_conv = norm("norm_conv");
        B.n_ff2 = norm("norm_feed_forward2");
        B.n_out = norm("norm_out");
        B.ff1_1 = matrix(p + "feed_forward1.linear1.weight", FF, D);
        B.ff1_2 = matrix(p + "feed_forward1.linear2.weight", D, FF);
        B.ff2_1 = matrix(p + "feed_forward2.linear1.weight", FF, D);
        B.ff2_2 = matrix(p + "feed_forward2.linear2.weight", D, FF);
        const std::string a = p + "self_attn.";
        B.qkv = stacked({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, D, D);
        B.pos = matrix(a + "relative_k_proj.weight", D, D);
        B.o = matrix(a + "o_proj.weight", D, D);
        B.bias_u = f.f32(a + "bias_u");
        B.bias_v = f.f32(a + "bias_v");
        const std::string cv = p + "conv.";
        B.pw1 = matrix(cv + "pointwise_conv1.weight", 2 * D, D);
        B.pw2 = matrix(cv + "pointwise_conv2.weight", D, D);
        B.dw_w = taps_by_channel(f.f32(cv + "depthwise_conv.weight"), D, KS);
        const auto w = f.f32(cv + "norm.weight"), b = f.f32(cv + "norm.bias");
        const auto m = f.f32(cv + "norm.running_mean"), v = f.f32(cv + "norm.running_var");
        B.bn_a.resize(D);
        B.bn_b.resize(D);
        for (int c = 0; c < D; c++) {
            B.bn_a[c] = w[c] / std::sqrt(v[c] + cfg_.bn_eps);
            B.bn_b[c] = b[c] - m[c] * B.bn_a[c];
        }
    }
    I.proj = matrix("encoder_projector.weight", cfg_.joint_dim, D);
    I.proj_b = f.f32("encoder_projector.bias");
}

parakeet_tdt_encoder::~parakeet_tdt_encoder() { delete impl_; }

void parakeet_tdt_encoder::subsample(const float* mel, int frames, float* out) {
    Impl& I = *impl_;
    const int C = cfg_.sub_channels, F = cfg_.num_mel_bins;
    const int H1 = (frames + 1) / 2, W1 = (F + 1) / 2;
    std::vector<float> a((size_t)H1 * W1 * C);
#pragma omp parallel for num_threads(threads()) schedule(static)
    for (int p = 0; p < H1 * W1; p++) {
        const int ho = p / W1, wo = p % W1;
        float xin[9];
        for (int kh = 0; kh < 3; kh++)
            for (int kw = 0; kw < 3; kw++) {
                const int h = 2 * ho - 1 + kh, x = 2 * wo - 1 + kw;
                xin[kh * 3 + kw] = (h < 0 || h >= frames || x < 0 || x >= F) ? 0.f : mel[(size_t)h * F + x];
            }
        for (int c = 0; c < C; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < 9; k++) acc = _mm512_fmadd_ps(_mm512_set1_ps(xin[k]), _mm512_loadu_ps(I.conv0_w.data() + (size_t)k * C + c), acc);
            const __m512 v = _mm512_add_ps(acc, _mm512_loadu_ps(I.conv0_b.data() + c));
            _mm512_storeu_ps(a.data() + (size_t)p * C + c, _mm512_max_ps(v, _mm512_setzero_ps()));
        }
    }
    int H = H1, W = W1;
    std::vector<float> d;
    for (int i = 0; i < 2; i++) {
        const int Ho = (H + 1) / 2, Wo = (W + 1) / 2, rows = Ho * Wo;
        d.resize((size_t)rows * C);
        dw3x3s2(a.data(), H, W, C, I.dw[i].w.data(), I.dw[i].b.data(), d.data());
        a.resize((size_t)rows * C);
        gemm(d.data(), C, rows, I.pw[i], I.pw_b[i].data(), a.data(), C);
        relu_inplace(a.data(), (size_t)rows * C);
        H = Ho;
        W = Wo;
    }
    // [T][Fq][C] -> rows ordered (c, f), c-major (the reference's transpose(1, 2).reshape), then Linear -> d_model
    const int T = H, Fq = W, K = C * Fq;
    d.resize((size_t)T * K);
#pragma omp parallel for num_threads(threads())
    for (int t = 0; t < T; t++) {
        const float* r = a.data() + (size_t)t * Fq * C;
        float* o = d.data() + (size_t)t * K;
        for (int fq = 0; fq < Fq; fq++)
            for (int c = 0; c < C; c++) o[(size_t)c * Fq + fq] = r[(size_t)fq * C + c];
    }
    gemm(d.data(), K, T, I.sub_out, I.sub_out_b.data(), out, cfg_.d_model);
}

void parakeet_tdt_encoder::positions(int n, std::vector<float>& pe) const {
    const int D = cfg_.d_model, P = 2 * n - 1;
    pe.resize((size_t)P * D);
    std::vector<float> inv(D / 2);
    for (int i = 0; i < D / 2; i++) inv[i] = 1.0f / std::pow(cfg_.pos_base, (float)(2 * i) / (float)D);
#pragma omp parallel for num_threads(threads())
    for (int p = 0; p < P; p++) {
        const float pos = (float)(n - 1 - p);
        float* row = pe.data() + (size_t)p * D;
        for (int i = 0; i < D / 2; i++) {
            const float ang = pos * inv[i];
            row[2 * i] = (float)std::sin((double)ang);
            row[2 * i + 1] = (float)std::cos((double)ang);
        }
    }
}

namespace {

/// rel_pos attention: qkv [n][3 D] (q, k, v), R [2n - 1][D] (the position table through linear_pos), ctx [n][D].
/// score(i, j) = (q_i + u) . k_j * s + (q_i + v) . R[n - 1 - i + j] * s (the reference's rel_shift), softmax over j, times V.
void rel_attention(const float* qkv, const float* R, int n, int D, int H, const float* bias_u, const float* bias_v, float* ctx,
                   std::vector<float>& kp, std::vector<float>& rp, std::vector<float>& vp) {
    const int hd = D / H, P = 2 * n - 1;
    const int npk = round_up(n, PANEL), npr = round_up(P, PANEL);
    const float scale = 1.0f / std::sqrt((float)hd);
    float* kpp = grow(kp, (size_t)H * npk * hd);
    float* rpp = grow(rp, (size_t)H * npr * hd);
    float* vpp = grow(vp, (size_t)H * round_up(hd, PANEL) * n);
#pragma omp parallel for num_threads(threads())
    for (int h = 0; h < H; h++) {
        pack_f32(qkv + D + h * hd, (size_t)3 * D, n, hd, kpp + (size_t)h * npk * hd);
        pack_f32(R + h * hd, (size_t)D, P, hd, rpp + (size_t)h * npr * hd);
        pack_f32_t(qkv + 2 * D + h * hd, (size_t)3 * D, hd, n, vpp + (size_t)h * round_up(hd, PANEL) * n);
    }
    constexpr int QB = 32;
    const int nq = (n + QB - 1) / QB;
#pragma omp parallel for num_threads(threads()) schedule(dynamic)
    for (int task = 0; task < H * nq; task++) {
        static thread_local std::vector<float> qu, qv, sac, sbd, pr, o;
        const int h = task / nq, i0 = (task % nq) * QB, m = std::min(QB, n - i0);
        float* qup = grow(qu, (size_t)QB * hd);
        float* qvp = grow(qv, (size_t)QB * hd);
        for (int i = 0; i < m; i++) {
            const float* q = qkv + (size_t)(i0 + i) * 3 * D + h * hd;
            const float* u = bias_u + h * hd;
            const float* v = bias_v + h * hd;
            for (int d = 0; d < hd; d++) {
                qup[(size_t)i * hd + d] = q[d] + u[d];
                qvp[(size_t)i * hd + d] = q[d] + v[d];
            }
        }
        float* sacp = grow(sac, (size_t)QB * npk);
        gemm_f32_serial(qup, hd, m, kpp + (size_t)h * npk * hd, hd, 0, npk / PANEL, sacp, npk);
        // the position columns this block reads: n - 1 - i + j for i in [i0, i0 + m), j in [0, n)
        const int c_lo = n - i0 - m, c_hi = 2 * n - 2 - i0;
        const int pb0 = c_lo / PANEL, pb1 = c_hi / PANEL + 1, wbd = (pb1 - pb0) * PANEL;
        float* sbdp = grow(sbd, (size_t)QB * wbd);
        gemm_f32_serial(qvp, hd, m, rpp + (size_t)h * npr * hd, hd, pb0, pb1, sbdp, wbd);
        float* prp = grow(pr, (size_t)QB * npk);
        for (int i = 0; i < m; i++) {
            const float* ac = sacp + (size_t)i * npk;
            const float* bd = sbdp + (size_t)i * wbd + (n - 1 - (i0 + i) - pb0 * PANEL);
            float* p = prp + (size_t)i * npk;
            float mx = -INFINITY;
            for (int j = 0; j < n; j++) {
                const float a = ac[j] * scale;
                const float b = bd[j] * scale;
                p[j] = a + b;
                mx = std::max(mx, p[j]);
            }
            const __m512 vmx = _mm512_set1_ps(mx);
            __m512 sum = _mm512_setzero_ps();
            int j = 0;
            for (; j + 16 <= n; j += 16) {
                const __m512 e = simd::exp(_mm512_sub_ps(_mm512_loadu_ps(p + j), vmx));
                sum = _mm512_add_ps(sum, e);
                _mm512_storeu_ps(p + j, e);
            }
            if (j < n) {
                const __mmask16 k = (__mmask16)((1u << (n - j)) - 1);
                const __m512 e = _mm512_maskz_mov_ps(k, simd::exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(k, p + j), vmx)));
                sum = _mm512_add_ps(sum, e);
                _mm512_mask_storeu_ps(p + j, k, e);
            }
            const float total = _mm512_reduce_add_ps(sum);
            const __m512 vs = _mm512_set1_ps(total);
            for (j = 0; j + 16 <= n; j += 16) _mm512_storeu_ps(p + j, _mm512_div_ps(_mm512_loadu_ps(p + j), vs));
            for (; j < n; j++) p[j] /= total;
        }
        float* op = grow(o, (size_t)QB * round_up(hd, PANEL));
        gemm_f32_serial(prp, npk, m, vpp + (size_t)h * round_up(hd, PANEL) * n, n, 0, round_up(hd, PANEL) / PANEL, op, round_up(hd, PANEL));
        for (int i = 0; i < m; i++) std::memcpy(ctx + (size_t)(i0 + i) * D + h * hd, op + (size_t)i * round_up(hd, PANEL), sizeof(float) * hd);
    }
}

}  // namespace

void parakeet_tdt_encoder::block(int layer, float* x, int n, const float* pe) {
    Impl& I = *impl_;
    const Impl::block_w& B = I.blocks[layer];
    const int D = cfg_.d_model, FF = cfg_.ffn_dim, H = cfg_.heads, KS = cfg_.conv_kernel;
    const float eps = cfg_.ln_eps;
    float* a = grow(I.a, (size_t)n * D);
    float* t1 = grow(I.t1, (size_t)n * D);
    float* big = grow(I.big, (size_t)n * std::max(FF, 2 * D));
    float* g = grow(I.g, (size_t)n * D);

    auto ffn = [&](const Impl::ln& nw, const packed_bf16& w1, const packed_bf16& w2) {
        auto t0 = clk::now();
        layer_norm(x, n, D, nw.w.data(), nw.b.data(), eps, a);
        I.t.norm += since(t0);
        t0 = clk::now();
        gemm(a, D, n, w1, nullptr, big, FF);
        silu_inplace(big, (size_t)n * FF);
        gemm(big, FF, n, w2, nullptr, t1, D);
        I.t.ffn += since(t0);
        t0 = clk::now();
        add_residual(x, t1, (size_t)n * D, 0.5f);
        I.t.norm += since(t0);
    };

    ffn(B.n_ff1, B.ff1_1, B.ff1_2);

    auto t0 = clk::now();
    layer_norm(x, n, D, B.n_att.w.data(), B.n_att.b.data(), eps, a);
    I.t.norm += since(t0);
    t0 = clk::now();
    float* qkv = grow(I.qkv, (size_t)n * 3 * D);
    gemm(a, D, n, B.qkv, nullptr, qkv, 3 * D);
    float* R = grow(I.P, (size_t)(2 * n - 1) * D);
    gemm(pe, D, 2 * n - 1, B.pos, nullptr, R, D);
    I.t.attn_mm += since(t0);
    t0 = clk::now();
    float* ctx = grow(I.ctx, (size_t)n * D);
    rel_attention(qkv, R, n, D, H, B.bias_u.data(), B.bias_v.data(), ctx, I.kp, I.rp, I.vp);
    I.t.attn += since(t0);
    t0 = clk::now();
    gemm(ctx, D, n, B.o, nullptr, t1, D);
    I.t.attn_mm += since(t0);
    t0 = clk::now();
    add_residual(x, t1, (size_t)n * D, 1.f);
    layer_norm(x, n, D, B.n_conv.w.data(), B.n_conv.b.data(), eps, a);
    I.t.norm += since(t0);

    // conv module: pointwise D -> 2D, GLU, depthwise k 'same', BatchNorm, SiLU, pointwise D -> D
    t0 = clk::now();
    gemm(a, D, n, B.pw1, nullptr, big, 2 * D);
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < n; r++) {
        const float* p = big + (size_t)r * 2 * D;
        for (int i = 0; i < D; i += 16)
            _mm512_storeu_ps(g + (size_t)r * D + i, _mm512_mul_ps(_mm512_loadu_ps(p + i), simd::sigmoid(_mm512_loadu_ps(p + D + i))));
    }
    const int pad = (KS - 1) / 2;
#pragma omp parallel for num_threads(threads())
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < D; c += 16) {
            __m512 acc = _mm512_setzero_ps();
            for (int k = 0; k < KS; k++) {
                const int tt = r - pad + k;
                if (tt < 0 || tt >= n) continue;
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(g + (size_t)tt * D + c), _mm512_loadu_ps(B.dw_w.data() + (size_t)k * D + c), acc);
            }
            const __m512 v = _mm512_fmadd_ps(acc, _mm512_loadu_ps(B.bn_a.data() + c), _mm512_loadu_ps(B.bn_b.data() + c));
            _mm512_storeu_ps(a + (size_t)r * D + c, simd::silu(v));
        }
    }
    gemm(a, D, n, B.pw2, nullptr, t1, D);
    I.t.conv += since(t0);
    t0 = clk::now();
    add_residual(x, t1, (size_t)n * D, 1.f);
    I.t.norm += since(t0);

    ffn(B.n_ff2, B.ff2_1, B.ff2_2);

    t0 = clk::now();
    layer_norm(x, n, D, B.n_out.w.data(), B.n_out.b.data(), eps, x);
    I.t.norm += since(t0);
}

void parakeet_tdt_encoder::project(const float* x, int n, float* out) {
    Impl& I = *impl_;
    gemm(x, cfg_.d_model, n, I.proj, I.proj_b.data(), out, cfg_.joint_dim);
}

void parakeet_tdt_encoder::position_projection(int layer, const float* pe, int rows, float* R) {
    gemm(pe, cfg_.d_model, rows, impl_->blocks[layer].pos, nullptr, R, cfg_.d_model);
}

void parakeet_tdt_encoder::attention(int layer, const float* qkv, const float* R, int n, float* ctx) {
    Impl& I = *impl_;
    const Impl::block_w& B = I.blocks[layer];
    rel_attention(qkv, R, n, cfg_.d_model, cfg_.heads, B.bias_u.data(), B.bias_v.data(), ctx, I.kp, I.rp, I.vp);
}

void parakeet_tdt_encoder::encode(const float* mel, int frames, output& out, const std::vector<int>& keep_blocks) {
    Impl& I = *impl_;
    I.t = {};
    const int D = cfg_.d_model, n = parakeet_tdt_frames(frames);
    out.frames = n;
    out.keep.assign(keep_blocks.size(), {});
    out.joint_enc.assign((size_t)n * cfg_.joint_dim, 0.f);
    if (n == 0) return;
    std::vector<float> x((size_t)n * D);
    auto t0 = clk::now();
    subsample(mel, frames, x.data());
    I.t.sub = since(t0);
    auto keep = [&](int l) {
        for (size_t k = 0; k < keep_blocks.size(); k++)
            if (keep_blocks[k] == l) out.keep[k] = x;
    };
    keep(-1);
    std::vector<float> pe;
    t0 = clk::now();
    positions(n, pe);
    I.t.attn_mm += since(t0);
    for (int l = 0; l < cfg_.layers; l++) {
        block(l, x.data(), n, pe.data());
        keep(l);
    }
    t0 = clk::now();
    project(x.data(), n, out.joint_enc.data());
    I.t.proj = since(t0);
}
