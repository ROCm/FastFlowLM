// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_audio.cpp
/// \brief The audio encoder (d1o_audio, see d1o_audio.hpp).
#include "d1o_audio.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>

#include "d1o_simd.hpp"

using namespace d1o;
namespace simd = d1o_simd;

namespace {

constexpr int MIN_SAMPLES = 8000, MAX_SAMPLES = 30 * 16000;
constexpr int NFFT = 512, WIN = 400, HOP = 160, NMEL = 128, NBIN = NFFT / 2 + 1;
constexpr int CH = 256, D = 512, HEADS = 8, HD = 64, FF = 2048, KER = 9, OUT_DIM = 1024, RES = 512;
constexpr int F1 = 64, F2 = 32, F3 = 16;   // the mel's 128 bins after each stride-2 convolution
constexpr float EPS = 1e-5f;               // LayerNorm and BatchNorm
// relative positions: a clip has at most MAX_T rows, so i - j lies in [-(MAX_T - 1), MAX_T - 1]; position row R holds
// i - j = MAX_T - 1 - R. POS_PITCH leaves room past the last row for the 16-wide loads of a block's window (attention()):
// from R = MAX_T - nr (a block of nr rows from row 0), rounded-up Tp + nr - 1 wide.
constexpr int MAX_T = 375, NPOS = 2 * MAX_T - 1, POS_PITCH = 784;
static_assert(MAX_T + (MAX_T + 15) / 16 * 16 + 14 <= POS_PITCH, "row 0's block window of positions");
constexpr int ATT_RB = 4;   // attention query rows per block
// row pitches of a block's scores (>= Tp) and position window (>= Tp + ATT_RB - 1 rounded up): multiples of 16 floats,
// so every row stays 64-byte aligned for the aligned stores
constexpr int S_LD = (MAX_T + 15) / 16 * 16, W_LD = (S_LD + ATT_RB - 1 + 15) / 16 * 16;
constexpr double PI = 3.14159265358979323846;

/// rows after a stride-2, pad-1, size-3 convolution (upstream's length update)
int halve(int L) { return (L - 1) / 2 + 1; }

/// a 512-point complex FFT in double, in place (radix 2, decimation in time)
void fft512(double* re, double* im) {
    struct tab_t {
        int rev[NFFT];
        double c[NFFT / 2], s[NFFT / 2];   // e^(-2 pi i k / 512)
    };
    static const tab_t tab = [] {
        tab_t t{};
        for (int i = 0; i < NFFT; ++i) {
            int r = 0;
            for (int b = 0; b < 9; ++b) r |= ((i >> b) & 1) << (8 - b);
            t.rev[i] = r;
        }
        for (int k = 0; k < NFFT / 2; ++k) {
            t.c[k] = std::cos(2 * PI * k / NFFT);
            t.s[k] = -std::sin(2 * PI * k / NFFT);
        }
        return t;
    }();
    for (int i = 0; i < NFFT; ++i)
        if (i < tab.rev[i]) {
            std::swap(re[i], re[tab.rev[i]]);
            std::swap(im[i], im[tab.rev[i]]);
        }
    for (int len = 2; len <= NFFT; len <<= 1) {
        const int half = len / 2, step = NFFT / len;
        for (int i = 0; i < NFFT; i += len)
            for (int k = 0; k < half; ++k) {
                const double wr = tab.c[k * step], wi = tab.s[k * step];
                double* ar = re + i + k;
                double* ai = im + i + k;
                const double xr = ar[half] * wr - ai[half] * wi, xi = ar[half] * wi + ai[half] * wr;
                ar[half] = ar[0] - xr;
                ai[half] = ai[0] - xi;
                ar[0] += xr;
                ai[0] += xi;
            }
    }
}

/// librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, norm="slaney") as upstream computes it: float64, each weight
/// stored to float32, then scaled (in float64) and stored again
std::vector<float> slaney_filterbank() {
    const double f_sp = 200.0 / 3, min_log_hz = 1000.0, logstep = std::log(6.4) / 27.0, min_log_mel = min_log_hz / f_sp;
    auto hz_to_mel = [&](double f) { return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) / logstep : f / f_sp; };
    auto mel_to_hz = [&](double m) { return m >= min_log_mel ? min_log_hz * std::exp(logstep * (m - min_log_mel)) : f_sp * m; };
    const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(8000.0), step = (m1 - m0) / (NMEL + 1);
    std::vector<double> mel_f(NMEL + 2);
    for (int i = 0; i < NMEL + 2; ++i) mel_f[i] = mel_to_hz(i == NMEL + 1 ? m1 : i * step + m0);   // numpy's linspace
    const double val = 1.0 / (NFFT * (1.0 / 16000));   // numpy's rfftfreq
    std::vector<float> w((size_t)NMEL * NBIN);
    for (int i = 0; i < NMEL; ++i) {
        const double enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for (int k = 0; k < NBIN; ++k) {
            const double fk = k * val;
            const double lower = -(mel_f[i] - fk) / (mel_f[i + 1] - mel_f[i]), upper = (mel_f[i + 2] - fk) / (mel_f[i + 2] - mel_f[i + 1]);
            const float wk = (float)std::max(0.0, std::min(lower, upper));
            w[(size_t)i * NBIN + k] = (float)((double)wk * enorm);
        }
    }
    return w;
}

/// a weight's elements, bf16 -> fp32
std::vector<float> f32_of(const std::vector<uint16_t>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = from_bf16(v[i]);
    return f;
}

float* grow(std::vector<float>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
}

}  // namespace

int d1o_audio::rows(size_t n) {
    const int N = (int)std::clamp(n, (size_t)MIN_SAMPLES, (size_t)MAX_SAMPLES);
    return halve(halve(halve(N / HOP)));
}

d1o_audio::d1o_audio(st_file& st, int layers, d1o_gemm& gemm, const std::string& dump_dir, bool prof)
    : gemm_(gemm), dump_dir_(dump_dir), prof_(prof) {
    // Which products keep A in bf16 (exact_a, twice the rows): linear_out by default, as the trunk and the vision tower;
    // D1O_AEXACT=pw3,pw6,sub,ff1_1,ff1_2,qkv,out,pw1,pw2,ff2_1,ff2_2,ad1,ad2,res1,res2 (or none) for A/B runs.
    std::string exact = "out";
    // Which weights keep their own precision too (add_exact_weight: twice the NPU work): the subsampling and the conformer,
    // whose bfp16 rounding otherwise moves a few rows of a long clip a lot (weight bits matter there far more than A's).
    // Even bf16 is not enough there, so the package keeps these weights FP32, as the checkpoint has them; the adapter's
    // are bf16. D1O_AEXACT_W=<names as above> (or none) for A/B runs.
    std::string exact_w = "pw3,pw6,sub,ff1_1,ff1_2,qkv,out,pw1,pw2,ff2_1,ff2_2";
    if (const char* e = std::getenv("D1O_AEXACT")) exact = e;
    if (const char* e = std::getenv("D1O_AEXACT_W")) exact_w = e;
    auto listed = [](const std::string& list, const char* what) { return ("," + list + ",").find("," + std::string(what) + ",") != std::string::npos; };
    // names: the weight's tensors (their rows stacked); W: the weight in fp32, as the engine multiplies with it. Called only
    // when the package has no <name>.bfp16: package_d1_omni.py --bfp16 stores the encoded rows (W's transforms done), the
    // encoder's exact (bfp16 then rest, 2K / 8 * 9 B a row), the adapter's not.
    auto add = [&](const std::vector<std::string>& names, int N, int K, const float* b, const char* what,
                   const std::function<std::vector<float>()>& W) {
        const bool xa = listed(exact, what), xw = listed(exact_w, what);
        int id;
        if (st.has(names[0] + ".bfp16")) {
            if (xw != (names[0].rfind("audio.encoder.", 0) == 0))
                throw std::runtime_error("d1o_audio: D1O_AEXACT_W does not match the pre-encoded " + names[0]);
            std::vector<uint8_t> E;
            for (const auto& n : names) {
                const auto e = st.read<uint8_t>(n + ".bfp16", "U8", {N / (int)names.size(), (xw ? 2 * K : K) / 8 * 9});
                E.insert(E.end(), e.begin(), e.end());
            }
            id = xw ? gemm_.add_exact_weight_bfp16(E.data(), N, K, b, xa) : gemm_.add_weight_bfp16(E.data(), N, K, b, nullptr, xa);
        } else if (xw) {
            id = gemm_.add_exact_weight(W().data(), N, K, b, xa);
        } else {
            const auto Wf = W();
            std::vector<uint16_t> Wb(Wf.size());
            for (size_t i = 0; i < Wf.size(); ++i) Wb[i] = to_bf16(Wf[i]);
            id = gemm_.add_weight(Wb.data(), N, K, b, nullptr, xa);
        }
        width_[id] = N;
        if (xa) exact_.insert(id);
        return id;
    };
    auto linear = [&](const std::string& name, int N, int K, const char* what, float scale = 1.f) {
        auto b = st.read<float>(name + ".bias", "F32", {N});
        for (auto& x : b) x *= scale;   // a power of 2: exact
        return add({name + ".weight"}, N, K, b.data(), what, [&] {
            auto W = name.rfind("audio.encoder.", 0) == 0 ? st.read<float>(name + ".weight", "F32", {N, K})
                                                           : f32_of(st.read<uint16_t>(name + ".weight", "BF16", {N, K}));
            for (auto& w : W) w *= scale;
            return W;
        });
    };
    auto vec = [&](const std::string& name, int n) { return st.read<float>(name, "F32", {n}); };

    // front end: torch.hann_window(400, periodic=False) in float32, centred in the frame as torch.stft pads it
    window_.assign(NFFT, 0.0);
    for (int i = 0; i < WIN; ++i) window_[(NFFT - WIN) / 2 + i] = (float)(0.5 - 0.5 * std::cos(2 * PI * i / (WIN - 1)));
    fb_ = slaney_filterbank();
    for (int m = 0; m < NMEL; ++m) {
        int lo = 0, hi = NBIN;
        while (lo < NBIN && fb_[(size_t)m * NBIN + lo] == 0.f) ++lo;
        while (hi > lo && fb_[(size_t)m * NBIN + hi - 1] == 0.f) --hi;
        fb_lo_.push_back(lo);
        fb_hi_.push_back(hi);
    }

    // subsampling: the 3 x 3 convolutions to channels last; the pointwise ones and the output linear on the NPU
    const std::string pre = "audio.encoder.pre_encode.";
    auto conv3x3 = [&](int i, std::vector<float>& w, std::vector<float>& b) {
        const auto W = st.read<float>(pre + "conv." + std::to_string(i) + ".weight", "F32", {CH, 1, 3, 3});
        w.resize(9 * CH);
        for (int c = 0; c < CH; ++c)
            for (int tap = 0; tap < 9; ++tap) w[tap * CH + c] = W[c * 9 + tap];
        b = vec(pre + "conv." + std::to_string(i) + ".bias", CH);
    };
    conv3x3(0, c0_w_, c0_b_);
    conv3x3(2, c2_w_, c2_b_);
    conv3x3(5, c5_w_, c5_b_);
    auto pointwise = [&](int i, const char* what) {
        const std::string w = pre + "conv." + std::to_string(i) + ".weight";
        return add({w}, CH, CH, vec(pre + "conv." + std::to_string(i) + ".bias", CH).data(), what,
                   [&] { return st.read<float>(w, "F32", {CH, CH, 1, 1}); });
    };
    c3_ = pointwise(3, "pw3");
    c6_ = pointwise(6, "pw6");
    // upstream flattens (channel, frequency); the rows here are (frequency, channel): permute the weight's columns
    sub_out_ = add({pre + "out.weight"}, D, CH * F3, vec(pre + "out.bias", D).data(), "sub", [&] {
        const auto W = st.read<float>(pre + "out.weight", "F32", {D, CH * F3});
        std::vector<float> Wp(W.size());
        for (int n = 0; n < D; ++n)
            for (int c = 0; c < CH; ++c)
                for (int f = 0; f < F3; ++f) Wp[(size_t)n * CH * F3 + f * CH + c] = W[(size_t)n * CH * F3 + c * F3 + f];
        return Wp;
    });

    // relative position sinusoids (upstream's pos_emb, in float32), rows R = 0 .. NPOS - 1 for positions MAX_T - 1 - R
    std::vector<float> pe((size_t)NPOS * D);
    const float div_scale = (float)(-(std::log(10000.0) / D));
    for (int R = 0; R < NPOS; ++R)
        for (int i = 0; i < D / 2; ++i) {
            const float a = (float)(MAX_T - 1 - R) * std::exp((float)(2 * i) * div_scale);
            pe[(size_t)R * D + 2 * i] = std::sin(a);
            pe[(size_t)R * D + 2 * i + 1] = std::cos(a);
        }

    layers_.resize(layers);
    for (int l = 0; l < layers; ++l) {
        layer_t& L = layers_[l];
        const std::string p = "audio.encoder.layers." + std::to_string(l) + ".";
        L.ff1_nw = vec(p + "norm_feed_forward1.weight", D);
        L.ff1_nb = vec(p + "norm_feed_forward1.bias", D);
        L.att_nw = vec(p + "norm_self_att.weight", D);
        L.att_nb = vec(p + "norm_self_att.bias", D);
        L.conv_nw = vec(p + "norm_conv.weight", D);
        L.conv_nb = vec(p + "norm_conv.bias", D);
        L.ff2_nw = vec(p + "norm_feed_forward2.weight", D);
        L.ff2_nb = vec(p + "norm_feed_forward2.bias", D);
        L.out_nw = vec(p + "norm_out.weight", D);
        L.out_nb = vec(p + "norm_out.bias", D);
        // x + 0.5 FF(x): the 0.5 goes into linear2
        L.ff1_1 = linear(p + "feed_forward1.linear1", FF, D, "ff1_1");
        L.ff1_2 = linear(p + "feed_forward1.linear2", D, FF, "ff1_2", 0.5f);
        L.ff2_1 = linear(p + "feed_forward2.linear1", FF, D, "ff2_1");
        L.ff2_2 = linear(p + "feed_forward2.linear2", D, FF, "ff2_2", 0.5f);
        {
            std::vector<std::string> names;
            std::vector<float> b;
            for (const char* m : {"linear_q", "linear_k", "linear_v"}) {
                names.push_back(p + "self_attn." + m + ".weight");
                const auto bm = vec(p + "self_attn." + m + ".bias", D);
                b.insert(b.end(), bm.begin(), bm.end());
            }
            L.qkv = add(names, 3 * D, D, b.data(), "qkv", [&] {
                std::vector<float> w;
                for (const auto& n : names) {
                    const auto wm = st.read<float>(n, "F32", {D, D});
                    w.insert(w.end(), wm.begin(), wm.end());
                }
                return w;
            });
        }
        L.out = linear(p + "self_attn.linear_out", D, D, "out");
        L.u = st.read<float>(p + "self_attn.pos_bias_u", "F32", {HEADS, HD});
        L.v = st.read<float>(p + "self_attn.pos_bias_v", "F32", {HEADS, HD});
        {   // linear_pos (no bias) of every relative position, once, in fp32; kept per head, transposed: [h][d][R]
            const auto W = st.read<float>(p + "self_attn.linear_pos.weight", "F32", {D, D});
            L.pos_t.assign((size_t)D * POS_PITCH, 0.f);
#pragma omp parallel for num_threads(simd::threads())
            for (int R = 0; R < NPOS; ++R)
                for (int n = 0; n < D; ++n) {
                    __m512 acc = _mm512_setzero_ps();
                    for (int k = 0; k < D; k += 16)
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(&pe[(size_t)R * D + k]), _mm512_loadu_ps(&W[(size_t)n * D + k]), acc);
                    L.pos_t[(size_t)n * POS_PITCH + R] = simd::hsum(acc);
                }
        }
        {
            const std::string w1 = p + "conv.pointwise_conv1.weight", w2 = p + "conv.pointwise_conv2.weight";
            L.pw1 = add({w1}, 2 * D, D, vec(p + "conv.pointwise_conv1.bias", 2 * D).data(), "pw1",
                        [&] { return st.read<float>(w1, "F32", {2 * D, D, 1}); });
            L.pw2 = add({w2}, D, D, vec(p + "conv.pointwise_conv2.bias", D).data(), "pw2",
                        [&] { return st.read<float>(w2, "F32", {D, D, 1}); });
        }
        {   // the depthwise convolution, then BatchNorm (eval): one per-channel affine, folded into its taps and bias
            const auto W = st.read<float>(p + "conv.depthwise_conv.weight", "F32", {D, 1, KER});
            const auto b = vec(p + "conv.depthwise_conv.bias", D), g = vec(p + "conv.batch_norm.weight", D),
                       beta = vec(p + "conv.batch_norm.bias", D), mean = vec(p + "conv.batch_norm.running_mean", D),
                       var = vec(p + "conv.batch_norm.running_var", D);
            L.dw_w.resize((size_t)KER * D);
            L.dw_b.resize(D);
            for (int c = 0; c < D; ++c) {
                const double s = g[c] / std::sqrt((double)var[c] + EPS);
                for (int k = 0; k < KER; ++k) L.dw_w[(size_t)k * D + c] = (float)(W[(size_t)c * KER + k] * s);
                L.dw_b[c] = (float)((b[c] - (double)mean[c]) * s + beta[c]);
            }
        }
    }
    ad_nw_ = vec("audio.adapter.norm.weight", D);
    ad_nb_ = vec("audio.adapter.norm.bias", D);
    ad1_ = linear("audio.adapter.linear_1", OUT_DIM, D, "ad1");
    ad2_ = linear("audio.adapter.linear_2", OUT_DIM, OUT_DIM, "ad2");
    res_nw_ = vec("audio.residual.ln.weight", OUT_DIM);
    res_nb_ = vec("audio.residual.ln.bias", OUT_DIM);
    res1_ = linear("audio.residual.down", RES, OUT_DIM, "res1");
    res2_ = linear("audio.residual.up", OUT_DIM, RES, "res2");
}

/// NeMo's FilterbankFeatures (eval): preemphasis 0.97, |STFT|^2 (hann 400 in a 512-point frame, hop 160, zero-padded
/// centre), Slaney mel, log(x + 2^-24), then each feature normalised over the clip's frames (std with N - 1, + 1e-5).
/// The FFT and the sums run in double; upstream's float32 differs from them by its own rounding only.
void d1o_audio::mel(const float* x, int n, float* out) const {
    const int frames = n / HOP;
    std::vector<float> y(n);
    y[0] = x[0];
    for (int i = 1; i < n; ++i) y[i] = x[i] - 0.97f * x[i - 1];
#pragma omp parallel for num_threads(simd::threads()) schedule(static)
    for (int t = 0; t < frames; ++t) {
        double re[NFFT], im[NFFT], pw[NBIN];
        for (int k = 0; k < NFFT; ++k) {
            const int s = t * HOP - NFFT / 2 + k;
            re[k] = s >= 0 && s < n ? y[s] * window_[k] : 0.0;
            im[k] = 0.0;
        }
        fft512(re, im);
        for (int k = 0; k < NBIN; ++k) pw[k] = re[k] * re[k] + im[k] * im[k];
        for (int m = 0; m < NMEL; ++m) {
            double acc = 0;
            for (int k = fb_lo_[m]; k < fb_hi_[m]; ++k) acc += fb_[(size_t)m * NBIN + k] * pw[k];
            out[(size_t)t * NMEL + m] = (float)std::log(acc + std::ldexp(1.0, -24));
        }
    }
#pragma omp parallel for num_threads(simd::threads())
    for (int m = 0; m < NMEL; ++m) {
        double mean = 0, ss = 0;
        for (int t = 0; t < frames; ++t) mean += out[(size_t)t * NMEL + m];
        mean /= frames;
        for (int t = 0; t < frames; ++t) ss += (out[(size_t)t * NMEL + m] - mean) * (out[(size_t)t * NMEL + m] - mean);
        const double std = std::sqrt(ss / (frames - 1.0)) + 1e-5;
        for (int t = 0; t < frames; ++t) out[(size_t)t * NMEL + m] = (float)((out[(size_t)t * NMEL + m] - mean) / std);
    }
}

/// ConvSubsampling on the clip's valid frames: rows past a stage's length are zero (upstream's time masks), which the
/// convolutions here read as their zero padding. Activations are channels last: [time][frequency][256].
int d1o_audio::subsample(const float* mel, int L0) {
    const int L1 = halve(L0), L2 = halve(L1), L3 = halve(L2);
    // conv0 (1 -> 256, 3 x 3, stride 2) + ReLU, then the depthwise conv2 (3 x 3, stride 2): each output row of conv2
    // reads 3 rows of conv0, made per row in a thread's buffer (a row is shared with the next: 1.5x conv0's work)
    float* a1 = grow(a1_, (size_t)L2 * F2 * CH);
#pragma omp parallel num_threads(simd::threads())
    {
        std::vector<float> rows0((size_t)3 * F1 * CH);
#pragma omp for schedule(static)
        for (int t2 = 0; t2 < L2; ++t2) {
            for (int a = 0; a < 3; ++a) {
                const int t1 = 2 * t2 + a - 1;
                float* r = &rows0[(size_t)a * F1 * CH];
                if (t1 < 0 || t1 >= L1) {
                    std::memset(r, 0, (size_t)F1 * CH * sizeof(float));
                    continue;
                }
                for (int f = 0; f < F1; ++f) {
                    float in[9];
                    for (int u = 0; u < 3; ++u)
                        for (int v = 0; v < 3; ++v) {
                            const int t0 = 2 * t1 + u - 1, f0 = 2 * f + v - 1;
                            in[u * 3 + v] = t0 >= 0 && t0 < L0 && f0 >= 0 && f0 < NMEL ? mel[(size_t)t0 * NMEL + f0] : 0.f;
                        }
                    for (int c = 0; c < CH; c += 16) {
                        __m512 acc = _mm512_loadu_ps(&c0_b_[c]);
                        for (int tap = 0; tap < 9; ++tap) acc = _mm512_fmadd_ps(_mm512_set1_ps(in[tap]), _mm512_loadu_ps(&c0_w_[tap * CH + c]), acc);
                        _mm512_storeu_ps(r + (size_t)f * CH + c, _mm512_max_ps(acc, _mm512_setzero_ps()));
                    }
                }
            }
            for (int f = 0; f < F2; ++f)
                for (int c = 0; c < CH; c += 16) {
                    __m512 acc = _mm512_loadu_ps(&c2_b_[c]);
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b) {
                            const int f1 = 2 * f + b - 1;
                            if (f1 < 0 || f1 >= F1) continue;
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(&c2_w_[(a * 3 + b) * CH + c]), _mm512_loadu_ps(&rows0[((size_t)a * F1 + f1) * CH + c]), acc);
                        }
                    _mm512_storeu_ps(a1 + ((size_t)t2 * F2 + f) * CH + c, acc);
                }
        }
    }
    // conv3 (pointwise) + ReLU
    float* a2 = grow(a2_, (size_t)L2 * F2 * CH);
    gemm_.run(a1, CH, L2 * F2, {{c3_, a2, CH, d1o_gemm::epi::relu}});
    // conv5 (depthwise 3 x 3, stride 2)
    float* a3 = grow(a3_, (size_t)L3 * F3 * CH);
#pragma omp parallel for num_threads(simd::threads()) schedule(static)
    for (int t = 0; t < L3; ++t)
        for (int f = 0; f < F3; ++f)
            for (int c = 0; c < CH; c += 16) {
                __m512 acc = _mm512_loadu_ps(&c5_b_[c]);
                for (int a = 0; a < 3; ++a) {
                    const int t2 = 2 * t + a - 1;
                    if (t2 < 0 || t2 >= L2) continue;
                    for (int b = 0; b < 3; ++b) {
                        const int f2 = 2 * f + b - 1;
                        if (f2 < 0 || f2 >= F2) continue;
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(&c5_w_[(a * 3 + b) * CH + c]), _mm512_loadu_ps(a2 + ((size_t)t2 * F2 + f2) * CH + c), acc);
                    }
                }
                _mm512_storeu_ps(a3 + ((size_t)t * F3 + f) * CH + c, acc);
            }
    // conv6 (pointwise) + ReLU, then the linear of each row's 16 x 256
    float* a4 = grow(a4_, (size_t)L3 * F3 * CH);
    gemm_.run(a3, CH, L3 * F3, {{c6_, a4, CH, d1o_gemm::epi::relu}});
    gemm_.run(a4, F3 * CH, L3, {{sub_out_, grow(x_, (size_t)L3 * D), D}});
    return L3;
}

namespace {

/// out[r][m] = sum over d of a[r][d] B[d * ldb + m] for the ATT_RB rows of a and m < n (n a multiple of 16), each sum
/// in d order. The rows share every load of B (64 columns in 16 accumulators): one load per 4 FMAs, not one per FMA.
void rows_times(const float (*a)[HD], const float* B, int ldb, int n, float* out, int ldo) {
    int m = 0;
    for (; m + 64 <= n; m += 64) {
        __m512 acc[ATT_RB][4];
        for (int r = 0; r < ATT_RB; ++r)
            for (int c = 0; c < 4; ++c) acc[r][c] = _mm512_setzero_ps();
        for (int d = 0; d < HD; ++d) {
            __m512 b[4];
            for (int c = 0; c < 4; ++c) b[c] = _mm512_loadu_ps(B + (size_t)d * ldb + m + 16 * c);
            for (int r = 0; r < ATT_RB; ++r) {
                const __m512 x = _mm512_set1_ps(a[r][d]);
                for (int c = 0; c < 4; ++c) acc[r][c] = _mm512_fmadd_ps(x, b[c], acc[r][c]);
            }
        }
        for (int r = 0; r < ATT_RB; ++r)
            for (int c = 0; c < 4; ++c) _mm512_store_ps(out + (size_t)r * ldo + m + 16 * c, acc[r][c]);
    }
    for (; m < n; m += 16) {
        __m512 acc[ATT_RB];
        for (int r = 0; r < ATT_RB; ++r) acc[r] = _mm512_setzero_ps();
        for (int d = 0; d < HD; ++d) {
            const __m512 b = _mm512_loadu_ps(B + (size_t)d * ldb + m);
            for (int r = 0; r < ATT_RB; ++r) acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(a[r][d]), b, acc[r]);
        }
        for (int r = 0; r < ATT_RB; ++r) _mm512_store_ps(out + (size_t)r * ldo + m, acc[r]);
    }
}

}  // namespace

/// Transformer-XL attention of one layer: score(i, j) = ((q_i + u) k_j + (q_i + v) p_(i - j)) / 8 per head, softmax over
/// j, times V. p of relative position i - j is row R = MAX_T - 1 - i + j of pos_t, so a row's position terms are one
/// contiguous run of R (K is transposed to [h][d][j] to match). Query rows go in blocks of ATT_RB that share every key,
/// position and value load; row i + 1's run of R starts one before row i's, so the block computes one window from its
/// last row's start and each row reads it at its own offset.
void d1o_audio::attention(const layer_t& L, const float* qkv, int T, float* o) const {
    const int Tp = (T + 15) / 16 * 16, blocks = (T + ATT_RB - 1) / ATT_RB;
    std::vector<float> kt((size_t)HEADS * HD * Tp, 0.f);
#pragma omp parallel for num_threads(simd::threads())
    for (int hd = 0; hd < HEADS * HD; ++hd)
        for (int j = 0; j < T; ++j) kt[(size_t)hd * Tp + j] = qkv[(size_t)j * 3 * D + D + hd];
    // dynamic: the cores differ in speed (and other work may share them); 8 heads x ~94 blocks are plenty of items
#pragma omp parallel for collapse(2) num_threads(simd::threads()) schedule(dynamic, 2)
    for (int h = 0; h < HEADS; ++h)
        for (int b = 0; b < blocks; ++b) {
            const int i0 = b * ATT_RB, nr = std::min(ATT_RB, T - i0);
            alignas(64) float s[ATT_RB][S_LD];   // scores, then probabilities
            alignas(64) float w[ATT_RB][W_LD];   // the block's window of position terms
            float qu[ATT_RB][HD], qv[ATT_RB][HD];
            for (int r = 0; r < ATT_RB; ++r)
                for (int d = 0; d < HD; ++d) {   // rows past the clip repeat its last row (computed, never stored)
                    const float q = qkv[(size_t)(i0 + std::min(r, nr - 1)) * 3 * D + h * HD + d];
                    qu[r][d] = q + L.u[h * HD + d];
                    qv[r][d] = q + L.v[h * HD + d];
                }
            rows_times(qu, &kt[(size_t)h * HD * Tp], Tp, Tp, &s[0][0], S_LD);
            // row r's R run starts at MAX_T - 1 - (i0 + r): (nr - 1 - r) past the window's start, the last row's
            const int wn = (Tp + nr - 1 + 15) / 16 * 16;
            rows_times(qv, &L.pos_t[(size_t)h * HD * POS_PITCH + (MAX_T - 1 - (i0 + nr - 1))], POS_PITCH, wn, &w[0][0], W_LD);
            float inv[ATT_RB] = {};
            for (int r = 0; r < ATT_RB; ++r) {
                if (r >= nr) {
                    std::memset(s[r], 0, sizeof(s[r]));
                    continue;
                }
                for (int j = 0; j < Tp; j += 16)
                    _mm512_store_ps(s[r] + j, _mm512_mul_ps(_mm512_add_ps(_mm512_load_ps(s[r] + j), _mm512_loadu_ps(w[r] + j + nr - 1 - r)),
                                                            _mm512_set1_ps(0.125f)));
                float mx = s[r][0];   // (no -inf seed: built with -ffast-math)
                for (int jj = 1; jj < T; ++jj) mx = std::max(mx, s[r][jj]);
                __m512 sum = _mm512_setzero_ps();
                for (int jj = 0; jj < Tp; jj += 16) {
                    __m512 e = simd::exp(_mm512_sub_ps(_mm512_load_ps(s[r] + jj), _mm512_set1_ps(mx)));
                    if (jj + 16 > T) e = _mm512_maskz_mov_ps((__mmask16)((1u << (T - jj)) - 1), e);   // the padding columns
                    _mm512_store_ps(s[r] + jj, e);
                    sum = _mm512_add_ps(sum, e);
                }
                inv[r] = 1.f / simd::hsum(sum);
            }
            __m512 acc[ATT_RB][HD / 16];
            for (int r = 0; r < ATT_RB; ++r)
                for (int c = 0; c < HD / 16; ++c) acc[r][c] = _mm512_setzero_ps();
            for (int jj = 0; jj < T; ++jj) {
                const float* v = qkv + (size_t)jj * 3 * D + 2 * D + h * HD;
                __m512 vv[HD / 16];
                for (int c = 0; c < HD / 16; ++c) vv[c] = _mm512_loadu_ps(v + 16 * c);
                for (int r = 0; r < ATT_RB; ++r) {
                    const __m512 a = _mm512_set1_ps(s[r][jj]);
                    for (int c = 0; c < HD / 16; ++c) acc[r][c] = _mm512_fmadd_ps(a, vv[c], acc[r][c]);
                }
            }
            for (int r = 0; r < nr; ++r)
                for (int c = 0; c < HD / 16; ++c) _mm512_storeu_ps(o + (size_t)(i0 + r) * D + h * HD + 16 * c, _mm512_mul_ps(acc[r][c], _mm512_set1_ps(inv[r])));
        }
}

void d1o_audio::mlp(const float* A, int lda, int M, int w1, d1o_gemm::epi act, int w2, float* C, int ldc) {
    if (!exact_.count(w2)) {
        gemm_.run_mlp(A, lda, M, w1, act, w2, C, ldc);
        return;
    }
    const int N = width_.at(w1);
    float* hid = grow(hid_, (size_t)M * N);
    gemm_.run(A, lda, M, {{w1, hid, N, act}});
    gemm_.run(hid, N, M, {{w2, C, ldc, d1o_gemm::epi::add}});
}

std::vector<float> d1o_audio::encode(const float* pcm, size_t n_in) {
    std::map<std::string, double> stage;
    auto t = clk::now();
    auto lap = [&](const char* name) {
        if (prof_) stage[name] += ms_since(t);
        t = clk::now();
    };
    auto dump = [&](const char* name, const float* p, size_t n) {
        if (!dump_dir_.empty()) std::ofstream(dump_dir_ + "/" + name + ".f32", std::ios::binary).write((const char*)p, (std::streamsize)(n * 4));
    };
    auto layernorm_rows = [](const float* x, int M, const std::vector<float>& w, const std::vector<float>& b, float* y) {
        const int n = (int)w.size();
#pragma omp parallel for num_threads(simd::threads())
        for (int r = 0; r < M; ++r) layernorm(x + (size_t)r * n, w.data(), b.data(), EPS, y + (size_t)r * n, n);
    };

    // upstream's waveform(): cut to 30 s, zero-padded to 0.5 s
    const int N = (int)std::min(n_in, (size_t)MAX_SAMPLES);
    std::vector<float> wav(std::max(N, MIN_SAMPLES), 0.f);
    std::memcpy(wav.data(), pcm, (size_t)N * sizeof(float));
    const int frames = (int)wav.size() / HOP;
    std::vector<float> feats((size_t)frames * NMEL);
    mel(wav.data(), (int)wav.size(), feats.data());
    dump("audio_mel", feats.data(), feats.size());
    lap("audio mel");

    const int T = subsample(feats.data(), frames);
    float* x = x_.data();
    dump("audio_pre", x, (size_t)T * D);
    lap("audio subsample");

    float* xs = grow(xs_, (size_t)T * D);
    float* qkv = grow(qkv_, (size_t)T * 3 * D);
    float* o = grow(o_, (size_t)T * D);
    float* g = grow(g_, (size_t)T * 2 * D);
    for (const layer_t& L : layers_) {
        layernorm_rows(x, T, L.ff1_nw, L.ff1_nb, xs);
        lap("audio host");
        mlp(xs, D, T, L.ff1_1, d1o_gemm::epi::silu, L.ff1_2, x, D);
        lap("audio gemm");
        layernorm_rows(x, T, L.att_nw, L.att_nb, xs);
        lap("audio host");
        gemm_.run(xs, D, T, {{L.qkv, qkv, 3 * D}});
        lap("audio gemm");
        attention(L, qkv, T, o);
        lap("audio attn");
        gemm_.run(o, D, T, {{L.out, x, D, d1o_gemm::epi::add}});
        lap("audio gemm");
        layernorm_rows(x, T, L.conv_nw, L.conv_nb, xs);
        lap("audio host");
        gemm_.run(xs, D, T, {{L.pw1, g, 2 * D}});
        lap("audio gemm");
        // GLU, then the depthwise convolution (zero padding 4 each side, BatchNorm folded), then SiLU: into xs
#pragma omp parallel for num_threads(simd::threads())
        for (int r = 0; r < T; ++r)
            for (int c = 0; c < D; c += 16) {
                const __m512 a = _mm512_loadu_ps(g + (size_t)r * 2 * D + c), b = _mm512_loadu_ps(g + (size_t)r * 2 * D + D + c);
                _mm512_storeu_ps(o + (size_t)r * D + c, _mm512_div_ps(a, _mm512_add_ps(_mm512_set1_ps(1.f), simd::exp(_mm512_sub_ps(_mm512_setzero_ps(), b)))));
            }
#pragma omp parallel for num_threads(simd::threads())
        for (int r = 0; r < T; ++r)
            for (int c = 0; c < D; c += 16) {
                __m512 acc = _mm512_loadu_ps(&L.dw_b[c]);
                for (int k = 0; k < KER; ++k) {
                    const int rr = r + k - KER / 2;
                    if (rr >= 0 && rr < T) acc = _mm512_fmadd_ps(_mm512_loadu_ps(&L.dw_w[(size_t)k * D + c]), _mm512_loadu_ps(o + (size_t)rr * D + c), acc);
                }
                _mm512_storeu_ps(xs + (size_t)r * D + c, simd::silu(acc));
            }
        lap("audio host");
        gemm_.run(xs, D, T, {{L.pw2, x, D, d1o_gemm::epi::add}});
        lap("audio gemm");
        layernorm_rows(x, T, L.ff2_nw, L.ff2_nb, xs);
        lap("audio host");
        mlp(xs, D, T, L.ff2_1, d1o_gemm::epi::silu, L.ff2_2, x, D);
        lap("audio gemm");
        layernorm_rows(x, T, L.out_nw, L.out_nb, x);
        lap("audio host");
        dump(("audio_l" + std::to_string(&L - layers_.data())).c_str(), x, (size_t)T * D);
    }
    dump("audio_enc", x, (size_t)T * D);

    // adapter (LN -> linear -> GELU -> linear), then the residual (x + up(GELU(down(LN x))))
    std::vector<float> out((size_t)T * OUT_DIM, 0.f);   // mlp adds into it
    layernorm_rows(x, T, ad_nw_, ad_nb_, xs);
    lap("audio host");
    mlp(xs, D, T, ad1_, d1o_gemm::epi::gelu_erf, ad2_, out.data(), OUT_DIM);
    lap("audio gemm");
    float* rs = grow(g_, (size_t)T * OUT_DIM);
    layernorm_rows(out.data(), T, res_nw_, res_nb_, rs);
    lap("audio host");
    mlp(rs, OUT_DIM, T, res1_, d1o_gemm::epi::gelu_erf, res2_, out.data(), OUT_DIM);
    lap("audio gemm");
    dump("audio_prefix", out.data(), out.size());
    if (prof_) {
        double total = 0;
        for (const auto& [name, ms] : stage) total += ms;
        std::fprintf(stderr, "[d1o] audio %zu samples -> %d rows: %.2f ms\n", n_in, T, total);
        for (const auto& [name, ms] : stage) std::fprintf(stderr, "[d1o]   %-22s %8.2f ms\n", name.c_str(), ms);
    }
    return out;
}
