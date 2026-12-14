// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_audio.hpp
/// \brief the host front end of the d1 audio encoder: the feature extractor's log-mel (16 kHz, n_fft 400, hop 160,
///        periodic Hann, no centering, 128 Slaney mel bins over 0..8000 Hz, log10 floored at -12, (x + 4) / 4) and
///        the downsampler's convolutions (conv_in 3 x 3 s2 + SiLU, depthwise conv_mid s2, 1 x 1 lin_mid + SiLU,
///        depthwise conv_end s2, 1 x 1 lin_end + SiLU), fp32, channel-last, over tiles of output tokens with their
///        halos. lin_out (4096 -> 768) runs on the NPU.
#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace d1_audio {

constexpr int RATE = 16000, N_FFT = 400, HOP = 160, BINS = N_FFT / 2 + 1, MELS = 128;
constexpr double PI = 3.14159265358979323846;
constexpr int CH = 256;                    // downsampler channels
constexpr int H1 = MELS / 2, H2 = H1 / 2, H3 = H2 / 2;   // mel axis after each stride-2 conv: 64, 32, 16
constexpr int FEAT = CH * H3;              // lin_out's input: 4096, ordered (h3, channel) here

/// samples after the extractor's padding: 400, then whole hops
inline long long padded(long long n) { return n < N_FFT ? N_FFT : N_FFT + (n - N_FFT + HOP - 1) / HOP * HOP; }
inline int frames(long long n) { return (int)(1 + (padded(n) - N_FFT) / HOP); }
/// the encoder's tokens: three stride-2 convolutions over the frames
inline int tokens(long long n) { return (frames(n) + 7) / 8; }

/// transformers' mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney"): [BINS][MELS]
inline std::vector<float> mel_filters() {
    const double min_log_hz = 1000.0, min_log_mel = 15.0, logstep = 27.0 / std::log(6.4);
    auto hz_to_mel = [&](double f) { return f >= min_log_hz ? min_log_mel + std::log(f / min_log_hz) * logstep : 3.0 * f / 200.0; };
    auto mel_to_hz = [&](double m) { return m >= min_log_mel ? min_log_hz * std::exp((m - min_log_mel) / logstep) : 200.0 * m / 3.0; };
    const double m0 = hz_to_mel(0.0), m1 = hz_to_mel(8000.0);
    std::vector<double> f(MELS + 2);
    for (int i = 0; i < MELS + 2; i++) f[i] = mel_to_hz(m0 + (m1 - m0) * i / (MELS + 1));
    std::vector<float> fb((size_t)BINS * MELS);
    for (int k = 0; k < BINS; k++) {
        const double fk = 8000.0 * k / (BINS - 1);
        for (int m = 0; m < MELS; m++) {
            const double down = (fk - f[m]) / (f[m + 1] - f[m]), up = (f[m + 2] - fk) / (f[m + 2] - f[m + 1]);
            const double v = std::max(0.0, std::min(down, up)) * 2.0 / (f[m + 2] - f[m]);
            fb[(size_t)k * MELS + m] = (float)v;
        }
    }
    return fb;
}

/// log-mel of a 16 kHz clip: [MELS][frames]
inline std::vector<float> log_mel(const float* wave, long long n, int threads) {
    static const std::vector<float> fb = mel_filters();
    static const std::vector<float> basis = [] {   // [N_FFT][2 BINS]: Hann x cos, Hann x -sin
        std::vector<float> b((size_t)N_FFT * 2 * BINS);
        for (int i = 0; i < N_FFT; i++) {
            const double w = 0.5 - 0.5 * std::cos(2.0 * PI * i / N_FFT);
            for (int k = 0; k < BINS; k++) {
                const double a = 2.0 * PI * (double)((long long)i * k % N_FFT) / N_FFT;
                b[(size_t)i * 2 * BINS + k] = (float)(w * std::cos(a));
                b[(size_t)i * 2 * BINS + BINS + k] = (float)(-w * std::sin(a));
            }
        }
        return b;
    }();
    const int T = frames(n);
    std::vector<float> mel((size_t)MELS * T);
    #pragma omp parallel num_threads(threads)
    {
        std::vector<float> re(2 * BINS), pw(BINS);
        #pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            std::fill(re.begin(), re.end(), 0.0f);
            const long long s0 = (long long)t * HOP;
            for (int i = 0; i < N_FFT; i++) {
                const float x = s0 + i < n ? wave[s0 + i] : 0.0f;
                if (x == 0.0f) continue;
                const float* b = &basis[(size_t)i * 2 * BINS];
                for (int k = 0; k < 2 * BINS; k++) re[k] += x * b[k];
            }
            for (int k = 0; k < BINS; k++) pw[k] = re[k] * re[k] + re[BINS + k] * re[BINS + k];
            for (int m = 0; m < MELS; m++) {
                float s = 0.0f;
                for (int k = 0; k < BINS; k++) s += fb[(size_t)k * MELS + m] * pw[k];
                mel[(size_t)m * T + t] = (std::log10(std::max(s, 1e-12f)) + 4.0f) / 4.0f;
            }
        }
    }
    return mel;
}

inline float silu(float v) { return v / (1.0f + std::exp(-v)); }

/// the downsampler's weights, fp32: 3 x 3 taps [9][CH] (tap kh * 3 + kw), 1 x 1 weights transposed [in][out]
struct weights {
    std::vector<float> in_taps, in_b, mid_taps, mid_b, mid_wt, mid_lb, end_taps, end_b, end_wt, end_lb;
};

/// out[p][:] = silu(W x[p][:] + b) over `n` positions of CH channels, W given transposed [in][out]
inline void pointwise(float* out, const float* x, int n, const std::vector<float>& wt, const std::vector<float>& b) {
    for (int p = 0; p < n; p++) {
        const float* xp = x + (size_t)p * CH;
        float* op = out + (size_t)p * CH;
        for (int o = 0; o < CH; o += 64) {
            __m512 a0 = _mm512_loadu_ps(&b[o]), a1 = _mm512_loadu_ps(&b[o + 16]), a2 = _mm512_loadu_ps(&b[o + 32]),
                   a3 = _mm512_loadu_ps(&b[o + 48]);
            for (int c = 0; c < CH; c++) {
                const __m512 v = _mm512_set1_ps(xp[c]);
                const float* w = &wt[(size_t)c * CH + o];
                a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w), a0);
                a1 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w + 16), a1);
                a2 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w + 32), a2);
                a3 = _mm512_fmadd_ps(v, _mm512_loadu_ps(w + 48), a3);
            }
            _mm512_storeu_ps(op + o, a0);
            _mm512_storeu_ps(op + o + 16, a1);
            _mm512_storeu_ps(op + o + 32, a2);
            _mm512_storeu_ps(op + o + 48, a3);
        }
        for (int o = 0; o < CH; o++) op[o] = silu(op[o]);
    }
}

/// depthwise 3 x 3 stride 2 pad 1 over a channel-last map: out (t in [o0, o1), h in [0, Ho)) from in (t in [i0, i0 + in_n)
/// of the Ti valid steps, h in [0, Hi)), + bias
inline void depthwise(float* out, int o0, int o1, int Ho, const float* in, int i0, int Ti, int Hi,
                      const std::vector<float>& taps, const std::vector<float>& b) {
    for (int t = o0; t < o1; t++)
        for (int h = 0; h < Ho; h++) {
            float* o = out + ((size_t)(t - o0) * Ho + h) * CH;
            for (int c = 0; c < CH; c += 16) {
                __m512 acc = _mm512_loadu_ps(&b[c]);
                for (int kh = 0; kh < 3; kh++) {
                    const int hh = 2 * h - 1 + kh;
                    if (hh < 0 || hh >= Hi) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        const int tt = 2 * t - 1 + kw;
                        if (tt < 0 || tt >= Ti) continue;
                        acc = _mm512_fmadd_ps(_mm512_loadu_ps(&taps[(size_t)(kh * 3 + kw) * CH + c]),
                                              _mm512_loadu_ps(in + ((size_t)(tt - i0) * Hi + hh) * CH + c), acc);
                    }
                }
                _mm512_storeu_ps(o + c, acc);
            }
        }
}

/// scratch of one tile (per thread)
struct tile_scratch {
    std::vector<float> y1, z2, y2, z3, y3;
};

/// tokens [a, b) of a clip's downsampler output (its mel [MELS][T]) -> bf16 rows [b - a][FEAT], feature h3 * CH + c
template <typename ToBf>
void downsample(const weights& W, const float* mel, int T, int a, int b, uint16_t* dst, tile_scratch& s, ToBf&& to_bf) {
    const int T1 = (T + 1) / 2, T2 = (T1 + 1) / 2;
    const int c0 = std::max(0, 2 * a - 1), c1 = std::min(T2, 2 * b);     // conv_mid / lin_mid steps
    const int e0 = std::max(0, 2 * c0 - 1), e1 = std::min(T1, 2 * c1);   // conv_in steps
    s.y1.resize((size_t)(e1 - e0) * H1 * CH);
    s.z2.resize((size_t)(c1 - c0) * H2 * CH);
    s.y2.resize((size_t)(c1 - c0) * H2 * CH);
    s.z3.resize((size_t)(b - a) * H3 * CH);
    s.y3.resize((size_t)(b - a) * H3 * CH);
    // conv_in: one input channel (the mel), 256 out, + SiLU
    for (int t = e0; t < e1; t++)
        for (int h = 0; h < H1; h++) {
            float* o = &s.y1[((size_t)(t - e0) * H1 + h) * CH];
            float v[9];
            for (int kh = 0; kh < 3; kh++)
                for (int kw = 0; kw < 3; kw++) {
                    const int m = 2 * h - 1 + kh, f = 2 * t - 1 + kw;
                    v[kh * 3 + kw] = m < 0 || m >= MELS || f < 0 || f >= T ? 0.0f : mel[(size_t)m * T + f];
                }
            for (int c = 0; c < CH; c++) {
                float acc = W.in_b[c];
                for (int k = 0; k < 9; k++) acc += W.in_taps[(size_t)k * CH + c] * v[k];
                o[c] = silu(acc);
            }
        }
    depthwise(s.z2.data(), c0, c1, H2, s.y1.data(), e0, T1, H1, W.mid_taps, W.mid_b);
    pointwise(s.y2.data(), s.z2.data(), (c1 - c0) * H2, W.mid_wt, W.mid_lb);
    depthwise(s.z3.data(), a, b, H3, s.y2.data(), c0, T2, H2, W.end_taps, W.end_b);
    pointwise(s.y3.data(), s.z3.data(), (b - a) * H3, W.end_wt, W.end_lb);
    for (int t = 0; t < b - a; t++)
        for (int i = 0; i < FEAT; i++) dst[(size_t)t * FEAT + i] = to_bf(s.y3[(size_t)t * FEAT + i]);
}

} // namespace d1_audio
