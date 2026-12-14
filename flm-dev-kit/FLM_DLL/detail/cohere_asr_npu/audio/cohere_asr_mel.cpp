// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_mel.cpp
/// \brief Feature extractor of Cohere Transcribe (see the header).
#include "cohere_asr_mel.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>

#include "cohere_asr_common.hpp"

namespace {

constexpr double COHERE_PI = 3.14159265358979323846;   // M_PI is not standard (MSVC lacks it)

double hz_to_mel(double f) {   // slaney
    const double logstep = 27.0 / std::log(6.4);
    return f < 1000.0 ? 3.0 * f / 200.0 : 15.0 + std::log(f / 1000.0) * logstep;
}
double mel_to_hz(double m) {
    const double logstep = std::log(6.4) / 27.0;
    return m < 15.0 ? 200.0 * m / 3.0 : 1000.0 * std::exp(logstep * (m - 15.0));
}

/// in-place radix-2 FFT of n (a power of two) complex values
void fft(std::complex<double>* a, int n, const std::vector<std::complex<double>>& tw) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < len / 2; k++) {
                const std::complex<double> u = a[i + k], v = a[i + k + len / 2] * tw[(size_t)k * step];
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
            }
    }
}

/// torch.randn(n, generator=torch.Generator().manual_seed(n)) on the CPU (n >= 16): n uniforms (24 bits of mt19937 outputs), then
/// Box-Muller in place over blocks of 16 (j with j + 8), the last block redrawn from 16 new uniforms when n % 16 != 0
std::vector<float> torch_randn(size_t n, uint64_t seed) {
    std::mt19937 gen((uint32_t)seed);
    std::vector<float> d(n);
    auto uniform = [&gen] { return (float)(gen() & ((1u << 24) - 1)) * (1.0f / (1u << 24)); };
    auto fill16 = [](float* x) {
        for (int j = 0; j < 8; j++) {
            const float u1 = 1.f - x[j], u2 = x[j + 8];
            const float r = std::sqrt(-2.f * std::log(u1)), th = 2.0f * (float)COHERE_PI * u2;
            x[j] = r * std::cos(th);
            x[j + 8] = r * std::sin(th);
        }
    };
    for (size_t i = 0; i < n; i++) d[i] = uniform();
    for (size_t i = 0; i + 16 <= n; i += 16) fill16(d.data() + i);
    if (n % 16) {
        float* t = d.data() + n - 16;
        for (int i = 0; i < 16; i++) t[i] = uniform();
        fill16(t);
    }
    return d;
}

}  // namespace

std::vector<float> cohere_asr_mel::noise(size_t n) { return torch_randn(n, n); }

cohere_asr_mel::cohere_asr_mel(const cohere_asr_mel_config& cfg) : cfg_(cfg) {
    const int nf = cfg_.n_fft, bins = nf / 2 + 1, M = cfg_.mels;
    if (nf & (nf - 1)) throw std::runtime_error("cohere_asr_mel: n_fft must be a power of two");
    // torch.hann_window(win, periodic=False), zero padded to n_fft on both sides (torch.stft centres a shorter window)
    window_.assign(nf, 0.f);
    const int off = (nf - cfg_.win) / 2;
    for (int i = 0; i < cfg_.win; i++)
        window_[off + i] = (float)(0.5 - 0.5 * std::cos(2.0 * COHERE_PI * i / (cfg_.win - 1)));
    // transformers mel_filter_bank(norm="slaney", mel_scale="slaney", dtype=float32): triangles in float64, cast, then the norm
    std::vector<double> ff(M + 2), fft_f(bins);
    const double mmin = hz_to_mel(0.0), mmax = hz_to_mel(cfg_.sample_rate / 2.0);
    for (int i = 0; i < M + 2; i++) ff[i] = mel_to_hz(mmin + (mmax - mmin) * i / (M + 1));
    for (int b = 0; b < bins; b++) fft_f[b] = (double)(cfg_.sample_rate / 2) * b / (bins - 1);
    filters_.assign((size_t)M * bins, 0.f);
    for (int m = 0; m < M; m++) {
        const double enorm = 2.0 / (ff[m + 2] - ff[m]);
        for (int b = 0; b < bins; b++) {
            const double down = -(ff[m] - fft_f[b]) / (ff[m + 1] - ff[m]);
            const double up = (ff[m + 2] - fft_f[b]) / (ff[m + 2] - ff[m + 1]);
            const float tri = (float)std::max(0.0, std::min(down, up));
            filters_[(size_t)m * bins + b] = (float)((double)tri * enorm);
        }
    }
}

std::vector<float> cohere_asr_mel::features(const float* x, size_t n) const {
    const int nf = cfg_.n_fft, bins = nf / 2 + 1, M = cfg_.mels, T = frames(n), hop = cfg_.hop;
    std::vector<float> out((size_t)T * M);
    if (T == 0) return out;
    // dither, preemphasis (fp32, as the reference)
    std::vector<float> xd(x, x + n);
    if (cfg_.dither > 0 && n >= 16) {
        const std::vector<float> noise = torch_randn(n, n);
        for (size_t i = 0; i < n; i++) xd[i] += cfg_.dither * noise[i];
    }
    std::vector<float> y(n);
    y[0] = xd[0];
    for (size_t i = 1; i < n; i++) y[i] = xd[i] - cfg_.preemphasis * xd[i - 1];
    std::vector<std::complex<double>> tw(nf / 2);
    for (int k = 0; k < nf / 2; k++) tw[k] = std::polar(1.0, -2.0 * COHERE_PI * k / nf);
    const float guard = std::ldexp(1.0f, -24);
#pragma omp parallel num_threads(cohere_asr_cpu::threads())
    {
        std::vector<std::complex<double>> a(nf);
        std::vector<float> pw(bins);
#pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
            // frame t of the centred STFT: y[t hop - n_fft / 2 + k], zero outside the signal
            const long base = (long)t * hop - nf / 2;
            for (int k = 0; k < nf; k++) {
                const long i = base + k;
                const float s = (i < 0 || i >= (long)n) ? 0.f : y[i];
                a[k] = std::complex<double>((double)(s * window_[k]), 0.0);
            }
            fft(a.data(), nf, tw);
            for (int b = 0; b < bins; b++) {
                const float re = (float)a[b].real(), im = (float)a[b].imag();
                const float mag = std::sqrt(re * re + im * im);
                pw[b] = mag * mag;
            }
            float* o = out.data() + (size_t)t * M;
            for (int m = 0; m < M; m++) {
                const float* f = filters_.data() + (size_t)m * bins;
                float s = 0.f;
                for (int b = 0; b < bins; b++) s += f[b] * pw[b];
                o[m] = std::log(s + guard);
            }
        }
    }
    // per-bin normalisation over the valid frames: (x - mean) / (std + 1e-5), std unbiased
    for (int m = 0; m < M; m++) {
        double sum = 0;
        for (int t = 0; t < T; t++) sum += out[(size_t)t * M + m];
        const float mean = (float)(sum / T);
        double var = 0;
        for (int t = 0; t < T; t++) {
            const double d = out[(size_t)t * M + m] - mean;
            var += d * d;
        }
        const float sd = T > 1 ? (float)std::sqrt(var / (T - 1)) : 0.f;
        for (int t = 0; t < T; t++) out[(size_t)t * M + m] = (out[(size_t)t * M + m] - mean) / (sd + 1e-5f);
    }
    return out;
}

std::vector<std::pair<size_t, size_t>> cohere_asr_mel::chunks(const float* x, size_t n) const {
    const size_t sr = (size_t)cfg_.sample_rate;
    const size_t chunk = std::max<size_t>(1, (size_t)std::llround(cfg_.max_clip_s * sr));
    const size_t ctx = std::max<size_t>(1, (size_t)std::llround(cfg_.overlap_s * sr));
    std::vector<std::pair<size_t, size_t>> r;
    if ((double)n / sr <= std::max(0.0, (double)cfg_.max_clip_s - cfg_.overlap_s) || n <= chunk) {
        r.push_back({0, n});
        return r;
    }
    const size_t W = (size_t)cfg_.energy_window;
    size_t idx = 0;
    while (idx < n) {
        if (idx + chunk >= n) {
            r.push_back({idx, n});
            break;
        }
        const size_t s0 = std::max(idx, idx + chunk - ctx), s1 = std::min(idx + chunk, n);
        size_t split;
        if (s1 <= s0) {
            split = idx + chunk;
        } else if (s1 - s0 <= W) {
            split = (s0 + s1) / 2;
        } else {   // the quietest window (RMS) of the search range, windows at multiples of W from its start
            double best = std::numeric_limits<double>::infinity();
            split = s0;
            for (size_t i = 0; i < (s1 - s0) - W; i += W) {
                double e = 0;
                for (size_t k = 0; k < W; k++) e += (double)x[s0 + i + k] * x[s0 + i + k];
                e = std::sqrt(e / W);
                if (e < best) {
                    best = e;
                    split = s0 + i;
                }
            }
        }
        split = std::max(idx + 1, std::min(split, n));
        r.push_back({idx, split});
        idx = split;
    }
    return r;
}
