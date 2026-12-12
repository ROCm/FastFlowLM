// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_mel.cpp
/// \brief Feature extractor and chunking of Parakeet-TDT (see the header).
#include "parakeet_tdt_mel.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "nlohmann/json.hpp"
#include "parakeet_tdt_common.hpp"
#include "parakeet_tdt_fe_fast.hpp"

namespace {

constexpr double PARAKEET_PI = 3.14159265358979323846;   // M_PI is not standard (MSVC lacks it)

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

}  // namespace

parakeet_tdt_mel_config parakeet_tdt_mel_config::load(const std::string& path) {
    parakeet_tdt_mel_config c;
    std::ifstream in(path);
    if (in) {
        const nlohmann::json j = nlohmann::json::parse(in);
        const nlohmann::json fe = j.contains("feature_extractor") ? j["feature_extractor"] : j;
        c.sample_rate = fe.value("sampling_rate", c.sample_rate);
        c.n_fft = fe.value("n_fft", c.n_fft);
        c.hop = fe.value("hop_length", c.hop);
        c.win = fe.value("win_length", c.win);
        c.mels = fe.value("feature_size", c.mels);
        if (fe.contains("preemphasis")) c.preemphasis = fe["preemphasis"].is_null() ? 0.f : fe["preemphasis"].get<float>();
    }
    if (const char* e = std::getenv("PARAKEET_MAX_CHUNK_S")) {
        const float v = std::strtof(e, nullptr);
        if (v >= 2 * c.search_s) c.max_clip_s = v;
        else std::fprintf(stderr, "parakeet_tdt: PARAKEET_MAX_CHUNK_S=%s ignored (at least %.0f s)\n", e, 2 * c.search_s);
    }
    return c;
}

parakeet_tdt_mel::parakeet_tdt_mel(const parakeet_tdt_mel_config& cfg) : cfg_(cfg) {
    const int nf = cfg_.n_fft, bins = nf / 2 + 1, M = cfg_.mels;
    if (nf & (nf - 1)) throw std::runtime_error("parakeet_tdt_mel: n_fft must be a power of two");
    window_.assign(nf, 0.f);
    const int off = (nf - cfg_.win) / 2;
    for (int i = 0; i < cfg_.win; i++)
        window_[off + i] = (float)(0.5 - 0.5 * std::cos(2.0 * PARAKEET_PI * i / (cfg_.win - 1)));
    std::vector<double> ff(M + 2), fft_f(bins);
    const double mmin = hz_to_mel(0.0), mmax = hz_to_mel(cfg_.sample_rate / 2.0);
    for (int i = 0; i < M + 2; i++) ff[i] = mel_to_hz(mmin + (mmax - mmin) * i / (M + 1));
    for (int b = 0; b < bins; b++) fft_f[b] = (double)cfg_.sample_rate * b / nf;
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
    const char* fe = std::getenv("PARAKEET_FEATURES");
    const bool want_fast = !fe || std::string(fe) != "exact";
    const bool standard = nf == parakeet_tdt_fe::NF && cfg_.hop == parakeet_tdt_fe::HOP && cfg_.win == parakeet_tdt_fe::WIN &&
                          M == parakeet_tdt_fe::MELS && cfg_.preemphasis == 0.97f;
    if (want_fast && standard) {
        fast_ = std::make_shared<parakeet_tdt_fe::tables>();
        parakeet_tdt_fe::make_tables(*fast_, filters_.data());
    }
}

std::vector<float> parakeet_tdt_mel::features(const float* x, size_t n) const {
    const int nf = cfg_.n_fft, bins = nf / 2 + 1, M = cfg_.mels, T = frames(n), hop = cfg_.hop;
    if (fast_) return parakeet_tdt_fe::features(*fast_, x, n, parakeet_tdt_cpu::threads());
    std::vector<float> out((size_t)T * M);
    if (T == 0) return out;
    std::vector<float> y(n);
    y[0] = x[0];
    for (size_t i = 1; i < n; i++) {
        const float prev = cfg_.preemphasis * x[i - 1];
        y[i] = x[i] - prev;
    }
    std::vector<std::complex<double>> tw(nf / 2);
    for (int k = 0; k < nf / 2; k++) tw[k] = std::polar(1.0, -2.0 * PARAKEET_PI * k / nf);
    const float guard = std::ldexp(1.0f, -24);
#pragma omp parallel num_threads(parakeet_tdt_cpu::threads())
    {
        std::vector<std::complex<double>> a(nf);
        std::vector<float> pw(bins);
#pragma omp for schedule(static)
        for (int t = 0; t < T; t++) {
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

std::vector<std::pair<size_t, size_t>> parakeet_tdt_mel::chunks(const float* x, size_t n) const {
    const size_t sr = (size_t)cfg_.sample_rate;
    const size_t chunk = std::max<size_t>(1, (size_t)std::llround(cfg_.max_clip_s * sr));
    const size_t ctx = std::max<size_t>(1, (size_t)std::llround(cfg_.search_s * sr));
    std::vector<std::pair<size_t, size_t>> r;
    if ((double)n / sr <= std::max(0.0, (double)cfg_.max_clip_s - cfg_.search_s) || n <= chunk) {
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
        } else {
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
