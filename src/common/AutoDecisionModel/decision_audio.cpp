// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file decision_audio.cpp
/// \brief Mono and resampling for the decision models' audio (see the header).
#include "AutoDecisionModel/decision_audio.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace flm::decision_audio {

namespace {
constexpr int ZEROS = 6;
constexpr double ROLLOFF = 0.99;
constexpr double PI = 3.14159265358979323846;
}  // namespace

std::vector<float> to_mono(const std::vector<float>& interleaved, int channels) {
    if (channels <= 1) return interleaved;
    const size_t n = interleaved.size() / static_cast<size_t>(channels);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; i++) {
        float s = 0.0f;
        for (int c = 0; c < channels; c++) s += interleaved[i * channels + c];
        out[i] = s / static_cast<float>(channels);
    }
    return out;
}

long long resampled_length(long long n, int rate, int target) {
    if (rate == target) return n;
    const long long g = std::gcd(rate, target), old = rate / g, nw = target / g;
    return (nw * n + old - 1) / old;
}

std::vector<float> resample(const std::vector<float>& wave, int rate, int target) {
    if (rate == target) return wave;
    const int g = std::gcd(rate, target), old = rate / g, nw = target / g;
    const double cut = std::min(old, nw) * ROLLOFF;
    const int width = static_cast<int>(std::ceil(ZEROS * old / cut));
    const int taps = 2 * width + old;
    // kernel[j][k]: output phase j over input x[i * old + k - width] (zero outside the clip); float32 in the
    // package's order of operations
    std::vector<float> kernel(static_cast<size_t>(nw) * taps);
    std::vector<int> k0(nw, taps), k1(nw, 0);   // each phase's nonzero taps
    const float fcut = static_cast<float>(cut), fpi = static_cast<float>(PI), scale = static_cast<float>(cut / old);
    for (int j = 0; j < nw; j++) {
        for (int k = 0; k < taps; k++) {
            float t = (static_cast<float>(-j) / static_cast<float>(nw) + static_cast<float>(k - width) / static_cast<float>(old)) * fcut;
            t = std::clamp(t, -static_cast<float>(ZEROS), static_cast<float>(ZEROS));
            const float c = std::cos(t * fpi / static_cast<float>(ZEROS) / 2.0f);
            const float tp = t * fpi;
            const float v = (tp == 0.0f ? 1.0f : std::sin(tp) / tp) * (c * c * scale);
            kernel[static_cast<size_t>(j) * taps + k] = v;
            if (v != 0.0f) {
                k0[j] = std::min(k0[j], k);
                k1[j] = std::max(k1[j], k + 1);
            }
        }
    }
    const long long n = static_cast<long long>(wave.size());
    const long long len = resampled_length(n, rate, target);
    std::vector<float> out(static_cast<size_t>(len));
    #pragma omp parallel for schedule(static)
    for (long long o = 0; o < len; o++) {
        const long long i = o / nw;
        const int j = static_cast<int>(o % nw);
        const float* kj = &kernel[static_cast<size_t>(j) * taps];
        float acc = 0.0f;
        for (int k = k0[j]; k < k1[j]; k++) {
            const long long x = i * old + k - width;
            if (x >= 0 && x < n) acc += wave[static_cast<size_t>(x)] * kj[k];
        }
        out[static_cast<size_t>(o)] = acc;
    }
    return out;
}

}  // namespace flm::decision_audio
