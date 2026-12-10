/// \file mel_filters.hpp
/// \brief Whisper's mel filterbank, built for any number of mel bins
/// \author FastFlowLM Team
/// \date 2026-12-09
/// \note Same values as librosa.filters.mel(sr, n_fft, n_mels) in float32 (Slaney scale, Slaney norm)
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

/// \brief one run of non-zero weights per mel bin: bin m reads FFT bins start[m] .. start[m] + count[m] - 1
struct WhisperMelFilters {
    std::vector<int> start;
    std::vector<int> count;
    std::vector<float> weights;
};

namespace whisper_mel {

constexpr double F_SP = 200.0 / 3;
constexpr double MIN_LOG_HZ = 1000.0;
constexpr double MIN_LOG_MEL = MIN_LOG_HZ / F_SP;

inline double log_step() {
    return std::log(6.4) / 27.0;
}

inline double hz_to_mel(double hz) {
    if (hz >= MIN_LOG_HZ) {
        return MIN_LOG_MEL + std::log(hz / MIN_LOG_HZ) / log_step();
    }
    return hz / F_SP;
}

inline double mel_to_hz(double mel) {
    if (mel >= MIN_LOG_MEL) {
        return MIN_LOG_HZ * std::exp(log_step() * (mel - MIN_LOG_MEL));
    }
    return F_SP * mel;
}

/// \return the full [n_mels][n_fft / 2 + 1] table, row-major
inline std::vector<float> dense_filters(int n_mels, int sample_rate, int n_fft) {
    const int n_bins = n_fft / 2 + 1;
    const int n_points = n_mels + 2;
    const double max_mel = hz_to_mel(sample_rate / 2.0);
    const double mel_step = max_mel / (n_points - 1);
    const double bin_hz = (double)sample_rate / n_fft;

    std::vector<double> edge_hz(n_points);
    for (int i = 0; i < n_points; i++) {
        const double mel = i == n_points - 1 ? max_mel : i * mel_step;
        edge_hz[i] = mel_to_hz(mel);
    }

    std::vector<float> table((size_t)n_mels * n_bins, 0.0f);
    for (int m = 0; m < n_mels; m++) {
        const double lower_width = edge_hz[m + 1] - edge_hz[m];
        const double upper_width = edge_hz[m + 2] - edge_hz[m + 1];
        const double slaney_norm = 2.0 / (edge_hz[m + 2] - edge_hz[m]);
        for (int b = 0; b < n_bins; b++) {
            const double hz = b * bin_hz;
            const double lower = (hz - edge_hz[m]) / lower_width;
            const double upper = (edge_hz[m + 2] - hz) / upper_width;
            const float triangle = (float)std::max(0.0, std::min(lower, upper));
            table[(size_t)m * n_bins + b] = (float)(triangle * slaney_norm);
        }
    }
    return table;
}

} // namespace whisper_mel

inline WhisperMelFilters whisper_mel_filters(int n_mels, int sample_rate = 16000, int n_fft = 400) {
    const int n_bins = n_fft / 2 + 1;
    const std::vector<float> table = whisper_mel::dense_filters(n_mels, sample_rate, n_fft);

    WhisperMelFilters filters;
    for (int m = 0; m < n_mels; m++) {
        const float* row = table.data() + (size_t)m * n_bins;
        int first = 0;
        while (first < n_bins && row[first] == 0.0f) {
            first++;
        }
        int last = n_bins - 1;
        while (last > first && row[last] == 0.0f) {
            last--;
        }
        const int count = first < n_bins ? last - first + 1 : 0;
        filters.start.push_back(std::min(first, n_bins - 1));
        filters.count.push_back(count);
        filters.weights.insert(filters.weights.end(), row + first, row + first + count);
    }
    return filters;
}
