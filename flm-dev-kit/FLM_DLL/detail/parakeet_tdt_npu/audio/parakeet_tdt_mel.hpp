// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_mel.hpp
/// \brief Parakeet's feature extractor (transformers ParakeetFeatureExtractor) and the long-audio chunking.
///
/// 16 kHz mono float samples -> preemphasis 0.97 -> |STFT|^2 (n_fft 512, hop 160, symmetric Hann window of 400 centred in the
/// frame, zero padding of 256 at both ends) -> 128 slaney mel bins (0-8 kHz, slaney norm) -> log(x + 2^-24) -> per-bin
/// normalisation over the valid frames (mean, unbiased std, (x - mean) / (std + 1e-5)). Valid frames: samples / 160.
/// No dither: the reference extractor has none. PARAKEET_FEATURES=fast (default when the config is the standard one: n_fft 512,
/// hop 160, win 400, 128 mels, preemphasis 0.97) computes the same maths in float with a vector FFT
/// (parakeet_tdt_fe_fast.hpp); exact: the double-precision FFT.
///
/// Chunking: audio up to max_clip - search seconds is one chunk; longer audio is cut into chunks of at most max_clip, each
/// ending at the start of the quietest 0.1 s window (RMS) of its last `search` seconds.
#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace parakeet_tdt_fe {
struct tables;
}

struct parakeet_tdt_mel_config {
    int sample_rate = 16000;
    int n_fft = 512;
    int hop = 160;
    int win = 400;
    int mels = 128;
    float preemphasis = 0.97f;
    float max_clip_s = 30.f;
    float search_s = 5.f;
    int energy_window = 1600;
    /// the fields of processor_config.json's feature_extractor (missing ones keep their defaults); max_clip_s from
    /// PARAKEET_MAX_CHUNK_S when set
    static parakeet_tdt_mel_config load(const std::string& processor_config_json);
};

class parakeet_tdt_mel {
public:
    explicit parakeet_tdt_mel(const parakeet_tdt_mel_config& cfg = {});
    /// valid frames for `samples` samples
    int frames(size_t samples) const { return (int)(samples / cfg_.hop); }
    /// features [frames(n)][mels], normalised, of samples[0, n)
    std::vector<float> features(const float* samples, size_t n) const;
    /// the chunks of a recording: [start, end) sample ranges
    std::vector<std::pair<size_t, size_t>> chunks(const float* samples, size_t n) const;
    const parakeet_tdt_mel_config& config() const { return cfg_; }
    /// the fast front end is in use
    bool fast() const { return fast_ != nullptr; }

private:
    parakeet_tdt_mel_config cfg_;
    std::vector<float> window_;    // [n_fft], the Hann window centred, zero outside
    std::vector<float> filters_;   // [mels][n_fft / 2 + 1]
    std::shared_ptr<parakeet_tdt_fe::tables> fast_;
};
