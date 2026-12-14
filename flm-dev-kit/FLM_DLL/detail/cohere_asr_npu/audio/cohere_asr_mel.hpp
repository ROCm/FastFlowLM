// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_mel.hpp
/// \brief Cohere Transcribe's feature extractor (transformers CohereAsrFeatureExtractor) and its long-audio chunking.
///
/// 16 kHz mono float samples -> dither -> preemphasis 0.97 -> |STFT|^2 (n_fft 512, hop 160, symmetric Hann window of 400 centred in the
/// frame, zero padding of 256 at both ends) -> 128 slaney mel bins (0-8 kHz, slaney norm) -> log(x + 2^-24) -> per-bin
/// normalisation over the valid frames (mean, unbiased std, (x - mean) / (std + 1e-5)). Valid frames: samples / 160.
/// Dither as the reference: 1e-5 x torch.randn(n) from a CPU generator seeded with n (mt19937, Box-Muller over blocks of 16),
/// so the features are those of the reference to float rounding, not those without dither (which differ by ~2 % rel L2 on
/// recordings with quiet passages).
///
/// Chunking (CohereAsrFeatureExtractor._split_audio_chunks_energy): audio up to max_clip - overlap seconds (30 s) is one
/// chunk; longer audio is cut into chunks of at most max_clip (35 s), each ending at the quietest 0.1 s window (RMS) of its
/// last `overlap` (5 s).
#pragma once
#include <utility>
#include <vector>

struct cohere_asr_mel_config {
    int sample_rate = 16000;
    int n_fft = 512;
    int hop = 160;
    int win = 400;
    int mels = 128;
    float preemphasis = 0.97f;
    float dither = 1e-5f;
    float max_clip_s = 35.f;
    float overlap_s = 5.f;
    int energy_window = 1600;
};

class cohere_asr_mel {
public:
    explicit cohere_asr_mel(const cohere_asr_mel_config& cfg = {});
    /// valid frames for `samples` samples
    int frames(size_t samples) const { return (int)(samples / cfg_.hop); }
    /// features [frames(n)][mels], normalised, of samples[0, n)
    std::vector<float> features(const float* samples, size_t n) const;
    /// the reference's chunks of a recording: [start, end) sample ranges
    std::vector<std::pair<size_t, size_t>> chunks(const float* samples, size_t n) const;
    const cohere_asr_mel_config& config() const { return cfg_; }
    /// the dither noise of n samples (before the 1e-5 scale): torch.randn(n) seeded with n
    static std::vector<float> noise(size_t n);
    /// [n_fft] the window as the STFT applies it; [mels][n_fft / 2 + 1] the filterbank (the NPU front end's tables)
    const std::vector<float>& window() const { return window_; }
    const std::vector<float>& filters() const { return filters_; }

private:
    cohere_asr_mel_config cfg_;
    std::vector<float> window_;    // [n_fft], the Hann window centred, zero outside
    std::vector<float> filters_;   // [mels][n_fft / 2 + 1]
};
