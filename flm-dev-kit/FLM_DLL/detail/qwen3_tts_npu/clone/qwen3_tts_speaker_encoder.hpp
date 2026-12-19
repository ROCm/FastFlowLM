// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_speaker_encoder.hpp
/// \brief The Base model's speaker encoder on the host (fp32 math on the package's BF16 `speaker_encoder.*` weights):
///        24 kHz samples -> 128-bin log-mel (hop 256) -> ECAPA-TDNN -> one speaker vector (enc_dim floats).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "qwen3_tts_clone_ops.hpp"

namespace qwen3_tts {

class speaker_encoder {
public:
    static constexpr int sample_rate = 24000;
    static constexpr int n_fft = 1024;
    static constexpr int hop = 256;
    static constexpr int mel_bins = 128;

    /// \param package model.q4nx (speaker_encoder.* tensors, BF16 or F32)
    explicit speaker_encoder(const mapped_safetensors& package);
    ~speaker_encoder();

    /// log-mel [128][frames] (row-major) of 24 kHz samples, as the reference's mel_spectrogram; needs > 384 samples
    std::vector<float> mel(const float* samples, size_t count, int& frames) const;
    /// the speaker vector of 24 kHz samples
    std::vector<float> embed(const float* samples, size_t count) const;
    std::vector<float> embed_mel(const float* mel, int frames) const;
    int dim() const;

    void set_threads(int n) { threads_ = n > 0 ? n : 1; }
    /// optional: called with each stage's output (name, C x T rows)
    std::function<void(const std::string&, const columns&)> debug;

private:
    struct weights;
    std::unique_ptr<weights> w_;
    int threads_ = 1;
};

}  // namespace qwen3_tts
