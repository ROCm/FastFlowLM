// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_codec_encoder.hpp
/// \brief The codec encoder of Qwen3-TTS-12Hz (`encoder.*` in speech_tokenizer/model.safetensors, fp32, Mimi) on the
///        host: 24 kHz samples -> 16 codes per 80 ms frame (the reference clip's codes for an ICL voice clone).
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "qwen3_tts_clone_ops.hpp"

namespace qwen3_tts {

class codec_encoder {
public:
    static constexpr int groups = 16;
    static constexpr int samples_per_frame = 1920;

    explicit codec_encoder(const std::string& speech_tokenizer_dir);
    ~codec_encoder();

    /// frames x 16 codes, frames = ceil(count / 1920)
    std::vector<int> encode(const float* samples, size_t count, int& frames) const;

    void set_threads(int n) { threads_ = n > 0 ? n : 1; }
    /// optional: called with each stage's output (name, C x T rows)
    std::function<void(const std::string&, const columns&)> debug;

private:
    struct weights;
    std::unique_ptr<mapped_safetensors> file_;
    std::unique_ptr<weights> w_;
    int threads_ = 1;
    void transformer(columns& h) const;
};

}  // namespace qwen3_tts
