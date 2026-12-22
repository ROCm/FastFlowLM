// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_codec.hpp
/// \brief The codec decoder of Qwen3-TTS-12Hz (speech_tokenizer/model.safetensors, fp32) on the host: 16 codes per
///        80 ms frame -> 1920 samples at 24 kHz. Every stage is causal, so a stream keeps per-stage history (the last
///        columns each conv reads, the transformer's last 71 keys and values) and gives the samples of a whole-clip
///        pass, whatever the chunk sizes.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "qwen3_tts_conv.hpp"

namespace qwen3_tts {

class codec_decoder {
public:
    static constexpr int groups = 16;
    static constexpr int samples_per_frame = 1920;
    static constexpr int step_frames = 16;   ///< frames per internal step (bounds the scratch memory)

    explicit codec_decoder(const std::string& speech_tokenizer_dir);
    ~codec_decoder();

    struct stream;
    struct stream_deleter {
        void operator()(stream* s) const;
    };
    using stream_ptr = std::unique_ptr<stream, stream_deleter>;
    stream_ptr new_stream() const;
    void reset(stream& s) const;
    /// appends frames x 1920 samples to out
    void push(stream& s, const int* codes, int frames, std::vector<float>& out) const;

    /// Frames whose samples are not needed (an ICL clone's reference codes): leaves the stream in the state push()
    /// would, but runs the conv stack after the transformer only over the last conv_reach_frames() + 1 frames. The
    /// stack is causal with a finite reach, so starting it from zero history that many frames before the end gives
    /// the same history columns; the transformer (cheap) runs over every frame.
    void prime(stream& s, const int* codes, int frames) const;
    /// how many frames back the conv stack after the transformer reaches (all its histories, in frames)
    int conv_reach_frames() const;
    /// the reference's chunked_decode: windows of `window` frames, each with `context` frames before it decoded again
    std::vector<float> decode_windows(const int* codes, int frames, int window = 300, int context = 25) const;
    /// one causal pass over the whole clip
    std::vector<float> decode_whole(const int* codes, int frames) const;

    void set_threads(int n) { threads_ = n > 0 ? n : 1; }
    int threads() const { return threads_; }

private:
    struct weights;
    std::unique_ptr<weights> w_;
    int threads_ = 1;
    void step(stream& s, const int* codes, int frames, std::vector<float>& out) const;
};

}  // namespace qwen3_tts
