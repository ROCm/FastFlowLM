// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "lm_config.hpp"
#include <stdexcept>
#include <string>

constexpr int WHISPER_MAX_LENGTH     = 448;
constexpr int WHISPER_HEAD_DIM       = 64;
constexpr int WHISPER_MEL_FRAMES     = 3000;
// Encoder frames per 30 s window. Buffers are padded to 1536 rows; rows from
// here on are padding and must not be attended to.
constexpr int WHISPER_AUDIO_FRAMES   = 1500;
constexpr int WHISPER_PADDED_FRAMES  = 1536;

struct WhisperDims {
    int d_model;
    int encoder_layers;
    int encoder_heads;
    int encoder_ffn;
    int decoder_layers;
    int decoder_heads;
    int decoder_ffn;
    int mel_bins;

    explicit WhisperDims(const LM_Config& config)
        : d_model(config.get<int>("d_model", 0)),
          encoder_layers(config.get<int>("encoder_layers", 0)),
          encoder_heads(config.get<int>("encoder_attention_heads", 0)),
          encoder_ffn(config.get<int>("encoder_ffn_dim", 0)),
          decoder_layers(config.get<int>("decoder_layers", 0)),
          decoder_heads(config.get<int>("decoder_attention_heads", 0)),
          decoder_ffn(config.get<int>("decoder_ffn_dim", 0)),
          mel_bins(config.get<int>("num_mel_bins", 0)) {
        check(d_model > 0 && d_model % 256 == 0, "d_model must be a multiple of 256");
        check(encoder_layers > 0 && decoder_layers > 0, "encoder_layers and decoder_layers must be set");
        check(encoder_heads > 0 && encoder_heads % 4 == 0 && d_model == encoder_heads * WHISPER_HEAD_DIM,
              "encoder_attention_heads must be d_model / 64 and a multiple of 4");
        check(decoder_heads > 0 && decoder_heads % 4 == 0 && d_model == decoder_heads * WHISPER_HEAD_DIM,
              "decoder_attention_heads must be d_model / 64 and a multiple of 4");
        check(encoder_ffn > 0 && encoder_ffn % 256 == 0 && encoder_ffn >= 2 * d_model,
              "encoder_ffn_dim must be a multiple of 256 and at least 2 * d_model");
        check(decoder_ffn > 0 && decoder_ffn % 256 == 0, "decoder_ffn_dim must be a multiple of 256");
        check(mel_bins > 0 && mel_bins % 2 == 0 && conv1_k() <= 5 * mel_bins,
              "num_mel_bins must be even and at least 52");
    }

    // conv1 as a matmul: K = 3 frames x mel_bins, rounded up to the kernel's 256-wide K step
    int conv1_k() const { return (3 * mel_bins + 255) / 256 * 256; }

private:
    static void check(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("whisper_npu: unsupported config.json: ") + what);
    }
};
