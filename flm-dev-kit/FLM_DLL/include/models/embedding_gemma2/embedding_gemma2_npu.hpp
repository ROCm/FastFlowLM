// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file embedding_gemma2_npu.hpp
/// \brief embedding_gemma2_npu: google/embeddinggemma-2 (24-layer bidirectional Gemma with per-layer embeddings,
///        hidden 512, mean pooling, 512 -> 768 projection, L2-normalised). The linears run on the NPU, the norms,
///        RoPE, per-layer-embedding math and residual on the host in fp32.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "embedding_model.hpp"

/// Maximum input length, including special tokens and media soft tokens, supported by this engine build.
extern "C" int flm_embedding_gemma2_max_input_tokens() noexcept;

/// rows of the sequence that take an input embedding [rows][512] instead of the token's (media soft tokens)
struct eg2_embed_span {
    int pos = 0;
    int rows = 0;
    const float* data = nullptr;
};

/// images, preprocessed as for gemma4-it (src/common/AutoModel/modeling_gemma4e_image.cpp)
struct eg2_image_payload_t {
    std::vector<std::pair<int, int>> image_patch__element_per_patch;   // [num_images](max_patches padded, 768 elements per patch)
    std::vector<uint32_t> valid_patch_size_per_image;                  // [num_images], unpadded patches
    std::vector<std::vector<bf16>> pixel_values;                       // [num_images][max_patches * 768]
    std::vector<std::vector<int>> image_grid_pairs_per_image;          // [num_images][patches * 2], (x, y)
    std::vector<unsigned int> num_soft_tokens_per_image;               // [num_images]
    unsigned int num_images = 0;
};

/// audio clips as 128-bin log-mel spectrograms (src/common/AutoModel/modeling_gemma4e_audio.cpp)
struct eg2_audio_payload_t {
    std::vector<std::vector<bf16>> mel_spectrograms;     // [num_audios][frames * bins], row-major
    std::vector<int> mel_spectrogram_frames_per_audio;   // [num_audios]
    std::vector<int> mel_spectrogram_bins_per_audio;     // [num_audios]
    std::vector<unsigned int> num_soft_tokens_per_audio; // [num_audios]
    unsigned int num_audios = 0;
};

class embedding_gemma2_npu : public embedding_model {
public:
    embedding_gemma2_npu(LM_Config config, npu_xclbin_manager* npu_instance);
    ~embedding_gemma2_npu();
    embedding_gemma2_npu(const embedding_gemma2_npu&) = delete;
    embedding_gemma2_npu& operator=(const embedding_gemma2_npu&) = delete;

    void load_weights(Q4NX& q4nx) override;

    /// \brief the L2-normalised embedding [768] of a token sequence (special tokens included)
    buffer<bf16> embed(std::vector<int>& tokens) override;

    /// \brief the L2-normalised embedding [768] in fp32; spans replace the rows of media placeholders
    /// \param hidden when set: the residual after the embedding and after every layer, [25][n][512]
    std::vector<float> embed_f32(const std::vector<int>& ids, const std::vector<eg2_embed_span>& spans = {},
                                 std::vector<std::vector<float>>* hidden = nullptr);

    /// \brief the vision tower and embed_vision: every image's soft-token rows, concatenated [sum soft tokens][512]
    /// \note needs the package's vision_weight.q4nx (config key vision_model_weight); throws without it
    std::vector<float> encode_images(const eg2_image_payload_t& images);

    /// \brief the audio tower and embed_audio: every clip's soft-token rows, concatenated [sum soft tokens][512]
    /// \note needs the package's audio_weight.q4nx (config key audio_model_weight); throws without it
    std::vector<float> encode_audios(const eg2_audio_payload_t& audios);

    bool has_vision() const;
    bool has_audio() const;

    int max_input_tokens() const;
    int embedding_dim() const;

    struct Impl;
private:
    Impl* _impl;
};
