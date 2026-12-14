// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_npu.hpp
/// \brief d1_npu: the LiquidAI d1 (LFM3 backbone, set attention) prompt encoder on the NPU
/// \note  One pass over packed independent sequences [state][question 1]..[question N]: the conv and sliding-window
///        layers are causal per sequence, the full-attention layers use the d1 set mask (every token sees the
///        state, the state sees every token, a question token its own question). Returns final-norm hidden rows
///        for the application-side readout.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "decision_model.hpp"

/// Input embedding rows that replace the token embedding (media): rows [pos, pos + rows) of a sequence, bf16
/// [rows][hidden_size()]; not copied, must outlive the call
struct d1_embed_span {
    int pos = 0;
    int rows = 0;
    const bf16* data = nullptr;
};

/// One sequence of a d1 pass
struct d1_sequence {
    std::vector<int> ids;              ///< tokens (media placeholders included), 1..max_length()
    /// question edges: question g (1-based) owns tokens [edges[g - 1], edges[g]); edges[0] = the state length,
    /// edges.back() <= ids.size(); at most 16 questions. Empty: one question over the whole sequence (bidirectional).
    std::vector<int> edges;
    std::vector<d1_embed_span> embeds; ///< media rows, not overlapping
    /// rows to return (positions in the sequence); empty: the last token only
    std::vector<int> rows;
};

/// One image for the vision tower: its patches as the LFM3-VL image processor lays them out. On the LFM2 backbone
/// (d1-3B) one crop of the LFM2-VL image processor instead: bf16 [grid_h x grid_w][768] (16 x 16 pixels x 3
/// channels, channel fastest), raster order.
struct d1_image {
    int grid_h = 0, grid_w = 0;        ///< patch grid (both even): grid_h x grid_w patches of 16 x 16 pixels
    /// bf16 [grid_h x grid_w][1536] (3 channels x 2 frames x 16 x 16), merge-block order (2 x 2 blocks, block-major)
    const bf16* patches = nullptr;
};

/// One audio clip for the audio encoder: mono, 16 kHz, float in [-1, 1]
struct d1_audio_clip {
    int samples = 0;
    const float* wave = nullptr;
};

class d1_npu : public decision_model {
public:
    /// \param config the package's config.json
    /// \param npu_instance the xclbin manager (mm.xclbin and attn.xclbin of the model's folder)
    /// \param max_length longest sequence accepted, in tokens
    d1_npu(LM_Config config, npu_xclbin_manager* npu_instance, int max_length = 32768);
    ~d1_npu();
    d1_npu(const d1_npu&) = delete;
    d1_npu& operator=(const d1_npu&) = delete;

    void load_weights(Q4NX& q4nx) override;

    /// one pass over every sequence; per sequence its requested rows (final-norm hidden, bf16 [hidden_size()])
    std::vector<std::vector<buffer<bf16>>> encode_rows(const std::vector<d1_sequence>& seqs);

    /// every prompt as one bidirectional question (no state); its last token's row
    std::vector<buffer<bf16>> encode_batch(const std::vector<std::vector<int>>& ids, void* payload = nullptr) override;
    buffer<bf16> encode(const std::vector<int>& ids, void* payload = nullptr) override;
    int max_length() override;
    int hidden_size() override;

    /// the token embedding row of `id` (bf16 [hidden_size()]), for callers that build media rows
    const bf16* embedding_row(int id) const;

    /// load the vision tower and projector (the package's vision_weight.q4nx); throws on a missing file or tensor
    void load_vision(const std::string& path);
    bool has_vision() const;
    /// per image its grid_h x grid_w / 4 image-token rows, bf16 [tokens][hidden_size()]; `tower` (optional, checks)
    /// receives each image's tower output, float32 [patches][1024] (LFM2: [patches][1152], after post_layernorm)
    std::vector<buffer<bf16>> encode_images(const std::vector<d1_image>& images,
                                            std::vector<std::vector<float>>* tower = nullptr);

    /// load the audio encoder and projector (the package's audio_weight.q4nx); throws on a missing file or tensor
    void load_audio(const std::string& path);
    bool has_audio() const;
    /// audio tokens of a 16 kHz clip of `samples` samples
    static int audio_tokens(int samples);
    /// the feature extractor's log-mel of a 16 kHz clip, float [128][frames] (checks)
    static std::vector<float> audio_mel(const float* wave, int samples, int* frames = nullptr);
    /// per clip its audio_tokens() rows, bf16 [tokens][hidden_size()]; `encoder` (optional, checks) receives each
    /// clip's encoder output, float32 [tokens][768]
    std::vector<buffer<bf16>> encode_audio(const std::vector<d1_audio_clip>& clips,
                                           std::vector<std::vector<float>>* encoder = nullptr);

    struct Impl;
private:
    Impl* _impl;
};
