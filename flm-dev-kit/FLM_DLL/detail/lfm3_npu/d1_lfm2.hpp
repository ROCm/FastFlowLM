// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_lfm2.hpp
/// \brief the d1 prompt pass on the LFM2 backbone (d1-3B, config model_type "lfm2"): d1_npu's engine when the
///        package is LFM2. Q4_K matmuls (mmq.xclbin), bfp16-tile ones for the tensors the package keeps in 8 bits
///        (mm16.xclbin), the tree mask attention (attn.xclbin); see d1_lfm2.cpp.
#include <memory>
#include <vector>
#include "models/d1/d1_npu.hpp"

class d1_lfm2 {
public:
    /// \param config the package's config.json (model_type "lfm2")
    /// \param npu the xclbin manager (mmq.xclbin, mm16.xclbin, attn.xclbin, d1q.switches of the model's folder)
    /// \param max_len longest sequence accepted, in tokens
    d1_lfm2(LM_Config config, npu_xclbin_manager* npu, int max_len);
    ~d1_lfm2();
    d1_lfm2(const d1_lfm2&) = delete;
    d1_lfm2& operator=(const d1_lfm2&) = delete;

    void load_weights(Q4NX& q4nx);
    /// one pass over every sequence (tree mask: edges[0] the trunk, every question a causal branch of it; the
    /// last edge = the sequence length); per sequence its requested rows (final-norm hidden, bf16 [2048])
    std::vector<std::vector<buffer<bf16>>> run(const std::vector<d1_sequence>& seqs);
    const bf16* embedding_row(int id) const;
    int hidden_size() const;

    /// the SigLIP2 vision tower and the projector (the package's vision_weight.q4nx)
    void load_vision(const std::string& path);
    bool has_vision() const;
    /// per crop (a d1_image of the LFM2-VL image processor) its grid_h x grid_w / 4 image-token rows, bf16 [2048];
    /// `tower` (optional) receives each crop's tower output after post_layernorm, float32 [patches][1152]
    std::vector<buffer<bf16>> encode_images(const std::vector<d1_image>& images, std::vector<std::vector<float>>* tower);

    struct Impl;
private:
    std::unique_ptr<Impl> _impl;
};
