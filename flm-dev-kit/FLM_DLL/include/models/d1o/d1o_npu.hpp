// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_npu.hpp
/// \brief d1-omni-600M (System One decisions over text, images and audio) on the NPU.
///
/// The model reads one request as a media prefix (image or audio embeddings, or none) followed by one token sequence
/// per question, and scores each question's options at its marker positions. The trunk (16 bidirectional LFM2 blocks)
/// runs the prefix once: media positions never read the text, so their keys, values and the last convolution input are
/// kept and every question's text reads them. The decision head (2 transformer layers and a scoring MLP) reads the
/// text positions of each question.
///
/// Matrix products and attention run on the NPU; norms, the short convolution, RoPE and the scoring MLP run on the host.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "npu_utils/npu_utils.hpp"

/// one question of a request: its tokens (the text after the media prefix), where its options are scored, and its type
struct d1o_question {
    std::vector<int> ids;
    std::vector<int> markers;   ///< positions in ids
    int qtype = 0;              ///< 0 choice, 1 score, 2 noul (the head's type embedding)
};

class d1o_npu {
public:
    /// \param model_dir the package folder (config.json, model.safetensors)
    /// \param xclbin_dir the folder of gemm.xclbin and attn.xclbin
    /// \param mgr the NPU the engine registers its xclbins on
    d1o_npu(const std::string& model_dir, const std::string& xclbin_dir, npu_xclbin_manager* mgr);
    ~d1o_npu();
    d1o_npu(const d1o_npu&) = delete;
    d1o_npu& operator=(const d1o_npu&) = delete;

    int hidden_size() const;
    /// \brief the head's raw score at each marker of each question (before the answer temperature)
    /// \param prefix P rows of hidden_size() floats: the media embeddings (nullptr when P is 0)
    std::vector<std::vector<float>> score(const float* prefix, int P, const std::vector<d1o_question>& questions);

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};
