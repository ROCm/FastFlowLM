// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bert_embedding.hpp
/// \brief Bert_Embedding frontend for fused single-dispatch int8 BERT models
///        (bge-small:en-v1.5, all-minilm:l6-v2, bge-base:en-v1.5).
#pragma once

#include "auto_embedding_model.hpp"
#include "models/bert_embedding/flm/aie2p/bert_embedding_npu.hpp"

class Bert_Embedding : public AutoEmbeddingModel {
private:
    bert_embedding_npu* engine = nullptr;
    int cls_token_id = 101;
    int sep_token_id = 102;
    int pad_token_id = 0;
    size_t max_tokens = 512;

    std::vector<int> tokenize_item(const json& input, EmbeddingPolicy policy);
    void validate_dimensions(const json& request, EmbeddingPolicy policy) const;

public:
    explicit Bert_Embedding(flm_rt::device* npu_device_inst);
    ~Bert_Embedding() override;

    void load_model(std::string model_path, json model_info, bool enable_preemption = false) override;

    EmbeddingResult embed(const json& request,
                          std::function<bool()> cancelled = [] { return false; },
                          EmbeddingPolicy policy = EmbeddingPolicy::Legacy) override;

    std::vector<EmbeddingResult> embed_batch(const json& request,
                                             const json& inputs,
                                             std::function<bool()> cancelled = [] { return false; },
                                             EmbeddingPolicy policy = EmbeddingPolicy::Legacy) override;
};
