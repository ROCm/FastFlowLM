// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bert_embedding.cpp
/// \brief Bert_Embedding frontend implementation with multi-text batch packing.
#include "AutoEmbeddingModel/modeling_bert_embedding.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

Bert_Embedding::Bert_Embedding(flm_rt::device* npu_device_inst)
    : AutoEmbeddingModel(npu_device_inst, "bge-small:en-v1.5") {}

Bert_Embedding::~Bert_Embedding() = default;

void Bert_Embedding::load_model(std::string model_path, json model_info, bool enable_preemption) {
    this->_shared_load_model(model_path, model_info, enable_preemption, [this](LM_Config& config, npu_xclbin_manager* npu_mgr) {
        auto e = std::make_unique<bert_embedding_npu>(config, npu_mgr);
        engine = e.get();
        return e;
    });
    if (this->lm_config) {
        cls_token_id = static_cast<int>(this->lm_config->get<uint32_t>("cls_token_id", 101));
        sep_token_id = static_cast<int>(this->lm_config->get<uint32_t>("sep_token_id", 102));
        pad_token_id = static_cast<int>(this->lm_config->get<uint32_t>("pad_token_id", 0));
        const size_t engine_max = static_cast<size_t>(engine ? engine->max_input_tokens() : 512);
        const size_t cfg_max = static_cast<size_t>(
            this->lm_config->get<uint32_t>("max_seq_length", static_cast<uint32_t>(engine_max)));
        max_tokens = std::min(engine_max, cfg_max > 0 ? cfg_max : engine_max);
    }
}

void Bert_Embedding::validate_dimensions(const json& request, EmbeddingPolicy policy) const {
    if (!request.contains("dimensions") || request.at("dimensions").is_null()) return;
    const auto& value = request.at("dimensions");
    if (!value.is_number_integer() || value.get<int64_t>() <= 0 || value.get<uint64_t>() > UINT32_MAX) {
        throw std::invalid_argument("dimensions must be a positive uint32");
    }
    const uint32_t native_dim = static_cast<uint32_t>(engine->embedding_dim());
    if (value.get<uint32_t>() != native_dim) {
        throw std::invalid_argument(
            "BERT embedding model only supports its native " + std::to_string(native_dim) + " dimensions");
    }
    (void)policy;
}

std::vector<int> Bert_Embedding::tokenize_item(const json& input, EmbeddingPolicy policy) {
    if (input.is_object()) {
        if (input.contains("task") && !input.at("task").is_null()) {
            throw std::invalid_argument("BERT embedding models do not support the task option");
        }
        if (input.contains("title") && !input.at("title").is_null()) {
            throw std::invalid_argument("BERT embedding models do not support the title option");
        }
    }
    const std::string text = (input.is_object() ? input.at("text") : input).get<std::string>();
    std::vector<int> encoded = tokenizer->encode(text);
    std::vector<int> tokens;
    tokens.reserve(encoded.size() + 2);
    tokens.push_back(cls_token_id);
    tokens.insert(tokens.end(), encoded.begin(), encoded.end());
    tokens.push_back(sep_token_id);
    if (tokens.size() > max_tokens) {
        if (policy == EmbeddingPolicy::OpenAI) {
            throw std::invalid_argument(
                "BERT embedding input exceeds the " + std::to_string(max_tokens) +
                "-token limit including special tokens");
        }
        tokens.resize(max_tokens);
        tokens.back() = sep_token_id;
    }
    return tokens;
}

EmbeddingResult Bert_Embedding::embed(const json& request, std::function<bool()> cancelled, EmbeddingPolicy policy) {
    if (cancelled()) throw EmbeddingCancelled();
    validate_dimensions(request, policy);
    auto tokens = tokenize_item(request.at("input"), policy);
    auto vec = engine->embed_f32(tokens);
    return {std::move(vec), tokens.size()};
}

std::vector<EmbeddingResult> Bert_Embedding::embed_batch(
    const json& request,
    const json& inputs,
    std::function<bool()> cancelled,
    EmbeddingPolicy policy) {
    if (cancelled()) throw EmbeddingCancelled();
    validate_dimensions(request, policy);

    std::vector<std::vector<int>> token_batch;
    token_batch.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (cancelled()) throw EmbeddingCancelled();
        token_batch.push_back(tokenize_item(inputs[i], policy));
    }

    auto vectors = engine->embed_batch_f32(token_batch, cancelled);
    if (cancelled()) throw EmbeddingCancelled();
    std::vector<EmbeddingResult> out;
    out.reserve(vectors.size());
    for (size_t i = 0; i < vectors.size(); ++i) {
        out.push_back({std::move(vectors[i]), token_batch[i].size()});
    }
    return out;
}
