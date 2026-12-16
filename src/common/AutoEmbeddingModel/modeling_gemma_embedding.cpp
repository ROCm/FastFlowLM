/// \file modeling_gemma_embedding.cpp
/// \brief Gemma_Embedding class
/// \author FastFlowLM Team
/// \date 2025-10-23
/// \version 0.9.24
/// \note This is a source file for the Gemma_Embedding class

#include "AutoEmbeddingModel/modeling_gemma_embedding.hpp"
#include "models/gemma_embedding/flm/aie2p/gemma_embedding.hpp"
#include <cmath>

Gemma_Embedding::Gemma_Embedding(flm_rt::device* npu_device_inst) : AutoEmbeddingModel(npu_device_inst, "embed-gemma:300m") {
}

Gemma_Embedding::~Gemma_Embedding() = default;

void Gemma_Embedding::load_model(std::string model_path, json model_info, bool enable_preemption) {
    this->_shared_load_model(model_path, model_info, enable_preemption, [](LM_Config& config, npu_xclbin_manager* npu) {
        return std::make_unique<gemma_embedding>(config, npu);
    });
}

EmbeddingResult Gemma_Embedding::embed(const json& request, std::function<bool()> cancelled, EmbeddingPolicy policy) {
    if (cancelled()) throw EmbeddingCancelled();
    const auto& input = request.at("input");
    const auto text = (input.is_object() ? input.at("text") : input).get<std::string>();
    const auto task = input.is_object() && input.contains("task") && !input.at("task").is_null()
        ? input.at("task").get<std::string>() : std::string();
    uint32_t dimensions = 0;
    if (request.contains("dimensions")) {
        const auto& value = request.at("dimensions");
        if (!value.is_number_integer() || value.get<int64_t>() <= 0 || value.get<uint64_t>() > UINT32_MAX)
            throw std::invalid_argument("dimensions must be a positive uint32");
        dimensions = value.get<uint32_t>();
    }
    constexpr uint32_t native_dim = 768;
    const bool reduce = dimensions && dimensions != native_dim;
    if (reduce && (policy != EmbeddingPolicy::OpenAI ||
                   (dimensions != 128 && dimensions != 256 && dimensions != 512)))
        throw std::invalid_argument(policy == EmbeddingPolicy::OpenAI ?
            "EmbeddingGemma dimensions must be 128, 256, 512 or 768" :
            "This embedding implementation only supports 768 dimensions");
    std::string task_prefix = this->_get_task_prefix(task);
    if (input.is_object() && input.contains("title") && !input.at("title").is_null()) {
        if (task != "document") throw std::invalid_argument("title requires the document task");
        task_prefix = "title: " + input.at("title").get<std::string>() + " | text: ";
    }
    constexpr size_t max_tokens = 2048;
    constexpr int bos = 2, eos = 1;  // EmbeddingGemma vocabulary.
    auto tokens = tokenizer->encode(task_prefix + text);
    if (tokens.size() > max_tokens - 2) {
        if (policy == EmbeddingPolicy::OpenAI)
            throw std::invalid_argument("EmbeddingGemma input exceeds the 2048-token limit including the task prefix and special tokens");
        tokens.resize(max_tokens - 2);
    }
    tokens.insert(tokens.begin(), bos);
    tokens.push_back(eos);
    
    buffer<bf16> y = this->embedding_model_impl->embed(tokens);
    if (y.size() != native_dim)
        throw std::runtime_error("EmbeddingGemma returned an unexpected output size");
    std::vector<float> result(reduce ? dimensions : native_dim);
    for (size_t i = 0; i < result.size(); ++i)
        result[i] = static_cast<float>(y[i]);
    if (reduce) {
        double sum_squares = 0;
        for (float v : result) sum_squares += static_cast<double>(v) * v;
        if (!(sum_squares > 0) || !std::isfinite(sum_squares))
            throw std::runtime_error("EmbeddingGemma produced an invalid vector for normalization");
        const double norm = std::sqrt(sum_squares);
        for (float& v : result) v = static_cast<float>(v / norm);
    }
    return {std::move(result), tokens.size()};
}