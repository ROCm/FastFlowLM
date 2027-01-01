/// \file auto_embedding_model.hpp
/// \brief AutoEmbeddingModel class
/// \author FastFlowLM Team
/// \date 2025-10-23
/// \version 0.9.24
/// \note This is a header file for the AutoEmbeddingModel class
#pragma once

#include <ctime>
#include <functional>
#include <iomanip>
#include <sstream>
#include <memory>
#include <vector>
#include <iostream>
#include <string>
#include <stdexcept>
#include <type_traits>
#include <any>
#include "typedef.hpp"
#include "embedding_model.hpp"
#include "lm_config.hpp"
#include "tokenizer/tokenizer.hpp"
#include "modules/sampler.hpp"
#include "utils/utils.hpp"
#include "utils/profiler.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "npu_utils/npu_utils.hpp"
#include "minja/chat-template.hpp"
#include <nlohmann/json.hpp>

using json = nlohmann::ordered_json;


class EmbeddingCancelled : public std::runtime_error {
public:
    EmbeddingCancelled() : std::runtime_error("Embedding request cancelled") {}
};

enum class EmbeddingPolicy { OpenAI, Legacy };

struct EmbeddingResult {
    std::vector<float> values;
    uint64_t prompt_tokens = 0;
};

class AutoEmbeddingModel {
protected:
	std::string model_path = "";
	std::unique_ptr<embedding_model> embedding_model_impl = nullptr;
	std::unique_ptr<Tokenizer> tokenizer = nullptr;
	std::unique_ptr<Q4NX> q4nx = nullptr;
	bool is_model_loaded = false;
	std::string current_model = "";
	flm_rt::device* npu_device_inst = nullptr;
	std::unique_ptr<npu_xclbin_manager> npu = nullptr;
	bool enable_preemption = false;

	std::unique_ptr<LM_Config> lm_config = nullptr;


	/// \brief builds the frontend's engine once the config and the NPU manager exist (empty: the Gemma embedding engine)
	using EngineFactory = std::function<std::unique_ptr<embedding_model>(LM_Config&, npu_xclbin_manager*)>;
	void _shared_load_model(std::string model_path, json model_info, bool enable_preemption = false,
	                        const EngineFactory& make_engine = {});
	nlohmann::json _shared_setup_tokenizer(std::string model_path);

	buffer<bf16> _shared_embed(std::vector<int>& tokens);

public:
	//************ Shared by all models *************/
	virtual ~AutoEmbeddingModel() = default;

	AutoEmbeddingModel(flm_rt::device* device, std::string name = "")
        : current_model(std::move(name)), npu_device_inst(device) {}
	/// \brief Get the current model
	/// \return the current model
	std::string get_current_model();

	/// \brief Show the model info
	/// \return the model info
	std::string show_model_info();

	//************ Unique for each model *************/
	
	virtual void load_model(std::string model_path, json model_info, bool enable_preemption) {}
    virtual EmbeddingResult embed(const json& request,
                                  std::function<bool()> cancelled = [] { return false; },
                                  EmbeddingPolicy policy = EmbeddingPolicy::Legacy) = 0;

    /// \brief Embed an array of inputs; defaults to sequential embed() calls.
    ///        Engines with batch packing override this to pack multiple texts per NPU dispatch.
    virtual std::vector<EmbeddingResult> embed_batch(const json& request,
                                                     const json& inputs,
                                                     std::function<bool()> cancelled = [] { return false; },
                                                     EmbeddingPolicy policy = EmbeddingPolicy::Legacy) {
        std::vector<EmbeddingResult> results;
        results.reserve(inputs.size());
        json item_request = json::object();
        if (request.contains("dimensions") && !request["dimensions"].is_null())
            item_request["dimensions"] = request["dimensions"];
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (cancelled()) throw EmbeddingCancelled();
            item_request["input"] = inputs[i];
            results.push_back(this->embed(item_request, cancelled, policy));
        }
        return results;
    }
};
