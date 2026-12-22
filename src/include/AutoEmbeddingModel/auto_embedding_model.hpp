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
	/// \brief set by _shared_load_model() for an engine that can give its NPU hardware contexts back and keep its weights
	std::function<void()> release_engine_contexts, acquire_engine_contexts;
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
	/// \brief give the model's NPU hardware contexts back while it is idle, keeping its weights loaded
	/// \return false when this model cannot (it has to be unloaded to free them)
	bool release_npu_contexts() {
		if (!this->release_engine_contexts) return false;
		this->release_engine_contexts();
		return true;
	}
	/// \brief take the contexts again before the next embed(); throws when the NPU has none left
	void acquire_npu_contexts() {
		if (this->acquire_engine_contexts) this->acquire_engine_contexts();
	}
    virtual EmbeddingResult embed(const json& request,
                                  std::function<bool()> cancelled = [] { return false; },
                                  EmbeddingPolicy policy = EmbeddingPolicy::Legacy) = 0;
};
