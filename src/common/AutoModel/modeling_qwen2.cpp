/// \file deepseek.cpp
/// \brief deepseek class
/// \author FastFlowLM Team
/// \date 2025-09-01
/// \version 0.9.24
/// \note This is a source file for the deepseek class


#include "AutoModel/modeling_qwen2.hpp"
#include "models/qwen2/flm/aie2p/qwen2_npu.hpp"

/************              Qwen2 family            **************/
Qwen2::Qwen2(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst) {}

void Qwen2::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    this->configure_tools(model_info);
    this->sampler.reset();

    sampler_config config;
    config.rep_penalty = 1.1;
    config.temperature = 0.6;
    config.top_p = 0.95;
    config.top_k = 10;
    config.freq_penalty = 0.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    // The OGA engine has no NPU prefix-slot table. Not calling the export also keeps
    // the NPU engine DLL unloaded, so a host without the NPU driver can run OGA.
    const flm_state_api* state = this->backend_id() == flm::backend::kOgaHipepBackendId
                                     ? nullptr
                                     : qwen2_npu_state_api(this->lm_engine);
    this->_prefix_attach(this->lm_engine, state);
}

void Qwen2::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

void Qwen2::configure_tools(const json& model_info) {
    // the catalog's one field for "is shown the tools" (model_list::capabilities reads the same)
    const auto shown = model_info.find("tools");
    this->enable_tool = shown != model_info.end() && shown->is_boolean() && shown->get<bool>();
}

std::string Qwen2::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    // Only a package whose template is known to render the tools is shown them; for the
    // others make_constraint offers no tool grammar (tools_enabled()).
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message);
}

bool Qwen2::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    // preprocess
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    // On OGA a request with images is refused, not answered without them. A
    // ModelRequestError: the handlers turn only that into an HTTP 400.
    if (this->backend_id() == flm::backend::kOgaHipepBackendId) {
        bool images = !input.images.empty();
        for (const auto& message : input.messages) {
            images = images || (message.contains("images") && !message["images"].empty());
        }
        if (images) {
            throw ModelRequestError(400, false,
                "the loaded backend '" + this->backend_id() + "' does not accept image input",
                "invalid_request_error");
        }
    }
    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a pure text, usually from the cli
        nlohmann::ordered_json messages;

        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = _encode_prompt(meta_info, input, templated_text);

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());
    // hardware

    // The generation prompt ("<|im_start|>assistant\n") is how the next turn renders this reply's header: save the whole prompt.
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|im_start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();
    const bool success = this->_shared_insert(meta_info, tokens, is_cancelled);
    if (success && this->backend_id() == flm::backend::kOgaHipepBackendId) {
        // Save the prompt-end snapshot and logits before decode advances the slot,
        // so an exact retry can rewind to this point instead of replaying the prompt.
        this->lm_engine->checkpoint();
    }
    return success;
}

std::string Qwen2::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string Qwen2::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->_shared_generate(meta_info, length_limit, os);
}
