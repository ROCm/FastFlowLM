// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_exaone.cpp
/// \brief Exaone frontend: "[|role|]content[|endofturn|]" turns, rendered by the package's chat template
/// \author FastFlowLM Team

#include "AutoModel/modeling_exaone.hpp"
#include "models/exaone/flm/aie2p/exaone_npu.hpp"

Exaone::Exaone(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Exaone") {}

void Exaone::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    sampler_config config;
    config.top_k = 40;
    config.top_p = 0.9f;
    config.min_p = 0.0f;
    config.temperature = 0.6f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, exaone_npu_state_api(this->lm_engine));
}

std::string Exaone::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    return this->_render_chat_template(inputs, continue_final_message);
}

bool Exaone::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    // A ModelRequestError: the handlers turn only that into an HTTP 400.
    bool images = !input.images.empty();
    for (const auto& message : input.messages) {
        images = images || (message.contains("images") && !message["images"].empty());
    }
    if (images) {
        throw ModelRequestError(400, false, this->current_model + " does not accept image input", "invalid_request_error");
    }
    std::string templated_text;
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a plain text prompt, usually from the CLI
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }
    std::vector<int> tokens = _encode_prompt(meta_info, input, templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // The next turn renders this reply right after the same "[|assistant|]", so the whole prompt is saved.
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "[|user|]", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string Exaone::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string Exaone::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
