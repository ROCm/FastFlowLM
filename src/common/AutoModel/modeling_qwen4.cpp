// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4.cpp
/// \brief Qwen4 class
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note Qwen4: ChatML, a system line that sets the reasoning effort, `<think>` opened by every generation prompt
///       (and closed right away when the effort is off), Qwen XML tool calls
///       (`<tool_call><function=f><parameter=k>v</parameter></function></tool_call>`).

#include "AutoModel/modeling_qwen4.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

/************              Qwen4 family            **************/
Qwen4::Qwen4(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Qwen4") {}

void Qwen4::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();
    this->effort = "high";   // the template's default

    // the model card's thinking-mode setting: temperature 1.0, top_p 0.95, top_k 20, min_p 0
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    // the engine has no saved states yet: one live conversation, which a diverging prompt clears
    _prefix_attach(lm_engine, nullptr);
}

std::string Qwen4::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    // the effort alone: the template refuses an enable_thinking that contradicts it
    inputs.extra_context["reasoning_effort"] = this->effort;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Qwen4::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else { // a plain text prompt, usually from the CLI
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // The next turn renders this reply as "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content,
    // the same tokens the generation prompt ends with, so the whole prompt is fed.
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string Qwen4::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string Qwen4::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
