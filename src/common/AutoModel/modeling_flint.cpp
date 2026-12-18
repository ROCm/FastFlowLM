// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_flint.cpp
/// \brief Flint class
/// \author FastFlowLM Team
/// \date 2026-12-16
/// \note Flint 1.1: GLM-style turns, `<think>` written by the model when it reasons, GLM XML tool calls
///       (`<tool_call>f<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`). A turn ends on
///       `<|user|>` or, after a tool call, `<|observation|>` (both in eos_token_id).

#include "AutoModel/modeling_flint.hpp"
#include "models/flint/flm/aie2p/flint_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

/************              Flint family            **************/
Flint::Flint(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Flint") {}

void Flint::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    // generation_config.json and the model card: temperature 1.0, top_p 0.95, top_k 20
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
    _prefix_attach(lm_engine, flint_npu_state_api(lm_engine));
}

std::string Flint::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Flint::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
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

    // Prefix slots. The generation prompt ends with "<|assistant|>", which the next turn renders
    // the same way before this reply (history drops the reasoning, normalize_messages), so the
    // whole prompt can be saved. Boundary marker "<|user|>".
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|user|>", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string Flint::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string Flint::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
