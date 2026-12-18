// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_sweep_next_edit.cpp
/// \brief Sweep Next-Edit frontend (raw completion, greedy by default)
/// \author FastFlowLM Team

#include "AutoModel/modeling_sweep_next_edit.hpp"
#include "models/sweep_next_edit/flm/aie2p/sweep_next_edit_npu.hpp"

SweepNextEdit::SweepNextEdit(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "SweepNextEdit") {}

void SweepNextEdit::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    sampler_config config;
    config.top_k = 1;
    config.top_p = 1.0f;
    config.min_p = 0.0f;
    config.temperature = 0.0f;
    config.rep_penalty = 1.0f;
    config.freq_penalty = 0.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, sweep_next_edit_npu_state_api(this->lm_engine));
}

std::string SweepNextEdit::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    return this->_render_chat_template(inputs, continue_final_message);
}

bool SweepNextEdit::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    std::string text;
    if (!input.messages.empty()) {
        text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else {
        text = input.prompt;
    }

    std::vector<int> tokens = this->tokenizer->encode(text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|file_sep|>current/", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string SweepNextEdit::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string SweepNextEdit::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->_shared_generate(meta_info, length_limit, os);
}
