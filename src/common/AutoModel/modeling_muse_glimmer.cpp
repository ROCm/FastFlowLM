// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_muse_glimmer.cpp
/// \brief MuseGlimmer class
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note Muse Glimmer 1.5: recipient-addressed messages (<|start|>assistant to=R<|message|>..), atem XML tool
///       calls, a "Reasoning strength" line in the system message. A turn ends on <|eot|> (or <|end_of_text|>),
///       both in eos_token_id; <|eom|> ends a message, not the turn. The prompt ends with "<|start|>assistant",
///       which the next turn renders the same way, so the whole prompt can be saved.

#include "AutoModel/modeling_muse_glimmer.hpp"
#include "AutoModel/reasoning_effort_levels.hpp"
#include "models/muse_glimmer/flm/aie2p/muse_glimmer_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

/************              Muse Glimmer family            **************/
MuseGlimmer::MuseGlimmer(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "MuseGlimmer") {}

void MuseGlimmer::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    // generation_config.json: temperature 1.0, top_p 0.95, top_k 64
    sampler_config config;
    config.top_k = 64;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    _prefix_attach(lm_engine, muse_glimmer_npu_state_api(lm_engine));
}

std::string MuseGlimmer::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    // the template renders tool results itself (<|start|>tool f<|message|><tool_output name="f">..)
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["reasoning_effort"] = this->reasoning_effort;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool MuseGlimmer::configure_parameter(std::string parameter_name, const std::any& value) {
    if (parameter_name == "reasoning_effort") {
        try {
            const auto level = flm::muse_reasoning_effort(std::any_cast<std::string>(value));
            if (!level) {
                header_print("WARNING", "Reasoning effort must be none, minimal, low, medium, high, xhigh or max!");
                return true;
            }
            this->reasoning_effort = *level;
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "enable_think") {
        try {
            // the model always reasons: "off" is its shortest reasoning
            if (!std::any_cast<bool>(value)) this->reasoning_effort = "low";
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "toggle_think") {
        this->reasoning_effort = this->reasoning_effort == "low" ? "xhigh" : "low";
        header_print("FLM", "Reasoning effort: " << this->reasoning_effort);
        return true;
    }
    return this->AutoModel::configure_parameter(parameter_name, value);
}

bool MuseGlimmer::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.images.empty()) {
        header_print("WARNING", "Muse Glimmer is loaded without image input, ignoring " << input.images.size() << " image(s)");
        input.images.clear();
        input.image_payload_types.clear();
    }
    if (!input.audios.empty()) {
        header_print("WARNING", "Muse Glimmer does not take audio, ignoring " << input.audios.size() << " audio input(s)");
        input.audios.clear();
        input.audio_payload_types.clear();
    }

    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        for (const auto& item : input.messages) {
            nlohmann::ordered_json entry = item;
            entry.erase("audios");
            entry.erase("images");
            messages.push_back(entry);
        }
        input.messages = messages;
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a plain text prompt, usually from the CLI
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }
    std::vector<int> tokens = _encode_prompt(meta_info, input, templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // Prefix slots: the whole prompt is saved (trim 0); a user turn opens with "<|start|>user".
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string MuseGlimmer::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string MuseGlimmer::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
