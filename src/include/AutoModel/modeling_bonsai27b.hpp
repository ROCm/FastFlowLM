// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bonsai27b.hpp
/// \brief Bonsai27B class: frontend for Ternary Bonsai 2.5 27B (2-bit PQ2_0 hybrid DeltaNet + GQA).
/// \note Text-only Qwen3.5-27B architecture with toggleable `<think>` reasoning
///       (reasoning_effort: low / medium / xhigh) and Qwen XML tool calls.

#pragma once
#include "AutoModel/automodel.hpp"

#include <string>
#include <vector>

class Bonsai27B : public AutoModel {
private:
    bool enable_think = false;
    bool enable_tool = true;
    std::string reasoning_effort = "xhigh";
    std::vector<int> preamble_to_stream;

    bool loaded_enable_think = false;
    std::string loaded_reasoning_effort = "xhigh";

    void setup_tokenizer(std::string model_path);
    [[noreturn]] void fail_inference();

public:
    Bonsai27B(flm_rt::device* npu_device_inst);
    std::unique_ptr<AutoModel> make_prompt_renderer() const override;

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    bool thinking_enabled() const override { return this->enable_think; }
    bool tools_enabled() const override { return this->enable_tool; }

    void save_model_request_settings() override {
        loaded_enable_think = this->enable_think;
        loaded_reasoning_effort = this->reasoning_effort;
    }
    void restore_model_request_settings() override {
        this->enable_think = loaded_enable_think;
        this->reasoning_effort = loaded_reasoning_effort;
    }

    bool configure_parameter(std::string parameter_name, const std::any& value) override;
    using AutoModel::configure_parameter;
};
