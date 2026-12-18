// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_flint.hpp
/// \brief Flint class
/// \author FastFlowLM Team
/// \date 2026-12-16
/// \note AutoModel wrapper for the Flint 1.1 (40B-A2.5B) engine (flint_npu): GLM-style
///       turns (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`), GLM XML
///       tool calls, and reasoning the model opens itself (`<think>`): the template has
///       no thinking switch. Text only.

#pragma once
#include "AutoModel/automodel.hpp"

/************              Flint family            **************/
class Flint : public AutoModel {
public:
    Flint(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    /// the model decides per turn whether to reason; there is nothing to turn off
    bool thinking_enabled() const override {
        return true;
    }
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief the thinking switches are refused (the template has none); everything else goes to the base class
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think" || parameter_name == "reasoning_effort" || parameter_name == "toggle_think") {
            return false;
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
