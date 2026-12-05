// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4.hpp
/// \brief Qwen4 class
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note AutoModel wrapper for the Qwen4-35B-A3B engine (qwen4_moe_npu): ChatML turns, a reasoning
///       effort (xhigh, high, low or off) read by the template, which always opens `<think>`, and
///       Qwen XML tool calls. Text only.

#pragma once
#include "AutoModel/automodel.hpp"

/************              Qwen4 family            **************/
class Qwen4 : public AutoModel {
private:
    /// the template's reasoning_effort: "xhigh", "high" (its default), "low" or "off"
    std::string effort = "high";

public:
    Qwen4(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool thinking_enabled() const override {
        return this->effort != "off";
    }
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief enable_think / toggle_think / reasoning_effort and everything the base class handles
    /// \note reasoning_effort: "none" is off, "minimal" and "low" are low, "medium" and "high" are high,
    ///       "xhigh" and "max" are xhigh. Turning thinking on keeps an effort already set.
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think") {
            try {
                const bool on = std::any_cast<bool>(value);
                if (!on)
                    this->effort = "off";
                else if (this->effort == "off")
                    this->effort = "high";
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            try {
                const std::string e = std::any_cast<std::string>(value);
                if (e == "none" || e == "off")
                    this->effort = "off";
                else if (e == "minimal" || e == "low")
                    this->effort = "low";
                else if (e == "medium" || e == "high")
                    this->effort = "high";
                else if (e == "xhigh" || e == "max")
                    this->effort = "xhigh";
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium', 'high' or 'xhigh'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->effort = this->effort == "off" ? "high" : "off";
            return true;
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
