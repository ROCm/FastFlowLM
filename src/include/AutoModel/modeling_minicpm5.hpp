/// \file modeling_minicpm5.hpp
/// \brief MiniCPM5 class
/// \author FastFlowLM Team
/// \date 2026-12-03
/// \note Portions of this file consist of AI-generated content.
/// \note AutoModel wrapper for the MiniCPM5-15B-A2.5B engine (minicpm5_moe_npu): ChatML
///       turns, hybrid thinking (the template opens `<think>` unless enable_thinking is
///       false) and MiniCPM XML tool calls. Text only.

#pragma once
#include "AutoModel/automodel.hpp"

/************              MiniCPM5 family            **************/
class MiniCPM5 : public AutoModel {
private:
    /// the template opens a reasoning block (`<think>\n`) by default; turning it off renders `<think>\n\n</think>\n\n`
    bool enable_think = true;
    /// insert() left the "\n" after the generation prompt's `<think>` out of the prefill; generate() feeds it
    bool think_nl_held = false;
    static constexpr int kThinkStartId = 8;   // <think>
    static constexpr int kNewlineId = 220;    // "\n"; a past reply renders `<think>` + "\n\n" (one token) or "\n" + reasoning

public:
    MiniCPM5(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool thinking_enabled() const override {
        return this->enable_think;
    }
    bool supports_continue_final_message() const override {
        return true;
    }

    /// \brief enable_think / toggle_think / reasoning_effort ("none" turns thinking off) and everything the base class handles
    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "enable_think") {
            try {
                this->enable_think = std::any_cast<bool>(value);
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "reasoning_effort") {
            try {
                const std::string effort = std::any_cast<std::string>(value);
                if (effort == "high" || effort == "medium" || effort == "low")
                    this->enable_think = true;
                else if (effort == "none")
                    this->enable_think = false;
                else
                    header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium' or 'high'!");
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        else if (parameter_name == "toggle_think") {
            this->enable_think = !this->enable_think;
            return true;
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
