// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4_moe.hpp
/// \brief Qwen4_MOE AutoModel wrapper class (text-only v1)
#pragma once

#include "AutoModel/automodel.hpp"
#include <vector>

/************              Qwen4_MOE            **************/
class Qwen4_MOE : public AutoModel {
private:
    bool enable_think = false;
    bool enable_tool = true;

    int think_start_id = 248068;
    int think_end_id = 248069;
    int newline_id = 198;
    int double_newline_id = 271;

    /// \brief Generation-prompt suffix held back from insert() so prefix slots match across turns
    std::vector<int> held_preamble_tokens_;
    /// \brief True when held_preamble_tokens_ should be emitted into the output stream (thinking on)
    bool emit_held_preamble_ = false;

    void setup_tokenizer(std::string model_path);

    /// \brief Hand the loaded engine to the prefix cache (when it exports qwen4_moe_state_api)
    void _attach_prefix_cache();

    /// \brief MTP speculative decode loop (delegates to qwen4_moe_npu::speculate when mtp.q4nx is loaded)
    std::string _speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; });

public:
    Qwen4_MOE(flm_rt::device* npu_device_inst);

    std::unique_ptr<AutoModel> make_prompt_renderer() const override;

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    void clear_context() override;

    chat_template_type_t get_chat_template_type() override {
        return chat_template_type_t::chat_ml;
    }

    bool supports_continue_final_message() const override {
        return true;
    }

    bool thinking_enabled() const override {
        return this->enable_think;
    }

    bool tools_enabled() const override {
        return this->enable_tool;
    }

    /// \brief Configure a parameter with type-erased value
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
                const std::string reasoning_effort = std::any_cast<std::string>(value);
                if (reasoning_effort == "high" || reasoning_effort == "medium" || reasoning_effort == "low")
                    this->enable_think = true;
                else if (reasoning_effort == "none")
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
