// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bonsai.hpp
/// \brief Bonsai class: the frontend of Bonsai-8B (1-bit Qwen3-8B)
/// \note No thinking: the chat template always closes an empty think block.

#pragma once
#include "AutoModel/automodel.hpp"


class Bonsai : public AutoModel {
private:
    bool enable_tool = true;

    int think_start_id = 151667;
    int think_end_id = 151668;

    void setup_tokenizer(std::string model_path);
    std::string decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled);
    /// \brief clear the conversation after a failed inference and report it
    /// \throws ModelRequestError 500, asking for a reload when the backend is poisoned
    [[noreturn]] void fail_inference();

public:
    Bonsai(flm_rt::device* npu_device_inst);
    std::unique_ptr<AutoModel> make_prompt_renderer() const override;

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    bool thinking_enabled() const override { return false; }
    bool tools_enabled() const override { return this->enable_tool; }

    bool configure_parameter(std::string parameter_name, const std::any& value) override {
        if (parameter_name == "system_prompt") {
            try {
                this->user_system_prompt = std::any_cast<std::string>(value);
                this->extra_context["user_system_prompt"] = this->user_system_prompt;
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        return AutoModel::configure_parameter(parameter_name, value);
    }
};
