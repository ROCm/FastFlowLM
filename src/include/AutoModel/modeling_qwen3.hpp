/// \file qwen3.hpp
/// \brief qwen3 class
/// \author FastFlowLM Team
/// \date 2025-09-04
/// \version 0.9.24
/// \note This is a source file for the qwen3 class

#pragma once
#include "AutoModel/automodel.hpp"


/************              qwen3            **************/
class Qwen3 : public AutoModel {
private:

    bool enable_think = false;
    bool enable_tool = false;
    
    int think_start_id = 151667;
    int think_end_id = 151668;

    // bool skip_push_history = false;

    void setup_tokenizer(std::string model_path);
    std::string decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled);
    /// \brief clear the conversation after a failed inference and report it
    /// \throws ModelRequestError 500, asking for a reload when the backend is poisoned
    [[noreturn]] void fail_inference();

public:
    Qwen3(flm_rt::device* npu_device_inst);
    std::unique_ptr<AutoModel> make_prompt_renderer() const override;

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    //void toggle_enable_think() override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    bool supports_manual_thinking_budget() const override { return backend_id() == flm::backend::kFlmBackendId; }
    bool thinking_enabled() const override {
        return this->enable_think;
    }
    bool tools_enabled() const override {
        return this->enable_tool;
    }
    size_t prompt_trim_tokens(bool continue_final_message) const override {
        return (this->enable_think || continue_final_message) ? 0 : 4;
    }
    size_t generate_engine_lead(bool continue_final_message) const override {
        return (this->enable_think || continue_final_message) ? 0 : 4;
    }

    /// \brief Override configure_parameter to handle Qwen3-specific parameters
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
            std::string reasoning_effort;
            try {
                reasoning_effort = std::any_cast<std::string>(value);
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
        else if (parameter_name == "system_prompt") {
            try {
                this->user_system_prompt = std::any_cast<std::string>(value);
                this->extra_context["user_system_prompt"] = this->user_system_prompt;
                return true;
            } catch (const std::bad_any_cast&) {
                return false;
            }
        }
        // Call base class implementation for any unhandled parameters
        return AutoModel::configure_parameter(parameter_name, value);
    }
};

class Qwen3_IT : public AutoModel {
private:
    std::string current_model = "Qwen3_IT";

    void setup_tokenizer(std::string model_path);

public:
    Qwen3_IT(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    //void toggle_enable_think() override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    bool check_using_checkpint() {
		return false;
	}

};

class Qwen3_TK : public AutoModel {
private:
    std::string current_model = "Qwen3_TK";

    int think_marker_id;
    int think_start_id = 151667;
    int think_end_id = 151668;

    void setup_tokenizer(std::string model_path);

public:
    Qwen3_TK(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    //void toggle_enable_think() override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    };


/************              DeepSeek_r1_0528_8b            **************/
class DeepSeek_r1_0528_8b : public AutoModel {
private:
    std::string current_model = "DeepSeek_r1_0528_8b";

    int think_marker_id;
    int think_start_id = 151667;
    int think_end_id = 151668;
    
    void setup_tokenizer(std::string model_path);

public:
    DeepSeek_r1_0528_8b(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    //void toggle_enable_think() override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
};