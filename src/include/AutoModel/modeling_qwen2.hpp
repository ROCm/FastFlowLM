/// \file qwen2.hpp
/// \brief qwen2 class
/// \author FastFlowLM Team
/// \date 2025-09-04
/// \version 0.9.24
/// \note This is a source file for the qwen2 class

#pragma once
#include "AutoModel/automodel.hpp"



class Qwen2 : public AutoModel {
private:
    std::string current_model = "Qwen2";
    /// \brief Whether the request's tools are rendered into the prompt
    /// \note Only for a package whose catalog entry says its template renders them
    ///       (`tools`); every other Qwen2 package keeps a prompt without them and,
    ///       through tools_enabled(), gets no tool grammar and refuses a forced call.
    bool tools_in_prompt = false;

    void setup_tokenizer(std::string model_path);

protected:
    /// \brief Take from the catalog entry whether this package is shown the request's tools
    void configure_tools(const json& model_info);

public:
    Qwen2(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_inf, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    //void toggle_enable_think() override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool supports_continue_final_message() const override { return true; }
    /// \brief A package offers tool calls only when its prompt shows the model the tools
    bool tools_enabled() const override { return tools_in_prompt; }
    bool check_using_checkpint() {
		return false;
	}
};