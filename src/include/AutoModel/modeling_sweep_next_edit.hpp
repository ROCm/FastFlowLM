// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_sweep_next_edit.hpp
/// \brief Sweep Next-Edit (sweepai/sweep-next-edit): a raw-completion next-edit model
/// \author FastFlowLM Team
/// \note The model has no chat format. A prompt is tokenized as it is; messages go through the
///       package's chat_template.jinja, which only joins their contents. Generation stops at
///       <|endoftext|> or <|file_sep|> (eos_token_id in tokenizer_config.json).

#pragma once
#include "AutoModel/automodel.hpp"

class sweep_next_edit_npu;

class SweepNextEdit : public AutoModel {
public:
    SweepNextEdit(flm_rt::device* npu_device_inst);

    void load_model(std::string model_path, json model_info, int default_context_length = -1, bool enable_preemption = false, const std::string& backend = "") override;
    bool insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled = [] { return false; }) override;
    std::string generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os = std::cout) override;
    std::string apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools = nlohmann::ordered_json::object(), bool continue_final_message = false) override;
    bool tools_enabled() const override { return false; }

private:
    /// \brief greedy decoding with prompt-lookup guesses checked 8 at a time by the engine's check pass (the same
    ///        tokens as plain decoding: every row is picked by _sample() from logits equal to decode's)
    std::string _speculative_generate(sweep_next_edit_npu& engine, chat_meta_info_t& meta_info, int length_limit,
                                      std::ostream& os, std::function<bool()> is_cancelled);
};
