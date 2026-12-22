// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bonsai27b.cpp
/// \brief Bonsai27B class: frontend for Ternary Bonsai 2.5 27B (2-bit PQ2_0 hybrid DeltaNet + GQA).

#include "AutoModel/modeling_bonsai27b.hpp"
#include "models/bonsai27b/flm/aie2p/bonsai27b_npu.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>

namespace {

std::string lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

}  // namespace

Bonsai27B::Bonsai27B(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Bonsai27B") {}

std::unique_ptr<AutoModel> Bonsai27B::make_prompt_renderer() const {
    if (!chat_tmpl) return {};
    auto host = std::make_unique<Bonsai27B>(nullptr);
    host->chat_tmpl = std::make_unique<minja::chat_template>(
        chat_tmpl->source(), chat_tmpl->bos_token(), chat_tmpl->eos_token());
    host->extra_context = extra_context;
    host->enable_think = enable_think;
    host->enable_tool = enable_tool;
    host->reasoning_effort = reasoning_effort;
    return host;
}

void Bonsai27B::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    this->sampler.reset();

    this->enable_tool = true;
    this->enable_think = false;
    this->reasoning_effort = "xhigh";

    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.8f;
    config.min_p = 0.0f;
    config.temperature = 0.7f;
    config.rep_penalty = 1.0f;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 0.0f;

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, bonsai27b_npu_state_api(this->lm_engine));
}

void Bonsai27B::setup_tokenizer(std::string model_path) {
    (void)this->_shared_setup_tokenizer(model_path);
}

std::string Bonsai27B::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (this->enable_think) {
        inputs.extra_context["reasoning_effort"] = this->reasoning_effort;
    }
    if (!tools.empty() && this->enable_tool) {
        inputs.tools = tools;
    }
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Bonsai27B::configure_parameter(std::string parameter_name, const std::any& value) {
    if (parameter_name == "enable_think") {
        try {
            this->enable_think = std::any_cast<bool>(value);
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "reasoning_effort") {
        try {
            const std::string level = lower_ascii(std::any_cast<std::string>(value));
            if (level == "none" || level == "off") {
                this->enable_think = false;
            } else if (level == "minimal" || level == "low") {
                this->enable_think = true;
                this->reasoning_effort = "low";
            } else if (level == "medium") {
                this->enable_think = true;
                this->reasoning_effort = "medium";
            } else if (level == "high" || level == "xhigh" || level == "max") {
                this->enable_think = true;
                this->reasoning_effort = "xhigh";
            } else {
                header_print("WARNING", "Reasoning effort must be 'none', 'low', 'medium', 'high' or 'xhigh'!");
            }
            return true;
        } catch (const std::bad_any_cast&) {
            return false;
        }
    }
    if (parameter_name == "toggle_think") {
        this->enable_think = !this->enable_think;
        return true;
    }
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

void Bonsai27B::fail_inference() {
    if (std::current_exception()) {
        try { throw; }
        catch (const std::exception& e) { header_print("ERROR", "inference failed: " << e.what()); }
        catch (...)                     { header_print("ERROR", "inference failed: non-std exception"); }
    }
    const bool poisoned = this->backend_ && this->backend_->poisoned();
    this->_shared_after_inference_failure(poisoned);
    throw ModelRequestError(500, true, poisoned
        ? "Inference failed; unload/reload is required because the model is poisoned"
        : "Inference failed; the current conversation was cleared");
}

bool Bonsai27B::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) {
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    } else if (!meta_info.text_completion) {
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = this->_encode_prompt(meta_info, input, templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // The chat template's generation prompt ends with:
    //   thinking on : "<think>\n"                (2 tokens)
    //   thinking off: "<think>\n\n</think>\n\n"   (4 tokens)
    // Prefill the full prompt including the preamble; echo "<think>\n" in generate() when thinking is on.
    this->preamble_to_stream.clear();
    if (this->enable_think && !meta_info.preserve_prompt_tokens() && tokens.size() >= 2) {
        this->preamble_to_stream.assign(tokens.end() - 2, tokens.end());
    }

    try {
        if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
            const bool inserted = this->_prefix_text_insert(
                meta_info, tokens, 0, "<|im_start|>user", is_cancelled, input.requested_max_new_tokens);
            if (!inserted) {
                checkpoint_his.clear();
                return false;
            }
            this->_checkpoint_history();
            this->lm_engine->checkpoint();
            return true;
        }
        this->_prefix_legacy_path();
        if (meta_info.restore_allowed) {
            const int restore_idx = this->lm_engine->restore();
            if (restore_idx >= 0) {
                this->total_tokens = restore_idx;
                this->_restore_history();
            }
        }
        const bool success = this->_shared_insert(
            meta_info, tokens, is_cancelled, nullptr, 0, input.requested_max_new_tokens);
        if (success) {
            this->_checkpoint_history();
            this->lm_engine->checkpoint();
        }
        return success;
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }
}

std::string Bonsai27B::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    try {
        std::string result;
        assert(this->last_token != -1);

        for (int id : this->preamble_to_stream) {
            std::string token_str = this->tokenizer->run_time_decoder(id);
            result += token_str;
            os << token_str << std::flush;
        }
        if (this->total_tokens >= this->decode_cap()) {
            header_print("WARNING", "Max length reached, stopping generation...");
            meta_info.stop_reason = MAX_LENGTH_REACHED;
            return result;
        }
        result += this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
        return result;
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }
}

std::string Bonsai27B::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
