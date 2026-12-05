// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4_moe.cpp
/// \brief Qwen4_MOE AutoModel implementation (text-only v1)

#include "AutoModel/modeling_qwen4_moe.hpp"
#include "metrices.hpp"
#include "models/qwen4_moe/flm/aie2p/qwen4_moe_npu.hpp"

#include <utility>

/************              Qwen4_MOE family            **************/
Qwen4_MOE::Qwen4_MOE(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Qwen4_MOE") {}

std::unique_ptr<AutoModel> Qwen4_MOE::make_prompt_renderer() const {
    if (!this->chat_tmpl) return {};
    auto host = std::make_unique<Qwen4_MOE>(nullptr);
    host->chat_tmpl = std::make_unique<minja::chat_template>(
        this->chat_tmpl->source(), this->chat_tmpl->bos_token(), this->chat_tmpl->eos_token());
    host->extra_context = this->extra_context;
    host->enable_think = this->enable_think;
    host->enable_tool = this->enable_tool;
    host->think_start_id = this->think_start_id;
    host->think_end_id = this->think_end_id;
    host->newline_id = this->newline_id;
    host->double_newline_id = this->double_newline_id;
    return host;
}

void Qwen4_MOE::_attach_prefix_cache() {
    this->_prefix_attach(this->lm_engine, qwen4_moe_state_api(this->lm_engine));
}

void Qwen4_MOE::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    if (auto* q4 = dynamic_cast<qwen4_moe_npu*>(this->lm_engine)) {
        q4->set_stop_tokens(this->eos_token_ids);
    }
    this->sampler.reset();
    this->held_preamble_tokens_.clear();
    this->emit_held_preamble_ = false;

    this->enable_tool = true;

    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.8f;
    config.min_p = 0.0f;
    config.temperature = 0.7f;
    config.rep_penalty = 1.0f;
    config.freq_penalty = 0.0f;
    config.pre_penalty = 1.5f;  // Qwen model card: presence_penalty 1.5 (subtracted, 0 = neutral)

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_attach_prefix_cache();
}

void Qwen4_MOE::setup_tokenizer(std::string model_path) {
    (void)this->_shared_setup_tokenizer(model_path);
    if (this->tokenizer) {
        const int ts = this->tokenizer->token_to_id("<think>");
        if (ts >= 0) this->think_start_id = ts;
        const int te = this->tokenizer->token_to_id("</think>");
        if (te >= 0) this->think_end_id = te;
        const std::vector<int> nl = this->tokenizer->encode("\n");
        if (nl.size() == 1) this->newline_id = nl[0];
        const std::vector<int> dnl = this->tokenizer->encode("\n\n");
        if (dnl.size() == 1) this->double_newline_id = dnl[0];
    }
}

void Qwen4_MOE::clear_context() {
    this->held_preamble_tokens_.clear();
    this->emit_held_preamble_ = false;
    AutoModel::clear_context();
}

std::string Qwen4_MOE::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->enable_tool) {
        inputs.tools = tools;
    }
    return this->_render_chat_template(inputs, continue_final_message);
}

bool Qwen4_MOE::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    this->held_preamble_tokens_.clear();
    this->emit_held_preamble_ = false;

    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }

    // Text-only v1 wrapper: warn and drop any images or audio clips rather than failing.
    if (!input.images.empty()) {
        header_print("WARNING", "Qwen4_MOE is text-only in v1; ignoring " << input.images.size() << " image(s)");
    }
    if (!input.audios.empty()) {
        header_print("WARNING", "Qwen4_MOE is text-only in v1; ignoring " << input.audios.size() << " audio clip(s)");
    }

    if (!input.messages.empty()) {
        nlohmann::ordered_json sanitized_messages = nlohmann::ordered_json::array();
        bool dropped_msg_images = false;
        bool dropped_msg_audios = false;
        for (const auto& item : input.messages) {
            nlohmann::ordered_json clean_item = item;
            if (clean_item.contains("images")) {
                if (!clean_item["images"].empty()) dropped_msg_images = true;
                clean_item.erase("images");
            }
            if (clean_item.contains("audios")) {
                if (!clean_item["audios"].empty()) dropped_msg_audios = true;
                clean_item.erase("audios");
            }
            sanitized_messages.push_back(std::move(clean_item));
        }
        if (dropped_msg_images) {
            header_print("WARNING", "Qwen4_MOE is text-only in v1; stripped images from chat messages");
        }
        if (dropped_msg_audios) {
            header_print("WARNING", "Qwen4_MOE is text-only in v1; stripped audios from chat messages");
        }
        templated_text = this->apply_chat_template(sanitized_messages, input.tools, meta_info.continue_final_message);
    }
    else {
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages, input.tools, meta_info.continue_final_message);
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // Prefix slots: hold back the template's trailing think preamble (<think>\n when
    // thinking is on, or <think>\n\n</think>\n\n when thinking is off) so the cached
    // prefix ends at the assistant header and matches subsequent turns. A continued
    // message keeps all its tokens unchanged.
    const size_t n = tokens.size();
    if (!meta_info.continue_final_message) {
        if (this->enable_think && n >= 2 &&
            tokens[n - 2] == this->think_start_id &&
            tokens[n - 1] == this->newline_id) {
            this->held_preamble_tokens_ = { this->think_start_id, this->newline_id };
            this->emit_held_preamble_ = true;
        } else if (!this->enable_think && n >= 4 &&
                   tokens[n - 4] == this->think_start_id &&
                   tokens[n - 3] == this->double_newline_id &&
                   tokens[n - 2] == this->think_end_id &&
                   tokens[n - 1] == this->double_newline_id) {
            this->held_preamble_tokens_ = {
                this->think_start_id,
                this->double_newline_id,
                this->think_end_id,
                this->double_newline_id
            };
            this->emit_held_preamble_ = false;
        }
    }

    const size_t trim_tokens = this->held_preamble_tokens_.size();
    if (this->_prefix_slot_mode(meta_info, tokens.size(), trim_tokens)) {
        const bool ok = this->_prefix_text_insert(
            meta_info, tokens, trim_tokens, "<|im_start|>user",
            std::move(is_cancelled), input.requested_max_new_tokens);
        if (!ok) {
            this->held_preamble_tokens_.clear();
            this->emit_held_preamble_ = false;
        }
        return ok;
    }
    this->_prefix_legacy_path();

    if (meta_info.restore_allowed) {
        const int restore_idx = this->lm_engine->restore();
        if (restore_idx >= 0) {
            this->total_tokens = restore_idx;
            this->_restore_history();
        }
    }

    tokens.resize(n - trim_tokens);

    const bool success = this->_shared_insert(
        meta_info, tokens, std::move(is_cancelled), nullptr, 0, input.requested_max_new_tokens);
    if (!success) {
        this->held_preamble_tokens_.clear();
        this->emit_held_preamble_ = false;
        return false;
    }

    this->_checkpoint_history();
    this->lm_engine->checkpoint();
    return true;
}

std::string Qwen4_MOE::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    std::string preamble_out;

    if (!this->held_preamble_tokens_.empty()) {
        const std::vector<int> preamble = std::move(this->held_preamble_tokens_);
        this->held_preamble_tokens_.clear();
        const bool emit_preamble = this->emit_held_preamble_;
        this->emit_held_preamble_ = false;

        const uint32_t decode_cap = this->decode_cap();
        if (this->total_tokens + preamble.size() >= decode_cap) {
            header_print("WARNING", "Max length reached, stopping generation...");
            meta_info.stop_reason = MAX_LENGTH_REACHED;
            return preamble_out;
        }

        if (!emit_preamble) {
            // Fed for the KV cache only; never reaches output or constraint.
            this->_skip_insert_sample(meta_info);
        }

        buffer<bf16> y;
        for (int tok : preamble) {
            this->token_history.push_back(tok);
            if (emit_preamble) {
                this->_force_token(meta_info, tok);
            }
            this->profiler_list[DECODING_TIME].start();
            y = this->lm_engine->forward(tok);
            this->profiler_list[DECODING_TIME].stop(1);
            if (emit_preamble) {
                const std::string token_str = this->token_text(tok);
                preamble_out += token_str;
                os << token_str << std::flush;
            }
        }
        this->total_tokens += static_cast<uint32_t>(preamble.size());
        this->last_token = this->_sample(y, meta_info);
        meta_info.insert_sample_pending = true;
    }

    if (this->lm_engine && this->lm_engine->supports_speculation()) {
        std::string body = this->_speculative_generate(meta_info, length_limit, os, std::move(is_cancelled));
        if (auto* q4 = dynamic_cast<qwen4_moe_npu*>(this->lm_engine)) {
            if (q4->speculation_cycles() > 0) {
                if (!this->log_raw_output) std::cout << std::endl;
                header_print("FLM", q4->speculation_stats() + ".");
            }
        }
        return preamble_out + body;
    }

    return preamble_out + this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
}

std::string Qwen4_MOE::_speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    auto* q4_engine = dynamic_cast<qwen4_moe_npu*>(this->lm_engine);
    const bool greedy = this->sampler && (this->sampler->top_k == 1 || this->sampler->temperature < 1e-6f);
    bool spec_enabled = this->lm_engine && this->lm_engine->supports_speculation() &&
                        (q4_engine != nullptr || (greedy && !meta_info.constraint && meta_info.logprobs_top_n < 0)) &&
                        (meta_info.logprobs_top_n < 0) &&
                        !(no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0);
    if (!spec_enabled) {
        return this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled));
    }

    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    std::vector<int> chosen;
    std::exception_ptr chooser_error;
    struct chooser_guard {
        qwen4_moe_npu* engine = nullptr;
        ~chooser_guard() {
            if (engine) {
                engine->set_speculation_chooser({});
                engine->set_speculation_sampling({});
            }
        }
    } guard;

    bool using_chooser = false;
    if (q4_engine != nullptr && !greedy && !meta_info.constraint) {
        // Exact Leviathan et al. speculative rejection sampling in engine (lossless target distribution!)
        if (!this->sampler) throw std::runtime_error("speculation needs a sampler");
        qwen4_moe_npu::speculation_sampling_params sp;
        sp.temperature = this->sampler->temperature;
        sp.top_k = this->sampler->top_k;
        sp.top_p = this->sampler->top_p;
        sp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        q4_engine->set_speculation_sampling(sp);
        guard.engine = q4_engine;
    } else if (q4_engine != nullptr && meta_info.constraint) {
        using_chooser = true;
        if (!this->sampler) throw std::runtime_error("speculation needs a sampler");
        auto stopped = std::make_shared<bool>(false);
        q4_engine->set_speculation_chooser([this, &meta_info, stopped, greedy, &chosen, &chooser_error](
                                               int row_idx, const float* row, int vocab) {
            auto argmax = [row, vocab]() {
                int best = 0;
                for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
                return best;
            };
            if (*stopped) return argmax();
            try {
                const int token = (greedy && !meta_info.constraint)
                                      ? argmax()
                                      : this->_sample_row(row, vocab, meta_info, row_idx, greedy);
                chosen.push_back(token);
                if (this->is_eos(token)) *stopped = true;
                return token;
            } catch (...) {
                chooser_error = std::current_exception();
                *stopped = true;
                return argmax();
            }
        });
        guard.engine = q4_engine;
    }

    const int SPEC_MAX_DRAFT = 7;
    header_print("FLM", "Speculative decoding enabled (Qwen4 MTP blk.40 + q4k_mm8).");

    int last_sampled_token = this->last_token;
    this->token_history.push_back(this->last_token);
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1) {
        std::string token_str = this->tokenizer->run_time_decoder(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;
    }
    if (this->is_eos(last_sampled_token)) {
        this->token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    const uint32_t decode_cap = this->decode_cap();

    auto consume = [&](int token) -> bool {
        this->total_tokens++;
        last_sampled_token = token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(token)) {
            std::string token_str = this->tokenizer->run_time_decoder(token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(token);
        if (this->is_eos(token)) {
            meta_info.generated_tokens++;
            if (this->forward_on_eos && this->total_tokens < decode_cap &&
                (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(token);
            } else {
                this->token_history.pop_back();
            }
            return false;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
            reason = MAX_LENGTH_REACHED;
            return false;
        }
        return true;
    };

    if (this->total_tokens >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    } else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
        reason = MAX_LENGTH_REACHED;
    } else while (true) {
        if (this->total_tokens >= decode_cap) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }

        const int tokens_left = std::min<int>(
            (length_limit > 0) ? length_limit - meta_info.generated_tokens : SPEC_MAX_DRAFT + 1,
            static_cast<int>(decode_cap - this->total_tokens));
        const bool eos_suppressed = meta_info.ignore_eos || meta_info.generated_tokens < meta_info.min_tokens;

        if (spec_enabled && tokens_left > 1 && (!eos_suppressed || (guard.engine && !greedy))) {
            this->profiler_list[DECODING_TIME].start();
            chosen.clear();
            std::vector<int> accepted = this->lm_engine->speculate(
                last_sampled_token, std::min(SPEC_MAX_DRAFT, tokens_left - 1));
            if (chooser_error) std::rethrow_exception(chooser_error);
            if (using_chooser && accepted != chosen) {
                header_print("WARNING", "speculation committed " << accepted.size()
                             << " token(s) for " << chosen.size() << " chosen; disabling speculation for rest of reply");
                spec_enabled = false;
            }
            this->profiler_list[DECODING_TIME].stop(accepted.empty() ? 1 : static_cast<int>(accepted.size()));

            if (const uint64_t prime_us = this->lm_engine->last_speculation_prime_us()) {
                this->profiler_list[DECODING_TIME].add_time(-static_cast<int64_t>(prime_us));
                this->profiler_list[PREFILL_TIME].add_time(static_cast<int64_t>(prime_us));
            }

            if (!accepted.empty()) {
                bool go_on = true;
                for (int tok : accepted) {
                    if (!(go_on = consume(tok))) break;
                }
                if (!go_on) break;
                continue;
            }
        }

        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);

        if (!consume(sampled_token)) break;
    }

    meta_info.decoding_duration = static_cast<uint64_t>(
        time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1000ull;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        this->token_history.pop_back();
    }
    if (reason == MAX_LENGTH_REACHED && this->total_tokens >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    return result;
}

std::string Qwen4_MOE::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
