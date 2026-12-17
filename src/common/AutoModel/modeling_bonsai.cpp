// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_bonsai.cpp
/// \brief Bonsai class: the frontend of Bonsai-8B (1-bit Qwen3-8B), copied from Qwen3 with thinking always off

#include "AutoModel/modeling_bonsai.hpp"
#include "models/bonsai/flm/aie2p/bonsai_npu.hpp"


Bonsai::Bonsai(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Bonsai") {}

std::unique_ptr<AutoModel> Bonsai::make_prompt_renderer() const {
    if (!chat_tmpl) return {};
    auto host = std::make_unique<Bonsai>(nullptr);
    host->chat_tmpl = std::make_unique<minja::chat_template>(
        chat_tmpl->source(), chat_tmpl->bos_token(), chat_tmpl->eos_token());
    host->extra_context = extra_context;
    host->enable_tool = enable_tool;
    return host;
}

void Bonsai::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->setup_tokenizer(model_path);
    this->sampler.reset();

    // generation_config.json of the upstream model
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.85;
    config.min_p = 0.0;
    config.temperature = 0.5;

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
}

void Bonsai::setup_tokenizer(std::string model_path) {
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

std::string Bonsai::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    if (!tools.empty() && this->enable_tool)
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message);
}

void Bonsai::fail_inference() {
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

bool Bonsai::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!input.prompt.empty()) { // a pure text, usually from the cli
        nlohmann::ordered_json messages;

        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = this->tokenizer->encode(templated_text);

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // The template's empty think block is left out of the prefill (decode() feeds it), because the next turn does not
    // render it. A continued message keeps all its tokens: they are the client's text, not the generation prompt.
    const size_t trim_tokens = meta_info.continue_final_message ? 0 : 4;

    // hardware: checkpoint and restore are causal_lm virtuals, so this works on
    // whichever backend's engine is loaded
    if (meta_info.restore_allowed) {
        const int restore_idx = this->lm_engine->restore();
        if (restore_idx >= 0) {
            this->total_tokens = restore_idx;
            this->token_history = checkpoint_his; // keeps _shared_insert's prefix matching in step with the restored KV cache
        }
    }

    size_t n = tokens.size();
    tokens.resize(n - trim_tokens);

    bool success = false;
    try {
        success = this->_shared_insert(meta_info, tokens, is_cancelled, nullptr, 0, input.requested_max_new_tokens);
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }

    checkpoint_his = token_history;
    this->lm_engine->checkpoint();
    return success;
}

std::string Bonsai::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    try {
        return this->decode(meta_info, length_limit, os, std::move(is_cancelled));
    } catch (const ModelRequestError&) {
        throw;
    } catch (...) {
        this->fail_inference();
    }
}

std::string Bonsai::decode(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    std::string token_str;
    int sampled_token;
    int last_sampled_token;
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();
    // A continued message trimmed nothing, so it starts from insert()'s sample.
    if (!meta_info.continue_final_message) {
        // The empty think block insert() trimmed is decoded here, four steps
        // the context has to have room for.
        if (this->total_tokens + 4 >= decode_cap) {
            header_print("WARNING", "Max length reached, stopping generation...");
            meta_info.stop_reason = MAX_LENGTH_REACHED;
            return result;
        }
        // Fed for the KV cache only, it never reaches the output. One prefill, as insert() would have run it
        // (decoded one at a time, Qwen3 drew bad logits after the "\n\n", issue #1264).
        std::vector<int> think_block = {think_start_id, 271, think_end_id, 271};
        this->_skip_insert_sample(meta_info);
        this->token_history.insert(this->token_history.end(), think_block.begin(), think_block.end());
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->prefill(think_block);
        this->profiler_list[DECODING_TIME].stop(3);   // as many steps as the timed forwards it replaces
        sampled_token = this->_sample(y, meta_info);

        // All four went through the engine, so all four occupy the context.
        this->total_tokens += 4;
        meta_info.generated_tokens++;
        last_sampled_token = sampled_token;
        // the loop forwards it like insert()'s sample, so history carries it too
        this->token_history.push_back(last_sampled_token);
        if (this->is_normal_token(last_sampled_token)) {
            token_str = this->tokenizer->run_time_decoder(last_sampled_token);
            result += token_str;
            os << token_str << std::flush;
        }
        if (this->is_eos(last_sampled_token)) {
            // the reply ended before it started; no engine has run the eos
            this->token_history.pop_back();
            meta_info.stop_reason = reason;
            return result;
        }
    }
    else {
        last_sampled_token = this->last_token;
        this->token_history.push_back(this->last_token);
        // the sample insert() took is the reply's first token, and counts toward the limit
        meta_info.generated_tokens++;
        if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1){
            token_str = this->tokenizer->run_time_decoder(last_sampled_token);
            result += token_str;
            os << token_str << std::flush;
        }
        if (this->is_eos(last_sampled_token)){
            // Sampled from the prefill, so no engine has run it.
            this->token_history.pop_back();
            meta_info.stop_reason = reason;
            return result;
        }
    }

    if (this->total_tokens >= decode_cap){
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
        reason = MAX_LENGTH_REACHED;
    }
    else while (true){
        if (this->total_tokens >= decode_cap){
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);
        this->total_tokens++;
        last_sampled_token = sampled_token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            token_str = this->tokenizer->run_time_decoder(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(sampled_token);
        if (this->is_eos(sampled_token)){
            meta_info.generated_tokens++;
            // The forward writes row total_tokens, which is past the end of the
            // engine's KV window once the context is full.
            if (this->forward_on_eos && this->total_tokens < decode_cap &&
                (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(last_sampled_token);
            } else {
                // The engine never ran it, so the next prompt has to carry it.
                this->token_history.pop_back();
            }
            break;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
            reason = MAX_LENGTH_REACHED;
            break;
        }
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one,
        // so the next prompt has to carry it.
        this->token_history.pop_back();
    }
    if (this->total_tokens >= decode_cap){
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    std::cout << std::endl;
    this->print_raw_output(result);
    return result;
}

std::string Bonsai::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
