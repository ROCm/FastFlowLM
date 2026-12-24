// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen4.cpp
/// \brief Qwen4 class
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note Qwen4: ChatML, a system line that sets the reasoning effort, `<think>` opened by every generation prompt
///       (and closed right away when the effort is off), Qwen XML tool calls
///       (`<tool_call><function=f><parameter=k>v</parameter></function></tool_call>`).

#include "AutoModel/modeling_qwen4.hpp"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>

#include "utils/utils.hpp"
#include "metrices.hpp"

/************              Qwen4 family            **************/
Qwen4::Qwen4(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "Qwen4") {}

void Qwen4::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();
    this->effort = "high";   // the template's default

    // the model card's thinking-mode setting: temperature 1.0, top_p 0.95, top_k 20, min_p 0
    sampler_config config;
    config.top_k = 20;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    // The engine cuts a speculative block after its first stop token (qwen4-dflash2), so it needs the list is_eos() tests
    if (auto* engine = dynamic_cast<qwen4_moe_npu*>(this->lm_engine)) engine->set_stop_tokens(this->eos_token_ids);
    // the core engine keeps no prefix slots: the slot state API is the NPU2 engine's
    const bool core = this->backend_id() == flm::backend::kCoreBackendId;
    // the NPU2 prefill computes a row the same way only in a pass that starts on a multiple of 64 rows (its GDN
    // chunks and attention tiles), so the shared heads end on one: a resumed prompt gives what one pass gives
    // (Q4M_HEAD_ALIGN: another multiple, 1: the heads where the user turns start)
    if (!core) {
        const char* e = std::getenv("Q4M_HEAD_ALIGN");
        this->prefix_cache_.head_align = e ? static_cast<size_t>(std::max(1, std::atoi(e))) : 64;
    }
    _prefix_attach(lm_engine, core ? nullptr : qwen4_moe_state_api(lm_engine), qwen4_moe_npu::image_token_id);
}

std::string Qwen4::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    // the effort alone: the template refuses an enable_thinking that contradicts it
    inputs.extra_context["reasoning_effort"] = this->effort;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool Qwen4::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    const bool core = this->backend_id() == flm::backend::kCoreBackendId;
    if (core) {
        bool has_image = !input.images.empty();
        for (const auto& item : input.messages) {
            if (item.contains("images") && !item["images"].empty()) has_image = true;
        }
        if (has_image)
            throw ModelRequestError(400, false,
                "Qwen4 on backend 'core' runs text only; this request has images");
    }
    qwen4_moe_image_payload_t image_payload;
    image_payload.num_images = 0;
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        // the REST API leaves a user message's images in "images", beside its text: the template wants content parts
        nlohmann::ordered_json messages = nlohmann::ordered_json::array();
        for (const auto& item : input.messages) {
            if (!item.contains("images")) {
                messages.push_back(item);
                continue;
            }
            nlohmann::ordered_json content = nlohmann::ordered_json::array();
            for (const auto& img : item["images"]) {
                // decoded first: an image that fails gets no placeholder, so the payload stays in step with the prompt
                if (!img.is_string() || !this->add_image(img.get<std::string>(), true, image_payload)) {
                    header_print("ERROR", "Skipping an image that failed to load; prefilling the text only for it");
                    continue;
                }
                content.push_back({ {"type", "image"}, {"image", "<image>"} });
            }
            content.push_back({ {"type", "text"}, {"text", item["content"]} });
            nlohmann::ordered_json message = item;
            message.erase("images");
            message["content"] = content;
            messages.push_back(message);
        }
        templated_text = this->apply_chat_template(messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a plain text prompt, usually from the CLI, with its image files
        nlohmann::ordered_json content = nlohmann::ordered_json::array();
        for (const auto& img : input.images) {
            if (!this->add_image(img, false, image_payload)) {
                header_print("ERROR", "Skipping image that failed to load: " << img);
                continue;
            }
            content.push_back({ {"type", "image"}, {"image", img} });
        }
        nlohmann::ordered_json messages;
        if (content.empty()) {
            messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        } else {
            content.push_back({ {"type", "text"}, {"text", input.prompt} });
            messages.push_back({ {"role", "user"}, {"content", content} });
        }
        templated_text = this->apply_chat_template(messages);
    }
    if (image_payload.num_images > 0) {
        header_print("FLM", "Total images: " << image_payload.num_images);
    }

    // each image's placeholder becomes one token per merge x merge patches of its grid
    const std::vector<int> rendered = _encode_prompt(meta_info, input, templated_text);
    std::vector<int> tokens;
    std::vector<size_t> image_token_counts;
    const qwen4_moe_npu* eng = reinterpret_cast<qwen4_moe_npu*>(this->lm_engine);
    // read only with images: the core engine is no qwen4_moe_npu and refused them above
    const int merge = image_payload.images.empty() ? 1 : static_cast<int>(eng->QWEN4_MOE_IMAGE_MERGE_SIZE);
    tokens.reserve(rendered.size());
    for (int id : rendered) {
        if (id != qwen4_moe_npu::image_token_id || image_token_counts.size() >= image_payload.images.size()) {
            tokens.push_back(id);
            continue;
        }
        const qwen4_moe_image_t& image = image_payload.images[image_token_counts.size()];
        const size_t n = static_cast<size_t>(image.grid_h * image.grid_w / (merge * merge));
        tokens.insert(tokens.end(), n, qwen4_moe_npu::image_token_id);
        image_token_counts.push_back(n);
    }
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    // ---- prefix slots: resume from the longest saved prefix of this prompt ----
    // The next turn renders this reply as "<|im_start|>assistant\n<think>" + reasoning + "</think>" + content,
    // the same tokens the generation prompt ends with, so the whole prompt is fed and saved (nothing trimmed).
    std::vector<uint64_t> image_hashes;   // over the full payload, before the prompt cache drops any image
    if (!image_payload.images.empty()) {
        image_hashes = prefix_image_hashes(image_payload, eng->QWEN4_MOE_PATCH_SIZE, eng->QWEN4_MOE_TEMPORAL_PATCH_SIZE);
    }
    this->_validate_prompt_capacity(meta_info, tokens.size(), 0, input.requested_max_new_tokens);
    const bool slot_mode = this->_prefix_slot_mode(meta_info, tokens.size(), 0);
    std::vector<int> full_tokens;   // what this prompt leaves in the engine
    size_t match_len = 0;
    if (slot_mode) {
        full_tokens = tokens;
        match_len = this->_prefix_resume(this->prefix_cache_, full_tokens, image_hashes);
    } else {
        this->_prefix_legacy_path();
    }

    // ---- prompt cache: drop the images the engine already holds ----
    std::vector<prompt_media_t> media;
    prompt_media_from_counts(tokens, qwen4_moe_npu::image_token_id, image_token_counts, prompt_media_t::kImage, media);
    // 0 means "not hashed": never use it as a hash
    for (size_t i = 0; i < media.size() && i < image_hashes.size(); i++) {
        media[i].hash = image_hashes[i] != 0 ? image_hashes[i] : 1;
    }
    const prompt_reuse_t plan = this->_plan_reuse(tokens, media);
    const size_t images_to_drop = std::min(plan.skipped_media[prompt_media_t::kImage], image_payload.images.size());
    if (images_to_drop > 0) {
        size_t bf16_to_drop = 0;
        for (size_t i = 0; i < images_to_drop; i++) {
            const qwen4_moe_image_t& image = image_payload.images[i];
            bf16_to_drop += static_cast<size_t>(image.grid_h) * eng->QWEN4_MOE_PATCH_SIZE * static_cast<size_t>(image.grid_w) *
                            eng->QWEN4_MOE_PATCH_SIZE * 3u * eng->QWEN4_MOE_TEMPORAL_PATCH_SIZE;
        }
        image_payload.images.erase(image_payload.images.begin(), image_payload.images.begin() + images_to_drop);
        image_payload.num_images -= static_cast<unsigned>(images_to_drop);
        image_payload._data__processed.erase(image_payload._data__processed.begin(),
                                             image_payload._data__processed.begin() +
                                                 std::min(bf16_to_drop, image_payload._data__processed.size()));
    }
    // one past the last image token, relative to the tokens that survive _shared_insert's skip: the first prefill
    // chunk holds every image
    const int last_image_token_index = static_cast<int>(plan.media_end);
    const bool has_images = image_payload.num_images > 0;
    if (slot_mode) {
        return this->_prefix_insert(this->prefix_cache_, meta_info, tokens, full_tokens, image_hashes, match_len, "<|im_start|>user",
                                    has_images ? static_cast<void*>(&image_payload) : nullptr, last_image_token_index, is_cancelled);
    }
    if (!has_images && core) {
        return this->_core_insert(meta_info, tokens, is_cancelled);
    }
    if (!has_images) {
        return this->_shared_insert(meta_info, tokens, is_cancelled);
    }
    return this->_shared_insert(meta_info, tokens, is_cancelled, &image_payload, last_image_token_index);
}

bool Qwen4::_core_insert(chat_meta_info_t& meta_info, std::vector<int>& tokens, std::function<bool()> is_cancelled) {
    const auto is_prefix = [&tokens](const std::vector<int>& held) {
        return !held.empty() && held.size() < tokens.size() && std::equal(held.begin(), held.end(), tokens.begin());
    };
    // the live history wins when it still matches: it holds the reply as well
    if (meta_info.restore_allowed && !is_prefix(this->token_history) && is_prefix(this->checkpoint_his)) {
        const int restored = this->lm_engine->restore();
        if (restored == static_cast<int>(this->checkpoint_his.size())) {
            this->total_tokens = restored;
            this->_restore_history();
        }
    }
    const bool success = this->_shared_insert(meta_info, tokens, is_cancelled);
    if (success) {
        this->_checkpoint_history();
        this->lm_engine->checkpoint();
    }
    return success;
}

std::string Qwen4::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<qwen4_moe_npu*>(this->lm_engine);
    // FLM_DISABLE_SPECULATION=1 decodes one token at a time with the drafter loaded, to compare against plain
    // decoding (output, logprobs) on the same build
    const char* no_spec = std::getenv("FLM_DISABLE_SPECULATION");
    const bool disabled = no_spec != nullptr && no_spec[0] != '\0' && std::strcmp(no_spec, "0") != 0;
    if (engine == nullptr || disabled || !engine->supports_speculation()) {
        return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
    }
    std::string result = this->_speculative_generate(meta_info, length_limit, os, is_cancelled);
    // A drafter that drafts badly costs only speed (verify overrides every rejected draft), so say how it did.
    // Counted since the session started (clear_context()).
    if (engine->speculation_cycles() > 0) {
        if (!this->log_raw_output) std::cout << std::endl;
        header_print("FLM", engine->speculation_stats() + ".");
    }
    return result;
}

std::string Qwen4::_speculative_generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os,
                                         std::function<bool()> is_cancelled) {
    auto* engine = static_cast<qwen4_moe_npu*>(this->lm_engine);   // generate() checked the type
    if (!this->sampler) throw std::runtime_error("speculation needs a sampler");
    std::string result;
    assert(this->last_token != -1);
    stop_reason_t reason = EOT_DETECTED;

    // Who picks each verify row's token. A greedy request without penalties or a constraint takes the row's argmax,
    // which the engine finds itself. Every other request has every row picked by _sample_row(), so it gets _sample()'s
    // constraint mask, the EOS mask of ignore_eos / min_tokens, the penalties and the seeded draw. The draft is a
    // fixed token (a one-hot q), so keeping it when the draw lands on it and committing the draw otherwise is
    // speculative sampling: every committed token is distributed as plain decoding would draw it.
    // The sampler's rule: a temperature below 1e-6 is greedy (sampler_temp_apply).
    const bool greedy = this->sampler->top_k == 1 || this->sampler->temperature < 1e-6f;
    const bool penalties = this->sampler->rep_penalty != 1.0f || this->sampler->freq_penalty != 0.0f ||
                           this->sampler->pre_penalty != 0.0f;
    std::vector<int> chosen;   // the tokens the chooser picked in the current speculate() call
    // Cleared on every way out, so the next request does not inherit this one's sampler or constraint.
    struct chooser_guard {
        qwen4_moe_npu* engine = nullptr;
        ~chooser_guard() { if (this->engine) this->engine->set_speculation_chooser({}); }
    } guard;
    if (!greedy || penalties || meta_info.constraint) {
        // The engine asks rows in order and stops asking after the first token that differs from its draft or is a
        // stop token, so the chooser sees exactly the committed tokens. An exception out of _sample_row() goes
        // through the engine, which cuts the whole block back before rethrowing it. The constraint is read on every
        // row: under ignore_eos an EOS-only grammar drops it.
        engine->set_speculation_chooser([this, &meta_info, &chosen, greedy, penalties](int row_idx, const float* row,
                                                                                         int vocab) {
            int token = 0;
            if (greedy && !penalties && !meta_info.constraint) {
                for (int i = 1; i < vocab; i++) if (row[i] > row[token]) token = i;
            } else {
                token = this->_sample_row(row, vocab, meta_info, row_idx, greedy && !penalties);
            }
            chosen.push_back(token);
            return token;
        });
        guard.engine = engine;
    }
    // The drafter always drafts 7 (the verify runs blocks of 8); fewer are accepted near the length limits.
    const int SPEC_MAX_DRAFT = 7;
    bool spec_enabled = true;

    int last_sampled_token = this->last_token;
    this->token_history.push_back(this->last_token);
    // the sample insert() took is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1) {
        std::string token_str = this->token_text(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;
    }
    if (this->is_eos(last_sampled_token) && !meta_info.ignore_eos) {
        // Sampled from the prefill, so no engine has run it.
        this->token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }
    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    const uint32_t decode_cap = this->decode_cap();

    // Commit one token as _shared_generate does: stream it, record it, test the stops. A speculative block ends at
    // its first stop token (the engine has the eos list), so an eos out of a block is its last token, the one a block
    // leaves without a K/V row, and the forward() below gives it its row as in the plain loop.
    auto consume = [&](int token) -> bool {
        this->total_tokens++;
        last_sampled_token = token;
        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(token)) {   // filter out special tokens
            std::string token_str = this->token_text(token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(token);
        if (this->is_eos(token) && !meta_info.ignore_eos) {
            meta_info.generated_tokens++;
            if (this->forward_on_eos && this->total_tokens < decode_cap &&
                (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(token);
                this->total_tokens++;
            } else {
                // The engine never ran it, so the next prompt has to carry it.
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
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
        reason = MAX_LENGTH_REACHED;
    }
    else while (true) {
        if (this->total_tokens >= decode_cap) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        // A block of n tokens has its first n - 1 in the caches already, so it must end within the length limit and
        // the context: size it to the tokens left, and decode the last one plainly.
        const int tokens_left = std::min<int>(
            (length_limit > 0) ? length_limit - meta_info.generated_tokens : SPEC_MAX_DRAFT + 1,
            static_cast<int>(decode_cap - this->total_tokens));
        // Without a chooser the rows are the engine's raw argmax, past _sample()'s EOS mask: while ignore_eos /
        // min_tokens forbids an EOS, such a request decodes one token at a time.
        const bool eos_suppressed = meta_info.ignore_eos || meta_info.generated_tokens < meta_info.min_tokens;
        if (spec_enabled && tokens_left > 1 && (guard.engine != nullptr || !eos_suppressed)) {
            this->profiler_list[DECODING_TIME].start();
            chosen.clear();
            std::vector<int> accepted = engine->speculate(last_sampled_token, std::min(SPEC_MAX_DRAFT, tokens_left - 1));
            if (guard.engine && accepted != chosen && !accepted.empty()) {
                // the engine committed tokens the chooser did not pick: decode the rest of the reply one at a time
                size_t at = 0;
                while (at < accepted.size() && at < chosen.size() && accepted[at] == chosen[at]) at++;
                header_print("WARNING", "speculation committed " << accepted.size() << " token(s) for "
                             << chosen.size() << " chosen, first difference at row " << at
                             << "; speculation is off for the rest of this reply");
                spec_enabled = false;
            }
            // charged to the tokens out of it, so tok/s stays comparable with plain decoding; a declined step's token is
            // the forward() below, which counts it
            this->profiler_list[DECODING_TIME].stop(accepted.size());
            // The first cycle after a prompt brings the prompt's taps into the drafter: prompt work, moved to prefill.
            if (const uint64_t prime_us = engine->last_speculation_prime_us()) {
                this->profiler_list[DECODING_TIME].add_time(-static_cast<int64_t>(prime_us));
                this->profiler_list[PREFILL_TIME].add_time(static_cast<int64_t>(prime_us));
            }
            if (!accepted.empty()) {
                meta_info.insert_sample_pending = false;
                // These never went through _sample(), so their logprobs come from the verify rows they were taken from.
                const float* rows = nullptr;
                int row_count = 0, vocab = 0;
                if (meta_info.logprobs_top_n >= 0) {
                    rows = engine->last_speculation_logits(row_count, vocab);
                    if (!rows || row_count < static_cast<int>(accepted.size())) {
                        throw std::runtime_error("logprobs: the engine returned " + std::to_string(row_count) +
                                                 " logits rows for " + std::to_string(accepted.size()) +
                                                 " speculated tokens");
                    }
                }
                bool go_on = true;
                for (size_t i = 0; i < accepted.size(); i++) {
                    const int tok = accepted[i];
                    if (rows) {
                        const float* row = rows + i * static_cast<size_t>(vocab);
                        sample_logprobs_t raw;
                        raw.top_n = meta_info.logprobs_top_n;
                        raw_logprobs(row, vocab, raw);
                        meta_info.last_sample_logged = this->_record_logprob(meta_info, tok, row[tok], raw);
                    }
                    if (!(go_on = consume(tok))) break;
                }
                if (!go_on) break;
                // Asked once per block: the block's tokens are in the caches already, so it cannot end inside one.
                if (this->_stop_generation(meta_info)) {
                    reason = MAX_LENGTH_REACHED;
                    break;
                }
                continue;
            }
            // Empty: the engine declined this step (no room for 8 more rows under the context length, or its guard found
            // the drafts accepted too rarely to beat plain decoding); decode plainly.
        }

        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);

        if (!consume(sampled_token)) break;
        if (this->_stop_generation(meta_info)) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one, so the next prompt has to carry it.
        this->token_history.pop_back();
    }
    if (reason == MAX_LENGTH_REACHED && this->total_tokens >= decode_cap) {
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    if (this->log_raw_output) {
        std::cout << std::endl;
        this->print_raw_output(result);
    }
    return result;
}

std::string Qwen4::show_profile() {
    std::string ss = this->AutoModel::show_profile();
    // Decoding has phases with unrelated costs (extend, draft, verify, commit) inside one speculate() call; the engine
    // times them. Empty before the first cycle, so the plain tag's profile is unchanged.
    if (auto* engine = dynamic_cast<qwen4_moe_npu*>(this->lm_engine)) ss += engine->speculation_timing();
    return ss;
}

void Qwen4::clear_context() {
    this->AutoModel::clear_context();
    // The engine counts cycles since it was loaded; a session is the runtime's notion, so the reset is here.
    if (auto* engine = dynamic_cast<qwen4_moe_npu*>(this->lm_engine)) engine->reset_speculation_stats();
}

std::string Qwen4::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
