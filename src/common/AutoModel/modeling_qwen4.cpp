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
    _prefix_attach(lm_engine, qwen4_moe_state_api(lm_engine), qwen4_moe_npu::image_token_id);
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
    else { // a plain text prompt, usually from the CLI, with its image files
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
    const std::vector<int> rendered = this->tokenizer->encode(templated_text);
    std::vector<int> tokens;
    std::vector<size_t> image_token_counts;
    const qwen4_moe_npu* eng = reinterpret_cast<qwen4_moe_npu*>(this->lm_engine);
    const int merge = static_cast<int>(eng->QWEN4_MOE_IMAGE_MERGE_SIZE);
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
    if (!has_images) {
        return this->_shared_insert(meta_info, tokens, is_cancelled);
    }
    return this->_shared_insert(meta_info, tokens, is_cancelled, &image_payload, last_image_token_index);
}

std::string Qwen4::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string Qwen4::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
