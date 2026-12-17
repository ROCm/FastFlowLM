// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_gemma4_moe.cpp
/// \brief Gemma4_Moe: the Gemma4e wrapper over the gemma4_moe_npu engine (Gemma-4-26B-A4B-it)
/// \author FastFlowLM Team
/// \date 2026-12-15
#include "AutoModel/modeling_gemma4_moe.hpp"
#include "AutoModel/gemma4_12b_thought.hpp"
#include "models/gemma4_moe/flm/aie2p/gemma4_moe_npu.hpp"

#include <stdexcept>
#include <utility>

gemma4e_engine_config_t Gemma4_Moe::engine_config() const {
    if (dynamic_cast<gemma4_moe_npu*>(this->lm_engine) == nullptr) {
        throw std::runtime_error(
            "engine_config() was called on a Gemma4_Moe wrapper whose engine is not gemma4_moe_npu -- "
            "the vision path is not available on this backend");
    }
    if (!this->lm_config) {
        throw std::runtime_error("engine_config(): Gemma4_Moe has no config.json loaded");
    }
    // The gemma4e engines read the same GEMMA4E_* keys out of vision_config (load_vision_preprocess_parameters);
    // the 26B package ships the HF names, so those are the fallback.
    const nlohmann::json& vc = this->lm_config->sub("vision_config");
    gemma4e_engine_config_t cfg{};
    cfg.GEMMA4E_VISION_PATCH_SIZE = vc.value("GEMMA4E_VISION_PATCH_SIZE", vc.value("patch_size", 0u));
    cfg.GEMMA4E_POOLING_KERNEL_SIZE = vc.value("GEMMA4E_POOLING_KERNEL_SIZE", vc.value("pooling_kernel_size", 0u));
    cfg.GEMMA4E_VISION_RESCALE_FACTOR = vc.value("GEMMA4E_VISION_RESCALE_FACTOR", 1.0f / 255.0f);
    cfg.GEMMA4E_VISION_IMAGE_MEAN = vc.value("GEMMA4E_VISION_IMAGE_MEAN", 0.0f);
    cfg.GEMMA4E_VISION_IMAGE_STD = vc.value("GEMMA4E_VISION_IMAGE_STD", 1.0f);
    // No audio tower: the catalog entry has asr false, so insert() refuses audio before these are read.
    cfg.Gemma4E_Audio_resample_rate = 0;
    cfg.Gemma4E_Audio_conv2d_kernel_size = 0;
    cfg.Gemma4E_Audio_conv2d_Stride = 0;
    cfg.Gemma4e_Audio_conv2d_Padding = 0;
    if (cfg.GEMMA4E_VISION_PATCH_SIZE == 0 || cfg.GEMMA4E_POOLING_KERNEL_SIZE == 0) {
        throw std::runtime_error(
            "engine_config(): config.json vision_config has no patch_size / pooling_kernel_size -- "
            "this Gemma4_Moe package cannot take images");
    }
    return cfg;
}

const flm_state_api* Gemma4_Moe::engine_state_api() const {
    return gemma4_moe_npu_state_api(this->lm_engine);
}

bool Gemma4_Moe::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->turn_end_trim_ = 0;
    // generate() opens the channel from this flag. It depends only on the request, so it is set before any return;
    // the trim still cuts the channel only when the prompt ends with it (a tool-result turn does not).
    this->feed_empty_thought_ = flm::gemma4_feed_empty_thought(this->thinking_enabled(), meta_info.continue_final_message);
    return Gemma4e::insert(meta_info, input, std::move(is_cancelled));
}

size_t Gemma4_Moe::_prompt_tail_trim(const chat_meta_info_t& meta_info, const std::vector<int>& tokens) {
    // The two tails are exclusive: the channel, or a tool result followed by the turn end the template writes after a
    // reply with text and tool calls. Both are cut so that the snapshot of this prompt is a prefix of the next one.
    this->turn_end_trim_ = flm::gemma4_tool_turn_end_trim(this->thinking_enabled(), meta_info.continue_final_message, tokens);
    return flm::gemma4_empty_thought_trim(this->thinking_enabled(), meta_info.continue_final_message, tokens) +
           this->turn_end_trim_;
}

std::string Gemma4_Moe::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    if (!std::exchange(this->feed_empty_thought_, false)) {
        return Gemma4e::generate(meta_info, length_limit, os, std::move(is_cancelled));
    }
    const uint32_t turn_end = static_cast<uint32_t>(std::exchange(this->turn_end_trim_, 0));
    // The forwards below write rows total_tokens .. total_tokens + 3 (+2 for the turn end insert() cut): past the
    // engine's KV window they would corrupt it for every later request.
    if (this->total_tokens + 4 + turn_end > this->MAX_L) {
        header_print("WARNING", "Max length reached, stopping generation...");
        meta_info.stop_reason = MAX_LENGTH_REACHED;
        return {};
    }
    // Fed for the KV cache only, they never reach the output. insert()'s sample, taken after the reply's header, is
    // dropped: the reply's first token is sampled after the channel instead.
    this->_skip_insert_sample(meta_info);
    std::vector<int> fed;
    if (turn_end > 0) {
        // the turn end after the tool result, which the template wrote and insert() left out of the snapshot
        fed = {flm::kGemma4TurnEnd, flm::kGemma4NewlineToken};
    }
    for (const int t : {flm::kGemma4ChannelBegin, flm::kGemma4ThoughtToken, flm::kGemma4NewlineToken, flm::kGemma4ChannelEnd}) {
        fed.push_back(t);
    }
    for (size_t i = 0; i < fed.size(); i++) {
        this->token_history.push_back(fed[i]);
        buffer<bf16> y = this->lm_engine->forward(fed[i]);
        if (i + 1 == fed.size()) {
            this->last_token = this->_sample(y, meta_info);
        }
    }
    this->total_tokens += static_cast<uint32_t>(fed.size());
    // Gemma4e::generate takes last_token as the reply's first token, as it takes insert()'s sample
    return Gemma4e::generate(meta_info, length_limit, os, std::move(is_cancelled));
}
