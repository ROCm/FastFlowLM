/// \file adaptive_chat.hpp
/// \brief Dedicated local Chat policy, before generic normalization can erase unsupported intent.
#pragma once

#include "AutoModel/backend_contract.hpp"
#include "models/qwen4/adaptive/text_prompt.hpp"
#include "openai_generation_params.hpp"

namespace flm::qwen4::adaptive {

/// Only a single-local catalog calls this. Check again after waiting for the
/// exclusive turn. Package identity and headroom require the live owner later.
inline std::optional<nlohmann::ordered_json> check_text_chat(nlohmann::ordered_json& request,
        const auto& catalog, const std::string& tag) {
    using error_model::make_error;
    if (!request.is_object()) return make_error(400, "The request body must be a JSON object.");
    if (auto e = openai::validate_generation_params(request, true)) return e;
    const auto model = request.find("model");
    if (model != request.end() && !model->is_null() && *model != "model-faker" &&
        catalog.rectify_model_tag(model->get_ref<const std::string&>()) != tag)
        return make_error(404, "The requested model is not served by this local server.", "model");

    const auto messages = request.find("messages");
    if (messages == request.end()) return make_error(400, "Expected Qwen4 text messages", "messages");
    try {
        TextPrompt::check_messages(*messages);
    } catch (const std::invalid_argument& e) {
        return make_error(400, e.what(), "messages");
    }

    // The generic validator above owns numeric ranges and sampling types.
    // Null means unset. Check every spelling, not just whichever one wins
    // precedence in a more capable frontend.
    for (const auto& [key, value] : request.items()) {
        if (value.is_null() || key == "model" || key == "messages" || key == "stream" ||
            key == "n" || key == "max_tokens" || key == "max_completion_tokens" ||
            key == "temperature" || key == "top_p" || key == "min_p" || key == "top_k" ||
            key == "seed" || key == "presence_penalty" || key == "frequency_penalty" ||
            key == "repetition_penalty" || key == "repeat_last_n") continue;
        if (key == "backend" && (value == "" || value == backend::kAdaptiveMoeBackendId)) continue;
        if ((key == "request_id" || key == "user") && value.is_string()) continue;
        if ((key == "think" || key == "logprobs" || key == "continue_final_message" ||
             key == "parallel_tool_calls" || key == "ignore_eos") && value == false) continue;
        if (key == "min_tokens" && value == 0) continue;
        if (key == "tools" && value.is_array() && value.empty()) continue;
        if (key == "response_format" && value.size() == 1 && value.contains("type") && value["type"] == "text")
            continue;
        if (key == "reasoning_effort" && value == "none") continue;
        if ((key == "reasoning" || key == "chat_template_kwargs" || key == "stream_options") && value.is_object()) {
            for (const auto& [name, option] : value.items()) {
                if (option.is_null()) continue;
                if (key == "stream_options" && name == "include_usage" && option.is_boolean()) continue;
                if (key == "reasoning" && (((name == "enabled" || name == "exclude") && option == false) ||
                                          (name == "effort" && option == "none"))) continue;
                if (key == "chat_template_kwargs" && ((name == "enable_thinking" && option == false) ||
                                                     (name == "reasoning_effort" && option == "off"))) continue;
                return make_error(400, "Unsupported option for Qwen4 text chat", key);
            }
            continue;
        }
        return make_error(400, "Unsupported parameter for Qwen4 text chat", key);
    }
    // Never give the sentinel a shortcut around provider resolution.
    request["model"] = tag;
    return std::nullopt;
}

} // namespace flm::qwen4::adaptive
