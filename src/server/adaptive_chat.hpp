/// \file adaptive_chat.hpp
/// \brief Dedicated local Chat policy, before generic normalization can erase unsupported intent.
#pragma once

#include "AutoModel/backend_contract.hpp"
#include "models/qwen4/adaptive/text_prompt.hpp"
#include "openai_generation_params.hpp"

#include <algorithm>
#include <string_view>

namespace flm::qwen4::adaptive {

namespace chat_policy {

using Json = nlohmann::ordered_json;

enum class Field { keep, ignore, refuse };

inline bool any_of(std::string_view key, std::initializer_list<std::string_view> names) {
    return std::find(names.begin(), names.end(), key) != names.end();
}

/// Null, false, zero, "" and an empty container all ask for nothing.
inline bool unset(const Json& v) {
    return v.is_null() || v == false || (v.is_number() && v == 0) || (v.is_string() && v == "") ||
           (v.is_structured() && v.empty());
}

/// A thinking switch in any spelling. This backend only has thinking off.
inline Field thinking(std::string_view name, const Json& v) {
    if (any_of(name, {"think", "thinking", "enable_thinking", "enabled"}))
        return unset(v) || (v.is_object() && v.contains("type") && v["type"] == "disabled")
                   ? Field::keep : Field::refuse;
    if (any_of(name, {"reasoning_effort", "effort"}))
        return unset(v) || v == "none" || v == "off" ? Field::keep : Field::refuse;
    if (any_of(name, {"max_tokens", "budget_tokens", "thinking_budget"}))
        return unset(v) ? Field::keep : Field::refuse;
    return Field::ignore;
}

/// Refuse only a known feature that would change the answer if it were
/// dropped. Like llama.cpp and vLLM, ignore names nobody here knows.
inline Field request_field(std::string_view key, const Json& v) {
    if (any_of(key, {"model", "messages", "stream", "n", "max_tokens", "max_completion_tokens", "temperature",
                     "top_p", "min_p", "top_k", "seed", "presence_penalty", "frequency_penalty",
                     "repetition_penalty", "repeat_last_n", "stream_options", "reasoning", "chat_template_kwargs"}))
        return Field::keep;
    if (key == "backend")
        return v == "" || v == backend::kAdaptiveMoeBackendId ? Field::keep : Field::refuse;
    if (any_of(key, {"think", "thinking", "enable_thinking", "reasoning_effort", "thinking_budget"}))
        return thinking(key, v);
    if (any_of(key, {"request_id", "user"}) && v.is_string()) return Field::keep;

    bool off = key != "batch_messages";
    if (any_of(key, {"tools", "functions", "stop", "stop_token_ids", "logit_bias", "logprobs", "top_logprobs", "ignore_eos",
                     "min_tokens", "continue_final_message", "grammar", "json_schema",
                     "structured_outputs", "guided_json", "guided_regex", "guided_choice", "guided_grammar",
                     "echo", "chat_template"}))
        off = unset(v);
    else if (any_of(key, {"tool_choice", "function_call"}))
        off = unset(v) || v == "none" || v == "auto";
    else if (key == "response_format")
        off = unset(v) || (v.is_object() && v.contains("type") && v["type"] == "text");
    else if (key == "add_generation_prompt")
        off = v.is_null() || v == true;
    else if (key == "modalities")
        off = unset(v) || (v.is_array() && std::all_of(v.begin(), v.end(), [](const Json& m) { return m == "text"; }));
    return off ? Field::ignore : Field::refuse;
}

/// Names come from the client: list each once, short and printable.
inline void note(std::string& names, std::string_view name) {
    constexpr size_t limit = 400;
    if (names.size() >= limit) return;
    std::string item;
    for (char c : name.substr(0, 40)) item += c > ' ' && c < 127 && c != ',' ? c : '?';
    if ((", " + names + ", ").find(", " + item + ", ") != std::string::npos) return;
    if (!names.empty()) names += ", ";
    names += item;
    if (names.size() >= limit) names += ", ...";
}

/// Reduce each message to the role and text that the template reads. Leave
/// anything with other meaning in place, for check_messages to refuse.
inline Json plain_messages(const Json& messages, std::string& ignored) {
    Json out = messages;
    if (!out.is_array()) return out;
    const auto reduce = [&](Json& item, std::string_view a, std::string_view b,
                            std::initializer_list<std::string_view> meaningful) {
        if (!item.is_object()) return;
        for (auto it = item.begin(); it != item.end();) {
            if (it.key() == a || it.key() == b || (any_of(it.key(), meaningful) && !unset(it.value()))) {
                ++it;
                continue;
            }
            if (!it.value().is_null()) note(ignored, "messages[]." + it.key());
            it = item.erase(it);
        }
    };
    for (auto& m : out) {
        reduce(m, "role", "content", {"tool_calls", "function_call", "tool_call_id", "images", "audio", "prefix", "partial"});
        if (m.is_object() && m.contains("content") && m["content"].is_array())
            for (auto& part : m["content"]) reduce(part, "type", "text", {"image_url", "input_audio", "video_url", "file"});
    }
    return out;
}

} // namespace chat_policy

/// Only a single-local catalog calls this. Check again after waiting for the
/// exclusive turn: a second call changes nothing and reports nothing. On
/// success `request` holds only what this backend obeys, and `ignored`
/// receives the dropped names. On error `request` is unchanged.
inline std::optional<nlohmann::ordered_json> check_text_chat(nlohmann::ordered_json& request,
        const auto& catalog, const std::string& tag, std::string* ignored = nullptr) {
    using error_model::make_error;
    using chat_policy::Field;
    if (!request.is_object()) return make_error(400, "The request body must be a JSON object.");
    if (auto e = openai::validate_generation_params(request, true)) return e;
    const auto model = request.find("model");
    if (model != request.end() && !model->is_null() && *model != "model-faker" &&
        catalog.rectify_model_tag(model->get_ref<const std::string&>()) != tag)
        return make_error(404, "The requested model is not served by this local server.", "model");

    const auto messages = request.find("messages");
    if (messages == request.end()) return make_error(400, "Expected Qwen4 text messages", "messages");
    std::string names;
    auto plain = chat_policy::plain_messages(*messages, names);
    try {
        TextPrompt::check_messages(plain);
    } catch (const std::invalid_argument& e) {
        return make_error(400, e.what(), "messages");
    }

    // The generic validator above owns numeric ranges and sampling types.
    // Null means unset. Check every spelling, not just whichever one wins
    // precedence in a more capable frontend.
    auto accepted = nlohmann::ordered_json::object();
    for (const auto& [key, value] : request.items()) {
        const auto rule = value.is_null() ? Field::keep : chat_policy::request_field(key, value);
        if (rule == Field::refuse) return make_error(400, "Unsupported parameter for Qwen4 text chat", key);
        if (rule == Field::ignore) {
            chat_policy::note(names, key);
            continue;
        }
        if (!value.is_null() && chat_policy::any_of(key, {"think", "thinking", "enable_thinking", "reasoning_effort",
                                                          "thinking_budget"})) {
            accepted["think"] = false; // later code knows fewer spellings of "off"
            continue;
        }
        if (value.is_null() || (key != "reasoning" && key != "chat_template_kwargs" && key != "stream_options")) {
            accepted[key] = value;
            continue;
        }
        if (!value.is_object()) return make_error(400, "Expected an object", key);
        auto options = nlohmann::ordered_json::object();
        for (const auto& [name, option] : value.items()) {
            auto nested = Field::ignore;
            if (key != "stream_options") nested = chat_policy::thinking(name, option);
            else if (name == "include_usage")
                nested = option.is_null() || option.is_boolean() ? Field::keep : Field::refuse;
            if (nested == Field::refuse) return make_error(400, "Unsupported option for Qwen4 text chat", key);
            if (nested == Field::keep && key != "stream_options") accepted["think"] = false;
            else if (nested == Field::keep) options[name] = option;
            else if (!option.is_null()) chat_policy::note(names, key + "." + name);
        }
        if (key == "stream_options") accepted[key] = std::move(options);
    }
    accepted["messages"] = std::move(plain);
    // Never give the sentinel a shortcut around provider resolution.
    accepted["model"] = tag;
    request = std::move(accepted);
    if (ignored) *ignored = std::move(names);
    return std::nullopt;
}

} // namespace flm::qwen4::adaptive
