/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rest_handler.cpp
 * \brief RestHandler class and related declarations
 * \author FastFlowLM Team
 * \date 2025-08-05
 *  \version 0.9.24
 */
#include "rest_handler.hpp"
#include "model_residency.hpp"
#include "error_model.hpp"
#include "http_guard.hpp"
#include "openai_generation_params.hpp"
#include "openai_response_id.hpp"
#include "prompt_tokens.hpp"
#include "wstream_buf.hpp"
#include "streaming_ostream.hpp"
#include "streaming_ostream_openai.hpp"
#include "chat_core.hpp"
#include "chat_logprobs.hpp"
#include "protocol_openai_chat.hpp"
#include "protocol_responses.hpp"
#include "anthropic_request.hpp"
#include "protocol_anthropic.hpp"
#include "audio/audio_decoder.hpp"
#include "image/image_reader.hpp"
#include "image/raw_rgb8.hpp"
#include "base64.hpp"
#include "chat/message_roles.hpp"
#include "chat/active_tool_reasoning.hpp"
#include "chat/positional_tool_results.hpp"
#include "utils/log_privacy.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include "AutoModel/modeling_gpt_oss.hpp"
#include "AutoModel/modeling_hy_memory.hpp"
#include "AutoModel/modeling_inkling2.hpp"
#include "AutoModel/modeling_minicpm_v.hpp"
#include "AutoModel/modeling_qwen3_asr.hpp"
#include "AutoModel/modeling_qwen3_5vl.hpp"
#include "whisper/transcript_format.hpp"
#include <sstream>
#include <iostream>
#include <thread>
#include <chrono>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include "server.hpp"
#ifdef _WIN32
#include <windows.h>
#endif

namespace {
std::uint64_t available_host_mib() {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        return std::min(status.ullAvailPhys, status.ullAvailPageFile) >> 20;
#endif
    return 0; // No reliable measurement: switch instead of co-loading.
}
// A failure is a value (chat_error) until a route writes it in its protocol's shape.
// The *Response functions below write the same values as OpenAI's error object.

/// \brief A failure the model reported about this request
chat_error model_error(const ModelRequestError& error) {
    return {error.http_code(), flm::error_model::normalize_type(error.type(), error.http_code()),
            error.what(), error.param(), error.session_cleared()};
}

/// \brief An exception on a chat route: the model's own error, a 400 client type/arg fault, or a 500
/// \param stage where it was caught; see flm::error_model::exception_error
chat_error staged_exception_error(const std::exception& error, flm::error_model::Stage stage) {
    if (const auto* request_error = dynamic_cast<const ModelRequestError*>(&error))
        return model_error(*request_error);
    const auto ev = flm::error_model::exception_error(error, stage);
    return {ev.status, ev.type, ev.message, ev.param, ev.session_cleared};
}

/// \brief An exception while the handler reads the request or anywhere in it
chat_error exception_error(const std::exception& error) {
    return staged_exception_error(error, flm::error_model::Stage::Request);
}

/// \brief An exception that escaped prefill, generation or finishing the reply: a JSON access
///        error there comes from model files or output, not from the request, so it is a 500
chat_error engine_exception_error(const std::exception& error) {
    return staged_exception_error(error, flm::error_model::Stage::Engine);
}

/// \brief insert() returned false without being cancelled: the reason the model gave, if any
chat_error prefill_failed_error(const chat_meta_info_t& meta_info) {
    const auto ev = flm::error_model::prefill_error(meta_info.error_code, meta_info.error_message);
    return {ev.status, ev.type, ev.message, ev.param, ev.session_cleared};
}

/// \brief A model name the catalog does not have: a 404, as OpenAI's
chat_error unknown_model_error(const std::string& model) {
    return {404, "invalid_request_error", "The model '" + model + "' does not exist. Please check with `flm list`.",
            "model", std::nullopt};
}

/// \brief A known model, or the loaded one, cannot be used
/// \note "model-faker" is what a request without "model" names while nothing is loaded: the request is at fault
chat_error model_load_failed_error(const std::string& model, const std::string& refusal) {
    if (model == "model-faker") {
        return {400, "invalid_request_error", "No model is loaded; name one in 'model'.", "model", std::nullopt};
    }
    return {500, "server_error", refusal.empty() ? "Failed to load " + model + " model!" : refusal,
            std::string(), std::nullopt};
}

/// \brief The engine's stop reason as the reason a chat turn ended
chat_finish chat_finish_from(stop_reason_t reason) {
    switch (reason) {
        case EOT_DETECTED: return chat_finish::STOP;
        case MAX_LENGTH_REACHED: return chat_finish::LENGTH;
        case CANCEL_DETECTED: return chat_finish::CANCEL;
        case TOOL_DETECTED: return chat_finish::TOOL_CALLS;
        case ERROR_DETECTED: break;
    }
    return chat_finish::FAILED;
}

json ModelErrorResponse(const ModelRequestError& error) {
    return openai_error_json(model_error(error));
}

/// \brief Canonical error body for an exception escaping a handler; server.cpp formats it into the
///        route's wire protocol (OpenAI on /v1/*, Ollama on /api/*, System One on /v1/systemone).
json ExceptionResponse(const std::exception& error) {
    return openai_error_json(exception_error(error));
}

/// \brief ExceptionResponse for an exception that escaped prefill, generation or finishing the reply
json EngineExceptionResponse(const std::exception& error) {
    return openai_error_json(engine_exception_error(error));
}

/// \brief The reply when insert() returned false without being cancelled: the reason the model gave, if any
json PrefillFailedResponse(const chat_meta_info_t& meta_info) {
    return openai_error_json(prefill_failed_error(meta_info));
}

/// \brief The reply to a model name the catalog does not have: a 404, as OpenAI's
json UnknownModelResponse(const std::string& model) {
    return openai_error_json(unknown_model_error(model));
}

/// \brief The reply when a known model, or the loaded one, cannot be used
json ModelLoadFailedResponse(const std::string& model, const std::string& refusal) {
    return openai_error_json(model_load_failed_error(model, refusal));
}

// Keep Ollama's string-valued error body while setting the HTTP status.
json OllamaErrorResponse(const json& response) {
    const auto& error = response.at("error");
    return {{"__http_status", error.at("code")},
            {"__http_body", {{"error", error.at("message")}}}};
}

/// \brief One line per finished request in the server log, streamed or not, whatever the client asked for
/// \note The prefix "Request done:" is stable so tools can grep it
void log_request_summary(const chat_meta_info_t& m, size_t kv_used, size_t kv_max) {
    const double prefill_s = static_cast<double>(m.prefill_duration) / 1e9;
    const double decode_s = static_cast<double>(m.decoding_duration) / 1e9;
    const auto new_prompt = m.prompt_tokens > m.cached_prompt_tokens ? m.prompt_tokens - m.cached_prompt_tokens : 0;
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << "Request done: prompt " << m.prompt_tokens << " tokens";
    if (m.cached_prompt_tokens > 0) os << " (" << m.cached_prompt_tokens << " cached)";
    os << " (prefill " << prefill_s << " s" << std::setprecision(2);
    if (prefill_s > 0) os << ", " << new_prompt / prefill_s << " tok/s";
    os << "), generated " << m.generated_tokens << " tokens (decode "
       << std::setprecision(3) << decode_s << " s" << std::setprecision(2);
    if (decode_s > 0) os << ", " << m.generated_tokens / decode_s << " tok/s";
    os << "), kv " << kv_used << "/" << kv_max
       << ", finish " << stop_reason_to_string(m.stop_reason);
    header_print("FLM", os.str());
}

/// \brief Whether a request sets a field
/// \note Some clients send null for every option they leave unset, so null
///       counts as not set; json::value() and conversions throw on it instead.
bool has_value(const json& request, const char* key) {
    auto it = request.find(key);
    return it != request.end() && !it->is_null();
}

/// \brief A request field, or the fallback when it is missing or null
template <typename T>
T value_or(const json& request, const char* key, T fallback) {
    return has_value(request, key) ? request.at(key).get<T>() : fallback;
}
}

static bool starts_with_ci(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    if (s.size() < n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(s[i])) != prefix[i]) return false;
    }
    return true;
}

/// @brief Validate an inline image and leave the bare base64 spelling the model expects.
/// @note The declared MIME type is advisory; the decoder selects the format from the bytes.
static bool validate_inline_image(std::string& url, ImageReader& reader, std::string& why) {
    if (url.empty()) {
        why = "the image data is empty";
        return false;
    }
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://")) {
        why = "remote image URLs are not supported; send the image inline as a base64 data URL "
              "(data:image/png;base64,...)";
        return false;
    }
    size_t payload_start = 0;
    if (starts_with_ci(url, "data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string::npos) {
            why = "malformed data URL: no ',' before the image data";
            return false;
        }
        std::string header = url.substr(5, comma - 5);
        std::transform(header.begin(), header.end(), header.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        const std::string media_type = header.substr(0, header.find(';'));
        if (media_type.rfind("image/", 0) != 0) {
            why = "data URL media type is not an image";
            return false;
        }
        if (header.size() < 7 || header.compare(header.size() - 7, 7, ";base64") != 0) {
            why = "data URL must be base64-encoded (data:image/...;base64,...)";
            return false;
        }
        payload_start = comma + 1;
    }
    if (payload_start == url.size()) {
        why = "the image data is empty";
        return false;
    }
    std::string encoded;
    try {
        encoded = base64::from_base64(std::string_view(url).substr(payload_start));
    }
    catch (const std::runtime_error&) {
        why = "the image data is not valid base64";
        return false;
    }
    if (!reader.validate_image_bytes(encoded, why)) return false;
    url.erase(0, payload_start);
    return true;
}

/// @brief Check what the audio readers can decode, independent of the model's resample rate or channels.
/// @note Runs during pre-load validation, so each inline clip in the conversation history is base64-decoded
///       and probed on every turn before the model is loaded.
static bool validate_inline_audio(const std::string& data, std::string& why) {
    if (data.empty()) {
        why = "the audio data is empty";
        return false;
    }
    if (starts_with_ci(data, "data:")) {
        why = "send raw base64 audio, not a data URL";
        return false;
    }
    std::string bytes;
    try {
        bytes = base64::from_base64(data);
    }
    catch (const std::runtime_error&) {
        why = "the audio data is not valid base64";
        return false;
    }
    return audio::probe_audio_file(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), why);
}

/// @brief Check inline Chat media before loading/configuring a model or merging adjacent turns.
/// @note Validate the supplied spellings without flattening; typed parts still replace legacy arrays at flattening.
static std::optional<chat_error> validate_chat_media(json& messages, bool use_source_paths = false) {
    ImageReader image_reader;
    auto invalid = [use_source_paths](std::string param, std::string why) -> chat_error {
        // Anthropic wire formatting prepends `param + ": "` to `message` in error_model::body_for.
        if (use_source_paths) {
            return {400, "invalid_request_error", std::move(why), std::move(param), std::nullopt};
        }
        return {400, "invalid_request_error", param + ": " + why, param, std::nullopt};
    };
    for (size_t m = 0; m < messages.size(); ++m) {
        auto& message = messages[m];
        if (!message.is_object()) continue;  // message structure is checked separately
        const std::string message_param = "messages[" + std::to_string(m) + "]";
        const bool is_user = message.contains("role") && message.at("role") == "user";
        auto content = message.find("content");
        if (content != message.end() && content->is_array()) {
            for (size_t c = 0; c < content->size(); ++c) {
                auto& part = (*content)[c];
                const auto type = part.find("type");
                if (type == part.end()) continue;
                const std::string path = message_param + ".content[" + std::to_string(c) + "]";
                std::string why;
                if (*type == "text") {
                    if (!part.contains("text") || !part.at("text").is_string())
                        return invalid(path + ".text", "'text' must be a string");
                } else if (*type == "image_url") {
                    const auto image_param = [&](std::string fallback) -> std::string {
                        if (use_source_paths && part.contains("_source_path") && part.at("_source_path").is_string()) {
                            return part.at("_source_path").get<std::string>();
                        }
                        return fallback;
                    };
                    if (!is_user)
                        return invalid(image_param(path + ".image_url"), "images are only supported in user messages");
                    auto image = part.find("image_url");
                    if (image == part.end() || !image->is_object())
                        return invalid(image_param(path + ".image_url"), "'image_url' must be an object");
                    auto url = image->find("url");
                    if (url == image->end() || !url->is_string())
                        return invalid(image_param(path + ".image_url.url"), "'image_url.url' is missing or not a string");
                    if (!validate_inline_image(url->get_ref<std::string&>(), image_reader, why))
                        return invalid(image_param(path + ".image_url.url"), why);
                } else if (*type == "input_audio") {
                    const auto input = part.find("input_audio");
                    if (input == part.end() || !input->is_object())
                        return invalid(path + ".input_audio", "'input_audio' must be an object");
                    const auto data = input->find("data");
                    if (data == input->end() || !data->is_string())
                        return invalid(path + ".input_audio.data", "'input_audio.data' must be a string");
                    if (!validate_inline_audio(data->get_ref<const std::string&>(), why))
                        return invalid(path + ".input_audio.data", why);
                }
            }
        }
        for (const char* key : {"images", "audios"}) {
            auto values = message.find(key);
            if (values == message.end()) continue;
            // An explicit empty array or null is not media. Some frontends dispatch on key presence.
            if (values->is_null() || (values->is_array() && values->empty())) {
                message.erase(values);
                continue;
            }
            const std::string path = message_param + "." + key;
            if (!values->is_array()) return invalid(path, "must be an array of inline media strings");
            const bool image = std::string_view(key) == "images";
            if (image && !is_user) return invalid(path, "images are only supported in user messages");
            for (size_t i = 0; i < values->size(); ++i) {
                auto& value = (*values)[i];
                const std::string item = path + "[" + std::to_string(i) + "]";
                if (!value.is_string()) return invalid(item, "must be an inline media string");
                auto& data = value.get_ref<std::string&>();
                std::string why;
                const bool ok = image ? validate_inline_image(data, image_reader, why) : validate_inline_audio(data, why);
                if (!ok) return invalid(item, why);
            }
        }
    }
    return std::nullopt;
}

///@brief Flatten prechecked typed parts, keeping the backend-specific `image_raw` checks here.
static json normalize_template(json messages, std::vector<std::shared_ptr<const raw_rgb8_batch_t>>* raw = nullptr,
                               std::string* error = nullptr, const raw_rgb8_limits_t& raw_limits = raw_rgb8_limits_t(),
                               bool use_source_paths = false) {
    json template_message = json::array();
    size_t raw_frames = 0;
    size_t raw_bytes = 0;
    auto fail = [&](size_t m, size_t c, const std::string& why) {
        const std::string fallback = "messages[" + std::to_string(m) + "].content[" + std::to_string(c) + "]";
        if (error) *error = (use_source_paths ? messages[m]["content"][c].value("_source_path",fallback) : fallback) + ": " + why;
        return template_message;
    };

    for (size_t message_index = 0; message_index < messages.size(); ++message_index) {
        auto& message = messages[message_index];
        json new_message = message;
        std::string merged_text;
        nlohmann::ordered_json::array_t merged_images;
        nlohmann::ordered_json::array_t merged_audio;

        if (message["content"].is_string()) {
            // Simple format: just text
            merged_text = message["content"].get<std::string>();
        }
        else if (message["content"].is_array()) {
            // Structured format: extract text and image URLs
            for (size_t content_index = 0; content_index < message["content"].size(); ++content_index) {
                auto& contentItem = message["content"][content_index];
                const auto type = contentItem.find("type");
                if (type == contentItem.end()) continue;
                if (*type == "text") {
                    merged_text += contentItem.at("text").get_ref<const std::string&>();
                }
                else if (*type == "image_url") {
                    merged_images.push_back(contentItem.at("image_url").at("url"));
                }
                else if (*type == "image_raw") {
                    if (message.value("role", "") != "user") {
                        return fail(message_index, content_index, "images are only supported in user messages, not in a message with role '" +
                                    (message.contains("role") && message["role"].is_string()
                                         ? message["role"].get<std::string>() : std::string("?")) + "' message");
                    }
                    std::string why;
                    auto batch = std::make_shared<raw_rgb8_batch_t>();
                    if (!raw) {
                        why = "image_raw: raw RGB8 images are not supported by this model";
                    }
                    else if (!contentItem.contains("image_raw")) {
                        why = "image_raw: the part has no 'image_raw' object";
                    }
                    else if (parse_image_raw(contentItem["image_raw"], raw_limits, raw_frames, raw_bytes, *batch, why)) {
                        why.clear();
                    }
                    if (!why.empty()) {
                        return fail(message_index, content_index, why);
                    }
                    raw_frames += (size_t)batch->frames;
                    raw_bytes += batch->data.size();
                    for (int f = 0; f < batch->frames; ++f) {
                        merged_images.push_back({ {"rgb8", {{"batch", raw->size()}, {"frame", f}}} });
                    }
                    raw->push_back(std::move(batch));
                }
                else if (*type == "input_audio") {
                    merged_audio.push_back(contentItem.at("input_audio").at("data"));
                }
            }
        }

        //new_message["role"] = message["role"];
        new_message["content"] = merged_text;
        if (!merged_images.empty()) {
            new_message["images"] = merged_images;
        }
        if (!merged_audio.empty()) {
            new_message["audios"] = merged_audio;
        }
        

        template_message.push_back(new_message);
    }

    return template_message;
}


///@brief Try to parse a JSON value from a string, returning the original string on failure.
static json try_parse_json_value(const std::string& s) {
    try {
        return json::parse(s);
    }
    catch (...) {
        return json(s);
    }
}

///@brief Whether a streaming OpenAI request asked for usage through stream_options.include_usage.
/// Following OpenAI, a stream reports no usage unless asked; a malformed option counts as not asked.
static bool stream_include_usage(const json& request) {
    auto options = request.find("stream_options");
    if (options == request.end() || !options->is_object()) {
        return false;
    }
    auto include_usage = options->find("include_usage");
    return include_usage != options->end() && include_usage->is_boolean() && include_usage->get<bool>();
}

/// Both completion routes use the same budget for context admission and generation.
static std::optional<int> output_budget(const json& request) {
    for (auto key : {"max_tokens", "max_completion_tokens"})
        if (has_value(request, key)) return request.at(key).get<int>();
    return std::nullopt;
}

///@brief Read an OpenAI chat request's continue_final_message (vLLM's extension) and check
///       that the request can continue its final message.
///@param messages the request's messages, as sent
///@param constraint the request's tool_choice and response_format
///@param continue_final set to whether the final assistant message is continued
///@param error set to the message for the client when the request is malformed
///@return false when the request is malformed
///@note add_generation_prompt is read only to refuse it alongside continue_final_message, as
///      vLLM does: the two ask for opposite things. On its own it is ignored, as before.
static bool continue_request_from_openai(const json& request, const json& messages,
                                         const chat_constraint_request& constraint,
                                         bool& continue_final, std::string& error) {
    continue_final = false;
    if (has_value(request, "continue_final_message")) {
        if (!request.at("continue_final_message").is_boolean()) {
            error = "continue_final_message must be a boolean";
            return false;
        }
        continue_final = request.at("continue_final_message").get<bool>();
    }
    if (!continue_final) {
        return true;
    }
    if (has_value(request, "add_generation_prompt") && request.at("add_generation_prompt") == true) {
        error = "Cannot set both continue_final_message and add_generation_prompt to true";
        return false;
    }
    const json* last = messages.empty() ? nullptr : &messages.back();
    if (last == nullptr || !last->is_object() || last->value("role", "") != "assistant") {
        error = "continue_final_message requires the last message to have role \"assistant\"";
        return false;
    }
    if (has_value(*last, "tool_calls") && !(last->at("tool_calls").is_array() && last->at("tool_calls").empty())) {
        error = "continue_final_message cannot continue an assistant message that has tool_calls";
        return false;
    }
    // the grammar of a forced call or a JSON answer starts at the beginning of a turn
    if (constraint.json_object || !constraint.json_schema.is_null() ||
        constraint.tool_choice == chat_tool_choice::REQUIRED || constraint.tool_choice == chat_tool_choice::FUNCTION) {
        error = "continue_final_message cannot be combined with response_format or a tool_choice that forces a call";
        return false;
    }
    return true;
}

///@brief Check the final message once normalize_template has flattened it: text to continue, and nothing else
///@return the message for the client, empty when the message can be continued
static std::string continue_final_message_error(const json& messages) {
    const json& last = messages.back();
    if (last.contains("images") || last.contains("audios")) {
        return "continue_final_message requires the final assistant message to be text only";
    }
    const std::string text = last.value("content", std::string());
    if (text.find_first_not_of(" \t\n\r\v\f") == std::string::npos) {
        return "continue_final_message requires text in the final assistant message";
    }
    return "";
}

static void apply_sampling_request(AutoModel& engine, const json& request) {
    if (has_value(request, "repeat_last_n")) {
        const auto& n = request.at("repeat_last_n");
        // A window longer than any reply is the whole reply.
        engine.set_penalty_window(n.get<double>() > (std::numeric_limits<int>::max)()
            ? -1 : n.get<int>());
    }
    if (has_value(request, "seed")) engine.set_seed(request.at("seed").get<uint64_t>());
}

///@brief Convert OpenAI-style assistant tool_calls + following tool messages into the
/// Gemma4 chat-template format, which expects a single assistant message containing
/// both `tool_calls` and `tool_responses` (with `{name, response}` entries).
static json convert_tool_responses_gemma4(json messages) {
    json converted_messages = json::array();

    size_t i = 0;
    while (i < messages.size()) {
        const auto& msg = messages[i];

        if (msg.value("role", "") != "assistant" || !msg.contains("tool_calls") ||
            !msg.at("tool_calls").is_array() || msg.at("tool_calls").empty()) {
            converted_messages.push_back(msg);
            i++;
            continue;
        }

        // Normalize tool_calls: ensure function.arguments is a JSON object (not a string).
        json normalized_tool_calls = json::array();
        // Map tool_call_id -> function name, for matching tool responses below.
        std::unordered_map<std::string, std::string> id_to_name;
        // Preserve call order so unmatched tool responses can fall back positionally.
        std::vector<std::string> call_names_in_order;

        for (const auto& tc : msg.at("tool_calls")) {
            json new_tc = tc;
            std::string name;
            if (new_tc.contains("function") && new_tc["function"].is_object()) {
                auto& fn = new_tc["function"];
                if (fn.contains("name") && fn["name"].is_string()) {
                    name = fn["name"].get<std::string>();
                }
                if (fn.contains("arguments") && fn["arguments"].is_string()) {
                    fn["arguments"] = try_parse_json_value(fn["arguments"].get<std::string>());
                }
            }
            if (new_tc.contains("id") && new_tc["id"].is_string()) {
                id_to_name[new_tc["id"].get<std::string>()] = name;
            }
            call_names_in_order.push_back(name);
            normalized_tool_calls.push_back(new_tc);
        }

        // Collect consecutive following "tool" role messages as tool_responses.
        json tool_responses = json::array();
        size_t j = i + 1;
        size_t response_index = 0;
        while (j < messages.size() && messages[j].value("role", "") == "tool") {
            const auto& tool_msg = messages[j];

            // Resolve the function name: prefer matching by tool_call_id, then by
            // an explicit name field, then by positional order of the tool_calls.
            std::string name;
            if (tool_msg.contains("tool_call_id") && tool_msg["tool_call_id"].is_string()) {
                auto it = id_to_name.find(tool_msg["tool_call_id"].get<std::string>());
                if (it != id_to_name.end()) name = it->second;
            }
            if (name.empty() && tool_msg.contains("name") && tool_msg["name"].is_string()) {
                name = tool_msg["name"].get<std::string>();
            }
            if (name.empty() && response_index < call_names_in_order.size()) {
                name = call_names_in_order[response_index];
            }

            // Parse content into a JSON value if possible.
            json response_value;
            if (tool_msg.contains("content")) {
                const auto& content = tool_msg.at("content");
                if (content.is_string()) {
                    response_value = try_parse_json_value(content.get<std::string>());
                }
                else {
                    response_value = content;
                }
            }
            else {
                response_value = nullptr;
            }

            tool_responses.push_back({
                {"name", name},
                {"response", response_value},
            });

            response_index++;
            j++;
        }

        json merged = {
            {"role", "assistant"},
            {"tool_calls", normalized_tool_calls},
        };
        if (!tool_responses.empty()) {
            merged["tool_responses"] = tool_responses;
        }
        if (msg.contains("content") && !msg.at("content").is_null()) {
            merged["content"] = msg.at("content");
        }
        if (msg.contains("reasoning_content") && !msg.at("reasoning_content").is_null()) {
            merged["reasoning_content"] = msg.at("reasoning_content");
        }

        converted_messages.push_back(merged);
        i = j;
    }

    return converted_messages;
}

///@brief RestHandler constructor
///@param models the model list
///@param downloader the downloader
///@param default_tag the default tag
///@param asr whether to enable asr
///@param embed whether to enable embedding

///@return the rest handler
RestHandler::RestHandler(model_list& models, ModelDownloader& downloader, program_args_t& args,
                         flm_rt::device* npu_device)
    : npu_device_inst(npu_device), power_mode(args.power_mode), supported_models(models),
      downloader(downloader), default_model_tag(args.model_tag), modelscope(args.modelscope),
      asr(args.asr), img_pre_resize(args.img_pre_resize), preemption(args.preemption), backend(args.backend) {

    if (args.ctx_length != -1) {
        this->ctx_length = args.ctx_length >= 512 ? args.ctx_length : 512;
    } else {
        this->ctx_length = -1;
    }
    if (args.prefill_chunk_len != -1) {
        this->prefill_chunk_len_arg = args.prefill_chunk_len >= 512 ? args.prefill_chunk_len : 512;
    }
    else {
        this->prefill_chunk_len_arg = -1;
    }
    max_loaded_models = args.max_loaded_models;
    this->prefix_cache_mb = args.prefix_cache_mb;
    this->prefix_slots = args.prefix_slots;
    this->prefix_min_gain = args.prefix_min_gain;
    this->raw_rgb8_limits.allow_path_dir = args.raw_path_dir;
    if (!args.raw_path_dir.empty()) {
        std::error_code raw_dir_ec;
        if (!std::filesystem::is_directory(args.raw_path_dir, raw_dir_ec)) {
            header_print("WARNING", "--allow-raw-path " << args.raw_path_dir << " is not a directory; raw frame files stay off");
            this->raw_rgb8_limits.allow_path_dir.clear();
        }
    }
    this->raw_rgb8_limits.max_frames = (size_t)std::max(args.max_raw_frames, 1);
    this->raw_rgb8_limits.max_bytes = (size_t)std::max(args.max_raw_mb, 1) * 1024 * 1024;

    default_model_tag = supported_models.rectify_model_tag(default_model_tag);
    const bool embedding_only = supported_models.is_model_supported(default_model_tag) &&
        is_embedding_model(supported_models.get_model_info(default_model_tag).second);
    embeddings_enabled = args.embed || embedding_only;
    if (embedding_only) ensure_embed_model_loaded(default_model_tag);
    // Initialize chat bot with default model
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    if (this->asr) {
        ensure_asr_model_loaded(args.asr_tag);
    }
#else
    if (this->asr) {
        header_print("Error", "ASR models are not supported in this build");
    }
#endif
    if (args.embed && !embedding_only) {
        ensure_embed_model_loaded(args.embed_tag);
    }

    if (!args.decision.empty()) {
        ensure_decision_model_loaded(args.decision);
    }

    if (default_model_tag != "model-faker" && !embedding_only) {
        if (!supported_models.is_model_supported(default_model_tag)) {
            header_print("Warning", "Default model tag '" << default_model_tag << "' is not supported. Falling back to 'llama3.2:1b'.");
            this->default_model_tag = "llama3.2:1b";
        }
        if (!ensure_model_loaded(default_model_tag)) {
            header_print("Error", "Failed to load default model: " + default_model_tag);
        }
    }
}

///@brief RestHandler destructor
///@return the rest handler
RestHandler::~RestHandler() = default;

///@brief Ensure the model is loaded
///@param model_tag the model tag
std::string RestHandler::current_chat_tag() const {
    return chat_models[last_chat] ? chat_models[last_chat]->tag : "model-faker";
}

void RestHandler::evict_chat(std::size_t index) {
    std::unique_ptr<ChatModel> removed;
    {
        std::lock_guard lock(model_info_mutex);
        removed = std::move(chat_models[index]);
        if (index == last_chat && chat_models[1 - index]) last_chat = 1 - index;
    }
    // Release accelerator resources outside the inventory lock.
}

RestHandler::ChatModel* RestHandler::ensure_model_loaded(const std::string& model_tag,
                                      const std::string& request_backend, std::string* refusal) {
    if (auto error = generation_model_error(model_tag)) {
        header_print("ERROR", (*error)["error"]["message"].get<std::string>());
        return nullptr;
    }

    // Nothing was chosen, so there is nothing to load; succeed only if a
    // model is in fact loaded.
    if (model_tag == "model-faker") {
        return chat_models[last_chat].get();
    }

    const auto& requested_backend = request_backend.empty() ? backend : request_backend;
    try {
        auto plan = resolve_model_load(supported_models.rectify_model_tag(model_tag), supported_models, requested_backend);
        auto slot = [&] { return flm::residency::slot_for(max_loaded_models, flm::backend::device_for_backend(plan.selection.backend)); };
        auto hit = [&]() -> ChatModel* {
            auto index = slot();
            auto* existing = chat_models[index].get();
            if (!existing || existing->tag != plan.tag || existing->selection.backend != plan.selection.backend ||
                existing->selection.provider != plan.selection.provider) return nullptr;
            std::lock_guard lock(model_info_mutex); // /health and prompt diagnostics read it concurrently
            last_chat = index;
            return existing;
        };
        if (auto* existing = hit()) return existing;

        struct LoadGuard {
            std::atomic<bool>& flag;
            explicit LoadGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
            ~LoadGuard() { flag.store(false, std::memory_order_release); }
        } loading_guard(model_loading_);

        auto* device = plan.prepare_device(npu_device_inst, power_mode);
        switch (downloader.is_model_downloaded(plan.tag, false, /*fast_check=*/true)) {
            case ModelDownloader::ModelStatus::Ready:
                break;
            case ModelDownloader::ModelStatus::Outdated:
            case ModelDownloader::ModelStatus::Missing:
                if (!downloader.pull_model(plan.tag, modelscope)) throw std::runtime_error("failed to download " + plan.tag);
                // The pull can select a different catalog source. Preflight its actual entry.
                plan = resolve_model_load(plan.tag, supported_models, requested_backend);
                if (auto* existing = hit()) return existing;
                device = plan.prepare_device(npu_device_inst, power_mode);
                break;
            case ModelDownloader::ModelStatus::Incompatible:
                throw std::runtime_error(plan.tag + " is incompatible with this version of FastFlowLM");
        }
        const auto path = supported_models.get_load_path(plan.tag);
        const int chunk = prefill_chunk_len_arg != -1 ? prefill_chunk_len_arg : plan.info.at("max_prefill_len").get<int>();

        const auto index = slot(), peer = 1 - index;
        auto& registry = flm::frontend::FrontendRegistry::instance();
        const auto provider = registry.generation_provider(plan.family, plan.info.value("frontend_provider", std::string()));
        std::uint64_t peak = 0;
        if (max_loaded_models == 2) {
            if (provider == flm::backend::kBuiltinProviderId && plan.selection.provider == flm::backend::kBuiltinProviderId &&
                !flm::backend::device_for_backend(plan.selection.backend).empty() &&
                ctx_length <= plan.info.value("default_context_length", 0) && prefix_slots == -1 &&
                prefix_cache_mb == -1 && prefix_min_gain == -1 && prefill_chunk_len_arg == -1) {
                const auto estimates = plan.info.find("residency_peak_mib");
                if (estimates != plan.info.end() && estimates->is_object()) {
                    const auto it = estimates->find(plan.selection.backend);
                    if (it != estimates->end() && it->is_number_unsigned()) peak = it->get<std::uint64_t>();
                }
            }
        }
        // Parse catalog fields before any eviction. Publish nothing until the engine is ready.
        auto record = std::make_unique<ChatModel>();
        record->tag = plan.tag;
        record->selection = plan.selection;
        record->prefill_chunk = chunk;
        record->positional_tool_results = plan.info.value("positional_tool_results", false);
        record->active_tool_reasoning = plan.info.value("active_tool_reasoning", false);
        record->ps_entry = {{"name", plan.tag}, {"model", plan.tag}, {"size", plan.info["size"]}, {"details", plan.info.at("details")}};

        // All accelerator turns are serialized. Release the target first, then sample:
        // replacing a model must not require enough memory for three engines.
        evict_chat(index);
        if (chat_models[peer]) {
            const auto available = available_host_mib();
            if (const auto* reason = flm::residency::fallback_reason(available, peak, chat_models[peer]->calibrated)) {
                header_print("INFO", "Unloading idle " << chat_models[peer]->tag << ": " << reason);
                evict_chat(peer);
            }
        }
        auto load = [&] {
            auto engine = registry.create(plan.family, device, provider);
            engine->set_server_mode(true);
            engine->configure_parameter("img_pre_resize", img_pre_resize);
            engine->set_prefix_limits(prefix_cache_mb, prefix_slots, prefix_min_gain);
            const auto start = std::chrono::steady_clock::now();
            engine->load_model(path, plan.info, ctx_length, preemption, plan.selection.backend);
            report_load_time(start);
            return engine;
        };
        record->engine = flm::residency::load_with_peer_retry(load, !!chat_models[peer], [&] {
            header_print("INFO", "Unloading idle " << chat_models[peer]->tag << ": allocation failed; retrying once");
            evict_chat(peer);
        });
        record->engine->save_request_settings();
        const auto id = record->engine->backend_id();
        record->calibrated = peak && id == plan.selection.backend;
        record->positional_tool_results = record->positional_tool_results && id == flm::backend::kOgaHipepBackendId;
        record->active_tool_reasoning = record->active_tool_reasoning && id == flm::backend::kOgaHipepBackendId && dynamic_cast<Qwen3_5VL*>(record->engine.get());
        auto& details = record->ps_entry["details"];
        if (!id.empty()) details["backend"] = id;
        if (auto d = flm::backend::device_for_backend(id); !d.empty()) details["device"] = d;
        // A private renderer and tokenizer let /tokenize, /detokenize and /apply-template
        // inspect this slot's prompts without touching its engine. It lives and dies with the slot.
        try {
            if (auto renderer = record->engine->make_prompt_renderer()) {
                auto view = std::make_shared<DiagnosticFrontend>();
                view->default_think = renderer->thinking_enabled();
                view->renderer = std::move(renderer);
                view->tokenizer = std::make_unique<Tokenizer>(path);
                record->diagnostic = std::move(view);
            }
        } catch (const std::exception&) {
            header_print("WARNING", "Prompt diagnostics unavailable for this model");
        }
        std::lock_guard lock(model_info_mutex);
        last_chat = index;
        chat_models[index] = std::move(record);
        return chat_models[index].get();
    } catch (const flm::backend::NpuUnavailable& e) {
        if (refusal) *refusal = flm::backend::kNoNpuDevice;
        header_print("ERROR", "Failed to load model: " + std::string(e.what()));
    } catch (const std::exception& e) {
        header_print("ERROR", "Failed to load model: " + std::string(e.what()));
    }
    return nullptr;
}

// Validate selection before loading can release the current engine. A known
// embedding tag is a wrong-kind request (400), not an unknown model (404).
std::optional<json> RestHandler::generation_model_error(const std::string& model_tag) {
    if (model_tag == "model-faker") return std::nullopt;
    const auto tag = supported_models.rectify_model_tag(model_tag);
    if (!supported_models.is_model_supported(tag)) return UnknownModelResponse(model_tag);
    if (is_embedding_model(supported_models.get_model_info(tag).second)) {
        return json{{"error", {{"message", "Model '" + tag + "' is an embedding model, not a generation model."},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
    return std::nullopt;
}

///@brief Ensure the asr model is loaded
///@param model_tag the model tag
void RestHandler::ensure_asr_model_loaded(const std::string& model_tag) {
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
    std::string ensure_tag = model_tag;
    const bool sidecar_r2t2 = this->supported_models.get_model_info(ensure_tag).second
        .value("details", json::object()).value("family", std::string()) == "r2t2";
    switch (downloader.is_model_downloaded(ensure_tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            downloader.pull_model(ensure_tag, modelscope);
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            header_print("ERROR", "Whisper is incompatible with this version of FastFlowLM, skipping... ");
            this->asr = false;
            return;
    }
    if (sidecar_r2t2) {
        // r2t2 transcribes by itself: load it as a second engine beside the chat model
        try {
            auto [tag, engine] = get_auto_model(ensure_tag, supported_models, npu_device_inst, "", power_mode);
            auto [new_tag, info] = this->supported_models.get_model_info(tag);
            engine->set_server_mode(true);
            engine->load_model(this->supported_models.get_load_path(new_tag), info, -1, this->preemption, "");
            engine->save_request_settings();
            this->asr_sidecar_engine = std::move(engine);
            this->asr_sidecar_tag = tag;
            if (max_loaded_models == 2)
                asr_sidecar_prefill_chunk = prefill_chunk_len_arg != -1 ? prefill_chunk_len_arg : info.at("max_prefill_len").get<int>();
        }
        catch (const std::exception& e) {
            header_print("ERROR", "Failed to load ASR model: " + std::string(e.what()));
            exit(EXIT_FAILURE);
        }
        return;
    }
    auto* device = utils::require_npu_device(npu_device_inst, power_mode);
    this->whisper_engine = std::make_unique<Whisper>(device);
    auto [new_ensure_tag, whisper_model_info] = this->supported_models.get_model_info(ensure_tag);
    std::string whisper_model_path = this->supported_models.get_model_path(new_ensure_tag);
    try {
        this->whisper_engine->load_model(whisper_model_path, whisper_model_info, this->preemption);
    }
    catch (const std::exception& e) {
        header_print("ERROR", "Failed to load ASR model: " + std::string(e.what()));
        exit(EXIT_FAILURE);
    }
#else
    throw std::runtime_error("ASR models are not supported in this build");
#endif
}

///@brief Load the --decision model (download it first if needed); exits when it cannot load,
///       like the other sidecars, so a server never runs without the model it was asked for
void RestHandler::ensure_decision_model_loaded(const std::string& model_tag) {
    if (!decisionModelTags.count(model_tag)) {
        std::string supported;
        for (const auto& tag : decisionModelTags) supported += (supported.empty() ? "" : ", ") + tag;
        header_print("ERROR", "Unknown decision model '" << model_tag << "' (supported: " << supported << ")");
        exit(EXIT_FAILURE);
    }
    std::string ensure_tag = model_tag;
    switch (this->downloader.is_model_downloaded(ensure_tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            this->downloader.pull_model(ensure_tag, this->modelscope);
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            header_print("ERROR", model_tag << " is incompatible with this version of FastFlowLM");
            exit(EXIT_FAILURE);
    }
    auto [resolved_tag, model_info] = this->supported_models.get_model_info(ensure_tag);
    std::string model_path = this->supported_models.get_model_path(resolved_tag);
    try {
        auto* device = utils::require_npu_device(npu_device_inst, power_mode);
        this->decision_engine = std::make_unique<AutoDecisionModel>(device, resolved_tag);
        this->decision_engine->load_model(model_path, model_info, this->preemption);
        this->decision_engine->warmup();
    }
    catch (const std::exception& e) {
        header_print("ERROR", "Failed to load decision model: " + std::string(e.what()));
        exit(EXIT_FAILURE);
    }
}

///@brief GET /v1/systemone/models
void RestHandler::handle_systemone_models(std::function<void(const json&)> send_response) {
    json data = json::array();
    if (this->decision_engine) {
        // what upstream d3_server's /v1/models states: the input limit, the modalities and the image budget
        json entry = {{"id", this->decision_engine->model_tag()}, {"object", "model"}, {"api", "systemone"},
                      {"max_input_tokens", this->decision_engine->max_input_tokens()},
                      {"modalities", this->decision_engine->modalities()},
                      {"image_max_pixels", flm::d3::IMAGE_MAX_PIXELS}};
        if (const auto video = this->decision_engine->video_limits(); !video.is_null()) entry["video"] = video;
        if (this->decision_engine->composed_requests()) {
            // d3:turbo: what its runtime declares (decision_config.json systemone) and this build answers
            entry["question_types"] = this->decision_engine->question_types();
            entry["assets"] = true;
            entry["long_context"] = false;
        }
        data.push_back(std::move(entry));
    }
    send_response({{"object", "list"}, {"data", data}});
}

///@brief POST /v1/systemone (and /v1/decisions)
///@param raw_body the request body, parsed here with Python json semantics
///@param send_response the response callback
void RestHandler::handle_systemone(const std::string& raw_body,
                                   std::function<void(const json&)> send_response) {
    json reply;
    if (!this->decision_engine) {
        reply["__http_status"] = 404;
        reply["__http_body"] = {{"detail", "no decision model is loaded; start the server with --decision d3:edge, d3:lite, d3:nano, d3:mini, d3:flash, d3:turbo or d3:ultra"}};
        send_response(reply);
        return;
    }
    try {
        DecisionReply r = this->decision_engine->system_one(raw_body);
        reply["__http_status"] = r.status;
        reply["__http_body"] = std::move(r.body);
    }
    catch (const std::exception& e) {
        header_print("ERROR", "System One request failed: " << e.what());
        reply["__http_status"] = 500;
        reply["__http_body"] = {{"detail", std::string("the server failed on this request (") + e.what() + ")"}};
    }
    send_response(reply);
}

///@brief Restore defaults, then apply sampling and model settings for this request.
///@param request the request JSON object
void RestHandler::configure_chat_engine_parameters(AutoModel& engine, const json& request, bool signed_penalties,
                                                   std::optional<bool> nested_think,
                                                   const std::optional<std::string>& reasoning_effort) {
    engine.restore_request_settings();
    if (has_value(request, "temperature")) {
        float temperature = request["temperature"];
        engine.set_temperature(temperature);
    }
    if (has_value(request, "top_p")) {
        float top_p = request["top_p"];
        engine.set_topp(top_p);
    }
    if (has_value(request, "top_k")) {
        int top_k = request["top_k"];
        engine.set_topk(top_k);
    }
    if (has_value(request, "min_p")) {
        float min_p = request["min_p"];
        engine.set_minp(min_p);
    }
    if (signed_penalties) {
        engine.set_additive_penalties(
            has_value(request, "presence_penalty") ? std::optional<float>(request.at("presence_penalty").get<float>()) : std::nullopt,
            has_value(request, "frequency_penalty") ? std::optional<float>(request.at("frequency_penalty").get<float>()) : std::nullopt);
    } else {
        if (has_value(request, "presence_penalty")) engine.set_presence_penalty(request.at("presence_penalty"));
        if (has_value(request, "frequency_penalty")) engine.set_frequency_penalty(request.at("frequency_penalty"));
    }
    if (has_value(request, "repetition_penalty")) {
        float repetition_penalty = request["repetition_penalty"];
        engine.set_repetition_penalty(repetition_penalty);
    }
    if (has_value(request, "think")) {
        bool enable_thinking = request["think"];
        engine.configure_parameter("enable_think", enable_thinking);
    }
    if (reasoning_effort.has_value()) {
        engine.configure_parameter("reasoning_effort", *reasoning_effort);
    } else if (has_value(request, "reasoning_effort")) {
        std::string effort = request["reasoning_effort"];
        engine.configure_parameter("reasoning_effort", effort);
    }
    // chat_template_kwargs.enable_thinking, already checked against the two above
    if (nested_think.has_value()) {
        engine.configure_parameter("enable_think", *nested_think);
    }
    if (has_value(request, "conversational_mode")) {
        bool conversational_mode = request["conversational_mode"];
        engine.configure_parameter("conversational_mode", conversational_mode);
    }

    if (has_value(request, "image-max-tokens")) {
        int image_max_tokens = request["image-max-tokens"];
        engine.configure_parameter("image_max_tokens", image_max_tokens);
    }
}

///@brief Handle the show request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_show(const json& request,
    std::function<void(const json&)> send_response,
    StreamResponseCallback send_streaming_response) {
    try {
        // A missing key read through const operator[] is undefined behavior (a crash with
        // ordered_json): check the required fields first and answer 400.
        if (auto bad = flm::http_guard::validate_show(request)) {
            send_response(*bad);
            return;
        }
        std::string model = request.at("model").get<std::string>();
        json info = {
            {"modelfile", ""},
            {"parameters", ""},
            {"template", ""},
            {"details", {
                {"parent_model", ""},
                {"format", ""},
                {"family", ""},
                {"families", {""}},
                {"parameter_size", ""},
                {"quantization_level", ""}
                }
            },
            {"model_info", {
                {"general.architecture", "flm" }
            }},
            {"capabilities", {"chat", "vision", "completion"}}
        };


        send_response(info);
    }
    catch (const std::exception& e) {
        send_response(ExceptionResponse(e));
    }
}

///@brief Handle the generate request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_generate(const json& request,
                                 std::function<void(const json&)> send_response,
                                 StreamResponseCallback send_streaming_response,
                                 std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        if (auto bad = flm::http_guard::validate_generate(request)) {
            send_response(*bad);
            return;
        }
        std::string prompt = request.at("prompt").get<std::string>();
        bool stream = request.value("stream", true);
        std::string model = request.value("model", current_chat_tag());
        const std::string request_backend = request.value("backend", std::string());
        json options = request.value("options", json::object());
       
        int length_limit = request.value("max_tokens", 4096);
        auto load_start_time = time_utils::now();
        // TODO: Use Another Check Function avoid loading again
        if (auto error = generation_model_error(model)) {
            send_response(OllamaErrorResponse(*error));
            return;
        }
        std::string refusal;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal);
        if (!chat) {
            send_response(OllamaErrorResponse(ModelLoadFailedResponse(model, refusal)));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
        // It takes no settings, but must not run with what an earlier chat request set
        auto_chat_engine->restore_request_settings();
      
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        uniformed_input.requested_max_new_tokens =
            normalize_requested_max_new_tokens(
                request.contains("max_tokens")
                    ? std::optional<int>(request.at("max_tokens").get<int>())
                    : std::nullopt);
        meta_info.max_prefill_len = chat->prefill_chunk;
        meta_info.ignore_eos = value_or(request, "ignore_eos", false);
        meta_info.min_tokens = value_or(request, "min_tokens", 0);
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        header_print("FLM", "Start generating...");
        
        if (stream) {
            // Streaming response using streaming_ostream
            auto total_start_time = time_utils::now();
            streaming_ostream ostream(model, send_streaming_response, false);
            uniformed_input.prompt = prompt;
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token && cancellation_token->cancelled(); });
                if (!success){
                    json error_response = {{"error", "Max length reached"}};
                    send_response(error_response);
                    auto_chat_engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            try {
                auto_chat_engine->generate(meta_info, length_limit, ostream, [&] { return cancellation_token && cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            auto total_end_time = time_utils::now();
            auto history = auto_chat_engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            ostream.finalize_generate(meta_info, history.second);
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
        } else {
            // Non-streaming response
            std::stringstream ss;
            wstream_buf obuf(ss);
            std::ostream ostream(&obuf);
            uniformed_input.prompt = prompt;
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token && cancellation_token->cancelled(); });
                if (!success){
                    json error_response = {{"error", "Max length reached"}};
                    send_response(error_response);
                    auto_chat_engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            try {
                auto_chat_engine->generate(meta_info, length_limit, ostream, [&] { return cancellation_token && cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            std::string response_text = ss.str();
            auto history = auto_chat_engine->get_history();
            json response = {
                {"model", model},
                {"response", response_text},
                {"context", history.second},
                {"done", true},
                {"prompt_eval_count", meta_info.prompt_tokens},
                {"eval_count", meta_info.generated_tokens},
                {"total_duration", meta_info.total_duration},
                {"load_duration", meta_info.load_duration},
                {"prompt_eval_duration", meta_info.prefill_duration},
                {"eval_duration", meta_info.decoding_duration},
                {"done_reason", stop_reason_to_string(meta_info.stop_reason)}
            };
            // std::cout << "history: " << history.first << std::endl;
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
            send_response(response);
        }
    } catch (const std::exception& e) {
        json error_response = ExceptionResponse(e);
        send_response(error_response);
    }
}

///@brief Handle the chat request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_chat(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response,
                             std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        if (auto bad = flm::http_guard::validate_chat(request)) {
            send_response(*bad);
            return;
        }
        nlohmann::ordered_json messages = request.at("messages");
        bool stream = request.value("stream", false);
        std::string model = request.value("model", current_chat_tag());
        const std::string request_backend = request.value("backend", std::string());
        json options = request.value("options", json::object());
        int length_limit = options.value("num_predict", 4096);

        auto load_start_time = time_utils::now();
        if (auto error = generation_model_error(model)) {
            send_response(OllamaErrorResponse(*error));
            return;
        }
        std::string refusal;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal);
        if (!chat) {
            send_response(OllamaErrorResponse(ModelLoadFailedResponse(model, refusal)));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
       
        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/false);

        // messages = normalize_messages(messages);
        
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        uniformed_input.requested_max_new_tokens =
            normalize_requested_max_new_tokens(
                options.contains("num_predict")
                    ? std::optional<int>(options.at("num_predict").get<int>())
                    : std::nullopt);
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        meta_info.max_prefill_len = chat->prefill_chunk;
        meta_info.ignore_eos = value_or(request, "ignore_eos", false);
        meta_info.min_tokens = value_or(request, "min_tokens", 0);
        header_print("FLM", "Start generating...");
        if (stream) {
            // Streaming response using streaming_ostream
            auto total_start_time = time_utils::now();
            streaming_ostream ostream(model, send_streaming_response, true);  // true for chat format
            uniformed_input.messages = messages;
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token && cancellation_token->cancelled(); });
                if (!success){
                    json error_response = {{"error", "Max length reached"}};
                    send_response(error_response);
                    auto_chat_engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            try {
                auto_chat_engine->generate(meta_info, length_limit, ostream,
                    [&] { return cancellation_token && cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            auto total_end_time = time_utils::now();
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            
            ostream.finalize_chat(meta_info);
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
            // auto history = this->chat_engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            auto_chat_engine->clear_context();
        } else {
            // Non-streaming response
            uniformed_input.messages = messages;
            auto total_start_time = time_utils::now();
            nullstream nstream;
            //std::string response_text = auto_chat_engine->generate_with_prompt(meta_info, uniformed_input, length_limit, std::cout);
            std::string response_text;
            try {
                response_text = auto_chat_engine->generate_with_prompt(
                    meta_info, uniformed_input, length_limit, nstream,
                    [&] { return cancellation_token && cancellation_token->cancelled(); });
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            // A character the generation stopped partway through can never be finished
            response_text = sanitize_utf8(response_text);
            //std::string response_text = chat_engine->generate_with_prompt(meta_info, prompts, length_limit, std::cout, payload);
            auto total_end_time = time_utils::now();
            meta_info.total_duration = (uint64_t)time_utils::duration_ns(total_start_time, total_end_time).first;
            
            json response = {
                {"model", model},
                {"message", {
                    {"role", "assistant"},
                    {"content", response_text},
                    {"images", nullptr}
                }},
                {"done", true},
                {"prompt_eval_count", meta_info.prompt_tokens},
                {"eval_count", meta_info.generated_tokens},
                {"total_duration", meta_info.total_duration},
                {"load_duration", meta_info.load_duration},
                {"prompt_eval_duration", meta_info.prefill_duration},
                {"eval_duration", meta_info.decoding_duration},
                {"done_reason", stop_reason_to_string(meta_info.stop_reason)}
            };
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
            send_response(response);

            // auto history = this->chat_engine->get_history();
            // std::cout << "history: " << history.first << std::endl;
            auto_chat_engine->clear_context();
        }
    } catch (const std::exception& e) {
        json error_response = ExceptionResponse(e);
        send_response(error_response);
    }
}

///@brief Handle the models request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_models(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    try {
        json models = supported_models.get_all_models_ollama();
        send_response(models);
    } catch (const std::exception& e) {
        send_response(flm::error_model::make_error(500, e.what()));
    }
}

///@brief Handle the version request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_version(const json& request,
                                std::function<void(const json&)> send_response,
                                StreamResponseCallback send_streaming_response) {
    std::string version = __FLM_VERSION__;
    
    json response = {{"version", version}};
    send_response(response);
}

/// Catalog metadata does not require a live engine or a model download.
json RestHandler::model_inventory(std::string_view target) {
    const auto raw_id = flm::http_guard::model_detail_id(flm::http_guard::route_path(target));
    const auto id = raw_id.empty() ? raw_id : supported_models.rectify_model_tag(raw_id);
    bool installed_only = false;
    auto q = target.find('?');
    if (q != target.npos) {
        auto query = target.substr(q + 1);
        while (!query.empty()) {
            const auto end = query.find('&');
            const auto field = query.substr(0, end);
            if (field == "installed=true") installed_only = true;
            else if (field == "installed=false") installed_only = false;
            else if (field == "installed" || field.starts_with("installed="))
                return flm::error_model::make_error(400, "installed must be true or false", "installed");
            if (end == query.npos) break;
            query.remove_prefix(end + 1);
        }
    }
    auto catalog = supported_models.get_all_models_openai(ctx_length);
    auto& rows = catalog.at("data");
    for (auto& row : rows) {
        const auto& tag = row.at("id").get_ref<const std::string&>();
        if (!id.empty() && id != tag) continue;
        bool installed = false;
        try {
            installed = downloader.is_model_downloaded(tag, true, true) == ModelDownloader::ModelStatus::Ready;
        } catch (const std::exception&) {
            // A partial, malformed, or vanished package is not usable. Keep the other entries visible.
        }
        row["installed"] = installed;
        if (!id.empty()) return row;
    }
    if (!raw_id.empty()) return UnknownModelResponse(raw_id);
    if (installed_only)
        rows.erase(std::remove_if(rows.begin(), rows.end(), [](const auto& r) {
            return r.at("installed") == false;
        }), rows.end());
    return catalog;
}

json RestHandler::health() {
    std::lock_guard lock(model_info_mutex);
    if (model_loading_.load(std::memory_order_acquire))
        return flm::error_model::make_error(503, "Model load in progress");
    // With two resident chat models, report the most recently used one: it is the
    // model a request without a "model" field would use.
    const auto tag = current_chat_tag();
    return json{{"status", "ok"}, {"model", tag == "model-faker" ? json(nullptr) : json(tag)}};
}

///@brief Handle the ps request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_ps(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    try {
        // Generate expires_at timestamp (1 hour from now)
        auto now = std::chrono::system_clock::now();
        auto expires_time = now + std::chrono::hours(1);
        auto expires_time_t = std::chrono::system_clock::to_time_t(expires_time);
        auto expires_tp = std::chrono::system_clock::from_time_t(expires_time_t);
        auto fractional_seconds = std::chrono::duration_cast<std::chrono::microseconds>(expires_time - expires_tp).count();
        
        // Get local time and timezone offset
        std::tm* local_tm = std::localtime(&expires_time_t);
        std::tm* utc_tm = std::gmtime(&expires_time_t);
        
        // Calculate timezone offset in minutes
        int offset_minutes = (local_tm->tm_hour - utc_tm->tm_hour) * 60 + (local_tm->tm_min - utc_tm->tm_min);
        if (local_tm->tm_mday != utc_tm->tm_mday) {
            offset_minutes += (local_tm->tm_mday > utc_tm->tm_mday) ? 1440 : -1440;
        }
        
        std::stringstream expires_ss;
        expires_ss.imbue(std::locale::classic()); // Use C locale to avoid commas
        expires_ss << std::put_time(local_tm, "%Y-%m-%dT%H:%M:%S");
        expires_ss << "." << std::setfill('0') << std::setw(5) << (fractional_seconds / 40); // 5 decimal places
        
        // Format timezone offset
        int offset_hours = offset_minutes / 60;
        int offset_mins = abs(offset_minutes % 60);
        expires_ss << (offset_minutes >= 0 ? "+" : "-") 
                  << std::setfill('0') << std::setw(2) << abs(offset_hours)
                  << ":" << std::setfill('0') << std::setw(2) << offset_mins;
        
        std::string expires_at = expires_ss.str();
        
        json entries = json::array();
        {
            std::lock_guard lock(model_info_mutex);
            for (const auto& record : chat_models) {
                if (record) entries.push_back(record->ps_entry);
            }
        }
        // Keep the historical placeholder for a default single-slot server with no chat model.
        if (entries.empty() && max_loaded_models == 1) {
            auto info = supported_models.get_model_info("model-faker").second;
            entries.push_back({{"name", "model-faker"}, {"model", "model-faker"},
                               {"size", info["size"]}, {"details", info["details"]}});
        }
        for (auto& entry : entries) entry["expires_at"] = expires_at;
        json response = {{"models", std::move(entries)}};
        send_response(response);
    } catch (const std::exception& e) {
        json error_response = ExceptionResponse(e);
        send_response(error_response);
    }
}

///@brief Handle the pull request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_pull(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Pull operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the push request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_push(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Push operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the delete request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_delete(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Delete operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the copy request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_copy(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Copy operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the create request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_create(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    json error_response = {{"error", "Create operation not implemented"}};
    send_response(error_response);
}

///@brief Handle the openai chat completion request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_chat_completion(json request,
                                               std::function<void(const json&)> send_response,
                                               StreamResponseCallback send_streaming_response,
                                               std::shared_ptr<CancellationToken> cancellation_token) {
    openai_chat_sink sink(send_response, send_streaming_response, stream_include_usage(request));
    std::string effort_param, error;
    if (!normalize_chat_reasoning(request, effort_param, error)) {
        sink.on_error({400, "invalid_request_error", error, effort_param, std::nullopt});
        return;
    }
    if (auto invalid = flm::openai::validate_generation_params(request, /*chat=*/true)) {
        send_response(*invalid);
        return;
    }
    if (has_value(request, "batch_messages")) {
        run_chat_batch(request, send_response, cancellation_token, effort_param);
        return;
    }
    run_chat_turn(request, sink, cancellation_token, /*discard_failed_stream_tail=*/true, effort_param);
}

/// \brief Validate and resolve `reasoning_effort` for a Chat Completions request.
/// \note Inkling-2 accepts all seven OpenAI levels verbatim plus numeric strings in [0, 0.99];
///       gpt-oss rejects "none"; Hy-Memory also takes its own "no_think"; every other model
///       receives the four canonical FLM levels.
static bool resolve_chat_reasoning_effort(const json& request, bool is_inkling, bool is_gpt_oss,
                                          bool is_hy_memory, std::optional<std::string>& resolved_effort,
                                          std::string& error, const std::string& effort_param) {
    resolved_effort.reset();
    std::optional<std::string> canonical;
    if (!chat_reasoning_effort_from_openai(request, canonical, error, is_hy_memory)) {
        const auto it = request.find("reasoning_effort");
        if (is_inkling && it != request.end() && it->is_string() && Inkling2::valid_effort(it->get<std::string>())) {
            resolved_effort = it->get<std::string>();
            return true;
        }
        return false;
    }
    if (!canonical.has_value()) {
        return true;
    }
    if (is_inkling) {
        resolved_effort = request.at("reasoning_effort").get<std::string>();
        return true;
    }
    if (is_gpt_oss && *canonical == "none") {
        error = effort_param + (effort_param == "reasoning.enabled" ? " false" : " \"none\"") +
                " is not supported by gpt-oss (use \"low\", \"medium\", or \"high\")";
        return false;
    }
    resolved_effort = std::move(canonical);
    return true;
}

json RestHandler::prompt_diagnostic(std::string_view path, const json& request) {
    using flm::error_model::make_error;
    if (!request.is_object()) return make_error(400, "Expected a JSON object");
    const bool has_model = has_value(request, "model");
    if (has_model && !request.at("model").is_string())
        return make_error(400, "Expected a model ID", "model");
    std::optional<std::string> canonical;
    if (has_model) {
        const auto& name = request.at("model").get_ref<const std::string&>();
        canonical = supported_models.rectify_model_tag(name);
        if (!supported_models.is_model_supported(*canonical)) return UnknownModelResponse(name);
    }
    // Any resident chat slot may be inspected; without a model, the most recently used one.
    std::shared_ptr<DiagnosticFrontend> host;
    bool resident = false;
    {
        std::lock_guard lock(model_info_mutex);
        const ChatModel* chosen = nullptr;
        if (canonical) {
            for (std::size_t i : {last_chat, 1 - last_chat})
                if (chat_models[i] && chat_models[i]->tag == *canonical) { chosen = chat_models[i].get(); break; }
        } else {
            chosen = chat_models[last_chat].get();
        }
        resident = chosen != nullptr;
        if (chosen) host = chosen->diagnostic;
    }
    if (canonical && !resident) return make_error(409, "The requested model is not resident", "model");
    if (!resident) return make_error(503, "No chat model is ready");
    if (!host) return make_error(501, "Prompt diagnostics are not supported for this frontend", "model");
    std::lock_guard lock(host->mutex);
    if (path != "/apply-template") return flm::prompt_tokens(path, request, *host->tokenizer);

    for (const auto& item : request.items()) {
        const auto& key = item.key();
        if (key != "model" && key != "messages" && key != "tools" && key != "tool_choice" &&
            key != "think" && key != "reasoning_effort" && key != "continue_final_message")
            return make_error(400, "Unsupported template-preview option", key);
    }
    auto msgs = request.find("messages");
    if (msgs == request.end() || !msgs->is_array() || msgs->empty())
        return make_error(400, "Expected a nonempty array of messages", "messages");
    for (const auto& message : *msgs) {
        if (!message.is_object() || !message.contains("role") || !message.at("role").is_string())
            return make_error(400, "Expected a chat message with a role", "messages");
        if (has_value(message, "images") || has_value(message, "audios"))
            return make_error(400, "Only text content can be previewed", "messages");
        if (has_value(message, "tool_calls")) {
            const auto& calls = message.at("tool_calls");
            if (!calls.is_array()) return make_error(400, "Expected tool_calls to be an array", "messages");
            for (const auto& call : calls) {
                if (!call.is_object()) return make_error(400, "Expected each tool call to be an object", "messages");
                if (has_value(call, "function") && !call.at("function").is_object())
                    return make_error(400, "Expected tool call function to be an object", "messages");
                const auto& fn = has_value(call, "function") ? call.at("function") : call;
                if (!fn.contains("name") || !fn.at("name").is_string())
                    return make_error(400, "Expected each tool call to name a function", "messages");
            }
        }
        const auto content = message.find("content");
        if (content == message.end() || content->is_string() || content->is_null()) continue;
        if (!content->is_array()) return make_error(400, "Expected text content", "messages");
        for (const auto& part : *content) {
            if (!part.is_object() || !part.contains("type") || part.at("type") != "text" ||
                !part.contains("text") || !part.at("text").is_string())
                return make_error(400, "Only text content can be previewed", "messages");
        }
    }
    auto tools = value_or(request, "tools", json::array());
    if (!tools.is_array()) return make_error(400, "Expected a tools array", "tools");
    std::string error;
    chat_constraint_request constraint;
    if (!chat_constraint_request_from_openai(request, tools, constraint, error))
        return make_error(400, error, "tool_choice");
    if (constraint.tool_choice == chat_tool_choice::NONE) tools.clear();
    if (!tools.empty() && !host->renderer->tools_enabled())
        return make_error(400, "This model does not render tool definitions", "tools");
    bool continued = false;
    if (!continue_request_from_openai(request, *msgs, constraint, continued, error))
        return make_error(400, error, "continue_final_message");
    std::optional<std::string> effort;
    if (!resolve_chat_reasoning_effort(request, false, false, false, effort, error, "reasoning_effort"))
        return make_error(400, error, "reasoning_effort");
    if (has_value(request, "think") && !request.at("think").is_boolean())
        return make_error(400, "Expected a boolean", "think");
    auto& renderer = *host->renderer;
    if (continued && (renderer.single_turn || !renderer.supports_continue_final_message()))
        return make_error(400, "This model cannot continue the final message", "continue_final_message");
    renderer.configure_parameter("enable_think", value_or(request, "think", host->default_think));
    if (effort) renderer.configure_parameter("reasoning_effort", *effort);
    try {
        auto messages = normalize_template(flm::chat::normalize_messages(*msgs, renderer.message_roles()));
        if (messages.empty()) return make_error(400, "No nonempty messages", "messages");
        if (continued && !(error = continue_final_message_error(messages)).empty())
            return make_error(400, error, "continue_final_message");
        return json{{"prompt", renderer.apply_chat_template(messages, tools, continued)}};
    } catch (const flm::chat::message_error& e) {
        return make_error(400, e.what(), "messages");
    }
}

void RestHandler::handle_anthropic_messages(const json& request, std::function<void(const json&)> send,
                                            StreamResponseCallback stream, std::shared_ptr<CancellationToken> cancel) {
    try {
        auto converted = flm::anthropic::convert(request);
        if (!converted.first_image.empty()) {
            std::string tag = converted.chat.at("model");
            tag = tag == "model-faker" ? current_chat_tag() : supported_models.rectify_model_tag(tag);
            if (supported_models.is_model_supported(tag) &&
                !model_list::capabilities_of(supported_models.get_model_info(tag).second).vision) {
                throw flm::anthropic::request_error(converted.first_image, "this model does not accept images");
            }
        }
        const bool wire_stream = converted.chat.value("stream", false);
        converted.chat["stream"] = true; // capture block order in JSON as well as SSE
        flm::anthropic::sink sink(send, std::move(stream), wire_stream, converted.show_local_thinking);
        run_chat_turn(converted.chat, sink, std::move(cancel), /*discard_failed_stream_tail=*/true,
                      "reasoning_effort", converted.thinking_budget, true);
    } catch (const flm::anthropic::request_error& e) {
        send(flm::error_model::make_error(400, e.what()));
    }
}

void RestHandler::handle_openai_responses(const json& request,
                                         std::function<void(const json&)> send_response,
                                         StreamResponseCallback send_streaming_response,
                                         std::shared_ptr<CancellationToken> cancellation_token) {
    flm::responses::sink sink(request, std::move(send_response), std::move(send_streaming_response));
    try {
        run_chat_turn(flm::responses::to_chat_request(request), sink, cancellation_token,
                      /*discard_failed_stream_tail=*/false);
    } catch (const flm::responses::request_error& e) {
        sink.on_error({400, "invalid_request_error", e.what(), e.param, std::nullopt});
    }
}

///@brief Run one chat turn and report it to a sink
///@note The caller supplies checked sampling fields, either from Chat Completions validation
///      or from the Responses adapter's own field checks. This turn handles model-specific
///      checks and generation; the sink owns the wire format.
///@param request the request, in the Chat Completions shape
///@param sink receives the turn: its start, its deltas when streamed, its end, or an error
///@param cancellation_token set when the client goes away
///@param discard_failed_stream_tail leave buffered output unsent on a reported generation failure
void RestHandler::run_chat_turn(const json& request, chat_sink& sink,
                                std::shared_ptr<CancellationToken> cancellation_token,
                                bool discard_failed_stream_tail, const std::string& effort_param,
                                int thinking_budget, bool use_source_paths) {
    auto bad_request = [&sink](const std::string& message, const std::string& param = std::string()) {
        sink.on_error({400, "invalid_request_error", message, param, std::nullopt});
    };
    try {
        // Extract OpenAI-style parameters
        if (!has_value(request, "messages") || !request.at("messages").is_array() || request.at("messages").empty()) {
            bad_request("'messages' is required and must be a non-empty array", "messages");
            return;
        }
        json current_messages = request.at("messages");
        std::string model = value_or(request, "model", current_chat_tag());
        const std::string request_backend = value_or(request, "backend", std::string());
        bool stream = value_or(request, "stream", false);
        const auto budget = output_budget(request);
        const int length_limit = budget.value_or(4096);
        json tools = value_or(request, "tools", json::array());

        // tool_choice, parallel_tool_calls and response_format become a decoding constraint
        chat_constraint_request constraint_request;
        std::string request_error;
        if (!chat_constraint_request_from_openai(request, tools, constraint_request, request_error)) {
            bad_request(request_error);
            return;
        }
        if (constraint_request.tool_choice == chat_tool_choice::NONE) {
            // the model is not shown the tools at all: banning the call opener alone
            // leaves it writing the call's JSON as plain text
            tools = json::array();
        }
        const int logprobs_top_n = value_or(request, "logprobs", false) ? value_or(request, "top_logprobs", 0) : -1;
        bool continue_final = false;
        if (!continue_request_from_openai(request, current_messages, constraint_request, continue_final, request_error)) {
            bad_request(request_error);
            return;
        }
        if (auto error = generation_model_error(model)) {
            const auto& body = error->at("error");
            sink.on_error({body.at("code").get<int>(), body.at("type").get<std::string>(),
                           body.at("message").get<std::string>(), body.value("param", std::string()),
                           std::nullopt});
            return;
        }
        // Validate reasoning_effort against the selected catalog family before loading can
        // download a model or unload the currently loaded engine.
        bool pre_is_inkling = false;
        bool pre_is_gpt_oss = false;
        bool pre_is_hy_memory = false;
        bool pre_reads_template_think = false;
        if (model == "model-faker") {
            auto* current = chat_models[last_chat] ? chat_models[last_chat]->engine.get() : nullptr;
            pre_is_inkling = dynamic_cast<Inkling2*>(current) != nullptr;
            pre_is_gpt_oss = dynamic_cast<GPT_OSS*>(current) != nullptr;
            pre_is_hy_memory = dynamic_cast<HyMemory*>(current) != nullptr;
            pre_reads_template_think = dynamic_cast<Qwen3_5VL*>(current) != nullptr;
        } else {
            const auto info = supported_models.get_model_info(supported_models.rectify_model_tag(model)).second;
            const std::string family = info.contains("details") && info["details"].is_object()
                ? info["details"].value("family", std::string()) : std::string();
            pre_is_inkling = (family == "inkling-2" || family == "inkling-2-dflash2");
            pre_is_gpt_oss = (family == "gpt-oss");
            pre_is_hy_memory = (family == "hy-memory");
            pre_reads_template_think = (family == "qwen3.5");
            if (thinking_budget > 0) {
                bool supported = false;
                if (family == "qwen3") {
                    try {
                        supported = flm::backend::resolve_model_backend(info, backend).backend == flm::backend::kFlmBackendId;
                    } catch (const std::runtime_error&) { /* backend unavailable with this selection */ }
                }
                if (!supported) {
                    bad_request("manual thinking budgets require the Qwen3 NPU backend", "thinking.budget_tokens");
                    return;
                }
            }
        }
        std::optional<std::string> resolved_effort;
        std::string effort_error;
        if (!resolve_chat_reasoning_effort(request, pre_is_inkling, pre_is_gpt_oss, pre_is_hy_memory, resolved_effort,
                                           effort_error, effort_param)) {
            bad_request(effort_error, effort_param);
            return;
        }

        auto read_template_think = [&](std::optional<bool>& value) {
            if (chat_thinking_override_from_openai(request, value, request_error)) return true;
            const char* param = request.at("chat_template_kwargs").is_object()
                ? "chat_template_kwargs.enable_thinking" : "chat_template_kwargs";
            bad_request(request_error, param);
            return false;
        };
        if (pre_reads_template_think && has_value(request, "chat_template_kwargs")) {
            std::optional<bool> preflight_override;
            if (!read_template_think(preflight_override)) return;
        }
        if (model == "model-faker" && !chat_models[last_chat]) {
            sink.on_error(model_load_failed_error(model, {}));
            return;
        }

        if (auto error = validate_chat_media(current_messages, use_source_paths)) {
            sink.on_error(*error);
            return;
        }

        auto load_start_time = time_utils::now();
        std::string refusal;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal);
        if (!chat) {
            sink.on_error(model_load_failed_error(model, refusal));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
        if (logprobs_top_n >= 0 && !auto_chat_engine->supports_logprobs()) {
            bad_request("logprobs is not supported by " + model);
            return;
        }
        if (continue_final && (auto_chat_engine->single_turn || !auto_chat_engine->supports_continue_final_message())) {
            bad_request("continue_final_message is not supported by " + model);
            return;
        }

        if (thinking_budget > 0 && !auto_chat_engine->supports_manual_thinking_budget()) {
            bad_request("manual thinking budgets require the Qwen3 NPU backend", "thinking.budget_tokens");
            return;
        }
        // Recheck against the loaded frontend in case a pull changed the selected catalog entry.
        const bool is_inkling = dynamic_cast<Inkling2*>(auto_chat_engine.get()) != nullptr;
        const bool is_gpt_oss = dynamic_cast<GPT_OSS*>(auto_chat_engine.get()) != nullptr;
        const bool is_hy_memory = dynamic_cast<HyMemory*>(auto_chat_engine.get()) != nullptr;
        if (!resolve_chat_reasoning_effort(request, is_inkling, is_gpt_oss, is_hy_memory, resolved_effort,
                                           effort_error, effort_param)) {
            bad_request(effort_error, effort_param);
            return;
        }

        // The Qwen spelling of think, honored by the Qwen3.5 package only; any other model
        // keeps ignoring it. Refused here, before anything streams.
        std::optional<bool> nested_think;
        if (dynamic_cast<Qwen3_5VL*>(auto_chat_engine.get()) != nullptr) {
            if (!read_template_think(nested_think)) return;
            if (nested_think.has_value() && !*nested_think) {
                constraint_request.allow_reasoning = false;
            }
        }

        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/true, nested_think, resolved_effort);
        apply_sampling_request(*auto_chat_engine, request);

        std::vector<size_t> original_indices;
        try {
            current_messages = flm::chat::normalize_messages(current_messages, auto_chat_engine->message_roles(),
                                                              (chat->positional_tool_results || chat->active_tool_reasoning) ? &original_indices : nullptr);
        } catch (const flm::chat::message_error& e) {
            bad_request(e.what());
            return;
        }
        std::vector<std::shared_ptr<const raw_rgb8_batch_t>> raw_rgb8;
        {
            // raw RGB8 frames only go to MiniCPM-V; any other model gets a clear 400 rather than a dropped image
            const bool takes_raw = dynamic_cast<MiniCPM_V*>(auto_chat_engine.get()) != nullptr;
            std::string raw_error;
            current_messages = normalize_template(current_messages, takes_raw ? &raw_rgb8 : nullptr, &raw_error, this->raw_rgb8_limits, use_source_paths);
            if (!raw_error.empty()) {
                bad_request(raw_error);
                return;
            }
        }
        if (current_messages.empty()) {
            bad_request("'messages' must contain at least one non-empty message", "messages");
            return;
        }
        if (chat->active_tool_reasoning) {
            flm::chat::apply_active_tool_reasoning(current_messages, request.at("messages"), original_indices);
        }
        if (chat->positional_tool_results) {
            if (auto error = flm::chat::order_parallel_tool_results(current_messages, original_indices)) {
                bad_request(error->message, error->param);
                return;
            }
        }
        if (continue_final) {
            request_error = continue_final_message_error(current_messages);
            if (!request_error.empty()) {
                bad_request(request_error);
                return;
            }
        }

        // see if we can use prompt cache
        chat_meta_info_t meta_info;
        meta_info.thinking_budget = thinking_budget;
        bool can_use_prompt_cache = false;
        if (auto_chat_engine->single_turn) {
            // reject multi-turn requests: any assistant message in the history
            // means the caller is trying to continue a prior turn, which this
            // model cannot support.
            bool has_assistant_msg = false;
            for (const auto& msg : current_messages) {
                if (msg.value("role", "") == "assistant") {
                    has_assistant_msg = true;
                    break;
                }
            }
            if (has_assistant_msg) {
                header_print("Warning", "Single-turn model received multi-turn request (assistant messages detected). Rejecting.");
                bad_request("This model only supports single-turn requests. Multi-turn conversation history (assistant messages) is not allowed.");
                return;
            }
        }
        else {
            // A model switch needs no case of its own: ensure_model_loaded
            // resets the cache whenever it replaces the engine, so the first
            // request on a new engine is a miss.
            cache_match_info_t cache_info;
            const bool engine_manages_cache = auto_chat_engine->manages_prefix_cache();
            if (engine_manages_cache) {
                // The model matches the rendered tokens against the prefixes it
                // saved and prefills the rest; a message-level miss must not
                // clear the context it would resume from. It logs what it reused.
                can_use_prompt_cache = true;
                meta_info.restore_allowed = true;
            }
            else {
                can_use_prompt_cache = chat->prompt_cache.can_use_cache(current_messages, auto_chat_engine->get_chat_template_type(), tools, cache_info);
            }
            if (engine_manages_cache) {
                // nothing to clear
            }
            else if (can_use_prompt_cache) {
                meta_info.restore_allowed = true;
                header_print("FLM", "Use cached prompt!");
                size_t matched_rounds = cache_info.matched_rounds + (auto_chat_engine->check_using_checkpint() ? 0 : 1);
                header_print("FLM", "Matched " + std::to_string(matched_rounds) +
                    " out of " + std::to_string(cache_info.total_rounds) + " messages (" +
                    std::to_string(cache_info.total_rounds - matched_rounds) + " new to prefill).");
            }
            else {
                // cannot use cache, clear and re-insert all
                header_print("FLM", "Prompt cache miss.");
                header_print("FLM", "Clearing context...");
                auto_chat_engine->clear_context();
            }
        }

        if (model.starts_with("gemma4-it")) {
            current_messages = convert_tool_responses_gemma4(current_messages);
        }

        // std::cout << "FLM current_messages: \n" << current_messages.dump(4) << std::endl;

        lm_uniform_input_t uniformed_input;
        uniformed_input.messages = current_messages;
        uniformed_input.raw_rgb8 = std::move(raw_rgb8);
        uniformed_input.tools = tools;
        uniformed_input.requested_max_new_tokens = budget;
        meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
        meta_info.max_prefill_len = chat->prefill_chunk;
        meta_info.ignore_eos = value_or(request, "ignore_eos", false);
        meta_info.min_tokens = value_or(request, "min_tokens", 0);
        meta_info.logprobs_top_n = logprobs_top_n;
        meta_info.continue_final_message = continue_final;
        try {
            meta_info.constraint = auto_chat_engine->make_constraint(constraint_request);
        } catch (const std::invalid_argument& e) {
            // the request asks for something this model's format cannot do, or a bad schema
            bad_request(e.what());
            return;
        }
        // tool markup is only a tool call when the request offered tools
        chat_parse_options parse_options;
        parse_options.tools = &tools;
        parse_options.parse_tool_calls = !tools.empty() && constraint_request.tool_choice != chat_tool_choice::NONE;
        parse_options.keep_whitespace = continue_final;
        // a model that reasons first reads the continued message as its reasoning
        parse_options.reasoning_may_close = continue_final && auto_chat_engine->thinking_enabled();

        const chat_format_spec& spec = auto_chat_engine->get_chat_format();
        // where the output starts, once insert() has left the prompt's tail in meta_info
        auto output_prefill = [&] {
            return chat_format_prefill(spec, meta_info.prompt_tail, meta_info.continue_final_message,
                                       parse_options.parse_tool_calls);
        };
        // the end of the turn as the sink is told it; reads the engine, so call it when the turn is over
        auto turn_end = [&](const chat_msg& message, bool generated) {
            // Follow meta_info for the finish reason. A tool call is only visible after
            // parsing the generated text, so promote the stop reason here, and only on an
            // otherwise clean stop: every other case (length, cancel, error) takes
            // precedence, since a truncated or aborted generation must not be reported
            // to the client as a complete tool call.
            if (!message.tool_calls.empty() && meta_info.stop_reason == stop_reason_t::EOT_DETECTED) {
                meta_info.stop_reason = stop_reason_t::TOOL_DETECTED;
            }
            chat_turn_end end;
            end.finish = chat_finish_from(meta_info.stop_reason);
            end.generated = generated;
            end.message = &message;
            end.prompt_tokens = meta_info.prompt_tokens;
            end.cached_prompt_tokens = meta_info.cached_prompt_tokens;
            end.generated_tokens = meta_info.generated_tokens;
            end.load_duration = meta_info.load_duration;
            end.prefill_duration = meta_info.prefill_duration;
            end.decoding_duration = meta_info.decoding_duration;
            if (generated || stream) {
                // a turn cancelled before it began reports its usage only on a stream
                end.context_tokens = auto_chat_engine->get_current_context_length();
                end.context_capacity = auto_chat_engine->get_max_length();
            }
            end.prefix_cache = meta_info.prefix_cache.valid ? &meta_info.prefix_cache : nullptr;
            return end;
        };
        if (stream){
            cancellation_token->reset();
            sink.on_begin({model, true});
            // declared first, so it outlives the stream whose flush hook reads it
            std::unique_ptr<chat_logprobs_aligner> logprobs;
            chat_turn_ostream ostream(spec, parse_options, sink);  // parses the text, the sink gets the deltas

            header_print("FLM", "Start prefill...");
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        sink.on_end(turn_end(ostream.finish(), false));
                        auto_chat_engine->clear_context();
                        chat->prompt_cache.reset();
                        return;
                    }

                    sink.on_error(prefill_failed_error(meta_info));
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                    return;
                }
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            chat_turn_start start;
            start.prompt_tokens = meta_info.prompt_tokens;
            start.cached_prompt_tokens = meta_info.cached_prompt_tokens;
            try {
                if (meta_info.logprobs_top_n >= 0) {
                    // each flush is placed before the parser sees it, so a content delta finds its tokens
                    logprobs = std::make_unique<chat_logprobs_aligner>(auto_chat_engine.get(), meta_info.logprobs);
                    start.content_logprobs = [&logprobs](const std::string& content) { return logprobs->take_content(content); };
                    ostream.start(output_prefill(), [&logprobs](const std::string& written) { logprobs->on_flush(written); });
                }
                else {
                    ostream.start(output_prefill());
                }
                sink.on_start(start);
                header_print("FLM", "Start generating...");
                auto_chat_engine->generate(meta_info, length_limit, ostream, [&] { return cancellation_token->cancelled(); });
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) chat->prompt_cache.reset();
                return;
            } catch (const std::exception& e) {
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                sink.on_error(engine_exception_error(e));
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                chat->prompt_cache.reset();
            }

            try {
                if (discard_failed_stream_tail && meta_info.stop_reason == ERROR_DETECTED) {
                    // Finalizing can emit buffered text and commit SSE headers before the error.
                    const chat_msg no_message;
                    sink.on_end(turn_end(no_message, true));
                } else {
                    sink.on_end(turn_end(ostream.finish(), true));
                }
            } catch (const std::exception& e) {
                header_print("ERROR", std::string("Finishing the stream failed: ") + e.what());
                sink.on_error(engine_exception_error(e));
            }
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
        }
        else {
            sink.on_begin({model, false});
            nullstream nstream;
            // with logprobs the text is still dropped, but each token is placed as it is written
            std::unique_ptr<chat_logprobs_ostream> lstream;
            if (meta_info.logprobs_top_n >= 0) {
                lstream = std::make_unique<chat_logprobs_ostream>(auto_chat_engine.get(), meta_info.logprobs);
            }
            std::ostream& out = lstream ? static_cast<std::ostream&>(*lstream) : nstream;
            std::string response_text;
            header_print("FLM", "Start prefill...");
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        const chat_msg no_message;  // end.message points at it
                        sink.on_end(turn_end(no_message, false));
                        auto_chat_engine->clear_context();
                        chat->prompt_cache.reset();
                        return;
                    }
                    sink.on_error(prefill_failed_error(meta_info));
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                    return;
                }
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            chat_turn_start start;
            start.prompt_tokens = meta_info.prompt_tokens;
            start.cached_prompt_tokens = meta_info.cached_prompt_tokens;
            if (lstream) {
                start.content_logprobs = [&lstream](const std::string& content) { return lstream->aligner().take_content(content); };
            }
            sink.on_start(start);
            header_print("FLM", "Start generating...");
            try {
                response_text = auto_chat_engine->generate(meta_info, length_limit, out, [&] { return cancellation_token->cancelled(); });
                out.flush();
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            // A character the generation stopped partway through can never be finished
            response_text = sanitize_utf8(response_text);
            chat_msg message = chat_parse(spec, output_prefill() + response_text, false, parse_options);
            for (chat_tool_call& call : message.tool_calls) {
                call.id = chat_new_tool_call_id();
            }
            const chat_turn_end end = turn_end(message, true);
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                chat->prompt_cache.reset();
            }
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
            sink.on_end(end);
        }

    } catch (const std::exception& e) {
        sink.on_error(exception_error(e));
    }
}

///@brief Run the conversations of a request's `batch_messages` together
///@note An FLM extension of Chat Completions. `batch_messages` is an array of `messages` arrays, each a
///      conversation of its own: none sees another, nor the conversation the server holds, which a batch
///      leaves as it is. The request's other fields apply to every conversation. The reply is one
///      chat.completion whose choice i answers conversation i and carries that conversation's `usage`.
///      Which conversations run as one batch is the model's to decide (AutoModel::generate_batch).
///      Not streamed, and without tools, response_format, logprobs, continue_final_message, ignore_eos
///      or min_tokens: the request is refused when it asks for one.
///@param request the request, in the Chat Completions shape but for `batch_messages`
///@param send_response sends the one body of the response
///@param cancellation_token set when the client goes away
void RestHandler::run_chat_batch(const json& request, std::function<void(const json&)> send_response,
                                 std::shared_ptr<CancellationToken> cancellation_token,
                                 const std::string& effort_param) {
    auto fail = [&send_response](const chat_error& error) { send_response(openai_error_json(error)); };
    auto bad_request = [&fail](const std::string& message, const std::string& param = std::string()) {
        fail({400, "invalid_request_error", message, param, std::nullopt});
    };
    try {
        const json& batch = request.at("batch_messages");
        if (!batch.is_array() || batch.empty()) {
            bad_request("'batch_messages' must be a non-empty array of 'messages' arrays", "batch_messages");
            return;
        }
        // where conversation i is in the request, for an error about it
        auto at = [](size_t i) { return "batch_messages[" + std::to_string(i) + "]"; };
        for (size_t i = 0; i < batch.size(); i++) {
            if (!batch[i].is_array() || batch[i].empty()) {
                bad_request("'" + at(i) + "' must be a non-empty array of messages", "batch_messages");
                return;
            }
        }
        // a field counts as asked for unless it is false, 0 or an empty array, which ask for nothing
        auto asked = [&request](const char* key) {
            if (!has_value(request, key)) return false;
            const json& v = request.at(key);
            return !(v.is_boolean() && !v.get<bool>()) && !(v.is_number() && v.get<double>() == 0) &&
                   !(v.is_array() && v.empty());
        };
        for (const char* key : {"messages", "stream", "tools", "tool_choice", "response_format", "logprobs",
                                "continue_final_message", "ignore_eos", "min_tokens"}) {
            if (asked(key)) {
                bad_request(std::string("'") + key + "' cannot be combined with 'batch_messages'", key);
                return;
            }
        }
        std::string model = value_or(request, "model", current_chat_tag());
        const std::string request_backend = value_or(request, "backend", std::string());
        const auto budget = output_budget(request);
        const int length_limit = budget.value_or(4096);
        if (auto error = generation_model_error(model)) {
            const auto& body = error->at("error");
            fail({body.at("code").get<int>(), body.at("type").get<std::string>(),
                  body.at("message").get<std::string>(), body.value("param", std::string()), std::nullopt});
            return;
        }
        if (model == "model-faker" && !chat_models[last_chat]) {
            fail(model_load_failed_error(model, {}));
            return;
        }
        std::vector<json> conversations(batch.begin(), batch.end());
        for (size_t i = 0; i < conversations.size(); i++) {
            if (auto error = validate_chat_media(conversations[i])) {
                // the check names a part from `messages` on: put it in its conversation
                error->message = at(i) + ": " + error->message;
                if (error->param.starts_with("messages")) error->param = at(i) + error->param.substr(8);
                fail(*error);
                return;
            }
        }

        auto load_start_time = time_utils::now();
        std::string refusal;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal);
        if (!chat) {
            fail(model_load_failed_error(model, refusal));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
        // Before the request's settings reach the model: a model that runs no batch is left as it was.
        if (auto_chat_engine->batch_rows() == 0) {
            bad_request("'batch_messages' is not supported by " + model + " on backend '" + auto_chat_engine->backend_id() + "'",
                        "batch_messages");
            return;
        }
        std::optional<std::string> resolved_effort;
        std::string effort_error;
        if (!resolve_chat_reasoning_effort(request, false, false, false, resolved_effort, effort_error, effort_param)) {
            bad_request(effort_error, effort_param);
            return;
        }
        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/true, std::nullopt, resolved_effort);
        apply_sampling_request(*auto_chat_engine, request);

        // raw RGB8 frames only go to MiniCPM-V; any other model gets a clear 400 rather than a dropped image
        const bool takes_raw = dynamic_cast<MiniCPM_V*>(auto_chat_engine.get()) != nullptr;
        std::vector<chat_batch_turn_t> turns(conversations.size());
        // --max-raw-frames and --max-raw-mb are what one request may carry: here, all its conversations
        size_t raw_frames = 0;
        size_t raw_bytes = 0;
        for (size_t i = 0; i < conversations.size(); i++) {
            json messages;
            try {
                messages = flm::chat::normalize_messages(conversations[i], auto_chat_engine->message_roles(), nullptr);
            } catch (const flm::chat::message_error& e) {
                bad_request(at(i) + ": " + e.what());
                return;
            }
            std::vector<std::shared_ptr<const raw_rgb8_batch_t>> raw_rgb8;
            std::string raw_error;
            messages = normalize_template(messages, takes_raw ? &raw_rgb8 : nullptr, &raw_error, this->raw_rgb8_limits);
            if (!raw_error.empty()) {
                bad_request(at(i) + ": " + raw_error);
                return;
            }
            if (messages.empty()) {
                bad_request("'" + at(i) + "' must contain at least one non-empty message", "batch_messages");
                return;
            }
            for (const auto& frames : raw_rgb8) {
                raw_frames += (size_t)frames->frames;
                raw_bytes += frames->data.size();
            }
            if (raw_frames > this->raw_rgb8_limits.max_frames || raw_bytes > this->raw_rgb8_limits.max_bytes) {
                bad_request(at(i) + ": the conversations up to this one carry more than " +
                            std::to_string(this->raw_rgb8_limits.max_frames) + " frames or " +
                            std::to_string(this->raw_rgb8_limits.max_bytes) + " bytes of raw frames in one request",
                            "batch_messages");
                return;
            }
            turns[i].input.messages = std::move(messages);
            turns[i].input.raw_rgb8 = std::move(raw_rgb8);
            turns[i].input.requested_max_new_tokens = budget;
            turns[i].meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
            turns[i].meta_info.max_prefill_len = chat->prefill_chunk;
        }
        conversations.clear();

        header_print("FLM", "Start a batch of " << turns.size() << " conversation(s)...");
        const auto batch_start_time = time_utils::now();
        try {
            auto_chat_engine->generate_batch(turns, length_limit, [&] { return cancellation_token->cancelled(); });
        } catch (const ModelRequestError& error) {
            fail(model_error(error));
            if (error.session_cleared()) {
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
            }
            return;
        } catch (const std::exception& e) {
            fail(engine_exception_error(e));
            auto_chat_engine->clear_context();
            chat->prompt_cache.reset();
            return;
        }
        const double batch_s = static_cast<double>(time_utils::duration_ns(batch_start_time, time_utils::now()).first) / 1e9;

        const chat_format_spec& spec = auto_chat_engine->get_chat_format();
        const json no_tools = json::array();
        chat_parse_options parse_options;
        parse_options.tools = &no_tools;
        parse_options.parse_tool_calls = false;
        json choices = json::array();
        long long prompt_tokens = 0;
        long long generated_tokens = 0;
        for (size_t i = 0; i < turns.size(); i++) {
            const chat_meta_info_t& meta = turns[i].meta_info;
            if (meta.stop_reason == CANCEL_DETECTED) {
                // the client went away: nobody is left to read a body
                header_print("❌ ", "Batch Cancelled!");
                send_response(json());
                return;
            }
            // A character the generation stopped partway through can never be finished
            const chat_msg parsed = chat_parse(spec, chat_format_prefill(spec, meta.prompt_tail, false, false) +
                                                         sanitize_utf8(turns[i].text), false, parse_options);
            json message;
            message["role"] = "assistant";
            if (!parsed.reasoning.empty()) {
                message["reasoning_content"] = parsed.reasoning;
            }
            message["content"] = parsed.content;
            choices.push_back({
                {"index", i},
                {"message", message},
                {"logprobs", nullptr},
                {"finish_reason", openai_finish_reason(chat_finish_from(meta.stop_reason))},
                {"usage", {
                    {"prompt_tokens", meta.prompt_tokens},
                    {"completion_tokens", meta.generated_tokens},
                    {"total_tokens", meta.prompt_tokens + meta.generated_tokens},
                    // of the batch the conversation ran in: its prompts are prefilled together
                    {"prefill_duration_ttft", static_cast<double>(meta.prefill_duration) / 1'000'000'000},
                    // from there to this conversation's last token
                    {"decoding_duration", static_cast<double>(meta.decoding_duration) / 1'000'000'000},
                }}
            });
            prompt_tokens += meta.prompt_tokens;
            generated_tokens += meta.generated_tokens;
        }
        std::ostringstream summary;
        summary << std::fixed << std::setprecision(3) << "Batch done: " << turns.size() << " conversation(s), prompt "
                << prompt_tokens << " tokens, generated " << generated_tokens << " tokens in " << batch_s << " s";
        header_print("FLM", summary.str());
        send_response(json{
            {"id", flm::openai::random_id("chatcmpl-", 24)},
            {"object", "chat.completion"},
            {"created", static_cast<long long>(std::time(nullptr))},
            {"model", model},
            {"choices", choices},
            {"usage", {
                {"prompt_tokens", prompt_tokens},
                {"prompt_tokens_details", {{"cached_tokens", 0}}},
                {"completion_tokens", generated_tokens},
                {"total_tokens", prompt_tokens + generated_tokens},
                {"load_duration", static_cast<double>(turns.front().meta_info.load_duration) / 1'000'000'000},
                // rendering the prompts, the vision model and every batch the conversations ran in
                {"batch_duration", batch_s},
            }},
            {"service_tier", "default"}
        });
    } catch (const std::exception& e) {
        fail(exception_error(e));
    }
}

///@brief Handle the openai audio transcriptions request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_audio_transcriptions(const json& request,
                                        std::function<void(const json&)> send_response,
                                        StreamResponseCallback send_streaming_response,
                                        std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        if (!request.contains("file") || !request["file"].is_string()) {
            send_response({{"error", {{"message", "the request has no audio file (multipart field \"file\")"}, {"type", "invalid_request_error"}, {"code", 400}}}});
            return;
        }
        std::string model = request["model"];
        std::string file_content = request["file"].get<std::string>();
        std::vector<uint8_t> audio_raw(file_content.begin(), file_content.end());
        std::string language = request.value("language", "");
        std::string prompt = request.value("prompt", "");
        std::string response_format = request.value("response_format", "json");
        const std::string stream_field = request.contains("stream") && request["stream"].is_string() ? request["stream"].get<std::string>() : "";
        const bool stream = request.contains("stream") && (request["stream"].is_boolean() ? request["stream"].get<bool>() : (stream_field == "true" || stream_field == "1"));
        auto form_int = [&request](const char* key, int fallback) {
            if (!request.contains(key)) return fallback;
            if (request[key].is_number_integer()) return request[key].get<int>();
            try { return std::stoi(request[key].get<std::string>()); } catch (...) { throw std::invalid_argument(std::string(key) + " must be an integer"); }
        };
        json response;
        if (response_format != "json" && response_format != "text" && response_format != "verbose_json" &&
            response_format != "srt" && response_format != "vtt") {
            throw std::invalid_argument("unsupported response_format: " + response_format +
                                        " (json, text, verbose_json, srt or vtt)");
        }
        // Segments need the timestamps; json and text are the same transcript without them.
        const bool timed = response_format == "verbose_json" || response_format == "srt" || response_format == "vtt";
        // A model that transcribes by itself (r2t2) answers when it is the one asked for; any other model name is served by
        // the Whisper sidecar (--asr 1), as before.
        Qwen3_ASR* self_asr = nullptr;
        int asr_chunk = chat_models[last_chat] ? chat_models[last_chat]->prefill_chunk : prefill_chunk_len_arg;
        // --asr r2t2:...: the sidecar answers every transcription, so the chat model stays loaded
        if (this->asr_sidecar_engine) {
            self_asr = dynamic_cast<Qwen3_ASR*>(this->asr_sidecar_engine.get());
            if (max_loaded_models == 2) asr_chunk = asr_sidecar_prefill_chunk;
        } else if (!model.empty() && supported_models.is_model_supported(supported_models.rectify_model_tag(model))) {
            auto [asr_tag, asr_info] = this->supported_models.get_model_info(model);
            if (asr_info.contains("details") && asr_info["details"].value("family", "") == "r2t2") {
                auto* chat = ensure_model_loaded(model);
                if (!chat) throw std::runtime_error("failed to load " + model);
                self_asr = dynamic_cast<Qwen3_ASR*>(chat->engine.get());
                asr_chunk = chat->prefill_chunk;
            }
        }
        std::string audio_context;
        std::string language_name;
        double duration = 0.0;
        if (this->asr || self_asr) {
            // Transcripts are user speech: log them only when FLM_LOG_CONTENT or FLM_LOG_RAW_OUTPUT asks.
            const bool log_transcript = flm::log_privacy::raw_output_enabled();
            std::ostream no_log(nullptr);
            std::ostream& transcript_log = log_transcript ? std::cout : no_log;
            if (self_asr && stream) {
                // Append-only text as the audio is processed chunk by chunk (OpenAI transcription events): the model's streaming mode on a whole file
                header_print("FLM", "Transforming audio to text, streaming (" << model << ")...");
                chat_meta_info_t asr_meta;
                asr_meta.max_prefill_len = asr_chunk;
                cancellation_token->reset();
                auto sse = [&send_streaming_response](const json& event, bool final) { send_streaming_response(json("data: " + event.dump() + "\n\n"), final); };
                const int chunk_ms = form_int("chunk_size_ms", 1000);
                const int lookahead_ms = form_int("lookahead_ms", 160);
                const int unfixed = form_int("unfixed_token_num", 1);
                try {
                    audio_context = self_asr->transcribe_streaming(asr_meta, audio_raw, language, prompt, chunk_ms, lookahead_ms, unfixed,
                        [&sse](const std::string& delta) { sse({{"type", "transcript.text.delta"}, {"delta", delta}}, false); },
                        language_name, duration, [&] { return cancellation_token->cancelled(); });
                } catch (const std::invalid_argument& e) {
                    send_response({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}, {"code", 400}}}});
                    return;
                }
                sse({{"type", "transcript.text.done"}, {"text", audio_context}}, false);
                send_streaming_response(json("data: [DONE]\n\n"), true);
                return;
            }
            if (self_asr) {
                header_print("FLM", "Transforming audio to text (" << model << ")...");
                chat_meta_info_t asr_meta;
                asr_meta.max_prefill_len = asr_chunk;
                transcript_log << "Audio content: " << std::flush;
                audio_context = self_asr->transcribe(asr_meta, audio_raw, language, prompt, request.value("max_tokens", 8192), transcript_log,
                                                     language_name, duration, [&] { return cancellation_token->cancelled(); });
                transcript_log << std::endl;
            } else {
#ifndef FASTFLOWLM_LINUX_LIMITED_MODELS
            this->whisper_engine->load_audio(audio_raw);
            header_print("FLM", "Transforming audio to text...");
            transcript_log << "Audio content: " << std::flush;
            std::pair<std::string, std::string> audio_result = this->whisper_engine->generate(Whisper::whisper_task_type_t::e_transcribe, true, timed, transcript_log, language, prompt);
            audio_context = audio_result.first;
            language_name = audio_result.second;
            duration = this->whisper_engine->audio_duration();
            transcript_log << std::endl;
#else
            throw std::runtime_error("ASR models are not supported in this build");
#endif
            }

            if (response_format == "json") {
                response = {
                    {"model", model},
                    {"text", audio_context}
                };
            }
            else if (response_format == "text") {
                response = audio_context;  // a string goes out as a text/plain body
            }
            else {
                std::vector<transcript::Segment> segments = transcript::split_segments(audio_context, duration);
                if (response_format == "srt") {
                    response = transcript::to_srt(segments);
                }
                else if (response_format == "vtt") {
                    response = transcript::to_vtt(segments);
                }
                else {
                    // Whisper's decoder keeps no per-segment statistics: tokens,
                    // avg_logprob, compression_ratio and no_speech_prob are
                    // placeholders that no client filter drops a segment on.
                    json segments_json = json::array();
                    std::string text;
                    for (const transcript::Segment& segment : segments) {
                        segments_json.push_back({
                            {"id", (int)segments_json.size()},
                            {"seek", 0},
                            {"start", segment.start},
                            {"end", segment.end},
                            {"text", segment.text},
                            {"tokens", json::array()},
                            {"temperature", 0.0},
                            {"avg_logprob", 0.0},
                            {"compression_ratio", 0.0},
                            {"no_speech_prob", 0.0}
                        });
                        text += segment.text;
                    }
                    // OpenAI names the language in lower case, as openai-whisper's LANGUAGES.
                    std::transform(language_name.begin(), language_name.end(), language_name.begin(),
                                   [](unsigned char c) { return (char)std::tolower(c); });
                    response = {
                        {"task", "transcribe"},
                        {"language", language_name},
                        {"duration", duration},
                        {"text", text},
                        {"segments", segments_json},
                        {"model", model}
                    };
                }
            }
        }
        else {
            header_print("Warning", "No asr model loaded, cannot load audio file");
        }
        send_response(response);
        //this->whisper_engine->clear_context();
    }
    catch (const std::exception& e) {
        send_response(ExceptionResponse(e));
    }
}

///@brief Handle the openai completion request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_completion(const json& request,
    std::function<void(const json&)> send_response,
    StreamResponseCallback send_streaming_response,
    std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        if (auto error = flm::openai::validate_generation_params(request, /*chat=*/false)) {
            send_response(*error);
            return;
        }
        if (!has_value(request, "prompt") || !request.at("prompt").is_string() || request.at("prompt").get<std::string>().empty()) {
            send_response(flm::error_model::make_error(400, "'prompt' is required and must be a non-empty string", "prompt"));
            return;
        }
        std::string prompt = request.at("prompt");
        std::string model = value_or(request, "model", current_chat_tag());
        const std::string request_backend = value_or(request, "backend", std::string());
        bool stream = value_or(request, "stream", false);
        // direct return if model not supported
        if (auto error = generation_model_error(model)) {
            send_response(*error);
            return;
        }

        const auto budget = output_budget(request);
        const int length_limit = budget.value_or(4096);

        std::string refusal;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal);
        if (!chat) {
            send_response(ModelLoadFailedResponse(model, refusal));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        // This shares the engine with /v1/chat/completions and replaces the
        // conversation in it, so the chat cache no longer describes it.
        chat->prompt_cache.reset();

        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/true);
        apply_sampling_request(*auto_chat_engine, request);

        chat_meta_info_t meta_info;
        meta_info.max_prefill_len = chat->prefill_chunk;
        meta_info.ignore_eos = value_or(request, "ignore_eos", false);
        meta_info.min_tokens = value_or(request, "min_tokens", 0);
        lm_uniform_input_t uniformed_input;
        uniformed_input.requested_max_new_tokens = budget;
        header_print("FLM", "Start generating...");

        const auto finish_reason = [&] {
            return meta_info.stop_reason == MAX_LENGTH_REACHED ? "length" : "stop";
        };
        const auto completion_usage = [&] {
            json usage = {
                {"prompt_tokens", meta_info.prompt_tokens},
                {"prompt_tokens_details", {{"cached_tokens", meta_info.cached_prompt_tokens}}},
                {"completion_tokens", meta_info.generated_tokens},
                {"total_tokens", meta_info.prompt_tokens + meta_info.generated_tokens}
            };
            if (meta_info.prefix_cache.valid) usage["flm_prefix_cache"] = prefix_cache_usage_json(meta_info.prefix_cache);
            return usage;
        };
        const auto generate = [&](std::ostream& out) {
            auto_chat_engine->generate(meta_info, length_limit, out,
                                       [&] { return cancellation_token && cancellation_token->cancelled(); });
            if (meta_info.stop_reason == ERROR_DETECTED) {
                throw std::runtime_error("Generation failed");
            }
        };

        if (stream) {
            // Create a wrapper callback that passes the pre-formatted SSE string directly
            bool stream_started = false;
            auto openai_stream_callback = [&send_streaming_response, &stream_started](const std::string& data, bool is_final) {
                stream_started = true;
                json data_json = data;
                send_streaming_response(data_json, is_final);
                };
            const bool include_usage = stream_include_usage(request);
            streaming_ostream_openai ostream(model, openai_stream_callback, include_usage);
            const auto finalize = [&] {
                ostream.finalize(finish_reason(), include_usage ? completion_usage() : json());
            };
            // Once a chunk is out the headers are sent, so an error can only go
            // out as one more event, and the stream still has to be ended or the
            // client waits on it until its own timeout
            auto send_stream_error = [&](const json& error_response) {
                if (stream_started) {
                    const auto ev = flm::error_model::extract_error(error_response);
                    const std::string frame = ev
                        ? flm::error_model::stream_error_frame(flm::error_model::Protocol::OpenAI, *ev)
                        : "data: " + flm::error_model::dump_json(error_response) + "\n\n";
                    send_streaming_response(json(frame), false);
                    send_streaming_response(json("data: [DONE]\n\n"), true);
                } else {
                    send_response(error_response);
                }
                };
            uniformed_input.prompt = prompt;
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token && cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || (cancellation_token && cancellation_token->cancelled())) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        finalize();
                        auto_chat_engine->clear_context();
                        return;
                    }
                    send_stream_error(PrefillFailedResponse(meta_info));
                    auto_chat_engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                send_stream_error(EngineExceptionResponse(e));
                auto_chat_engine->clear_context();
                return;
            }
            try {
                generate(ostream);
            } catch (const ModelRequestError& error) {
                send_stream_error(ModelErrorResponse(error));
                return;
            } catch (const std::exception& e) {
                send_stream_error(EngineExceptionResponse(e));
                auto_chat_engine->clear_context();
                return;
            }
            try {
                finalize();
            } catch (const std::exception& e) {
                header_print("ERROR", std::string("Finishing the stream failed: ") + e.what());
                send_stream_error(EngineExceptionResponse(e));
            }
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());

            auto_chat_engine->clear_context();
        }
        else {
            std::stringstream ss;
            wstream_buf obuf(ss);
            std::ostream ostream(&obuf);
            uniformed_input.prompt = prompt;
            try {
                bool success = auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token && cancellation_token->cancelled(); });
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || (cancellation_token && cancellation_token->cancelled())) {
                        header_print("❌ ", "Prefill Cancelled!");
                        send_response(json());
                        auto_chat_engine->clear_context();
                        return;
                    }
                    send_response(PrefillFailedResponse(meta_info));
                    auto_chat_engine->clear_context();
                    return;
                }
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            try {
                generate(ostream);
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                return;
            }
            std::string response_text = ss.str();
            auto history = auto_chat_engine->get_history();

            json response = {
                {"id", flm::openai::random_id("cmpl-", 24)},
                {"object", "text_completion"},
                {"created", (int)std::time(nullptr)},
                {"model", model},
                {"choices", json::array({
                    {
                        {"text", response_text},
                        {"index", 0},
                        {"logprobs", nullptr},
                        {"finish_reason", finish_reason()}
                    }
                })},
                {"usage", completion_usage()}
            };
            log_request_summary(meta_info, auto_chat_engine->get_current_context_length(), auto_chat_engine->get_max_length());
            send_response(response);
        }
    }
    catch (const std::exception& e) {
        send_response(ExceptionResponse(e));
    }
}
