/*!
 *  Copyright (c) 2026 Advanced Micro Devices, Inc.
 * \file rest_handler.cpp
 * \brief RestHandler class and related declarations
 * \author FastFlowLM Team
 * \date 2025-08-05
 *  \version 0.9.24
 */
#include "rest_handler.hpp"
#include "dual_serve.hpp"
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
#ifndef FLM_NO_AUDIO
#include "audio/audio_decoder.hpp"
#endif
#include "build_features.hpp"
#include "image/image_reader.hpp"
#include "image/raw_rgb8.hpp"
#include "base64.hpp"
#include "chat/message_roles.hpp"
#include "chat/tool_image_capability.hpp"
#include "chat/active_tool_reasoning.hpp"
#include "chat/chat_gemma4_tools.hpp"
#include "chat/positional_tool_results.hpp"
#include "utils/log_privacy.hpp"
#include "utils/flm_profile.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include "AutoModel/context_length.hpp"
#include "AutoModel/chat_batch.hpp"
#include "AutoModel/modeling_gpt_oss.hpp"
#include "AutoModel/modeling_hy_memory.hpp"
#include "AutoModel/modeling_inkling2.hpp"
#include "AutoModel/modeling_muse_glimmer.hpp"
#include "AutoModel/modeling_lfm3.hpp"
#include "AutoModel/modeling_minicpm5.hpp"
#include "AutoModel/modeling_qwen4.hpp"
#include "AutoModel/modeling_bonsai27b.hpp"
#include "AutoModel/modeling_qwen3.hpp"
#include "AutoModel/modeling_minicpm_v.hpp"
#include "AutoModel/modeling_minicpm_v_bf16.hpp"
#include "AutoModel/modeling_minicpm_v_q80.hpp"
#include "AutoModel/minicpm_v_q80_batch.hpp"
#ifndef FLM_NO_AUDIO
#include "AutoModel/modeling_qwen3_asr.hpp"
#endif
#include "AutoModel/modeling_qwen3_5vl.hpp"
#ifndef FLM_NO_AUDIO
#include "whisper/transcript_format.hpp"
#include "whisper/language_table.hpp"
#endif
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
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
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    const std::string text((std::istreambuf_iterator<char>(meminfo)), std::istreambuf_iterator<char>());
    return flm::residency::mem_available_mib(text);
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
    if (ev.message != error.what()) {
        header_print("ERROR", std::string("Request failed: ") + error.what());
    }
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
    return {500, "server_error", refusal.empty() ? flm::error_model::load_failed_message(model, "") : refusal,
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

namespace {
/// \brief The current reply reports a failure its framing does not show (a 200 body, a normal final
///        event): its connection closes once the reply ends instead of carrying another request.
void close_after_reply(const std::shared_ptr<CancellationToken>& token) {
    if (const auto session = token ? token->session.lock() : nullptr) session->close_after_reply();
}

/// \brief Passes a chat turn to its protocol's sink. A failed turn may still end its stream with an
///        ordinary final event ([DONE], response.failed, an Anthropic error): its connection then
///        closes instead of carrying another request.
class failed_turn_closes final : public chat_sink {
public:
    failed_turn_closes(chat_sink& sink, const std::shared_ptr<CancellationToken>& token) : sink(sink), token(token) {}
    void on_begin(const chat_turn_begin& begin) override { sink.on_begin(begin); }
    void on_start(const chat_turn_start& start) override { sink.on_start(start); }
    void on_delta(const chat_msg_delta& delta) override { sink.on_delta(delta); }
    void on_end(const chat_turn_end& end) override {
        if (end.finish == chat_finish::FAILED) close();
        sink.on_end(end);
    }
    void on_error(const chat_error& error) override {
        close();
        sink.on_error(error);
    }
private:
    void close() { close_after_reply(token); }
    chat_sink& sink;
    std::shared_ptr<CancellationToken> token;
};
} // namespace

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
static bool validate_inline_image(std::string& url, ImageReader& reader, std::string& why, bool tool_result = false) {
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
        if (tool_result && media_type != "image/png" && media_type != "image/jpeg" &&
            media_type != "image/jpg" && media_type != "image/webp") {
            why = "tool images must use image/png, image/jpeg, image/jpg or image/webp";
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

/// @brief Check the shape of an inline video (Muse Glimmer): a base64 data URL of a video container, or a list of
///        inline images (its frames). The model decodes it; this only refuses what can never be one.
/// @note Frames are checked as images are (and, like them, left as bare base64).
static bool validate_inline_video(json& video, ImageReader& reader, std::string& why) {
    json* frames = nullptr;
    if (video.is_array()) frames = &video;
    else if (video.is_object() && video.contains("frames") && video.at("frames").is_array() && video.size() == 1)
        frames = &video.at("frames");
    if (frames) {
        if (frames->empty()) {
            why = "a video given as frames needs at least one frame";
            return false;
        }
        for (size_t i = 0; i < frames->size(); ++i) {
            auto& frame = (*frames)[i];
            if (!frame.is_string()) {
                why = "frames[" + std::to_string(i) + "] must be an inline image string";
                return false;
            }
            if (!validate_inline_image(frame.get_ref<std::string&>(), reader, why)) {
                why = "frames[" + std::to_string(i) + "]: " + why;
                return false;
            }
        }
        return true;
    }
    if (!video.is_string()) {
        why = "a video is a data:video/...;base64 URL or a list of inline images (its frames)";
        return false;
    }
    const std::string& url = video.get_ref<const std::string&>();
    if (starts_with_ci(url, "http://") || starts_with_ci(url, "https://")) {
        why = "remote video URLs are not supported; send the video inline as a base64 data URL "
              "(data:video/mp4;base64,...)";
        return false;
    }
    const size_t comma = url.find(',');
    if (!starts_with_ci(url, "data:") || comma == std::string::npos) {
        why = "send the video inline as a base64 data URL (data:video/mp4;base64,...)";
        return false;
    }
    std::string header = url.substr(5, comma - 5);
    std::transform(header.begin(), header.end(), header.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const std::string media_type = header.substr(0, header.find(';'));
    if (media_type != "video/mp4" && media_type != "video/webm" && media_type != "video/quicktime" &&
        media_type != "video/x-matroska" && media_type != "image/gif") {
        why = "video data URLs take video/mp4, video/webm, video/quicktime, video/x-matroska or image/gif";
        return false;
    }
    if (header.size() < 7 || header.compare(header.size() - 7, 7, ";base64") != 0) {
        why = "data URL must be base64-encoded (data:video/...;base64,...)";
        return false;
    }
    if (comma + 1 == url.size()) {
        why = "the video data is empty";
        return false;
    }
    return true;
}

/// @brief Check what the audio readers can decode, independent of the model's resample rate or channels.
/// @note Runs during pre-load validation, so each inline clip in the conversation history is base64-decoded
///       and probed on every turn before the model is loaded.
static bool validate_inline_audio(const std::string& data, std::string& why) {
#ifdef FLM_NO_AUDIO
    (void)data;
    why = flm::kNoAudioMessage;
    return false;
#else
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
#endif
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
        const bool accepts_image_parts = is_user || (message.contains("role") && message.at("role") == "tool");
        const bool tool_images = flm::chat::tool_image_result(message);
        auto content = message.find("content");
        if (content != message.end() && content->is_array()) {
            for (size_t c = 0; c < content->size(); ++c) {
                auto& part = (*content)[c];
                const auto type = part.find("type");
                const std::string path = message_param + ".content[" + std::to_string(c) + "]";
                if (tool_images && (type == part.end() || (*type != "image_url" && *type != "text")))
                    return invalid(path + ".type", "expected text or image in a tool image result");
                if (type == part.end()) continue;
                if (*type == "image_raw" && message.contains("role") && message["role"] == "tool")
                    return invalid(path+".image_raw", "tool images must use an inline image_url part");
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
                    if (!accepts_image_parts)
                        return invalid(image_param(path + ".image_url"), "images are only supported in user or tool messages");
                    auto image = part.find("image_url");
                    if (image == part.end() || !image->is_object())
                        return invalid(image_param(path + ".image_url"), "'image_url' must be an object");
                    auto url = image->find("url");
                    if (url == image->end() || !url->is_string())
                        return invalid(image_param(path + ".image_url.url"), "'image_url.url' is missing or not a string");
                    if (!validate_inline_image(url->get_ref<std::string&>(), image_reader, why, tool_images))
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
                } else if (*type == "video_url") {
                    if (!is_user)
                        return invalid(path + ".video_url", "videos are only supported in user messages");
                    auto video = part.find("video_url");
                    if (video == part.end() || !video->is_object())
                        return invalid(path + ".video_url", "'video_url' must be an object");
                    auto url = video->find("url");
                    auto frames = video->find("frames");
                    if ((url == video->end()) == (frames == video->end()))
                        return invalid(path + ".video_url", "'video_url' takes exactly one of 'url' or 'frames'");
                    if (url != video->end()) {
                        if (!url->is_string())
                            return invalid(path + ".video_url.url", "'video_url.url' must be a string");
                        if (!validate_inline_video(*url, image_reader, why))
                            return invalid(path + ".video_url.url", why);
                    } else {
                        if (!frames->is_array())
                            return invalid(path + ".video_url.frames", "'video_url.frames' must be an array of inline images");
                        if (!validate_inline_video(*frames, image_reader, why))
                            return invalid(path + ".video_url.frames", why);
                    }
                }
            }
        }
        if (auto values = message.find("videos"); values != message.end()) {
            // An explicit empty array or null is not media, as for images and audios below.
            if (values->is_null() || (values->is_array() && values->empty())) {
                message.erase(values);
            } else {
                const std::string path = message_param + ".videos";
                if (!values->is_array()) return invalid(path, "must be an array of inline videos");
                if (!is_user) return invalid(path, "videos are only supported in user messages");
                for (size_t i = 0; i < values->size(); ++i) {
                    std::string why;
                    if (!validate_inline_video((*values)[i], image_reader, why))
                        return invalid(path + "[" + std::to_string(i) + "]", why);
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

static flm::chat::ToolImageLayout tool_image_layout(const nlohmann::json& info, const flm::backend::BackendSelection& selected) {
    return flm::chat::model_tool_image_layout(info, selected.backend, selected.provider);
}

static std::optional<chat_error> tool_image_error(const flm::chat::ToolImageRequest& req,
                                                  flm::chat::ToolImageLayout layout) {
    if (req.layout() <= layout) return std::nullopt;
    if (layout == flm::chat::ToolImageLayout::none)
        return chat_error{400, "invalid_request_error", "this model/backend does not support tool images", req.image, std::nullopt};
    return chat_error{400, "invalid_request_error", "this model requires all tool result text before its images", req.trailing_text, std::nullopt};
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
        nlohmann::ordered_json::array_t merged_videos;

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
                else if (*type == "video_url") {
                    // a data URL, or {"frames": [images]}; only models with video input read them (see
                    // prepare_chat_messages_for_model)
                    const auto& video = contentItem.at("video_url");
                    if (video.contains("url")) merged_videos.push_back(video.at("url"));
                    else merged_videos.push_back({ {"frames", video.at("frames")} });
                }
            }
        }

        //new_message["role"] = message["role"];
        if (message["role"] == "tool" && !merged_images.empty()) {
            // Cache the ordered skeleton alongside the pixels, without duplicating base64 or hashing adapter paths.
            json ordered = json::array();
            for (const auto& part : message["content"]) {
                if (part.at("type") == "image_url") ordered.push_back({{"type", "image"}});
                else ordered.push_back({{"type", "text"}, {"text", part.at("text")}});
            }
            new_message["content"] = std::move(ordered);
        } else new_message["content"] = merged_text;
        if (!merged_images.empty()) {
            new_message["images"] = merged_images;
        }
        if (!merged_audio.empty()) {
            new_message["audios"] = merged_audio;
        }
        if (!merged_videos.empty()) {
            new_message["videos"] = merged_videos;
        }
        

        template_message.push_back(new_message);
    }

    return template_message;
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
    if (last.contains("images") || last.contains("audios") || last.contains("videos")) {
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
    this->eviction_policy_.hot_context_protect_tokens =
        args.hot_context_protect_tokens > 0 ? static_cast<std::size_t>(args.hot_context_protect_tokens) : 0;
    this->eviction_policy_.hot_context_idle_ttl_s =
        args.hot_context_idle_ttl > 0 ? static_cast<std::uint64_t>(args.hot_context_idle_ttl) : 0;
    // A save can miss the newest tokens and evict_chat drops the model even when it fails (WP-78), so a cache
    // that could be saved does not let an auto request unload a protected model.
    this->auto_eviction_policy_ = {
        args.auto_hot_context_protect_tokens > 0 ? static_cast<std::size_t>(args.auto_hot_context_protect_tokens) : 0,
        args.auto_hot_context_idle_ttl > 0 ? static_cast<std::uint64_t>(args.auto_hot_context_idle_ttl) : 0,
        /*allow_spill=*/false};
    residency_settings_ = flm::residency::requested_settings(args);
    this->prefix_cache_mb = args.prefix_cache_mb;
    this->prefix_slots = args.prefix_slots;
    this->prefix_min_gain = args.prefix_min_gain;
    this->prefix_min_boundary = args.prefix_min_boundary;
    if (!args.kv_spill_dir.empty()) {
        std::string error;
        const double gb = args.kv_spill_max_gb > 0 ? args.kv_spill_max_gb : 0.0;
        if (kv_spill_.open(args.kv_spill_dir, static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0), error)) {
            header_print("FLM", "KV spill: an unloaded model's prompt snapshots wait in " << args.kv_spill_dir << " (up to " << gb << " GB)"
                         << (kv_spill_.orphans_removed() ? ", removed " + std::to_string(kv_spill_.orphans_removed()) + " folders of exited servers" : std::string()));
        } else {
            header_print("WARNING", "--kv-spill-dir: " << error << "; prompt snapshots are not kept across model switches");
        }
    }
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
    const bool rerank_only = supported_models.is_model_supported(default_model_tag) &&
        flm::catalog::is_rerank_model(supported_models.get_model_info(default_model_tag).second);
    reranking_enabled = rerank_only;
    if (rerank_only) ensure_rerank_model_loaded(default_model_tag);
    const bool tts_only = supported_models.is_model_supported(default_model_tag) &&
        flm::is_tts_family(supported_models.get_model_info(default_model_tag).second
                               .value("details", json::object()).value("family", std::string()));
    if (tts_only || !args.tts_tag.empty()) {
        try {
            ensure_tts_model_loaded(tts_only ? default_model_tag : args.tts_tag);
        } catch (const std::exception& e) {
            header_print("ERROR", "Failed to load the text-to-speech model: " << e.what());
            exit(EXIT_FAILURE);
        }
    }
    // Initialize chat bot with default model
#ifndef FLM_NO_AUDIO
    if (this->asr) {
        asr_tag_ = args.asr_tag;
        ensure_asr_model_loaded(args.asr_tag);
    }
#else
    if (this->asr) {
        header_print("Error", flm::kNoAudioMessage);
    }
#endif
    if (args.embed && !embedding_only) {
        ensure_embed_model_loaded(args.embed_tag);
    }

    if (!args.decision.empty()) {
        ensure_decision_model_loaded(args.decision);
    }

    auto_model_enabled = args.auto_model;
    auto_model_allowlist = validate_auto_model_config(supported_models, args, this->ctx_length);
    if (auto_model_enabled) {
        if (!this->decision_engine) {
            header_print("INFO", "--auto-model active in fast rules-only mode (optional classifier: --decision <d3 tag>).");
        }
        std::vector<flm::route::Candidate> startup_cands;
        flm::route::DeviceState startup_dev;
        std::vector<std::string> startup_excluded;
        collect_route_snapshot("", startup_cands, startup_dev, nullptr, &startup_excluded);
        std::string excl_suffix;
        if (!startup_excluded.empty()) {
            std::sort(startup_excluded.begin(), startup_excluded.end());
            excl_suffix = "; excluded specialized/single-turn: ";
            for (std::size_t i = 0; i < startup_excluded.size(); ++i) {
                if (i > 0) excl_suffix += ", ";
                excl_suffix += startup_excluded[i];
            }
        }
        if (startup_cands.empty()) {
            header_print("WARNING", "Auto pool: 0 eligible chat models" << excl_suffix
                         << ". Install a chat model with 'flm pull' (see 'flm list --filter installed').");
        } else {
            std::ostringstream pool_os;
            for (std::size_t i = 0; i < startup_cands.size(); ++i) {
                const auto& c = startup_cands[i];
                if (i > 0) pool_os << ", ";
                pool_os << c.tag << " [" << (c.device.empty() ? c.backend : c.device);
                if (c.context_length > 0) pool_os << ", ctx=" << c.context_length;
                if (c.vision) pool_os << ", vision";
                if (c.tools) pool_os << ", tools";
                if (c.audio) pool_os << ", audio";
                if (c.thinking) pool_os << ", thinking";
                pool_os << "]";
            }
            header_print("INFO", "Auto pool: " << startup_cands.size()
                         << (startup_cands.size() == 1 ? " model ready (" : " models ready (")
                         << pool_os.str() << ")" << excl_suffix);
        }
    }

    if (default_model_tag != "model-faker" && !embedding_only && !rerank_only && !tts_only) {
        if (!supported_models.is_model_supported(default_model_tag)) {
            header_print("Warning", "Default model tag '" << default_model_tag << "' is not supported. Falling back to 'llama3.2:1b'.");
            this->default_model_tag = "llama3.2:1b";
        }
        if (!args.second_model_tag.empty()) {
            load_both_models(default_model_tag, args.second_model_tag);
        } else if (!ensure_model_loaded(default_model_tag)) {
            header_print("Error", "Failed to load default model: " + default_model_tag);
        }
    }
}

void RestHandler::load_both_models(const std::string& default_tag, const std::string& second_tag) {
    // The GPU model first, in either argument order: only the second load is checked against the free
    // memory, and the NPU model's peak is the smaller one.
    const auto device_of = [&](const std::string& tag) {
        const auto info = supported_models.get_model_info(tag).second;
        return flm::backend::device_for_backend(flm::backend::resolve_model_backend(info, backend).backend);
    };
    const bool default_on_gpu = device_of(default_tag) == "gpu";
    for (const auto& tag : {default_on_gpu ? default_tag : second_tag, default_on_gpu ? second_tag : default_tag}) {
        std::string refusal;
        if (!ensure_model_loaded(tag, "", &refusal, true, nullptr, true, /*keep_peer=*/true))
            throw std::runtime_error("cannot serve " + default_tag + " and " + second_tag + " together: " + refusal);
    }
    std::string ready;
    for (const auto& chat : chat_models) {
        // An engine that came up on another backend than its catalog entry names gets no device of its own.
        if (!chat || !chat->calibrated || chat->parallel_target == Target::exclusive)
            throw std::runtime_error("cannot serve " + default_tag + " and " + second_tag + " together: " +
                                     (chat ? chat->tag + " runs on '" + chat->engine->backend_id() + "'" : "both use one device"));
        ready += (ready.empty() ? "" : ", ") + chat->tag + " on the " + (chat->parallel_target == Target::npu ? "NPU" : "GPU") +
                 " (" + chat->selection.backend + ")";
    }
    last_chat = default_on_gpu ? 1 : 0; // requests that name no model start with the first one given
    header_print("FLM", "Both models are loaded and serve requests in parallel: " << ready);
}

///@brief RestHandler destructor
///@return the rest handler
RestHandler::~RestHandler() {
    for (auto& slot : chat_models) {
        if (slot) slot->batch.reset();
    }
    kv_spill_.close(); // spill files live only as long as the server
}

///@brief Ensure the model is loaded
///@param model_tag the model tag
std::string RestHandler::current_chat_tag() const {
    return chat_models[last_chat] ? chat_models[last_chat]->tag : "model-faker";
}

void RestHandler::refresh_residency_stats(ChatModel& chat, bool touch_activity,
                                          bool skip_engine_read) {
    if (!skip_engine_read && chat.engine) {
        chat.hot_context_tokens.store(chat.engine->hot_context_tokens(), std::memory_order_release);
        const std::size_t spill_required = chat.engine->spill_required_tokens();
        const std::size_t spill_slack = chat.engine->spill_tail_tolerance_tokens();
        const std::size_t spillable = kv_spill_.enabled() && chat.engine->can_spill_prefix_cache()
            ? chat.engine->spillable_context_tokens(kv_spill_.max_bytes())
            : 0;
        const bool spill_ready =
            kv_spill_.enabled() && chat.engine->can_spill_prefix_cache() &&
            (eviction_policy_.hot_context_protect_tokens == 0 ||
             (spillable >= eviction_policy_.hot_context_protect_tokens &&
              spillable >= (spill_required > spill_slack ? spill_required - spill_slack : 0)));
        chat.can_spill.store(spill_ready, std::memory_order_release);
    }
    if (touch_activity) {
        chat.last_used_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                std::memory_order_release);
    }
}

flm::residency::SlotSnapshot RestHandler::make_slot_snapshot(
    const ChatModel* chat, std::chrono::steady_clock::time_point now) const {
    flm::residency::SlotSnapshot snap{};
    if (!chat) return snap;
    std::uint64_t idle_s = 0;
    const auto last_ns = chat->last_used_ns.load(std::memory_order_acquire);
    const auto now_ns = now.time_since_epoch().count();
    if (last_ns > 0 && now_ns > last_ns) {
        idle_s = static_cast<std::uint64_t>((now_ns - last_ns) / 1000000000LL);
    }
    snap.occupied = true;
    snap.resident = flm::residency::ResidentState{
        chat->tag,
        chat->hot_context_tokens.load(std::memory_order_acquire),
        idle_s,
        chat->can_spill.load(std::memory_order_acquire),
    };
    snap.calibrated = chat->calibrated;
    snap.residency_group = chat->residency_group;
    snap.peak_mib = chat->peak_mib;
    return snap;
}

std::uint64_t RestHandler::calibrated_peak_mib(const json& info, const std::string& family,
                                               const flm::backend::BackendSelection& sel,
                                               std::string_view device_class,
                                               long long effective_ctx) const {
    const auto provider = flm::frontend::FrontendRegistry::instance().generation_provider(
        family, info.value("frontend_provider", std::string()));
    return flm::residency::calibrated_peak_mib(
        info, sel, provider, residency_settings_, device_class, effective_ctx);
}

flm::residency::EvictionDecision RestHandler::check_slot_eviction(
    const ChatModel& chat, std::chrono::steady_clock::time_point now,
    const flm::residency::EvictionPolicy& policy) const {
    return flm::residency::evaluate_eviction(make_slot_snapshot(&chat, now).resident, policy);
}

bool RestHandler::chat_is_loaded(const json& body, bool backend_field) {
    const auto tag = supported_models.rectify_model_tag(body.at("model").get<std::string>());
    const auto request_backend = backend_field ? value_or(body, "backend", std::string()) : std::string();
    const auto selection = flm::backend::resolve_model_backend(
        supported_models.get_model_info(tag).second, request_backend.empty() ? backend : request_backend);
    std::lock_guard lock(model_info_mutex);
    return std::any_of(chat_models.begin(), chat_models.end(), [&](const auto& chat) {
        return chat && chat->tag == tag && chat->selection.backend == selection.backend &&
               chat->selection.provider == selection.provider;
    });
}

std::string RestHandler::format_eviction_refusal(
    std::string_view resident_tag, std::size_t resident_tokens,
    std::string_view requested_tag,
    const flm::residency::EvictionDecision& decision,
    const flm::residency::EvictionPolicy& policy) {
    std::ostringstream os;
    os << "Cannot unload '" << resident_tag << "'";
    if (!requested_tag.empty()) os << " to load '" << requested_tag << "'";
    os << ": resident holds " << resident_tokens
       << " cached tokens (>= " << policy.hot_context_protect_tokens
       << " protection threshold)" << (policy.allow_spill ? " with no active KV spill recovery" : "")
       << "; protected for " << decision.retry_after_s << "s more (idle TTL "
       << policy.hot_context_idle_ttl_s << "s, or disable with --hot-context-protect-tokens 0).";
    return os.str();
}

void RestHandler::evict_chat(std::size_t index) {
    std::unique_ptr<ChatModel> removed;
    {
        std::lock_guard lock(model_info_mutex);
        removed = std::move(chat_models[index]);
        if (index == last_chat && chat_models[1 - index]) last_chat = 1 - index;
    }
    // Release accelerator resources outside the inventory lock.
    if (removed && removed->engine && !removed->spill_identity.empty() && kv_spill_.enabled()) {
        // --kv-spill-dir: keep the prompt snapshots on disk until the model is loaded again
        const auto start = std::chrono::steady_clock::now();
        const auto file = kv_spill_.file_for(removed->spill_identity);
        const auto spilled = removed->engine->prefix_spill(file, removed->spill_identity, kv_spill_.max_bytes());
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
        if (spilled.slots > 0) {
            const int pruned = kv_spill_.prune(file);
            header_print("FLM", "KV spill: wrote " << spilled.slots << " prompt snapshots of " << removed->tag << " (" << (spilled.bytes >> 20) << " MiB"
                         << (spilled.skipped ? ", " + std::to_string(spilled.skipped) + " over --kv-spill-max-gb left out" : std::string()) << ") in "
                         << ms << " ms" << (pruned ? ", deleted " + std::to_string(pruned) + " older spill files" : std::string()));
        } else if (!spilled.error.empty()) {
            header_print("WARNING", "KV spill: prompt snapshots of " << removed->tag << " not kept: " << spilled.error);
        }
    }
}

RestHandler::ChatModel* RestHandler::ensure_model_loaded(const std::string& model_tag,
                                      const std::string& request_backend, std::string* refusal,
                                      bool allow_pull, int* refusal_status, bool promote_default,
                                      bool keep_peer) {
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
        auto plan_traits = flm::backend::BackendRegistry::instance().traits(
            plan.family, plan.selection.backend, plan.selection.provider);
        std::string_view plan_device_class =
            flm::backend::device_class_for_backend(plan_traits, plan.selection.backend);
        auto slot = [&] { return flm::residency::slot_for(max_loaded_models, plan_device_class); };
        auto hit = [&]() -> ChatModel* {
            auto index = slot();
            auto* existing = chat_models[index].get();
            if (!existing || existing->tag != plan.tag || existing->selection.backend != plan.selection.backend ||
                existing->selection.provider != plan.selection.provider) return nullptr;
            if (promote_default) {
                std::lock_guard lock(model_info_mutex); // /health and prompt diagnostics read it concurrently
                last_chat = index;
            }
            return existing;
        };
        if (auto* existing = hit()) return existing;

        // Auto-routed requests never download models: recheck local Ready status BEFORE
        // preparing a device, evicting any warm peer, or setting model_loading_.
        if (!allow_pull) {
            ModelDownloader::ModelStatus ready_status = ModelDownloader::ModelStatus::Missing;
            try {
                ready_status = downloader.is_model_downloaded(plan.tag, /*sub_process_mode=*/true, /*fast_check=*/true);
            } catch (const std::exception&) {
                ready_status = ModelDownloader::ModelStatus::Missing;
            }
            if (ready_status != ModelDownloader::ModelStatus::Ready) {
                if (refusal) {
                    *refusal = "Selected model '" + plan.tag +
                               "' is not installed locally; automatic routing never downloads models.";
                }
                if (refusal_status) *refusal_status = 404;
                return nullptr;
            }
        }

        struct LoadGuard {
            std::atomic<bool>& flag;
            explicit LoadGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_release); }
            ~LoadGuard() { flag.store(false, std::memory_order_release); }
        } loading_guard(model_loading_);

        auto* device = plan.prepare_device(npu_device_inst, power_mode);
        bool pulled = false; // new weights: snapshots of the old ones are of no use
        switch (downloader.is_model_downloaded(plan.tag, false, /*fast_check=*/true)) {
            case ModelDownloader::ModelStatus::Ready:
                break;
            case ModelDownloader::ModelStatus::Outdated:
            case ModelDownloader::ModelStatus::Missing:
                if (!allow_pull) {
                    if (refusal) {
                        *refusal = "Selected model '" + plan.tag +
                                   "' is not installed locally; automatic routing never downloads models.";
                    }
                    if (refusal_status) *refusal_status = 404;
                    return nullptr;
                }
                if (!downloader.pull_model(plan.tag, modelscope)) throw std::runtime_error("failed to download " + plan.tag);
                pulled = true;
                // The pull can select a different catalog source. Preflight its actual entry.
                plan = resolve_model_load(plan.tag, supported_models, requested_backend);
                plan_traits = flm::backend::BackendRegistry::instance().traits(
                    plan.family, plan.selection.backend, plan.selection.provider);
                plan_device_class = flm::backend::device_class_for_backend(plan_traits, plan.selection.backend);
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
        const long long effective_ctx = flm::context_length_for(plan.info, ctx_length);
        const std::uint32_t model_cfg_limit = flm::read_model_max_context_length(std::filesystem::path(path));
        const std::uint32_t effective_limit = flm::backend::effective_context_limit(plan_traits, model_cfg_limit);
        auto reject_load = [&](std::string msg) -> ChatModel* {
            header_print("ERROR", msg);
            if (refusal) *refusal = std::move(msg);
            if (refusal_status) *refusal_status = 400;
            return nullptr;
        };
        if (effective_ctx < 1 || (effective_limit > 0 && effective_ctx > static_cast<long long>(effective_limit))) {
            return reject_load(
                "Requested context length " + std::to_string(effective_ctx) +
                " for '" + plan.tag + "' (backend '" + plan.selection.backend +
                "') exceeds maximum supported context length " + std::to_string(effective_limit) + ".");
        }
        const std::uint64_t peak = calibrated_peak_mib(plan.info, plan.family, plan.selection, plan_device_class, effective_ctx);
        const std::string incoming_group = plan.info.value("residency_group", std::string());
        // Non-destructive pre-eviction guard: check BOTH target slot and peer (including post-target headroom)
        // via the shared planner before evicting anything, so a blocked peer never leaves target unloaded.
        const auto guard_now = std::chrono::steady_clock::now();
        const auto target_snap = make_slot_snapshot(chat_models[index].get(), guard_now);
        const auto peer_snap = make_slot_snapshot(chat_models[peer].get(), guard_now);
        const std::uint64_t precheck_avail = peer_snap.occupied ? available_host_mib() : 0;
        // Only auto-routed requests forbid a download; they may also unload less.
        const auto& policy = allow_pull ? eviction_policy_ : auto_eviction_policy_;
        const auto precheck = flm::residency::plan_load_eviction(
            target_snap, peer_snap, incoming_group, peak, precheck_avail, policy);
        if (precheck.blocked) {
            if (keep_peer && precheck.blocked_by_peer) {
                const bool peer_ok = peer_snap.calibrated &&
                    flm::residency::peers_compatible(incoming_group, peer_snap.residency_group);
                constexpr auto kMaxAvail = (std::numeric_limits<std::uint64_t>::max)();
                const std::uint64_t effective_avail = (target_snap.occupied && precheck_avail > 0)
                    ? (precheck_avail > kMaxAvail - target_snap.peak_mib ? kMaxAvail : precheck_avail + target_snap.peak_mib)
                    : precheck_avail;
                if (const auto* reason = flm::residency::fallback_reason(effective_avail, peak, peer_ok)) {
                    throw std::runtime_error("no room next to " + std::string(peer_snap.resident.tag) + ": " + reason);
                }
            }
            const auto& blocked_slot = precheck.blocked_by_peer ? peer_snap : target_snap;
            return reject_load(format_eviction_refusal(
                blocked_slot.resident.tag, blocked_slot.resident.hot_context_tokens,
                plan.tag, precheck.decision, policy));
        }
        // Parse catalog fields before any eviction. Publish nothing until the engine is ready.
        auto record = std::make_unique<ChatModel>();
        record->tag = plan.tag;
        record->selection = plan.selection;
        record->prefill_chunk = chunk;
        record->positional_tool_results = plan.info.value("positional_tool_results", false);
        record->active_tool_reasoning = plan.info.value("active_tool_reasoning", false);
        record->ps_entry = {{"name", plan.tag}, {"model", plan.tag}, {"size", plan.info["size"]}, {"details", plan.info.at("details")}};
        if (kv_spill_.enabled()) {
            std::ostringstream identity;
            identity << plan.tag << ", " << plan.selection.backend << "/" << plan.selection.provider << ", frontend " << provider << ", ctx " << effective_ctx
                     << ", " << path << ", FLM " << __FLM_VERSION__;
            record->spill_identity = identity.str();
        }

        // Cold loads have exclusive admission. Release the target first, then sample:
        // replacing a model must not require enough memory for three engines.
        evict_chat(index);
        if (chat_models[peer]) {
            const auto available = available_host_mib();
            const bool peer_ok = chat_models[peer]->calibrated &&
                                 flm::residency::peers_compatible(incoming_group, chat_models[peer]->residency_group);
            if (const auto* reason = flm::residency::fallback_reason(available, peak, peer_ok)) {
                if (keep_peer) throw std::runtime_error("no room next to " + chat_models[peer]->tag + ": " + reason);
                const auto live_peer = make_slot_snapshot(chat_models[peer].get(), std::chrono::steady_clock::now());
                const auto peer_decision = flm::residency::evaluate_eviction(live_peer.resident, policy);
                if (peer_decision.action == flm::residency::EvictionAction::Block) {
                    return reject_load(format_eviction_refusal(
                        live_peer.resident.tag, live_peer.resident.hot_context_tokens,
                        plan.tag, peer_decision, policy));
                }
                header_print("INFO", "Unloading idle " << chat_models[peer]->tag << ": " << reason);
                evict_chat(peer);
            }
        }
        auto load = [&] {
            auto engine = registry.create(plan.family, device, provider);
            engine->set_server_mode(true);
            engine->configure_parameter("img_pre_resize", img_pre_resize);
            engine->set_prefix_limits(prefix_cache_mb, prefix_slots, prefix_min_gain, prefix_min_boundary);
            const auto start = std::chrono::steady_clock::now();
            engine->load_model(path, plan.info, ctx_length, preemption, plan.selection.backend);
            report_load_time(start);
            return engine;
        };
        const bool peer_evictable = chat_models[peer] && !keep_peer &&
            check_slot_eviction(*chat_models[peer], std::chrono::steady_clock::now(), policy).action != flm::residency::EvictionAction::Block;
        try {
            // the peer is asked for again per try: a retry after a sidecar gave up its contexts may find it gone
            record->engine = flm::residency::load_with_context_retry([&] {
                return flm::residency::load_with_peer_retry(load, peer_evictable && chat_models[peer], [&] {
                    header_print("INFO", "Unloading idle " << chat_models[peer]->tag << ": allocation failed; retrying once");
                    evict_chat(peer);
                });
            }, [&] { return release_idle_sidecar(Sidecar::none); });
        } catch (const std::bad_alloc&) {
            if (chat_models[peer] && !keep_peer && !peer_evictable) {
                const auto live_peer = make_slot_snapshot(chat_models[peer].get(), std::chrono::steady_clock::now());
                const auto peer_decision = flm::residency::evaluate_eviction(live_peer.resident, policy);
                return reject_load(
                    "Allocation failed while loading '" + plan.tag + "' and peer '" + chat_models[peer]->tag +
                    "' is protected from eviction: " +
                    format_eviction_refusal(live_peer.resident.tag, live_peer.resident.hot_context_tokens,
                                            plan.tag, peer_decision, policy));
            }
            throw;
        }
        record->engine->save_request_settings();
        if (!record->spill_identity.empty()) {
            // --kv-spill-dir: the prompt snapshots the model had when it was unloaded
            const auto start = std::chrono::steady_clock::now();
            const auto file = kv_spill_.file_for(record->spill_identity);
            if (pulled) {
                std::error_code ec;
                std::filesystem::remove(std::filesystem::path(std::u8string(file.begin(), file.end())), ec);
            }
            const auto restored = record->engine->prefix_restore(file, record->spill_identity);
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
            if (restored.slots > 0 || restored.skipped > 0) {
                header_print("FLM", "KV spill: read back " << restored.slots << " prompt snapshots of " << plan.tag << " (" << (restored.bytes >> 20) << " MiB"
                             << (restored.skipped ? ", " + std::to_string(restored.skipped) + " skipped" : std::string()) << ") in " << ms << " ms");
            }
            if (!restored.error.empty()) header_print("WARNING", "KV spill: prompt snapshots of " << plan.tag << " not read back: " << restored.error);
        }
        const auto id = record->engine->backend_id();
        record->calibrated = peak && id == plan.selection.backend;
        record->residency_group = incoming_group;
        record->peak_mib = peak;
        record->positional_tool_results = record->positional_tool_results && id == flm::backend::kOgaHipepBackendId;
        record->active_tool_reasoning = record->active_tool_reasoning && id == flm::backend::kOgaHipepBackendId && dynamic_cast<Qwen3_5VL*>(record->engine.get());
        auto& details = record->ps_entry["details"];
        if (!id.empty()) details["backend"] = id;
        auto& backend_registry = flm::backend::BackendRegistry::instance();
        const auto d = (id == plan.selection.backend)
            ? flm::backend::device_class_for_backend(plan_traits, id)
            : (backend_registry.has_provider(plan.family, id, plan.selection.provider)
                   ? flm::backend::device_class_for_backend(
                         backend_registry.traits(plan.family, id, plan.selection.provider), id)
                   : flm::backend::device_for_backend(id));
        record->device_class = d.empty() ? std::string(plan_device_class) : std::string(d);
        if (!d.empty()) {
            details["device"] = d;
            if (id == plan.selection.backend) {
                if (d == "npu") record->parallel_target = Target::npu;
                if (d == "gpu") record->parallel_target = Target::gpu;
            }
        }
        // A private renderer and tokenizer let /tokenize, /detokenize, /apply-template,
        // and per-candidate context-fit checks inspect this slot's prompts without touching
        // its live engine. It lives and dies with the slot.
        // Build it only when public diagnostics (Qwen3) or --auto-model need it so default
        // NPU loads do not parse and retain a second tokenizer.json.
        const bool public_diagnostics = dynamic_cast<Qwen3*>(record->engine.get()) != nullptr;
        if (public_diagnostics || auto_model_enabled) {
            try {
                if (auto renderer = record->engine->make_prompt_renderer()) {
                    auto view = std::make_shared<DiagnosticFrontend>();
                    view->default_think = renderer->thinking_enabled();
                    view->public_diagnostics = public_diagnostics;
                    view->positional_tool_results = record->positional_tool_results;
                    view->active_tool_reasoning = record->active_tool_reasoning;
                    view->backend_id = id;
                    view->max_length = static_cast<long long>(record->engine->get_max_length());
                    view->decode_cap = static_cast<long long>(record->engine->get_decode_cap());
                    view->has_backend_decode_cap = (view->decode_cap < view->max_length) || (id == flm::backend::kOgaHipepBackendId) || (id == flm::backend::kCoreBackendId);
                    view->renderer = std::move(renderer);
                    view->tokenizer = std::make_unique<Tokenizer>(path);
                    record->diagnostic = std::move(view);
                }
            } catch (const std::exception&) {
                header_print("WARNING", "Prompt diagnostics unavailable for this model");
            }
        }
        refresh_residency_stats(*record, /*touch_activity=*/true);
        std::lock_guard lock(model_info_mutex);
        last_chat = index;
        chat_models[index] = std::move(record);
        return chat_models[index].get();
    } catch (const flm::backend::NpuUnavailable& e) {
        if (refusal) *refusal = flm::backend::kNoNpuDevice;
        header_print("ERROR", "Failed to load model: " + std::string(e.what()));
    } catch (const std::exception& e) {
        // The reason reaches the client too: embedders often do not show this console.
        const std::string reason = flm::residency::explain_load_failure(e.what());
        if (refusal) *refusal = flm::error_model::load_failed_message(model_tag, reason);
        header_print("ERROR", "Failed to load model: " + reason);
    }
    return nullptr;
}

bool RestHandler::release_idle_sidecar(Sidecar loading) {
    static constexpr const char* why = ": the NPU is out of hardware contexts; it loads again at its next request";
    static constexpr const char* lends = " lends its NPU hardware contexts to another model; its weights stay loaded";
    if (loading != Sidecar::embedding) {
        std::lock_guard lock(embedding_mutex);
        const std::string tag = current_embedding_tag;
        bool unloaded = false;
        const auto action = flm::residency::yield_sidecar(
            static_cast<bool>(auto_embedding_engine), embedding_parked_, unloaded,
            [&] { return auto_embedding_engine->release_npu_contexts(); },
            [&] {
                auto_embedding_engine.reset();
                current_embedding_tag.clear();
            });
        if (action == flm::residency::SidecarAction::Lent) {
            header_print("INFO", "Idle " << tag << lends);
            return true;
        }
        if (action == flm::residency::SidecarAction::Unloaded) {
            header_print("INFO", "Unloading idle " << tag << why);
            return true;
        }
    }
#ifndef FLM_NO_AUDIO
    // r2t2 (asr_sidecar_engine) is a chat-kind engine with a peer slot of its own: it stays.
    if (loading != Sidecar::asr) {
        const auto action = flm::residency::yield_sidecar(
            static_cast<bool>(whisper_engine || cohere_asr_engine || parakeet_asr_engine), asr_parked_, asr_released_,
            [&] { return whisper_engine && whisper_engine->release_npu_contexts(); },
            [&] {
                whisper_engine.reset();
                cohere_asr_engine.reset();
                parakeet_asr_engine.reset();
            });
        if (action == flm::residency::SidecarAction::Lent) {
            header_print("INFO", "Idle " << asr_tag_ << lends);
            return true;
        }
        if (action == flm::residency::SidecarAction::Unloaded) {
            header_print("INFO", "Unloading idle " << asr_tag_ << why);
            return true;
        }
    }
#endif
    return false;
}

// Validate selection before loading can release the current engine. A known
// embedding tag is a wrong-kind request (400), not an unknown model (404).
std::optional<json> RestHandler::generation_model_error(const std::string& model_tag, bool supports_auto_hint) {
    if (model_tag == "model-faker") return std::nullopt;
    if (supports_auto_hint && !auto_model_enabled && model_tag == "auto") {
        return json{{"error", {{"message", "The model 'auto' does not exist. Start the server with `flm serve auto` or `flm serve --auto-model` to enable automatic routing."},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 404}}}};
    }
    const auto tag = supported_models.rectify_model_tag(model_tag);
#ifdef FLM_NO_AUDIO
    if (supported_models.is_audio_model_left_out(tag)) {
        return json{{"error", {{"message", "Model '" + tag + "' is a speech-to-text model: " + flm::kNoAudioMessage},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
#endif
    if (!supported_models.is_model_supported(tag)) return UnknownModelResponse(model_tag);
    if (is_embedding_model(supported_models.get_model_info(tag).second)) {
        return json{{"error", {{"message", "Model '" + tag + "' is an embedding model, not a generation model."},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
    if (flm::catalog::is_rerank_model(supported_models.get_model_info(tag).second)) {
        return json{{"error", {{"message", "Model '" + tag + "' is a reranking model, not a generation model; use POST /v1/rerank."},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
    if (flm::is_tts_family(supported_models.get_model_info(tag).second.value("details", json::object()).value("family", std::string()))) {
        return json{{"error", {{"message", "Model '" + tag + "' is a text-to-speech model, not a generation model; use POST /v1/audio/speech."},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
    return std::nullopt;
}

// Q3: Reject known non-chat models (!caps.completion) at the Chat Completions and named /v1/route boundary
// before loading, eviction, or SSE, while leaving shared r2t2 transcription loading intact.
std::optional<json> RestHandler::chat_model_error(const std::string& model_tag, bool supports_auto_hint) {
    if (model_tag == "model-faker") return std::nullopt;
    if (auto err = generation_model_error(model_tag, supports_auto_hint)) return err;
    const auto tag = supported_models.rectify_model_tag(model_tag);
    const auto info = supported_models.get_model_info(tag).second;
    const auto caps = model_list::capabilities_of(info, ctx_length);
    if (!caps.completion) {
        const std::string family = info.contains("details") && info["details"].is_object()
            ? info["details"].value("family", std::string()) : std::string();
        if (flm::route::allows_direct_chat_model(caps.completion, family)) return std::nullopt;
        std::string message;
        if (family == "d3" || family == "d1") {
            message = "Model '" + tag + "' is a decision model, not a chat model; use POST /v1/systemone.";
        } else if (flm::is_whisper_family(family) || flm::is_engine_asr_family(family)) {
            message = "Model '" + tag + "' is a transcription model, not a chat model; use POST /v1/audio/transcriptions.";
        } else {
            message = "Model '" + tag + "' does not support chat completions.";
        }
        return json{{"error", {{"message", std::move(message)},
                               {"type", "invalid_request_error"},
                               {"param", "model"}, {"code", 400}}}};
    }
    return std::nullopt;
}

std::vector<std::string> RestHandler::validate_auto_model_config(const model_list& models,
                                                                 const program_args_t& args,
                                                                 int effective_ctx_length) {
    if (!args.auto_model) return {};
    bool auto_collides = models.all_tags.count("auto") != 0 ||
                         models.all_tags.count(models.rectify_model_tag("auto")) != 0;
    if (!auto_collides) {
        for (const auto& t : models.all_tags) {
            if (t.rfind("auto:", 0) == 0) {
                auto_collides = true;
                break;
            }
        }
    }
    if (auto_collides) {
        throw std::invalid_argument(
            "Cannot enable --auto-model: the model catalog already contains a model or family named 'auto'");
    }
    if (args.auto_models.empty()) return {};

    std::vector<std::string> raw_tags;
    std::string list_error;
    if (!flm::route::parse_auto_models_list(args.auto_models, raw_tags, list_error)) {
        throw std::invalid_argument(list_error);
    }

    std::vector<std::string> canonical_tags;
    std::unordered_set<std::string> seen;
    for (const auto& raw : raw_tags) {
        const std::string tag = models.rectify_model_tag(raw);
        if (models.all_tags.count(tag) == 0) {
            throw std::invalid_argument("--auto-models contains unknown model '" + raw + "'");
        }
        const auto [canon, info] = models.get_model_info(tag);
        if (!model_list::capabilities_of(info, effective_ctx_length).completion) {
            throw std::invalid_argument("--auto-models entry '" + canon + "' is not a chat completion model");
        }
        if (seen.insert(canon).second) {
            canonical_tags.push_back(canon);
        }
    }
    return canonical_tags;
}

std::vector<std::string> validate_auto_model_config(const model_list& models, const program_args_t& args,
                                                    int effective_ctx_length) {
    return RestHandler::validate_auto_model_config(models, args, effective_ctx_length);
}

///@brief Ensure the asr model is loaded
///@param model_tag the model tag
///@param exit_on_failure end the server when the model does not load (start-up); false: throw (a request)
void RestHandler::ensure_asr_model_loaded(const std::string& model_tag, bool exit_on_failure) {
#ifndef FLM_NO_AUDIO
    std::string ensure_tag = model_tag;
    // A request gets the reason as an exception; at start-up a server never runs without the model it was asked for.
    const auto failed = [exit_on_failure](const std::exception& e) {
        const std::string message = "Failed to load ASR model: " + flm::residency::explain_load_failure(e.what());
        if (!exit_on_failure) throw std::runtime_error(message);
        header_print("ERROR", message);
        exit(EXIT_FAILURE);
    };
    // The embedding model is the one sidecar that can be holding the hardware contexts this one needs.
    const auto release = [this] { return release_idle_sidecar(Sidecar::asr); };
    const std::string asr_family = this->supported_models.get_model_info(ensure_tag).second
        .value("details", json::object()).value("family", std::string());
    const bool sidecar_r2t2 = flm::is_qwen3_asr_family(asr_family);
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
    if (asr_family == "cohere-transcribe2") {
        // Cohere Transcribe: the checkpoint as Cohere publishes it, an engine of its own beside the chat model; its
        // kernels are in the model's xclbin folder
        try {
            auto [tag, info] = this->supported_models.get_model_info(ensure_tag);
            auto* device = utils::require_npu_device(npu_device_inst, power_mode);
            const std::string folder = info.value("xclbin_folder", info.at("name").get<std::string>());
            const std::string model_path = this->supported_models.get_model_path(tag);
            const std::string xclbin_path = utils::path_join(utils::find_xclbin_path(), "xclbins", folder);
            this->cohere_asr_engine = flm::residency::load_with_context_retry([&] {
                auto engine = std::make_unique<CohereASR>(device, this->preemption);
                engine->load_model(model_path, xclbin_path);
                return engine;
            }, release);
            this->cohere_asr_tag = tag;
        }
        catch (const std::exception& e) {
            failed(e);
        }
        return;
    }
    if (asr_family == "parakeet-tdt-v2" || asr_family == "parakeet-tdt-v3") {
        // Parakeet-TDT: an engine of its own beside the chat model, as Cohere Transcribe; its kernels are in the
        // model's xclbin folder; the family sets the languages (v2 English, v3 25 European languages)
        try {
            auto [tag, info] = this->supported_models.get_model_info(ensure_tag);
            auto* device = utils::require_npu_device(npu_device_inst, power_mode);
            const std::string folder = info.value("xclbin_folder", info.at("name").get<std::string>());
            const std::string model_path = this->supported_models.get_model_path(tag);
            const std::string xclbin_path = utils::path_join(utils::find_xclbin_path(), "xclbins", folder);
            this->parakeet_asr_engine = flm::residency::load_with_context_retry([&] {
                auto engine = std::make_unique<ParakeetASR>(device, this->preemption);
                engine->load_model(model_path, xclbin_path, asr_family);
                return engine;
            }, release);
            this->parakeet_asr_tag = tag;
        }
        catch (const std::exception& e) {
            failed(e);
        }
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
            failed(e);
        }
        return;
    }
    auto* device = utils::require_npu_device(npu_device_inst, power_mode);
    auto [new_ensure_tag, whisper_model_info] = this->supported_models.get_model_info(ensure_tag);
    std::string whisper_model_path = this->supported_models.get_model_path(new_ensure_tag);
    const json& whisper_info = whisper_model_info;
    try {
        this->whisper_engine = flm::residency::load_with_context_retry([&] {
            auto engine = std::make_unique<Whisper>(device);
            engine->load_model(whisper_model_path, whisper_info, this->preemption);
            return engine;
        }, release);
    }
    catch (const std::exception& e) {
        failed(e);
    }
#else
    (void)model_tag;
    (void)exit_on_failure;
    throw std::runtime_error(flm::kNoAudioMessage);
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
                      {"modalities", this->decision_engine->modalities()}};
        if (this->decision_engine->reads_d3_requests()) entry["image_max_pixels"] = flm::d3::IMAGE_MAX_PIXELS;
        else entry["question_types"] = this->decision_engine->question_types();   // d1: its own schema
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
        reply["__http_body"] = {{"detail", "no decision model is loaded; start the server with --decision d3:edge, d3:lite, d3:nano, d3:mini, d3:flash, d3:turbo, d3:ultra, d1-omni:2b, d1-omni:600m, d1:2b or d1:3b"}};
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
        reply["__http_body"] = {{"detail", "the server failed on this request"}};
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
namespace {
bool parse_optional_int_field(const json& obj, const char* key, const char* param,
                              std::optional<int>& out, std::string& error, std::string& error_param) {
    out.reset();
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return true;
    if (!it->is_number_integer()) {
        error = std::string("'") + param + "' must be an integer.";
        error_param = param;
        return false;
    }
    const std::int64_t v = it->get<std::int64_t>();
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        error = std::string("'") + param + "' is out of range.";
        error_param = param;
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_ollama_budget(const json& request, bool allow_top_level_max_tokens,
                         std::optional<int>& raw_budget, std::string& error, std::string& error_param) {
    raw_budget.reset();
    const auto opts_it = request.find("options");
    if (opts_it != request.end() && !opts_it->is_null()) {
        if (!opts_it->is_object()) {
            error = "'options' must be an object.";
            error_param = "options";
            return false;
        }
        if (!parse_optional_int_field(*opts_it, "num_predict", "options.num_predict", raw_budget, error, error_param)) {
            return false;
        }
    }
    if (!raw_budget.has_value() && allow_top_level_max_tokens) {
        if (!parse_optional_int_field(request, "max_tokens", "max_tokens", raw_budget, error, error_param)) {
            return false;
        }
    }
    return true;
}
}  // namespace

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
        std::optional<int> raw_budget;
        std::string budget_error, budget_param;
        if (!parse_ollama_budget(request, /*allow_top_level_max_tokens=*/true, raw_budget, budget_error, budget_param)) {
            send_response(OllamaErrorResponse(flm::error_model::make_error(400, budget_error, budget_param)));
            return;
        }
        int length_limit = flm::openai::resolve_length_limit(raw_budget);
        auto load_start_time = time_utils::now();
        // TODO: Use Another Check Function avoid loading again
        if (auto error = generation_model_error(model)) {
            send_response(OllamaErrorResponse(*error));
            return;
        }
        std::string refusal;
        int refusal_status = 0;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal, true, &refusal_status);
        if (!chat) {
            send_response(OllamaErrorResponse(refusal_status == 400
                ? flm::error_model::make_error(400, refusal, "model")
                : ModelLoadFailedResponse(model, refusal)));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
        ResidencyStatsGuard stats_guard{this, chat, false};
        // It takes no settings, but must not run with what an earlier chat request set
        auto_chat_engine->restore_request_settings();
      
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        uniformed_input.requested_max_new_tokens = normalize_requested_max_new_tokens(raw_budget);
        meta_info.requested_max_new_tokens = uniformed_input.requested_max_new_tokens;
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
                    const int status = meta_info.error_code ? meta_info.error_code : 400;
                    const std::string msg = meta_info.error_message.empty() ? std::string("Max length reached") : meta_info.error_message;
                    send_response(OllamaErrorResponse(flm::error_model::make_error(status, msg)));
                    auto_chat_engine->clear_context();
                    return;
                }
                stats_guard.touched = true;
            } catch (const ModelRequestError& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
                if (e.session_cleared()) auto_chat_engine->clear_context();
                return;
            } catch (const std::exception& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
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
            if (meta_info.stop_reason == ERROR_DETECTED) close_after_reply(cancellation_token);  // done_reason "error"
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
                    const int status = meta_info.error_code ? meta_info.error_code : 400;
                    const std::string msg = meta_info.error_message.empty() ? std::string("Max length reached") : meta_info.error_message;
                    send_response(OllamaErrorResponse(flm::error_model::make_error(status, msg)));
                    auto_chat_engine->clear_context();
                    return;
                }
                stats_guard.touched = true;
            } catch (const ModelRequestError& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
                if (e.session_cleared()) auto_chat_engine->clear_context();
                return;
            } catch (const std::exception& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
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
            if (meta_info.stop_reason == ERROR_DETECTED) close_after_reply(cancellation_token);  // done_reason "error"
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
#ifdef FLM_NO_AUDIO
        for (const auto& message : messages) {
            if (message.is_object() && has_value(message, "audios") && !message.at("audios").empty()) {
                send_response(OllamaErrorResponse(flm::error_model::make_error(400, flm::kNoAudioMessage, "messages")));
                return;
            }
        }
#endif
        bool stream = request.value("stream", false);
        std::string model = request.value("model", current_chat_tag());
        const std::string request_backend = request.value("backend", std::string());
        std::optional<int> raw_budget;
        std::string budget_error, budget_param;
        if (!parse_ollama_budget(request, /*allow_top_level_max_tokens=*/false, raw_budget, budget_error, budget_param)) {
            send_response(OllamaErrorResponse(flm::error_model::make_error(400, budget_error, budget_param)));
            return;
        }
        int length_limit = flm::openai::resolve_length_limit(raw_budget);

        auto load_start_time = time_utils::now();
        if (auto error = generation_model_error(model)) {
            send_response(OllamaErrorResponse(*error));
            return;
        }
        std::string refusal;
        int refusal_status = 0;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal, true, &refusal_status);
        if (!chat) {
            send_response(OllamaErrorResponse(refusal_status == 400
                ? flm::error_model::make_error(400, refusal, "model")
                : ModelLoadFailedResponse(model, refusal)));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        auto load_end_time = time_utils::now();
        ResidencyStatsGuard stats_guard{this, chat, false};
       
        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/false);

        // messages = normalize_messages(messages);
        
        chat_meta_info_t meta_info;
        lm_uniform_input_t uniformed_input;
        uniformed_input.requested_max_new_tokens = normalize_requested_max_new_tokens(raw_budget);
        meta_info.requested_max_new_tokens = uniformed_input.requested_max_new_tokens;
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
                    const int status = meta_info.error_code ? meta_info.error_code : 400;
                    const std::string msg = meta_info.error_message.empty() ? std::string("Max length reached") : meta_info.error_message;
                    send_response(OllamaErrorResponse(flm::error_model::make_error(status, msg)));
                    auto_chat_engine->clear_context();
                    return;
                }
                stats_guard.touched = true;
            } catch (const ModelRequestError& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
                if (e.session_cleared()) auto_chat_engine->clear_context();
                return;
            } catch (const std::exception& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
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
            
            if (meta_info.stop_reason == ERROR_DETECTED) close_after_reply(cancellation_token);  // done_reason "error"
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
                const auto is_cancelled = [&] { return cancellation_token && cancellation_token->cancelled(); };
                if (!auto_chat_engine->insert(meta_info, uniformed_input, is_cancelled)) {
                    const int status = meta_info.error_code ? meta_info.error_code : 400;
                    const std::string msg = meta_info.error_message.empty() ? std::string("Max length reached") : meta_info.error_message;
                    send_response(OllamaErrorResponse(flm::error_model::make_error(status, msg)));
                    auto_chat_engine->clear_context();
                    return;
                }
                stats_guard.touched = true;
                response_text = auto_chat_engine->generate(meta_info, length_limit, nstream, is_cancelled);
            } catch (const ModelRequestError& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
                if (e.session_cleared()) auto_chat_engine->clear_context();
                return;
            } catch (const std::exception& e) {
                send_response(OllamaErrorResponse(EngineExceptionResponse(e)));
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
            if (meta_info.stop_reason == ERROR_DETECTED) close_after_reply(cancellation_token);  // done_reason "error"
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
        header_print("ERROR", "Failed to list models: " << e.what());
        send_response(flm::error_model::make_error(500, "Internal server error"));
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
#ifdef FLM_NO_AUDIO
    response["audio"] = false;
#endif
    send_response(response);
}

void RestHandler::collect_device_state(flm::route::DeviceState& device_state) {
    device_state = flm::route::DeviceState{};
    {
        std::lock_guard lock(model_info_mutex);
        for (std::size_t i = 0; i < chat_models.size(); ++i) {
            const auto& rec = chat_models[i];
            if (!rec) continue;
            const std::string_view dev = rec->device_class.empty()
                ? flm::backend::device_for_backend(rec->selection.backend)
                : std::string_view(rec->device_class);
            if (dev == "npu") device_state.warm_npu_tag = rec->tag;
            else if (dev == "gpu") device_state.warm_gpu_tag = rec->tag;
            if (i == last_chat) device_state.default_tag = rec->tag;
        }
    }
    if (route_hooks_.busy_state) {
        const auto busy = route_hooks_.busy_state();
        device_state.npu_busy = busy.npu;
        device_state.gpu_busy = busy.gpu;
        device_state.exclusive_busy = busy.exclusive;
    }
}

void RestHandler::collect_route_snapshot(const std::string& request_backend,
                                         std::vector<flm::route::Candidate>& candidates,
                                         flm::route::DeviceState& device_state,
                                         std::vector<std::shared_ptr<DiagnosticFrontend>>* diagnostics_out,
                                         std::vector<std::string>* excluded_tags_out) {
    candidates.clear();
    if (diagnostics_out) diagnostics_out->clear();
    if (excluded_tags_out) excluded_tags_out->clear();
    collect_device_state(device_state);

    struct ResidentSnap {
        std::size_t slot = 0;
        std::string tag;
        std::string backend;
        std::string provider;
        std::string residency_group;
        bool calibrated = false;
        std::uint64_t peak_mib = 0;
        std::size_t hot_context_tokens = 0;
        std::uint64_t idle_seconds = 0;
        bool can_spill = false;
        bool is_default = false;
        long long effective_context_length = 0;
        bool has_live_engine = false;
        bool supports_continue_final = true;
        bool supports_logprobs = true;
        bool supports_manual_thinking_budget = false;
        std::shared_ptr<DiagnosticFrontend> diagnostic;
    };
    std::array<std::optional<ResidentSnap>, 2> slot_residents;
    const auto snap_now = std::chrono::steady_clock::now();
    bool any_resident = false;
    {
        std::lock_guard lock(model_info_mutex);
        for (std::size_t i = 0; i < chat_models.size(); ++i) {
            const auto& rec = chat_models[i];
            if (!rec) continue;
            any_resident = true;
            const bool live = static_cast<bool>(rec->engine);
            const long long engine_max = live ? static_cast<long long>(rec->engine->get_max_length()) : 0;
            bool has_live_traits = false;
            bool live_continue_final = true;
            bool live_logprobs = true;
            bool live_manual_budget = false;
            if (live) {
                try {
                    live_continue_final = !rec->engine->single_turn && rec->engine->supports_continue_final_message();
                    live_logprobs = rec->engine->supports_logprobs();
                    live_manual_budget = rec->engine->supports_manual_thinking_budget();
                    has_live_traits = true;
                } catch (const std::exception&) {
                    has_live_traits = false;
                }
            }
            const auto snap = make_slot_snapshot(rec.get(), snap_now);
            slot_residents[i] = ResidentSnap{
                i, rec->tag, rec->selection.backend, rec->selection.provider,
                rec->residency_group, rec->calibrated, rec->peak_mib,
                snap.resident.hot_context_tokens, snap.resident.idle_seconds, snap.resident.can_spill,
                i == last_chat, engine_max, has_live_traits,
                live_continue_final, live_logprobs, live_manual_budget,
                rec->diagnostic};
        }
    }
    const std::uint64_t snap_avail_mib = any_resident ? available_host_mib() : 0;
    auto to_slot_snapshot = [&](std::size_t idx) -> flm::residency::SlotSnapshot {
        flm::residency::SlotSnapshot s{};
        if (idx < slot_residents.size() && slot_residents[idx].has_value()) {
            const auto& r = *slot_residents[idx];
            s.occupied = true;
            s.resident = {r.tag, r.hot_context_tokens, r.idle_seconds, r.can_spill};
            s.calibrated = r.calibrated;
            s.residency_group = r.residency_group;
            s.peak_mib = r.peak_mib;
        }
        return s;
    };

    std::vector<std::string> candidate_tags;
    if (!auto_model_allowlist.empty()) {
        candidate_tags = auto_model_allowlist;
    } else {
        for (const auto& tag : supported_models.all_tags) {
            if (tag.find(':') != std::string::npos && tag != "auto") {
                candidate_tags.push_back(tag);
            }
        }
        std::sort(candidate_tags.begin(), candidate_tags.end());
    }

    const std::string& effective_override = request_backend.empty() ? backend : request_backend;
    for (const auto& raw_tag : candidate_tags) {
        const auto [canon, info] = supported_models.get_model_info(raw_tag);
        const auto caps = model_list::capabilities_of(info, ctx_length);
        if (!caps.completion) {
            if (excluded_tags_out && auto_model_allowlist.empty()) {
                bool non_chat_ready = false;
                try {
                    non_chat_ready = downloader.is_model_downloaded(canon, /*sub_process_mode=*/true, /*fast_check=*/true) ==
                                     ModelDownloader::ModelStatus::Ready;
                } catch (const std::exception&) {
                    non_chat_ready = false;
                }
                if (non_chat_ready) excluded_tags_out->push_back(canon);
            }
            continue;
        }

        bool ready = false;
        try {
            ready = downloader.is_model_downloaded(canon, /*sub_process_mode=*/true, /*fast_check=*/true) ==
                    ModelDownloader::ModelStatus::Ready;
        } catch (const std::exception&) {
            ready = false;
        }
        if (!ready) continue;

        flm::backend::BackendSelection sel;
        try {
            sel = flm::backend::resolve_model_backend(info, effective_override);
        } catch (const std::exception&) {
            continue;
        }

        const std::string family = info.contains("details") && info["details"].is_object()
            ? info["details"].value("family", std::string()) : std::string();

        flm::backend::BackendTraits c_traits{};
        bool has_traits = false;
        try {
            c_traits = flm::backend::BackendRegistry::instance().traits(family, sel.backend, sel.provider);
            has_traits = true;
        } catch (const std::exception&) {}
        const std::string_view c_dev_class = has_traits
            ? flm::backend::device_class_for_backend(c_traits, sel.backend)
            : flm::backend::device_for_backend(sel.backend);

        flm::route::Candidate c;
        c.tag = canon;
        c.backend = sel.backend;
        c.provider = sel.provider;
        c.device = std::string(c_dev_class);
        c.parameter_size_raw = info.contains("details") && info["details"].is_object()
            ? info["details"].value("parameter_size", std::string()) : std::string();
        c.parameter_size_b = flm::route::parse_parameter_size(c.parameter_size_raw);
        c.completion = caps.completion;
        c.tools = caps.tools;
        c.vision = caps.vision;
        c.tool_images = tool_image_layout(info, sel);
        c.supports_raw_image = flm::route::model_family_supports_raw_image(family);
        c.audio = caps.audio;
        c.thinking = caps.thinking;
        c.single_turn = flm::is_single_turn(info);
        c.supports_manual_thinking_budget =
            c.thinking && family == "qwen3" && sel.backend == flm::backend::kFlmBackendId;
        c.supports_continue_final =
            (sel.provider == flm::backend::kBuiltinProviderId)
                ? (!c.single_turn && family != "gpt-oss" && family != "hunyuan")
                : !c.single_turn;
        c.supports_logprobs = true;
        c.context_length = caps.context_length;
        c.max_output_tokens = static_cast<long long>(c_traits.capabilities.max_output_tokens);
        c.installed = true;
        if (flm::route::is_auto_pool_excluded(c)) {
            if (excluded_tags_out) excluded_tags_out->push_back(c.tag);
            continue;
        }

        std::shared_ptr<DiagnosticFrontend> matched_diag;
        for (const auto& opt_r : slot_residents) {
            if (!opt_r) continue;
            const auto& r = *opt_r;
            if (r.tag == c.tag && r.backend == c.backend && r.provider == c.provider) {
                c.warm = true;
                if (r.is_default) c.is_default = true;
                if (r.effective_context_length > 0) c.context_length = r.effective_context_length;
                if (r.has_live_engine) {
                    c.supports_continue_final = r.supports_continue_final;
                    c.supports_logprobs = r.supports_logprobs;
                    c.supports_manual_thinking_budget = r.supports_manual_thinking_budget;
                }
                if (!matched_diag) matched_diag = r.diagnostic;
            }
        }
        if (!c.warm) {
            const long long c_eff_ctx = flm::context_length_for(info, ctx_length);
            const std::uint32_t c_cfg_limit = flm::read_model_max_context_length(
                std::filesystem::path(supported_models.get_load_path(canon)));
            const std::uint32_t c_limit = flm::backend::effective_context_limit(c_traits, c_cfg_limit);
            if (c_eff_ctx < 1 || (c_limit > 0 && c_eff_ctx > static_cast<long long>(c_limit))) {
                c.residency_block_reason = "context_limit";
                c.residency_block_detail =
                    "Requested context length " + std::to_string(c_eff_ctx) +
                    " for '" + c.tag + "' (backend '" + c.backend +
                    "') exceeds maximum supported context length " + std::to_string(c_limit) + ".";
            } else if (any_resident) {
                const std::size_t target_slot = flm::residency::slot_for(max_loaded_models, c.device);
                const std::size_t peer_slot = 1 - target_slot;
                const std::string c_group = info.value("residency_group", std::string());
                const std::uint64_t c_peak = calibrated_peak_mib(info, family, sel, c_dev_class, c_eff_ctx);
                const auto t_snap = to_slot_snapshot(target_slot);
                const auto p_snap = to_slot_snapshot(peer_slot);
                const auto load_plan = flm::residency::plan_load_eviction(
                    t_snap, p_snap, c_group, c_peak, snap_avail_mib, auto_eviction_policy_);
                if (load_plan.blocked) {
                    const auto& blocked = load_plan.blocked_by_peer ? p_snap : t_snap;
                    c.residency_block_reason = "hot_context";
                    c.residency_block_detail = format_eviction_refusal(
                        blocked.resident.tag, blocked.resident.hot_context_tokens,
                        c.tag, load_plan.decision, auto_eviction_policy_);
                }
            }
        }
        candidates.push_back(std::move(c));
        if (diagnostics_out) diagnostics_out->push_back(std::move(matched_diag));
    }
}

nlohmann::json RestHandler::build_auto_model_inventory_row() {
    std::vector<flm::route::Candidate> candidates;
    flm::route::DeviceState dev;
    collect_route_snapshot("", candidates, dev);
    const auto agg = flm::route::aggregate_auto_capabilities(candidates);

    model_list::capabilities caps;
    caps.completion = agg.completion;
    caps.tools = agg.tools;
    caps.vision = agg.vision;
    caps.audio = agg.audio;
    caps.thinking = agg.thinking;
    caps.context_length = agg.context_length;

    nlohmann::json row = {
        {"id", "auto"},
        {"object", "model"},
        {"created", static_cast<long long>(std::time(nullptr))},
        {"owned_by", "FastFlowLM"},
        {"installed", false},
    };
    model_list::render_openai_capabilities(caps, row);
    return row;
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
    if (auto_model_enabled && raw_id == "auto") {
        return json(build_auto_model_inventory_row());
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
    else if (auto_model_enabled)
        rows.push_back(build_auto_model_inventory_row());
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
        // Thread-safe conversions into separate buffers (localtime/gmtime
        // share one static buffer, so the second call clobbered the first).
        std::tm local_tm_buf{};
        std::tm utc_tm_buf{};
#ifdef _WIN32
        localtime_s(&local_tm_buf, &expires_time_t);
        gmtime_s(&utc_tm_buf, &expires_time_t);
#else
        localtime_r(&expires_time_t, &local_tm_buf);
        gmtime_r(&expires_time_t, &utc_tm_buf);
#endif
        const std::tm* local_tm = &local_tm_buf;
        const std::tm* utc_tm = &utc_tm_buf;
        
        // Calculate timezone offset in minutes
        int offset_minutes = (local_tm->tm_hour - utc_tm->tm_hour) * 60 + (local_tm->tm_min - utc_tm->tm_min);
        // Compare calendar dates by (year, day-of-year) so month and year
        // boundaries resolve to the right side.
        const int local_day = local_tm->tm_year * 366 + local_tm->tm_yday;
        const int utc_day = utc_tm->tm_year * 366 + utc_tm->tm_yday;
        if (local_day != utc_day) {
            offset_minutes += (local_day > utc_day) ? 1440 : -1440;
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
    send_response(flm::error_model::make_error(501, "Pull operation not implemented"));
}

///@brief Handle the push request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_push(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    send_response(flm::error_model::make_error(501, "Push operation not implemented"));
}

///@brief Handle the delete request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_delete(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    send_response(flm::error_model::make_error(501, "Delete operation not implemented"));
}

///@brief Handle the copy request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_copy(const json& request,
                             std::function<void(const json&)> send_response,
                             StreamResponseCallback send_streaming_response) {
    send_response(flm::error_model::make_error(501, "Copy operation not implemented"));
}

///@brief Handle the create request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_create(const json& request,
                               std::function<void(const json&)> send_response,
                               StreamResponseCallback send_streaming_response) {
    send_response(flm::error_model::make_error(501, "Create operation not implemented"));
}

RestHandler::Target RestHandler::warm_chat_target(const json& request, bool backend_field) {
    if (max_loaded_models != 2 || !request.is_object()) return Target::exclusive;
    const auto model = request.find("model"), requested_backend = backend_field ? request.find("backend") : request.end();
    if (model == request.end() || !model->is_string() || *model == "model-faker" ||
        (requested_backend != request.end() && !requested_backend->is_null() && !requested_backend->is_string()))
        return Target::exclusive;
    // run_chat_batch takes its model through ensure_model_loaded, which is for an exclusive turn
    if (has_value(request, "batch_messages")) return Target::exclusive;
    const auto tag = supported_models.rectify_model_tag(model->get_ref<const std::string&>());
    // The coordinator excludes publication/eviction while classifying. Inspect only
    // immutable record fields, so health/inventory need not wait for catalog resolution.
    for (const auto& record : chat_models) {
        if (!record || record->tag != tag || record->parallel_target == Target::exclusive) continue;
        const auto info = supported_models.get_model_info(tag).second;
        const auto caps = model_list::capabilities_of(info, ctx_length);
        const std::string family = info.contains("details") && info["details"].is_object()
            ? info["details"].value("family", std::string()) : std::string();
        if (!flm::route::allows_direct_chat_model(caps.completion, family)) return Target::exclusive;
        const auto override = backend_field ? value_or(request, "backend", std::string()) : std::string();
        const auto selection = flm::backend::resolve_model_backend(info, override.empty() ? backend : override);
        if (selection.backend == record->selection.backend && selection.provider == record->selection.provider)
            return record->parallel_target;
    }
    return Target::exclusive;
}

int RestHandler::minicpm_v_batch_slots() {
    return minicpm_v_q80_batch::requested_slots();
}

std::optional<RestHandler::Target> RestHandler::batch_lease_target(const json& request) {
    if (minicpm_v_batch_slots() < 2 || !request.is_object()) return std::nullopt;
    const auto model = request.find("model");
    if (model == request.end() || !model->is_string() || *model == "model-faker") return std::nullopt;
    // what the batch path does not do: such a request takes an exclusive turn, as today
    static const char* const serial_only[] = {
        "tools", "tool_choice", "parallel_tool_calls", "response_format", "logprobs", "top_logprobs", "ignore_eos",
        "min_tokens", "continue_final_message", "n", "backend", "prefix", "add_generation_prompt",
    };
    for (const char* key : serial_only) {
        const auto it = request.find(key);
        if (it != request.end() && !it->is_null()) return std::nullopt;
    }
    const auto messages = request.find("messages");
    if (messages == request.end() || !messages->is_array() || messages->empty() || !messages->back().is_object() ||
        messages->back().value("role", std::string()) != "user") {
        return std::nullopt;
    }
    const auto tag = supported_models.rectify_model_tag(model->get_ref<const std::string&>());
    // as warm_chat_target: the coordinator excludes publication/eviction while classifying
    for (const auto& record : chat_models) {
        if (!record || record->tag != tag || record->parallel_target != Target::npu) continue;
        if (dynamic_cast<MiniCPM_V_Q80*>(record->engine.get()) == nullptr) continue;
        return Target::npu;
    }
    return std::nullopt;
}

static bool resolve_chat_reasoning_effort(const json& request, bool is_inkling, bool is_gpt_oss,
                                          bool is_hy_memory, std::optional<std::string>& resolved_effort,
                                          std::string& error, bool is_muse = false);

namespace {
struct ChatPreflight {
    std::string effort_param = "reasoning_effort";
    json tools = json::array();
    chat_constraint_request constraint;
    bool continue_final = false;
};

// Lightweight JSON-only media shape check for literal-auto preflight: avoids decoding images,
// reading --allow-raw-path files on the HTTP I/O thread, or rejecting valid audio on
// FLM_ENABLE_AUDIO=OFF builds, while still turning structurally malformed media into 400
// ahead of an empty-pool 404.
std::optional<chat_error> validate_auto_media_shape(const json& messages, bool use_source_paths = false) {
    auto invalid = [use_source_paths](std::string param, std::string why) -> chat_error {
        // Anthropic wire formatting prepends `param + ": "` to `message` in error_model::body_for.
        if (use_source_paths) {
            return {400, "invalid_request_error", std::move(why), std::move(param), std::nullopt};
        }
        return {400, "invalid_request_error", param + ": " + why, std::move(param), std::nullopt};
    };
    auto has_empty_data_uri_payload = [](const std::string& url) {
        if (url.rfind("data:", 0) != 0) return false;
        const auto comma = url.find(',');
        if (comma == std::string::npos) return false;
        for (size_t i = comma + 1; i < url.size(); ++i) {
            if (!std::isspace(static_cast<unsigned char>(url[i]))) return false;
        }
        return true;
    };
    for (size_t m = 0; m < messages.size(); ++m) {
        const auto& msg = messages[m];
        if (!msg.is_object()) continue;
        const std::string msg_param = "messages[" + std::to_string(m) + "]";
        const std::string role = (msg.contains("role") && msg["role"].is_string())
            ? msg["role"].get<std::string>() : std::string();
        const bool is_user = (role == "user");
        const bool accepts_image_parts = is_user || (role == "tool");
        const bool tool_images = flm::chat::tool_image_result(msg);
        const auto content = msg.find("content");
        if (content != msg.end() && content->is_array()) {
            for (size_t c = 0; c < content->size(); ++c) {
                const auto& part = (*content)[c];
                if (!part.is_object()) continue;
                const auto type = part.find("type");
                const std::string path = msg_param + ".content[" + std::to_string(c) + "]";
                if (tool_images && (type == part.end() || !type->is_string() ||
                                    (*type != "image_url" && *type != "text")))
                    return invalid(path + ".type", "expected text or image in a tool image result");
                if (type == part.end() || !type->is_string()) continue;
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
                    if (!accepts_image_parts)
                        return invalid(image_param(path + ".image_url"), "images are only supported in user or tool messages");
                    const auto image = part.find("image_url");
                    if (image == part.end() || !image->is_object())
                        return invalid(image_param(path + ".image_url"), "'image_url' must be an object");
                    const auto url = image->find("url");
                    if (url == image->end() || !url->is_string() || url->get_ref<const std::string&>().empty())
                        return invalid(image_param(path + ".image_url.url"), "'image_url.url' is missing or not a string");
                    if (has_empty_data_uri_payload(url->get_ref<const std::string&>()))
                        return invalid(image_param(path + ".image_url.url"), "image data is empty");
                } else if (*type == "image_raw") {
                    const std::string param = path + ".image_raw";
                    if (role == "tool")
                        return invalid(param, "tool images must use an inline image_url part");
                    if (!is_user)
                        return invalid(param, "images are only supported in user messages");
                    const auto raw = part.find("image_raw");
                    if (raw == part.end() || !raw->is_object())
                        return invalid(param, "image_raw: must be an object");
                    auto req_str = [&](const char* key, const char* expected) {
                        return raw->contains(key) && raw->at(key).is_string() &&
                               raw->at(key).get_ref<const std::string&>() == expected;
                    };
                    if (!req_str("pixel_format", "RGB8"))
                        return invalid(param, "image_raw: 'pixel_format' must be \"RGB8\"");
                    if (!req_str("layout", "THWC"))
                        return invalid(param, "image_raw: 'layout' must be \"THWC\"");
                    if (!req_str("dtype", "uint8"))
                        return invalid(param, "image_raw: 'dtype' must be \"uint8\"");
                    if (!raw->contains("shape") || !raw->at("shape").is_array() || raw->at("shape").size() != 4)
                        return invalid(param, "image_raw: 'shape' must be [T, H, W, 3]");
                    for (size_t i = 0; i < 4; ++i) {
                        const auto& d = raw->at("shape")[i];
                        if (!d.is_number_integer() || d.get<long long>() <= 0 || (i == 3 && d.get<long long>() != 3))
                            return invalid(param, "image_raw: 'shape' must be positive [T, H, W, 3]");
                    }
                    const bool has_data = raw->contains("data") && raw->at("data").is_string() &&
                                          !raw->at("data").get_ref<const std::string&>().empty();
                    const bool has_path = raw->contains("path") && raw->at("path").is_string() &&
                                          !raw->at("path").get_ref<const std::string&>().empty();
                    if (has_data == has_path)
                        return invalid(param, "image_raw: provide exactly one of 'data' or 'path'");
                } else if (*type == "input_audio") {
                    const auto input = part.find("input_audio");
                    if (input == part.end() || !input->is_object())
                        return invalid(path + ".input_audio", "'input_audio' must be an object");
                    const auto data = input->find("data");
                    if (data == input->end() || !data->is_string() || data->get_ref<const std::string&>().empty())
                        return invalid(path + ".input_audio.data", "'input_audio.data' must be a string");
                } else if (*type == "video_url") {
                    if (!is_user)
                        return invalid(path + ".video_url", "videos are only supported in user messages");
                    const auto video = part.find("video_url");
                    if (video == part.end() || !video->is_object())
                        return invalid(path + ".video_url", "'video_url' must be an object");
                    const auto url = video->find("url");
                    const auto frames = video->find("frames");
                    const bool has_url = url != video->end() && url->is_string() && !url->get_ref<const std::string&>().empty();
                    const bool has_frames = frames != video->end() && frames->is_array() && !frames->empty();
                    if (has_url == has_frames)
                        return invalid(path + ".video_url", "'video_url' takes exactly one of 'url' or 'frames'");
                }
            }
        }
        for (const char* key : {"images", "audios"}) {
            const auto values = msg.find(key);
            if (values == msg.end() || values->is_null() || (values->is_array() && values->empty())) continue;
            const std::string path = msg_param + "." + key;
            if (!values->is_array()) return invalid(path, "must be an array of inline media strings");
            if (std::string_view(key) == "images" && !is_user)
                return invalid(path, "images are only supported in user messages");
            for (size_t i = 0; i < values->size(); ++i) {
                if (!(*values)[i].is_string())
                    return invalid(path + "[" + std::to_string(i) + "]", "must be an inline media string");
            }
        }
    }
    return std::nullopt;
}

// Shared OpenAI Chat Completions structural validation (used by Chat, auto prepare, and /v1/route).
std::optional<chat_error> preflight_openai_chat(json& request, ChatPreflight& out,
                                                bool routing = false, bool auto_media = false) {
    if (!request.is_object()) {
        return chat_error{400, "invalid_request_error", "The request body must be a JSON object.", "", std::nullopt};
    }
    std::string error;
    if (!normalize_chat_reasoning(request, out.effort_param, error)) {
        return chat_error{400, "invalid_request_error", error, out.effort_param, std::nullopt};
    }
    if (auto invalid = flm::openai::validate_generation_params(request, /*chat=*/true)) {
        const auto& e = invalid->at("error");
        return chat_error{e.at("code").get<int>(), e.at("type").get<std::string>(),
                          e.at("message").get<std::string>(),
                          e.at("param").is_string() ? e.at("param").get<std::string>() : std::string(),
                          std::nullopt};
    }
    if (!has_value(request, "messages") || !request.at("messages").is_array() || request.at("messages").empty()) {
        return chat_error{400, "invalid_request_error", "'messages' is required and must be a non-empty array",
                          "messages", std::nullopt};
    }
    const auto& rows = request.at("messages");
    const bool has_tool_media = std::any_of(rows.begin(), rows.end(), [](const json& m) {
        return m.is_object() && m.contains("role") && m["role"] == "tool" &&
               (m.contains("images") || (m.contains("content") && m["content"].is_array()));
    });
    if (routing && auto_media) {
        if (auto e = validate_auto_media_shape(rows)) return e;
    }
    if (routing && has_tool_media) {
        // Preview and auto selection must not mask bad tool history with a no-candidate error.
        auto messages = request.at("messages");
        if (auto e = validate_chat_media(messages)) return e;
        if (auto e = flm::chat::order_parallel_tool_results(messages, {}, true))
            return chat_error{400, "invalid_request_error", e->message, e->param, std::nullopt};
    }
    if (has_value(request, "tools") && !request.at("tools").is_array()) {
        return chat_error{400, "invalid_request_error", "'tools' must be an array", "tools", std::nullopt};
    }
    out.tools = value_or(request, "tools", json::array());
    if (!chat_constraint_request_from_openai(request, out.tools, out.constraint, error)) {
        return chat_error{400, "invalid_request_error", error, "", std::nullopt};
    }
    if (out.constraint.tool_choice == chat_tool_choice::NONE) {
        out.tools = json::array();
    }
    if (!continue_request_from_openai(request, request.at("messages"), out.constraint, out.continue_final, error)) {
        return chat_error{400, "invalid_request_error", error, "", std::nullopt};
    }
    return std::nullopt;
}

// The loaded models whose chat template reads chat_template_kwargs.enable_thinking: the
// classes of the families family_reads_template_think names.
static bool model_reads_template_think(const AutoModel* model) {
    return dynamic_cast<const Qwen3*>(model) != nullptr || dynamic_cast<const Qwen3_5VL*>(model) != nullptr ||
           dynamic_cast<const MiniCPM5*>(model) != nullptr || dynamic_cast<const Qwen4*>(model) != nullptr ||
           dynamic_cast<const LFM3*>(model) != nullptr || dynamic_cast<const Bonsai27B*>(model) != nullptr;
}

// The families whose chat template reads chat_template_kwargs.enable_thinking (the
// model class passes it as enable_think): the nested switch is validated and applied
// for them. LFM3 and its DSpark variant render `<think></think>` when it is false.
bool family_reads_template_think(std::string_view family) {
    return family == "qwen3" || family == "qwen3.5" || family == "qwen3.5-dflash2" || family == "ornith1.5" ||
           family == "ornith1.5-dflash" ||
           family == "minicpm5" || family == "qwen4" || family == "qwen4-dflash2" ||
           family == "lfm3" || family == "lfm3-dspark" || family == "bonsai-2.5";
}

bool catalog_family_checks(const json& request, const nlohmann::json& info, const std::string& effort_param,
                           std::string& error_message, std::string& error_param) {
    const std::string family = info.contains("details") && info["details"].is_object()
        ? info["details"].value("family", std::string()) : std::string();
    const bool is_inkling = (family == "inkling-2" || family == "inkling-2-dflash2");
    const bool is_gpt_oss = (family == "gpt-oss");
    const bool is_hy_memory = (family == "hy-memory");
    const bool is_muse = (family == "muse-glimmer1.5" || family == "muse-glimmer1.5-dflash2");
    std::optional<std::string> resolved_effort;
    if (!resolve_chat_reasoning_effort(request, is_inkling, is_gpt_oss, is_hy_memory, resolved_effort,
                                       error_message, is_muse)) {
        error_param = effort_param;
        return false;
    }
    if (family_reads_template_think(family) && has_value(request, "chat_template_kwargs")) {
        std::optional<bool> override_think;
        if (!chat_thinking_override_from_openai(request, override_think, error_message)) {
            error_param = request.at("chat_template_kwargs").is_object()
                ? "chat_template_kwargs.enable_thinking" : "chat_template_kwargs";
            return false;
        }
    }
    return true;
}

bool prepare_chat_messages_for_model(
    AutoModel& model, const json& validated_messages, const json& original_messages,
    bool positional_tool_results, bool active_tool_reasoning, bool continue_final,
    const raw_rgb8_limits_t& raw_limits, bool use_source_paths,
    json& out_messages, std::vector<std::shared_ptr<const raw_rgb8_batch_t>>* raw_rgb8_out,
    std::string& error_message, std::string& error_param) {
    error_message.clear();
    error_param.clear();
    std::vector<size_t> original_indices;
    try {
        out_messages = flm::chat::normalize_messages(
            validated_messages, model.message_roles(),
            (positional_tool_results || active_tool_reasoning) ? &original_indices : nullptr);
    } catch (const flm::chat::message_error& e) {
        error_message = e.what();
        return false;
    }
    const bool takes_raw = dynamic_cast<MiniCPM_V*>(&model) != nullptr ||
                           dynamic_cast<MiniCPM_V_BF16*>(&model) != nullptr ||
                           dynamic_cast<MiniCPM_V_Q80*>(&model) != nullptr;
    std::string raw_error;
    flm_prof::scope prof_normalize("rest.normalize_raw");
    out_messages = normalize_template(out_messages, (takes_raw && raw_rgb8_out) ? raw_rgb8_out : nullptr,
                                      &raw_error, raw_limits, use_source_paths);
    if (!raw_error.empty()) {
        error_message = std::move(raw_error);
        return false;
    }
    if (out_messages.empty()) {
        error_message = "'messages' must contain at least one non-empty message";
        error_param = "messages";
        return false;
    }
    if (dynamic_cast<MuseGlimmer*>(&model) == nullptr) {
        for (size_t m = 0; m < out_messages.size(); ++m) {
            if (out_messages[m].contains("videos")) {
                error_message = "this model does not take video input";
                error_param = "messages";
                return false;
            }
        }
    }
    if (active_tool_reasoning) {
        flm::chat::apply_active_tool_reasoning(out_messages, original_messages, original_indices);
    }
    if (positional_tool_results) {
        if (auto error = flm::chat::order_parallel_tool_results(out_messages, original_indices)) {
            error_message = error->message;
            error_param = error->param;
            return false;
        }
    }
    if (continue_final) {
        std::string cont_err = continue_final_message_error(out_messages);
        if (!cont_err.empty()) {
            error_message = std::move(cont_err);
            return false;
        }
    }
    return true;
}

json candidate_evaluation_to_json(const flm::route::CandidateEvaluation& ev) {
    json row = {
        {"id", ev.tag},
        {"device", ev.device},
        {"backend", ev.backend},
        {"parameter_size", ev.parameter_size},
        {"context_length", ev.context_length},
        {"warm", ev.warm},
        {"eligible", ev.eligible},
        {"context_check", flm::route::context_check_source_to_string(ev.context_source)},
    };
    if (ev.context_source == flm::route::ContextCheckSource::Exact) {
        if (ev.prompt_tokens.has_value()) row["prompt_tokens"] = *ev.prompt_tokens;
        if (ev.max_output_tokens.has_value()) row["max_output_tokens"] = *ev.max_output_tokens;
    }
    if (!ev.rejected_reason.empty()) row["rejected_reason"] = ev.rejected_reason;
    return row;
}
}  // namespace

flm::route::CandidateContextFit RestHandler::evaluate_candidate_context_fit(
    const std::shared_ptr<DiagnosticFrontend>& diag,
    const json& request,
    const json& effective_tools,
    bool continue_final,
    const flm::route::RequestSignals& signals) const {
    flm::route::CandidateContextFit fit;
    if (signals.has_image || signals.has_audio) {
        fit.source = flm::route::ContextCheckSource::Estimated;
        fit.prompt_tokens = signals.estimated_prompt_tokens;
        return fit;
    }
    if (!diag || !diag->renderer || !diag->tokenizer || diag->max_length <= 0) {
        fit.source = flm::route::ContextCheckSource::Estimated;
        fit.prompt_tokens = signals.estimated_prompt_tokens;
        return fit;
    }
    try {
        std::lock_guard lock(diag->mutex);
        auto& renderer = *diag->renderer;
        if (continue_final && (renderer.single_turn || !renderer.supports_continue_final_message())) {
            fit.source = flm::route::ContextCheckSource::Unknown;
            fit.rejection_deficit = "continue_final_message";
            return fit;
        }
        renderer.configure_parameter("enable_think", diag->default_think);
        const bool is_inkling = dynamic_cast<Inkling2*>(&renderer) != nullptr;
        const bool is_gpt_oss = dynamic_cast<GPT_OSS*>(&renderer) != nullptr;
        const bool is_hy_memory = dynamic_cast<HyMemory*>(&renderer) != nullptr;
        const bool is_muse = dynamic_cast<MuseGlimmer*>(&renderer) != nullptr;
        std::optional<std::string> resolved_effort;
        std::string err_msg;
        if (!resolve_chat_reasoning_effort(request, is_inkling, is_gpt_oss, is_hy_memory, resolved_effort, err_msg,
                                           is_muse)) {
            fit.source = flm::route::ContextCheckSource::Unknown;
            return fit;
        }
        std::optional<bool> nested_think;
        if (model_reads_template_think(&renderer)) {
            if (!chat_thinking_override_from_openai(request, nested_think, err_msg)) {
                fit.source = flm::route::ContextCheckSource::Unknown;
                return fit;
            }
        }
        if (has_value(request, "think") && request.at("think").is_boolean()) {
            renderer.configure_parameter("enable_think", request.at("think").get<bool>());
        }
        if (resolved_effort.has_value()) {
            renderer.configure_parameter("reasoning_effort", *resolved_effort);
        } else if (has_value(request, "reasoning_effort") && request.at("reasoning_effort").is_string()) {
            renderer.configure_parameter("reasoning_effort", request.at("reasoning_effort").get<std::string>());
        }
        if (nested_think.has_value()) {
            renderer.configure_parameter("enable_think", *nested_think);
        }

        // Apply the same media-field cleanup as run_chat_turn (drops null/empty legacy images/audios keys).
        // Defer client-side 400 validation errors to run_chat_turn instead of turning them into 404.
        json validated_messages = request.at("messages");
        if (validate_chat_media(validated_messages, /*use_source_paths=*/false).has_value()) {
            fit.source = flm::route::ContextCheckSource::Unknown;
            return fit;
        }

        json normalized_messages;
        std::string norm_err, norm_param;
        if (!prepare_chat_messages_for_model(renderer, validated_messages, request.at("messages"),
                                             diag->positional_tool_results, diag->active_tool_reasoning,
                                             continue_final, this->raw_rgb8_limits, /*use_source_paths=*/false,
                                             normalized_messages, nullptr, norm_err, norm_param)) {
            fit.source = flm::route::ContextCheckSource::Unknown;
            return fit;
        }

        const std::string rendered = renderer.apply_chat_template(normalized_messages, effective_tools, continue_final);
        const std::vector<int> tokens = diag->tokenizer->encode(rendered);
        if (!renderer.validate_text_prompt_tokens(tokens)) {
            fit.source = flm::route::ContextCheckSource::Unknown;
            fit.rejection_deficit = "prompt_incompatible";
            return fit;
        }
        const long long rendered_tokens = static_cast<long long>(tokens.size());
        const long long engine_lead = static_cast<long long>(renderer.generate_engine_lead(continue_final));
        const bool is_oga = (diag->backend_id == flm::backend::kOgaHipepBackendId);
        flm::route::ContextCapacityInput cap_in;
        cap_in.rendered_tokens = rendered_tokens;
        cap_in.trim_tokens = static_cast<long long>(renderer.prompt_trim_tokens(continue_final));
        cap_in.engine_lead = engine_lead;
        cap_in.max_length = diag->max_length;
        cap_in.decode_cap = diag->decode_cap;
        cap_in.cap_uses_rendered_tokens = is_oga;
        cap_in.first_token_from_prefill = (!diag->has_backend_decode_cap && engine_lead == 0);
        const long long offered = flm::route::offered_output_tokens(cap_in);

        fit.source = flm::route::ContextCheckSource::Exact;
        fit.prompt_tokens = rendered_tokens;
        fit.max_output_tokens = offered;
        return fit;
    } catch (const std::exception&) {
        fit.source = flm::route::ContextCheckSource::Unknown;
        return fit;
    }
}

bool RestHandler::evaluate_auto_route(
    const json& request, const json& effective_tools, bool continue_final,
    const std::string& effort_param,
    const std::shared_ptr<CancellationToken>& cancellation_token,
    std::function<void(AutoRouteOutcome, bool)> on_complete,
    bool needs_manual_thinking_budget,
    const AutoDecision* earlier) {
    AutoRouteOutcome out;
    const flm::route::RouteSettings settings;
    const std::string request_backend = value_or(request, "backend", std::string());
    out.signals = flm::route::extract_request_signals(
        request, !effective_tools.empty(), needs_manual_thinking_budget);

    std::vector<flm::route::Candidate> candidates;
    std::vector<std::shared_ptr<DiagnosticFrontend>> candidate_diags;
    std::vector<std::string> excluded_tags;
    collect_route_snapshot(request_backend, candidates, out.device_state, &candidate_diags, &excluded_tags);

    // Preserve baseline request-wide complexity estimate when a public-diagnostic resident (Qwen3) is warm,
    // without advertising it as exact or substituting it for per-candidate capacity checks.
    if (!out.signals.has_image && !out.signals.has_audio) {
        std::shared_ptr<DiagnosticFrontend> complexity_diag;
        for (const auto& d : candidate_diags) {
            if (d && d->public_diagnostics && d->tokenizer) {
                complexity_diag = d;
                break;
            }
        }
        if (complexity_diag) {
            try {
                std::lock_guard lock(complexity_diag->mutex);
                std::string all_text;
                for (const auto& m : request.at("messages")) {
                    if (!m.is_object()) continue;
                    const auto c = m.find("content");
                    if (c != m.end() && c->is_string()) all_text += c->get_ref<const std::string&>();
                    else if (c != m.end() && c->is_array()) {
                        for (const auto& p : *c) {
                            if (p.is_object() && p.value("type", "") == "text" && p.contains("text") && p["text"].is_string())
                                all_text += p["text"].get_ref<const std::string&>();
                        }
                    }
                }
                if (!effective_tools.empty()) all_text += effective_tools.dump();
                if (!all_text.empty()) {
                    out.signals.estimated_prompt_tokens =
                        static_cast<long long>(complexity_diag->tokenizer->encode(all_text).size()) +
                        static_cast<long long>(request.at("messages").size() * 4);
                    out.signals.estimated_prompt_tokens_min = out.signals.estimated_prompt_tokens;
                    out.signals.prompt_tokens_exact = false;
                }
            } catch (const std::exception&) {
                // Keep bounded heuristic estimate when resident tokenizer fails.
            }
        }
    }

    // Validate catalog-determinable reasoning and chat_template_kwargs compatibility before calling d3 or loading.
    if (has_value(request, "reasoning_effort") || has_value(request, "reasoning") ||
        has_value(request, "chat_template_kwargs")) {
        std::vector<flm::route::Candidate> compatible;
        std::vector<std::shared_ptr<DiagnosticFrontend>> compatible_diags;
        std::string last_err, last_param;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto& c = candidates[i];
            const auto info = supported_models.get_model_info(c.tag).second;
            std::string err_msg, err_param;
            if (catalog_family_checks(request, info, effort_param, err_msg, err_param)) {
                compatible.push_back(c);
                compatible_diags.push_back(i < candidate_diags.size() ? candidate_diags[i] : nullptr);
            } else {
                last_err = std::move(err_msg);
                last_param = std::move(err_param);
            }
        }
        if (!candidates.empty() && compatible.empty()) {
            out.error_json = openai_error_json({400, "invalid_request_error", last_err, last_param, std::nullopt});
            on_complete(std::move(out), false);
            return false;
        }
        if (candidates.empty() && has_value(request, "reasoning_effort")) {
            bool allow_inkling = auto_model_allowlist.empty();
            for (const auto& tag : auto_model_allowlist) {
                const auto info = supported_models.get_model_info(tag).second;
                const std::string fam = info.contains("details") && info["details"].is_object()
                    ? info["details"].value("family", std::string()) : std::string();
                if (fam == "inkling-2" || fam == "inkling-2-dflash2") { allow_inkling = true; break; }
            }
            std::optional<std::string> eff;
            std::string err_msg;
            // Hy-Memory is excluded from conversational Auto, so "no_think" is never valid here.
            if (!resolve_chat_reasoning_effort(request, allow_inkling, false, /*is_hy_memory=*/false, eff, err_msg)) {
                out.error_json = openai_error_json({400, "invalid_request_error", err_msg, effort_param, std::nullopt});
                on_complete(std::move(out), false);
                return false;
            }
        }
        candidates = std::move(compatible);
        candidate_diags = std::move(compatible_diags);
    }

    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto diag = (i < candidate_diags.size()) ? candidate_diags[i] : nullptr;
        candidates[i].context_fit = evaluate_candidate_context_fit(
            diag, request, effective_tools, continue_final, out.signals);
    }

    std::vector<flm::route::Candidate> eligible;
    std::vector<flm::route::CandidateEvaluation> evals;
    std::string filter_err;
    int filter_status = 404;
    std::vector<std::string> filter_warnings;
    if (!flm::route::filter_candidates(out.signals, candidates, eligible, evals, filter_err,
                                       /*exclude_auto_ineligible=*/true, &filter_status, &filter_warnings,
                                       excluded_tags)) {
        out.error_json = openai_error_json({filter_status, "invalid_request_error", filter_err, "model", std::nullopt});
        on_complete(std::move(out), false);
        return false;
    }

    auto finish_sync = [&](AutoRouteOutcome o) -> bool {
        o.result = flm::route::select_route_from_eligible(
            o.signals, o.decision, eligible, std::move(evals),
            o.device_state, settings, o.decision_fallback_reason, std::move(filter_warnings));
        if (!o.result.ok) {
            o.error_json = openai_error_json({o.result.error_status, "invalid_request_error", o.result.error_message, "model", std::nullopt});
        }
        on_complete(std::move(o), false);
        return false;
    };

    if (earlier) {
        // A second choice, made while this request holds both devices: they are free for it.
        out.device_state.npu_busy = out.device_state.gpu_busy = out.device_state.exclusive_busy = false;
        out.decision = earlier->answer;
        out.decision_fallback_reason = earlier->fallback_reason;
        return finish_sync(std::move(out));
    }
    if (eligible.size() == 1) {
        out.decision_fallback_reason = "single_candidate";
        return finish_sync(std::move(out));
    }
    if (!flm::route::decision_can_change_winner(out.signals, eligible, out.device_state, settings)) {
        out.decision_fallback_reason = "winner_fixed";
        return finish_sync(std::move(out));
    }
    if (!this->decision_engine) {
        out.decision_fallback_reason = "no_decision_model";
        return finish_sync(std::move(out));
    }
    if (!this->decision_engine->reads_d3_requests()) {
        // the route asks d3 questions; a d1 checkpoint reads another schema
        out.decision_fallback_reason = "decision_model_not_d3";
        return finish_sync(std::move(out));
    }
    if (cancellation_token && cancellation_token->cancelled()) {
        out.decision_fallback_reason = "cancelled";
        return finish_sync(std::move(out));
    }

    const bool acquired = route_hooks_.try_acquire_decision_turn
        ? route_hooks_.try_acquire_decision_turn() : true;
    if (!acquired) {
        if (route_hooks_.busy_state) {
            const auto busy = route_hooks_.busy_state();
            out.device_state.npu_busy = busy.npu;
            out.device_state.gpu_busy = busy.gpu;
            out.device_state.exclusive_busy = busy.exclusive;
        }
        out.decision_fallback_reason = (out.device_state.npu_busy && !out.device_state.gpu_busy) ? "npu_busy"
            : (out.device_state.gpu_busy && !out.device_state.npu_busy) ? "gpu_busy" : "accelerator_busy";
        return finish_sync(std::move(out));
    }

    // Own the exclusive decision grant immediately via AcceleratorRequestCompletionGuard before
    // building the payload, allocating callbacks/tasks, or posting so no throw, cancel, failed
    // post, or shutdown can leak the lease.
    AcceleratorRequestCompletionGuard acquire_guard(route_hooks_.release_decision_turn);

    const std::string d3_payload = flm::route::build_d3_request(
        flm::route::build_d3_state(request.at("messages"), settings.max_d3_state_tokens)).dump();

    auto lease_guard = std::make_shared<AcceleratorRequestCompletionGuard>(std::move(acquire_guard));
    auto done_sp = std::make_shared<std::function<void(AutoRouteOutcome, bool)>>(std::move(on_complete));
    auto run_d3_and_finish = [self = weak_from_this(), this, settings, d3_payload,
                              cancellation_token, lease_guard,
                              out = std::move(out), eligible = std::move(eligible),
                              evals = std::move(evals), filter_warnings = std::move(filter_warnings),
                              done_sp](bool is_async) mutable {
        auto keep_alive = self.lock();
        if (cancellation_token && cancellation_token->cancelled()) {
            lease_guard->complete();
            out.decision_fallback_reason = "cancelled";
        } else {
            const auto t0 = std::chrono::steady_clock::now();
            try {
                DecisionReply reply = this->decision_engine->system_one(d3_payload);
                out.decision_elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (out.decision_elapsed_ms > settings.decision_budget_ms) {
                    out.decision_fallback_reason = "d3_budget_exceeded";
                } else {
                    flm::route::DecisionAnswer parsed;
                    std::string parse_reason;
                    if (flm::route::parse_d3_decision(reply.status, reply.body, settings.background_threshold,
                                                      parsed, parse_reason)) {
                        out.decision = parsed;
                    } else {
                        out.decision_fallback_reason = std::move(parse_reason);
                    }
                }
            } catch (const std::exception&) {
                out.decision_fallback_reason = "d3_exception";
            }
            // Always release the exclusive decision lease BEFORE chat admission begins.
            lease_guard->complete();
        }
        out.result = flm::route::select_route_from_eligible(
            out.signals, out.decision, eligible, std::move(evals),
            out.device_state, settings, out.decision_fallback_reason, std::move(filter_warnings));
        if (!out.result.ok) {
            out.error_json = openai_error_json({out.result.error_status, "invalid_request_error", out.result.error_message, "model", std::nullopt});
        }
        (*done_sp)(std::move(out), is_async);
    };

    if (route_hooks_.post_decision_work) {
        auto task = std::make_shared<decltype(run_d3_and_finish)>(std::move(run_d3_and_finish));
        if (route_hooks_.post_decision_work([task] { (*task)(true); })) {
            return true;
        }
        // Server is stopping; release lease cleanly and notify caller without invoking d3.
        lease_guard->complete();
        AutoRouteOutcome stop_out;
        stop_out.error_json = openai_error_json({503, "service_unavailable_error", "Server is shutting down.", "", std::nullopt});
        (*done_sp)(std::move(stop_out), false);
        return false;
    }

    run_d3_and_finish(false);
    return false;
}

bool RestHandler::prepare_auto_request(
    AutoPrepareState state,
    const std::shared_ptr<CancellationToken>& cancellation_token,
    std::function<void(std::optional<json>, bool)> done,
    const AutoDecision* earlier) {
    state.auto_routed = false;
    state.preflighted = false;
    state.routed_rule.clear();
    state.warning_header.clear();
    state.effort_param = "reasoning_effort";
    state.wire_stream = false;
    state.show_local_thinking = true;
    state.thinking_budget = 0;

    if (!auto_model_enabled || !state.body.is_object()) {
        done(std::nullopt, false);
        return false;
    }
    const auto model_it = state.body.find("model");
    if (model_it == state.body.end() || !model_it->is_string() || model_it->get_ref<const std::string&>() != "auto") {
        done(std::nullopt, false);
        return false;
    }

    auto format_warnings = [](const std::vector<std::string>& warnings) {
        std::string joined;
        for (std::size_t i = 0; i < warnings.size(); ++i) {
            if (i > 0) joined += "; ";
            joined += warnings[i];
        }
        return joined;
    };

    // This choice is made before the request waits for its turn, and the cached tokens of a turn that is running
    // are counted only when it ends. So the client's body is kept, to choose again if the model chosen here is not
    // loaded when this request gets its turn.
    std::function<void(const AutoRouteOutcome&)> keep_for_second_choice = [](const AutoRouteOutcome&) {};
    if (!earlier) {
        auto original = std::make_shared<json>(state.body);
        keep_for_second_choice = [this, state, original](const AutoRouteOutcome& first) {
            state.choose_again = [this, state, original,
                                  kept = AutoDecision{first.decision, first.decision_fallback_reason}]()
                -> std::optional<json> {
                if (chat_is_loaded(state.body, state.route_path == "/v1/chat/completions")) return std::nullopt;
                header_print("FLM", "Auto chooses again: " << state.body.at("model").get<std::string>()
                             << " is not loaded");
                state.body = std::move(*original);
                std::optional<json> error;
                prepare_auto_request(state, nullptr,
                                     [&error](std::optional<json> e, bool) { error = std::move(e); }, &kept);
                return error;
            };
        };
    }

    if (state.route_path == "/v1/messages") {
        decltype(flm::anthropic::convert(state.body)) converted;
        try {
            converted = flm::anthropic::convert(state.body);
        } catch (const flm::anthropic::request_error& e) {
            done(flm::error_model::make_error(400, e.what()), false);
            return false;
        }
        const bool client_stream = converted.chat.value("stream", false);
        const bool show_thinking = converted.show_local_thinking;
        const int requested_budget = converted.thinking_budget;

        if (!has_value(converted.chat, "messages") || !converted.chat.at("messages").is_array() ||
            converted.chat.at("messages").empty()) {
            done(openai_error_json({400, "invalid_request_error", "'messages' is required and must be a non-empty array",
                                    "messages", std::nullopt}), false);
            return false;
        }
        if (auto media_err = validate_auto_media_shape(converted.chat.at("messages"), /*use_source_paths=*/true)) {
            done(openai_error_json(*media_err), false);
            return false;
        }

        json effective_tools = value_or(converted.chat, "tools", json::array());
        if (!effective_tools.is_array()) effective_tools = json::array();
        chat_constraint_request constraint;
        std::string constraint_err;
        if (!chat_constraint_request_from_openai(converted.chat, effective_tools, constraint, constraint_err)) {
            done(openai_error_json({400, "invalid_request_error", constraint_err, "", std::nullopt}), false);
            return false;
        }
        if (constraint.tool_choice == chat_tool_choice::NONE) effective_tools = json::array();
        const bool continue_final = converted.chat.value("continue_final_message", false);

        auto converted_sp = std::make_shared<json>(std::move(converted.chat));
        return evaluate_auto_route(
            *converted_sp, effective_tools, continue_final, "reasoning_effort", cancellation_token,
            [state, converted_sp, client_stream, show_thinking, requested_budget, format_warnings,
             keep_for_second_choice, done = std::move(done)](AutoRouteOutcome outcome, bool is_async) {
                if (outcome.error_json) {
                    done(std::move(outcome.error_json), is_async);
                    return;
                }
                keep_for_second_choice(outcome);
                state.auto_routed = true;
                state.routed_rule = outcome.result.rule;
                state.warning_header = format_warnings(outcome.result.warnings);
                state.wire_stream = client_stream;
                state.show_local_thinking = show_thinking;
                state.thinking_budget = outcome.result.thinking_budget_degraded ? 0 : requested_budget;
                (*converted_sp)["model"] = outcome.result.model;
                (*converted_sp)["stream"] = true;  // capture block order in JSON as well as SSE
                state.body = std::move(*converted_sp);
                header_print("FLM", "Auto-routed /v1/messages request -> " << outcome.result.model
                             << " (rule=" << state.routed_rule << ")");
                if (!state.warning_header.empty()) {
                    header_print("WARNING", "Auto routing notice: " << state.warning_header);
                }
                done(std::nullopt, is_async);
            },
            /*needs_manual_thinking_budget=*/requested_budget > 0, earlier);
    }

    if (state.route_path == "/v1/responses") {
        json converted_chat;
        try {
            converted_chat = flm::responses::to_chat_request(state.body);
        } catch (const flm::responses::request_error& e) {
            done(openai_error_json({400, "invalid_request_error", e.what(), e.param, std::nullopt}), false);
            return false;
        }
        // Preserve the client's actual wire stream setting for routing signals (to_chat_request sets stream=true internally).
        const bool client_stream = state.body.contains("stream") && state.body["stream"].is_boolean() &&
                                   state.body["stream"].get<bool>();
        converted_chat["stream"] = client_stream;

        if (!has_value(converted_chat, "messages") || !converted_chat.at("messages").is_array() ||
            converted_chat.at("messages").empty()) {
            done(openai_error_json({400, "invalid_request_error", "'messages' is required and must be a non-empty array",
                                    "messages", std::nullopt}), false);
            return false;
        }
        if (auto media_err = validate_auto_media_shape(converted_chat.at("messages"), /*use_source_paths=*/true)) {
            done(openai_error_json(*media_err), false);
            return false;
        }

        json effective_tools = value_or(converted_chat, "tools", json::array());
        if (!effective_tools.is_array()) effective_tools = json::array();
        chat_constraint_request constraint;
        std::string constraint_err;
        if (!chat_constraint_request_from_openai(converted_chat, effective_tools, constraint, constraint_err)) {
            done(openai_error_json({400, "invalid_request_error", constraint_err, "", std::nullopt}), false);
            return false;
        }
        if (constraint.tool_choice == chat_tool_choice::NONE) effective_tools = json::array();
        const bool continue_final = converted_chat.value("continue_final_message", false);

        return evaluate_auto_route(
            converted_chat, effective_tools, continue_final, "reasoning_effort", cancellation_token,
            [state, format_warnings, keep_for_second_choice,
             done = std::move(done)](AutoRouteOutcome outcome, bool is_async) {
                if (outcome.error_json) {
                    done(std::move(outcome.error_json), is_async);
                    return;
                }
                keep_for_second_choice(outcome);
                state.auto_routed = true;
                state.routed_rule = outcome.result.rule;
                state.warning_header = format_warnings(outcome.result.warnings);
                // Keep original Responses JSON shape for flm::responses::sink; only rewrite model.
                state.body["model"] = outcome.result.model;
                header_print("FLM", "Auto-routed /v1/responses request -> " << outcome.result.model
                             << " (rule=" << state.routed_rule << ")");
                if (!state.warning_header.empty()) {
                    header_print("WARNING", "Auto routing notice: " << state.warning_header);
                }
                done(std::nullopt, is_async);
            },
            /*needs_manual_thinking_budget=*/false, earlier);
    }

    ChatPreflight preflight;
    if (auto err = preflight_openai_chat(state.body, preflight, /*routing=*/true, /*auto_media=*/true)) {
        done(openai_error_json(*err), false);
        return false;
    }
    state.effort_param = preflight.effort_param;
    state.preflighted = true;

    return evaluate_auto_route(
        state.body, preflight.tools, preflight.continue_final, preflight.effort_param, cancellation_token,
        [state, format_warnings, keep_for_second_choice,
         done = std::move(done)](AutoRouteOutcome outcome, bool is_async) {
            if (outcome.error_json) {
                done(std::move(outcome.error_json), is_async);
                return;
            }
            keep_for_second_choice(outcome);
            state.auto_routed = true;
            state.routed_rule = outcome.result.rule;
            state.warning_header = format_warnings(outcome.result.warnings);
            state.body["model"] = outcome.result.model;
            header_print("FLM", "Auto-routed chat request -> " << outcome.result.model
                         << " (rule=" << state.routed_rule << ")");
            if (!state.warning_header.empty()) {
                header_print("WARNING", "Auto routing notice: " << state.warning_header);
            }
            done(std::nullopt, is_async);
        },
        /*needs_manual_thinking_budget=*/false, earlier);
}

void RestHandler::handle_openai_route(const json& raw_request,
                                      std::function<void(const json&)> send_response,
                                      std::shared_ptr<CancellationToken> cancellation_token) {
    try {
        json request = raw_request;
        // Only exact model "auto" runs semantic routing/d3; omitted, null, and "model-faker"
        // preview the current default resident model using Chat's model resolution rules.
        const bool is_auto_preview = request.is_object() && has_value(request, "model") &&
            request.at("model").is_string() && request.at("model").get_ref<const std::string&>() == "auto";
        ChatPreflight preflight;
        if (auto err = preflight_openai_chat(request, preflight, /*routing=*/true, /*auto_media=*/is_auto_preview)) {
            send_response(openai_error_json(*err));
            return;
        }

        const std::string decision_tag = this->decision_engine ? this->decision_engine->model_tag() : std::string();
        auto build_device_state_json = [decision_tag](const flm::route::DeviceState& ds) {
            return json{
                {"npu_busy", ds.npu_busy},
                {"gpu_busy", ds.gpu_busy},
                {"exclusive_busy", ds.exclusive_busy},
                {"warm_npu", ds.warm_npu_tag.empty() ? json(nullptr) : json(ds.warm_npu_tag)},
                {"warm_gpu", ds.warm_gpu_tag.empty() ? json(nullptr) : json(ds.warm_gpu_tag)},
                {"default_model", ds.default_tag.empty() ? json(nullptr) : json(ds.default_tag)},
                {"decision_model", decision_tag.empty() ? json(nullptr) : json(decision_tag)},
            };
        };
        if (!is_auto_preview) {
            auto locked_current_chat_tag = [this]() {
                std::lock_guard lock(model_info_mutex);
                return current_chat_tag();
            };
            bool used_default = !has_value(request, "model");
            std::string requested = used_default
                ? locked_current_chat_tag()
                : request.at("model").get<std::string>();
            if (requested == "model-faker") {
                used_default = true;
                requested = locked_current_chat_tag();
            }
            if (requested == "model-faker") {
                send_response(openai_error_json(model_load_failed_error(requested, "")));
                return;
            }
            if (auto err = chat_model_error(requested)) {
                send_response(*err);
                return;
            }
            const std::string canon = supported_models.rectify_model_tag(requested);
            const auto info = supported_models.get_model_info(canon).second;
            std::string err_msg, err_param;
            if (!catalog_family_checks(request, info, preflight.effort_param, err_msg, err_param)) {
                send_response(openai_error_json({400, "invalid_request_error", err_msg, err_param, std::nullopt}));
                return;
            }
            const std::string request_backend = value_or(request, "backend", std::string());
            flm::backend::BackendSelection sel;
            try {
                sel = flm::backend::resolve_model_backend(info, request_backend.empty() ? backend : request_backend);
            } catch (const std::exception& e) {
                send_response(openai_error_json({400, "invalid_request_error", e.what(), "backend", std::nullopt}));
                return;
            }
            if (auto err = tool_image_error(flm::chat::tool_image_request(request.at("messages")), tool_image_layout(info, sel))) {
                send_response(openai_error_json(*err));
                return;
            }
            bool ready = false;
            try {
                ready = downloader.is_model_downloaded(canon, /*sub_process_mode=*/true, /*fast_check=*/true) ==
                        ModelDownloader::ModelStatus::Ready;
            } catch (const std::exception&) {
                ready = false;
            }
            if (!ready) {
                send_response(openai_error_json({
                    404, "invalid_request_error",
                    "Model '" + canon + "' is not installed locally; preview never downloads models.",
                    "model", std::nullopt
                }));
                return;
            }
            flm::route::DeviceState dev;
            collect_device_state(dev);
            auto signals = flm::route::extract_request_signals(request, !preflight.tools.empty());
            // Keep named/default preview eligibility on baseline prompt-only estimated semantics (WP-57 scope is `model: "auto"`).
            signals.requested_output_tokens.reset();
            const auto caps = model_list::capabilities_of(info, ctx_length);
            const std::string family = info.contains("details") && info["details"].is_object()
                ? info["details"].value("family", std::string()) : std::string();
            const auto traits = flm::backend::BackendRegistry::instance().traits(family, sel.backend, sel.provider);
            const std::string device = std::string(flm::backend::device_class_for_backend(traits, sel.backend));
            bool warm = false;
            {
                std::lock_guard lock(model_info_mutex);
                for (const auto& rec : chat_models) {
                    if (rec && rec->tag == canon &&
                        rec->selection.backend == sel.backend &&
                        rec->selection.provider == sel.provider) {
                        warm = true;
                        break;
                    }
                }
            }
            flm::route::Candidate cand;
            cand.tag = canon;
            cand.backend = sel.backend;
            cand.provider = sel.provider;
            cand.device = device;
            cand.parameter_size_raw = info.value("details", nlohmann::json::object()).value("parameter_size", std::string());
            cand.parameter_size_b = flm::route::parse_parameter_size(cand.parameter_size_raw);
            cand.completion = flm::route::allows_direct_chat_model(caps.completion, family);
            cand.tools = caps.tools;
            cand.vision = caps.vision;
            cand.tool_images = tool_image_layout(info, sel);
            cand.supports_raw_image = flm::route::model_family_supports_raw_image(family);
            cand.audio = caps.audio;
            cand.thinking = caps.thinking;
            cand.single_turn = flm::is_single_turn(info);
            cand.context_length = caps.context_length;
            cand.installed = true;
            cand.warm = warm;

            std::vector<flm::route::Candidate> eligible;
            std::vector<flm::route::CandidateEvaluation> evals;
            std::string filter_err;
            if (!flm::route::filter_candidates(signals, {cand}, eligible, evals, filter_err)) {
                send_response(openai_error_json({400, "invalid_request_error", filter_err, "model", std::nullopt}));
                return;
            }

            const char* preview_rule = used_default ? "default" : "explicit";
            const char* preview_reason = used_default ? "default_model" : "explicit_model";
            json reply = {
                {"model", canon},
                {"rule", preview_rule},
                {"reasons", json::array({preview_reason})},
                {"signals", {
                    {"has_image", signals.has_image},
                    {"has_audio", signals.has_audio},
                    {"has_tools", signals.has_tools},
                    {"stream", signals.stream},
                    {"has_system", signals.has_system},
                    {"estimated_prompt_tokens", signals.estimated_prompt_tokens},
                    {"prompt_tokens_exact", signals.prompt_tokens_exact},
                    {"decision_fallback_reason", preview_reason},
                }},
                {"decision", nullptr},
                {"candidates", json::array({{
                    {"id", canon},
                    {"device", device},
                    {"backend", sel.backend},
                    {"parameter_size", cand.parameter_size_raw},
                    {"context_length", caps.context_length},
                    {"warm", warm},
                    {"eligible", true},
                }})},
                {"device_state", build_device_state_json(dev)},
            };
            send_response(reply);
            return;
        }

        // Keep the outer send_response valid in case evaluate_auto_route throws synchronously before invoking the callback.
        evaluate_auto_route(
            request, preflight.tools, preflight.continue_final, preflight.effort_param, cancellation_token,
            [send_response, decision_tag,
             build_device_state_json = std::move(build_device_state_json)](AutoRouteOutcome outcome, bool) {
                if (outcome.error_json) {
                    send_response(*outcome.error_json);
                    return;
                }

                json cands_json = json::array();
                for (const auto& ev : outcome.result.evaluations) {
                    cands_json.push_back(candidate_evaluation_to_json(ev));
                }
                json decision_json = nullptr;
                if (outcome.decision.has_value()) {
                    decision_json = {
                        {"model", decision_tag},
                        {"difficulty", flm::route::difficulty_to_string(outcome.decision->difficulty)},
                        {"difficulty_confidence", outcome.decision->difficulty_confidence},
                        {"background", outcome.decision->background},
                        {"background_score", outcome.decision->background_score},
                        {"elapsed_ms", outcome.decision_elapsed_ms},
                    };
                }
                json reply = {
                    {"model", outcome.result.model},
                    {"rule", outcome.result.rule},
                    {"reasons", outcome.result.reasons},
                    {"warnings", outcome.result.warnings},
                    {"signals", {
                        {"has_image", outcome.signals.has_image},
                        {"has_audio", outcome.signals.has_audio},
                        {"has_tools", outcome.signals.has_tools},
                        {"stream", outcome.signals.stream},
                        {"has_system", outcome.signals.has_system},
                        {"estimated_prompt_tokens", outcome.signals.estimated_prompt_tokens},
                        {"prompt_tokens_exact", outcome.signals.prompt_tokens_exact},
                        {"decision_fallback_reason", outcome.decision_fallback_reason.empty()
                            ? json(nullptr) : json(outcome.decision_fallback_reason)},
                    }},
                    {"decision", std::move(decision_json)},
                    {"candidates", std::move(cands_json)},
                    {"device_state", build_device_state_json(outcome.device_state)},
                };
                send_response(reply);
            });
    } catch (const std::exception& e) {
        send_response(ExceptionResponse(e));
    }
}

///@brief Handle the openai chat completion request
///@param request the request
///@param send_response the send response
///@param send_streaming_response the send streaming response
void RestHandler::handle_openai_chat_completion(json request,
                                               std::function<void(const json&)> send_response,
                                               StreamResponseCallback send_streaming_response,
                                               std::shared_ptr<CancellationToken> cancellation_token, Target target,
                                               bool auto_routed, bool preflighted,
                                               const std::string& preflight_effort_param,
                                               std::function<void()> on_before_begin,
                                               bool batched) {
    openai_chat_sink sink(send_response, send_streaming_response, stream_include_usage(request));
    std::string effort_param = preflight_effort_param.empty() ? std::string("reasoning_effort") : preflight_effort_param;
    const bool batch = has_value(request, "batch_messages");
    if (batch && !preflighted) {
        // Its conversations are in `batch_messages`, so the preflight, which wants `messages`, is not for it:
        // the checks of the preflight that apply to a batch are these two, run_chat_batch does the rest.
        std::string error;
        if (!normalize_chat_reasoning(request, effort_param, error)) {
            sink.on_error({400, "invalid_request_error", error, effort_param, std::nullopt});
            return;
        }
        if (auto invalid = flm::openai::validate_generation_params(request, /*chat=*/true)) {
            send_response(*invalid);
            return;
        }
    } else if (!preflighted) {
        ChatPreflight preflight;
        if (auto err = preflight_openai_chat(request, preflight)) {
            sink.on_error(*err);
            return;
        }
        effort_param = preflight.effort_param;
    }

    // Q3: Reject known non-chat models (!caps.completion) at the Chat boundary (on or off),
    // including omitted/null model and internal "model-faker" sentinel resolving to a warm non-chat default.
    std::string resolved_model = has_value(request, "model")
        ? request.at("model").get<std::string>() : current_chat_tag();
    if (resolved_model == "model-faker") {
        resolved_model = current_chat_tag();
    }
    if (auto err = chat_model_error(resolved_model)) {
        const auto& body = err->at("error");
        sink.on_error({body.at("code").get<int>(), body.at("type").get<std::string>(),
                       body.at("message").get<std::string>(),
                       body.at("param").is_string() ? body.at("param").get<std::string>() : std::string(),
                       std::nullopt});
        return;
    }

    if (batch) {
        run_chat_batch(request, send_response, cancellation_token, effort_param);
        return;
    }
    flm_prof::point("rest.chat_begin");
    run_chat_turn(request, sink, cancellation_token, /*discard_failed_stream_tail=*/true, effort_param, 0, false,
                  target, /*allow_pull=*/!auto_routed, /*report_canonical_tag=*/auto_routed, on_before_begin, batched);
}

/// \brief Validate and resolve `reasoning_effort` for a Chat Completions request.
/// \note Inkling-2 accepts all seven OpenAI levels verbatim plus numeric strings in [0, 0.99];
///       Muse Glimmer gets the seven levels verbatim (its frontend maps them onto low..xhigh);
///       gpt-oss cannot turn reasoning off, so "none" gets its lowest level, "low";
///       Hy-Memory also takes its own "no_think"; every other model receives the four
///       canonical FLM levels.
static bool resolve_chat_reasoning_effort(const json& request, bool is_inkling, bool is_gpt_oss,
                                          bool is_hy_memory, std::optional<std::string>& resolved_effort,
                                          std::string& error, bool is_muse) {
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
    if (is_inkling || is_muse) {
        resolved_effort = request.at("reasoning_effort").get<std::string>();
        return true;
    }
    // gpt-oss always reasons: "none" (also reasoning.enabled false, Anthropic thinking disabled) gets the
    // least reasoning it has, as "minimal" does, rather than refusing a valid request.
    if (is_gpt_oss && *canonical == "none") {
        canonical = "low";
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
    if (!host || !host->public_diagnostics) return make_error(501, "Prompt diagnostics are not supported for this frontend", "model");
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
        if (has_value(message, "images") || has_value(message, "audios") || has_value(message, "videos"))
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
    if (!resolve_chat_reasoning_effort(request, false, false, false, effort, error))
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
                                            StreamResponseCallback stream, std::shared_ptr<CancellationToken> cancel,
                                            Target target, bool auto_routed,
                                            std::function<void()> on_before_begin,
                                            bool wire_stream, bool show_local_thinking, int thinking_budget) {
    try {
        if (auto_routed) {
            flm::anthropic::sink sink(send, std::move(stream), wire_stream, show_local_thinking);
            run_chat_turn(request, sink, std::move(cancel), /*discard_failed_stream_tail=*/true,
                          "reasoning_effort", thinking_budget, true, target,
                          /*allow_pull=*/false, /*report_canonical_tag=*/true, on_before_begin);
            return;
        }
        auto converted = flm::anthropic::convert(request);
        if (!converted.first_image.empty()) {
            std::string tag = converted.chat.at("model");
            tag = tag == "model-faker" ? current_chat_tag() : supported_models.rectify_model_tag(tag);
            // Tool-image validation below names the source data rather than the enclosing block.
            if (flm::chat::tool_image_request(converted.chat.at("messages")).image.empty() &&
                supported_models.is_model_supported(tag) &&
                !model_list::capabilities_of(supported_models.get_model_info(tag).second).vision) {
                throw flm::anthropic::request_error(converted.first_image, "this model does not accept images");
            }
        }
        const bool non_auto_wire_stream = converted.chat.value("stream", false);
        converted.chat["stream"] = true; // capture block order in JSON as well as SSE
        flm::anthropic::sink sink(send, std::move(stream), non_auto_wire_stream, converted.show_local_thinking);
        run_chat_turn(converted.chat, sink, std::move(cancel), /*discard_failed_stream_tail=*/true,
                      "reasoning_effort", converted.thinking_budget, true, target);
    } catch (const flm::anthropic::request_error& e) {
        send(flm::error_model::make_error(400, e.what()));
    }
}

void RestHandler::handle_openai_responses(const json& request,
                                         std::function<void(const json&)> send_response,
                                         StreamResponseCallback send_streaming_response,
                                         std::shared_ptr<CancellationToken> cancellation_token,
                                         Target target, bool auto_routed,
                                         std::function<void()> on_before_begin) {
    flm::responses::sink sink(request, std::move(send_response), std::move(send_streaming_response));
    try {
        run_chat_turn(flm::responses::to_chat_request(request), sink, cancellation_token,
                      /*discard_failed_stream_tail=*/false, "reasoning_effort", 0, true, target,
                      /*allow_pull=*/!auto_routed, /*report_canonical_tag=*/auto_routed, on_before_begin);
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
void RestHandler::run_chat_turn(const json& request, chat_sink& protocol_sink,
                                std::shared_ptr<CancellationToken> cancellation_token,
                                bool discard_failed_stream_tail, const std::string& effort_param,
                                int thinking_budget, bool use_source_paths, Target target,
                                bool allow_pull, bool report_canonical_tag,
                                const std::function<void()>& on_before_begin, bool batched) {
    failed_turn_closes sink(protocol_sink, cancellation_token);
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
        std::string model = has_value(request, "model") ? request.at("model").get<std::string>() : current_chat_tag();
        const std::string request_backend = value_or(request, "backend", std::string());
        bool stream = value_or(request, "stream", false);
        const auto budget = flm::openai::output_budget(request);
        const int length_limit = flm::openai::resolve_length_limit(budget);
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
        if (auto error = generation_model_error(model, /*supports_auto_hint=*/true)) {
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
        bool pre_is_muse = false;
        bool pre_reads_template_think = false;
        if (model == "model-faker") {
            auto* current = chat_models[last_chat] ? chat_models[last_chat]->engine.get() : nullptr;
            pre_is_inkling = dynamic_cast<Inkling2*>(current) != nullptr;
            pre_is_gpt_oss = dynamic_cast<GPT_OSS*>(current) != nullptr;
            pre_is_hy_memory = dynamic_cast<HyMemory*>(current) != nullptr;
            pre_is_muse = dynamic_cast<MuseGlimmer*>(current) != nullptr;
            pre_reads_template_think = model_reads_template_think(current);
        } else {
            const auto info = supported_models.get_model_info(supported_models.rectify_model_tag(model)).second;
            const std::string family = info.contains("details") && info["details"].is_object()
                ? info["details"].value("family", std::string()) : std::string();
            pre_is_inkling = (family == "inkling-2" || family == "inkling-2-dflash2");
            pre_is_gpt_oss = (family == "gpt-oss");
            pre_is_hy_memory = (family == "hy-memory");
            pre_is_muse = (family == "muse-glimmer1.5" || family == "muse-glimmer1.5-dflash2");
            pre_reads_template_think = family_reads_template_think(family);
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
                                           effort_error, pre_is_muse)) {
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
        const auto tool_images = flm::chat::tool_image_request(current_messages, use_source_paths);
        if (!tool_images.image.empty()) {
            if (auto err = flm::chat::order_parallel_tool_results(current_messages, {}, true)) {
                bad_request(err->message, err->param);
                return;
            }
            const auto tag = model == "model-faker" ? current_chat_tag() : supported_models.rectify_model_tag(model);
            const auto info = supported_models.get_model_info(tag).second;
            try {
                const auto selected = model == "model-faker" ? chat_models[last_chat]->selection :
                    flm::backend::resolve_model_backend(info, request_backend.empty() ? backend : request_backend);
                if (auto err = tool_image_error(tool_images, tool_image_layout(info, selected))) {
                    sink.on_error(*err);
                    return;
                }
            } catch (const std::runtime_error& e) {
                bad_request(e.what(), "backend");
                return;
            }
        }

        auto load_start_time = time_utils::now();
        std::string refusal;
        int refusal_status = 0;
        ChatModel* chat = nullptr;
        std::optional<std::size_t> pending_last_chat;
        if (target == Target::exclusive) {
            chat = ensure_model_loaded(model, request_backend, &refusal, allow_pull, &refusal_status,
                                       /*promote_default=*/!report_canonical_tag);
            if (chat && report_canonical_tag) {
                std::lock_guard lock(model_info_mutex);
                for (std::size_t i = 0; i < chat_models.size(); ++i) {
                    if (chat_models[i].get() == chat) {
                        pending_last_chat = i;
                        break;
                    }
                }
            }
        } else {
            // Admission has pinned this slot until the handler unwinds. Verify the resident slot
            // still matches the requested tag/backend; promote immediately for eligible named
            // pinned requests (matching pre-WP-41 order) while keeping routed promotion deferred
            // until post-load validation passes.
            const std::size_t slot_idx = target == Target::gpu ? 1 : 0;
            std::lock_guard lock(model_info_mutex);
            ChatModel* candidate_chat = chat_models[slot_idx].get();
            if (candidate_chat) {
                const std::string expected_tag = model == "model-faker"
                    ? candidate_chat->tag : supported_models.rectify_model_tag(model);
                bool matches = (candidate_chat->tag == expected_tag);
                if (matches && model != "model-faker") {
                    const auto info = supported_models.get_model_info(expected_tag).second;
                    const auto sel = flm::backend::resolve_model_backend(
                        info, request_backend.empty() ? backend : request_backend);
                    matches = (sel.backend == candidate_chat->selection.backend &&
                               sel.provider == candidate_chat->selection.provider);
                }
                if (matches) {
                    chat = candidate_chat;
                    if (report_canonical_tag) {
                        pending_last_chat = slot_idx;
                    } else {
                        last_chat = slot_idx;
                    }
                } else {
                    refusal = "Pinned resident slot no longer matches requested model '" + expected_tag + "'.";
                }
            }
        }
        if (!chat) {
            if (refusal_status == 404 || refusal_status == 400) {
                sink.on_error({refusal_status, "invalid_request_error", refusal, "model", std::nullopt});
            } else {
                sink.on_error(model_load_failed_error(model, refusal));
            }
            return;
        }
        auto& auto_chat_engine = chat->engine;
        ResidencyStatsGuard stats_guard{this, chat, false, batched};
        if (!tool_images.image.empty()) {
            const auto info = supported_models.get_model_info(chat->tag).second;
            if (auto err = tool_image_error(tool_images, tool_image_layout(info, chat->selection))) {
                sink.on_error(*err);
                return;
            }
        }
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
        const bool is_muse = dynamic_cast<MuseGlimmer*>(auto_chat_engine.get()) != nullptr;
        if (!resolve_chat_reasoning_effort(request, is_inkling, is_gpt_oss, is_hy_memory, resolved_effort,
                                           effort_error, is_muse)) {
            bad_request(effort_error, effort_param);
            return;
        }

        // The Qwen spelling of think, honored by the Qwen3, Qwen3.5, MiniCPM5, Qwen4 and LFM3 packages (their
        // templates read enable_thinking); any other model keeps ignoring it. Refused here, before anything streams.
        std::optional<bool> nested_think;
        if (model_reads_template_think(auto_chat_engine.get())) {
            if (!read_template_think(nested_think)) return;
            if (nested_think.has_value() && !*nested_think) {
                constraint_request.allow_reasoning = false;
            }
        }
        // Qwen4's template variable is reasoning_effort itself: honor chat_template_kwargs.reasoning_effort when the
        // request sets no top-level effort
        if (dynamic_cast<Qwen4*>(auto_chat_engine.get()) != nullptr && !resolved_effort.has_value() &&
            request.contains("chat_template_kwargs") && request["chat_template_kwargs"].is_object() &&
            request["chat_template_kwargs"].contains("reasoning_effort")) {
            const json& value = request["chat_template_kwargs"]["reasoning_effort"];
            const std::string effort = value.is_string() ? value.get<std::string>() : std::string();
            if (effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
                bad_request("chat_template_kwargs.reasoning_effort must be 'off', 'low', 'high' or 'xhigh'",
                            "chat_template_kwargs.reasoning_effort");
                return;
            }
            resolved_effort = effort == "off" ? std::string("none") : effort;
            if (effort == "off") {
                constraint_request.allow_reasoning = false;
            }
        }
        // Muse Glimmer's is too (low / medium / high / xhigh): the same, the way llama-server takes it
        if (is_muse && !resolved_effort.has_value() && request.contains("chat_template_kwargs") &&
            request["chat_template_kwargs"].is_object() && request["chat_template_kwargs"].contains("reasoning_effort")) {
            const json& value = request["chat_template_kwargs"]["reasoning_effort"];
            const std::string effort = value.is_string() ? value.get<std::string>() : std::string();
            if (effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh") {
                bad_request("chat_template_kwargs.reasoning_effort must be 'low', 'medium', 'high' or 'xhigh'",
                            "chat_template_kwargs.reasoning_effort");
                return;
            }
            resolved_effort = effort;
        }

        // FLM_MINICPM_V_BATCH: this request shares the model with other batched ones. Everything it does with the
        // model up to handing its job over happens under the batch's host lock; the NPU thread does the rest.
        std::shared_ptr<minicpm_v_q80_batch::batcher> batch;
        std::unique_lock<std::mutex> batch_host_lock;
        std::shared_ptr<minicpm_v_q80_batch::job> batch_job;
        struct batch_job_wait {
            std::shared_ptr<minicpm_v_q80_batch::job>& job;
            // the shared lease ends when this handler returns: never before the NPU thread is done with the job
            ~batch_job_wait() {
                if (!job) return;
                job->abandoned.store(true);
                std::unique_lock<std::mutex> lock(job->mutex);
                job->cv.wait(lock, [this] { return job->done; });
            }
        } batch_job_waiter{batch_job};
        if (batched) {
            auto* model_q80 = dynamic_cast<MiniCPM_V_Q80*>(auto_chat_engine.get());
            if (model_q80 == nullptr) {
                sink.on_error({500, "server_error", "The batch path needs the MiniCPM-V-4.7 Q8_0 model", "", std::nullopt});
                return;
            }
            {
                std::lock_guard lock(chat->batch_mutex);
                if (!chat->batch) {
                    chat->batch = std::make_shared<minicpm_v_q80_batch::batcher>(
                        *model_q80, minicpm_v_batch_slots(),
                        [chat] { chat->prompt_cache.reset(); },
                        [this, chat](bool cleared) {
                            if (cleared && chat->engine) {
                                this->refresh_residency_stats(*chat, /*touch_activity=*/false);
                            } else {
                                chat->hot_context_tokens.store(0, std::memory_order_release);
                                chat->can_spill.store(false, std::memory_order_release);
                            }
                        });
                }
                batch = chat->batch;
            }
            batch_host_lock = batch->lock_host();
        }
        // the serial path's clears; a batched request never touches the engine, the NPU thread clears its slot
        auto drop_context = [&] {
            if (batched) return;
            auto_chat_engine->clear_context();
            chat->prompt_cache.reset();
        };
        auto drop_prompt_cache = [&] {
            if (!batched) chat->prompt_cache.reset();
        };
        auto context_length = [&] {
            if (batched) return batch_job ? batch_job->context_tokens : 0;
            return auto_chat_engine->get_current_context_length();
        };

        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/true, nested_think, resolved_effort);
        apply_sampling_request(*auto_chat_engine, request);

        std::vector<std::shared_ptr<const raw_rgb8_batch_t>> raw_rgb8;
        {
            const json validated_messages = std::move(current_messages);
            std::string norm_err, norm_param;
            if (!prepare_chat_messages_for_model(*auto_chat_engine, validated_messages, request.at("messages"),
                                                 chat->positional_tool_results, chat->active_tool_reasoning,
                                                 continue_final, this->raw_rgb8_limits, use_source_paths,
                                                 current_messages, &raw_rgb8, norm_err, norm_param)) {
                bad_request(norm_err, norm_param);
                return;
            }
        }

        // see if we can use prompt cache
        chat_meta_info_t meta_info;
        meta_info.thinking_budget = thinking_budget;
        bool can_use_prompt_cache = false;
        if (auto_chat_engine->single_turn) {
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
        else if (!batched) {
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
                // Defer clearing live KV until after insert() validates prompt + output capacity
                // so a rejected HTTP 400 request never destroys the resident conversation.
                header_print("FLM", "Prompt cache miss.");
                meta_info.clear_context_on_miss = true;
            }
        }

        if (chat->tag.starts_with("gemma4-it")) {
            current_messages = gemma4_tool_responses(current_messages);
        }

        // std::cout << "FLM current_messages: \n" << current_messages.dump(4) << std::endl;

        lm_uniform_input_t uniformed_input;
        uniformed_input.messages = current_messages;
        uniformed_input.raw_rgb8 = std::move(raw_rgb8);
        uniformed_input.tools = tools;
        uniformed_input.requested_max_new_tokens = budget;
        meta_info.requested_max_new_tokens = budget;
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
        if (batched && meta_info.constraint) {
            sink.on_error({500, "server_error", "The batch path cannot apply a decoding constraint", "", std::nullopt});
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
                end.context_tokens = context_length();
                end.context_capacity = auto_chat_engine->get_max_length();
            }
            end.prefix_cache = meta_info.prefix_cache.valid ? &meta_info.prefix_cache : nullptr;
            return end;
        };
        if (pending_last_chat.has_value()) {
            std::lock_guard lock(model_info_mutex);
            if (chat_models[*pending_last_chat].get() == chat) {
                last_chat = *pending_last_chat;
            }
        }
        // insert() and generate(), or the batch's: prepare under the host lock, then the NPU thread runs the job
        auto do_insert = [&]() -> bool {
            if (!batched) {
                return auto_chat_engine->insert(meta_info, uniformed_input, [&] { return cancellation_token->cancelled(); });
            }
            auto job = std::make_shared<minicpm_v_q80_batch::job>();
            {
                std::unique_lock<std::mutex> host = std::move(batch_host_lock);
                if (!static_cast<MiniCPM_V_Q80*>(auto_chat_engine.get())->batch_prepare(meta_info, uniformed_input, *job)) {
                    return false;
                }
            }
            job->length_limit = length_limit;
            minicpm_v_q80_batch::job* raw_job = job.get();
            job->is_cancelled = [cancellation_token, raw_job] {
                return cancellation_token->cancelled() || raw_job->abandoned.load();
            };
            batch_job = job;
            batch->submit(job);
            if (job->wait_admitted()) {
                meta_info.prefill_duration = job->prefill_ns;
                return true;
            }
            std::lock_guard lock(job->mutex);
            if (job->reason == CANCEL_DETECTED) {
                meta_info.stop_reason = CANCEL_DETECTED;
                return false;
            }
            if (job->error_session_cleared) {
                throw ModelRequestError(job->error_code, true, job->error_message);
            }
            meta_info.stop_reason = ERROR_DETECTED;
            meta_info.error_message = job->error_message;
            meta_info.error_code = job->error_code;
            return false;
        };
        auto do_generate = [&](std::ostream& os) -> std::string {
            if (!batched) {
                return auto_chat_engine->generate(meta_info, length_limit, os, [&] { return cancellation_token->cancelled(); });
            }
            std::string result, text;
            std::vector<int> ids;
            while (batch_job->take(ids)) {
                for (int id : ids) {
                    if (!batch->text(id, text)) continue;
                    os << text << std::flush;
                    result += text;
                }
                ids.clear();
            }
            std::lock_guard lock(batch_job->mutex);
            if (batch_job->error_code != 0) {
                throw ModelRequestError(batch_job->error_code, batch_job->error_session_cleared, batch_job->error_message);
            }
            meta_info.stop_reason = batch_job->reason;
            meta_info.generated_tokens = batch_job->generated_tokens;
            meta_info.decoding_duration = batch_job->decode_ns;
            return result;
        };
        const std::string& reply_model = report_canonical_tag ? chat->tag : model;
        if (stream){
            if (on_before_begin) on_before_begin();
            sink.on_begin({reply_model, true});
            // declared first, so it outlives the stream whose flush hook reads it
            std::unique_ptr<chat_logprobs_aligner> logprobs;
            bool generating = false;
            chat_turn_ostream ostream(spec, parse_options, sink);  // parses the text, the sink gets the deltas

            header_print("FLM", "Start prefill...");
            try {
                bool success = do_insert();
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        sink.on_end(turn_end(ostream.finish(), false));
                        drop_context();
                        return;
                    }

                    sink.on_error(prefill_failed_error(meta_info));
                    drop_context();
                    return;
                }
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    drop_context();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                drop_context();
                return;
            }
            chat_turn_start start;
            start.prompt_tokens = meta_info.prompt_tokens;
            start.cached_prompt_tokens = meta_info.cached_prompt_tokens;
            try {
                std::function<void(const std::string&)> on_flush;
                if (meta_info.logprobs_top_n >= 0) {
                    // each flush is placed before the parser sees it, so a content delta finds its tokens
                    logprobs = std::make_unique<chat_logprobs_aligner>(auto_chat_engine.get(), meta_info.logprobs);
                    start.content_logprobs = [&logprobs](const std::string& content) { return logprobs->take_content(content); };
                    on_flush = [&logprobs](const std::string& written) { logprobs->on_flush(written); };
                }
                // Opt-in hardware-test evidence at the producer, before SSE parsing/writes.
                // Record no text. With the hook off, ordinary streams still buffer no extra copy.
                static const bool trace_decode = flm::log_privacy::env_switch_on("FLM_TEST_TRACE_DECODE");
                if (trace_decode) {
                    on_flush = [&, next = std::move(on_flush)](const std::string& written) {
                        if (generating && !written.empty()) {
                            const auto now = std::chrono::steady_clock::now().time_since_epoch();
                            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
                            std::fprintf(stderr, "\nflm.test_decode model=%s us=%lld\n", chat->tag.c_str(), static_cast<long long>(us));
                        }
                        if (next) next(written);
                    };
                }
                ostream.start(output_prefill(), std::move(on_flush));
                stats_guard.touched = true;
                sink.on_start(start);
                header_print("FLM", "Start generating...");
                generating = true;
                do_generate(ostream);
                generating = false;
                if (trace_decode) {
                    std::fprintf(stderr, "\nflm.test_decode_end model=%s tokens=%d cancelled=%d\n", chat->tag.c_str(),
                                 static_cast<int>(meta_info.generated_tokens), meta_info.stop_reason == CANCEL_DETECTED);
                }
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) drop_prompt_cache();
                return;
            } catch (const std::exception& e) {
                drop_context();
                sink.on_error(engine_exception_error(e));
                return;
            }
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                drop_prompt_cache();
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
            log_request_summary(meta_info, context_length(), auto_chat_engine->get_max_length());
        }
        else {
            if (on_before_begin) on_before_begin();
            sink.on_begin({reply_model, false});
            nullstream nstream;
            // with logprobs the text is still dropped, but each token is placed as it is written
            std::unique_ptr<chat_logprobs_ostream> lstream;
            if (meta_info.logprobs_top_n >= 0) {
                lstream = std::make_unique<chat_logprobs_ostream>(auto_chat_engine.get(), meta_info.logprobs);
            }
            std::ostream& out = lstream ? static_cast<std::ostream&>(*lstream) : nstream;
            std::string response_text;
            header_print("FLM", "Start prefill...");
            flm_prof::point("rest.pre_insert");
            const auto prof_insert_start = flm_prof::now();
            try {
                bool success = do_insert();
                flm_prof::since("rest.insert", prof_insert_start);
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || cancellation_token->cancelled()) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        const chat_msg no_message;  // end.message points at it
                        sink.on_end(turn_end(no_message, false));
                        drop_context();
                        return;
                    }
                    sink.on_error(prefill_failed_error(meta_info));
                    drop_context();
                    return;
                }
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    drop_context();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                drop_context();
                return;
            }
            chat_turn_start start;
            start.prompt_tokens = meta_info.prompt_tokens;
            start.cached_prompt_tokens = meta_info.cached_prompt_tokens;
            if (lstream) {
                start.content_logprobs = [&lstream](const std::string& content) { return lstream->aligner().take_content(content); };
            }
            stats_guard.touched = true;
            sink.on_start(start);
            header_print("FLM", "Start generating...");
            const auto prof_generate_start = flm_prof::now();
            try {
                response_text = do_generate(out);
                out.flush();
                flm_prof::since("rest.generate", prof_generate_start);
            } catch (const ModelRequestError& error) {
                sink.on_error(model_error(error));
                if (error.session_cleared()) {
                    drop_context();
                }
                return;
            } catch (const std::exception& e) {
                sink.on_error(engine_exception_error(e));
                drop_context();
                return;
            }
            // A character the generation stopped partway through can never be finished
            const auto prof_finish_start = flm_prof::now();
            response_text = sanitize_utf8(response_text);
            chat_msg message = chat_parse(spec, output_prefill() + response_text, false, parse_options);
            for (chat_tool_call& call : message.tool_calls) {
                call.id = chat_new_tool_call_id();
            }
            const chat_turn_end end = turn_end(message, true);
            if (meta_info.stop_reason == CANCEL_DETECTED) {
                header_print("❌ ", "Generation Cancelled!");
                drop_prompt_cache();
            }
            log_request_summary(meta_info, context_length(), auto_chat_engine->get_max_length());
            sink.on_end(end);
            flm_prof::since("rest.finish", prof_finish_start, "tokens=" + std::to_string(meta_info.generated_tokens));
        }

    } catch (const std::exception& e) {
        sink.on_error(exception_error(e));
    }
}

#ifndef FLM_NO_AUDIO
///@brief /v1/audio/transcriptions on an ASR engine of its own: Cohere Transcribe (-a cohere-transcribe2:...) or
///       Parakeet-TDT (-a parakeet-tdt-v2:... or parakeet-tdt-v3:...), with the Whisper path's formats:
///       json {model, text}; text; verbose_json {task, language, duration, text, segments, words, model}; srt; vtt. With
///       stream, the OpenAI transcription events: one transcript.text.delta per segment as each chunk (Cohere <= 35 s,
///       Parakeet <= 30 s) is done (with the segment's start, end and words beside the delta), then transcript.text.done
///       and `data: [DONE]`. Segments are cut from the word times (Asr::group_words), or are the chunks when the request
///       needs no times (json, text).
///@param engine CohereASR or ParakeetASR
///@param tag the model that ran (the answer's model), not the name the request asked for
template <class Asr>
void RestHandler::handle_engine_transcription(Asr& engine, const std::string& tag, const json& request,
                                              const std::string& response_format, bool stream,
                                              std::function<void(const json&)> send_response,
                                              StreamResponseCallback send_streaming_response,
                                              std::shared_ptr<CancellationToken> cancellation_token) {
    const std::string language = request.value("language", "");
    const std::string answer_model = tag;
    if (!language.empty() && !engine.has_language(language)) {
        send_response({{"error", {{"message", tag + " has no language '" + language + "' (" + engine.languages() + ")"},
                                  {"type", "invalid_request_error"}, {"code", 400}}}});
        return;
    }
    const std::string file_content = request["file"].get<std::string>();
    const std::vector<uint8_t> audio(file_content.begin(), file_content.end());
    const bool timed = stream || response_format == "verbose_json" || response_format == "srt" || response_format == "vtt";
    auto cancelled = [&cancellation_token] { return cancellation_token && cancellation_token->cancelled(); };
    auto words_json = [](const std::vector<typename Asr::word>& words) {
        json a = json::array();
        for (const auto& w : words) a.push_back({{"word", w.text}, {"start", w.start}, {"end", w.end}});
        return a;
    };
    const bool log_transcript = flm::log_privacy::raw_output_enabled();
    header_print("FLM", "Transforming audio to text (" << tag << (stream ? ", streaming" : "") << ")...");
    typename Asr::result r;
    int seg_id = 0;
    try {
        r = engine.transcribe(audio, language, timed, [&](const typename Asr::segment& s) {
            if (log_transcript) std::cout << "[" << s.start << " - " << s.end << "] " << s.text << std::endl;
            if (!stream) return;
            // the delta carries the separator the full text puts between segments (none for Chinese and Japanese)
            json event = {{"type", "transcript.text.delta"}, {"delta", (seg_id++ == 0 || s.no_space ? "" : " ") + s.text},
                          {"start", s.start}, {"end", s.end}, {"model", answer_model}};
            if (!s.words.empty()) event["words"] = words_json(s.words);
            send_streaming_response(json("data: " + event.dump() + "\n\n"), false);
        }, cancelled);
    } catch (const typename Asr::undecodable_audio& e) {
        // nothing was streamed yet: the audio and the language are checked before the first chunk
        send_response({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}, {"code", 415}}}});
        return;
    } catch (const std::invalid_argument& e) {
        send_response({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}, {"code", 400}}}});
        return;
    }
    if (stream) {
        const json done = {{"type", "transcript.text.done"}, {"text", r.text}, {"model", answer_model}};
        send_streaming_response(json("data: " + done.dump() + "\n\n"), false);
        send_streaming_response(json(std::string("data: [DONE]\n\n")), true);
        return;
    }
    json response;
    if (response_format == "json") {
        response = {{"model", answer_model}, {"text", r.text}};
    } else if (response_format == "text") {
        response = r.text;
    } else {
        std::vector<transcript::Segment> segments;
        for (const auto& s : r.segments) segments.push_back({s.start, s.end, s.text});
        if (response_format == "srt") {
            response = transcript::to_srt(segments);
        } else if (response_format == "vtt") {
            response = transcript::to_vtt(segments);
        } else {
            json segments_json = json::array();
            for (const auto& s : r.segments) {
                // with the separator the text puts before it, as the stream's deltas: the segments join into the text
                const std::string text = (segments_json.empty() || s.no_space ? "" : " ") + s.text;
                json seg = {{"id", (int)segments_json.size()}, {"seek", 0}, {"start", s.start}, {"end", s.end}, {"text", text},
                            {"tokens", json::array()}, {"temperature", 0.0}, {"avg_logprob", 0.0}, {"compression_ratio", 0.0},
                            {"no_speech_prob", 0.0}};
                if (!s.words.empty()) seg["words"] = words_json(s.words);
                segments_json.push_back(seg);
            }
            // the language as OpenAI (and the Whisper path) report it: its lower-case English name; "" when detected
            std::string language_name = r.language.empty() ? "" : langmap::to_language_name("<|" + r.language + "|>");
            if (language_name == "Unknown") language_name = r.language;
            std::transform(language_name.begin(), language_name.end(), language_name.begin(),
                           [](unsigned char c) { return (char)std::tolower(c); });
            response = {{"task", "transcribe"}, {"language", language_name}, {"duration", r.duration}, {"text", r.text},
                        {"segments", segments_json}, {"model", answer_model}};
            if (!r.words.empty()) response["words"] = words_json(r.words);
        }
    }
    send_response(response);
}
#endif

std::optional<std::string> RestHandler::backend_lacking(const std::string& model_tag, const std::string& request_backend,
                                                        flm::backend::BackendFeature feature) {
    if (model_tag == "model-faker") return std::nullopt; // the model that is loaded: nothing to resolve
    try {
        // as ensure_model_loaded resolves it
        const auto plan = resolve_model_load(supported_models.rectify_model_tag(model_tag), supported_models,
                                             request_backend.empty() ? backend : request_backend);
        const auto traits = flm::backend::BackendRegistry::instance().traits(plan.family, plan.selection.backend,
                                                                             plan.selection.provider);
        if (!traits.features.has(feature)) return plan.selection.backend;
    } catch (const std::exception&) {
        // a tag or a backend that does not resolve is ensure_model_loaded's to report
    }
    return std::nullopt;
}

///@brief Run the conversations of a request's `batch_messages` together
///@note An FLM extension of Chat Completions. `batch_messages` is an array of `messages` arrays, each a
///      conversation of its own: none sees another, nor the conversation the server holds, which a batch
///      leaves as it is. The request's other fields apply to every conversation. The reply is one
///      chat.completion whose choice i answers conversation i and carries that conversation's `usage`.
///      Which conversations run as one batch is the model's to decide (BatchChatModel::generate_batch).
///@note A backend feature (BackendFeature::kChatBatch): a model whose backend was registered without it
///      is refused with HTTP 400 before it is loaded, so such a request loads and unloads nothing.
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
        const auto budget = flm::openai::output_budget(request);
        const int length_limit = flm::openai::resolve_length_limit(budget);
        if (auto error = generation_model_error(model, /*supports_auto_hint=*/true)) {
            const auto& body = error->at("error");
            fail({body.at("code").get<int>(), body.at("type").get<std::string>(),
                  body.at("message").get<std::string>(), body.value("param", std::string()), std::nullopt});
            return;
        }
        if (model == "model-faker" && !chat_models[last_chat]) {
            fail(model_load_failed_error(model, {}));
            return;
        }
        auto unsupported = [&](const std::string& backend_id) {
            bad_request("'batch_messages' is not supported by " + model + " on backend '" + backend_id + "'", "batch_messages");
        };
        // Before the model is loaded: a backend without batches is not touched by a request for one.
        if (const auto lacking = backend_lacking(model, request_backend, flm::backend::BackendFeature::kChatBatch)) {
            unsupported(*lacking);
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
            // Tool-result images are bound to their calls and gated per package only on the Chat path
            // (run_chat_turn); a batch is rendered as given, so it refuses them like before #1326.
            const auto tool_images = flm::chat::tool_image_request(conversations[i]);
            if (!tool_images.image.empty()) {
                fail({400, "invalid_request_error",
                      at(i) + ": tool images are not supported in 'batch_messages'",
                      at(i) + tool_images.image.substr(8), std::nullopt});
                return;
            }
        }

        auto load_start_time = time_utils::now();
        std::string refusal;
        int refusal_status = 0;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal, true, &refusal_status);
        if (!chat) {
            if (refusal_status == 400 || refusal_status == 404) {
                fail({refusal_status, "invalid_request_error", refusal, "model", std::nullopt});
            } else {
                fail(model_load_failed_error(model, refusal));
            }
            return;
        }
        auto& auto_chat_engine = chat->engine;
        ResidencyStatsGuard stats_guard{this, chat, false};
        auto load_end_time = time_utils::now();
        // Before the request's settings reach the model: a model that runs no batch is left as it was. The backend
        // states the feature, but what is installed may still lack it (an OGA without the calls a batch needs).
        auto* const batch_engine = dynamic_cast<BatchChatModel*>(auto_chat_engine.get());
        if (!batch_engine || batch_engine->batch_rows() == 0) {
            unsupported(auto_chat_engine->backend_id());
            return;
        }
        std::optional<std::string> resolved_effort;
        std::string effort_error;
        if (!resolve_chat_reasoning_effort(request, false, false, false, resolved_effort, effort_error)) {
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
            if (std::any_of(messages.begin(), messages.end(), [](const json& m) { return m.contains("videos"); })) {
                bad_request(at(i) + ": video input is not supported with batch_messages", "batch_messages");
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
            turns[i].meta_info.requested_max_new_tokens = budget;
            turns[i].meta_info.load_duration = (uint64_t)time_utils::duration_ns(load_start_time, load_end_time).first;
            turns[i].meta_info.max_prefill_len = chat->prefill_chunk;
        }
        conversations.clear();

        header_print("FLM", "Start a batch of " << turns.size() << " conversation(s)...");
        const auto batch_start_time = time_utils::now();
        try {
            batch_engine->generate_batch(turns, length_limit, [&] { return cancellation_token->cancelled(); });
            stats_guard.touched = true;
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
#ifdef FLM_NO_AUDIO
    (void)request;
    (void)send_streaming_response;
    (void)cancellation_token;
    send_response(flm::error_model::make_error(400, flm::kNoAudioMessage));
#else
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
        // release_idle_sidecar() gave the sidecar's hardware contexts to another load, or unloaded it. It comes back
        // for a request it answers, and only for that: one that names a model that transcribes by itself (r2t2) is
        // not held up by, or refused for, a Whisper it does not use.
        const auto take_back_sidecar = [&] {
            try {
                flm::residency::restore_sidecar(
                    asr_parked_, asr_released_,
                    [&] { whisper_engine->acquire_npu_contexts(); },
                    [&] { ensure_asr_model_loaded(asr_tag_, /*exit_on_failure=*/false); },
                    [&] { return release_idle_sidecar(Sidecar::asr); });
            } catch (const std::exception& e) {
                if (asr_parked_) {
                    throw std::runtime_error("Failed to load ASR model: " + flm::residency::explain_load_failure(e.what()));
                }
                throw;
            }
        };
        // Cohere and Parakeet answer every transcription, so they come back now. Whisper waits until the model that
        // answers is known, below.
        const bool whisper_away = asr_parked_ || (asr_released_ && flm::is_whisper_family(
            this->supported_models.get_model_info(asr_tag_).second.value("details", json::object()).value("family", std::string())));
        if (!whisper_away) take_back_sidecar();
        if (this->cohere_asr_engine) {
            // -a cohere-transcribe2:...: it answers every transcription, whatever the model name
            handle_engine_transcription(*this->cohere_asr_engine, this->cohere_asr_tag, request, response_format, stream,
                                        send_response, send_streaming_response, cancellation_token);
            return;
        }
        if (this->parakeet_asr_engine) {
            // -a parakeet-tdt-v2:... (English) or parakeet-tdt-v3:... (25 European languages): the same
            handle_engine_transcription(*this->parakeet_asr_engine, this->parakeet_asr_tag, request, response_format, stream,
                                        send_response, send_streaming_response, cancellation_token);
            return;
        }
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
            if (asr_info.contains("details") && flm::is_qwen3_asr_family(asr_info["details"].value("family", ""))) {
                std::string refusal;
                int refusal_status = 0;
                auto* chat = ensure_model_loaded(model, "", &refusal, true, &refusal_status);
                if (!chat) {
                    if (refusal_status == 400 || refusal_status == 404) {
                        throw ModelRequestError(refusal_status, false, refusal, "invalid_request_error");
                    }
                    throw std::runtime_error(refusal.empty() ? "failed to load " + model : refusal);
                }
                self_asr = dynamic_cast<Qwen3_ASR*>(chat->engine.get());
                asr_chunk = chat->prefill_chunk;
            }
        }
        if (!self_asr) take_back_sidecar();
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
            this->whisper_engine->load_audio(audio_raw);
            header_print("FLM", "Transforming audio to text...");
            transcript_log << "Audio content: " << std::flush;
            std::pair<std::string, std::string> audio_result = this->whisper_engine->generate(Whisper::whisper_task_type_t::e_transcribe, true, timed, transcript_log, language, prompt);
            audio_context = audio_result.first;
            language_name = audio_result.second;
            duration = this->whisper_engine->audio_duration();
            transcript_log << std::endl;
            int redone = 0, silent = 0, steps = 0, first_steps = 0;
            for (const whisper_window::Record& window : this->whisper_engine->last_windows()) {
                redone += window.attempts > 1;
                silent += window.skipped;
                steps += window.decoder_steps;
                first_steps += window.first_attempt_steps;
            }
            header_print("FLM", "Whisper windows: " << this->whisper_engine->last_windows().size() << ", redone: " << redone
                         << ", silent: " << silent << ", decoder steps: " << steps << " (first attempts: " << first_steps << ")");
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
                    // As openai-whisper, a segment carries the numbers of the window it was decoded in.
                    // r2t2 keeps no such numbers: zeros there, which no client filter drops a segment on.
                    json segments_json = json::array();
                    std::string text;
                    for (const transcript::Segment& segment : segments) {
                        const whisper_window::Record* window =
                            self_asr ? nullptr : whisper_window::window_at(this->whisper_engine->last_windows(), segment.start);
                        segments_json.push_back({
                            {"id", (int)segments_json.size()},
                            {"seek", window ? (int)std::lround(window->start * 100) : 0},
                            {"start", segment.start},
                            {"end", segment.end},
                            {"text", segment.text},
                            {"tokens", window ? whisper_window::segment_tokens(*window, segment.start) : std::vector<int>()},
                            {"temperature", window ? std::round(window->temperature * 10.0) / 10.0 : 0.0},
                            {"avg_logprob", window ? (double)window->avg_logprob : 0.0},
                            {"compression_ratio", window ? (double)window->compression_ratio : 0.0},
                            {"no_speech_prob", window ? (double)window->no_speech_prob : 0.0}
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
            send_response(flm::error_model::make_error(
                400, "no speech-to-text model is loaded; start flm serve with --asr 1 or -a <tag>"));
            return;
        }
        send_response(response);
        //this->whisper_engine->clear_context();
    }
    catch (const Whisper::undecodable_audio& e) {
        // as the Cohere path: 415 with the decoder's reason
        send_response({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}, {"code", 415}}}});
    }
    catch (const std::exception& e) {
        send_response(ExceptionResponse(e));
    }
#endif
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
        lm_uniform_input_t input;
        input.prompt = request.at("prompt").get<std::string>();
        std::string model = value_or(request, "model", current_chat_tag());
        const std::string request_backend = value_or(request, "backend", std::string());
        bool stream = value_or(request, "stream", false);
        // direct return if model not supported
        if (auto error = chat_model_error(model, /*supports_auto_hint=*/false)) {
            send_response(*error);
            return;
        }

        const auto budget = flm::openai::output_budget(request);
        const int length_limit = flm::openai::resolve_length_limit(budget);

        std::string refusal;
        int refusal_status = 0;
        auto* chat = ensure_model_loaded(model, request_backend, &refusal, true, &refusal_status);
        if (!chat) {
            send_response((refusal_status == 400 || refusal_status == 404)
                ? openai_error_json({refusal_status, "invalid_request_error", refusal, "model", std::nullopt})
                : ModelLoadFailedResponse(model, refusal));
            return;
        }
        auto& auto_chat_engine = chat->engine;
        ResidencyStatsGuard stats_guard{this, chat, false};

        configure_chat_engine_parameters(*auto_chat_engine, request, /*signed_penalties=*/true);
        apply_sampling_request(*auto_chat_engine, request);

        chat_meta_info_t meta_info;
        meta_info.max_prefill_len = chat->prefill_chunk;
        meta_info.ignore_eos = value_or(request, "ignore_eos", false);
        meta_info.min_tokens = value_or(request, "min_tokens", 0);
        meta_info.text_completion = true;
        input.requested_max_new_tokens = budget;
        meta_info.requested_max_new_tokens = budget;
        header_print("FLM", "Start generating...");
        const auto is_cancelled = [&] { return cancellation_token && cancellation_token->cancelled(); };
        const auto insert = [&] {
            const bool ok = auto_chat_engine->insert(meta_info, input, is_cancelled);
            if (ok) {
                // This shares the engine with /v1/chat/completions and replaces the
                // conversation in it, so the chat cache no longer describes it.
                chat->prompt_cache.reset();
                stats_guard.touched = true;
            }
            return ok;
        };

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
            auto_chat_engine->generate(meta_info, length_limit, out, is_cancelled);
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
                    close_after_reply(cancellation_token);  // [DONE] ends a failed stream normally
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
            try {
                bool success = insert();
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || (cancellation_token && cancellation_token->cancelled())) {
                        meta_info.stop_reason = CANCEL_DETECTED;
                        header_print("❌ ", "Prefill Cancelled!");
                        finalize();
                        auto_chat_engine->clear_context();
                        chat->prompt_cache.reset();
                        return;
                    }
                    send_stream_error(PrefillFailedResponse(meta_info));
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                    return;
                }
            } catch (const ModelRequestError& error) {
                send_stream_error(ModelErrorResponse(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                send_stream_error(EngineExceptionResponse(e));
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            try {
                generate(ostream);
            } catch (const ModelRequestError& error) {
                send_stream_error(ModelErrorResponse(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                send_stream_error(EngineExceptionResponse(e));
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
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
            try {
                bool success = insert();
                if (!success) {
                    if (meta_info.stop_reason == CANCEL_DETECTED || (cancellation_token && cancellation_token->cancelled())) {
                        header_print("❌ ", "Prefill Cancelled!");
                        send_response(json());
                        auto_chat_engine->clear_context();
                        chat->prompt_cache.reset();
                        return;
                    }
                    send_response(PrefillFailedResponse(meta_info));
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                    return;
                }
            } catch (const ModelRequestError& error) {
                send_response(ModelErrorResponse(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            try {
                generate(ostream);
            } catch (const ModelRequestError& error) {
                send_response(ModelErrorResponse(error));
                if (error.session_cleared()) {
                    auto_chat_engine->clear_context();
                    chat->prompt_cache.reset();
                }
                return;
            } catch (const std::exception& e) {
                json error_response = EngineExceptionResponse(e);
                send_response(error_response);
                auto_chat_engine->clear_context();
                chat->prompt_cache.reset();
                return;
            }
            std::string response_text = ss.str();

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
