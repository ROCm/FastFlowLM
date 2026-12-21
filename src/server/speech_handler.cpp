// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file speech_handler.cpp
/// \brief POST /v1/audio/speech: OpenAI's text-to-speech request on the served Qwen3-TTS model
///        (`flm serve <tts tag>` or `--tts <tag>`), whole WAV / PCM bodies or SSE audio events.
#include "rest_handler.hpp"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <string_view>
#include <utility>

#include "base64.hpp"
#include "error_model.hpp"
#include "http_server.hpp"
#include "utils/utils.hpp"
#include "whisper/whisper_family.hpp"

void RestHandler::ensure_tts_model_loaded(const std::string& model_tag) {
#ifdef FLM_NO_AUDIO
    (void)model_tag;
    throw std::invalid_argument(flm::kNoAudioMessage);
#else
    const std::string tag = supported_models.rectify_model_tag(model_tag);
    if (!supported_models.is_model_supported(tag)) throw std::invalid_argument("Unknown text-to-speech model: " + model_tag);
    auto info = supported_models.get_model_info(tag).second;
    if (!flm::is_tts_family(info.value("details", json::object()).value("family", std::string())))
        throw std::invalid_argument("Model '" + tag + "' is not a text-to-speech model");
    if (tts_engine && tts_tag == tag) return;
    switch (downloader.is_model_downloaded(tag, false, /*fast_check=*/true)) {
        case ModelDownloader::ModelStatus::Ready:
            break;
        case ModelDownloader::ModelStatus::Outdated:
        case ModelDownloader::ModelStatus::Missing:
            if (!downloader.pull_model(tag, modelscope)) throw std::runtime_error("Failed to download text-to-speech model: " + tag);
            info = supported_models.get_model_info(tag).second;
            break;
        case ModelDownloader::ModelStatus::Incompatible:
            throw std::invalid_argument("Text-to-speech model is incompatible with this FastFlowLM: " + tag);
    }
    const bool had_model = tts_engine != nullptr;
    tts_engine.reset();
    tts_tag.clear();
    auto* device = utils::require_npu_device(npu_device_inst, power_mode);
    const std::string folder = info.value("xclbin_folder", info.at("name").get<std::string>());
    auto engine = std::make_unique<Qwen3TTS>(device, preemption);
    try {
        engine->load_model(supported_models.get_model_path(tag), utils::path_join(utils::find_xclbin_path(), "xclbins", folder));
    } catch (const std::exception& e) {
        header_print("FLM", "Loading text-to-speech model " << tag << " failed (" << e.what() << ")"
                            << (had_model ? "; text-to-speech is off until a model loads" : ""));
        throw;
    }
    tts_engine = std::move(engine);
    tts_tag = tag;
#endif
}

#ifndef FLM_NO_AUDIO
namespace {
json speech_error(const std::string& message, const std::string& param, int status = 400) {
    return flm::error_model::make_error(status, message, param, "invalid_request_error");
}

/// the request's string field, or fallback when it is missing; nullopt when it is not a string
std::optional<std::string> string_field(const json& request, const char* name, const std::string& fallback) {
    const auto it = request.find(name);
    if (it == request.end() || it->is_null()) return fallback;
    if (!it->is_string()) return std::nullopt;
    return it->get<std::string>();
}

bool has_field(const json& request, const char* name) {
    const auto it = request.find(name);
    return it != request.end() && !it->is_null();
}

/// reads the optional sampling fields into o; returns the name of a field of the wrong type, or ""
std::string read_sampling(const json& request, Qwen3TTS::options& o) {
    for (const char* name : {"temperature", "top_p", "repetition_penalty"}) {
        if (!has_field(request, name)) continue;
        if (!request[name].is_number()) return name;
        const double d = request[name].get<double>();
        const float v = std::fabs(d) <= FLT_MAX ? (float)d : (d > 0 ? INFINITY : -INFINITY);
        if (std::string(name) == "temperature") o.temperature = v;
        else if (std::string(name) == "top_p") o.top_p = v;
        else o.repetition_penalty = v;
    }
    for (const char* name : {"top_k", "max_new_tokens"}) {
        if (!has_field(request, name)) continue;
        if (!request[name].is_number_integer()) return name;
        const json& n = request[name];
        int v = 0;
        if (n.is_number_unsigned()) v = n.get<uint64_t>() > (uint64_t)INT_MAX ? INT_MAX : (int)n.get<uint64_t>();
        else v = (int)std::clamp<int64_t>(n.get<int64_t>(), INT_MIN, INT_MAX);
        if (std::string(name) == "top_k") o.top_k = v;
        else o.max_new_tokens = v;
    }
    if (has_field(request, "do_sample")) {
        if (!request["do_sample"].is_boolean()) return "do_sample";
        o.do_sample = request["do_sample"].get<bool>();
    }
    if (has_field(request, "seed")) {
        const json& seed = request["seed"];
        if (!seed.is_number_integer() || (seed.is_number_integer() && !seed.is_number_unsigned() && seed.get<long long>() < 0))
            return "seed";
        o.seed = seed.get<unsigned long long>();
    }
    return "";
}

/// reads ref_audio (base64 in JSON, optionally a data: URL; raw bytes under __ref_audio_bytes from a multipart
/// file field), ref_text and x_vector_only into o; returns {field, message} of a bad field, or empty
std::pair<std::string, std::string> read_clone(const json& request, Qwen3TTS::options& o) {
    if (const auto it = request.find("__ref_audio_bytes"); it != request.end() && it->is_string()) {
        o.ref_audio = it->get<std::string>();
    } else if (has_field(request, "ref_audio")) {
        if (!request["ref_audio"].is_string()) return {"ref_audio", "'ref_audio' must be a base64 string (or a multipart file)"};
        std::string_view data = request["ref_audio"].get_ref<const std::string&>();
        if (data.rfind("data:", 0) == 0) {
            const size_t comma = data.find(',');
            if (comma == std::string_view::npos || data.substr(0, comma).find(";base64") == std::string_view::npos)
                return {"ref_audio", "'ref_audio' data URL must be base64-encoded (data:audio/wav;base64,...)"};
            data = data.substr(comma + 1);
        }
        try {
            o.ref_audio = base64::from_base64(data);
        } catch (const std::runtime_error&) {
            return {"ref_audio", "'ref_audio' is not valid base64"};
        }
        if (o.ref_audio.empty()) return {"ref_audio", "'ref_audio' is empty"};
    }
    if (has_field(request, "ref_text")) {
        if (!request["ref_text"].is_string()) return {"ref_text", "'ref_text' must be a string"};
        o.ref_text = request["ref_text"].get<std::string>();
    }
    if (has_field(request, "x_vector_only")) {
        if (!request["x_vector_only"].is_boolean()) return {"x_vector_only", "'x_vector_only' must be true or false"};
        o.x_vector_only = request["x_vector_only"].get<bool>();
    }
    return {};
}

std::string sse_event(const json& event) {
    return "data: " + event.dump() + "\n\n";
}
}  // namespace
#endif

///@brief POST /v1/audio/speech (OpenAI's create speech): model, input, voice, instructions, response_format (wav, pcm),
///       speed (1.0 only), stream_format (audio: one body; sse: speech.audio.delta events with base64 16-bit PCM, then
///       speech.audio.done), and the extensions language, seed, do_sample, temperature, top_k, top_p,
///       repetition_penalty, max_new_tokens (frames), and for the Base model the voice clone fields ref_audio (base64
///       WAV / FLAC / MP3, or a multipart file field), ref_text (its transcript: ICL clone; missing: x-vector only) and
///       x_vector_only. The served Qwen3-TTS model answers; a request naming another qwen3-tts model loads that one in
///       its place.
void RestHandler::handle_openai_audio_speech(const json& request, std::function<void(const json&)> send_response,
                                             StreamResponseCallback send_streaming_response,
                                             std::shared_ptr<CancellationToken> cancellation_token) {
#ifdef FLM_NO_AUDIO
    (void)request;
    (void)send_streaming_response;
    (void)cancellation_token;
    send_response(flm::error_model::make_error(400, flm::kNoAudioMessage));
#else
    if (!request.is_object()) {
        send_response(speech_error("the body must be a JSON object", ""));
        return;
    }
    std::lock_guard<std::mutex> lock(tts_mutex);
    const auto model = string_field(request, "model", tts_tag);
    if (!model) {
        send_response(speech_error("'model' must be a string", "model"));
        return;
    }
    const std::string tag = model->empty() ? tts_tag : supported_models.rectify_model_tag(*model);
    if (tag.empty()) {
        send_response(speech_error("no text-to-speech model is served: start the server with `flm serve "
                                   "qwen3-tts:1.7b-customvoice`, or add `--tts qwen3-tts:1.7b-customvoice` to a chat model",
                                   "model"));
        return;
    }
    if (!supported_models.is_model_supported(tag)) {
        send_response(speech_error("Model '" + *model + "' not found", "model", 404));
        return;
    }
    if (!flm::is_tts_family(supported_models.get_model_info(tag).second.value("details", json::object()).value("family", std::string()))) {
        send_response(speech_error("Model '" + tag + "' is not a text-to-speech model; use e.g. qwen3-tts:1.7b-customvoice", "model"));
        return;
    }
    if (!tts_engine) {
        send_response(speech_error("no text-to-speech model is served: start the server with `flm serve " + tag +
                                   "`, or add `--tts " + tag + "` to a chat model", "model"));
        return;
    }

    Qwen3TTS::options o;
    const auto input = string_field(request, "input", "");
    const auto voice = string_field(request, "voice", "");
    const auto instructions = string_field(request, "instructions", "");
    const auto language = string_field(request, "language", "auto");
    const auto response_format = string_field(request, "response_format", "wav");
    const auto stream_format = string_field(request, "stream_format", "audio");
    const std::pair<const char*, const std::optional<std::string>*> strings[] = {
        {"input", &input}, {"voice", &voice}, {"instructions", &instructions}, {"language", &language},
        {"response_format", &response_format}, {"stream_format", &stream_format}};
    for (const auto& [name, value] : strings) {
        if (!*value) {
            send_response(speech_error(std::string("'") + name + "' must be a string", name));
            return;
        }
    }
    if (input->empty()) {
        send_response(speech_error("'input' is required: the text to speak", "input"));
        return;
    }
    if (*response_format != "wav" && *response_format != "pcm") {
        send_response(speech_error("response_format '" + *response_format + "' is not supported; use wav (default) or "
                                   "pcm (16-bit little-endian, 24 kHz, mono)", "response_format"));
        return;
    }
    if (*stream_format != "audio" && *stream_format != "sse") {
        send_response(speech_error("stream_format '" + *stream_format + "' is not supported; use audio (default) or sse",
                                   "stream_format"));
        return;
    }
    if (has_field(request, "speed")) {
        if (!request["speed"].is_number() || std::fabs(request["speed"].get<double>() - 1.0) > 1e-9) {
            send_response(speech_error("only speed 1.0 is supported (the model has no speed control); ask for a slower or "
                                       "faster delivery in 'instructions'", "speed"));
            return;
        }
    }
    if (const auto [field, message] = read_clone(request, o); !field.empty()) {
        send_response(speech_error(message, field));
        return;
    }
    if (const std::string bad = read_sampling(request, o); !bad.empty()) {
        send_response(speech_error("'" + bad + "' has the wrong type", bad));
        return;
    }
    o.text = *input;
    o.voice = *voice;
    o.instructions = *instructions;
    o.language = *language;

    ensure_tts_model_loaded(tag);
    try {
        tts_engine->check(o, tag);
    } catch (const Qwen3TTS::request_error& e) {
        send_response(speech_error(e.what(), e.param));
        return;
    }

    auto cancelled = [&cancellation_token] { return cancellation_token && cancellation_token->cancelled(); };
    const bool sse = *stream_format == "sse";
    auto on_audio = [&](const float* samples, size_t count) {
        if (!sse) return;
        const std::string pcm = Qwen3TTS::to_pcm16(samples, count);
        send_streaming_response(json(sse_event({{"type", "speech.audio.delta"}, {"audio", base64::to_base64(pcm)}})), false);
    };
    header_print("FLM", "Speaking " << o.text.size() << " bytes of text (" << tag << (sse ? ", sse" : "") << ")...");
    Qwen3TTS::result r;
    try {
        r = tts_engine->synthesize(o, tag, on_audio, cancelled);
    } catch (const Qwen3TTS::cancelled_error&) {
        header_print("FLM", "Speech request cancelled");
        send_response(speech_error("the request was cancelled", ""));
        return;
    } catch (const Qwen3TTS::request_error& e) {
        send_response(speech_error(e.what(), e.param));
        return;
    }
    const json usage = {{"input_tokens", r.input_tokens}, {"output_tokens", r.frames}, {"total_tokens", r.input_tokens + r.frames}};
    if (sse) {
        const json done = {{"type", "speech.audio.done"}, {"usage", usage}, {"model", tag}, {"voice", r.voice},
                           {"language", r.language}, {"seed", o.seed}, {"format", "pcm"}, {"sample_rate", Qwen3TTS::sample_rate},
                           {"frames", r.frames}, {"duration", r.seconds}, {"max_frames", r.max_frames},
                           {"capped", r.capped}, {"ended", r.ended}};
        send_streaming_response(json(sse_event(done)), true);
        return;
    }
    const bool wav = *response_format == "wav";
    json reply;
    reply["__http_body_bytes"] = wav ? Qwen3TTS::to_wav(r.samples) : Qwen3TTS::to_pcm16(r.samples.data(), r.samples.size());
    reply["__content_type"] = wav ? "audio/wav" : "audio/pcm";
    reply["__http_headers"] = {{"X-FLM-Audio-Frames", std::to_string(r.frames)},
                               {"X-FLM-Audio-Max-Frames", std::to_string(r.max_frames)},
                               {"X-FLM-Audio-Capped", r.capped ? "true" : "false"},
                               {"X-FLM-Audio-Ended", r.ended ? "true" : "false"},
                               {"X-FLM-Audio-Seed", std::to_string(o.seed)}};
    send_response(reply);
#endif
}
