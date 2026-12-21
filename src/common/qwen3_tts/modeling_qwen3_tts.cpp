// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_qwen3_tts.cpp
/// \brief Qwen3TTS: Qwen3-TTS behind `flm tts` and POST /v1/audio/speech (see the header).
#include "qwen3_tts/modeling_qwen3_tts.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "audio/audio_reader.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tokenizer/tokenizer.hpp"
#include "utils/utils.hpp"
#include "models/qwen3_tts/flm/aie2p/qwen3_tts_npu.hpp"

namespace {
std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

size_t utf8_chars(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s)
        if ((c & 0xC0) != 0x80) ++n;
    return n;
}

std::string join(const std::vector<std::string>& items) {
    std::string out;
    for (const std::string& item : items) out += (out.empty() ? "" : ", ") + item;
    return out;
}

bool contains(const std::vector<std::string>& items, const std::string& item) {
    return std::find(items.begin(), items.end(), item) != items.end();
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void put_u32(std::string& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((char)((v >> (8 * i)) & 0xFF));
}

void put_u16(std::string& out, uint16_t v) {
    out.push_back((char)(v & 0xFF));
    out.push_back((char)(v >> 8));
}
}  // namespace

Qwen3TTS::Qwen3TTS(flm_rt::device* device, bool enable_preemption) : device_(device), preemption_(enable_preemption) {}

Qwen3TTS::~Qwen3TTS() = default;

void Qwen3TTS::load_model(const std::string& model_path, const std::string& xclbin_dir) {
    namespace fs = std::filesystem;
    std::string where = "NPU";
    if (preemption_) {
        where = "host (--preemption: the talker's runlists need the NPU to itself)";
    } else if (xclbin_dir.empty() || !fs::exists(fs::path(xclbin_dir) / "layer.xclbin")) {
        where = "host (no layer.xclbin in " + xclbin_dir + ")";
    } else {
        npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device_, false);
    }
    header_print("FLM", "Loading Qwen3-TTS: " << model_path << ", talker on the " << where);
    tokenizer_ = std::make_unique<Tokenizer>(model_path);
    engine_ = std::make_unique<qwen3_tts_npu>(model_path, npu_.get(), npu_ ? xclbin_dir : std::string());
}

bool Qwen3TTS::is_base() const { return engine_ && engine_->model_kind() == "base"; }

std::vector<std::string> Qwen3TTS::voices() const { return engine_->speakers(); }

std::vector<std::string> Qwen3TTS::languages() const { return engine_->languages(); }

std::string Qwen3TTS::voices_text() const { return join(voices()); }

std::string Qwen3TTS::languages_text() const { return join(languages()); }

int Qwen3TTS::context_rows() const { return engine_->max_rows(); }

std::string Qwen3TTS::parts() {
    std::lock_guard<std::mutex> lock(mu_);
    return engine_->parts();
}

std::string Qwen3TTS::clone_message(const std::string& tag) {
    return tag + " speaks with its named voices; to clone a voice from a sample (ref_audio, optional ref_text) use "
                 "qwen3-tts:1.7b-base";
}

void Qwen3TTS::check(const options& o, const std::string& tag) const {
    if (o.text.empty()) throw request_error("'input' must be a non-empty string", "input");
    if (utf8_chars(o.text) > max_input_chars)
        throw request_error("'input' has " + std::to_string(utf8_chars(o.text)) + " characters; the limit is " +
                                std::to_string(max_input_chars),
                            "input");
    if (utf8_chars(o.instructions) > max_input_chars)
        throw request_error("'instructions' is longer than " + std::to_string(max_input_chars) + " characters",
                            "instructions");
    if (is_base()) {
        if (!o.voice.empty())
            throw request_error(tag + " has no named voices: it clones the voice of 'ref_audio' (plus 'ref_text', its "
                                "transcript, for the closest copy). Named voices: qwen3-tts:1.7b-customvoice", "voice");
        if (!o.instructions.empty())
            throw request_error(tag + " takes no 'instructions' (qwen3-tts:1.7b-customvoice does)", "instructions");
        if (o.ref_audio.empty())
            throw request_error(tag + " clones a voice: 'ref_audio' (a WAV, FLAC or MP3 clip of 0.5 to 30 s) is required",
                                "ref_audio");
        if (utf8_chars(o.ref_text) > max_input_chars)
            throw request_error("'ref_text' is longer than " + std::to_string(max_input_chars) + " characters", "ref_text");
    } else {
        if (!o.ref_audio.empty() || !o.ref_text.empty() || o.x_vector_only)
            throw request_error(clone_message(tag), o.ref_audio.empty() ? (o.ref_text.empty() ? "x_vector_only" : "ref_text") : "ref_audio");
        const std::string voice = o.voice.empty() ? default_voice : lower(o.voice);
        if (!contains(voices(), voice))
            throw request_error("unknown voice '" + o.voice + "'; " + tag + " has: " + voices_text(), "voice");
    }
    if (!contains(languages(), lower(o.language)))
        throw request_error("unknown language '" + o.language + "'; use one of: " + languages_text(), "language");
    if (o.temperature && !(*o.temperature > 0.0f && *o.temperature <= 2.0f))
        throw request_error("'temperature' must be > 0 and <= 2", "temperature");
    if (o.top_p && !(*o.top_p > 0.0f && *o.top_p <= 1.0f)) throw request_error("'top_p' must be > 0 and <= 1", "top_p");
    if (o.top_k && *o.top_k < 0) throw request_error("'top_k' must be >= 0 (0: off)", "top_k");
    if (o.repetition_penalty && !(*o.repetition_penalty > 0.0f && *o.repetition_penalty <= 10.0f))
        throw request_error("'repetition_penalty' must be > 0 and <= 10", "repetition_penalty");
    if (o.max_new_tokens && *o.max_new_tokens < 1)
        throw request_error("'max_new_tokens' must be >= 1 (frames of 80 ms)", "max_new_tokens");
}

std::vector<int> Qwen3TTS::tokenize(const std::string& text) {
    return tokenizer_->encode(qwen3_tts_npu::assistant_text(text));
}

static void clone_inputs(qwen3_tts_npu& engine, Tokenizer& tokenizer, const Qwen3TTS::options& o,
                         qwen3_tts_npu::request& req, Qwen3TTS::result& r);

Qwen3TTS::result Qwen3TTS::synthesize(const options& o, const std::string& tag,
                                      const std::function<void(const float*, size_t)>& on_audio,
                                      const std::function<bool()>& cancelled) {
    if (!engine_) throw std::runtime_error("Qwen3-TTS is not loaded");
    check(o, tag);
    std::lock_guard<std::mutex> lock(mu_);
    const double start = now_ms();

    qwen3_tts_npu::request req;
    req.text_ids = tokenizer_->encode(qwen3_tts_npu::assistant_text(o.text));
    if (!o.instructions.empty()) req.instruct_ids = tokenizer_->encode(qwen3_tts_npu::instruct_text(o.instructions));
    req.language = lower(o.language);
    result r;
    if (is_base()) {
        clone_inputs(*engine_, *tokenizer_, o, req, r);
    } else {
        req.speaker = o.voice.empty() ? default_voice : lower(o.voice);
        req.non_streaming = true;
    }

    r.voice = req.speaker;
    r.language = req.language;
    r.input_tokens = (int)(req.text_ids.size() + req.instruct_ids.size() + req.ref_ids.size());
    r.prompt_rows = engine_->build_prompt(req).rows;
    if (r.prompt_rows >= context_rows())
        throw request_error("the prompt is " + std::to_string(r.prompt_rows) + " positions; the model holds " +
                                std::to_string(context_rows()) + ": shorten input, instructions or ref_text", "input");
    const int room = std::max(1, context_rows() - r.prompt_rows);
    qwen3_tts_npu::sampling talker = engine_->talker_sampling();
    const int asked = o.max_new_tokens ? *o.max_new_tokens : talker.max_new_tokens;
    r.max_frames = asked > 0 ? std::min(asked, room) : room;
    r.capped = o.max_new_tokens && *o.max_new_tokens > room;
    if (r.capped)
        header_print("FLM", "Qwen3-TTS: max_new_tokens " << *o.max_new_tokens << " capped at " << r.max_frames
                            << " frames (context " << context_rows() << " rows - prompt " << r.prompt_rows << ")");

    qwen3_tts_npu::synthesis_options so;
    so.seed = o.seed;
    so.max_frames = r.max_frames;
    if (o.do_sample || o.temperature || o.top_p || o.top_k || o.repetition_penalty) {
        if (o.do_sample) talker.do_sample = *o.do_sample;
        if (o.temperature) talker.temperature = *o.temperature;
        if (o.top_p) talker.top_p = *o.top_p;
        if (o.top_k) talker.top_k = *o.top_k;
        if (o.repetition_penalty) talker.repetition_penalty = *o.repetition_penalty;
        so.talker = talker;
    }

    auto deliver = [&](const float* samples, size_t count) {
        if (cancelled && cancelled()) throw cancelled_error("the request was cancelled");
        if (on_audio) on_audio(samples, count);
    };
    qwen3_tts_npu::synthesis s = engine_->synthesize(req, so, deliver);
    if (cancelled && cancelled()) throw cancelled_error("the request was cancelled");

    r.frames = s.frames;
    r.ended = s.ended;
    r.samples = std::move(s.samples);
    r.seconds = (double)r.samples.size() / sample_rate;
    r.first_audio_ms = s.time.first_audio_ms;
    r.wall_ms = now_ms() - start;
    const double rtfx = r.wall_ms > 0 ? r.seconds * 1000.0 / r.wall_ms : 0.0;
    header_print("FLM", "Qwen3-TTS: " << r.frames << " frames (" << r.seconds << " s of audio) in " << r.wall_ms / 1000.0
                        << " s, RTFx " << rtfx << ", prompt " << r.prompt_rows << " rows, prefill " << s.time.prefill_ms
                        << " ms, first audio " << r.first_audio_ms << " ms" << (r.ended ? "" : ", hit max frames"));
    return r;
}

/// Base: the reference clip -> speaker vector (both clone modes) and, for ICL, reference codes and transcript ids
static void clone_inputs(qwen3_tts_npu& engine, Tokenizer& tokenizer, const Qwen3TTS::options& o,
                         qwen3_tts_npu::request& req, Qwen3TTS::result& r) {
    using request_error = Qwen3TTS::request_error;
    constexpr int sample_rate = Qwen3TTS::sample_rate;
    constexpr double max_ref_seconds = Qwen3TTS::max_ref_seconds, min_ref_seconds = Qwen3TTS::min_ref_seconds;
    double t = now_ms();
    AudioReader reader;
    audio_data_t clip;
    if (!reader.load_audio_from_memory((const uint8_t*)o.ref_audio.data(), o.ref_audio.size(), clip, sample_rate,
                                       MonoDownmixMode::MEAN) ||
        clip.samples.empty())
        throw request_error("'ref_audio' could not be decoded: send a WAV, FLAC or MP3 file", "ref_audio");
    r.ref_seconds = (double)clip.samples.size() / sample_rate;
    if (r.ref_seconds > max_ref_seconds || r.ref_seconds < min_ref_seconds) {
        char text[160];
        std::snprintf(text, sizeof(text), "'ref_audio' is %.2f s long; use a clip of %.1f to %.0f s", r.ref_seconds,
                      min_ref_seconds, max_ref_seconds);
        throw request_error(text, "ref_audio");
    }
    r.ref_decode_ms = now_ms() - t;
    t = now_ms();
    req.speaker_vector = engine.speaker_vector(clip.samples.data(), clip.samples.size());
    r.speaker_ms = now_ms() - t;
    const bool icl = !o.x_vector_only && !o.ref_text.empty();
    if (icl) {
        t = now_ms();
        req.ref_codes = engine.reference_codes(clip.samples.data(), clip.samples.size());
        r.ref_codes_ms = now_ms() - t;
        req.ref_ids = tokenizer.encode(qwen3_tts_npu::ref_text(o.ref_text));
        r.ref_frames = (int)(req.ref_codes.size() / qwen3_tts_npu::code_groups);
    }
    req.non_streaming = false;
    r.clone = icl ? "icl" : "x_vector";
    header_print("FLM", "Qwen3-TTS voice clone (" << r.clone << "): " << r.ref_seconds << " s reference, decode "
                        << r.ref_decode_ms << " ms, speaker encoder " << r.speaker_ms << " ms"
                        << (icl ? ", codec encoder " + std::to_string(r.ref_codes_ms) + " ms" : std::string()));
}

std::string Qwen3TTS::to_pcm16(const float* samples, size_t count) {
    std::string out;
    out.reserve(count * 2);
    for (size_t i = 0; i < count; ++i) {
        const float s = std::max(-1.0f, std::min(1.0f, samples[i]));
        put_u16(out, (uint16_t)(int16_t)std::lrint(s * 32767.0f));
    }
    return out;
}

std::string Qwen3TTS::to_wav(const std::vector<float>& samples) {
    const uint32_t data_bytes = (uint32_t)(samples.size() * 2);
    std::string out;
    out.reserve(44 + data_bytes);
    out += "RIFF";
    put_u32(out, 36 + data_bytes);
    out += "WAVEfmt ";
    put_u32(out, 16);
    put_u16(out, 1);
    put_u16(out, 1);
    put_u32(out, sample_rate);
    put_u32(out, sample_rate * 2);
    put_u16(out, 2);
    put_u16(out, 16);
    out += "data";
    put_u32(out, data_bytes);
    out += to_pcm16(samples.data(), samples.size());
    return out;
}
