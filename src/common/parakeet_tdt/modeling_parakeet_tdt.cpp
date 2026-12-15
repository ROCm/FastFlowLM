// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_parakeet_tdt.cpp
/// \brief ParakeetASR: Parakeet-TDT behind the server's /v1/audio/transcriptions (see the header).
#include "parakeet_tdt/modeling_parakeet_tdt.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>

#include "audio/audio_reader.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/utils.hpp"
#include "whisper/language_table.hpp"
#include "models/parakeet_tdt/flm/aie2p/parakeet_tdt_npu.hpp"

namespace {
std::string trim(const std::string& s) {
    const auto ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

/// parakeet-tdt-v3's languages (the model card's list)
const char* const v3_languages[] = {"bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it",
                                    "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"};

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

/// . ? or ! at the end of a word, before any closing quotes or brackets
bool ends_sentence(const std::string& w) {
    const size_t last = w.find_last_not_of("\"')]");
    if (last == std::string::npos) return false;
    const char c = w[last];
    return c == '.' || c == '?' || c == '!';
}
}  // namespace

ParakeetASR::ParakeetASR(flm_rt::device* device, bool enable_preemption) : device_(device), preemption_(enable_preemption) {}

ParakeetASR::~ParakeetASR() = default;

void ParakeetASR::load_model(const std::string& model_path, const std::string& xclbin_dir, const std::string& family) {
    namespace fs = std::filesystem;
    if (family != "parakeet-tdt-v2" && family != "parakeet-tdt-v3")
        throw std::runtime_error("Parakeet-TDT: unknown family " + family);
    multilingual_ = family == "parakeet-tdt-v3";
    if (!xclbin_dir.empty()) {
        const fs::path xclbin = fs::path(xclbin_dir) / "block_fused.xclbin";
        if (!fs::exists(xclbin)) throw std::runtime_error("Parakeet-TDT: " + xclbin.string() + " not found");
        npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device_, preemption_);
    }
    header_print("FLM", "Loading Parakeet-TDT: " << model_path << (npu_ ? "" : " (host only)"));
    engine_ = std::make_unique<parakeet_tdt_npu>(npu_.get(), model_path, xclbin_dir);
    std::string why_enc, why_dec;
    const std::string encoder = engine_->encoder(&why_enc), decoder = engine_->decoder(&why_dec);
    header_print("FLM", "Parakeet-TDT encoder: " << encoder << ", decoder: " << decoder);
    if (encoder != "npu" && !why_enc.empty()) header_print("FLM", "Parakeet-TDT encoder on the host: " << why_enc);
    const bool asked_host = why_dec.find("PARAKEET_DECODER=host") != std::string::npos;
    if (decoder == "host" && !why_dec.empty() && !asked_host) header_print("FLM", "Parakeet-TDT decoder on the host: " << why_dec);
}

std::string ParakeetASR::code_of(const std::string& language) const {
    const std::string l = lower(language);
    if (!multilingual_) return l == "en" || l == "english" ? "en" : "";
    for (const char* code : v3_languages)
        if (l == code || l == lower(langmap::to_language_name("<|" + std::string(code) + "|>"))) return code;
    return "";
}

bool ParakeetASR::has_language(const std::string& language) const {
    return language.empty() || !code_of(language).empty();
}

std::string ParakeetASR::languages() const {
    if (!multilingual_) return "English only: en or english, or none";
    std::string codes;
    for (const char* code : v3_languages) codes += (codes.empty() ? "" : " ") + std::string(code);
    return codes + ", their English names, or none";
}

std::vector<ParakeetASR::segment> ParakeetASR::group_words(const std::vector<word>& in) {
    std::vector<segment> segments;
    std::vector<word> group;
    for (size_t i = 0; i < in.size(); i++) {
        if (trim(in[i].text).empty()) continue;
        group.push_back(in[i]);
        const bool last = i + 1 == in.size();
        if (!last && !ends_sentence(trim(in[i].text))) continue;
        segment s;
        s.start = group.front().start;
        s.end = group.back().end;
        for (const word& g : group) s.text += (s.text.empty() ? "" : " ") + trim(g.text);
        s.words = std::move(group);
        segments.push_back(std::move(s));
        group.clear();
    }
    return segments;
}

ParakeetASR::result ParakeetASR::transcribe(const std::vector<uint8_t>& audio, const std::string& language, bool timed,
                                            const std::function<void(const segment&)>& on_segment,
                                            const std::function<bool()>& cancelled) {
    if (!engine_) throw std::runtime_error("Parakeet-TDT is not loaded");
    if (!has_language(language))
        throw std::invalid_argument("Parakeet-TDT has no language '" + language + "' (" + languages() + ")");
    AudioReader reader;
    audio_data_t pcm;
    if (audio.empty() || !reader.load_audio_from_memory(audio.data(), audio.size(), pcm, parakeet_tdt_npu::sample_rate, MonoDownmixMode::MEAN))
        throw undecodable_audio("the audio file could not be decoded (WAV, FLAC, MP3, Ogg or WebM/Opus)");
    if (pcm.channels != 1) throw std::runtime_error("Parakeet-TDT: the audio reader returned " + std::to_string(pcm.channels) + " channels");
    const size_t n = pcm.num_frames;
    result r;
    r.language = multilingual_ ? code_of(language) : "en";
    r.duration = (double)n / parakeet_tdt_npu::sample_rate;
    parakeet_tdt_npu::options opt;
    opt.timestamps = timed;
    parakeet_tdt_npu::timing t;
    engine_->transcribe(pcm.samples.data(), n, opt, [&](const parakeet_tdt_npu::chunk& c) {
        const std::string text = trim(c.text);
        if (!text.empty()) r.text += (r.text.empty() ? "" : " ") + text;
        std::vector<segment> segs;
        if (timed && !c.words.empty()) {
            std::vector<word> ws;
            for (const auto& w : c.words) ws.push_back({w.text, w.start, w.end});
            r.words.insert(r.words.end(), ws.begin(), ws.end());
            segs = group_words(ws);
        } else if (!text.empty()) {
            segs.push_back({c.start, c.end, text, {}, false});
        }
        for (segment& s : segs) {
            if (on_segment) on_segment(s);
            r.segments.push_back(std::move(s));
        }
    }, cancelled, &t);
    header_print("FLM", "Parakeet-TDT: " << r.duration << " s of audio, " << t.tokens << " tokens: features " << t.features
                 << " s, encoder " << t.encoder << " s, decoder " << t.decoder << " s");
    return r;
}
