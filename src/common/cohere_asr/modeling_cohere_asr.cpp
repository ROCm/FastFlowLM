// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_cohere_asr.cpp
/// \brief CohereASR: Cohere Transcribe behind the server's /v1/audio/transcriptions (see the header).
#include "cohere_asr/modeling_cohere_asr.hpp"

#include <climits>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "audio/audio_reader.hpp"
#include "nlohmann/json.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tokenizer/tokenizers_cpp.h"
#include "utils/utils.hpp"
#include "models/cohere_asr/flm/aie2p/cohere_asr_npu.hpp"

namespace {
constexpr double WORD_PAUSE = 1.0;
constexpr double SENTENCE_PAUSE = 0.15;
constexpr double SENTENCE_LONG = 8.0;

bool ends_with(const std::string& s, const std::string& end) {
    return s.size() >= end.size() && s.compare(s.size() - end.size(), end.size(), end) == 0;
}

/// [.?!…] then closing quotes / brackets, at the end of a word: it ends a sentence
bool ends_sentence(std::string w) {
    static const char* closers[] = {"\"", "\xC2\xBB", "\xE2\x80\x9D", "\xE2\x80\x99", ")", "]"};   // " >> close-quotes ) ]
    for (bool again = true; again && !w.empty();) {
        again = false;
        for (const char* c : closers)
            if (ends_with(w, c)) {
                w.resize(w.size() - std::string(c).size());
                again = true;
            }
    }
    return ends_with(w, ".") || ends_with(w, "?") || ends_with(w, "!") || ends_with(w, "\xE2\x80\xA6");
}

/// The alignment tokenizer's tokenizer.json with the processor's preprocessing of each word (unicodedata NFKC, then
/// str.casefold) as normalizers in front of its own: NFKC, Lowercase, and the two foldings of the supported languages that
/// lowercasing leaves (German sharp s, Greek final sigma; NFKC already folds the other compatibility forms)
std::string alignment_tokenizer_json(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    nlohmann::json j = nlohmann::json::parse(f);
    nlohmann::json pre = nlohmann::json::array({
        {{"type", "NFKC"}},
        {{"type", "Lowercase"}},
        {{"type", "Replace"}, {"pattern", {{"String", "\xC3\x9F"}}}, {"content", "ss"}},   // ß
        {{"type", "Replace"}, {"pattern", {{"String", "\xCF\x82"}}}, {"content", "\xCF\x83"}},   // ς -> σ
    });
    nlohmann::json& n = j["normalizer"];
    if (n.is_null()) {
        n = {{"type", "Sequence"}, {"normalizers", pre}};
    } else if (n.value("type", "") == "Sequence") {
        for (auto& x : n["normalizers"]) pre.push_back(x);
        n["normalizers"] = pre;
    } else {
        pre.push_back(n);
        n = {{"type", "Sequence"}, {"normalizers", pre}};
    }
    return j.dump();
}

std::string trim(const std::string& s) {
    const auto ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}
}  // namespace

CohereASR::CohereASR(flm_rt::device* device, bool enable_preemption) : device_(device), preemption_(enable_preemption) {}

CohereASR::~CohereASR() = default;

void CohereASR::load_model(const std::string& model_path, const std::string& xclbin_dir) {
    namespace fs = std::filesystem;
    std::string xclbin;
    if (!xclbin_dir.empty()) {
        xclbin = (fs::path(xclbin_dir) / "audio_gemm.xclbin").string();
        if (!fs::exists(xclbin)) throw std::runtime_error("Cohere Transcribe: " + xclbin + " not found");
        npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, device_, preemption_);
    }
    header_print("FLM", "Loading Cohere Transcribe: " << model_path << (npu_ ? "" : " (host only)"));
    engine_ = std::make_unique<cohere_asr_npu>(npu_.get(), model_path, xclbin);
    // where each part runs on one line (COHERE_ASR_NPU=all: features npu, encoder pass, decoder npu, aligner npu), then
    // why a part asked for on the NPU is not
    std::string why_fe, why_enc, why_dec, why_aln;
    const std::string features = engine_->features(&why_fe), where = engine_->encoder(&why_enc),
                      decoder = engine_->decoder(&why_dec), aligner = engine_->aligner(&why_aln);
    header_print("FLM", "Cohere Transcribe features: " << features << ", encoder: " << where << ", decoder: " << decoder
                                                         << ", aligner: " << aligner);
    if (npu_)
        for (const auto& [part, w] : {std::pair<const char*, std::string*>{"features", &why_fe}, {"encoder", &why_enc},
                                      {"decoder", &why_dec}, {"aligner", &why_aln}})
            if (!w->empty() && w->find("=host (") == std::string::npos) header_print("FLM", "Cohere Transcribe " << part << ": " << *w);
    const fs::path align = fs::path(model_path) / "alignment_tokenizer" / "tokenizer.json";
    if (fs::exists(align)) alignment_tokenizer_ = tokenizers::Tokenizer::FromBlobJSON(alignment_tokenizer_json(align.string()));
    else header_print("WARNING", align.string() << " not found: no word times (one segment per chunk)");
}

bool CohereASR::has_language(const std::string& language) const {
    return engine_ && engine_->has_language(language);
}

std::vector<CohereASR::segment> CohereASR::group_words(const std::vector<word>& in, bool no_space) {
    std::vector<word> words;
    for (const word& w : in)
        if (!trim(w.text).empty()) words.push_back(w);
    std::vector<segment> segments;
    std::vector<word> group;
    for (size_t i = 0; i < words.size(); i++) {
        const word& w = words[i];
        group.push_back(w);
        if (i + 1 < words.size()) {
            const double gap = words[i + 1].start - w.end;
            const double length = w.end - group.front().start;
            const bool sentence = ends_sentence(trim(w.text));
            if (!(gap >= WORD_PAUSE || (sentence && gap >= SENTENCE_PAUSE) || (sentence && length >= SENTENCE_LONG && gap > 0)))
                continue;
        }
        segment s;
        s.start = group.front().start;
        s.end = group.back().end;
        for (const word& g : group) s.text += (s.text.empty() || no_space ? "" : " ") + trim(g.text);
        s.words = std::move(group);
        segments.push_back(std::move(s));
        group.clear();
    }
    return segments;
}

CohereASR::result CohereASR::transcribe(const std::vector<uint8_t>& audio, const std::string& language, bool timed,
                                        const std::function<void(const segment&)>& on_segment,
                                        const std::function<bool()>& cancelled) {
    if (!engine_) throw std::runtime_error("Cohere Transcribe is not loaded");
    if (!language.empty() && !engine_->has_language(language))
        throw std::invalid_argument("Cohere Transcribe has no language '" + language +
                                    "' (ar de el en es fr it ja ko nl pl pt vi zh, or none to detect it)");
    AudioReader reader;
    audio_data_t pcm;
    if (audio.empty() || !reader.load_audio_from_memory(audio.data(), audio.size(), pcm, cohere_asr_npu::sample_rate, MonoDownmixMode::MEAN))
        throw undecodable_audio("the audio file could not be decoded (WAV, FLAC, MP3, Ogg or WebM/Opus)");
    if (pcm.channels != 1) throw std::runtime_error("Cohere Transcribe: the audio reader returned " + std::to_string(pcm.channels) + " channels");
    const size_t n = pcm.num_frames;
    result r;
    r.language = language;
    r.duration = (double)n / cohere_asr_npu::sample_rate;
    cohere_asr_npu::options opt;
    opt.language = language;
    opt.timestamps = timed && alignment_tokenizer_;
    if (opt.timestamps)
        opt.ctc_labels = [this](const std::string& w) {
            const std::vector<int32_t> ids = alignment_tokenizer_->Encode(w);
            return std::vector<int>(ids.begin(), ids.end());
        };
    engine_->transcribe(pcm.samples.data(), n, opt, [&](const cohere_asr_npu::chunk& c) {
        const std::string text = trim(c.text);
        if (!text.empty()) r.text += (r.text.empty() || c.no_space ? "" : " ") + text;
        std::vector<segment> segs;
        if (timed && !c.words.empty()) {
            std::vector<word> ws;
            for (const auto& w : c.words) ws.push_back({w.text, w.start, w.end});
            r.words.insert(r.words.end(), ws.begin(), ws.end());
            segs = group_words(ws, c.no_space);
        } else if (!text.empty()) {
            segs.push_back({c.start, c.end, text, {}, c.no_space});
        }
        for (segment& s : segs) {
            s.no_space = c.no_space;
            if (on_segment) on_segment(s);
            r.segments.push_back(std::move(s));
        }
    }, cancelled);
    const auto t = engine_->last_timing();
    header_print("FLM", "Cohere Transcribe: " << r.duration << " s of audio, " << t.tokens << " tokens: features " << t.features
                 << " s, encoder " << t.encoder << " s, decoder " << t.decoder << " s, alignment " << t.alignment << " s");
    return r;
}
