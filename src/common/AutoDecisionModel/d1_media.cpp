// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_media.cpp
/// \brief Media items and replies of the d1 decision models (see the header).
#include "AutoDecisionModel/d1_media.hpp"

#include <cmath>
#include <fstream>
#include <sstream>

#include "AutoDecisionModel/decision_audio.hpp"
#include "audio/audio_decoder.hpp"
#include "build_features.hpp"
#include "decision/d3_contract.hpp"   // data URLs, base64

namespace flm::d1_media {

namespace d1 = flm::d1;
using flm::d3::PyValue;

namespace {

/// A waveform sample: a JSON number (not a bool).
float sample(const PyValue& v) {
    if (v.kind == PyValue::Kind::Float) return static_cast<float>(v.f);
    if (v.kind == PyValue::Kind::Int) return static_cast<float>(std::stod(v.text));
    throw d1::RequestError("a waveform is a list of numbers, or a list of channels (or of frames) of numbers");
}

}  // namespace

std::string read_file(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

nlohmann::ordered_json to_json(const PyValue& v) {
    switch (v.kind) {
        case PyValue::Kind::Null: return nullptr;
        case PyValue::Kind::Bool: return v.b;
        case PyValue::Kind::Int:
            try {
                return std::stoll(v.text);
            } catch (const std::out_of_range&) {
                return std::stod(v.text);
            }
        case PyValue::Kind::Float: return v.f;
        case PyValue::Kind::String: return v.text;
        case PyValue::Kind::Array: {
            auto a = nlohmann::ordered_json::array();
            for (const auto& x : v.items) a.push_back(to_json(x));
            return a;
        }
        case PyValue::Kind::Object: {
            auto o = nlohmann::ordered_json::object();
            for (const auto& [k, x] : v.members) o[k] = to_json(x);
            return o;
        }
    }
    return nullptr;
}

std::string item_bytes(const d1::Media& m, const std::string& kind, const std::string& noun, long long max_bytes) {
    const std::string& text = m.value.text;
    try {
        if (text.compare(0, 5, "data:") == 0) {
            std::string payload;
            flm::d3::split_data_url(text, kind, payload);
            return flm::d3::decode_base64(payload, max_bytes);
        }
        if (m.source == "data") return flm::d3::decode_base64(text, max_bytes);
        std::error_code ec;
        const auto size = std::filesystem::file_size(text, ec);
        if (ec) throw d1::RequestError("cannot open the " + noun + " " + text);
        if (size > static_cast<unsigned long long>(max_bytes)) {
            throw d1::RequestError("the " + noun + " " + text + " has " + std::to_string(size) + " bytes; at most " +
                                   std::to_string(max_bytes) + " are read");
        }
        return read_file(text);
    } catch (const flm::d3::ContractError& e) {
        throw d1::RequestError((noun == "audio clip" ? "an " : "a ") + noun + "'s data: " + e.what());
    } catch (const std::runtime_error& e) {
        if (dynamic_cast<const d1::RequestError*>(&e)) throw;
        throw d1::RequestError("cannot open the " + noun + " " + text);
    }
}

Wave audio_wave(const d1::Media& m, long long max_bytes) {
    namespace da = flm::decision_audio;
    Wave w;
    if (m.value.is_array()) {
        // a decoded waveform: samples, or (channels, samples) / (samples, channels); it needs its sampling_rate
        const PyValue& r = m.sampling_rate;
        if (r.is_null()) throw d1::RequestError("a waveform needs its sampling_rate");
        long long given = 0;
        try {
            given = r.kind == PyValue::Kind::Int ? std::stoll(r.text) : -1;
        } catch (const std::out_of_range&) {
            given = -1;
        }
        if (given <= 0 || given > 1000000) {
            throw d1::RequestError("a waveform's sampling_rate is a whole number of samples a second (1 to 1000000), not " +
                                   d1::py_repr(r));
        }
        w.rate = static_cast<int>(given);
        const auto& items = m.value.items;
        if (!items.empty() && items[0].is_array()) {
            const size_t rows = items.size(), cols = items[0].items.size();
            std::vector<float> grid(rows * cols);
            for (size_t i = 0; i < rows; i++) {
                if (!items[i].is_array() || items[i].items.size() != cols) {
                    throw d1::RequestError("a waveform's rows (channels or frames) all have the same length");
                }
                for (size_t j = 0; j < cols; j++) grid[i * cols + j] = sample(items[i].items[j]);
            }
            if (rows > cols) {   // (samples, channels): interleaved already
                w.samples = da::to_mono(grid, static_cast<int>(cols));
            } else {             // (channels, samples)
                w.samples.assign(cols, 0.0f);
                for (size_t j = 0; j < cols; j++) {
                    float acc = 0.0f;
                    for (size_t i = 0; i < rows; i++) acc += grid[i * cols + j];
                    w.samples[j] = acc / static_cast<float>(rows);
                }
            }
        } else {
            w.samples.reserve(items.size());
            for (const auto& x : items) w.samples.push_back(sample(x));
        }
    } else if (m.value.is_string()) {
        const std::string file = item_bytes(m, "audio", "audio clip", max_bytes);
#ifdef FLM_NO_AUDIO
        // a text-only build has no audio decoders; waveforms still work
        (void)file;
        throw d1::RequestError(std::string(flm::kNoAudioMessage) + "; send the clip as a waveform");
#else
        audio::DecodedAudio decoded;
        std::string error;
        if (!audio::decode_audio_file(reinterpret_cast<const uint8_t*>(file.data()), file.size(), decoded, error) ||
            decoded.sample_rate <= 0 || decoded.channels <= 0) {
            throw d1::RequestError("the audio clip could not be decoded (send WAV, FLAC, MP3, Ogg or WebM Opus)");
        }
        w.rate = decoded.sample_rate;
        w.samples = da::to_mono(decoded.samples, decoded.channels);
#endif
    } else {
        throw d1::RequestError("an audio clip is a file path, base64 data (a data: URL) or a waveform, not " +
                               (m.value.is_object() ? std::string("a dict") : d1::py_repr(m.value)));
    }
    if (w.samples.empty()) throw d1::RequestError("the audio clip has no samples");
    for (float x : w.samples) {
        if (!std::isfinite(x)) throw d1::RequestError("a waveform holds a sample that is not a finite number");
    }
    return w;
}

}  // namespace flm::d1_media
