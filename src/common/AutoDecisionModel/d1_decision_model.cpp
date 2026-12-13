// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_decision_model.cpp
/// \brief D1DecisionModel: the d1 contract around the d1_npu engine (see the header).
#include "AutoDecisionModel/d1_decision_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "AutoDecisionModel/auto_decision_model.hpp"   // DecisionReply
#include "AutoDecisionModel/decision_audio.hpp"
#include "AutoDecisionModel/decision_image.hpp"
#include "audio/audio_decoder.hpp"
#include "build_features.hpp"
#include "decision/d3_contract.hpp"                    // smart_resize, data URLs, base64
#include "models/d1/flm/aie2p/d1_npu.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "tokenizer/tokenizer.hpp"
#include "utils/utils.hpp"

namespace {

namespace d1 = flm::d1;
using flm::d3::PyValue;

std::string read_text(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/// The reply body: json.dumps of the package's answer dict (ints stay ints, key order kept).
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

/// The bytes of every token of a ByteLevel vocabulary (GPT-2's byte alphabet undone); an added token is its content.
std::vector<std::string> vocabulary_bytes(const nlohmann::json& tokenizer) {
    std::map<uint32_t, uint8_t> inverse;   // bytes_to_unicode, inverted
    {
        int n = 0;
        for (int b = 0; b < 256; b++) {
            const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            inverse[printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++)] = static_cast<uint8_t>(b);
        }
    }
    const auto& vocab = tokenizer.at("model").at("vocab");
    size_t size = 0;
    for (const auto& [tok, id] : vocab.items()) size = std::max(size, id.get<size_t>() + 1);
    for (const auto& a : tokenizer.value("added_tokens", nlohmann::json::array())) size = std::max(size, a.at("id").get<size_t>() + 1);
    std::vector<std::string> out(size);
    for (const auto& [tok, id] : vocab.items()) {
        std::string bytes;
        for (size_t k = 0; k < tok.size();) {
            const unsigned char c = tok[k];
            const size_t w = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
            uint32_t cp = w == 1 ? c : (c & (0xFF >> (w + 1)));
            for (size_t j = 1; j < w && k + j < tok.size(); j++) cp = (cp << 6) | (tok[k + j] & 0x3F);
            const auto hit = inverse.find(cp);
            if (hit == inverse.end()) throw std::runtime_error("tokenizer.json: a vocabulary token outside the byte-level alphabet");
            bytes.push_back(static_cast<char>(hit->second));
            k += w;
        }
        out[id.get<size_t>()] = std::move(bytes);
    }
    for (const auto& a : tokenizer.value("added_tokens", nlohmann::json::array())) out[a.at("id").get<size_t>()] = a.at("content").get<std::string>();
    return out;
}

/// A waveform sample: a JSON number (not a bool).
float sample(const PyValue& v) {
    if (v.kind == PyValue::Kind::Float) return static_cast<float>(v.f);
    if (v.kind == PyValue::Kind::Int) return static_cast<float>(std::stod(v.text));
    throw d1::RequestError("a waveform is a list of numbers, or a list of channels (or of frames) of numbers");
}

}  // namespace

D1DecisionModel::D1DecisionModel(flm_rt::device* npu_device_inst, std::string model_tag)
    : npu_device_inst_(npu_device_inst), tag_(std::move(model_tag)) {}

D1DecisionModel::~D1DecisionModel() = default;

void D1DecisionModel::load_model(const std::string& model_path, bool enable_preemption, const std::string& xclbin_folder) {
    namespace fs = std::filesystem;
    const fs::path root(model_path);
    header_print("FLM", "Loading decision model: " << model_path);

    // the contract: config.json's d1_* keys, the tokenizer's specials and the calibration
    const std::string tokenizer_text = read_text(root / "tokenizer.json");
    const auto tokenizer_json = nlohmann::json::parse(tokenizer_text);
    token_bytes_ = vocabulary_bytes(tokenizer_json);
    auto tokenizer_config = flm::d3::parse_json(read_text(root / "tokenizer_config.json"));
    const auto added = flm::d3::parse_json(tokenizer_json.value("added_tokens", nlohmann::json::array()).dump());
    d1::Config cfg = d1::Config::load(flm::d3::parse_json(read_text(root / "config.json")), tokenizer_config, added,
                                      flm::d3::parse_json(read_text(root / "calibration.json")));
    tokenizer_ = std::make_unique<Tokenizer>(model_path);
    contract_ = std::make_unique<d1::Contract>(
        std::move(cfg), [this](const std::string& s) { return tokenizer_->encode(s); },
        [this](int id) {
            if (id < 0 || static_cast<size_t>(id) >= token_bytes_.size()) throw d1::ContractError("token id out of range");
            return token_bytes_[static_cast<size_t>(id)];
        });

    // the engine
    config_ = std::make_unique<LM_Config>();
    config_->from_pretrained(model_path);
    if (!xclbin_folder.empty()) config_->model_name = xclbin_folder;   // the engine looks its xclbins up under model_name
    npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, npu_device_inst_, enable_preemption);
    engine_ = std::make_unique<d1_npu>(*config_, npu_.get(), MAX_INPUT_TOKENS);
    {
        Q4NX q4nx(model_path);
        engine_->load_weights(q4nx);
    }
    hidden_ = engine_->hidden_size();

    // pictures: the vision tower's weights, and the processor the package records (the one this host code is)
    if (fs::exists(root / "vision_weight.q4nx")) {
        namespace di = flm::decision_image;
        const auto pc = nlohmann::json::parse(read_text(root / "processor_config.json"));
        const auto& ip = pc.at("image_processor");
        const bool same = ip.value("patch_size", 0) == di::PATCH_SIZE && ip.value("merge_size", 0) == di::MERGE_SIZE &&
                          ip.value("temporal_patch_size", 0) == di::TEMPORAL_PATCH_SIZE && ip.value("resample", 0) == 3 &&
                          ip.value("do_convert_rgb", false) && ip.value("do_resize", false) && ip.value("do_rescale", false) &&
                          ip.value("do_normalize", false) &&
                          std::fabs(ip.value("rescale_factor", 0.0) - 1.0 / 255.0) < 1e-12 &&
                          ip.value("image_mean", std::vector<double>{}) == std::vector<double>{0.5, 0.5, 0.5} &&
                          ip.value("image_std", std::vector<double>{}) == std::vector<double>{0.5, 0.5, 0.5} &&
                          // Lfm3VlProcessor takes <|image|> when the file names no image token (d1-2B's)
                          pc.value("vision_markers", true) && pc.value("image_token", std::string("<|image|>")) == "<|image|>";
        if (!same) throw std::runtime_error("processor_config.json: an image processor this build does not run");
        min_pixels_ = ip.at("size").at("shortest_edge").get<int>();
        max_pixels_ = ip.at("size").at("longest_edge").get<int>();
        const auto cfg_json = nlohmann::json::parse(read_text(root / "config.json"));
        vision_max_pixels_ = cfg_json.value("d1_vision_max_pixels", vision_max_pixels_);
        const auto image = tokenizer_->encode("<|image|>");
        if (image.size() != 1 || tokenizer_->encode("<|vision_start|>").size() != 1 ||
            tokenizer_->encode("<|vision_end|>").size() != 1) {
            throw std::runtime_error("tokenizer.json: the picture markup tokens are not single tokens");
        }
        image_token_ = image[0];
        engine_->load_vision((root / "vision_weight.q4nx").string());
        vision_ = true;
    }
    // audio: the audio tower's weights, and the feature extractor the package records (the one the engine runs)
    if (fs::exists(root / "audio_weight.q4nx")) {
        const auto pc = nlohmann::json::parse(read_text(root / "processor_config.json"));
        const auto& fe = pc.at("feature_extractor");
        const bool same = fe.value("sampling_rate", 0) == AUDIO_RATE && fe.value("n_fft", 0) == 400 &&
                          fe.value("hop_length", 0) == 160 && fe.value("win_length", 0) == 400 &&
                          fe.value("feature_size", 0) == 128 && fe.value("encoder_stride", 0) == 8 &&
                          fe.value("log_floor", 0.0) == -12.0 && fe.value("normalization_offset", 0.0) == 4.0 &&
                          fe.value("normalization_divisor", 0.0) == 4.0 && pc.value("audio_markers", false) &&
                          pc.value("audio_token", std::string()) == "<|audio|>";
        if (!same) throw std::runtime_error("processor_config.json: an audio feature extractor this build does not run");
        const auto audio = tokenizer_->encode("<|audio|>");
        if (audio.size() != 1 || tokenizer_->encode("<|vision_start|>").size() != 1 ||
            tokenizer_->encode("<|vision_end|>").size() != 1) {
            throw std::runtime_error("tokenizer.json: the audio markup tokens are not single tokens");
        }
        audio_token_ = audio[0];
        engine_->load_audio((root / "audio_weight.q4nx").string());
        audio_ = true;
    }
    header_print("FLM", "Decision model ready: " << tag_ << ", set size " << contract_->config().set_size
                 << ", max input " << MAX_INPUT_TOKENS << " tokens a sequence" << (vision_ ? ", pictures" : "")
                 << (audio_ ? ", audio" : ""));
}

D1DecisionModel::Picture D1DecisionModel::picture(const d1::Media& m) {
    namespace di = flm::decision_image;
    if (!m.value.is_string()) {
        throw d1::RequestError("a picture is a file path or base64 data (a data: URL), not " +
                               (m.value.is_object() ? std::string("a dict") : d1::py_repr(m.value)));
    }
    const std::string& text = m.value.text;
    std::string file;
    try {
        if (text.compare(0, 5, "data:") == 0) {
            std::string payload;
            flm::d3::split_data_url(text, "image", payload);
            file = flm::d3::decode_base64(payload, MAX_IMAGE_BYTES);
        } else if (m.source == "data") {
            file = flm::d3::decode_base64(text, MAX_IMAGE_BYTES);
        } else {
            std::error_code ec;
            const auto size = std::filesystem::file_size(text, ec);
            if (ec) throw d1::RequestError("cannot open the picture " + text);
            if (size > static_cast<unsigned long long>(MAX_IMAGE_BYTES)) {
                throw d1::RequestError("the picture " + text + " has " + std::to_string(size) + " bytes; at most " +
                                       std::to_string(MAX_IMAGE_BYTES) + " are read");
            }
            file = read_text(text);
        }
    } catch (const flm::d3::ContractError& e) {
        throw d1::RequestError(std::string("a picture's data: ") + e.what());
    } catch (const std::runtime_error& e) {
        if (dynamic_cast<const d1::RequestError*>(&e)) throw;
        throw d1::RequestError("cannot open the picture " + text);
    }
    image_data_t rgb;
    if (!image_reader_.load_image_bytes(file, rgb)) {
        throw d1::RequestError("the picture could not be decoded (send PNG, JPEG or WebP)");
    }
    struct Recycle {
        ImageReader& r;
        image_data_t& im;
        ~Recycle() { r.recycle(im); }
    } recycle{image_reader_, rgb};
    const long long pixels = static_cast<long long>(rgb.width) * rgb.height;
    if (pixels > MAX_IMAGE_SOURCE_PIXELS) {
        throw d1::RequestError("the picture has " + std::to_string(pixels) + " pixels; at most " +
                               std::to_string(MAX_IMAGE_SOURCE_PIXELS) + " are accepted");
    }
    // media.cap_pixels: at most d1_vision_max_pixels, bicubic, each side int(side * scale)
    image_data_t capped;
    Recycle recycle_capped{image_reader_, capped};
    const image_data_t* src = &rgb;
    if (pixels > vision_max_pixels_) {
        const double scale = std::sqrt(static_cast<double>(vision_max_pixels_) / static_cast<double>(pixels));
        const int w = std::max(1, static_cast<int>(rgb.width * scale)), h = std::max(1, static_cast<int>(rgb.height * scale));
        const std::vector<uint8_t> px = di::pil_resize_bicubic(rgb.pixels.data(), rgb.width, rgb.height, w, h);
        if (!image_reader_.from_rgb8(px.data(), h, w, capped)) throw d1::ContractError("could not cap a picture");
        src = &capped;
    }
    // the processor: smart_resize to a multiple of 32, then the patches
    Picture p;
    try {
        const auto [h, w] = flm::d3::smart_resize(src->height, src->width, di::PATCH_SIZE * di::MERGE_SIZE, min_pixels_, max_pixels_);
        p.grid_h = h / di::PATCH_SIZE;
        p.grid_w = w / di::PATCH_SIZE;
    } catch (const flm::d3::ContractError& e) {
        throw d1::RequestError(e.what());
    }
    if (!di::preprocess_image(*src, p.grid_h, p.grid_w, p.patches)) throw d1::ContractError("could not prepare a picture");
    return p;
}

std::vector<float> D1DecisionModel::clip(const d1::Media& m) {
    namespace da = flm::decision_audio;
    std::vector<float> wave;
    int rate = 0;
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
        rate = static_cast<int>(given);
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
                wave = da::to_mono(grid, static_cast<int>(cols));
            } else {             // (channels, samples)
                wave.assign(cols, 0.0f);
                for (size_t j = 0; j < cols; j++) {
                    float acc = 0.0f;
                    for (size_t i = 0; i < rows; i++) acc += grid[i * cols + j];
                    wave[j] = acc / static_cast<float>(rows);
                }
            }
        } else {
            wave.reserve(items.size());
            for (const auto& x : items) wave.push_back(sample(x));
        }
    } else if (m.value.is_string()) {
        const std::string& text = m.value.text;
        std::string file;
        try {
            if (text.compare(0, 5, "data:") == 0) {
                std::string payload;
                flm::d3::split_data_url(text, "audio", payload);
                file = flm::d3::decode_base64(payload, MAX_AUDIO_BYTES);
            } else if (m.source == "data") {
                file = flm::d3::decode_base64(text, MAX_AUDIO_BYTES);
            } else {
                std::error_code ec;
                const auto size = std::filesystem::file_size(text, ec);
                if (ec) throw d1::RequestError("cannot open the audio clip " + text);
                if (size > static_cast<unsigned long long>(MAX_AUDIO_BYTES)) {
                    throw d1::RequestError("the audio clip " + text + " has " + std::to_string(size) + " bytes; at most " +
                                           std::to_string(MAX_AUDIO_BYTES) + " are read");
                }
                file = read_text(text);
            }
        } catch (const flm::d3::ContractError& e) {
            throw d1::RequestError(std::string("an audio clip's data: ") + e.what());
        } catch (const std::runtime_error& e) {
            if (dynamic_cast<const d1::RequestError*>(&e)) throw;
            throw d1::RequestError("cannot open the audio clip " + text);
        }
#ifdef FLM_NO_AUDIO
        // a text-only build has no audio decoders; waveforms still work
        throw d1::RequestError(std::string(flm::kNoAudioMessage) + "; send the clip as a waveform");
#else
        audio::DecodedAudio decoded;
        std::string error;
        if (!audio::decode_audio_file(reinterpret_cast<const uint8_t*>(file.data()), file.size(), decoded, error) ||
            decoded.sample_rate <= 0 || decoded.channels <= 0) {
            throw d1::RequestError("the audio clip could not be decoded (send WAV, FLAC, MP3, Ogg or WebM Opus)");
        }
        rate = decoded.sample_rate;
        wave = da::to_mono(decoded.samples, decoded.channels);
#endif
    } else {
        throw d1::RequestError("an audio clip is a file path, base64 data (a data: URL) or a waveform, not " +
                               (m.value.is_object() ? std::string("a dict") : d1::py_repr(m.value)));
    }
    if (wave.empty()) throw d1::RequestError("the audio clip has no samples");
    for (float x : wave) {
        if (!std::isfinite(x)) throw d1::RequestError("a waveform holds a sample that is not a finite number");
    }
    // refuse before resampling what cannot fit a sequence
    const long long samples = da::resampled_length(static_cast<long long>(wave.size()), rate, AUDIO_RATE);
    if (samples > static_cast<long long>(MAX_INPUT_TOKENS) * 1280) {
        throw d1::RequestError("the audio clip is " + std::to_string(samples / AUDIO_RATE) + " s long; this server reads at most " +
                               std::to_string(static_cast<long long>(MAX_INPUT_TOKENS) * 1280 / AUDIO_RATE) + " s");
    }
    return da::resample(wave, rate, AUDIO_RATE);
}

d1::Logits D1DecisionModel::score(const d1::Plan& plan, const MediaMap& media) {
    const size_t D = static_cast<size_t>(hidden_);
    // per sequence: the engine rows it returns (slot positions, and the state positions a read points over)
    std::vector<d1_sequence> seqs(plan.seqs.size());
    std::vector<std::map<int, size_t>> row_of(plan.seqs.size());
    for (size_t s = 0; s < plan.seqs.size(); s++) {
        const d1::Sequence& q = plan.seqs[s];
        d1_sequence& e = seqs[s];
        e.ids = q.ids;
        // question edges: the state's end, then each question's end (pack_set lays questions 1.. out in order)
        e.edges.push_back(q.state_len);
        int g = 1;
        for (size_t t = static_cast<size_t>(q.state_len); t < q.question.size(); t++) {
            if (q.question[t] == g + 1) {
                e.edges.push_back(static_cast<int>(t));
                g++;
            } else if (q.question[t] != g) {
                throw d1::ContractError("a question's tokens are not contiguous");
            }
        }
        e.edges.push_back(static_cast<int>(q.question.size()));
        // media rows: each item's markup holds one run of its token, in the order of q.media
        size_t at = 0;
        for (const auto& ref : q.media) {
            const auto hit = media.find({ref.question, ref.index});
            if (hit == media.end()) throw d1::ContractError("a media item without its rows");
            const MediaRows& m = hit->second;
            while (at < q.ids.size() && q.ids[at] != m.token) at++;
            size_t end = at;
            while (end < q.ids.size() && q.ids[end] == m.token) end++;
            if (static_cast<int>(end - at) != m.rows) throw d1::ContractError("a media item's markup does not hold its rows");
            e.embeds.push_back({static_cast<int>(at), m.rows, m.data});
            at = end;
        }
    }
    for (const auto& slot : plan.slots) {
        auto& rows = row_of.at(slot.seq);
        rows.emplace(slot.pos, 0);
        if (slot.kind != d1::Slot::Kind::Codes) {
            for (int p = 0; p < static_cast<int>(slot.width); p++) rows.emplace(p, 0);
        }
    }
    for (size_t s = 0; s < seqs.size(); s++) {
        for (auto& [pos, at] : row_of[s]) {
            at = seqs[s].rows.size();
            seqs[s].rows.push_back(pos);
        }
    }

    // passes of at most PASS_ROWS padded rows, in plan order
    std::vector<std::vector<std::vector<float>>> hidden(seqs.size());
    for (size_t b = 0; b < seqs.size();) {
        size_t e = b, rows = 0;
        while (e < seqs.size()) {
            const size_t padded = (seqs[e].ids.size() + 127) / 128 * 128;
            if (e > b && rows + padded > static_cast<size_t>(PASS_ROWS)) break;
            rows += padded;
            e++;
        }
        const std::vector<d1_sequence> pass(seqs.begin() + static_cast<long>(b), seqs.begin() + static_cast<long>(e));
        std::vector<std::vector<buffer<bf16>>> out = engine_->encode_rows(pass);
        for (size_t i = 0; i < out.size(); i++) {
            auto& h = hidden[b + i];
            h.resize(out[i].size());
            for (size_t r = 0; r < out[i].size(); r++) {
                h[r].resize(D);
                const bf16* row = out[i][r].data();
                for (size_t d = 0; d < D; d++) h[r][d] = static_cast<float>(row[d]);
            }
        }
        b = e;
    }

    // the head: code slots over their table's rows of the tied embedding, reads by the pointer
    d1::Logits logits(plan.slots.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<float> emb(D);
    for (size_t i = 0; i < plan.slots.size(); i++) {
        const d1::Slot& slot = plan.slots[i];
        const auto& rows = row_of[slot.seq];
        const std::vector<float>& q = hidden[slot.seq][rows.at(slot.pos)];
        auto& v = logits[i];
        if (slot.kind == d1::Slot::Kind::Codes) {
            v.resize(slot.table->tokens.size());
            for (size_t k = 0; k < v.size(); k++) {
                const bf16* w = engine_->embedding_row(slot.table->tokens[k]);
                float acc = 0.0f;
                for (size_t d = 0; d < D; d++) acc += q[d] * static_cast<float>(w[d]);
                v[k] = acc;
            }
        } else {
            v.resize(slot.width);
            for (size_t p = 0; p < slot.width; p++) {
                const std::vector<float>& k = hidden[slot.seq][rows.at(static_cast<int>(p))];
                float acc = 0.0f;
                for (size_t d = 0; d < D; d++) acc += q[d] * k[d];
                v[p] = acc * scale;
            }
        }
    }
    return logits;
}

DecisionReply D1DecisionModel::system_one(const std::string& raw_body) {
    DecisionReply reply;
    PyValue body;
    try {
        body = flm::d3::parse_json(raw_body);
    } catch (const flm::d3::JsonError& e) {
        reply.status = 422;
        reply.body = {{"detail", std::string("could not read the body as JSON (") + e.what() + ")"}};
        return reply;
    }
    try {
        // the server is strict where the package is lenient: a field it would skip (a d3-style "images", say) must
        // not be answered without
        if (body.is_object()) {
            static const std::set<std::string> known = {"state",         "questions",     "media",   "model",
                                                        "score_readout", "abstain_below", "set_size"};
            for (const auto& [key, value] : body.members) {
                if (known.count(key)) continue;
                std::string detail = "unknown field " + key + " (fields: state, questions, media, model, score_readout, "
                                     "abstain_below, set_size)";
                if (key == "images" || key == "image" || key == "audio" || key == "audios" || key == "video") {
                    detail += "; pictures and audio go in media: [{\"type\": \"image\", \"data\": ...}]";
                }
                throw d1::RequestError(detail);
            }
            const PyValue* questions = body.get("questions");
            if (questions && questions->is_object() && questions->members.empty()) {
                throw d1::RequestError("questions needs at least one question");
            }
        }
        const d1::Request request = contract_->parse(body);
        // each media item: its processor inputs, and its markup with the placeholder expanded
        std::map<std::pair<int, size_t>, Picture> pictures;
        std::map<std::pair<int, size_t>, std::vector<float>> clips;
        const auto markup = [&](const d1::MediaRef& ref, const d1::Media& m) -> std::string {
            if (m.type == "audio" && audio_) {
                std::vector<float> wave = clip(m);
                const int rows = d1_npu::audio_tokens(static_cast<int>(wave.size()));
                clips[{ref.question, ref.index}] = std::move(wave);
                std::string text = "<|vision_start|>";
                for (int i = 0; i < rows; i++) text += "<|audio|>";
                return text + "<|vision_end|>";
            }
            if (m.type == "audio" && !audio_) {   // a package without the audio tower (d1:2b)
                throw d1::RequestError(tag_ + " has no audio input; send text, pictures or a JSON state");
            }
            if (m.type != "image" || !vision_) {
                throw d1::RequestError("this build of " + tag_ + " does not read " + m.type + " yet");
            }
            Picture p = picture(m);
            const int rows = p.grid_h * p.grid_w / 4;
            pictures[{ref.question, ref.index}] = std::move(p);
            std::string text = "<|vision_start|>";
            for (int i = 0; i < rows; i++) text += "<|image|>";
            return text + "<|vision_end|>";
        };
        const d1::Plan plan = contract_->plan(request, markup);
        for (const auto& s : plan.seqs) {
            if (s.ids.size() > static_cast<size_t>(MAX_INPUT_TOKENS)) {
                throw d1::RequestError("a question set of this request is " + std::to_string(s.ids.size()) +
                                       " tokens long; this server reads at most " + std::to_string(MAX_INPUT_TOKENS));
            }
        }
        d1::Logits logits;
        {
            std::lock_guard<std::mutex> lock(turn_);
            // the pictures once a request, whatever sequences hold them
            std::vector<d1_image> images;
            for (const auto& [ref, p] : pictures) images.push_back({p.grid_h, p.grid_w, p.patches.data()});
            std::vector<buffer<bf16>> features;
            if (!images.empty()) features = engine_->encode_images(images);
            // the clips likewise
            std::vector<d1_audio_clip> waves;
            for (const auto& [ref, w] : clips) waves.push_back({static_cast<int>(w.size()), w.data()});
            std::vector<buffer<bf16>> sounds;
            if (!waves.empty()) sounds = engine_->encode_audio(waves);
            MediaMap media;
            size_t i = 0;
            for (const auto& [ref, p] : pictures) {
                media[ref] = {image_token_, p.grid_h * p.grid_w / 4, features[i++].data()};
            }
            i = 0;
            for (const auto& [ref, w] : clips) {
                media[ref] = {audio_token_, d1_npu::audio_tokens(static_cast<int>(w.size())), sounds[i++].data()};
            }
            logits = score(plan, media);
        }
        reply.body = to_json(contract_->answers(request, plan, logits));
    } catch (const d1::RequestError& e) {
        reply.status = 422;
        reply.body = {{"detail", e.what()}};
    }
    return reply;
}

nlohmann::json D1DecisionModel::modalities() const {
    auto out = nlohmann::json::array({"text"});
    if (vision_) out.push_back("image");
    if (audio_) out.push_back("audio");
    return out;
}

std::vector<std::string> D1DecisionModel::question_types() const {
    return {"choice", "noul", "score", "text", "number", "date", "box", "boxes"};
}

void D1DecisionModel::warmup() {
    // one pass per GEMM row bucket typical requests land in (2,048 rows: a state with a full set; 512: one question)
    if (const char* env = std::getenv("D1_WARMUP"); env && std::string(env) == "0") {
        header_print("FLM", "Decision model warmup skipped for " << tag_);
        return;
    }
    std::lock_guard<std::mutex> lock(turn_);
    for (int n : {2000, 480}) {
        d1_sequence s;
        s.ids.assign(static_cast<size_t>(n), 32);
        s.edges = {n / 2, n * 3 / 4, n};
        auto warm = engine_->encode_rows({s});
        (void)warm;
    }
    if (vision_) {   // the vision tower's kernels, one small picture
        std::vector<bf16> patches(static_cast<size_t>(16 * 16) * flm::decision_image::PATCH_DIM, bf16(0.0f));
        auto warm = engine_->encode_images({d1_image{16, 16, patches.data()}});
        (void)warm;
    }
    if (audio_) {   // the audio tower's kernels, one second of silence
        std::vector<float> wave(static_cast<size_t>(AUDIO_RATE), 0.0f);
        auto warm = engine_->encode_audio({d1_audio_clip{AUDIO_RATE, wave.data()}});
        (void)warm;
    }
}
