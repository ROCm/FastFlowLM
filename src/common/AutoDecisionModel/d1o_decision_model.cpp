// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_decision_model.cpp
/// \brief D1oDecisionModel: the d1o contract around the d1o_npu engine (see the header).
#include "AutoDecisionModel/d1o_decision_model.hpp"

#include <cstdlib>
#include <filesystem>

#include "AutoDecisionModel/auto_decision_model.hpp"   // DecisionReply
#include "AutoDecisionModel/d1_media.hpp"
#include "AutoDecisionModel/decision_audio.hpp"
#include "lm_config.hpp"
#include "models/d1o/flm/aie2p/d1o_npu.hpp"
#include "tokenizer/tokenizer.hpp"
#include "utils/utils.hpp"

namespace {

namespace d1 = flm::d1;
namespace d1o = flm::d1o;
using flm::d1_media::read_file;
using flm::d3::PyValue;

/// The head's question-type embedding row (prompt.QTYPES).
int qtype(d1o::Question::Type t) {
    switch (t) {
        case d1o::Question::Type::Choice: return 0;
        case d1o::Question::Type::Score: return 1;
        case d1o::Question::Type::Noul: return 2;
    }
    return 0;
}

}  // namespace

D1oDecisionModel::D1oDecisionModel(flm_rt::device* npu_device_inst, std::string model_tag)
    : npu_device_inst_(npu_device_inst), tag_(std::move(model_tag)) {}

D1oDecisionModel::~D1oDecisionModel() = default;

void D1oDecisionModel::load_model(const std::string& model_path, bool enable_preemption) {
    namespace fs = std::filesystem;
    const fs::path root(model_path);
    header_print("FLM", "Loading decision model: " << model_path);

    // the contract: config.json's lengths and temperatures, and the delimiter tokens
    tokenizer_ = std::make_unique<Tokenizer>(model_path);
    const auto tokenizer_json = nlohmann::json::parse(read_file(root / "tokenizer.json"));
    contract_ = std::make_unique<d1o::Contract>(
        d1o::Config::load(flm::d3::parse_json(read_file(root / "config.json")),
                          flm::d3::parse_json(read_file(root / "tokenizer_config.json")),
                          flm::d3::parse_json(tokenizer_json.value("added_tokens", nlohmann::json::array()).dump())),
        [this](const std::string& s) { return tokenizer_->encode(s); });

    // the engine, on the xclbins of the package's folder (LM_Config resolves where they are installed)
    LM_Config paths;
    paths.from_pretrained(model_path);
    npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, npu_device_inst_, enable_preemption);
    engine_ = std::make_unique<d1o_npu>(model_path, utils::path_join(paths.exec_path, "xclbins", paths.model_name), npu_.get());
    header_print("FLM", "Decision model ready: " << tag_ << ", max length " << contract_->config().max_length
                 << (engine_->has_vision() ? ", images" : "") << (engine_->has_audio() ? ", audio" : ""));
}

std::vector<d1o_crop> D1oDecisionModel::crops(const d1::Media& m) {
    if (!m.value.is_string()) {
        throw d1::RequestError("an image is a file path or base64 data (a data: URL), not " +
                               (m.value.is_object() ? std::string("a dict") : d1::py_repr(m.value)));
    }
    const std::string file = flm::d1_media::item_bytes(m, "image", "picture", MAX_IMAGE_BYTES);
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
    return d1o_image_crops(rgb.pixels.data(), rgb.width, rgb.height);
}

std::vector<float> D1oDecisionModel::clip(const d1::Media& m) {
    const flm::d1_media::Wave w = flm::d1_media::audio_wave(m, MAX_AUDIO_BYTES);
    return flm::decision_audio::resample(w.samples, w.rate, AUDIO_RATE);
}

DecisionReply D1oDecisionModel::system_one(const std::string& raw_body) {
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
        const d1o::Request request = contract_->parse(body);
        // the media prefix's inputs, and its rows (known before the towers run, so an oversized request is refused
        // by plan() without running them)
        std::vector<d1o_crop> all_crops;
        std::vector<float> wave;
        int prefix_rows = 0;
        if (request.prefix == d1o::Prefix::Images) {
            if (!engine_->has_vision()) throw d1::RequestError("this package of " + tag_ + " does not read images");
            for (const d1::Media& m : request.media) {
                for (d1o_crop& c : crops(m)) {
                    prefix_rows += c.ph / 2 * (c.pw / 2);
                    all_crops.push_back(std::move(c));
                }
            }
        } else if (request.prefix == d1o::Prefix::Audio) {
            if (!engine_->has_audio()) throw d1::RequestError("this package of " + tag_ + " does not read audio");
            wave = clip(request.media.front());
            prefix_rows = d1o_npu::audio_rows(wave.size());
        }
        const d1o::Plan plan = contract_->plan(request, prefix_rows);
        std::vector<d1o_question> qs;
        for (size_t i = 0; i < plan.seqs.size(); i++) {
            qs.push_back({plan.seqs[i].ids, plan.seqs[i].markers, qtype(request.questions[i].second.type)});
        }
        std::vector<std::vector<float>> scores;
        {
            std::lock_guard<std::mutex> lock(turn_);
            std::vector<float> prefix;
            if (!all_crops.empty()) prefix = engine_->encode_crops(all_crops);
            if (!wave.empty()) prefix = engine_->encode_audio(wave.data(), wave.size());
            scores = engine_->score(prefix.empty() ? nullptr : prefix.data(), prefix_rows, qs);
        }
        d1o::Logits logits(scores.size());
        for (size_t i = 0; i < scores.size(); i++) logits[i].assign(scores[i].begin(), scores[i].end());
        auto answers_body = flm::d1_media::to_json(contract_->answers(request, plan, logits));
        reply.body = nlohmann::ordered_json::object();
        reply.body["model"] = tag_;
        for (auto& [k, v] : answers_body.items()) reply.body[k] = std::move(v);
    } catch (const d1::RequestError& e) {
        reply.status = 422;
        reply.body = {{"detail", e.what()}};
    }
    return reply;
}

nlohmann::json D1oDecisionModel::modalities() const {
    auto out = nlohmann::json::array({"text"});
    if (engine_->has_vision()) out.push_back("image");
    if (engine_->has_audio()) out.push_back("audio");
    return out;
}

std::vector<std::string> D1oDecisionModel::question_types() const { return {"choice", "noul", "score"}; }

void D1oDecisionModel::warmup() {
    if (const char* env = std::getenv("D1_WARMUP"); env && std::string(env) == "0") {
        header_print("FLM", "Decision model warmup skipped for " << tag_);
        return;
    }
    std::lock_guard<std::mutex> lock(turn_);
    // one question of a typical length (the GEMM's row buckets and the attention), then each tower once; the
    // towers' weights load here rather than on the first request that needs them
    d1o_question q;
    q.ids.assign(200, contract_->config().bos);
    q.markers = {100, 150};
    auto warm = engine_->score(nullptr, 0, {q});
    if (engine_->has_vision()) {   // one 256 px crop
        d1o_crop c;
        c.ph = c.pw = 16;
        c.pixels.assign(static_cast<size_t>(c.ph * c.pw) * 768, 0.0f);
        const std::vector<float> rows = engine_->encode_crops({c});
        warm = engine_->score(rows.data(), c.ph / 2 * (c.pw / 2), {q});
    }
    if (engine_->has_audio()) {   // one second of silence
        const std::vector<float> wave(AUDIO_RATE, 0.0f);
        const std::vector<float> rows = engine_->encode_audio(wave.data(), wave.size());
        warm = engine_->score(rows.data(), d1o_npu::audio_rows(wave.size()), {q});
    }
    (void)warm;
}
