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
#include <sstream>

#include "AutoDecisionModel/auto_decision_model.hpp"   // DecisionReply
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

}  // namespace

D1DecisionModel::D1DecisionModel(flm_rt::device* npu_device_inst, std::string model_tag)
    : npu_device_inst_(npu_device_inst), tag_(std::move(model_tag)) {}

D1DecisionModel::~D1DecisionModel() = default;

void D1DecisionModel::load_model(const std::string& model_path, bool enable_preemption) {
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
    npu_ = std::make_unique<npu_xclbin_manager>(npu_device::device_npu2, npu_device_inst_, enable_preemption);
    engine_ = std::make_unique<d1_npu>(*config_, npu_.get(), MAX_INPUT_TOKENS);
    {
        Q4NX q4nx(model_path);
        engine_->load_weights(q4nx);
    }
    hidden_ = engine_->hidden_size();
    header_print("FLM", "Decision model ready: " << tag_ << ", set size " << contract_->config().set_size
                 << ", max input " << MAX_INPUT_TOKENS << " tokens a sequence");
}

d1::Logits D1DecisionModel::score(const d1::Plan& plan) {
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
        const d1::Request request = contract_->parse(body);
        const auto markup = [](const d1::MediaRef&, const d1::Media& m) -> std::string {
            throw d1::RequestError("this build of " + std::string("d1-omni:2b") + " does not read " + m.type + " yet");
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
            logits = score(plan);
        }
        reply.body = to_json(contract_->answers(request, plan, logits));
    } catch (const d1::RequestError& e) {
        reply.status = 422;
        reply.body = {{"detail", e.what()}};
    }
    return reply;
}

nlohmann::json D1DecisionModel::modalities() const {
    return nlohmann::json::array({"text"});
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
}
