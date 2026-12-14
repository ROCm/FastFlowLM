// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_contract.cpp
/// \brief The d1-omni System One contract (see the header): prompt.py and modeling_d1.probabilities_batch, line by line.
#include "decision/d1o_contract.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace flm::d1o {

namespace {

const char* const DELIMS[] = {"<|reserved_7|>", "<|reserved_8|>", "<|reserved_9|>", "<|reserved_10|>",
                              "<|reserved_11|>", "<|mask|>"};

std::string type_name(const PyValue& v) {
    switch (v.kind) {
        case PyValue::Kind::Null: return "NoneType";
        case PyValue::Kind::Bool: return "bool";
        case PyValue::Kind::Int: return "int";
        case PyValue::Kind::Float: return "float";
        case PyValue::Kind::String: return "str";
        case PyValue::Kind::Array: return "list";
        case PyValue::Kind::Object: return "dict";
    }
    return "object";
}

/// json.dumps(v, ensure_ascii=False): d3::dumps, except that a number too large for a double (json.loads makes it
/// inf) is written `Infinity` rather than refused, as Python's default allow_nan=True does.
void dump(std::string& out, const PyValue& v) {
    switch (v.kind) {
        case PyValue::Kind::Float:
            if (std::isnan(v.f)) {
                out += "NaN";
            } else if (std::isinf(v.f)) {
                out += v.f > 0 ? "Infinity" : "-Infinity";
            } else {
                out += d3::dumps(v);
            }
            return;
        case PyValue::Kind::Array:
            out += '[';
            for (size_t k = 0; k < v.items.size(); k++) {
                if (k) out += ", ";
                dump(out, v.items[k]);
            }
            out += ']';
            return;
        case PyValue::Kind::Object:
            out += '{';
            for (size_t k = 0; k < v.members.size(); k++) {
                if (k) out += ", ";
                out += d3::dumps(PyValue::string(v.members[k].first));
                out += ": ";
                dump(out, v.members[k].second);
            }
            out += '}';
            return;
        default: out += d3::dumps(v);
    }
}

/// `value not in (None, "")`
bool given(const PyValue* v) { return v && !v->is_null() && !(v->is_string() && v->text.empty()); }

/// Python's `a // b` for b > 0
long long floor_div(long long a, long long b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

std::vector<int> head(std::vector<int> v, long long n) {
    if (n < static_cast<long long>(v.size())) v.resize(static_cast<size_t>(std::max(0LL, n)));
    return v;
}

}  // namespace

// ---- prompt.py ---------------------------------------------------------------------------------------------------

int Question::options() const {
    if (type == Type::Noul) return 2;
    return static_cast<int>(type == Type::Choice ? criteria.members.size() : criteria.items.size());
}

std::string escape(const std::string& text) {
    // re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>"): leftmost matches, no overlap; all ASCII, so bytes are safe
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        if (text.compare(i, 2, "<|") == 0) {
            size_t j = i + 2;
            while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) j++;
            if (j > i + 2 && text.compare(j, 2, "|>") == 0) {
                out += "<\xC2\xA6";   // "<¦" in UTF-8 (U+00A6), spelled as bytes for compilers reading a code page
                out.append(text, i + 2, j - i - 2);
                out += "\xC2\xA6>";
                i = j + 2;
                continue;
            }
        }
        out += text[i++];
    }
    return out;
}

std::string serialize(const PyValue& state) {
    if (state.is_string()) return state.text;
    std::string out;
    dump(out, state);
    return out;
}

// json.dumps(separators=(", ", ": ")) are the default separators, and a parsed request holds nothing `default=str`
// would be called for, so a criterion is written exactly as a state is.
std::string criterion(const PyValue& value) { return serialize(value); }

std::vector<std::string> render_options(const Question& q, bool yes_no, bool audio) {
    std::vector<std::string> out;
    if (q.type == Question::Type::Choice) {
        int i = 0;
        for (const auto& [k, v] : q.criteria.members) {
            const bool bare = v.is_null() || (v.is_string() && v.text.empty());
            if (audio) {
                char code[32];
                std::snprintf(code, sizeof(code), "option_%03d: ", i++);
                out.push_back(code + (bare ? k : criterion(v)));
            } else {
                out.push_back(bare ? k : k + ": " + criterion(v));
            }
        }
        return out;
    }
    if (q.type == Question::Type::Score) {
        for (size_t i = 0; i < q.criteria.items.size(); i++) {
            out.push_back("level " + std::to_string(i) + ": " + criterion(q.criteria.items[i]));
        }
        return out;
    }
    if (audio) return {"false: no", "true: yes"};
    // crit = q.criteria or noul_default or {}
    PyValue crit = PyValue::object();
    if (q.criteria.truthy()) {
        crit = q.criteria;
    } else if (yes_no) {
        crit.set("false", PyValue::string("no"));
        crit.set("true", PyValue::string("yes"));
    }
    // crit.get("false", crit.get("no")): a present "false" wins even when it is null or ""
    const PyValue* f = crit.get("false") ? crit.get("false") : crit.get("no");
    const PyValue* t = crit.get("true") ? crit.get("true") : crit.get("yes");
    return {"false: " + (given(f) ? criterion(*f) : std::string("no, the statement does not hold")),
            "true: " + (given(t) ? criterion(*t) : std::string("yes, the statement holds"))};
}

std::string temperature_key(const Question& q) {
    const int k = q.options();
    return q.type_name + ":" + (k <= 2 ? "2" : k <= 5 ? "3-5" : k <= 10 ? "6-10" : "11+");
}

// ---- config ------------------------------------------------------------------------------------------------------

Config Config::load(const PyValue& config, const PyValue& tokenizer_config, const PyValue& added_tokens) {
    Config c;
    const auto length = [&](const char* key, int& into) {
        if (const PyValue* v = config.get(key); v && v->kind == PyValue::Kind::Int) into = std::stoi(v->text);
    };
    length("max_length", c.max_length);
    length("image_text_length", c.image_text_length);
    length("audio_text_length", c.audio_text_length);
    if (const PyValue* t = config.get("temperatures"); t && t->is_object()) {
        for (const auto& [k, v] : t->members) {
            if (v.kind == PyValue::Kind::Float) c.temperatures[k] = v.f;
            else if (v.kind == PyValue::Kind::Int) c.temperatures[k] = std::stod(v.text);
        }
    }
    std::map<std::string, int> ids;
    for (const auto& a : added_tokens.items) {
        const PyValue* content = a.get("content");
        const PyValue* id = a.get("id");
        if (content && content->is_string() && id && id->kind == PyValue::Kind::Int) ids[content->text] = std::stoi(id->text);
    }
    const auto id_of = [&](const std::string& token) {
        const auto hit = ids.find(token);
        if (hit == ids.end()) throw d1::ContractError("tokenizer.json has no added token " + token);
        return hit->second;
    };
    const PyValue* bos = tokenizer_config.get("bos_token");
    if (!bos || !bos->is_string()) throw d1::ContractError("tokenizer_config.json has no bos_token");
    c.bos = id_of(bos->text);
    c.state = id_of(DELIMS[0]);
    c.q = id_of(DELIMS[1]);
    c.opt = id_of(DELIMS[2]);
    c.opt_end = id_of(DELIMS[3]);
    c.decide = id_of(DELIMS[4]);
    c.mask = id_of(DELIMS[5]);
    return c;
}

// ---- requests ----------------------------------------------------------------------------------------------------

Contract::Contract(Config config, EncodeFn encode) : config_(std::move(config)), encode_(std::move(encode)) {}

std::vector<int> Contract::enc(const std::string& text) const { return encode_(escape(text)); }

Question Contract::ask(const PyValue& q) const {
    // prompt.as_question
    if (!q.is_object() || !q.get("type") || !q.get("instructions")) {
        throw RequestError("a question is a dict with `type`, `instructions` and, for choice and score, `criteria`");
    }
    // FLM: a field the package would skip is refused rather than answered without
    for (const auto& [key, value] : q.members) {
        if (key == "type" || key == "instructions" || key == "criteria") continue;
        throw RequestError("unknown question field " + key + " (fields: type, instructions, criteria)");
    }
    const PyValue& instructions = *q.get("instructions");
    if (const PyValue* kind = instructions.is_object() ? instructions.get("type") : nullptr;
        kind && kind->is_string() && (kind->text == "image" || kind->text == "audio" || kind->text == "video")) {
        throw RequestError("instructions are text; this model does not read a spoken or pictured question");
    }
    // prompt.Question.__post_init__
    Question out;
    const PyValue& type = *q.get("type");
    out.type_name = type.is_string() ? type.text : "";
    if (out.type_name == "choice") out.type = Question::Type::Choice;
    else if (out.type_name == "score") out.type = Question::Type::Score;
    else if (out.type_name == "noul") out.type = Question::Type::Noul;
    else throw RequestError("question type must be one of ['choice', 'noul', 'score'], got " + d1::py_repr(type));
    out.instructions = d1::py_str(instructions);
    if (const PyValue* c = q.get("criteria")) out.criteria = *c;
    const PyValue& c = out.criteria;
    if (out.type == Question::Type::Choice && (!c.is_object() || c.members.size() < 2)) {
        throw RequestError("a choice needs criteria {name: description} with at least two options");
    }
    if (out.type == Question::Type::Score && (!c.is_array() || c.items.size() < 2 || c.items.size() > 10)) {
        throw RequestError("a score needs criteria: a list of 2 to 10 level descriptions, lowest first");
    }
    if (out.type == Question::Type::Noul && !c.is_null() && !c.is_object()) {
        throw RequestError("noul criteria are optional: {\"true\": \"...\", \"false\": \"...\"} (or \"yes\", \"no\")");
    }
    return out;
}

Request Contract::parse(const PyValue& body) const {
    if (!body.is_object()) throw RequestError("the request is a JSON object: {\"state\": ..., \"questions\": {...}}");
    for (const auto& [key, value] : body.members) {
        if (key == "state" || key == "questions" || key == "media" || key == "model") continue;
        std::string detail = "unknown field " + key + " (fields: state, questions, media, model)";
        if (key == "images" || key == "image" || key == "audio" || key == "audios" || key == "video") {
            detail += "; pictures and audio go in media: [{\"type\": \"image\", \"data\": ...}]";
        }
        throw RequestError(detail);
    }
    Request r;
    if (const PyValue* s = body.get("state")) r.state = *s;
    const PyValue* questions = body.get("questions");
    if (!questions || !questions->is_object()) {
        throw RequestError("questions are a dict of name to question, {\"refund\": {\"type\": \"noul\", \"instructions\": "
                           "\"Is it a refund request?\"}}, not " + (questions ? type_name(*questions) : std::string("NoneType")));
    }
    if (questions->members.empty()) throw RequestError("questions needs at least one question");
    for (const auto& [name, q] : questions->members) {
        try {
            r.questions.emplace_back(name, ask(q));
        } catch (const RequestError& e) {
            throw RequestError("question " + d1::py_repr(PyValue::string(name)) + ": " + e.what());
        }
    }
    r.media = d1::media_list(body.get("media"));
    size_t images = 0, clips = 0;
    for (const Media& m : r.media) {
        if (m.type == "video") throw RequestError("this model reads images and audio, not video");
        (m.type == "image" ? images : clips)++;
    }
    if (images && clips) throw RequestError("a request carries images or audio, not both");
    if (clips > 1) throw RequestError("a request carries one audio clip, not " + std::to_string(clips));
    r.prefix = images ? Prefix::Images : clips ? Prefix::Audio : Prefix::None;
    return r;
}

// ---- sequences ---------------------------------------------------------------------------------------------------

Sequence Contract::encode(const PyValue& state, const Question& q, int max_len, bool yes_no, bool audio) const {
    const std::vector<std::string> opts = render_options(q, yes_no, audio);
    const long long k = static_cast<long long>(opts.size());
    // the option block gets max(96, min(24k + 32, max_len / 2)) tokens, shared out evenly
    const long long budget = std::max(96LL, std::min(k * 24 + 32, static_cast<long long>(max_len) / 2));
    const long long per = std::max(2LL, floor_div(budget - 3 * k, k));
    std::vector<int> question = {config_.q};
    for (int id : enc(q.instructions)) question.push_back(id);
    question = head(std::move(question), std::max(16LL, budget));
    std::vector<int> markers;
    for (const std::string& text : opts) {
        markers.push_back(static_cast<int>(question.size()) + 1);
        question.push_back(config_.opt);
        question.push_back(config_.mask);
        for (int id : head(enc(" " + text), per)) question.push_back(id);
        question.push_back(config_.opt_end);
    }
    question.push_back(config_.decide);
    // the state is truncated on the right to the room that is left
    const long long room = std::max(0LL, static_cast<long long>(max_len) - static_cast<long long>(question.size()) - 2);
    std::vector<int> state_ids = {config_.state};
    for (int id : head(enc(serialize(state)), room)) state_ids.push_back(id);
    Sequence s;
    s.ids.push_back(config_.bos);
    s.ids.insert(s.ids.end(), state_ids.begin(), state_ids.end());
    s.ids.insert(s.ids.end(), question.begin(), question.end());
    s.ids = head(std::move(s.ids), max_len);
    for (int m : markers) s.markers.push_back(m + 1 + static_cast<int>(state_ids.size()));
    if (s.markers.back() >= max_len) throw RequestError("the options do not fit in the context");
    return s;
}

Plan Contract::plan(const Request& r, int prefix_rows) const {
    // modeling_d1.probabilities_batch
    int max_len = config_.max_length;
    bool yes_no = false, spoken = false;
    PyValue state = r.state;
    if (r.prefix == Prefix::Images) {
        max_len = config_.image_text_length;
        yes_no = true;
    } else if (r.prefix == Prefix::Audio) {
        max_len = config_.audio_text_length;
        yes_no = spoken = true;
        if (state.is_null()) state = PyValue::object();   // how the audio questions were trained
    } else {
        prefix_rows = 0;
    }
    max_len = std::min(max_len, config_.max_length - prefix_rows);
    if (max_len < 64) {
        throw RequestError("the media take " + std::to_string(prefix_rows) + " of the " +
                           std::to_string(config_.max_length) + " positions; send fewer images");
    }
    if (state.is_null()) state = PyValue::string("");
    Plan plan;
    plan.prefix_rows = prefix_rows;
    for (const auto& [name, q] : r.questions) {
        try {
            plan.seqs.push_back(encode(state, q, max_len, yes_no, spoken));
        } catch (const RequestError& e) {
            throw RequestError("question " + d1::py_repr(PyValue::string(name)) + ": " + e.what());
        }
        plan.usage += prefix_rows + static_cast<long long>(plan.seqs.back().ids.size());
    }
    return plan;
}

// ---- answers -----------------------------------------------------------------------------------------------------

std::vector<double> Contract::probabilities(const Question& q, const std::vector<double>& scores, bool calibrate) const {
    const size_t n = static_cast<size_t>(q.options());
    if (scores.size() < n) throw d1::ContractError("fewer option scores than options");
    std::vector<double> z(scores.begin(), scores.begin() + static_cast<long>(n));
    if (calibrate) {
        // temperatures.get(temperature_key(q), temperatures.get(q.type, 1.0))
        double t = 1.0;
        if (auto hit = config_.temperatures.find(temperature_key(q)); hit != config_.temperatures.end()) {
            t = hit->second;
        } else if (auto type = config_.temperatures.find(q.type_name); type != config_.temperatures.end()) {
            t = type->second;
        }
        for (double& x : z) x /= t;
    }
    const double top = *std::max_element(z.begin(), z.end());
    double sum = 0;
    for (double& x : z) sum += (x = std::exp(x - top));
    for (double& x : z) x /= sum;
    if (q.type == Question::Type::Noul) std::reverse(z.begin(), z.end());   // the model reads a noul as [false, true]
    return z;
}

PyValue Contract::answers(const Request& r, const Plan& plan, const Logits& logits) const {
    if (logits.size() != r.questions.size()) throw d1::ContractError("one score row per question expected");
    PyValue answers = PyValue::object();
    for (size_t i = 0; i < r.questions.size(); i++) {
        const auto& [name, q] = r.questions[i];
        const std::vector<double> p = probabilities(q, logits[i], r.prefix == Prefix::None);
        PyValue a = PyValue::object();
        a.set("type", PyValue::string(q.type_name));
        if (q.type == Question::Type::Noul) {
            a.set("noul", PyValue::number(p[0]));
            answers.set(name, std::move(a));
            continue;
        }
        const size_t best = static_cast<size_t>(std::max_element(p.begin(), p.end()) - p.begin());   // the first max
        PyValue probs = PyValue::object();
        if (q.type == Question::Type::Choice) {
            for (size_t k = 0; k < p.size(); k++) probs.set(q.criteria.members[k].first, PyValue::number(p[k]));
            a.set("choice", PyValue::string(q.criteria.members[best].first));
            a.set("confidence", PyValue::number(p[best]));
            a.set("probabilities", std::move(probs));
        } else {
            double score = 0;
            PyValue legend = PyValue::object();
            for (size_t k = 0; k < p.size(); k++) {
                score += static_cast<double>(k) * p[k];
                probs.set(std::to_string(k), PyValue::number(p[k]));
                legend.set(std::to_string(k), PyValue::string(criterion(q.criteria.items[k])));
            }
            a.set("score", PyValue::number(score));
            a.set("confidence", PyValue::number(p[best]));
            a.set("probabilities", std::move(probs));
            a.set("legend", std::move(legend));
        }
        answers.set(name, std::move(a));
    }
    PyValue usage = PyValue::object();
    usage.set("input_tokens", PyValue::integer(std::to_string(plan.usage)));
    usage.set("output_tokens", PyValue::integer("0"));
    PyValue out = PyValue::object();
    out.set("answers", std::move(answers));
    out.set("usage", std::move(usage));
    return out;
}

}  // namespace flm::d1o
