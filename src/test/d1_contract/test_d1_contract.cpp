// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test_d1_contract.cpp
/// \brief Replays contract.json (gen_contract_fixtures.py: the d1 package's own System One path over the checkpoint's
///        tokenizer) through d1_contract: every refusal's message, every sequence's ids, question map, slots and
///        state map, every slot's table, and the answers (probabilities to 1e-6) must match.
///
///   test_d1_contract <contract.json>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "decision/d1_contract.hpp"

using json = nlohmann::json;
namespace d1 = flm::d1;
namespace text = flm::d1::text;
using flm::d3::PyValue;

namespace {

int failures = 0;
int reported = 0;

std::ostream& fail(const std::string& where) {
    ++failures;
    static std::ostringstream sink;
    if (++reported > 200) {
        sink.str("");
        return sink;
    }
    return std::cerr << "FAIL " << where << ": ";
}

PyValue py(const json& j) { return flm::d3::parse_json(j.dump()); }

std::string unhex(const std::string& h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back(static_cast<char>(std::stoi(h.substr(i, 2), nullptr, 16)));
    return out;
}

// gen_contract_fixtures.unit: splitmix64 over the keys, the top 53 bits as [0, 1)
double unit(std::initializer_list<long long> keys) {
    uint64_t h = 0;
    for (long long k : keys) {
        uint64_t x = (h ^ static_cast<uint64_t>(k)) + 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h = x ^ (x >> 31);
    }
    return static_cast<double>(h >> 11) * 0x1.0p-53;
}

constexpr long long CODES = 0, START = 1, END = 2;

std::vector<double> code_scores(long long c, long long seq, long long pos, size_t n) {
    std::vector<double> v(n);
    for (size_t k = 0; k < n; k++) v[k] = unit({c, seq, pos, CODES, static_cast<long long>(k)}) * 8 - 4;
    if (unit({c, seq, pos, CODES, -2}) < 0.6) {
        size_t at = static_cast<size_t>(unit({c, seq, pos, CODES, -1}) * static_cast<double>(n));
        v[at] += 3 + unit({c, seq, pos, CODES, -3}) * 8;
    }
    for (double& x : v) x = static_cast<float>(x);
    return v;
}

std::vector<double> read_scores(long long c, long long seq, long long pos, long long kind, size_t width) {
    std::vector<double> v(width);
    for (size_t k = 0; k < width; k++) v[k] = static_cast<float>(unit({c, seq, pos, kind, static_cast<long long>(k)}) * 8 - 4);
    if (kind == START && width) v[0] = static_cast<float>(unit({c, seq, pos, kind, -1}) * 16 - 6);
    return v;
}

bool close(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    if (std::isinf(a) || std::isinf(b)) return a == b;
    return std::fabs(a - b) <= 1e-6 + 1e-6 * std::fabs(b);
}

/// Equal JSON values: same kinds, keys in the same order, floats to 1e-6.
bool same(const PyValue& got, const PyValue& want, std::string path, std::string& why) {
    using K = PyValue::Kind;
    if (got.kind != want.kind) {
        why = path + ": " + flm::d3::repr(got) + " vs " + flm::d3::repr(want);
        return false;
    }
    switch (got.kind) {
    case K::Null: return true;
    case K::Bool:
        if (got.b != want.b) why = path + ": bool";
        return got.b == want.b;
    case K::Int:
    case K::String:
        if (got.text != want.text) why = path + ": " + flm::d3::repr(got) + " vs " + flm::d3::repr(want);
        return got.text == want.text;
    case K::Float:
        if (!close(got.f, want.f)) why = path + ": " + flm::d3::float_repr(got.f) + " vs " + flm::d3::float_repr(want.f);
        return close(got.f, want.f);
    case K::Array:
        if (got.items.size() != want.items.size()) {
            why = path + ": length " + std::to_string(got.items.size()) + " vs " + std::to_string(want.items.size());
            return false;
        }
        for (size_t i = 0; i < got.items.size(); i++) {
            if (!same(got.items[i], want.items[i], path + "[" + std::to_string(i) + "]", why)) return false;
        }
        return true;
    case K::Object:
        if (got.members.size() != want.members.size()) {
            why = path + ": keys " + flm::d3::dumps(got) + " vs " + flm::d3::dumps(want);
            return false;
        }
        for (size_t i = 0; i < got.members.size(); i++) {
            if (got.members[i].first != want.members[i].first) {
                why = path + ": key " + got.members[i].first + " vs " + want.members[i].first;
                return false;
            }
            if (!same(got.members[i].second, want.members[i].second, path + "." + want.members[i].first, why)) return false;
        }
        return true;
    }
    return true;
}

std::vector<int> expand(const json& runs) {
    std::vector<int> out;
    for (const auto& r : runs) out.insert(out.end(), r[1].get<size_t>(), r[0].get<int>());
    return out;
}

void check_sequences(const std::string& name, const d1::Plan& plan, const json& want,
                     const std::map<std::pair<int, size_t>, std::string>& markup) {
    if (plan.seqs.size() != want.size()) {
        fail(name) << plan.seqs.size() << " sequences, want " << want.size() << "\n";
        return;
    }
    for (size_t j = 0; j < want.size(); j++) {
        const auto& s = plan.seqs[j];
        const auto& w = want[j];
        std::string at = name + " seq " + std::to_string(j);
        if (s.first != w["first"].get<size_t>()) fail(at) << "first " << s.first << "\n";
        if (s.ids != w["ids"].get<std::vector<int>>()) {
            auto ids = w["ids"].get<std::vector<int>>();
            size_t k = 0;
            while (k < std::min(ids.size(), s.ids.size()) && ids[k] == s.ids[k]) k++;
            fail(at) << "ids differ at " << k << " (" << s.ids.size() << " vs " << ids.size() << ")\n  text: "
                     << json(s.text).dump() << "\n";
            continue;
        }
        if (s.state_len != w["state_len"].get<int>()) fail(at) << "state_len " << s.state_len << " vs " << w["state_len"] << "\n";
        if (s.question != expand(w["question"])) fail(at) << "question map\n";
        if (s.ends != w["ends"].get<std::vector<std::vector<int>>>()) fail(at) << "ends " << json(s.ends).dump() << " vs " << w["ends"].dump() << "\n";
        std::vector<std::string> parts;
        for (const auto& ref : s.media) parts.push_back(markup.at({ref.question, ref.index}));
        if (parts != w["parts"].get<std::vector<std::string>>()) fail(at) << "media order\n";
        bool has = w.contains("positions");
        if (has != static_cast<bool>(s.positions)) {
            fail(at) << "positions " << (has ? "missing" : "unexpected") << "\n";
            continue;
        }
        if (!has) continue;
        const auto& p = *s.positions;
        const auto& wp = w["positions"];
        if (text::to_utf8(p.text) != wp["text"].get<std::string>()) fail(at) << "state text " << json(text::to_utf8(p.text)).dump() << "\n";
        json offsets = json::array();
        for (const auto& o : p.offsets) offsets.push_back(o ? json::array({o->first, o->second}) : json(nullptr));
        if (offsets != wp["offsets"]) {
            size_t k = 0;
            while (k < std::min(offsets.size(), wp["offsets"].size()) && offsets[k] == wp["offsets"][k]) k++;
            fail(at) << "offsets differ at " << k << ": " << (k < offsets.size() ? offsets[k].dump() : "end") << " vs "
                     << (k < wp["offsets"].size() ? wp["offsets"][k].dump() : "end") << "\n";
        }
        json paths = json::array();
        for (const auto& [a, b, q] : p.paths) paths.push_back(json::array({a, b, text::to_utf8(q)}));
        if (paths != wp["paths"]) fail(at) << "paths " << paths.dump() << " vs " << wp["paths"].dump() << "\n";
    }
}

void check_slots(const std::string& name, const d1::Plan& plan, const json& want, const json& tables) {
    static const char* kinds[] = {"codes", "start", "end"};
    std::map<std::tuple<size_t, int, std::string>, const json*> by;
    for (const auto& w : want) by[{w["seq"].get<size_t>(), w["pos"].get<int>(), w["kind"].get<std::string>()}] = &w;
    if (by.size() != plan.slots.size()) fail(name) << plan.slots.size() << " slots, want " << by.size() << "\n";
    for (const auto& s : plan.slots) {
        std::string kind = kinds[static_cast<int>(s.kind)];
        std::string at = name + " slot " + std::to_string(s.seq) + "@" + std::to_string(s.pos) + " " + kind;
        auto it = by.find({s.seq, s.pos, kind});
        if (it == by.end()) {
            fail(at) << "not in the package's slots\n";
            continue;
        }
        const json& w = *it->second;
        if (s.question != w["question"].get<size_t>()) fail(at) << "question " << s.question << "\n";
        if (s.kind == d1::Slot::Kind::Codes) {
            const auto& tokens = tables[w["table"].get<size_t>()];
            if (s.table->tokens != tokens.get<std::vector<int>>()) fail(at) << "table tokens\n";
            if (!close(s.temperature, w["temperature"].get<double>())) fail(at) << "temperature " << s.temperature << "\n";
        } else if (s.width != w["width"].get<size_t>()) {
            fail(at) << "width " << s.width << " vs " << w["width"] << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_d1_contract <contract.json>\n";
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) {
        std::cerr << "cannot read " << argv[1] << "\n";
        return 2;
    }
    json fixture = json::parse(in);
    const json& h = fixture["header"];

    std::unordered_map<std::string, std::vector<int>> encoded;
    for (const auto& [t, ids] : h["encode"].items()) encoded[t] = ids.get<std::vector<int>>();
    std::unordered_map<int, std::string> bytes;
    for (const auto& [id, hex] : h["token_bytes"].items()) bytes[std::stoi(id)] = unhex(hex.get<std::string>());

    d1::EncodeFn encode = [&](const std::string& t) {
        auto it = encoded.find(t);
        if (it == encoded.end()) {
            fail("encode") << "a text the package never encoded: " << json(t).dump().substr(0, 300) << "\n";
            throw d1::ContractError("unrecorded text");
        }
        return it->second;
    };
    d1::BytesFn token_bytes = [&](int id) {
        auto it = bytes.find(id);
        if (it == bytes.end()) {
            fail("bytes") << "token " << id << " has no recorded bytes\n";
            throw d1::ContractError("unrecorded token");
        }
        return it->second;
    };

    d1::Config config = d1::Config::load(py(h["config"]), py(h["tokenizer_config"]), py(h["added_tokens"]), py(h["calibration"]));
    if (config.lead != h["lead"].get<std::string>()) fail("config") << "lead " << json(config.lead).dump() << "\n";
    {
        std::vector<std::string> got;
        for (const auto& s : config.specials) got.push_back(text::to_utf8(s));
        auto want = h["specials"].get<std::vector<std::string>>();
        for (size_t i = 1; i < got.size(); i++) {
            if (text::from_utf8(got[i]).size() > text::from_utf8(got[i - 1]).size()) fail("config") << "specials not longest first\n";
        }
        std::sort(got.begin(), got.end());
        std::sort(want.begin(), want.end());
        if (got != want) fail("config") << "specials: " << got.size() << " vs " << want.size() << "\n";
    }
    d1::Contract contract(config, encode, token_bytes);

    size_t cases = 0, refusals = 0;
    for (const auto& c : fixture["cases"]) {
        long long index = static_cast<long long>(cases++);
        std::string name = c["name"].get<std::string>();
        std::map<std::pair<int, size_t>, std::string> markup;
        for (const auto& m : c.value("markup", json::array())) markup[{m[0].get<int>(), m[1].get<size_t>()}] = m[2].get<std::string>();
        d1::MarkupFn markup_fn = [&](const d1::MediaRef& ref, const d1::Media&) {
            auto it = markup.find({ref.question, ref.index});
            if (it == markup.end()) throw d1::ContractError("no markup for a media item");
            return it->second;
        };

        PyValue out;
        d1::Plan plan;
        try {
            d1::Request r = contract.parse(flm::d3::parse_json(c["request"].get<std::string>()));
            plan = contract.plan(r, markup_fn);
            d1::Logits logits;
            for (const auto& s : plan.slots) {
                long long seq = static_cast<long long>(s.seq);
                if (s.kind == d1::Slot::Kind::Codes) {
                    logits.push_back(code_scores(index, seq, s.pos, s.table->tokens.size()));
                } else {
                    logits.push_back(read_scores(index, seq, s.pos, s.kind == d1::Slot::Kind::Start ? START : END, s.width));
                }
            }
            out = contract.answers(r, plan, logits);
        } catch (const d1::RequestError& e) {
            if (!c.contains("error")) {
                fail(name) << "refused: " << e.what() << "\n";
            } else if (e.what() != c["error"]["message"].get<std::string>()) {
                fail(name) << "message\n  got:  " << e.what() << "\n  want: " << c["error"]["message"].get<std::string>() << "\n";
            } else {
                refusals++;
            }
            continue;
        } catch (const std::exception& e) {
            fail(name) << "threw " << e.what() << "\n";
            continue;
        }
        if (c.contains("error")) {
            fail(name) << "answered; want " << c["error"]["type"].get<std::string>() << ": " << c["error"]["message"].get<std::string>() << "\n";
            continue;
        }
        check_sequences(name, plan, c["seqs"], markup);
        check_slots(name, plan, c["slots"], h["tables"]);
        std::string why;
        if (!same(out, flm::d3::parse_json(c["answers"].get<std::string>()), "", why)) fail(name) << "answers " << why << "\n";
    }
    std::cout << cases << " cases (" << refusals << " refusals), " << failures << " failures\n";
    return failures ? 1 : 0;
}
