// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test_d1o_contract.cpp
/// \brief Replays d1o_contract.json (gen_d1o_fixtures.py: the d1-omni-600M package's own request path over the
///        checkpoint's tokenizer) through d1o_contract: every refusal's message, every question's ids and marker
///        positions, and the reply (probabilities to 1e-6) must match.
///
///   test_d1o_contract <d1o_contract.json>

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "decision/d1o_contract.hpp"

using json = nlohmann::ordered_json;
namespace d1o = flm::d1o;
using flm::d3::PyValue;

namespace {

int failures = 0;

std::ostream& fail(const std::string& where) {
    ++failures;
    return std::cerr << "FAIL " << where << ": ";
}

PyValue py(const json& j) { return flm::d3::parse_json(j.dump()); }

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

/// The reply against the package's: same keys in the same order, same strings and integers, floats to 1e-6.
void same(const std::string& where, const PyValue& got, const json& want) {
    if (want.is_number_float()) {
        if (got.kind != PyValue::Kind::Float || std::fabs(got.f - want.get<double>()) > 1e-6) {
            fail(where) << "got " << flm::d3::dumps(got) << ", want " << want.dump() << "\n";
        }
        return;
    }
    if (want.is_object()) {
        if (!got.is_object() || got.members.size() != want.size()) {
            fail(where) << "got " << flm::d3::dumps(got) << ", want " << want.dump() << "\n";
            return;
        }
        size_t k = 0;
        for (auto it = want.begin(); it != want.end(); ++it, ++k) {
            if (got.members[k].first != it.key()) {
                fail(where) << "key " << k << " is " << got.members[k].first << ", want " << it.key() << "\n";
                return;
            }
            same(where + "." + it.key(), got.members[k].second, it.value());
        }
        return;
    }
    if (flm::d3::dumps(got) != flm::d3::dumps(py(want))) {
        fail(where) << "got " << flm::d3::dumps(got) << ", want " << want.dump() << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_d1o_contract <d1o_contract.json>\n";
        return 2;
    }
    std::ifstream f(argv[1], std::ios::binary);
    if (!f) {
        std::cerr << "cannot open " << argv[1] << "\n";
        return 2;
    }
    // ordered_json keeps the package's key order for the reply comparison
    const json fixture = json::parse(f);

    std::unordered_map<std::string, std::vector<int>> texts;
    for (const auto& [text, ids] : fixture.at("texts").items()) texts[text] = ids.get<std::vector<int>>();
    const auto encode = [&](const std::string& text) {
        const auto hit = texts.find(text);
        if (hit == texts.end()) throw std::runtime_error("the package never encoded " + json(text).dump());
        return hit->second;
    };
    const d1o::Contract contract(d1o::Config::load(py(fixture.at("config")), py(fixture.at("tokenizer_config")),
                                                   py(fixture.at("added_tokens"))),
                                 encode);

    int cases = 0, refusals = 0;
    for (const auto& c : fixture.at("cases")) {
        ++cases;
        const std::string name = c.at("name");
        try {
            const PyValue body = flm::d3::parse_json(c.at("body").get<std::string>());
            const d1o::Request request = contract.parse(body);
            const d1o::Plan plan = contract.plan(request, c.at("prefix_rows").get<int>());
            if (c.contains("error")) {
                fail(name) << "answered; the package refuses: " << c.at("error").get<std::string>() << "\n";
                continue;
            }
            const auto& seqs = c.at("seqs");
            if (plan.seqs.size() != seqs.size()) {
                fail(name) << plan.seqs.size() << " sequences, want " << seqs.size() << "\n";
                continue;
            }
            for (size_t i = 0; i < seqs.size(); i++) {
                if (plan.seqs[i].ids != seqs[i].at("ids").get<std::vector<int>>()) {
                    fail(name + " seq " + std::to_string(i)) << "ids differ (" << plan.seqs[i].ids.size() << " vs "
                                                             << seqs[i].at("ids").size() << " tokens)\n";
                }
                if (plan.seqs[i].markers != seqs[i].at("markers").get<std::vector<int>>()) {
                    fail(name + " seq " + std::to_string(i)) << "markers differ\n";
                }
            }
            const d1o::Logits logits = c.at("logits").get<d1o::Logits>();
            same(name, contract.answers(request, plan, logits), c.at("reply"));
        } catch (const d1o::RequestError& e) {
            ++refusals;
            if (!c.contains("error")) {
                fail(name) << "refused (" << e.what() << "); the package answers\n";
            } else if (!ends_with(e.what(), c.at("error").get<std::string>())) {
                fail(name) << "refused with \"" << e.what() << "\", want \"" << c.at("error").get<std::string>() << "\"\n";
            }
        } catch (const std::exception& e) {
            fail(name) << e.what() << "\n";
        }
    }
    std::cout << cases << " cases (" << refusals << " refusals), " << failures << " failures\n";
    return failures ? 1 : 0;
}
