// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test_d1_text.cpp
/// \brief Replays fixtures/text.jsonl (gen_text_fixtures.py: Python 3.12 running the d1 package's parsing.py and
///        `re`) through d1_text and d1_parsing; every answer must be identical.
///
///   test_d1_text <fixtures/text.jsonl>

#include <charconv>
#include <fstream>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "decision/d1_parsing.hpp"
#include "decision/d1_text.hpp"

using json = nlohmann::json;
namespace text = flm::d1::text;
namespace parsing = flm::d1::parsing;
using text::ustr;

namespace {

int failures = 0;

json spans_of(const text::Regex::Match& m, int groups) {
    json out = json::array();
    for (int g = 0; g <= groups; ++g) out.push_back({m.start(g), m.end(g)});
    return out;
}

json u8(const ustr& s) { return text::to_utf8(s); }

json run(const std::string& op, const json& a) {
    if (op == "finditer" || op == "fullmatch") {
        text::Regex re(std::string_view(a[0].get_ref<const std::string&>()),
                       a[1].get<int>() ? text::Regex::IGNORECASE : 0);
        ustr s = text::from_utf8(a[2].get<std::string>());
        if (op == "fullmatch") {
            auto m = re.fullmatch(s);
            return m ? spans_of(*m, re.groups()) : json(nullptr);
        }
        json out = json::array();
        for (const auto& m : re.finditer(s)) out.push_back(spans_of(m, re.groups()));
        return out;
    }
    try {
        if (op == "parse_number") {
            std::optional<ustr> unit;
            if (!a[2].is_null()) unit = text::from_utf8(a[2].get<std::string>());
            auto n = parsing::parse_number(text::from_utf8(a[0].get<std::string>()),
                                           text::from_utf8(a[1].get<std::string>()), unit);
            if (n.kind == parsing::Number::INT) return {{"int", n.digits}};
            if (n.kind == parsing::Number::FLOAT) return {{"float", n.value}};
            return nullptr;
        }
        if (op == "written_unit") {
            auto u = parsing::written_unit(text::from_utf8(a[0].get<std::string>()));
            return u ? u8(*u) : json(nullptr);
        }
        if (op == "parse_date") {
            auto [v, amb] = parsing::parse_date(text::from_utf8(a[0].get<std::string>()),
                                                text::from_utf8(a[1].get<std::string>()));
            return json::array({v ? json(*v) : json(nullptr), amb});
        }
        if (op == "date_order") {
            auto o = parsing::date_order(text::from_utf8(a[0].get<std::string>()));
            return o ? json(*o) : json(nullptr);
        }
    } catch (const parsing::PyError& e) {
        std::string what = e.what();
        return {{"error", what.substr(0, what.find(':'))}};
    }
    if (op == "str") {
        ustr s = text::from_utf8(a[0].get<std::string>());
        json words = json::array();
        for (const ustr& w : text::split(s)) words.push_back(u8(w));
        return json::array({u8(text::casefold(s)), u8(text::lower(s)), u8(text::fold(s)), u8(ustr(text::strip(s))),
                            words, text::all_alnum(s), text::all_alpha(s), text::all_digit(s),
                            text::all_decimal(s)});
    }
    throw std::runtime_error("unknown op " + op);
}

/// expected floats are Python reprs: compare as doubles
bool same(const json& got, const json& want) {
    if (want.is_object() && want.contains("float") && got.is_object() && got.contains("float")) {
        const std::string& s = want["float"].get_ref<const std::string&>();
        double v = 0;
        std::from_chars(s.data(), s.data() + s.size(), v);
        return got["float"].get<double>() == v;
    }
    return got == want;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: test_d1_text <text.jsonl>\n";
        return 2;
    }
    std::ifstream f(argv[1]);
    if (!f) {
        std::cerr << "cannot open " << argv[1] << "\n";
        return 2;
    }
    std::string line;
    int cases = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        json c = json::parse(line);
        ++cases;
        json got;
        try {
            got = run(c["op"], c["args"]);
        } catch (const std::exception& e) {
            got = {{"exception", e.what()}};
        }
        if (!same(got, c["expect"])) {
            if (failures < 40)
                std::cerr << "FAIL " << c["op"].get<std::string>() << " " << c["args"].dump() << "\n  want "
                          << c["expect"].dump() << "\n  got  " << got.dump() << "\n";
            ++failures;
        }
    }
    std::cout << cases << " cases, " << failures << " failures\n";
    return failures ? 1 : 0;
}
