// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_contract.cpp
/// \brief The d1 System One contract, line for line with the upstream package (see d1_contract.hpp).
/// \author FastFlowLM Team
/// \date 2026-12-10
#include "decision/d1_contract.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>

#include "decision/d1_parsing.hpp"
#include "decision/py_math.hpp"

namespace flm::d1 {

namespace {

using text::from_utf8;
using text::to_utf8;

constexpr char32_t BREAK = U'\u200B';   // prompt.BREAK: after a special token's first character
constexpr char32_t SPOKEN = U'\uE000';  // media.SPOKEN: a spoken question's place in its suffix
const std::string IM_START = "<|im_start|>";
const std::string IM_END = "<|im_end|>";
const char* const QUESTION_TYPES[] = {"noul", "choice", "score", "text", "number", "date", "box", "boxes"};
const char* const KINDS[] = {"image", "audio", "video"};
const char* const EDGES[] = {"top", "bottom", "left", "right"};
constexpr int INSTANCES = 16;      // box.INSTANCES
constexpr int MAX_INSTANCES = 64;  // box.MAX_INSTANCES
constexpr int DRAWS = 512;         // box.DRAWS

const std::string CHOICE_HINT = "\"criteria\" names the options: {\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}";
const std::string SCORE_HINT = "\"criteria\" lists 2 to 10 levels, lowest first: [\"Can wait\", \"Today\", \"Now\"]";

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

/// int or float (a bool is an int in Python, so it counts where Python compares it as one)
bool is_real(const PyValue& v, bool bools) {
    return v.kind == PyValue::Kind::Int || v.kind == PyValue::Kind::Float || (bools && v.kind == PyValue::Kind::Bool);
}

double as_double(const PyValue& v) {
    switch (v.kind) {
        case PyValue::Kind::Int: return std::strtod(v.text.c_str(), nullptr);
        case PyValue::Kind::Float: return v.f;
        case PyValue::Kind::Bool: return v.b ? 1.0 : 0.0;
        default: return std::numeric_limits<double>::quiet_NaN();
    }
}

/// A JSON integer's value when it lies in [lo, hi]; nothing otherwise.
std::optional<long long> small_int(const PyValue& v, long long lo, long long hi) {
    if (v.kind != PyValue::Kind::Int) return std::nullopt;
    const std::string& t = v.text;
    size_t digits = t.size() - (t[0] == '-' ? 1 : 0);
    if (digits > 18) {
        return std::nullopt;
    }
    long long x = std::strtoll(t.c_str(), nullptr, 10);
    if (x < lo || x > hi) return std::nullopt;
    return x;
}

bool isclose(double a, double b, double rel = 1e-9, double abs_tol = 0.0) {
    if (a == b) return true;
    if (std::isinf(a) || std::isinf(b)) return false;
    double diff = std::fabs(b - a);
    return diff <= std::fabs(rel * b) || diff <= std::fabs(rel * a) || diff <= abs_tol;
}

/// round(x) of a float: half to even
double py_round(double x) {
    std::fesetround(FE_TONEAREST);
    return std::nearbyint(x);
}

/// str(int(x)) of an integral double
std::string int_text(double x) {
    char b[400];
    std::snprintf(b, sizeof(b), "%.0f", x);
    std::string s(b);
    return s == "-0" ? "0" : s;
}

std::string repr_text(const std::string& s) {
    ustr u = from_utf8(s);
    char32_t quote = U'\'';
    if (u.find(U'\'') != ustr::npos && u.find(U'"') == ustr::npos) quote = U'"';
    ustr out(1, quote);
    char b[16];
    for (char32_t c : u) {
        if (c == quote || c == U'\\') {
            out += U'\\';
            out += c;
        } else if (c == U'\t') {
            out += U"\\t";
        } else if (c == U'\n') {
            out += U"\\n";
        } else if (c == U'\r') {
            out += U"\\r";
        } else if (c < U' ' || c == 0x7F) {
            std::snprintf(b, sizeof(b), "\\x%02x", static_cast<unsigned>(c));
            out += from_utf8(b);
        } else if (c < 0x7F || text::is_printable(c)) {
            out += c;
        } else {
            if (c <= 0xFF) std::snprintf(b, sizeof(b), "\\x%02x", static_cast<unsigned>(c));
            else if (c <= 0xFFFF) std::snprintf(b, sizeof(b), "\\u%04x", static_cast<unsigned>(c));
            else std::snprintf(b, sizeof(b), "\\U%08x", static_cast<unsigned>(c));
            out += from_utf8(b);
        }
    }
    out += quote;
    return to_utf8(out);
}

void dump_text(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

void dump_indent(std::string& out, const PyValue& v, int level) {
    switch (v.kind) {
        case PyValue::Kind::Null: out += "null"; return;
        case PyValue::Kind::Bool: out += v.b ? "true" : "false"; return;
        case PyValue::Kind::Int: out += v.text; return;
        case PyValue::Kind::Float:
            if (std::isnan(v.f)) out += "NaN";
            else if (std::isinf(v.f)) out += v.f > 0 ? "Infinity" : "-Infinity";
            else out += d3::float_repr(v.f);
            return;
        case PyValue::Kind::String: dump_text(out, v.text); return;
        case PyValue::Kind::Array:
            if (v.items.empty()) {
                out += "[]";
                return;
            }
            out += "[";
            for (size_t k = 0; k < v.items.size(); k++) {
                out += k ? ",\n" : "\n";
                out += std::string(2 * (level + 1), ' ');
                dump_indent(out, v.items[k], level + 1);
            }
            out += "\n" + std::string(2 * level, ' ') + "]";
            return;
        case PyValue::Kind::Object:
            if (v.members.empty()) {
                out += "{}";
                return;
            }
            out += "{";
            for (size_t k = 0; k < v.members.size(); k++) {
                out += k ? ",\n" : "\n";
                out += std::string(2 * (level + 1), ' ');
                dump_text(out, v.members[k].first);
                out += ": ";
                dump_indent(out, v.members[k].second, level + 1);
            }
            out += "\n" + std::string(2 * level, ' ') + "}";
            return;
    }
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    size_t at = 0;
    while ((at = s.find(from, at)) != std::string::npos) {
        s.replace(at, from.size(), to);
        at += to.size();
    }
    return s;
}

std::string utf8(char32_t c) { return to_utf8(ustr(1, c)); }

// ---- json_spans.py --------------------------------------------------------------------------------------------

struct JsonScan {
    const ustr& t;
    std::vector<std::tuple<long, long, ustr>> ranges;

    [[noreturn]] void fail(const char* what) { throw ContractError(std::string("string_paths: ") + what); }
    size_t skip(size_t at) const {
        while (at < t.size() && text::is_space(t[at])) at++;
        return at;
    }
    char32_t at_(size_t i) {
        if (i >= t.size()) fail("unexpected end");
        return t[i];
    }
    /// json.JSONDecoder().raw_decode at `at` of a string: its value and end
    std::pair<ustr, size_t> string(size_t at) {
        if (at_(at) != U'"') fail("expected a string");
        ustr out;
        size_t i = at + 1;
        while (true) {
            char32_t c = at_(i);
            if (c == U'"') return {out, i + 1};
            if (c < 0x20) fail("control character");
            if (c != U'\\') {
                out += c;
                i++;
                continue;
            }
            char32_t e = at_(i + 1);
            i += 2;
            switch (e) {
                case U'"': out += U'"'; break;
                case U'\\': out += U'\\'; break;
                case U'/': out += U'/'; break;
                case U'b': out += U'\b'; break;
                case U'f': out += U'\f'; break;
                case U'n': out += U'\n'; break;
                case U'r': out += U'\r'; break;
                case U't': out += U'\t'; break;
                case U'u': {
                    auto hex4 = [&](size_t p) -> long {
                        long v = 0;
                        for (size_t k = 0; k < 4; k++) {
                            char32_t h = at_(p + k);
                            int d = h >= U'0' && h <= U'9' ? int(h - U'0') : h >= U'a' && h <= U'f' ? int(h - U'a' + 10)
                                    : h >= U'A' && h <= U'F' ? int(h - U'A' + 10) : -1;
                            if (d < 0) fail("bad \\u escape");
                            v = v * 16 + d;
                        }
                        return v;
                    };
                    long u = hex4(i);
                    i += 4;
                    if (u >= 0xD800 && u <= 0xDBFF && i + 1 < t.size() && t[i] == U'\\' && t[i + 1] == U'u') {
                        long lo = hex4(i + 2);
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            u = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                            i += 6;
                        }
                    }
                    out += static_cast<char32_t>(u);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }
    size_t scalar_end(size_t at) {
        static const char32_t* const words[] = {U"null", U"true", U"false", U"NaN", U"Infinity", U"-Infinity"};
        for (const char32_t* w : words) {
            ustr word(w);
            if (t.compare(at, word.size(), word) == 0) return at + word.size();
        }
        size_t i = at;
        if (i < t.size() && t[i] == U'-') i++;
        size_t d0 = i;
        while (i < t.size() && t[i] >= U'0' && t[i] <= U'9') i++;
        if (i == d0) fail("expected a value");
        if (i + 1 < t.size() && t[i] == U'.' && t[i + 1] >= U'0' && t[i + 1] <= U'9') {
            i++;
            while (i < t.size() && t[i] >= U'0' && t[i] <= U'9') i++;
        }
        if (i < t.size() && (t[i] == U'e' || t[i] == U'E')) {
            size_t j = i + 1;
            if (j < t.size() && (t[j] == U'+' || t[j] == U'-')) j++;
            if (j < t.size() && t[j] >= U'0' && t[j] <= U'9') {
                while (j < t.size() && t[j] >= U'0' && t[j] <= U'9') j++;
                i = j;
            }
        }
        return i;
    }
    size_t value(size_t at, const ustr& path) {
        at = skip(at);
        char32_t c = at_(at);
        if (c == U'{') {
            at = skip(at + 1);
            while (at_(at) != U'}') {
                auto [key, end] = string(at);
                if (at_(skip(end)) != U':') fail("invalid JSON object");
                ustr name = text::replace(text::replace(key, U"~", U"~0"), U"/", U"~1");
                at = skip(value(skip(end) + 1, path + U"/" + name));
                if (at_(at) == U',') at = skip(at + 1);
                else if (at_(at) != U'}') fail("invalid JSON object separator");
            }
            return at + 1;
        }
        if (c == U'[') {
            at = skip(at + 1);
            size_t index = 0;
            while (at_(at) != U']') {
                at = skip(value(at, path + U"/" + from_utf8(std::to_string(index))));
                index++;
                if (at_(at) == U',') at = skip(at + 1);
                else if (at_(at) != U']') fail("invalid JSON array separator");
            }
            return at + 1;
        }
        if (c == U'"') {
            size_t end = string(at).second;
            ranges.emplace_back(static_cast<long>(at + 1), static_cast<long>(end - 1), path);
            return end;
        }
        return scalar_end(at);
    }
};

std::vector<std::tuple<long, long, ustr>> string_paths(const ustr& t) {
    JsonScan s{t, {}};
    size_t end = s.value(0, U"");
    if (s.skip(end) != t.size()) s.fail("trailing JSON text");
    return std::move(s.ranges);
}

/// json_text: a slice of a rendered JSON string as the characters it encodes, unchanged when that fails.
ustr json_text(const ustr& escaped) {
    ustr quoted = U"\"" + escaped + U"\"";
    try {
        JsonScan s{quoted, {}};
        auto [value, end] = s.string(0);
        if (end != quoted.size()) return escaped;
        for (char32_t c : value) {
            if (c >= 0xD800 && c <= 0xDFFF) return escaped;  // a cut surrogate pair: Python keeps it, UTF-8 cannot
        }
        return value;
    } catch (const ContractError&) {
        return escaped;
    }
}

// ---- box.py -----------------------------------------------------------------------------------------------------

const Grid& code_grid() {
    static const Grid g(0, 1, 128);
    return g;
}
const Grid& thousandths() {
    static const Grid g(0, 0.999, 1000);
    return g;
}
const Grid& read_as(size_t n) { return n == 1000 ? thousandths() : code_grid(); }

const std::vector<std::array<double, 4>>& samples() {
    static const std::vector<std::array<double, 4>> s = [] {
        std::vector<std::array<double, 4>> out;
        const int bases[4] = {2, 3, 5, 7};
        for (int i = 1; i <= DRAWS; i++) {
            std::array<double, 4> p{};
            for (int d = 0; d < 4; d++) {
                double value = 0.0, scale = 1.0;
                long n = i;
                while (n) {
                    long digit = n % bases[d];
                    n /= bases[d];
                    scale /= bases[d];
                    value += digit * scale;
                }
                p[d] = value;
            }
            out.push_back(p);
        }
        return out;
    }();
    return s;
}

std::pair<double, double> ordered(double a, double b, const Grid& grid) {
    if (a < b) return {a, b};
    double half = grid.step() / 2;
    double middle = std::min(1 - half, std::max(half, (a + b) / 2));
    return {middle - half, middle + half};
}

struct Rect {
    double top, bottom, left, right;
};

Rect rectangle(const std::array<double, 4>& e, const Grid& grid) {
    auto [top, bottom] = ordered(e[0], e[1], grid);
    auto [left, right] = ordered(e[2], e[3], grid);
    return {top, bottom, left, right};
}

double area(const Rect& b) { return (b.bottom - b.top) * (b.right - b.left); }

double iou(const Rect& a, const Rect& b) {
    double overlap = std::max(0.0, std::min(a.bottom, b.bottom) - std::max(a.top, b.top)) *
                     std::max(0.0, std::min(a.right, b.right) - std::max(a.left, b.left));
    return overlap / (area(a) + area(b) - overlap);
}

double confidence(const std::vector<std::vector<double>>& edges, const Rect& box) {
    std::vector<std::vector<double>> cdfs;
    for (const auto& row : edges) {
        double total = fsum(row), acc = 0.0;
        std::vector<double> cdf;
        cdf.reserve(row.size());
        for (double p : row) {
            acc += p / total;
            cdf.push_back(acc);
        }
        cdfs.push_back(std::move(cdf));
    }
    const Grid& grid = read_as(edges[0].size());
    auto values = grid.values();
    int hits = 0;
    for (const auto& point : samples()) {
        std::array<double, 4> e{};
        for (int d = 0; d < 4; d++) {
            size_t at = std::lower_bound(cdfs[d].begin(), cdfs[d].end(), point[d]) - cdfs[d].begin();
            e[d] = values[std::min<size_t>(grid.size - 1, at)];
        }
        hits += iou(rectangle(e, grid), box) >= 0.5;
    }
    return static_cast<double>(hits) / DRAWS;
}

double crossing(const std::vector<double>& probs, const Grid& grid) {
    double total = fsum(probs), mass = 0.0;
    auto values = grid.values();
    for (size_t i = 0; i < values.size() && i < probs.size(); i++) {
        double share = probs[i] / total;
        if (share > 0 && mass + share >= 0.5) {
            return std::min(grid.high, std::max(grid.low, values[i] - grid.step() / 2 + (0.5 - mass) / share * grid.step()));
        }
        mass += share;
    }
    return grid.high;
}

Rect medians(const std::vector<std::vector<double>>& edges, const std::string& read) {
    const Grid& grid = read_as(edges[0].size());
    std::array<double, 4> e{};
    for (int d = 0; d < 4; d++) e[d] = read == "interp" ? crossing(edges[d], grid) : grid.read(edges[d]).median;
    return rectangle(e, grid);
}

PyValue box_value(const Rect& b) {
    PyValue o = PyValue::object();
    o.set("top", PyValue::number(b.top));
    o.set("bottom", PyValue::number(b.bottom));
    o.set("left", PyValue::number(b.left));
    o.set("right", PyValue::number(b.right));
    return o;
}

// ---- api.py -----------------------------------------------------------------------------------------------------

const char* const IDK_TEXTS[] = {"i don't know", "i do not know", "i don't know the answer", "i do not know the answer"};

std::optional<size_t> abstain_option(const std::vector<std::pair<std::string, PyValue>>& criteria) {
    for (size_t i = 0; i < criteria.size(); i++) {
        const auto& [name, desc] = criteria[i];
        std::string t = desc.truthy() ? py_str(desc) : name;
        ustr u = text::lower(text::strip(from_utf8(t)));
        u = text::replace(u, U"\u2019", U"'");
        while (!u.empty() && (u.back() == U'.' || u.back() == U'!')) u.pop_back();
        std::string s = to_utf8(u);
        for (const char* idk : IDK_TEXTS) {
            if (s == idk) return i;
        }
    }
    return std::nullopt;
}

size_t argmax(const std::vector<double>& p) {
    size_t best = 0;
    for (size_t i = 1; i < p.size(); i++) {
        if (p[i] > p[best]) best = i;
    }
    return best;
}

size_t choice_index(const std::vector<double>& probs, std::optional<size_t> abstain, std::optional<double> below) {
    size_t best = argmax(probs);
    if (!abstain || !below) return best;
    d3::PySum total;
    double top = -std::numeric_limits<double>::infinity();
    bool any = false;
    for (size_t i = 0; i < probs.size(); i++) {
        if (i == *abstain) continue;
        total.add(probs[i]);
        top = any ? std::max(top, probs[i]) : probs[i];
        any = true;
    }
    if (total.value() <= 0 || !any) return *abstain;  // no other option: Python never reaches max(others)
    return top < *below * total.value() ? *abstain : best;
}

size_t score_level(const std::vector<double>& probs, const std::string& readout) {
    d3::PySum s;
    for (double p : probs) s.add(p);
    double total = s.value() != 0.0 ? s.value() : 1.0;
    if (readout == "mean") {
        d3::PySum m;
        for (size_t i = 0; i < probs.size(); i++) m.add(i * probs[i] / total);
        double r = py_round(m.value());
        return static_cast<size_t>(std::max(0.0, std::min(static_cast<double>(probs.size() - 1), r)));
    }
    if (readout == "median") {
        double mass = 0.0;
        for (size_t i = 0; i < probs.size(); i++) {
            mass += probs[i] / total;
            if (mass >= 0.5) return i;
        }
        return probs.size() - 1;
    }
    return argmax(probs);
}

std::string bucket(const Question& q) {
    if (q.kind == Question::Kind::Noul) return "noul";
    if (q.kind == Question::Kind::Score) return "score:" + std::to_string(q.levels.size());
    size_t k = q.criteria.size();
    if (k <= 3) return "choice:small";
    if (k <= 8) return "choice:mid";
    if (k <= 26) return "choice:large";
    return "choice:inventory";
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Python value text
// ---------------------------------------------------------------------------------------------------------------

std::string py_repr(const PyValue& v) {
    switch (v.kind) {
        case PyValue::Kind::Null: return "None";
        case PyValue::Kind::Bool: return v.b ? "True" : "False";
        case PyValue::Kind::Int: return v.text;
        case PyValue::Kind::Float: return d3::float_repr(v.f);
        case PyValue::Kind::String: return repr_text(v.text);
        case PyValue::Kind::Array: {
            std::string out = "[";
            for (size_t k = 0; k < v.items.size(); k++) {
                if (k) out += ", ";
                out += py_repr(v.items[k]);
            }
            return out + "]";
        }
        case PyValue::Kind::Object: {
            std::string out = "{";
            for (size_t k = 0; k < v.members.size(); k++) {
                if (k) out += ", ";
                out += repr_text(v.members[k].first) + ": " + py_repr(v.members[k].second);
            }
            return out + "}";
        }
    }
    return "";
}

std::string py_str(const PyValue& v) { return v.is_string() ? v.text : py_repr(v); }

std::string dumps_indent(const PyValue& v) {
    std::string out;
    dump_indent(out, v, 0);
    return out;
}

std::string format_g(double x) {
    char b[64];
    std::snprintf(b, sizeof(b), "%g", x);
    return b;
}

double fsum(const std::vector<double>& xs) {
    // CPython's math_fsum: Shewchuk's exact partials, then a correctly rounded total.
    std::vector<double> p;
    double special = 0.0, inf_sum = 0.0;
    for (double x : xs) {
        double xsave = x;
        size_t i = 0;
        for (double y : p) {
            if (std::fabs(x) < std::fabs(y)) std::swap(x, y);
            double hi = x + y;
            double lo = y - (hi - x);
            if (lo != 0.0) p[i++] = lo;
            x = hi;
        }
        p.resize(i);
        if (x != 0.0) {
            if (!std::isfinite(x)) {
                if (std::isfinite(xsave)) throw ContractError("intermediate overflow in fsum");
                if (std::isinf(xsave)) inf_sum += xsave;
                special += xsave;
                p.clear();
            } else {
                p.push_back(x);
            }
        }
    }
    if (special != 0.0) {
        if (std::isnan(inf_sum)) throw ContractError("-inf + inf in fsum");
        return special;
    }
    double hi = 0.0;
    size_t n = p.size();
    if (n > 0) {
        hi = p[--n];
        double lo = 0.0;
        while (n > 0) {
            double x = hi, y = p[--n];
            hi = x + y;
            double yr = hi - x;
            lo = y - yr;
            if (lo != 0.0) break;
        }
        if (n > 0 && ((lo < 0.0 && p[n - 1] < 0.0) || (lo > 0.0 && p[n - 1] > 0.0))) {
            double y = lo * 2.0;
            double x = hi + y;
            double yr = x - hi;
            if (y == yr) hi = x;
        }
    }
    return hi;
}

// ---------------------------------------------------------------------------------------------------------------
// Calibration and grids
// ---------------------------------------------------------------------------------------------------------------

Calibration Calibration::parse(const PyValue& json) {
    Calibration c;
    if (const PyValue* d = json.get("default")) c.default_temperature = as_double(*d);
    if (const PyValue* t = json.get("temperatures")) {
        for (const auto& [k, v] : t->members) c.temperatures[k] = as_double(v);
    }
    if (const PyValue* t = json.get("tables")) {
        for (const auto& [k, v] : t->members) {
            auto& knots = c.tables[k];
            for (const auto& pair : v.items) {
                if (pair.items.size() != 2) throw ContractError("calibration table " + k + ": knots are [raw, calibrated]");
                knots.push_back({as_double(pair.items[0]), as_double(pair.items[1])});
            }
        }
    }
    return c;
}

double Calibration::temperature(const std::string& b) const {
    auto it = temperatures.find(b);
    return it == temperatures.end() ? default_temperature : it->second;
}

namespace {
double through_knots(double value, const std::vector<std::array<double, 2>>& knots) {
    if (knots.empty()) return value;
    size_t index = 0;
    while (index < knots.size() && knots[index][0] < value) index++;  // bisect_left on the raw column
    if (index == 0) return knots[0][1];
    if (index == knots.size()) return knots.back()[1];
    const auto& a = knots[index - 1];
    const auto& b = knots[index];
    return a[1] + (value - a[0]) * (b[1] - a[1]) / (b[0] - a[0]);
}
}  // namespace

double Calibration::through(const std::string& name, double value) const {
    auto it = tables.find(name);
    return it == tables.end() ? value : through_knots(value, it->second);
}

double Calibration::level(const std::string& name, double share) const {
    auto it = tables.find(name);
    if (it == tables.end()) return share;
    std::vector<std::array<double, 2>> back;
    for (const auto& k : it->second) back.push_back({k[1], k[0]});
    return through_knots(share, back);
}

Grid::Grid(double lo, double hi, int n) : low(lo), high(hi), size(n) {
    if (size < 2 || !(low < high)) throw RequestError("a grid needs two values or more, low to high");
}

std::vector<double> Grid::values() const {
    std::vector<double> v;
    v.reserve(size);
    double s = step();
    for (int i = 0; i < size - 1; i++) v.push_back(low + i * s);
    v.push_back(high);
    return v;
}

Grid::Read Grid::read(const std::vector<double>& probs, const std::function<double(double)>& level) const {
    double total = fsum(probs);
    auto vals = values();
    const double qs[3] = {0.1, 0.5, 0.9};
    double at[3];
    bool set[3] = {false, false, false};
    int out[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) at[k] = level ? level(qs[k]) : qs[k];
    double mass = 0.0;
    for (size_t i = 0; i < vals.size() && i < probs.size(); i++) {
        mass += probs[i] / total;
        for (int k = 0; k < 3; k++) {
            if (!set[k] && mass >= at[k]) {
                out[k] = static_cast<int>(i);
                set[k] = true;
            }
        }
    }
    for (int k = 0; k < 3; k++) {
        if (!set[k]) out[k] = size - 1;
    }
    return {vals[out[0]], vals[out[1]], vals[out[2]], {out[0], out[1], out[2]}};
}

int Question::blocks() const { return max < 0 ? INSTANCES : max; }

bool Question::typed() const {
    return kind == Kind::Read || kind == Kind::Estimate || kind == Kind::Box || kind == Kind::Boxes ||
           (kind == Kind::Choice && multiple);
}

// ---------------------------------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------------------------------

Config Config::load(const PyValue& config, const PyValue& tokenizer_config, const PyValue& added_tokens,
                    const PyValue& calibration) {
    Config c;
    auto get = [&](const char* key) -> const PyValue* {
        const PyValue* v = config.get(key);
        return v && !v->is_null() ? v : nullptr;
    };
    if (auto* v = get("d1_codes")) c.codes = static_cast<int>(as_double(*v));
    if (auto* v = get("d1_numbers")) c.numbers = v->truthy();
    if (auto* v = get("d1_box_edges")) c.box_edges = v->text;
    if (auto* v = get("d1_prompt")) c.prompt = static_cast<int>(as_double(*v));
    if (auto* v = get("d1_set_size")) c.set_size = static_cast<int>(as_double(*v));
    std::string attention = get("d1_attention") ? get("d1_attention")->text : "causal";
    if (attention != "set" && attention != "tree") throw ContractError("d1: `set` or `tree` attention is served, not " + attention);
    c.tree = attention == "tree";
    if (c.box_edges != "median" && c.box_edges != "interp") throw ContractError("d1_box_edges is median or interp");
    if (c.prompt != 1 && c.prompt != 2) throw ContractError("d1_prompt is 1 or 2");
    if (c.set_size < 2 || c.set_size > 128) throw ContractError("d1_set_size must be between 2 and 128");
    std::string model_type = get("model_type") ? get("model_type")->text : "";
    if (c.tree) {
        // prompt.LEADS: nothing on LFM2-VL, whose template opens no reasoning block
        if (model_type != "lfm2" && model_type != "lfm2_vl") throw ContractError("d1: `tree` attention runs an LFM2 backbone, not " + model_type);
        if (c.codes != 1 || c.numbers || c.prompt != 1) throw ContractError("d1: `tree` attention reads the first prompt and codes");
    } else {
        if (model_type != "lfm3" && model_type != "lfm3_vl" && model_type != "lfm3_omni") {
            throw ContractError("d1: no measured answer lead for model_type " + model_type);
        }
        c.lead = "<think></think>";  // lfm3.LEADS
    }

    auto token_text = [](const PyValue* v) -> std::string {
        if (!v || v->is_null()) return "";
        if (v->is_string()) return v->text;
        if (const PyValue* content = v->get("content")) return content->text;
        return "";
    };
    c.bos = token_text(tokenizer_config.get("bos_token"));
    // all_special_tokens (the named ones, the extra ones, the model-specific ones), and every added token marked special
    std::set<std::string> names;
    for (const char* key : {"bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"}) {
        std::string t = token_text(tokenizer_config.get(key));
        if (!t.empty()) names.insert(t);
    }
    for (const char* key : {"extra_special_tokens", "additional_special_tokens"}) {
        if (const PyValue* v = tokenizer_config.get(key)) {
            for (const auto& x : v->items) names.insert(token_text(&x));
            for (const auto& m : v->members) names.insert(token_text(&m.second));
        }
    }
    if (const PyValue* v = tokenizer_config.get("model_specific_special_tokens")) {
        for (const auto& m : v->members) names.insert(token_text(&m.second));
    }
    for (const auto& t : added_tokens.items) {
        const PyValue* special = t.get("special");
        if (special && special->truthy()) names.insert(token_text(t.get("content")));
    }
    for (const auto& n : names) {
        ustr u = from_utf8(n);
        if (u.size() > 1 && u.find(BREAK) == ustr::npos) c.specials.push_back(u);
    }
    std::stable_sort(c.specials.begin(), c.specials.end(), [](const ustr& a, const ustr& b) { return a.size() > b.size(); });
    c.calibration = Calibration::parse(calibration);
    return c;
}

// ---------------------------------------------------------------------------------------------------------------
// StatePositions
// ---------------------------------------------------------------------------------------------------------------

std::vector<bool> StatePositions::pointer_mask() const {
    std::vector<bool> valid(offsets.size());
    size_t last = 0;
    for (size_t i = 0; i < offsets.size(); i++) {
        valid[i] = i == 0 || offsets[i].has_value();
        if (valid[i]) last = i;
    }
    valid.resize(last + 1);
    return valid;
}

StatePositions::Span StatePositions::read(long first, long last, int max_tokens) const {
    Span out;
    if (first == 0 && last == 0) return out;
    if (!(0 < first && first <= last && last < static_cast<long>(offsets.size())) || last - first >= max_tokens) {
        throw RequestError("invalid pointer endpoints");
    }
    const auto& a = offsets[first];
    const auto& b = offsets[last];
    if (!a || !b) throw RequestError("pointer leaves the state text");
    long s0 = a->first, s1 = b->second;
    while (s0 < s1 && text::is_space(text[s0])) s0++;
    while (s1 > s0 && text::is_space(text[s1 - 1])) s1--;
    std::vector<const std::tuple<long, long, ustr>*> held;
    for (const auto& p : paths) {
        if (std::get<0>(p) < s1 && s0 < std::get<1>(p)) held.push_back(&p);
    }
    out.found = true;
    if (held.size() == 1) {
        const auto& [start, end, path] = *held[0];
        s0 = std::max(s0, start);
        s1 = std::min(s1, end);
        out.text = json_text(text.substr(s0, std::max(0L, s1 - s0)));
        out.has_path = true;
        out.path = path;
    } else {
        out.text = text.substr(s0, std::max(0L, s1 - s0));
    }
    out.start = s0;
    out.end = s1;
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Contract
// ---------------------------------------------------------------------------------------------------------------

Contract::Contract(Config config, EncodeFn encode, BytesFn token_bytes)
    : config_(std::move(config)), encode_(std::move(encode)), bytes_(std::move(token_bytes)) {}

std::vector<int> Contract::encode(const ustr& t) const { return encode_(to_utf8(t)); }

std::pair<std::vector<int>, std::vector<std::pair<long, long>>> Contract::encode_offsets(const ustr& t) const {
    std::string s = to_utf8(t);
    std::vector<int> ids = encode_(s);
    std::vector<long> char_of(s.size() + 1, static_cast<long>(t.size()));
    size_t at = 0;
    for (size_t c = 0; c < t.size(); c++) {
        size_t n = to_utf8(t.substr(c, 1)).size();
        for (size_t k = 0; k < n; k++) char_of[at + k] = static_cast<long>(c);
        at += n;
    }
    std::vector<std::pair<long, long>> spans;
    spans.reserve(ids.size());
    size_t b = 0;
    for (int id : ids) {
        size_t n = bytes_(id).size();
        if (n == 0 || b + n > s.size()) throw ContractError("token bytes do not cover the encoded text");
        spans.emplace_back(char_of[b], char_of[b + n - 1] + 1);
        b += n;
    }
    if (b != s.size()) throw ContractError("token bytes do not cover the encoded text");
    return {ids, spans};
}

std::string Contract::decode_one(int id) const { return to_utf8(from_utf8(bytes_(id))); }

ustr Contract::plain(const ustr& t) const { return plain_offsets(t).first; }

std::pair<ustr, std::vector<long>> Contract::plain_offsets(const ustr& in) const {
    ustr t = in;
    std::vector<long> boundaries(t.size() + 1);
    for (size_t i = 0; i <= t.size(); i++) boundaries[i] = static_cast<long>(i);
    const auto& specials = config_.specials;
    if (specials.empty()) return {t, boundaries};
    while (true) {
        // pattern.finditer: leftmost, then the longest alternative (they are sorted longest first), not overlapping
        std::vector<size_t> starts;
        std::vector<size_t> lengths;
        for (size_t i = 0; i < t.size();) {
            size_t len = 0;
            for (const auto& sp : specials) {
                if (t.compare(i, sp.size(), sp) == 0) {
                    len = sp.size();
                    break;
                }
            }
            if (len) {
                starts.push_back(i);
                lengths.push_back(len);
                i += len;
            } else {
                i++;
            }
        }
        if (starts.empty()) break;
        for (size_t k = starts.size(); k-- > 0;) {
            size_t at = starts[k] + 1;
            boundaries.insert(boundaries.begin() + at, boundaries[at]);
        }
        ustr out;
        size_t prev = 0;
        for (size_t k = 0; k < starts.size(); k++) {
            out.append(t, prev, starts[k] + 1 - prev);
            out += BREAK;
            prev = starts[k] + 1;
        }
        out.append(t, prev, ustr::npos);
        t = std::move(out);
    }
    return {t, boundaries};
}

std::optional<int> Contract::single(const std::string& t) const {
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = single_.find(t);
        if (it != single_.end()) return it->second;
    }
    std::vector<int> enc = encode_(t);
    std::optional<int> one = enc.size() == 1 ? std::optional<int>(enc[0]) : std::nullopt;
    std::lock_guard<std::mutex> lock(mu_);
    single_[t] = one;
    return one;
}

std::vector<int> Contract::ids(const std::vector<std::string>& texts) const {
    std::vector<int> out;
    for (const auto& t : texts) {
        auto one = single(t);
        if (one && std::find(out.begin(), out.end(), *one) == out.end()) out.push_back(*one);
    }
    return out;
}

namespace {
std::vector<std::string> option_codes(const std::vector<std::string>& labels, int scheme) {
    std::vector<std::string> labs;
    bool letters = !labels.empty();
    for (const auto& l : labels) {
        ustr u(text::strip(from_utf8(l)));
        labs.push_back(to_utf8(u));
        if (!(u.size() == 1 && text::is_alpha(u[0]))) letters = false;
    }
    if (letters) return labs;
    std::vector<std::string> out;
    size_t n = labs.size();
    if (n <= 26 || scheme == 2) {
        for (size_t i = 0; i < 26 && out.size() < n; i++) out.push_back(std::string(1, static_cast<char>('A' + i)));
        for (size_t a = 0; a < 26 && out.size() < n; a++) {
            for (size_t b = 0; b < 26 && out.size() < n; b++) {
                out.push_back(std::string{static_cast<char>('A' + a), static_cast<char>('A' + b)});
            }
        }
        return out;
    }
    char b[24];
    for (size_t i = 0; i < n; i++) {
        std::snprintf(b, sizeof(b), "%02zu", i);
        out.push_back(b);
    }
    return out;
}

const std::vector<std::string>& fallback_pool() {
    static const std::vector<std::string> pool = [] {
        std::vector<std::string> p;
        char b[16];
        for (char c = 'A'; c <= 'Z'; c++) p.push_back(std::string(1, c));
        for (int i = 0; i < 100; i++) {
            std::snprintf(b, sizeof(b), "%02d", i);
            p.push_back(b);
        }
        for (char c = 'a'; c <= 'z'; c++) p.push_back(std::string(1, c));
        for (int i = 0; i < 200; i++) p.push_back("#" + std::to_string(i));
        for (char a = 'A'; a <= 'Z'; a++) {
            for (char c = 'A'; c <= 'Z'; c++) p.push_back(std::string{a, c});
        }
        return p;
    }();
    return pool;
}
}  // namespace

std::vector<std::pair<std::string, int>> Contract::aliases(const std::vector<std::string>& labels) const {
    std::vector<std::string> codes = option_codes(labels, config_.codes);
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = aliases_.find(codes);
        if (it != aliases_.end()) return it->second;
    }
    std::vector<std::pair<std::string, int>> out;
    std::set<int> used;
    auto take = [&](const std::string& raw) {
        auto one = single(raw);
        if (!one || used.count(*one)) return false;
        out.emplace_back(raw, *one);
        used.insert(*one);
        return true;
    };
    for (const auto& code : codes) {
        if (take(code)) continue;
        bool any = false;
        for (const auto& raw : fallback_pool()) {
            if (take(raw)) {
                any = true;
                break;
            }
        }
        if (!any) throw ContractError("no single-token alias left for " + std::to_string(codes.size()) + " options");
    }
    std::lock_guard<std::mutex> lock(mu_);
    aliases_[codes] = out;
    return out;
}

const std::optional<std::vector<std::vector<int>>>& Contract::number_ids(const Grid& grid, int scale) const {
    auto key = std::make_tuple(grid.low, grid.high, grid.size, scale);
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = numbers_.find(key);
        if (it != numbers_.end()) return it->second;
    }
    std::optional<std::vector<std::vector<int>>> out = std::vector<std::vector<int>>{};
    for (double value : grid.values()) {
        double x = value * scale;
        double n = py_round(x);
        if (!std::isfinite(n) || !isclose(n, x, 1e-9, 1e-6)) {
            out.reset();
            break;
        }
        std::string s = int_text(n);
        std::vector<int> group = ids({s, " " + s});
        if (group.empty() || !single(s)) {
            out.reset();
            break;
        }
        out->push_back(std::move(group));
    }
    std::lock_guard<std::mutex> lock(mu_);
    return numbers_.emplace(key, std::move(out)).first->second;
}

std::pair<Grid, int> Contract::edge_grid() const {
    if (config_.numbers && number_ids(thousandths(), 1000)) return {thousandths(), 1000};
    return {code_grid(), 1};
}

std::vector<Contract::SlotReadout> Contract::question_slots(const Question& q) const {
    using K = SlotReadout::Kind;
    auto grid_slot = [&](const Grid& grid, int scale) {
        SlotReadout s{K::Number, 0, grid, scale, {}};
        if (config_.numbers && number_ids(grid, scale)) return s;
        if (grid.size <= 10) return SlotReadout{K::Score, static_cast<size_t>(grid.size), grid, 1, {}};
        s.kind = K::Choice;
        for (int i = 0; i < grid.size; i++) s.labels.push_back(std::to_string(i));
        s.options = s.labels.size();
        return s;
    };
    std::vector<SlotReadout> out;
    switch (q.kind) {
        case Question::Kind::Read:
            out.push_back({K::Start, 0, {}, 1, {}});
            out.push_back({K::End, 0, {}, 1, {}});
            break;
        case Question::Kind::Estimate: out.push_back(grid_slot(q.grid, 1)); break;
        case Question::Kind::Box:
        case Question::Kind::Boxes: {
            auto [grid, scale] = edge_grid();
            int blocks = q.kind == Question::Kind::Box ? 1 : q.blocks();
            for (int b = 0; b < blocks; b++) {
                out.push_back({K::Noul, 2, {}, 1, {}});
                for (int e = 0; e < 4; e++) out.push_back(grid_slot(grid, scale));
            }
            break;
        }
        case Question::Kind::Choice:
            if (q.multiple) {
                for (size_t i = 0; i < q.criteria.size(); i++) out.push_back({K::Noul, 2, {}, 1, {}});
            } else {
                SlotReadout s{K::Choice, q.criteria.size(), {}, 1, {}};
                for (const auto& c : q.criteria) s.labels.push_back(c.first);
                out.push_back(std::move(s));
            }
            break;
        case Question::Kind::Noul: out.push_back({K::Noul, 2, {}, 1, {}}); break;
        case Question::Kind::Score: out.push_back({K::Score, q.levels.size(), {}, 1, {}}); break;
    }
    return out;
}

std::shared_ptr<const Table> Contract::table(const SlotReadout& s) const {
    using K = SlotReadout::Kind;
    std::string key;
    std::vector<std::vector<int>> groups;
    switch (s.kind) {
        case K::Noul: key = "noul"; break;
        case K::Score: key = "score:" + std::to_string(s.options); break;
        case K::Number: {
            char b[128];
            std::snprintf(b, sizeof(b), "number:%a:%a:%d:%d", s.grid.low, s.grid.high, s.grid.size, s.scale);
            key = b;
            break;
        }
        case K::Choice: {
            key = "choice";
            for (const auto& [code, id] : aliases(s.labels)) key += "\n" + code;
            break;
        }
        default: throw ContractError("a pointer reads state positions, not vocabulary codes");
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = tables_.find(key);
        if (it != tables_.end()) return it->second;
    }
    switch (s.kind) {
        case K::Noul: {
            auto yes = ids({"yes", "Yes", "YES"});
            auto no = ids({"no", "No", "NO"});
            if (yes.empty() || no.empty()) throw ContractError("tokenizer has no single-token yes/no");
            groups = {yes, no};
            break;
        }
        case K::Score:
            for (size_t i = 0; i < s.options; i++) {
                groups.push_back(ids({std::to_string(i)}));
                if (groups.back().empty()) {
                    throw ContractError("score with " + std::to_string(s.options) +
                                        " levels needs single-token digits; the primitive is defined for 2 to 10");
                }
            }
            break;
        case K::Number: groups = *number_ids(s.grid, s.scale); break;
        case K::Choice:
            for (const auto& [code, tid] : aliases(s.labels)) {
                std::vector<int> g{tid};
                for (int i : ids({" " + code})) {
                    if (i != tid) g.push_back(i);
                }
                groups.push_back(std::move(g));
            }
            if (groups.empty()) throw ContractError("choice with no options");
            break;
        default: break;
    }
    auto t = std::make_shared<Table>();
    for (const auto& g : groups) {
        std::vector<int> at;
        for (int id : g) {
            auto it = std::find(t->tokens.begin(), t->tokens.end(), id);
            if (it == t->tokens.end()) {
                t->tokens.push_back(id);
                it = t->tokens.end() - 1;
            }
            at.push_back(static_cast<int>(it - t->tokens.begin()));
        }
        t->groups.push_back(std::move(at));
    }
    std::lock_guard<std::mutex> lock(mu_);
    return tables_.emplace(key, t).first->second;
}

// ---- prompt text ------------------------------------------------------------------------------------------------

std::string Contract::state_block(const PyValue& state) const {
    if (state.is_string()) return state.text + "\n\n";
    return dumps_indent(state) + "\n\n";
}

std::string Contract::prefix_text(const PyValue& state, const std::string& media) const {
    std::string body;
    if (!state.is_null()) body = (config_.tree ? state_block(state) : to_utf8(plain(from_utf8(state_block(state))))) + "\n" + "QUESTION:\n";
    return config_.bos + IM_START + "user\n" + media + body;
}

std::string Contract::edge_legend() const {
    auto [grid, scale] = edge_grid();
    if (scale > 1) {
        return "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, "
               "left and right from its left edge.";
    }
    std::vector<std::string> labels;
    for (int i = 0; i < grid.size; i++) labels.push_back(std::to_string(i));
    auto codes = aliases(labels);
    return "Each edge is a code on a " + std::to_string(grid.size) + "-value scale: " + codes.front().first +
           " is 0 (top or left), " + codes.back().first + " is 1 (bottom or right). Values are equally spaced.";
}

std::string Contract::question_block(const Question& q) const {
    std::string said = q.spoken ? utf8(SPOKEN) : py_str(q.instructions);
    switch (q.kind) {
        case Question::Kind::Box: {
            bool number = question_slots(q).back().kind == SlotReadout::Kind::Number;
            return said + "\n\nPresence is yes or no. " + edge_legend() + " Reply with yes or no at present, then " +
                   (number ? "one number" : "one code") + " at top, bottom, left and right.";
        }
        case Question::Kind::Boxes: {
            std::string most = config_.prompt == 1 ? std::to_string(INSTANCES) + " at most, " : "";
            return said + "\n\nEvery one of them, " + most +
                   "in reading order (left edge, then top). Present k is yes when there are at least k. " + edge_legend() +
                   " Reply with yes or no at each present, then its top, bottom, left and right.";
        }
        case Question::Kind::Estimate: {
            std::string unit = q.unit.is_null() ? "" : " " + py_str(q.unit);
            auto slot = question_slots(q)[0];
            if (slot.kind == SlotReadout::Kind::Number) {
                return said + "\n\nEstimate from " + format_g(q.grid.low) + " to " + format_g(q.grid.high) + unit +
                       ", in steps of " + format_g(q.grid.step()) + ". Reply with the number only.";
            }
            std::vector<std::string> codes;
            if (q.grid.size <= 10) {
                for (int i = 0; i < q.grid.size; i++) codes.push_back(std::to_string(i));
            } else {
                for (const auto& [code, id] : aliases(slot.labels)) codes.push_back(code);
            }
            return said + "\n\nEstimate from " + format_g(q.grid.low) + " to " + format_g(q.grid.high) + unit + " on " +
                   std::to_string(q.grid.size) + " equally spaced values, step " + format_g(q.grid.step()) + ": " +
                   codes.front() + " is " + format_g(q.grid.low) + ", " + codes.back() + " is " + format_g(q.grid.high) +
                   ". Reply with the code only.";
        }
        case Question::Kind::Read: {
            std::string unit = q.type == "number" && q.unit.truthy() ? " (unit: " + py_str(q.unit) + ")" : "";
            return said + "\n\nRead the " + q.type + unit + " from the state, or nothing if it is absent.";
        }
        case Question::Kind::Choice: {
            std::string lines;
            if (q.multiple) {
                for (size_t i = 0; i < q.criteria.size(); i++) {
                    const auto& [name, desc] = q.criteria[i];
                    if (i) lines += "\n";
                    std::string quoted;
                    dump_text(quoted, name);
                    lines += quoted + ": " + (desc.truthy() ? py_str(desc) : name);
                }
                return said + "\n\nOptions:\n" + lines + "\n\nReply with yes or no for each option.";
            }
            std::vector<std::string> labels;
            for (const auto& c : q.criteria) labels.push_back(c.first);
            auto codes = aliases(labels);
            for (size_t i = 0; i < codes.size() && i < q.criteria.size(); i++) {
                const auto& [label, desc] = q.criteria[i];
                if (i) lines += "\n";
                lines += codes[i].first + " " + (desc.truthy() ? py_str(desc) : replace_all(label, "_", " "));
            }
            return said + "\n\nOptions:\n" + lines + "\n\nReply with the option code only.";
        }
        case Question::Kind::Noul: {
            std::string extra;
            if (q.noul_criteria.truthy()) {
                const PyValue* yes = q.noul_criteria.get("true");
                const PyValue* no = q.noul_criteria.get("false");
                extra = "\nYes: " + (yes ? py_str(*yes) : "None") + "\nNo: " + (no ? py_str(*no) : "None");
            }
            return said + extra + "\n\nReply with yes or no only.";
        }
        case Question::Kind::Score: {
            std::string legend;
            for (size_t i = 0; i < q.levels.size(); i++) {
                if (i) legend += "\n";
                legend += std::to_string(i) + " " + q.levels[i];
            }
            return said + "\n\n" + legend + "\n\nReply with a single digit 0-" + std::to_string(q.levels.size() - 1) + " only.";
        }
    }
    throw ContractError("unknown question type");
}

std::pair<std::string, std::vector<int>> Contract::marked_suffix(const std::string& body, const std::vector<std::string>& names,
                                                                 const std::string& after) const {
    std::set<std::string> distinct(names.begin(), names.end());
    if (names.empty() || distinct.size() != names.size() ||
        std::any_of(names.begin(), names.end(), [](const std::string& n) { return n.empty() || n.find('\n') != std::string::npos; })) {
        throw RequestError("slot names must be distinct nonempty single lines");
    }
    ustr t = plain(from_utf8(body)) + from_utf8(IM_END + "\n" + IM_START + "assistant\n" + config_.lead);
    std::vector<size_t> ends;
    for (size_t i = 0; i < names.size(); i++) {
        if (i) t += U'\n';
        t += plain(from_utf8(names[i]));
        t += U':';
        ends.push_back(t.size());
    }
    if (!after.empty()) {
        ustr with = t + from_utf8(after);
        std::vector<int> enc = encode(with);
        if (!enc.empty() && text::rstrip(from_utf8(decode_one(enc.back()))).size() > 0) {
            ustr last(text::rstrip(from_utf8(decode_one(enc.back()))));
            if (!last.empty() && last.back() == U':') t = with;
        }
    }
    auto [ids, spans] = encode_offsets(t);
    std::vector<int> slots;
    for (size_t chars : ends) {
        long c = static_cast<long>(chars) - 1;
        std::vector<size_t> matching;
        for (size_t i = 0; i < spans.size(); i++) {
            if (spans[i].first <= c && c < spans[i].second) matching.push_back(i);
        }
        if (matching.size() != 1) throw RequestError("a slot marker must have an exact colon token position");
        size_t end = matching[0];
        long stop = spans[end].second;
        ustr between = t.substr(chars, std::max(0L, stop - static_cast<long>(chars)));
        ustr tok(text::rstrip(from_utf8(decode_one(ids[end]))));
        if (!text::strip(between).empty() || tok.empty() || tok.back() != U':') {
            throw RequestError("a slot marker token must end with its colon and optional whitespace");
        }
        slots.push_back(static_cast<int>(end) - static_cast<int>(ids.size()) + 1);
    }
    return {to_utf8(t), slots};
}

std::pair<std::string, std::vector<int>> Contract::suffix_layout(const Question& q) const {
    std::string body = question_block(q);
    if (config_.tree) return {body + IM_END + "\n" + IM_START + "assistant\n" + config_.lead, {0}};
    switch (q.kind) {
        case Question::Kind::Read: return marked_suffix(body, {"start", "end"}, "");
        case Question::Kind::Box: return marked_suffix(body, {"present", "top", "bottom", "left", "right"}, "");
        case Question::Kind::Boxes: {
            std::vector<std::string> names;
            for (int k = 1; k <= q.blocks(); k++) {
                names.push_back("present " + std::to_string(k));
                for (const char* e : EDGES) names.push_back(std::string(e) + " " + std::to_string(k));
            }
            return marked_suffix(body, names, q.blocks() < INSTANCES || config_.prompt > 1 ? "\n" : "");
        }
        case Question::Kind::Choice:
            if (q.multiple) {
                std::vector<std::string> names;
                for (const auto& c : q.criteria) {
                    std::string quoted;
                    dump_text(quoted, c.first);
                    names.push_back(quoted);
                }
                return marked_suffix(body, names, "");
            }
            break;
        default: break;
    }
    return {to_utf8(plain(from_utf8(body))) + IM_END + "\n" + IM_START + "assistant\n" + config_.lead, {0}};
}

StatePositions Contract::state_positions(const PyValue& state, const ustr& prefix, const ustr& full,
                                         const std::vector<std::pair<long, long>>& offsets) const {
    if (full.compare(0, prefix.size(), prefix) != 0) throw ContractError("the tokenized prompt must start with the state prefix");
    StatePositions out;
    std::vector<long> boundaries{0};
    long start = static_cast<long>(prefix.size());
    if (!state.is_null()) {
        ustr body = from_utf8(state_block(state));
        auto [escaped, b] = plain_offsets(body);
        boundaries = std::move(b);
        ustr tail = escaped + U"\nQUESTION:\n";
        if (prefix.size() < tail.size() || prefix.compare(prefix.size() - tail.size(), tail.size(), tail) != 0) {
            throw ContractError("state rendering differs from the prompt prefix");
        }
        start = static_cast<long>(prefix.size() - tail.size());
        out.text = body.substr(0, body.size() - 2);
    }
    const ustr& t = out.text;
    long stop = start + static_cast<long>(std::upper_bound(boundaries.begin(), boundaries.end(), static_cast<long>(t.size())) -
                                          boundaries.begin()) - 1;
    auto blank = [&](long a, long b) { return text::strip(uview(full).substr(a, std::max(0L, b - a))).empty(); };
    for (const auto& [a, b] : offsets) {
        std::optional<std::pair<long, long>> span;
        long lo = std::max(a, start), hi = std::min(b, stop);
        if (lo < hi && blank(a, lo) && blank(hi, b)) {
            long left = boundaries[lo - start], right = boundaries[hi - start];
            if (left < right && right <= static_cast<long>(t.size()) && !text::strip(uview(t).substr(left, right - left)).empty()) {
                span = std::make_pair(left, right);
            }
        }
        out.offsets.push_back(span);
    }
    if (out.offsets.empty() || out.offsets[0]) throw ContractError("position 0 must be a template token for the nothing readout");
    if (!state.is_null() && !state.is_string()) out.paths = string_paths(t);
    return out;
}

// ---- requests ---------------------------------------------------------------------------------------------------

Media as_media(const PyValue& item) {
    if (!item.is_object()) {
        throw RequestError("a media item is a picture or a dict with its type, not " + type_name(item));
    }
    const PyValue* kind = item.get("type");
    bool known = kind && kind->is_string() &&
                 std::any_of(std::begin(KINDS), std::end(KINDS), [&](const char* k) { return kind->text == k; });
    if (!known || (!item.get(kind->text) && !item.get("path") && !item.get("data"))) {
        throw RequestError("a media item is a picture or {'type': one of ('image', 'audio', 'video'), 'path' or <type>: its value}");
    }
    Media m;
    m.type = kind->text;
    m.source = item.get(m.type) ? m.type : item.get("path") ? "path" : "data";
    m.value = *item.get(m.source);
    if (const PyValue* r = item.get("sampling_rate")) m.sampling_rate = *r;
    if (const PyValue* f = item.get("fps")) m.fps = *f;
    return m;
}

std::vector<Media> media_list(const PyValue* items) {
    std::vector<Media> out;
    if (!items || !items->truthy()) return out;
    if (items->is_array()) {
        for (const auto& x : items->items) out.push_back(as_media(x));
        return out;
    }
    if (items->is_object() || items->is_string()) throw RequestError("a media item is a picture or a dict with its type, not str");
    throw RequestError("'" + type_name(*items) + "' object is not iterable");
}

Question Contract::ask(const PyValue& q) const {
    // prompt.check_question
    if (!q.is_object()) {
        throw RequestError("a question is a dict such as {\"type\": \"noul\", \"instructions\": \"Is it urgent?\"}, not " + type_name(q));
    }
    static const PyValue none, choice = PyValue::string("choice");
    const PyValue* kind_p = q.get("type");
    // tree: prompt.as_question reads a question with no type as a choice
    const PyValue& kind = kind_p && !(config_.tree && kind_p->is_null()) ? *kind_p : config_.tree ? choice : none;
    const PyValue* said = q.get("instructions");
    const PyValue* criteria = q.get("criteria");
    const size_t types = config_.tree ? 3 : std::size(QUESTION_TYPES);   // tree: prompt.as_question's three
    bool known = kind.is_string() && std::any_of(std::begin(QUESTION_TYPES), std::begin(QUESTION_TYPES) + types,
                                                 [&](const char* t) { return kind.text == t; });
    if (!known) {
        std::string names;
        for (size_t i = 0; i < types; i++) names += std::string(i ? ", " : "") + QUESTION_TYPES[i];
        throw RequestError("\"type\" is one of " + names + ", not " + py_repr(kind));
    }
    const std::string& type = kind.text;
    if (config_.tree && (!said || !said->is_string() || text::strip(from_utf8(said->text)).empty())) {
        throw RequestError("\"instructions\" is the question as text");
    }
    if (config_.tree && q.get("multiple") && q.get("multiple")->truthy()) {
        throw RequestError("a choice picks one option here; \"multiple\" is not served");
    }
    if (!said || said->is_null() || (said->is_string() && text::strip(from_utf8(said->text)).empty())) {
        throw RequestError("\"instructions\" is the question as text (or a spoken one, {\"type\": \"audio\", \"path\": ...})");
    }
    if (type == "choice" && !(criteria && criteria->is_object() && !criteria->members.empty())) {
        throw RequestError("a choice's " + CHOICE_HINT + (criteria && criteria->is_array() ? "; a list of levels is a score" : ""));
    }
    if (type == "score") {
        bool ok = criteria && criteria->is_array() && criteria->items.size() >= 2 && criteria->items.size() <= 10 &&
                  std::all_of(criteria->items.begin(), criteria->items.end(), [](const PyValue& c) { return c.is_string(); });
        if (!ok) throw RequestError("a score's " + SCORE_HINT);
    }
    if (type == "noul" && criteria && !criteria->is_null() && !criteria->is_object()) {
        throw RequestError("a noul's \"criteria\", when given, is {\"true\": \"what yes means\", \"false\": \"what no means\"}");
    }
    const PyValue* multiple = q.get("multiple");
    if (multiple && multiple->truthy() && type != "choice") {
        throw RequestError("\"multiple\" belongs to a choice: {\"type\": \"choice\", \"multiple\": true, \"criteria\": {...}}");
    }
    int most = config_.prompt == 1 ? INSTANCES : MAX_INSTANCES;
    if (const PyValue* mx = q.get("max")) {
        if (!(type == "boxes" && small_int(*mx, 1, most))) {
            throw RequestError("\"max\" belongs to boxes, a whole number from 1 to " + std::to_string(most) +
                               ": {\"type\": \"boxes\", \"instructions\": \"Every cup.\", \"max\": 4}");
        }
    }
    const PyValue* range = q.get("range");
    if (q.get("step") && !range) throw RequestError("\"step\" needs a \"range\": {\"type\": \"number\", \"range\": [0, 10], \"step\": 1}");
    if (range) {
        bool ok = type == "number" && range->is_array() && range->items.size() == 2 &&
                  is_real(range->items[0], false) && is_real(range->items[1], false);
        if (!ok) throw RequestError("an estimate is {\"type\": \"number\", \"range\": [low, high]}, with an optional \"step\"");
    }

    // prompt.as_question
    Question out;
    out.type = type;
    out.instructions = *said;
    if (said->is_object()) {
        const PyValue* t = said->get("type");
        if (t && t->is_string() && std::any_of(std::begin(KINDS), std::end(KINDS), [&](const char* k) { return t->text == k; })) {
            out.spoken = as_media(*said);
        }
    }
    const PyValue* unit = q.get("unit");
    if (unit) out.unit = *unit;
    if (type == "number" && range) {
        out.kind = Question::Kind::Estimate;
        out.low = range->items[0];
        out.high = range->items[1];
        const PyValue* step = q.get("step");
        if (step) out.step = *step;
        double low = as_double(out.low), high = as_double(out.high);
        bool has_step = !out.step.is_null();
        double s = has_step ? as_double(out.step) : 0.0;
        double ratio = has_step ? (high - low) / s : 0.0;
        bool bad = !(low < high) || !std::isfinite(low) || !std::isfinite(high);
        if (!bad && has_step) bad = !is_real(out.step, true) || !(s > 0) || !std::isfinite(ratio) || !isclose(ratio, py_round(ratio));
        if (bad) {
            throw RequestError("an estimate's range runs low to high and its step, above 0, divides it: not [" + py_repr(out.low) +
                               ", " + py_repr(out.high) + "] in steps of " + py_repr(out.step));
        }
        int size = has_step ? static_cast<int>(std::min(128.0, py_round(ratio) + 1)) : 128;
        out.grid = Grid(low, high, size);
        return out;
    }
    if (type == "text" || type == "number" || type == "date") {
        out.kind = Question::Kind::Read;
        if (type == "number" && out.unit.truthy() && !out.unit.is_string()) {
            // upstream fails at unit.strip() when the read is found (a TypeError): refused up front
            throw RequestError("a number's \"unit\" is text, such as \"USD\", not " + type_name(out.unit));
        }
        return out;
    }
    if (type == "box") {
        out.kind = Question::Kind::Box;
        return out;
    }
    if (type == "boxes") {
        out.kind = Question::Kind::Boxes;
        if (const PyValue* mx = q.get("max")) out.max = static_cast<int>(*small_int(*mx, 1, most));
        return out;
    }
    if (type == "noul") {
        out.kind = Question::Kind::Noul;
        if (criteria) out.noul_criteria = *criteria;
        return out;
    }
    if (type == "score") {
        out.kind = Question::Kind::Score;
        for (const auto& c : criteria->items) out.levels.push_back(c.text);
        return out;
    }
    out.kind = Question::Kind::Choice;
    out.criteria = criteria->members;
    out.multiple = multiple && multiple->truthy();
    return out;
}

Request Contract::parse(const PyValue& body) const {
    if (!body.is_object()) throw RequestError("the request is a JSON object: {\"state\": ..., \"questions\": {...}}");
    Request r;
    if (const PyValue* s = body.get("state")) r.state = *s;
    if (config_.tree) {
        // api.answer: a score is its expected level; nothing abstains, and the branches are the engine's to pack
        for (const char* key : {"score_readout", "abstain_below", "set_size"}) {
            const PyValue* v = body.get(key);
            if (v && !v->is_null()) throw RequestError(std::string(key) + " is not served by this model");
        }
        r.score_readout = "mean";
    }
    const PyValue* readout = body.get("score_readout");
    if (readout && !readout->is_null()) {
        if (!(readout->is_string() && (readout->text == "mean" || readout->text == "median" || readout->text == "argmax"))) {
            throw RequestError("score_readout " + py_repr(*readout) + ": one of ('mean', 'median', 'argmax')");
        }
        r.score_readout = readout->text;
    }
    const PyValue* below = body.get("abstain_below");
    if (below && !below->is_null()) {
        double b = as_double(*below);
        if (!is_real(*below, true) || !(0 < b && b <= 1)) {
            throw RequestError("abstain_below " + py_repr(*below) + ": a share in (0, 1]");
        }
        r.abstain_below = b;
    }
    const PyValue* questions = body.get("questions");
    if (!questions || !questions->is_object()) {
        throw RequestError("questions are a dict of name to question, {\"refund\": {\"type\": \"noul\", \"instructions\": "
                           "\"Is it a refund request?\"}}, not " + (questions ? type_name(*questions) : std::string("NoneType")));
    }
    for (const auto& [name, q] : questions->members) {
        try {
            r.questions.emplace_back(name, ask(q));
        } catch (const RequestError& e) {
            throw RequestError("question " + repr_text(name) + ": " + e.what());
        }
    }
    r.media = media_list(body.get("media"));
    const PyValue* set = body.get("set_size");
    if (set && !set->is_null()) {
        if (set->kind != PyValue::Kind::Int) throw RequestError("set_size must be a whole number, not " + py_repr(*set));
        if (set->text[0] == '-' || set->text == "0") throw RequestError("set_size must be at least 1, not " + set->text);
        auto n = small_int(*set, 1, std::numeric_limits<long long>::max());
        r.set_size = n ? *n : std::numeric_limits<long long>::max();
    }
    return r;
}

// ---- sequences --------------------------------------------------------------------------------------------------

Plan Contract::plan(const Request& r, const MarkupFn& markup) const {
    Plan plan;
    const auto& qs = r.questions;
    bool boxes = std::any_of(qs.begin(), qs.end(), [](const auto& q) {
        return q.second.kind == Question::Kind::Box || q.second.kind == Question::Kind::Boxes;
    });
    if (boxes) {
        size_t n = std::count_if(r.media.begin(), r.media.end(), [](const Media& m) { return m.type == "image"; });
        if (n != 1) {
            throw RequestError("a box or boxes question reads exactly one picture in `media`; this request has " + std::to_string(n));
        }
    }
    std::string media_text;
    std::vector<MediaRef> state_media;
    for (size_t i = 0; i < r.media.size(); i++) {
        MediaRef ref{-1, i};
        media_text += markup(ref, r.media[i]);
        state_media.push_back(ref);
    }
    std::string prefix = prefix_text(r.state, media_text);
    std::vector<std::string> suffixes;
    std::vector<std::vector<int>> offsets;
    for (size_t k = 0; k < qs.size(); k++) {
        auto [suffix, slots] = suffix_layout(qs[k].second);
        if (qs[k].second.spoken) {
            suffix = replace_all(suffix, utf8(SPOKEN), markup(MediaRef{static_cast<int>(k), 0}, *qs[k].second.spoken));
        }
        suffixes.push_back(std::move(suffix));
        offsets.push_back(std::move(slots));
    }
    if (config_.tree) {
        // runner._request: one question is one plain pass over its whole prompt; more share the prefix, a trunk
        // read once, each question a branch over it read at its last token (at most set_size branches and
        // max_tokens tokens a sequence, the trunk in each)
        std::vector<int> trunk;
        std::vector<std::vector<int>> branches;
        if (qs.size() == 1) {
            branches.push_back(encode(from_utf8(prefix + suffixes[0])));
        } else {
            trunk = encode(from_utf8(prefix));
            for (const auto& s : suffixes) branches.push_back(encode(from_utf8(s)));
        }
        plan.usage = static_cast<long long>(trunk.size());
        for (const auto& b : branches) plan.usage += static_cast<long long>(b.size());
        for (size_t k = 0; k < branches.size();) {
            Sequence s;
            s.first = k;
            s.text = prefix + suffixes[k];
            s.ids = trunk;
            s.state_len = static_cast<int>(trunk.size());
            s.question.assign(trunk.size(), -1);
            s.media = state_media;
            size_t j = k;
            while (j < branches.size() && j - k < static_cast<size_t>(config_.set_size) &&
                   (j == k || config_.max_tokens <= 0 ||
                    s.ids.size() + branches[j].size() <= static_cast<size_t>(config_.max_tokens))) {
                s.ids.insert(s.ids.end(), branches[j].begin(), branches[j].end());
                s.question.resize(s.ids.size(), static_cast<int>(j - k + 1));
                s.ends.push_back({static_cast<int>(s.ids.size()) - 1});
                j++;
            }
            const size_t seq = plan.seqs.size();
            plan.seqs.push_back(std::move(s));
            for (size_t i = k; i < j; i++) {
                Slot slot;
                slot.seq = seq;
                slot.pos = plan.seqs[seq].ends[i - k][0];
                slot.question = i;
                slot.table = table(question_slots(qs[i].second)[0]);
                plan.slots.push_back(std::move(slot));
            }
            k = j;
        }
        return plan;
    }
    const std::string header = r.state.is_null() ? "" : "QUESTION:\n";
    size_t step = static_cast<size_t>(std::min<long long>(r.set_size.value_or(config_.set_size), 1LL << 40));
    ustr uprefix = from_utf8(prefix);
    for (size_t k = 0; k < qs.size(); k += step) {
        size_t stop = std::min(qs.size(), k + step);
        Sequence s;
        s.first = k;
        s.text = prefix + suffixes[k];
        bool reads = std::any_of(qs.begin() + k, qs.begin() + stop, [](const auto& q) { return q.second.kind == Question::Kind::Read; });
        std::vector<std::pair<long, long>> spans;
        ustr ufull = from_utf8(s.text);
        if (reads) {
            auto enc = encode_offsets(ufull);
            s.ids = std::move(enc.first);
            spans = std::move(enc.second);
        } else {
            s.ids = encode(ufull);
        }
        // attention.pack_set
        auto positions = [&](size_t j, size_t length, size_t end) {
            const auto& own = offsets[j];
            bool ok = !own.empty() && own.back() == 0;
            for (size_t i = 0; ok && i < own.size(); i++) {
                if (i && own[i] <= own[i - 1]) ok = false;
                if (!(-static_cast<long>(length) < own[i] && own[i] <= 0)) ok = false;
            }
            if (!ok) throw RequestError("slots must be increasing positions inside their question, ending at its last token");
            std::vector<int> out;
            for (int o : own) out.push_back(static_cast<int>(end) + o);
            return out;
        };
        size_t suffix_len = encode(from_utf8(suffixes[k])).size();
        if (suffix_len > s.ids.size()) throw ContractError("a suffix longer than its prompt");
        s.state_len = static_cast<int>(s.ids.size() - suffix_len);
        s.question.assign(s.state_len, -1);
        s.question.resize(s.ids.size(), 1);
        s.ends.push_back(positions(k, s.ids.size() - s.state_len, s.ids.size() - 1));
        for (size_t j = k + 1; j < stop; j++) {
            std::vector<int> own = encode(from_utf8(header + suffixes[j]));
            s.ids.insert(s.ids.end(), own.begin(), own.end());
            s.question.resize(s.ids.size(), static_cast<int>(j - k + 1));
            s.ends.push_back(positions(j, own.size(), s.ids.size() - 1));
        }
        s.media = state_media;
        for (size_t j = k; j < stop; j++) {
            if (qs[j].second.spoken) s.media.push_back(MediaRef{static_cast<int>(j), 0});
        }
        if (reads) s.positions = std::make_shared<StatePositions>(state_positions(r.state, uprefix, ufull, spans));
        plan.usage += static_cast<long long>(s.ids.size());
        size_t seq = plan.seqs.size();
        plan.seqs.push_back(std::move(s));

        const Sequence& sq = plan.seqs.back();
        for (size_t j = k; j < stop; j++) {
            const Question& q = qs[j].second;
            auto readouts = question_slots(q);
            const auto& ends = sq.ends[j - k];
            for (size_t i = 0; i < readouts.size() && i < ends.size(); i++) {
                Slot slot;
                slot.seq = seq;
                slot.pos = ends[i];
                slot.question = j;
                if (readouts[i].kind == SlotReadout::Kind::Start || readouts[i].kind == SlotReadout::Kind::End) {
                    slot.kind = readouts[i].kind == SlotReadout::Kind::Start ? Slot::Kind::Start : Slot::Kind::End;
                    slot.width = sq.positions->pointer_mask().size();
                    slot.cap = q.type == "text" ? 512 : 32;
                } else {
                    slot.kind = Slot::Kind::Codes;
                    slot.table = table(readouts[i]);
                    slot.temperature = q.typed() ? 1.0 : config_.calibration.temperature(bucket(q));
                }
                plan.slots.push_back(std::move(slot));
            }
        }
    }
    return plan;
}

// ---- answers ----------------------------------------------------------------------------------------------------

namespace {

std::vector<double> softmax_codes(const Slot& s, const std::vector<double>& logits) {
    const Table& t = *s.table;
    if (logits.size() != t.tokens.size()) throw ContractError("a code slot's logits do not match its table");
    std::vector<double> scores;
    for (const auto& g : t.groups) {
        double best = logits[g[0]];
        for (int i : g) best = std::max(best, logits[i]);
        scores.push_back(best / s.temperature);
    }
    double m = *std::max_element(scores.begin(), scores.end());
    std::vector<double> e;
    for (double x : scores) e.push_back(std::exp(x - m));
    double total = d3::np_pairwise_sum(e.data(), e.size());
    for (double& x : e) x /= total;
    return e;
}

/// pointer.spans over one read's start and end scores (masked): the span (0, 0 for nothing) and P(found).
std::pair<std::pair<long, long>, double> span_of(const std::vector<double>& start_in, const std::vector<double>& end_in,
                                                 const std::vector<bool>& mask, int max_tokens) {
    const double ninf = -std::numeric_limits<double>::infinity();
    size_t w = mask.size();
    auto log_softmax = [&](const std::vector<double>& x) {
        std::vector<double> y(w, ninf);
        double m = ninf;
        for (size_t i = 0; i < w; i++) {
            if (mask[i]) m = std::max(m, x[i]);
        }
        double sum = 0.0;
        for (size_t i = 0; i < w; i++) {
            if (mask[i]) sum += std::exp(x[i] - m);
        }
        double lse = m + std::log(sum);
        for (size_t i = 0; i < w; i++) {
            if (mask[i]) y[i] = x[i] - lse;
        }
        return y;
    };
    if (start_in.size() < w || end_in.size() < w) throw ContractError("a read slot's logits are shorter than its mask");
    auto start = log_softmax(start_in);
    auto end = log_softmax(end_in);
    double found = -std::expm1(start[0]);
    if (w == 1) return {{0, 0}, found};
    size_t cap = std::min<size_t>(max_tokens, w - 1);
    double best = ninf;
    long first = 1, last = 1;
    bool any = false;
    for (size_t i = 1; i < w; i++) {
        size_t j_best = i;
        double e_best = end[i];
        for (size_t j = i + 1; j < std::min(w, i + cap); j++) {
            if (end[j] > e_best) {
                e_best = end[j];
                j_best = j;
            }
        }
        double score = start[i] + e_best;
        if (!any || score > best) {
            best = score;
            first = static_cast<long>(i);
            last = static_cast<long>(j_best);
            any = true;
        }
    }
    if (found < 0.5) return {{0, 0}, found};
    return {{first, last}, found};
}

}  // namespace

PyValue Contract::answer(const Request& r, const Question& q, const std::vector<std::vector<double>>& probs,
                         const StatePositions::Span* span, double found_raw) const {
    const Calibration& cal = config_.calibration;
    auto through = [&](const std::string& name, double v) { return cal.through(name, v); };
    PyValue out = PyValue::object();
    switch (q.kind) {
        case Question::Kind::Box: {
            out.set("type", PyValue::string("box"));
            double found = through("found:box", probs[0][0]);
            if (found < 0.5) {
                out.set("box", PyValue::null());
                out.set("found", PyValue::number(found));
                out.set("confidence", PyValue::number(0.0));
                return out;
            }
            std::vector<std::vector<double>> edges(probs.begin() + 1, probs.begin() + 5);
            Rect box = medians(edges, config_.box_edges);
            out.set("box", box_value(box));
            out.set("found", PyValue::number(found));
            out.set("confidence", PyValue::number(through("box", confidence(edges, box))));
            return out;
        }
        case Question::Kind::Boxes: {
            std::vector<double> presence;
            double below = 1.0;
            for (size_t k = 0; k < probs.size(); k += 5) {
                double p = through("found:boxes", probs[k][0]);
                below = p < below ? p : below;
                presence.push_back(below);
            }
            struct Item {
                Rect box;
                double found, conf;
            };
            std::vector<Item> items;
            for (size_t k = 0; k < presence.size(); k++) {
                if (presence[k] < 0.5) break;
                std::vector<std::vector<double>> block(probs.begin() + 5 * k + 1, probs.begin() + 5 * k + 5);
                Rect box = medians(block, config_.box_edges);
                items.push_back({box, presence[k], through("boxes", confidence(block, box))});
            }
            std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
                return a.box.left < b.box.left || (a.box.left == b.box.left && a.box.top < b.box.top);
            });
            PyValue list = PyValue::array();
            for (const auto& it : items) {
                PyValue o = PyValue::object();
                o.set("box", box_value(it.box));
                o.set("found", PyValue::number(it.found));
                o.set("confidence", PyValue::number(it.conf));
                list.items.push_back(std::move(o));
            }
            PyValue pres = PyValue::array();
            for (double p : presence) pres.items.push_back(PyValue::number(p));
            out.set("type", PyValue::string("boxes"));
            out.set("boxes", std::move(list));
            out.set("count", PyValue::integer(std::to_string(items.size())));
            out.set("at_least", PyValue::boolean(!items.empty() && items.size() == presence.size()));
            out.set("presence", std::move(pres));
            return out;
        }
        case Question::Kind::Estimate: {
            auto v = q.grid.read(probs[0], [&](double share) { return cal.level("estimate", share); });
            auto value = [&](double x, int at) {
                return at == q.grid.size - 1 && q.high.kind == PyValue::Kind::Int ? q.high : PyValue::number(x);
            };
            out.set("type", PyValue::string("number"));
            out.set("number", value(v.median, v.at[1]));
            PyValue interval = PyValue::array();
            interval.items = {value(v.p10, v.at[0]), value(v.p90, v.at[2])};
            out.set("interval", std::move(interval));
            out.set("unit", q.unit);
            return out;
        }
        case Question::Kind::Read: {
            double found = through("found:" + q.type, found_raw);
            bool present = found >= 0.5;
            bool has_text = present && span->found;
            PyValue text_v = has_text ? PyValue::string(to_utf8(span->text)) : PyValue::null();
            PyValue span_v = PyValue::null();
            if (has_text) {
                span_v = PyValue::array();
                span_v.items = {PyValue::integer(std::to_string(span->start)), PyValue::integer(std::to_string(span->end))};
            }
            PyValue value = text_v;
            PyValue unit = q.unit;
            if (has_text && q.type == "number") {
                if (!unit.truthy()) {
                    auto w = parsing::written_unit(span->text);
                    unit = w ? PyValue::string(to_utf8(*w)) : PyValue::null();
                }
                ustr context = from_utf8(state_block(r.state));
                context.resize(context.size() - 2);
                std::optional<ustr> given;
                if (q.unit.is_string()) given = from_utf8(q.unit.text);
                parsing::Number n = parsing::parse_number(span->text, context, given);
                value = n.kind == parsing::Number::INT ? PyValue::integer(n.digits)
                        : n.kind == parsing::Number::FLOAT ? PyValue::number(n.value) : PyValue::null();
            } else if (has_text && q.type == "date") {
                ustr context = from_utf8(state_block(r.state));
                context.resize(context.size() - 2);
                auto d = parsing::parse_date(span->text, context).first;
                value = d ? PyValue::string(*d) : PyValue::null();
            }
            out.set("type", PyValue::string(q.type));
            out.set(q.type, value);
            out.set("span", span_v);
            out.set("found", PyValue::number(found));
            if (q.type != "text") out.set("text", text_v);
            if (has_text && span->has_path) out.set("path", PyValue::string(to_utf8(span->path)));
            if (q.type == "number") out.set("unit", unit);
            return out;
        }
        case Question::Kind::Noul:
            out.set("type", PyValue::string("noul"));
            out.set("noul", PyValue::number(probs[0][0]));
            return out;
        case Question::Kind::Choice: {
            if (q.multiple) {
                PyValue choices = PyValue::array();
                PyValue table = PyValue::object();
                for (size_t i = 0; i < q.criteria.size() && i < probs.size(); i++) {
                    double p = through("multiple", probs[i][0]);
                    if (p >= 0.5) choices.items.push_back(PyValue::string(q.criteria[i].first));
                    table.set(q.criteria[i].first, PyValue::number(p));
                }
                out.set("type", PyValue::string("choice"));
                out.set("choices", std::move(choices));
                out.set("probabilities", std::move(table));
                return out;
            }
            const auto& p = probs[0];
            std::optional<size_t> idk = r.abstain_below ? abstain_option(q.criteria) : std::nullopt;
            size_t pick = choice_index(p, idk, r.abstain_below);
            PyValue table = PyValue::object();
            for (size_t i = 0; i < q.criteria.size() && i < p.size(); i++) table.set(q.criteria[i].first, PyValue::number(p[i]));
            out.set("type", PyValue::string("choice"));
            out.set("choice", PyValue::string(q.criteria[pick].first));
            out.set("confidence", PyValue::number(p[pick]));
            out.set("probabilities", std::move(table));
            return out;
        }
        case Question::Kind::Score: {
            const auto& p = probs[0];
            double level;
            if (r.score_readout == "mean") {
                d3::PySum s;
                for (size_t i = 0; i < p.size(); i++) s.add(i * p[i]);
                level = s.value();
            } else {
                level = static_cast<double>(score_level(p, r.score_readout));
            }
            PyValue table = PyValue::object(), legend = PyValue::object();
            for (size_t i = 0; i < p.size(); i++) table.set(std::to_string(i), PyValue::number(p[i]));
            for (size_t i = 0; i < q.levels.size(); i++) legend.set(std::to_string(i), PyValue::string(q.levels[i]));
            out.set("type", PyValue::string("score"));
            out.set("score", PyValue::number(level));
            out.set("confidence", PyValue::number(p[argmax(p)]));
            out.set("probabilities", std::move(table));
            out.set("legend", std::move(legend));
            return out;
        }
    }
    throw ContractError("unknown question type");
}

PyValue Contract::answers(const Request& r, const Plan& plan, const Logits& logits) const {
    if (logits.size() != plan.slots.size()) throw ContractError("one score row per slot");
    std::vector<std::vector<std::vector<double>>> probs(r.questions.size());
    std::vector<StatePositions::Span> spans(r.questions.size());
    std::vector<double> found(r.questions.size(), 0.0);
    for (size_t i = 0; i < plan.slots.size(); i++) {
        const Slot& s = plan.slots[i];
        if (s.kind == Slot::Kind::Codes) {
            probs[s.question].push_back(softmax_codes(s, logits[i]));
        } else if (s.kind == Slot::Kind::Start) {
            if (i + 1 >= plan.slots.size() || plan.slots[i + 1].kind != Slot::Kind::End) throw ContractError("a read's start then its end");
            const StatePositions& pos = *plan.seqs[s.seq].positions;
            auto [at, p] = span_of(logits[i], logits[i + 1], pos.pointer_mask(), s.cap);
            spans[s.question] = pos.read(at.first, at.second, s.cap);
            found[s.question] = p;
        }
    }
    PyValue answers = PyValue::object();
    for (size_t k = 0; k < r.questions.size(); k++) {
        answers.set(r.questions[k].first, answer(r, r.questions[k].second, probs[k], &spans[k], found[k]));
    }
    PyValue usage = PyValue::object();
    usage.set("input_tokens", PyValue::integer(std::to_string(plan.usage)));
    usage.set("output_tokens", PyValue::integer("0"));
    PyValue out = PyValue::object();
    out.set("answers", std::move(answers));
    out.set("usage", std::move(usage));
    return out;
}

}  // namespace flm::d1
