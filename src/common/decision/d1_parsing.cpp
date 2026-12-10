// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_parsing.cpp
/// \brief Port of the upstream d1 package's parsing.py (see d1_parsing.hpp).
/// \author FastFlowLM Team
/// \date 2026-12-10

#include "decision/d1_parsing.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flm::d1::parsing {

namespace {

using text::Regex;

// Month names a date is written with (accents folded; Polish and Russian in the genitive a date uses).
const char32_t* const MONTH_LINES[] = {
    U"january janvier januar enero gennaio janeiro januari stycznia styczen \u044f\u043d\u0432\u0430\u0440\u044f",
    U"february fevrier februar febrero febbraio fevereiro februari lutego luty \u0444\u0435\u0432\u0440\u0430\u043b"
    U"\u044f",
    U"march mars marz marzo marco maart marca \u043c\u0430\u0440\u0442\u0430",
    U"april avril abril aprile kwietnia kwiecien \u0430\u043f\u0440\u0435\u043b\u044f",
    U"may mai mayo maggio maio mei maj maja \u043c\u0430\u044f",
    U"june juin juni junio giugno junho czerwca czerwiec \u0438\u044e\u043d\u044f",
    U"july juillet juli julio luglio julho lipca lipiec \u0438\u044e\u043b\u044f",
    U"august aout agosto augustus augusti sierpnia sierpien \u0430\u0432\u0433\u0443\u0441\u0442\u0430",
    U"september septembre septiembre settembre setembro wrzesnia wrzesien \u0441\u0435\u043d\u0442\u044f\u0431"
    U"\u0440\u044f",
    U"october octobre oktober octubre ottobre outubro pazdziernika pazdziernik \u043e\u043a\u0442\u044f\u0431\u0440"
    U"\u044f",
    U"november novembre noviembre novembro listopada listopad \u043d\u043e\u044f\u0431\u0440\u044f",
    U"december decembre dezember diciembre dicembre dezembro grudnia grudzien \u0434\u0435\u043a\u0430\u0431\u0440"
    U"\u044f",
};

const char32_t* const WEEKDAY_WORDS =
    U"monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun "
    U"lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag sonntag "
    U"lunes martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi sabato domenica "
    U"segunda terca quarta quinta sexta";

// Currencies by the decimal mark their amounts are written with: "" for none (whole units), None for both in use.
enum Mark { POINT, COMMA, WHOLE, BOTH };
const std::pair<Mark, std::vector<const char32_t*>> CURRENCIES[] = {
    {POINT, {U"$", U"\u00a3", U"\u20b9", U"USD", U"GBP", U"CAD", U"AUD", U"NZD", U"INR", U"Rs.", U"Rs", U"MXN",
             U"CNY", U"RMB", U"\u5143", U"HKD", U"SGD"}},
    {COMMA, {U"R$", U"BRL", U"\u20bd", U"RUB", U"z\u0142", U"PLN", U"kr", U"SEK", U"NOK", U"DKK", U"\u20ba", U"TRY"}},
    {WHOLE, {U"\u00a5", U"\uffe5", U"\u5186", U"\u20a9", U"\u20ab", U"Rp.", U"Rp", U"IDR", U"JPY", U"KRW", U"VND",
             U"CLP"}},
    {BOTH, {U"\u20ac", U"EUR", U"CHF"}},
};

// Scale words, written apart or attached, as powers of ten (German "Billion" is 10^12: left out).
const std::pair<const char32_t*, int> SCALES[] = {
    {U"thousand", 3}, {U"mil", 3}, {U"tausend", 3}, {U"\u0442\u044b\u0441", 3}, {U"\u5343", 3}, {U"\u4e07", 4},
    {U"\u842c", 4}, {U"lakh", 5}, {U"lakhs", 5}, {U"crore", 7}, {U"crores", 7}, {U"million", 6}, {U"millions", 6},
    {U"mio", 6}, {U"mln", 6}, {U"mill\u00f3n", 6}, {U"millones", 6}, {U"milh\u00e3o", 6}, {U"milh\u00f5es", 6},
    {U"milione", 6}, {U"milioni", 6}, {U"\u043c\u043b\u043d", 6}, {U"\u4ebf", 8}, {U"\u5104", 8}, {U"billion", 9},
    {U"billions", 9}, {U"milliard", 9}, {U"milliards", 9}, {U"milliarde", 9}, {U"milliarden", 9}, {U"mrd", 9},
    {U"miliardo", 9}, {U"miliardi", 9}, {U"\u043c\u043b\u0440\u0434", 9}, {U"trillion", 12},
};

ustr join_by_length(std::vector<ustr> names) {  // sorted(names, key=len, reverse=True), joined by "|"
    std::stable_sort(names.begin(), names.end(), [](const ustr& a, const ustr& b) { return a.size() > b.size(); });
    ustr out;
    for (size_t i = 0; i < names.size(); ++i) out += (i ? U"|" : U"") + names[i];
    return out;
}

/// The module's constants, in the order parsing.py builds them (dict order decides the alternations).
struct Data {
    std::vector<std::pair<ustr, int>> months;  // MONTHS, in dict order
    std::unordered_map<ustr, int> month_of;
    std::unordered_set<ustr> weekdays;
    std::vector<std::pair<ustr, ustr>> names;  // _NAMES: casefold -> name, in dict order
    std::unordered_map<ustr, ustr> name_of;
    std::unordered_map<ustr, Mark> mark_of;
    std::unordered_map<ustr, int> scale_of;
    ustr month_name, currency, scale_words;

    void set_month(const ustr& name, int month) {
        auto it = month_of.find(name);
        if (it == month_of.end()) {
            month_of[name] = month;
            months.emplace_back(name, month);
            return;
        }
        it->second = month;
        for (auto& m : months)
            if (m.first == name) m.second = month;
    }

    Data() {
        for (int m = 0; m < 12; ++m)
            for (const ustr& name : text::split(MONTH_LINES[m])) set_month(name, m + 1);
        std::vector<std::pair<ustr, std::set<int>>> abbreviations;
        for (const auto& [name, month] : months) {
            ustr prefix = name.substr(0, 3);
            auto it = std::find_if(abbreviations.begin(), abbreviations.end(),
                                   [&](const auto& a) { return a.first == prefix; });
            if (it == abbreviations.end()) {
                abbreviations.emplace_back(prefix, std::set<int>{});
                it = abbreviations.end() - 1;
            }
            it->second.insert(month);
        }
        for (const auto& [prefix, ms] : abbreviations)
            if (ms.size() == 1) set_month(prefix, *ms.begin());
        set_month(U"janv", 1);
        set_month(U"fevr", 2);
        set_month(U"juil", 7);
        set_month(U"sept", 9);
        for (const ustr& w : text::split(WEEKDAY_WORDS)) weekdays.insert(w);

        for (const auto& [mark, cs] : CURRENCIES) {
            for (const char32_t* c : cs) {
                ustr key = text::casefold(c);
                if (!name_of.count(key)) names.emplace_back(key, c);
                for (auto& n : names)
                    if (n.first == key) n.second = c;
                name_of[key] = c;
                mark_of[key] = mark;
            }
        }
        std::vector<ustr> ms, cs, ss;
        for (const auto& m : months) ms.push_back(m.first);
        month_name = join_by_length(ms);
        for (const auto& n : names) {
            const ustr& c = n.second;
            bool word = c[0] < 0x80 && text::is_alpha(c[0]);
            cs.push_back(word ? U"\\b" + Regex::escape(c) + U"(?![a-z])" : Regex::escape(c));
        }
        currency = U"(?i:" + join_by_length(cs) + U")";
        for (const auto& [w, e] : SCALES) {
            scale_of[w] = e;
            ss.push_back(Regex::escape(w));
        }
        scale_words = join_by_length(ss);
    }
};

const ustr DAY = U"(?:dd?|jj?|tt?|gg?|day|jour|tag|dia|giorno)";
const ustr MONTH = U"(?:mm?|month|mois|monat|mes|mese)";
const ustr YEAR = U"(?:yy(?:yy)?|aa(?:aa)?|jj(?:jj)?|year|annee|jahr|ano|anno)";

struct Tables : Data {
    Regex cjk_date{std::string_view(
        R"((\d{4})\s*[\u5e74\ub144]\s*(\d{1,2})\s*[\u6708\uc6d4]\s*(\d{1,2})\s*[\u65e5\uc77c])")};
    Regex numeric_date{std::string_view(R"((?<!\d)(\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d))")};
    Regex word_date{U"\\b(?:\\d{1,2}\\w*[ .]+(?:de\\s+)?(?:" + month_name + U")[ ,.]+(?:de\\s+)?\\d{4}|(?:" +
                    month_name + U")[ .]+\\d{1,2}\\w*[ ,.]+\\d{4})\\b"};
    Regex currency_re{currency};
    Regex currency_ends{U"(" + currency + U")\\s*(.*)|(.*?)\\s*(" + currency + U")"};
    Regex scale{U"\\s*(" + scale_words + U")\\.?$", Regex::IGNORECASE};
    Regex suffix{std::string_view(R"((?<=\d)(k|m|bn|b)$)"), Regex::IGNORECASE};
    Regex counted{std::string_view(R"(\b(?:money|price|invoice|revenue|cost|count|quantity|population|people|items|)"
                                   R"(units|users|downloads)\b)"),
                  Regex::IGNORECASE};
    Regex grouped{std::string_view(
        R"((?<![\d.,])\d{1,3}(?:([,. \u00a0\u202f'\u2019])\d{3})+(?!\1)([.,])\d+(?![\d.,]))")};
    Regex short_{std::string_view(R"((?<![\d.,])\d+([.,])\d{1,2}(?![\d.,]))")};
    Regex repeated{std::string_view(R"((?<![\d.,])\d{1,3}(?:([.,])\d{3}){2,}(?![\d.,]))")};
    Regex locale{std::string_view(R"(\b(?:locale|language|lang)["\']?\s*[=:]\s*["\']?)"
                                  R"((en|fr|de|es|it|pt|nl|pl|ru|sv|ja|zh|ko)(?:[-_][a-z]{2})?\b)")};
    Regex declaration{std::string_view(R"(<\?[^>]*\?>)")};
    Regex number_text{std::string_view(R"(\d[\d., '\u2019]*)")};
    Regex group_space{std::string_view(R"([ '\u2019])")};
    Regex space_grouping{std::string_view(R"((\d{1,3}(?:[ '\u2019]\d{3})+)([.,]\d+)?)")};
    Regex lakh_grouping{std::string_view(R"(\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?)")};
    Regex rupee{std::string_view(R"(\u20b9|\bINR\b|\bRs\b|lakh|crore)"), Regex::IGNORECASE};
    Regex comma_groups{std::string_view(R"(\d{1,3}(?:,\d{3})+\.\d+)")};
    Regex point_groups{std::string_view(R"(\d{1,3}(?:\.\d{3})+,\d+)")};
    Regex format_dmy{U"\\b" + DAY + U"\\s*[/.-]\\s*" + MONTH + U"\\s*[/.-]\\s*" + YEAR + U"\\b"};
    Regex format_mdy{U"\\b" + MONTH + U"\\s*[/.-]\\s*" + DAY + U"\\s*[/.-]\\s*" + YEAR + U"\\b"};
    Regex locale_order{std::string_view(R"(\b(?:locale|language|lang|langue|sprache|idioma|lingua)["\']?\s*[=:]\s*)"
                                        R"(["\']?(en(?:[-_](?:us|gb|au|ca))?|fr(?:[-_]fr)?|de(?:[-_]de)?|)"
                                        R"(es(?:[-_]es)?|it(?:[-_]it)?)\b)")};
    Regex timed{std::string_view(R"((.+?)[T\s]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?))")};
    Regex ordinal{std::string_view(R"((?<=\d)(?:st|nd|rd|th|er)\b)")};
    Regex ordinal_mark{std::string_view(R"((?<=\d)\.?(?:o|a|\u00b0)\b)")};
    Regex article{std::string_view(R"(\b(?:de|of|the|le|el|il|den)\b)")};
    Regex comma_point{std::string_view(R"([,.])")};
};

const Tables& tables() {
    static const Tables t;
    return t;
}

std::string py_repr(const ustr& s) {  // repr of a short str key, for the KeyError message
    std::string body = text::to_utf8(s);
    return (body.find('\'') != std::string::npos ? "\"" + body + "\"" : "'" + body + "'");
}

template <class T>
std::optional<T> one(const std::set<T>& values) {
    if (values.size() == 1) return *values.begin();
    return std::nullopt;
}

bool contains(uview s, char32_t c) { return s.find(c) != uview::npos; }

int to_int(uview digits) {  // int() of at most a few decimal digits (any script)
    int v = 0;
    for (char32_t c : digits) v = v * 10 + text::decimal_value(c);
    return v;
}

// ---------------------------------------------------------------------------------------------------------------
// numbers

std::set<Mark> currency_marks(const ustr& s) {
    const Tables& T = tables();
    std::set<Mark> out;
    for (const ustr& c : T.currency_re.findall(s)) {
        auto it = T.mark_of.find(text::casefold(c));
        if (it == T.mark_of.end()) throw PyError("KeyError: " + py_repr(text::casefold(c)));
        if (it->second != BOTH) out.insert(it->second);
    }
    return out;
}

/// _decimal_mark: '.', ',', '\0' (no mark: whole units) or None.
std::optional<char32_t> decimal_mark(const ustr& written, const ustr& context_in) {
    const Tables& T = tables();
    ustr context = T.declaration.sub(U"", context_in);
    std::set<Mark> numbers;
    for (const auto& m : T.grouped.finditer(context)) numbers.insert(m[2] == U"." ? POINT : COMMA);
    for (const auto& m : T.short_.finditer(context)) numbers.insert(m[1] == U"." ? POINT : COMMA);
    for (const auto& m : T.repeated.finditer(context)) numbers.insert(m[1] == U"." ? COMMA : POINT);
    std::set<Mark> locales;
    for (const ustr& lang : T.locale.findall(text::casefold(context)))
        locales.insert(lang == U"en" || lang == U"ja" || lang == U"zh" || lang == U"ko" ? POINT : COMMA);
    std::set<Mark> own = currency_marks(written), document = currency_marks(context);
    for (const std::set<Mark>* marks : {&own, &numbers, &document, &locales}) {
        if (marks->empty()) continue;
        auto m = one(*marks);
        if (!m) return std::nullopt;
        return *m == POINT ? U'.' : *m == COMMA ? U',' : U'\0';
    }
    return std::nullopt;
}

std::optional<ustr> digits_of(const ustr& text, const ustr& written, const ustr& context) {
    const Tables& T = tables();
    if (!T.number_text.fullmatch(text)) return std::nullopt;
    if (T.group_space.search(text)) {  // a space or an apostrophe only groups
        auto grouping = T.space_grouping.fullmatch(text);
        if (!grouping) return std::nullopt;
        return digits_of(T.group_space.sub(U"", (*grouping)[1]) + (*grouping)[2], written, context);
    }
    if (T.lakh_grouping.fullmatch(text) && T.rupee.search(written + U"\n" + context))
        return text::replace(text, U",", U"");
    bool point_in = contains(text, U'.'), comma_in = contains(text, U',');
    if (point_in && comma_in) {
        bool dot_last = text.rfind(U'.') > text.rfind(U',');
        if (!(dot_last ? T.comma_groups : T.point_groups).fullmatch(text)) return std::nullopt;
        ustr t = text::replace(text, dot_last ? U"," : U".", U"");
        return dot_last ? t : text::replace(t, U",", U".");
    }
    if (!point_in && !comma_in) return text;
    char32_t mark = point_in ? U'.' : U',';
    std::vector<ustr> parts;
    for (size_t a = 0;;) {
        size_t b = text.find(mark, a);
        parts.push_back(text.substr(a, b == ustr::npos ? ustr::npos : b - a));
        if (b == ustr::npos) break;
        a = b + 1;
    }
    for (const ustr& p : parts)
        if (p.empty()) return std::nullopt;
    auto point = decimal_mark(written, context);
    if (parts.size() > 2 || (point && *point != mark)) {  // the mark groups: complete threes
        bool threes = parts[0].size() >= 1 && parts[0].size() <= 3;
        for (size_t k = 1; threes && k < parts.size(); ++k) threes = parts[k].size() == 3;
        if (!threes) return std::nullopt;
        ustr out;
        for (const ustr& p : parts) out += p;
        return out;
    }
    if (!point && parts[1].size() == 3 && parts[0].size() <= 3) return std::nullopt;  // 1,250: unsettled
    return parts[0] + U"." + parts[1];
}

/// Decimal(sign + digits) * 10**scale under the default context (28 digits, ROUND_HALF_EVEN), then int(value)
/// when integral, else float(value) (None when not finite).
Number decimal_number(bool negative, const std::string& digits, int scale) {
    std::string coef;
    long exp = 0;
    bool frac = false;
    for (char c : digits) {
        if (c == '.') {
            frac = true;
            continue;
        }
        coef.push_back(c);
        if (frac) --exp;
    }
    size_t nz = coef.find_first_not_of('0');
    coef = nz == std::string::npos ? "0" : coef.substr(nz);
    exp += scale;
    if (coef.size() > 28) {  // round half even to 28 significant digits
        size_t drop = coef.size() - 28;
        std::string kept = coef.substr(0, 28), rest = coef.substr(28);
        bool half = rest[0] == '5' && rest.find_first_not_of('0', 1) == std::string::npos;
        bool up = rest[0] > '5' || (rest[0] == '5' && !half) || (half && (kept.back() - '0') % 2 == 1);
        if (up) {
            int k = static_cast<int>(kept.size()) - 1;
            while (k >= 0 && kept[k] == '9') kept[k--] = '0';
            if (k < 0)
                kept.insert(kept.begin(), '1');
            else
                ++kept[k];
        }
        coef = kept;
        exp += static_cast<long>(drop);
    }
    Number out;
    bool integral = exp >= 0;
    if (!integral) {
        size_t f = static_cast<size_t>(-exp);
        size_t from = coef.size() > f ? coef.size() - f : 0;
        integral = coef.find_first_not_of('0', from) == std::string::npos;
    }
    if (integral) {
        std::string whole = exp >= 0 ? coef + std::string(static_cast<size_t>(exp), '0')
                                     : (coef.size() > static_cast<size_t>(-exp) ? coef.substr(0, coef.size() + exp)
                                                                                : std::string("0"));
        size_t lead = whole.find_first_not_of('0');
        whole = lead == std::string::npos ? "0" : whole.substr(lead);
        out.kind = Number::INT;
        out.digits = (negative && whole != "0" ? "-" : "") + whole;
        return out;
    }
    std::string s = (negative ? "-" : "") + coef + "e" + std::to_string(exp);
    double v = 0.0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec == std::errc::result_out_of_range) {
        if (static_cast<long>(coef.size()) + exp > 0) return out;  // overflows to inf: None
        v = negative ? -0.0 : 0.0;
    }
    if (!std::isfinite(v)) return out;
    out.kind = Number::FLOAT;
    out.value = v;
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// dates

bool valid_date(long y, long m, long d) {
    static const int days[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (y < 1 || y > 9999 || m < 1 || m > 12 || d < 1) return false;
    bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return d <= days[m - 1] + (m == 2 && leap ? 1 : 0);
}

std::string iso_date(long y, long m, long d) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04ld-%02ld-%02ld", y, m, d);
    return buf;
}

/// datetime.fromisoformat(date + "T" + clock).isoformat() of Python 3.12; nullopt for its ValueError.
std::optional<std::string> iso_datetime(const std::string& date, const std::string& clock) {
    if (date.size() != 10) return std::nullopt;  // the date already holds a time
    const char* p = clock.c_str();
    const char* end = p + clock.size();
    const char* tz = p;
    while (tz < end && *tz != 'Z' && *tz != '+' && *tz != '-') ++tz;
    auto two = [](const char*& q, const char* lim, int& v) {
        if (lim - q < 2 || q[0] < '0' || q[0] > '9' || q[1] < '0' || q[1] > '9') return false;
        v = (q[0] - '0') * 10 + (q[1] - '0');
        q += 2;
        return true;
    };
    // [HH[:MM[:SS[.ffffff]]]], the d1 span always writes the colons
    auto hms = [&](const char* q, const char* lim, int* vals, int& micro) -> int {
        for (int i = 0; i < 3; ++i) {
            if (!two(q, lim, vals[i])) return -3;
            if (q >= lim) return 0;
            char c = *q++;
            if (c == ':') {
                if (q >= lim) return -3;
                continue;
            }
            if (c == '.' || c == ',') {
                if (i < 2) return -3;
                break;
            }
            return -4;
        }
        if (q >= lim) return -3;
        size_t take = std::min<size_t>(static_cast<size_t>(lim - q), 6);
        int v = 0;
        for (size_t k = 0; k < take; ++k) {
            if (q[k] < '0' || q[k] > '9') return -3;
            v = v * 10 + (q[k] - '0');
        }
        for (size_t k = take; k < 6; ++k) v *= 10;
        q += take;
        while (q < lim && *q >= '0' && *q <= '9') ++q;
        micro = v;
        return q != lim ? 1 : 0;
    };
    int t[3] = {0, 0, 0}, micro = 0;
    int rv = hms(p, tz, t, micro);
    if (rv < 0 || (tz == end && rv == 1)) return std::nullopt;
    long offset = 0;
    bool has_tz = tz < end;
    if (has_tz && *tz == 'Z') {
        if (tz + 1 != end) return std::nullopt;
    } else if (has_tz) {
        int sign = *tz == '-' ? -1 : 1;
        int o[3] = {0, 0, 0}, omicro = 0;
        if (hms(tz + 1, end, o, omicro) != 0) return std::nullopt;
        if (omicro) return std::nullopt;
        offset = sign * (o[0] * 3600L + o[1] * 60L + o[2]);
    }
    if (t[0] > 23 || t[1] > 59 || t[2] > 59) return std::nullopt;
    if (offset <= -86400 || offset >= 86400) return std::nullopt;
    char buf[64];
    int n = std::snprintf(buf, sizeof(buf), "%sT%02d:%02d:%02d", date.c_str(), t[0], t[1], t[2]);
    std::string out(buf, static_cast<size_t>(n));
    if (micro) {
        std::snprintf(buf, sizeof(buf), ".%06d", micro);
        out += buf;
    }
    if (has_tz) {
        long a = offset < 0 ? -offset : offset;
        std::snprintf(buf, sizeof(buf), "%c%02ld:%02ld", offset < 0 ? '-' : '+', a / 3600, (a % 3600) / 60);
        out += buf;
        if (a % 60) {
            std::snprintf(buf, sizeof(buf), ":%02ld", a % 60);
            out += buf;
        }
    }
    return out;
}

struct Context {
    explicit Context(const ustr& c) : context(c) {}
    const ustr& context;
    std::optional<ustr> folded_;
    bool ordered_ = false;
    std::optional<std::string> order_;

    const ustr& folded() {
        if (!folded_) folded_ = text::fold(context);
        return *folded_;
    }
    const std::optional<std::string>& order();
};

std::optional<std::string> date_order_of(const ustr& context, const ustr& folded) {
    const Tables& T = tables();
    std::set<std::string> explicit_;
    if (T.format_dmy.search(folded)) explicit_.insert("dmy");
    if (T.format_mdy.search(folded)) explicit_.insert("mdy");
    if (!explicit_.empty()) return one(explicit_);
    std::vector<ustr> locales = T.locale_order.findall(folded);
    if (!locales.empty()) {
        std::set<std::string> orders;
        for (const ustr& l : locales) {
            ustr k = text::replace(l, U"_", U"-");
            orders.insert(k == U"en" || k == U"en-us" ? "mdy" : "dmy");
        }
        return one(orders);
    }
    std::set<std::string> orders;
    for (const auto& m : T.numeric_date.finditer(context)) {
        int a = to_int(m[1]), b = to_int(m[3]), year = to_int(m[4]);
        if (m[4].size() != 4 || a > 31 || b > 31 || a < 1 || b < 1) continue;
        if (valid_date(year, b, a) && (a > 12) != (b > 12)) orders.insert("dmy");
        if (valid_date(year, a, b) && (a > 12) != (b > 12)) orders.insert("mdy");
    }
    return one(orders);
}

const std::optional<std::string>& Context::order() {
    if (!ordered_) {
        order_ = date_order_of(context, folded());
        ordered_ = true;
    }
    return order_;
}

std::vector<std::array<long, 3>> candidates(long year, long a, long b, const std::optional<std::string>& order) {
    std::array<long, 3> dmy{year, b, a}, mdy{year, a, b};
    if (!order) return {dmy, mdy};
    return {*order == "dmy" ? dmy : mdy};
}

std::pair<std::optional<std::string>, bool> parse_date_in(const ustr& text_in, Context& ctx) {
    const Tables& T = tables();
    ustr text(text::strip(text_in));
    if (text.empty()) return {std::nullopt, false};
    // Keep an explicitly written time and timezone, with no default time or timezone.
    if (auto timed = T.timed.fullmatch(text)) {
        auto [date, ambiguous] = parse_date_in((*timed)[1], ctx);
        if (!date) return {std::nullopt, ambiguous};
        ustr clock = (*timed)[2];
        if (clock[1] == U':') clock = U"0" + clock;
        // fromisoformat reads UTF-8 bytes: a non-ASCII digit fails its digit checks, except in the truncated
        // fraction tail before a timezone, which it skips
        return {iso_datetime(*date, text::to_utf8(clock)), false};
    }
    if (auto numeric = T.numeric_date.fullmatch(text)) {
        const auto& m = *numeric;
        long a = to_int(m[1]), b = to_int(m[3]), c = to_int(m[4]);
        std::vector<std::array<long, 3>> cands;
        if (m[1].size() == 4) {
            cands = {{a, b, c}};
        } else if (m[4].size() == 4) {
            cands = candidates(c, a, b, ctx.order());
        } else {
            // A century is never invented: another unambiguous complete date must establish it.
            if (m[4].size() != 2) return {std::nullopt, false};
            std::set<long> centuries;
            std::vector<ustr> complete;
            for (const auto& x : T.numeric_date.finditer(ctx.context))
                if (x[1].size() == 4 || x[4].size() == 4) complete.push_back(x[0]);
            const ustr& folded = ctx.folded();
            for (const auto& x : T.word_date.finditer(folded)) complete.push_back(x[0]);
            for (const ustr& cand : complete) {
                auto [value, ambiguous] = parse_date_in(cand, ctx);
                if (value && !ambiguous) centuries.insert(std::stol(value->substr(0, 4)) / 100 * 100);
            }
            if (centuries.size() != 1) return {std::nullopt, false};
            cands = candidates(*centuries.begin() + c, a, b, ctx.order());
        }
        std::set<std::string> values;
        for (const auto& [y, mo, d] : cands)
            if (valid_date(y, mo, d)) values.insert(iso_date(y, mo, d));
        if (values.size() > 1) return {std::nullopt, true};
        if (values.empty()) return {std::nullopt, false};
        return {*values.begin(), false};
    }
    if (auto cjk = T.cjk_date.fullmatch(text)) {
        long y = to_int((*cjk)[1]), mo = to_int((*cjk)[2]), d = to_int((*cjk)[3]);
        if (!valid_date(y, mo, d)) return {std::nullopt, false};
        return {iso_date(y, mo, d), false};
    }
    ustr w = text::fold(text);
    w = T.ordinal.sub(U"", w);
    w = T.ordinal_mark.sub(U"", w);
    w = T.article.sub(U" ", w);
    std::vector<ustr> words = text::split(T.comma_point.sub(U" ", w));
    if (!words.empty()) {
        ustr first = words[0];
        const uview feira = U"-feira";
        if (first.size() >= feira.size() && uview(first).substr(first.size() - feira.size()) == feira)
            first.resize(first.size() - feira.size());
        if (T.weekdays.count(first)) words.erase(words.begin());
    }
    if (words.size() != 3) return {std::nullopt, false};
    long month;
    ustr day, year;
    if (auto it = T.month_of.find(words[0]); it != T.month_of.end()) {
        month = it->second;
        day = words[1];
        year = words[2];
    } else if (auto jt = T.month_of.find(words[1]); jt != T.month_of.end()) {
        day = words[0];
        month = jt->second;
        year = words[2];
    } else {
        return {std::nullopt, false};
    }
    if (!text::all_digit(day) || !text::all_digit(year) || year.size() != 4) return {std::nullopt, false};
    // int() reads decimal digits only (a superscript is a digit, not a decimal: ValueError)
    if (!text::all_decimal(year) || !text::all_decimal(day) || day.size() > 4300) return {std::nullopt, false};
    std::string dd = text::ascii_digits(day);
    size_t lead = dd.find_first_not_of('0');
    dd = lead == std::string::npos ? "0" : dd.substr(lead);
    if (dd.size() > 10 || std::stoll(dd) > 2147483647LL)
        throw PyError("OverflowError: signed integer is greater than maximum");
    long y = to_int(year), d = std::stol(dd);
    if (!valid_date(y, month, d)) return {std::nullopt, false};
    return {iso_date(y, month, d), false};
}

}  // namespace

std::optional<ustr> written_unit(const ustr& text) {
    const Tables& T = tables();
    uview r = text::rstrip(text);
    if (!r.empty() && r.back() == U'%') return ustr(U"%");
    std::vector<ustr> markers = T.currency_re.findall(text);
    if (markers.size() != 1) return std::nullopt;
    auto it = T.name_of.find(text::casefold(markers[0]));
    if (it == T.name_of.end()) throw PyError("KeyError: " + py_repr(text::casefold(markers[0])));
    return it->second;
}

Number parse_number(const ustr& text_in, const ustr& context_in, const std::optional<ustr>& unit) {
    const Tables& T = tables();
    ustr context = context_in;
    if (unit && !unit->empty() && T.currency_re.fullmatch(ustr(text::strip(*unit)))) context += U"\n" + *unit;
    const ustr& written = text_in;
    ustr text(text::strip(text_in));
    text = text::replace(text, U"\u2212", U"-");
    text = text::replace(text, U"\u00a0", U" ");
    text = text::replace(text, U"\u202f", U" ");
    if (!text.empty() && text.back() == U'%') text.pop_back();
    text = ustr(text::rstrip(text));
    bool negative = !text.empty() && text.front() == U'(' && text.back() == U')';
    if (negative) text = ustr(text::strip(uview(text).substr(1, text.size() >= 2 ? text.size() - 2 : 0)));
    std::optional<char32_t> sign;
    bool currency = false;
    for (int k = 0; k < 2; ++k) {  // one currency and one sign, in either order
        if (!currency) {
            if (auto m = T.currency_ends.fullmatch(text)) {
                currency = true;
                text = ustr(text::strip(m->has(1) && m->end(1) > m->start(1) ? (*m)[2] : (*m)[3]));
            }
        }
        if (!sign && !text.empty() && (text[0] == U'-' || text[0] == U'+')) {
            sign = text[0];
            text = ustr(text::strip(uview(text).substr(1)));
        }
    }
    Number none;
    if (negative && sign) return none;
    int scale = 0;
    bool scaled = true;
    if (auto word = T.scale.search(text)) {
        ustr w = (*word)[1];
        if (w == U"Billion") {
            scaled = false;
        } else {
            auto it = T.scale_of.find(text::lower(w));
            if (it == T.scale_of.end()) throw PyError("KeyError: " + py_repr(text::lower(w)));
            scale = it->second;
        }
        text = text.substr(0, static_cast<size_t>(word->start()));
    } else if (auto suffix = T.suffix.search(text)) {
        if (!(T.currency_re.search(written + U"\n" + context) || T.counted.search(context))) return none;
        ustr s = text::lower((*suffix)[1]);
        if (s == U"k") {
            scale = 3;
        } else if (s == U"m") {
            scale = 6;
        } else if (s == U"b" || s == U"bn") {
            scale = 9;
        } else {
            throw PyError("KeyError: " + py_repr(s));
        }
        text = text.substr(0, static_cast<size_t>(suffix->start()));
    }
    auto digits = digits_of(text, written, context);
    if (!digits || !scaled) return none;
    bool neg = negative || (sign && *sign == U'-');
    return decimal_number(neg, text::ascii_digits(*digits), scale);
}

std::optional<std::string> date_order(const ustr& context) { return date_order_of(context, text::fold(context)); }

std::pair<std::optional<std::string>, bool> parse_date(const ustr& text, const ustr& context) {
    Context ctx(context);
    return parse_date_in(text, ctx);
}

}  // namespace flm::d1::parsing
