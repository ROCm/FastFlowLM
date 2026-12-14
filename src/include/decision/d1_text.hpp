// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_text.hpp
/// \brief Python 3.12 text semantics the d1 contract relies on, on code points (Python string indices):
///        the str methods (casefold, lower, strip, split, isalnum, isdigit, ...) and a `re` work-alike.
/// \author FastFlowLM Team
/// \date 2026-12-10
/// \note The upstream d1 package reads numbers, dates and token offsets with `re` and `unicodedata`; a model
///       answer must come out the same, so the tables are Python's own (gen_unicode.py) and Regex follows `sre`:
///       Unicode \d \w \s \b, IGNORECASE through simple lower case plus `re._casefix`, `$` before a final
///       newline, fixed-width lookbehind, backreferences, lazy and counted repeats. The matcher backtracks on a
///       heap stack, never the C++ call stack.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace flm::d1::text {

using ustr = std::u32string;
using uview = std::u32string_view;

/// UTF-8 to code points; a malformed byte becomes U+FFFD.
ustr from_utf8(std::string_view s);
std::string to_utf8(uview s);
inline ustr U(std::string_view s) { return from_utf8(s); }

bool is_alnum(char32_t c);
bool is_alpha(char32_t c);
bool is_digit(char32_t c);
bool is_decimal(char32_t c);
bool is_space(char32_t c);
/// str.isprintable (what repr() writes as itself)
bool is_printable(char32_t c);
inline bool is_word(char32_t c) { return c == U'_' || is_alnum(c); }
/// unicodedata.decimal(c), -1 when `c` is no decimal digit.
int decimal_value(char32_t c);

/// str.casefold, str.lower (per character, no final-sigma context) and parsing._fold:
/// NFKD(casefold(s)) without its combining characters.
ustr casefold(uview s);
ustr lower(uview s);
ustr fold(uview s);

bool all_alnum(uview s);    ///< str.isalnum
bool all_alpha(uview s);    ///< str.isalpha
bool all_digit(uview s);    ///< str.isdigit
bool all_decimal(uview s);  ///< str.isdecimal

uview strip(uview s);
uview lstrip(uview s);
uview rstrip(uview s);
/// str.split() with no separator.
std::vector<ustr> split(uview s);
/// str.replace
ustr replace(uview s, uview from, uview to);
/// `s` with its decimal digits (any script) as ASCII: what int() and Decimal() read.
std::string ascii_digits(uview s);

/// `re.error` of a pattern this module does not compile.
struct RegexError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Regex {
public:
    enum Flags { IGNORECASE = 1 };

    /// One match: spans of the whole match (group 0) and every group, -1 for a group that did not take part.
    struct Match {
        const ustr* subject = nullptr;
        std::vector<long> spans;

        long start(int g = 0) const { return spans[2 * g]; }
        long end(int g = 0) const { return spans[2 * g + 1]; }
        bool has(int g) const { return spans[2 * g] >= 0; }
        /// m[g], "" when the group did not take part (Python: None).
        ustr operator[](int g) const;
    };

    explicit Regex(uview pattern, int flags = 0);
    explicit Regex(std::string_view utf8_pattern, int flags = 0) : Regex(from_utf8(utf8_pattern), flags) {}
    ~Regex();
    Regex(Regex&&) noexcept;
    Regex& operator=(Regex&&) noexcept;
    Regex(const Regex&) = delete;
    Regex& operator=(const Regex&) = delete;

    int groups() const;
    std::optional<Match> search(const ustr& s, size_t pos = 0) const;
    std::optional<Match> match(const ustr& s, size_t pos = 0) const;
    std::optional<Match> fullmatch(const ustr& s) const;
    std::vector<Match> finditer(const ustr& s) const;
    /// re.findall: the whole matches with no group, else group 1 (more groups are not used here).
    std::vector<ustr> findall(const ustr& s) const;
    /// re.subn with a function replacement; `count` gets the number of replacements.
    ustr sub(const std::function<ustr(const Match&)>& repl, const ustr& s, size_t* count = nullptr) const;
    /// re.sub with a literal replacement (no backslash escapes).
    ustr sub(uview repl, const ustr& s, size_t* count = nullptr) const;

    /// re.escape
    static ustr escape(uview s);

    struct Program;

private:
    std::unique_ptr<Program> prog_;
    std::optional<Match> run_at(const ustr& s, size_t pos, bool full, bool must_advance) const;
};

}  // namespace flm::d1::text
