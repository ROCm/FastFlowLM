// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_parsing.hpp
/// \brief Port of the upstream d1 package's parsing.py: strict readings of a pointed number or date span.
/// \author FastFlowLM Team
/// \date 2026-12-10
/// \note Line for line with parsing.py on Python 3.12 (d1_text gives its str and `re` semantics); the test
///       src/test/d1_contract replays the package's own outputs. Where the package raises (a KeyError on a
///       currency or scale word only `re`'s case folding accepts, an OverflowError of datetime.date) this
///       throws PyError with the Python message.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "decision/d1_text.hpp"

namespace flm::d1::parsing {

using text::ustr;
using text::uview;

/// An exception the upstream code raises (and does not catch): the request fails as it does there.
struct PyError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// parse_number's int | float | None. An int keeps all its digits (Python ints have no bound).
struct Number {
    enum Kind { NONE, INT, FLOAT } kind = NONE;
    std::string digits;  ///< INT: decimal digits, '-' first when negative
    double value = 0.0;  ///< FLOAT
};

std::optional<ustr> written_unit(const ustr& text);
Number parse_number(const ustr& text, const ustr& context = {}, const std::optional<ustr>& unit = std::nullopt);
/// "dmy", "mdy" or None.
std::optional<std::string> date_order(const ustr& context);
/// ISO value and unresolved-ambiguity flag; an invalid or unrecognised span is (None, false).
std::pair<std::optional<std::string>, bool> parse_date(const ustr& text, const ustr& context = {});

}  // namespace flm::d1::parsing
