// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_text.cpp
/// \brief Python 3.12 str and `re` semantics on code points (see d1_text.hpp).
/// \author FastFlowLM Team
/// \date 2026-12-10

#include "decision/d1_text.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace flm::d1::text {

namespace {

struct MapEntry {
    char32_t cp;
    uint32_t off;
    uint32_t len;
};
struct Pair {
    char32_t a, b;
};
struct Range {
    char32_t lo, hi;
};
struct Valued {
    char32_t lo, hi;
    int v;
};

#include "d1_unicode_data.inc"

template <size_t N>
bool in_ranges(const Range (&rs)[N], char32_t c) {
    auto it = std::upper_bound(rs, rs + N, c, [](char32_t x, const Range& r) { return x < r.lo; });
    return it != rs && c <= (it - 1)->hi;
}

template <size_t N>
const MapEntry* find_map(const MapEntry (&m)[N], char32_t c) {
    auto it = std::lower_bound(m, m + N, c, [](const MapEntry& e, char32_t x) { return e.cp < x; });
    return it != m + N && it->cp == c ? it : nullptr;
}

template <size_t N>
char32_t find_pair(const Pair (&m)[N], char32_t c) {
    auto it = std::lower_bound(m, m + N, c, [](const Pair& e, char32_t x) { return e.a < x; });
    return it != m + N && it->a == c ? it->b : c;
}

template <size_t N, size_t P>
ustr apply_map(const MapEntry (&m)[N], const char32_t (&pool)[P], uview s) {
    ustr out;
    out.reserve(s.size());
    for (char32_t c : s) {
        if (const MapEntry* e = find_map(m, c))
            out.append(pool + e->off, e->len);
        else
            out.push_back(c);
    }
    return out;
}

char32_t sre_lower(char32_t c) { return find_pair(SRE_LOWER, c); }
char32_t sre_upper(char32_t c) { return find_pair(SRE_UPPER, c); }
bool sre_cased(char32_t c) { return sre_lower(c) != c || sre_upper(c) != c; }

/// re._casefix._EXTRA_CASES[lo], empty when `lo` has none.
std::vector<char32_t> sre_fixes(char32_t lo) {
    std::vector<char32_t> out;
    for (const Pair& p : SRE_EXTRA)
        if (p.a == lo) out.push_back(p.b);
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// str

ustr from_utf8(std::string_view s) {
    ustr out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b = static_cast<unsigned char>(s[i]);
        int len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 0;
        char32_t c = len == 1 ? b : len == 2 ? (b & 0x1F) : len == 3 ? (b & 0x0F) : (b & 0x07);
        bool ok = len > 0 && i + len <= n;
        for (int k = 1; ok && k < len; ++k) {
            unsigned char t = static_cast<unsigned char>(s[i + k]);
            ok = (t & 0xC0) == 0x80;
            c = (c << 6) | (t & 0x3F);
        }
        if (ok && len > 1) {
            static const char32_t least[] = {0, 0, 0x80, 0x800, 0x10000};
            ok = c >= least[len] && c < 0x110000;
        }
        if (!ok) {
            out.push_back(0xFFFD);
            ++i;
            continue;
        }
        out.push_back(c);
        i += len;
    }
    return out;
}

std::string to_utf8(uview s) {
    std::string out;
    out.reserve(s.size());
    for (char32_t c : s) {
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
        } else if (c < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (c >> 6)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else if (c < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (c >> 12)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (c >> 18)));
            out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
        }
    }
    return out;
}

bool is_alnum(char32_t c) { return in_ranges(IS_ALNUM, c); }
bool is_alpha(char32_t c) { return in_ranges(IS_ALPHA, c); }
bool is_digit(char32_t c) { return in_ranges(IS_DIGIT, c); }
bool is_space(char32_t c) { return in_ranges(IS_SPACE, c); }
bool is_printable(char32_t c) { return in_ranges(IS_PRINTABLE, c); }
bool is_decimal(char32_t c) { return decimal_value(c) >= 0; }

int decimal_value(char32_t c) {
    auto it = std::upper_bound(std::begin(DECIMAL), std::end(DECIMAL), c,
                               [](char32_t x, const Valued& r) { return x < r.lo; });
    if (it == std::begin(DECIMAL) || c > (it - 1)->hi) return -1;
    return (it - 1)->v + static_cast<int>(c - (it - 1)->lo);
}

ustr casefold(uview s) { return apply_map(CASEFOLD, CASEFOLD_pool, s); }
ustr lower(uview s) { return apply_map(LOWER, LOWER_pool, s); }

ustr fold(uview s) {
    ustr out;
    out.reserve(s.size());
    for (char32_t c : s) {
        if (c >= 0xAC00 && c <= 0xD7A3) {  // Hangul syllable: its conjoining jamo
            char32_t k = c - 0xAC00;
            out.push_back(0x1100 + k / 588);
            out.push_back(0x1161 + (k % 588) / 28);
            if (k % 28) out.push_back(0x11A7 + k % 28);
        } else if (const MapEntry* e = find_map(FOLD, c)) {
            out.append(FOLD_pool + e->off, e->len);
        } else {
            out.push_back(c);
        }
    }
    return out;
}

bool all_alnum(uview s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_alnum); }
bool all_alpha(uview s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_alpha); }
bool all_digit(uview s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_digit); }
bool all_decimal(uview s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_decimal); }

uview lstrip(uview s) {
    size_t a = 0;
    while (a < s.size() && is_space(s[a])) ++a;
    return s.substr(a);
}

uview rstrip(uview s) {
    size_t b = s.size();
    while (b > 0 && is_space(s[b - 1])) --b;
    return s.substr(0, b);
}

uview strip(uview s) { return rstrip(lstrip(s)); }

std::vector<ustr> split(uview s) {
    std::vector<ustr> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_space(s[i])) ++i;
        size_t j = i;
        while (j < s.size() && !is_space(s[j])) ++j;
        if (j > i) out.emplace_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

ustr replace(uview s, uview from, uview to) {
    ustr out;
    if (from.empty()) {  // Python puts `to` around every character
        for (char32_t c : s) {
            out.append(to);
            out.push_back(c);
        }
        out.append(to);
        return out;
    }
    size_t i = 0;
    while (true) {
        size_t j = s.find(from, i);
        if (j == uview::npos) break;
        out.append(s.substr(i, j - i));
        out.append(to);
        i = j + from.size();
    }
    out.append(s.substr(i));
    return out;
}

std::string ascii_digits(uview s) {
    ustr t;
    t.reserve(s.size());
    for (char32_t c : s) {
        int v = c >= 0x80 ? decimal_value(c) : -1;
        t.push_back(v >= 0 ? static_cast<char32_t>(U'0' + v) : c);
    }
    return to_utf8(t);
}

// ---------------------------------------------------------------------------------------------------------------
// re

namespace {

enum Cat { DIGIT = 1, NOT_DIGIT = 2, WORD = 4, NOT_WORD = 8, SPACE = 16, NOT_SPACE = 32 };

/// What one character position accepts.
struct CharSet {
    enum Kind { LIT, LIT_LOWER, ANY, CLASS } kind = LIT;
    char32_t c = 0;            // LIT: the character; LIT_LOWER: its lower case
    bool negate = false;       // CLASS
    bool lowered = false;      // CLASS: test the character's lower case (IGNORECASE with a cased member)
    std::vector<char32_t> chars;  // CLASS: sorted
    std::vector<std::pair<char32_t, char32_t>> ranges;
    int cats = 0;
};

bool cat_ok(int cats, char32_t c) {
    return ((cats & DIGIT) && is_decimal(c)) || ((cats & NOT_DIGIT) && !is_decimal(c)) ||
           ((cats & WORD) && is_word(c)) || ((cats & NOT_WORD) && !is_word(c)) || ((cats & SPACE) && is_space(c)) ||
           ((cats & NOT_SPACE) && !is_space(c));
}

bool test(const CharSet& s, char32_t c) {
    switch (s.kind) {
        case CharSet::LIT: return c == s.c;
        case CharSet::LIT_LOWER: return sre_lower(c) == s.c;
        case CharSet::ANY: return c != U'\n';
        case CharSet::CLASS: break;
    }
    if (s.lowered) c = sre_lower(c);
    bool in = std::binary_search(s.chars.begin(), s.chars.end(), c) || cat_ok(s.cats, c);
    for (size_t i = 0; !in && i < s.ranges.size(); ++i) in = s.ranges[i].first <= c && c <= s.ranges[i].second;
    return in != s.negate;
}

enum AssertKind { BOL, EOL, BEGIN, END, WORDB, NOT_WORDB };

struct Node {
    enum T { EMPTY, CHAR, CAT, ALT, GROUP, REPEAT, ASSERT, LOOK, BACKREF } t = EMPTY;
    int set = -1;
    std::vector<std::unique_ptr<Node>> kids;
    int group = -1;
    int min = 0, max = -1;
    bool greedy = true;
    int kind = 0;
    bool behind = false, negate = false, icase = false;
};
using NodeP = std::unique_ptr<Node>;

struct Inst {
    enum Op { CHAR, REPEAT, SPLIT, JMP, SAVE, ASSERT, LOOK, BACKREF, PROGRESS, MATCH } op;
    int a = 0, b = 0, c = 0;
    bool greedy = true;
};

}  // namespace

struct Regex::Program {
    std::vector<CharSet> sets;
    std::vector<std::vector<Inst>> codes;
    int ngroups = 0;
    int nregs = 0;
    std::vector<int> first;  // the sets a match can start with
    bool filter = false;
};

namespace {

class Compiler {
public:
    Compiler(uview p, int flags, Regex::Program& P) : p_(p), P_(P) {
        bool icase = flags & Regex::IGNORECASE;
        if (p_.substr(0, 4) == U"(?i)") {
            icase = true;
            i_ = 4;
        }
        NodeP root = alt(icase);
        if (i_ < p_.size()) throw RegexError("unbalanced parenthesis");
        P_.ngroups = groups_;
        P_.codes.emplace_back();
        emit(*root, 0);
        P_.codes[0].push_back({Inst::MATCH});
        bool unknown = false;
        bool nullable = first(*root, P_.first, unknown);
        P_.filter = !nullable && !unknown;
    }

private:
    uview p_;
    size_t i_ = 0;
    int groups_ = 0;
    Regex::Program& P_;

    bool more() const { return i_ < p_.size(); }
    char32_t peek() const { return p_[i_]; }
    bool eat(uview s) {
        if (p_.substr(i_, s.size()) != s) return false;
        i_ += s.size();
        return true;
    }

    int add_set(CharSet s) {
        P_.sets.push_back(std::move(s));
        return static_cast<int>(P_.sets.size()) - 1;
    }

    NodeP char_node(int set) {
        auto n = std::make_unique<Node>();
        n->t = Node::CHAR;
        n->set = set;
        return n;
    }

    NodeP literal(char32_t c, bool icase) {
        CharSet s;
        if (!icase || !sre_cased(c)) {
            s.c = c;
            return char_node(add_set(std::move(s)));
        }
        char32_t lo = sre_lower(c);
        std::vector<char32_t> fixes = sre_fixes(lo);
        if (fixes.empty()) {
            s.kind = CharSet::LIT_LOWER;
            s.c = lo;
        } else {
            s.kind = CharSet::CLASS;
            s.lowered = true;
            s.chars = fixes;
            s.chars.push_back(lo);
            std::sort(s.chars.begin(), s.chars.end());
        }
        return char_node(add_set(std::move(s)));
    }

    NodeP cat_node(int cats) {
        CharSet s;
        s.kind = CharSet::CLASS;
        s.cats = cats;
        return char_node(add_set(std::move(s)));
    }

    NodeP assert_node(int kind) {
        auto n = std::make_unique<Node>();
        n->t = Node::ASSERT;
        n->kind = kind;
        return n;
    }

    long hex(int digits) {
        long v = 0;
        for (int k = 0; k < digits; ++k) {
            if (!more()) throw RegexError("incomplete escape");
            char32_t c = p_[i_++];
            int d = c >= U'0' && c <= U'9' ? int(c - U'0') : c >= U'a' && c <= U'f' ? int(c - U'a' + 10)
                    : c >= U'A' && c <= U'F' ? int(c - U'A' + 10) : -1;
            if (d < 0) throw RegexError("bad escape");
            v = v * 16 + d;
        }
        return v;
    }

    /// The character of a simple escape (after the backslash), or -1 when it is no character.
    long char_escape(char32_t c) {
        switch (c) {
            case U'n': return U'\n';
            case U't': return U'\t';
            case U'r': return U'\r';
            case U'f': return U'\f';
            case U'v': return U'\v';
            case U'a': return U'\a';
            case U'x': return hex(2);
            case U'u': return hex(4);
            case U'U': return hex(8);
            default: break;
        }
        if (c < 0x80 && ((c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z') || (c >= U'0' && c <= U'9')))
            return -1;
        return c;
    }

    static int cat_of(char32_t c) {
        switch (c) {
            case U'd': return DIGIT;
            case U'D': return NOT_DIGIT;
            case U'w': return WORD;
            case U'W': return NOT_WORD;
            case U's': return SPACE;
            case U'S': return NOT_SPACE;
            default: return 0;
        }
    }

    NodeP alt(bool icase) {
        std::vector<NodeP> kids;
        kids.push_back(seq(icase));
        while (more() && peek() == U'|') {
            ++i_;
            kids.push_back(seq(icase));
        }
        if (kids.size() == 1) return std::move(kids[0]);
        auto n = std::make_unique<Node>();
        n->t = Node::ALT;
        n->kids = std::move(kids);
        return n;
    }

    bool quantifier(int& lo, int& hi) {
        if (!more()) return false;
        char32_t c = peek();
        if (c == U'*') { lo = 0; hi = -1; ++i_; return true; }
        if (c == U'+') { lo = 1; hi = -1; ++i_; return true; }
        if (c == U'?') { lo = 0; hi = 1; ++i_; return true; }
        if (c != U'{') return false;
        size_t j = i_ + 1;
        auto num = [&](long& v) {
            size_t s = j;
            v = 0;
            while (j < p_.size() && p_[j] >= U'0' && p_[j] <= U'9') v = v * 10 + (p_[j++] - U'0');
            return j > s;
        };
        long a = 0, b = -1;
        bool has_a = num(a);
        if (j < p_.size() && p_[j] == U',') {
            ++j;
            long v;
            if (num(v)) b = v;
        } else {
            if (!has_a) return false;
            b = a;
        }
        if (j >= p_.size() || p_[j] != U'}') return false;  // `{` is then a literal
        if (b >= 0 && b < a) throw RegexError("min repeat greater than max repeat");
        i_ = j + 1;
        lo = static_cast<int>(a);
        hi = static_cast<int>(b);
        return true;
    }

    NodeP seq(bool icase) {
        std::vector<NodeP> kids;
        while (more() && peek() != U'|' && peek() != U')') {
            NodeP a = atom(icase);
            int lo, hi;
            if (quantifier(lo, hi)) {
                if (a->t == Node::ASSERT || a->t == Node::LOOK) throw RegexError("nothing to repeat");
                auto r = std::make_unique<Node>();
                r->t = Node::REPEAT;
                r->min = lo;
                r->max = hi;
                if (more() && peek() == U'?') {
                    r->greedy = false;
                    ++i_;
                }
                if (more() && (peek() == U'*' || peek() == U'+' || peek() == U'?' || peek() == U'{'))
                    throw RegexError("multiple repeat");
                r->kids.push_back(std::move(a));
                a = std::move(r);
            }
            kids.push_back(std::move(a));
        }
        if (kids.size() == 1) return std::move(kids[0]);
        auto n = std::make_unique<Node>();
        n->t = kids.empty() ? Node::EMPTY : Node::CAT;
        n->kids = std::move(kids);
        return n;
    }

    NodeP atom(bool icase) {
        char32_t c = p_[i_++];
        if (c == U'(') return group(icase);
        if (c == U'[') return klass(icase);
        if (c == U'.') {
            CharSet s;
            s.kind = CharSet::ANY;
            return char_node(add_set(std::move(s)));
        }
        if (c == U'^') return assert_node(BOL);
        if (c == U'$') return assert_node(EOL);
        if (c == U'*' || c == U'+' || c == U'?') throw RegexError("nothing to repeat");
        if (c != U'\\') return literal(c, icase);
        if (!more()) throw RegexError("bad escape (end of pattern)");
        c = p_[i_++];
        if (int cat = cat_of(c)) return cat_node(cat);
        if (c == U'b') return assert_node(WORDB);
        if (c == U'B') return assert_node(NOT_WORDB);
        if (c == U'A') return assert_node(BEGIN);
        if (c == U'Z') return assert_node(END);
        if (c >= U'1' && c <= U'9') {
            int g = static_cast<int>(c - U'0');
            if (more() && peek() >= U'0' && peek() <= U'9') g = g * 10 + static_cast<int>(p_[i_++] - U'0');
            if (g > groups_) throw RegexError("invalid group reference");
            auto n = std::make_unique<Node>();
            n->t = Node::BACKREF;
            n->group = g;
            n->icase = icase;
            return n;
        }
        long v = char_escape(c);
        if (v < 0) throw RegexError("bad escape");
        return literal(static_cast<char32_t>(v), icase);
    }

    NodeP group(bool icase) {
        auto n = std::make_unique<Node>();
        if (eat(U"?:")) {
            n->t = Node::GROUP;
        } else if (eat(U"?i:")) {
            n->t = Node::GROUP;
            icase = true;
        } else if (eat(U"?=") || eat(U"?!")) {
            n->t = Node::LOOK;
            n->negate = p_[i_ - 1] == U'!';
        } else if (eat(U"?<=") || eat(U"?<!")) {
            n->t = Node::LOOK;
            n->behind = true;
            n->negate = p_[i_ - 1] == U'!';
        } else if (more() && peek() == U'?') {
            throw RegexError("unsupported group");
        } else {
            n->t = Node::GROUP;
            n->group = ++groups_;
        }
        n->kids.push_back(alt(icase));
        if (!eat(U")")) throw RegexError("missing ), unterminated subpattern");
        return n;
    }

    NodeP klass(bool icase) {
        CharSet s;
        s.kind = CharSet::CLASS;
        if (more() && peek() == U'^') {
            s.negate = true;
            ++i_;
        }
        std::vector<std::pair<char32_t, char32_t>> items;
        bool first_item = true;
        while (true) {
            if (!more()) throw RegexError("unterminated character set");
            char32_t c = p_[i_++];
            if (c == U']' && !first_item) break;
            first_item = false;
            long lo;
            if (c == U'\\') {
                if (!more()) throw RegexError("bad escape");
                char32_t e = p_[i_++];
                if (int cat = cat_of(e)) {
                    s.cats |= cat;
                    continue;
                }
                lo = e == U'b' ? U'\b' : char_escape(e);
                if (lo < 0) throw RegexError("bad escape");
            } else {
                lo = c;
            }
            long hi = lo;
            if (i_ + 1 < p_.size() && peek() == U'-' && p_[i_ + 1] != U']') {
                ++i_;
                char32_t d = p_[i_++];
                if (d == U'\\') {
                    if (!more()) throw RegexError("bad escape");
                    char32_t e = p_[i_++];
                    hi = e == U'b' ? U'\b' : char_escape(e);
                    if (hi < 0) throw RegexError("bad character range");
                } else {
                    hi = d;
                }
                if (hi < lo) throw RegexError("bad character range");
            }
            items.emplace_back(static_cast<char32_t>(lo), static_cast<char32_t>(hi));
        }
        bool cased = false;
        if (icase)
            for (auto& [lo, hi] : items)
                for (char32_t c = lo; !cased && c <= hi; ++c) cased = sre_cased(c) || c > 0xFFFF;
        if (!cased) {
            for (auto& r : items) {
                if (r.first == r.second)
                    s.chars.push_back(r.first);
                else
                    s.ranges.push_back(r);
            }
        } else {  // sre: the members' lower case and their _EXTRA_CASES, matched by the character's lower case
            s.lowered = true;
            for (auto& [lo, hi] : items) {
                if (hi - lo > 0x20000) throw RegexError("case-insensitive range too large");
                for (char32_t c = lo; c <= hi; ++c) {
                    char32_t l = sre_lower(c);
                    s.chars.push_back(l);
                    for (char32_t f : sre_fixes(l)) s.chars.push_back(f);
                }
            }
        }
        std::sort(s.chars.begin(), s.chars.end());
        s.chars.erase(std::unique(s.chars.begin(), s.chars.end()), s.chars.end());
        return char_node(add_set(std::move(s)));
    }

    static bool nullable(const Node& n) {
        switch (n.t) {
            case Node::CHAR: return false;
            case Node::CAT:
                for (auto& k : n.kids)
                    if (!nullable(*k)) return false;
                return true;
            case Node::ALT:
                for (auto& k : n.kids)
                    if (nullable(*k)) return true;
                return false;
            case Node::GROUP: return nullable(*n.kids[0]);
            case Node::REPEAT: return n.min == 0 || nullable(*n.kids[0]);
            default: return true;
        }
    }

    /// Fixed width of a lookbehind body.
    static int width(const Node& n) {
        switch (n.t) {
            case Node::CHAR: return 1;
            case Node::CAT: {
                int w = 0;
                for (auto& k : n.kids) w += width(*k);
                return w;
            }
            case Node::ALT: {
                int w = width(*n.kids[0]);
                for (auto& k : n.kids)
                    if (width(*k) != w) throw RegexError("look-behind requires fixed-width pattern");
                return w;
            }
            case Node::GROUP: return width(*n.kids[0]);
            case Node::REPEAT:
                if (n.min != n.max) throw RegexError("look-behind requires fixed-width pattern");
                return n.min * width(*n.kids[0]);
            case Node::BACKREF: throw RegexError("look-behind requires fixed-width pattern");
            default: return 0;
        }
    }

    /// Adds the sets a match of `n` can start with; returns whether `n` can match empty (then what follows counts).
    static bool first(const Node& n, std::vector<int>& out, bool& unknown) {
        switch (n.t) {
            case Node::CHAR: out.push_back(n.set); return false;
            case Node::CAT:
                for (auto& k : n.kids)
                    if (!first(*k, out, unknown)) return false;
                return true;
            case Node::ALT: {
                bool any = false;
                for (auto& k : n.kids) any = first(*k, out, unknown) || any;
                return any;
            }
            case Node::GROUP: return first(*n.kids[0], out, unknown);
            case Node::REPEAT: return first(*n.kids[0], out, unknown) || n.min == 0;
            case Node::BACKREF: unknown = true; return true;
            default: return true;
        }
    }

    int here(int code) const { return static_cast<int>(P_.codes[code].size()); }
    void put(int code, Inst in) { P_.codes[code].push_back(in); }

    void emit(const Node& n, int code) {
        switch (n.t) {
            case Node::EMPTY: return;
            case Node::CHAR: put(code, {Inst::CHAR, n.set}); return;
            case Node::CAT:
                for (auto& k : n.kids) emit(*k, code);
                return;
            case Node::ALT: {
                std::vector<int> jumps;
                for (size_t k = 0; k < n.kids.size(); ++k) {
                    int split = -1;
                    if (k + 1 < n.kids.size()) {
                        split = here(code);
                        put(code, {Inst::SPLIT, split + 1, 0});
                    }
                    emit(*n.kids[k], code);
                    if (k + 1 < n.kids.size()) {
                        jumps.push_back(here(code));
                        put(code, {Inst::JMP});
                        P_.codes[code][split].b = here(code);
                    }
                }
                for (int j : jumps) P_.codes[code][j].a = here(code);
                return;
            }
            case Node::GROUP:
                if (n.group >= 0) put(code, {Inst::SAVE, 2 * n.group});
                emit(*n.kids[0], code);
                if (n.group >= 0) put(code, {Inst::SAVE, 2 * n.group + 1});
                return;
            case Node::REPEAT: return emit_repeat(n, code);
            case Node::ASSERT: put(code, {Inst::ASSERT, n.kind}); return;
            case Node::LOOK: {
                int sub = static_cast<int>(P_.codes.size());
                P_.codes.emplace_back();
                emit(*n.kids[0], sub);
                put(sub, {Inst::MATCH});
                put(code, {Inst::LOOK, sub, n.behind ? width(*n.kids[0]) : -1, n.negate ? 1 : 0});
                return;
            }
            case Node::BACKREF: put(code, {Inst::BACKREF, n.group, n.icase ? 1 : 0}); return;
        }
    }

    void emit_repeat(const Node& n, int code) {
        const Node& kid = *n.kids[0];
        if (kid.t == Node::CHAR) {
            Inst in{Inst::REPEAT, kid.set, n.min, n.max};
            in.greedy = n.greedy;
            put(code, in);
            return;
        }
        for (int k = 0; k < n.min; ++k) emit(kid, code);
        if (n.max < 0) {
            bool guard = nullable(kid);
            int reg = guard ? P_.nregs++ : -1;
            int loop = here(code);
            put(code, {Inst::SPLIT});
            int body = here(code);
            if (guard) put(code, {Inst::SAVE, -1 - reg});
            emit(kid, code);
            int progress = here(code);
            if (guard) put(code, {Inst::PROGRESS, -1 - reg});
            put(code, {Inst::JMP, loop});
            int out = here(code);
            if (guard) P_.codes[code][progress].b = out;  // sre: an empty iteration ends the loop, captures kept
            P_.codes[code][loop].a = n.greedy ? body : out;
            P_.codes[code][loop].b = n.greedy ? out : body;
            return;
        }
        std::vector<int> splits;
        for (int k = n.min; k < n.max; ++k) {
            splits.push_back(here(code));
            put(code, {Inst::SPLIT});
            P_.codes[code][splits.back()].a = here(code);  // body (fixed below for lazy)
            emit(kid, code);
        }
        int out = here(code);
        for (int s : splits) {
            Inst& in = P_.codes[code][s];
            int body = in.a;
            in.a = n.greedy ? body : out;
            in.b = n.greedy ? out : body;
        }
    }
};

/// Registers past the capture spans: SAVE/PROGRESS with a negative operand address register -1 - operand.
inline size_t slot_of(const Regex::Program& P, int a) {
    return a >= 0 ? static_cast<size_t>(a) : static_cast<size_t>(2 * (P.ngroups + 1) + (-1 - a));
}

struct Frame {
    enum Kind { BRANCH, RESTORE, REP_GREEDY, REP_LAZY } kind;
    int pc;
    long pos;
    long a;
};

bool word_at(const ustr& s, long i) { return i >= 0 && i < static_cast<long>(s.size()) && is_word(s[i]); }

bool check_assert(int kind, const ustr& s, long pos) {
    long n = static_cast<long>(s.size());
    switch (kind) {
        case BOL:
        case BEGIN: return pos == 0;
        case EOL: return pos == n || (pos + 1 == n && s[pos] == U'\n');
        case END: return pos == n;
        case WORDB: return n > 0 && word_at(s, pos - 1) != word_at(s, pos);
        case NOT_WORDB: return n > 0 && word_at(s, pos - 1) == word_at(s, pos);
    }
    return false;
}

/// Runs program `code` from `pos`; on a match `slots` holds the captures and `out_end` the end.
/// need_end >= 0: the match must end there; nonempty: it must not end at `pos`.
bool exec(const Regex::Program& P, int code, const ustr& s, long pos, long need_end, bool nonempty,
          std::vector<long>& slots, long& out_end) {
    const std::vector<Inst>& prog = P.codes[code];
    const long n = static_cast<long>(s.size());
    const long start = pos;
    std::vector<Frame> stack;
    int pc = 0;
    while (true) {
        bool ok = true;
        const Inst& in = prog[pc];
        switch (in.op) {
            case Inst::CHAR:
                if (pos < n && test(P.sets[in.a], s[pos])) {
                    ++pos;
                    ++pc;
                } else {
                    ok = false;
                }
                break;
            case Inst::REPEAT: {
                const CharSet& cs = P.sets[in.a];
                long maxc = in.c < 0 ? LONG_MAX : in.c;
                long from = pos, cnt = 0;
                if (in.greedy) {
                    while (cnt < maxc && pos < n && test(cs, s[pos])) {
                        ++pos;
                        ++cnt;
                    }
                    if (cnt < in.b) {
                        ok = false;
                        break;
                    }
                    if (cnt > in.b) stack.push_back({Frame::REP_GREEDY, pc + 1, pos, from + in.b});
                } else {
                    while (cnt < in.b && pos < n && test(cs, s[pos])) {
                        ++pos;
                        ++cnt;
                    }
                    if (cnt < in.b) {
                        ok = false;
                        break;
                    }
                    if (cnt < maxc) stack.push_back({Frame::REP_LAZY, pc, pos, from});
                }
                ++pc;
                break;
            }
            case Inst::SPLIT:
                stack.push_back({Frame::BRANCH, in.b, pos, 0});
                pc = in.a;
                break;
            case Inst::JMP: pc = in.a; break;
            case Inst::SAVE: {
                size_t k = slot_of(P, in.a);
                stack.push_back({Frame::RESTORE, static_cast<int>(k), slots[k], 0});
                slots[k] = pos;
                ++pc;
                break;
            }
            case Inst::PROGRESS:
                pc = slots[slot_of(P, in.a)] != pos ? pc + 1 : in.b;
                break;
            case Inst::ASSERT:
                ok = check_assert(in.a, s, pos);
                ++pc;
                break;
            case Inst::LOOK: {
                std::vector<long> sub = slots;
                long end = 0;
                bool hit;
                if (in.b >= 0)
                    hit = pos >= in.b && exec(P, in.a, s, pos - in.b, pos, false, sub, end);
                else
                    hit = exec(P, in.a, s, pos, -1, false, sub, end);
                if (in.c) {
                    ok = !hit;
                } else if ((ok = hit)) {  // a positive lookaround keeps its captures
                    for (size_t k = 0; k < slots.size(); ++k) {
                        if (sub[k] != slots[k]) {
                            stack.push_back({Frame::RESTORE, static_cast<int>(k), slots[k], 0});
                            slots[k] = sub[k];
                        }
                    }
                }
                ++pc;
                break;
            }
            case Inst::BACKREF: {
                long a = slots[2 * in.a], b = slots[2 * in.a + 1];
                if (a < 0 || b < 0 || pos + (b - a) > n) {
                    ok = false;
                    break;
                }
                for (long k = 0; ok && k < b - a; ++k)
                    ok = in.b ? sre_lower(s[pos + k]) == sre_lower(s[a + k]) : s[pos + k] == s[a + k];
                if (ok) pos += b - a;
                ++pc;
                break;
            }
            case Inst::MATCH:
                if ((need_end >= 0 && pos != need_end) || (nonempty && pos == start)) {
                    ok = false;
                    break;
                }
                out_end = pos;
                return true;
        }
        if (ok) continue;
        // backtrack
        while (true) {
            if (stack.empty()) return false;
            Frame f = stack.back();
            stack.pop_back();
            if (f.kind == Frame::RESTORE) {
                slots[static_cast<size_t>(f.pc)] = f.pos;
                continue;
            }
            if (f.kind == Frame::BRANCH) {
                pc = f.pc;
                pos = f.pos;
                break;
            }
            if (f.kind == Frame::REP_GREEDY) {
                pos = f.pos - 1;
                if (pos > f.a) stack.push_back({Frame::REP_GREEDY, f.pc, pos, f.a});
                pc = f.pc;
                break;
            }
            const Inst& rep = prog[f.pc];  // REP_LAZY: one more character
            long maxc = rep.c < 0 ? LONG_MAX : rep.c;
            if (f.pos - f.a < maxc && f.pos < n && test(P.sets[rep.a], s[f.pos])) {
                pos = f.pos + 1;
                stack.push_back({Frame::REP_LAZY, f.pc, pos, f.a});
                pc = f.pc + 1;
                break;
            }
        }
    }
}

}  // namespace

ustr Regex::Match::operator[](int g) const {
    if (!has(g)) return {};
    return subject->substr(static_cast<size_t>(start(g)), static_cast<size_t>(end(g) - start(g)));
}

Regex::Regex(uview pattern, int flags) : prog_(std::make_unique<Program>()) { Compiler(pattern, flags, *prog_); }
Regex::~Regex() = default;
Regex::Regex(Regex&&) noexcept = default;
Regex& Regex::operator=(Regex&&) noexcept = default;

int Regex::groups() const { return prog_->ngroups; }

std::optional<Regex::Match> Regex::run_at(const ustr& s, size_t pos, bool full, bool must_advance) const {
    const Program& P = *prog_;
    std::vector<long> slots(2 * (P.ngroups + 1) + P.nregs, -1);
    long end = 0;
    if (!exec(P, 0, s, static_cast<long>(pos), full ? static_cast<long>(s.size()) : -1, must_advance, slots, end))
        return std::nullopt;
    Match m;
    m.subject = &s;
    slots.resize(2 * (P.ngroups + 1));
    slots[0] = static_cast<long>(pos);
    slots[1] = end;
    for (int g = 1; g <= P.ngroups; ++g)
        if (slots[2 * g] < 0 || slots[2 * g + 1] < 0) slots[2 * g] = slots[2 * g + 1] = -1;
    m.spans = std::move(slots);
    return m;
}

std::optional<Regex::Match> Regex::search(const ustr& s, size_t pos) const {
    const Program& P = *prog_;
    for (size_t p = pos; p <= s.size(); ++p) {
        if (P.filter) {
            if (p == s.size()) break;
            bool can = false;
            for (int k : P.first)
                if ((can = test(P.sets[k], s[p]))) break;
            if (!can) continue;
        }
        if (auto m = run_at(s, p, false, false)) return m;
    }
    return std::nullopt;
}

std::optional<Regex::Match> Regex::match(const ustr& s, size_t pos) const { return run_at(s, pos, false, false); }
std::optional<Regex::Match> Regex::fullmatch(const ustr& s) const { return run_at(s, 0, true, false); }

std::vector<Regex::Match> Regex::finditer(const ustr& s) const {
    std::vector<Match> out;
    size_t pos = 0;
    bool must_advance = false;
    while (pos <= s.size()) {
        std::optional<Match> m;
        if (must_advance) {  // sre: after an empty match, not another empty one at the same place
            m = run_at(s, pos, false, true);
            if (!m) m = search(s, pos + 1);
        } else {
            m = search(s, pos);
        }
        if (!m) break;
        pos = static_cast<size_t>(m->end());
        must_advance = m->end() == m->start();
        out.push_back(std::move(*m));
    }
    return out;
}

std::vector<ustr> Regex::findall(const ustr& s) const {
    std::vector<ustr> out;
    for (const Match& m : finditer(s)) out.push_back(m[groups() ? 1 : 0]);
    return out;
}

ustr Regex::sub(const std::function<ustr(const Match&)>& repl, const ustr& s, size_t* count) const {
    ustr out;
    size_t last = 0, n = 0;
    for (const Match& m : finditer(s)) {
        out.append(s, last, static_cast<size_t>(m.start()) - last);
        out.append(repl(m));
        last = static_cast<size_t>(m.end());
        ++n;
    }
    out.append(s, last, ustr::npos);
    if (count) *count = n;
    return out;
}

ustr Regex::sub(uview repl, const ustr& s, size_t* count) const {
    ustr r(repl);
    return sub([&r](const Match&) { return r; }, s, count);
}

ustr Regex::escape(uview s) {
    static const uview special = U"()[]{}?*+-|^$\\.&~# \t\n\r\v\f";
    ustr out;
    for (char32_t c : s) {
        if (special.find(c) != uview::npos) out.push_back(U'\\');
        out.push_back(c);
    }
    return out;
}

}  // namespace flm::d1::text
