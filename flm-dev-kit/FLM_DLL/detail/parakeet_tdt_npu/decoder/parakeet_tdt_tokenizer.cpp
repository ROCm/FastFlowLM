// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_tokenizer.cpp
/// \brief Detokenizer of Parakeet-TDT (see the header).
#include "parakeet_tdt_tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

namespace {

const std::string space_mark = "\xE2\x96\x81";   // "▁"

bool starts_with_mark(const std::string& p) { return p.compare(0, space_mark.size(), space_mark) == 0; }

/// a piece with every "▁" as a space, or dropped (the first piece of a text)
std::string piece_text(const std::string& p, bool first) {
    std::string s;
    for (size_t k = 0; k < p.size();) {
        if (p.compare(k, space_mark.size(), space_mark) == 0) {
            if (!first) s.push_back(' ');
            k += space_mark.size();
        } else {
            s.push_back(p[k++]);
        }
    }
    return s;
}

bool is_punctuation(const std::string& s) {
    static const char* marks[] = {"?", "'", "\xC2\xA1", "\xC2\xBF", "-", ":", ",", "%", "/", ".", "!"};
    for (const char* m : marks)
        if (s == m) return true;
    return false;
}

}  // namespace

parakeet_tdt_tokenizer::parakeet_tdt_tokenizer(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("parakeet_tdt_tokenizer: cannot open " + path);
    const nlohmann::json j = nlohmann::json::parse(in);
    const auto& vocab = j.at("model").at("vocab");
    int n = 0;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) n = std::max(n, it.value().get<int>() + 1);
    pieces_.assign(n, "");
    special_.assign(n, 0);
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const int i = it.value().get<int>();
        pieces_[i] = it.key();
        ids_[it.key()] = i;
    }
    for (const auto& a : j.at("added_tokens")) {
        const int i = a.at("id").get<int>();
        if (i >= (int)pieces_.size()) {
            pieces_.resize(i + 1);
            special_.resize(i + 1, 0);
        }
        pieces_[i] = a.at("content").get<std::string>();
        ids_[pieces_[i]] = i;
        special_[i] = a.value("special", false) ? 1 : 0;
    }
}

int parakeet_tdt_tokenizer::id(const std::string& piece) const {
    auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::string parakeet_tdt_tokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    bool first = true;
    for (int i : ids) {
        if (special(i)) continue;
        s += piece_text(pieces_[i], first);
        first = false;
    }
    return s;
}

std::vector<parakeet_tdt_tokenizer::word> parakeet_tdt_tokenizer::words(const std::vector<int>& ids, const std::vector<int>& t,
                                                                        const std::vector<int>& duration) const {
    std::vector<word> out;
    int prev_end = 0;
    bool any = false;
    for (size_t k = 0; k < ids.size(); k++) {
        const int i = ids[k];
        if (special(i)) continue;
        const std::string& p = pieces_[i];
        const std::string text = piece_text(p, true);
        int start = t[k], end = t[k] + duration[k];
        if (any && is_punctuation(text)) start = end = prev_end;
        if (!any || starts_with_mark(p)) out.push_back(word{text, start, end});
        else {
            out.back().text += text;
            out.back().end = end;
        }
        prev_end = end;
        any = true;
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const word& w) { return w.text.empty(); }), out.end());
    return out;
}
