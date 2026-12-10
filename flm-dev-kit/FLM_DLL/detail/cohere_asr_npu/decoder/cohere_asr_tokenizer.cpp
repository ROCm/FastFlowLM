// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_tokenizer.cpp
/// \brief Prompt and detokenizer of Cohere Transcribe (see the header).
#include "cohere_asr_tokenizer.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

cohere_asr_tokenizer::cohere_asr_tokenizer(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cohere_asr_tokenizer: cannot open " + path);
    nlohmann::json j;
    in >> j;
    const auto& vocab = j.at("model").at("vocab");
    int n = 0;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) n = std::max(n, it.value().get<int>() + 1);
    pieces_.assign(n, "");
    special_.assign(n, 0);
    byte_.assign(n, -1);
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const int i = it.value().get<int>();
        pieces_[i] = it.key();
        ids_[it.key()] = i;
        unsigned b;
        if (it.key().size() == 6 && std::sscanf(it.key().c_str(), "<0x%2X>", &b) == 1) byte_[i] = (int)b;
    }
    for (const auto& a : j.at("added_tokens")) {
        const int i = a.at("id").get<int>();
        if (i >= n) {
            pieces_.resize(i + 1);
            special_.resize(i + 1, 0);
            byte_.resize(i + 1, -1);
        }
        pieces_[i] = a.at("content").get<std::string>();
        ids_[pieces_[i]] = i;
        special_[i] = a.value("special", false) ? 1 : 0;
    }
    eos_ = id("<|endoftext|>");
    if (eos_ < 0) throw std::runtime_error("cohere_asr_tokenizer: no <|endoftext|>");
}

int cohere_asr_tokenizer::id(const std::string& piece) const {
    auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<int> cohere_asr_tokenizer::prompt(const std::string& language, bool punctuation, bool verbatim) const {
    const char* names[] = {"\xE2\x96\x81", "<|startofcontext|>", "<|startoftranscript|>", punctuation ? "<|pnc|>" : "<|nopnc|>",
                           verbatim ? "<|verbatim|>" : "<|clean|>"};
    std::vector<int> r;
    for (const char* s : names) {
        const int i = id(s);
        if (i < 0) throw std::runtime_error(std::string("cohere_asr_tokenizer: no token ") + s);
        r.push_back(i);
    }
    const int l = id(language.empty() ? std::string("<|unklang|>") : "<|" + language + "|>");
    if (l < 0) throw std::runtime_error("cohere_asr_tokenizer: unknown language " + language);
    r.push_back(l);
    return r;
}

std::string cohere_asr_tokenizer::decode(const std::vector<int>& ids) const {
    static const std::string space_mark = "\xE2\x96\x81";
    std::string s;
    for (int i : ids) {
        if (i < 0 || i >= (int)pieces_.size() || special_[i]) continue;
        if (byte_[i] >= 0) {
            s.push_back((char)byte_[i]);
            continue;
        }
        const std::string& p = pieces_[i];
        for (size_t k = 0; k < p.size();) {
            if (p.compare(k, space_mark.size(), space_mark) == 0) {
                s.push_back(' ');
                k += space_mark.size();
            } else {
                s.push_back(p[k++]);
            }
        }
    }
    const auto ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

std::vector<std::string> cohere_asr_tokenizer::token_texts(const std::vector<int>& ids) const {
    std::vector<std::string> r;
    std::vector<int> bytes;
    auto flush = [&]() {
        if (bytes.empty()) return;
        std::string t = decode(bytes);
        if (!t.empty()) r.push_back(std::move(t));
        bytes.clear();
    };
    for (int i : ids) {
        if (i < 0 || i >= (int)pieces_.size() || special_[i]) continue;
        if (byte_[i] >= 0) {
            bytes.push_back(i);
            continue;
        }
        flush();
        std::string t = decode({i});
        if (!t.empty()) r.push_back(std::move(t));
    }
    flush();
    return r;
}
