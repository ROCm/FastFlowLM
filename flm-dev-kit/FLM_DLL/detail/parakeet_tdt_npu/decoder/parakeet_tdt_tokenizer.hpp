// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_tokenizer.hpp
/// \brief The detokenizer of Parakeet-TDT's tokenizer.json (SentencePiece BPE, Metaspace "▁"): ids -> text as
///        ParakeetProcessor.decode(ids, skip_special_tokens=True) for TDT (no grouping of repeated ids), and ids with their
///        frames and durations -> words with times. No encoding.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

class parakeet_tdt_tokenizer {
public:
    explicit parakeet_tdt_tokenizer(const std::string& tokenizer_json);
    /// id of a token, -1 when absent
    int id(const std::string& piece) const;
    bool special(int id) const { return id < 0 || id >= (int)pieces_.size() || special_[id]; }
    /// text of ids: special ids dropped, "▁" -> space, except in the first piece kept (the Metaspace decoder)
    std::string decode(const std::vector<int>& ids) const;

    /// a word with its times in encoder frames
    struct word {
        std::string text;
        int start = 0, end = 0;   ///< [start, end) frames
    };
    /// words of emitted tokens: a word starts at a piece with "▁" (or at the first piece); a token spans [t, t + duration);
    /// a punctuation piece takes the end of the token before it as its start and end (the processor's TDT rule), so it
    /// does not move the word's end; word start = its first token's start, end = its last token's end
    std::vector<word> words(const std::vector<int>& ids, const std::vector<int>& t, const std::vector<int>& duration) const;

private:
    std::vector<std::string> pieces_;
    std::vector<char> special_;
    std::unordered_map<std::string, int> ids_;
};
