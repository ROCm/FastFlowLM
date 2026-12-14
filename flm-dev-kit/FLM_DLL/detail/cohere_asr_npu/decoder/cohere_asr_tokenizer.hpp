// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_tokenizer.hpp
/// \brief The parts of Cohere Transcribe's tokenizer (tokenizer.json, a SentencePiece-style BPE with byte fallback) that
///        transcription needs: the decoder prompt and the decoding of generated ids to text. No encoding.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

class cohere_asr_tokenizer {
public:
    explicit cohere_asr_tokenizer(const std::string& tokenizer_json);
    /// id of a token, -1 when absent
    int id(const std::string& piece) const;
    /// the processor's decoder prompt: "▁<|startofcontext|><|startoftranscript|><|pnc|>|<|nopnc|><|verbatim|>|<|clean|><|lang|>",
    /// <|unklang|> for an empty language (the model then detects it); throws on a language without a token
    std::vector<int> prompt(const std::string& language, bool punctuation = true, bool verbatim = true) const;
    /// text of ids as processor.decode(ids, skip_special_tokens=True): special tokens dropped, ▁ -> space, <0xHH> -> byte,
    /// surrounding whitespace stripped
    std::string decode(const std::vector<int>& ids) const;
    /// the text of each non-special token of ids (a run of <0xHH> byte tokens as one), as the processor's words of Chinese and
    /// Japanese (tokenizer.tokenize, then convert_tokens_to_string per token); empty ones dropped
    std::vector<std::string> token_texts(const std::vector<int>& ids) const;
    int eos() const { return eos_; }

private:
    std::vector<std::string> pieces_;
    std::vector<char> special_;
    std::vector<int> byte_;   // byte value of a <0xHH> token, else -1
    std::unordered_map<std::string, int> ids_;
    int eos_ = 3;
};
