/// \file tokenizer.hpp
/// \brief tokenizer class
/// \author FastFlowLM Team
/// \date 2025-08-05
/// \version 0.9.10
/// \note This class is used to tokenize the text.
#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>
#include "nlohmann/json.hpp"
#include "tokenizers_cpp.h"
#include "typedef.hpp"

/// \brief Token struct
/// \param text the text
/// \param token_id the token id
typedef struct {
    std::string text;
    int token_id;
} Token;

/// \brief Role type
/// \param USER the user
/// \param ASSISTANT the assistant
/// \param SYSTEM the system
typedef enum{
    USER,
    ASSISTANT,
    SYSTEM,
    PLAIN_TEXT
} role_type;


/// \brief TokenPair struct
/// \param text the text
/// \param token_id the token id
typedef std::pair<std::string, std::string> TokenPair;

/// \brief Tokenizer class
class Tokenizer {
public:
    /// \brief Constructor
    /// \param model_path the model path
    Tokenizer(const std::string& model_path);

    /// Construct from tokenizer.json bytes supplied by a verified package owner.
    struct FromJson {};
    Tokenizer(FromJson, const std::string& data);

    /// \brief Destructor
    ~Tokenizer();

    /// \brief Encode the text
    /// \param text the text
    /// \param role the role, USER, ASSISTANT, SYSTEM, PLAIN_TEXT
    /// \return the encoded tokens
    std::vector<int> encode(const std::string& text);

    /// \brief Decode the tokens
    /// \param tokens the tokens
    /// \return the decoded text
    std::string decode(const std::vector<int>& tokens);
    size_t vocab_size() const { return tokenizer->GetVocabSize(); }

    /// \brief Run time decoder
    /// \param answer_token the answer token
    /// \return the decoded text
    std::string run_time_decoder(int answer_token);
    bool is_doubled_encoded;

    /// \brief Number of UTF-8 bytes of the text one token stands for (byte-level BPE vocabularies).
    /// \note  The tokenizers C API has no offsets mapping; with these lengths a token's end offset in
    ///        the (NFC-normalized) text is the running sum, which is all prefix_bidir state splitting needs.
    ///        Added tokens (<|im_start|>, <think>, ...) count their literal text. Throws for vocabularies
    ///        that are not byte-level, and for ids outside the vocabulary.
    size_t token_byte_length(int id);

    /// \brief The id of a token text (vocabulary or added token), or -1 if the tokenizer has no such token.
    /// \note  Inline so the test binaries that stub the other methods still link.
    int token_to_id(const std::string& token) { return tokenizer ? tokenizer->TokenToId(token) : -1; }

private:
    std::once_flag byte_len_once_;
    std::vector<uint8_t> byte_len_;           //!< per id, built on first use
    std::unordered_map<int, size_t> added_len_; //!< tokenizer.json "added_tokens": id -> bytes of the literal content
    std::unique_ptr<tokenizers::Tokenizer> tokenizer;
    std::unordered_map<uint32_t, uint8_t> inv_map;

    /// \brief Convert the cp1252 to utf8
    /// \param input the input string
    /// \return the utf8 string
    std::string cpt_to_utf8(const std::string& input);

    /// \brief Make the inverse byte map
    /// \return the inverse byte map
    std::unordered_map<uint32_t, uint8_t> make_inverse_byte_map();
};
