// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1o_contract.hpp
/// \brief The d1-omni System One contract: a request's questions, the token sequence each one is read as, and the
///        answers read off the model's option scores, as the upstream d1-omni-600M package (prompt.py and the request
///        path of modeling_d1.py) computes them.
/// \author FastFlowLM Team
/// \date 2026-12-12
/// \note One question is one sequence:
///           <bos> <state> state <q> instructions (<opt> <mask> option </opt>)* <decide>
///       after the request's media rows (images or one audio clip), if any. The model scores the hidden row at every
///       <mask> and the host softmaxes over the question's options; nothing is decoded.
///       Token ids and marker positions are exact (the tests replay the package's own outputs); probabilities match
///       to floating-point rounding. A ValueError of the package is a RequestError (HTTP 422 {"detail": message}).
///       The server is stricter than the package where the package would quietly answer something else: unknown
///       request or question fields, d1:2b-only fields and spoken (media) instructions are refused.
#pragma once

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "decision/d1_contract.hpp"   // RequestError, EncodeFn, Media, py_str
#include "decision/py_json.hpp"

namespace flm::d1o {

using d1::EncodeFn;
using d1::Media;
using d1::RequestError;
using d3::PyValue;

/// prompt.Question: `type`, `instructions` (as str()), `criteria` (null when absent).
struct Question {
    enum class Type { Choice, Score, Noul };
    Type type = Type::Noul;
    std::string type_name;   ///< choice | score | noul
    std::string instructions;
    PyValue criteria;

    /// 2 for a noul, else the number of criteria.
    int options() const;
};

/// What the request's prefix rows are, which picks the text budget, the noul wording and the calibration.
enum class Prefix { None, Images, Audio };

/// config.json's lengths and temperatures, and the delimiter token ids.
struct Config {
    int max_length = 16384;          ///< every position: media rows + text
    int image_text_length = 896;     ///< text budget after images
    int audio_text_length = 15360;   ///< text budget after an audio clip
    std::map<std::string, double> temperatures;   ///< "choice:3-5" buckets and per-type fallbacks
    int bos = -1, state = -1, q = -1, opt = -1, opt_end = -1, decide = -1, mask = -1;

    /// From config.json, tokenizer_config.json (its bos_token) and tokenizer.json's `added_tokens` (the delimiters
    /// and <bos> are added tokens).
    static Config load(const PyValue& config, const PyValue& tokenizer_config, const PyValue& added_tokens);
};

struct Request {
    PyValue state;   ///< null when absent
    std::vector<std::pair<std::string, Question>> questions;
    std::vector<Media> media;   ///< images, or one audio clip
    Prefix prefix = Prefix::None;
};

/// One question's token ids and the position of each option's <mask> (within the text, after any media rows).
struct Sequence {
    std::vector<int> ids;
    std::vector<int> markers;
};

struct Plan {
    int prefix_rows = 0;   ///< media rows in front of every sequence
    std::vector<Sequence> seqs;   ///< one per question, in request order
    long long usage = 0;          ///< input tokens: (prefix rows + ids) summed over the questions
};

/// Option scores per question, at least `options()` of them (the rest is ignored).
using Logits = std::vector<std::vector<double>>;

/// prompt.escape: `<|name|>` -> `<¦name¦>`, so caller text cannot emit a delimiter or marker token.
std::string escape(const std::string& text);
/// prompt.serialize: a string as is, anything else json.dumps(ensure_ascii=False) (Infinity for an overflowed number).
std::string serialize(const PyValue& state);
/// prompt._criterion: a string as is, anything else as json.dumps writes it.
std::string criterion(const PyValue& value);
/// prompt.render_options: the option texts in the model's order (a noul is [false, true]). `yes_no` is the
/// YES_NO noul default of image and audio requests; `audio` the spoken-option wording.
std::vector<std::string> render_options(const Question& q, bool yes_no, bool audio);
/// prompt.temperature_key: "choice:3-5" and the like.
std::string temperature_key(const Question& q);

class Contract {
public:
    Contract(Config config, EncodeFn encode);

    const Config& config() const { return config_; }

    /// The request body: state, questions, media, model.
    Request parse(const PyValue& body) const;

    /// Every question's sequence after `prefix_rows` media rows (0 without media).
    Plan plan(const Request& request, int prefix_rows) const;

    /// prompt.encode: one question over one state within `max_len` text positions.
    Sequence encode(const PyValue& state, const Question& q, int max_len, bool yes_no, bool audio) const;

    /// The tail of modeling_d1._forward: the first options() scores, over the bucket's temperature for a text
    /// request, softmaxed; a noul's reversed so P(yes) comes first.
    std::vector<double> probabilities(const Question& q, const std::vector<double>& scores, bool calibrate) const;

    /// The reply: {"answers": {name: prompt.answer(...)}, "usage": {"input_tokens": n, "output_tokens": 0}}.
    PyValue answers(const Request& request, const Plan& plan, const Logits& logits) const;

private:
    Question ask(const PyValue& q) const;
    std::vector<int> enc(const std::string& text) const;   ///< tok(escape(text), add_special_tokens=False)

    Config config_;
    EncodeFn encode_;
};

}  // namespace flm::d1o
