// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file d1_contract.hpp
/// \brief The d1 System One contract: a request's questions, the prompts the model reads, and the typed answers
///        read off its answer slots, as the upstream d1 package (prompt.py, api.py, runner.py, attention.py,
///        pointer.py, json_spans.py, grid.py, box.py, calibration.py, media.py) computes them.
/// \author FastFlowLM Team
/// \date 2026-12-10
/// \note A decision is one forward pass: nothing is decoded. The host builds every sequence here (state, then up to
///       `set_size` questions packed after it under `set` attention), the engine returns hidden rows at the answer
///       slots (and at the state positions for a read), and the host scores them: option codes over a few vocabulary
///       rows of the tied embedding, reads by a parameter-free pointer over the state positions.
///       Prompt text, token ids, slot positions and the pointer's state map are exact (the tests replay the
///       package's own outputs); probabilities match to floating-point rounding.
///       A ValueError of the package is a RequestError here (HTTP 422 {"detail": message}) with its message.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "decision/d1_text.hpp"
#include "decision/py_json.hpp"

namespace flm::d1 {

using d3::PyValue;
using text::ustr;
using text::uview;

/// A request the package refuses (ValueError): 422 with `what()` as its detail.
struct RequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// A failure the package raises as another exception (RuntimeError, TypeError): 500.
struct ContractError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using EncodeFn = std::function<std::vector<int>(const std::string&)>;  ///< tokenizer.encode(text, add_special_tokens=False)
using BytesFn = std::function<std::string(int)>;                       ///< a token's bytes (an added token's content)

// ---------------------------------------------------------------------------------------------------------------
// Python value text
// ---------------------------------------------------------------------------------------------------------------

/// repr(v) of the object json.loads builds, with str.isprintable's own table.
std::string py_repr(const PyValue& v);
/// str(v): a string as itself, anything else as repr.
std::string py_str(const PyValue& v);
/// json.dumps(v, ensure_ascii=False, indent=2) (allow_nan: an overflowed float is `Infinity`).
std::string dumps_indent(const PyValue& v);
/// format(x, "g")
std::string format_g(double x);
/// math.fsum
double fsum(const std::vector<double>& xs);

// ---------------------------------------------------------------------------------------------------------------
// Calibration and grids
// ---------------------------------------------------------------------------------------------------------------

/// calibration.json: per-bucket temperatures of the option answers and the typed answers' tables.
struct Calibration {
    double default_temperature = 1.0;
    std::map<std::string, double> temperatures;
    std::map<std::string, std::vector<std::array<double, 2>>> tables;

    static Calibration parse(const PyValue& json);
    double temperature(const std::string& bucket) const;
    double through(const std::string& name, double value) const;
    double level(const std::string& name, double share) const;
};

/// grid.Grid: `size` equally spaced values from `low` to `high`.
struct Grid {
    double low = 0, high = 1;
    int size = 128;

    Grid() = default;
    Grid(double low, double high, int size);
    double step() const { return (high - low) / (size - 1); }
    std::vector<double> values() const;
    struct Read {
        double p10, median, p90;
        int at[3];  ///< each one's index: values() ends on `high` itself, which Python keeps an int when given one
    };
    Read read(const std::vector<double>& probabilities, const std::function<double(double)>& level = nullptr) const;
};

// ---------------------------------------------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------------------------------------------

/// One picture, audio clip or video (media.as_media): its `path`, its value under its type, or (FLM) base64 `data`.
struct Media {
    std::string type;    ///< image | audio | video
    std::string source;  ///< the key the value came from: path, <type> or data
    PyValue value;
    PyValue sampling_rate, fps;
};

/// media.as_media: one item of a request's `media` list (RequestError when it is not one).
Media as_media(const PyValue& item);
/// The request's `media` list (empty when absent or falsy); RequestError for anything but a list.
std::vector<Media> media_list(const PyValue* items);

struct Question {
    enum class Kind { Choice, Noul, Score, Read, Estimate, Box, Boxes };
    Kind kind = Kind::Choice;
    std::string type;  ///< the API type: choice, noul, score, text, number, date, box, boxes
    PyValue instructions;
    std::optional<Media> spoken;
    std::vector<std::pair<std::string, PyValue>> criteria;  ///< Choice: name -> description
    std::vector<std::string> levels;                       ///< Score
    PyValue noul_criteria;                                 ///< Noul: an object or null
    bool multiple = false;
    PyValue unit;  ///< Read, Estimate: as given (null when absent)
    PyValue low, high, step;
    Grid grid;      ///< Estimate
    int max = -1;   ///< Boxes: -1 without `max`
    int blocks() const;
    bool typed() const;
};

struct Request {
    PyValue state;  ///< null: no state, the media alone
    std::vector<std::pair<std::string, Question>> questions;
    std::vector<Media> media;
    std::string score_readout = "median";
    std::optional<double> abstain_below;
    std::optional<long long> set_size;
};

// ---------------------------------------------------------------------------------------------------------------
// The checkpoint's record
// ---------------------------------------------------------------------------------------------------------------

struct Config {
    int codes = 1;              ///< d1_codes
    bool numbers = false;       ///< d1_numbers
    int prompt = 1;             ///< d1_prompt
    int set_size = 4;           ///< d1_set_size
    std::string box_edges = "median";
    std::string bos;            ///< the tokenizer's bos_token
    std::string lead;           ///< what follows the assistant header (lfm3: "<think></think>")
    std::vector<ustr> specials; ///< prompt._specials: special token strings, longest first
    Calibration calibration;
    /// `tree` attention (d1-3B, the LFM2 backbone): the prefix is a causal trunk read once, each question a causal
    /// branch over it (runner._request); the prompt is the raw text (no plain()), questions are choice, noul and
    /// score, and a score reads as its mean. `set_size` is then the most branches one sequence holds.
    bool tree = false;
    int max_tokens = 0;         ///< tree: the most tokens one sequence holds (the engine's; 0: no limit)

    /// From config.json, tokenizer_config.json, tokenizer.json's `added_tokens` and calibration.json. `set` and
    /// `tree` attention are served.
    static Config load(const PyValue& config, const PyValue& tokenizer_config, const PyValue& added_tokens,
                       const PyValue& calibration);
};

// ---------------------------------------------------------------------------------------------------------------
// Sequences and slots
// ---------------------------------------------------------------------------------------------------------------

/// pointer.StatePositions: each token's span of the rendered state, or none.
struct StatePositions {
    ustr text;
    std::vector<std::optional<std::pair<long, long>>> offsets;
    std::vector<std::tuple<long, long, ustr>> paths;

    std::vector<bool> pointer_mask() const;
    struct Span {
        bool found = false;
        ustr text;
        long start = 0, end = 0;
        bool has_path = false;
        ustr path;
    };
    Span read(long first, long last, int max_tokens) const;
};

/// A request item's place: the request's media[index] (question -1), or question `question`'s spoken clip.
struct MediaRef {
    int question = -1;
    size_t index = 0;
};

/// The processor's expanded markup of one item, as text that encodes back to its ids.
using MarkupFn = std::function<std::string(const MediaRef&, const Media&)>;

struct Sequence {
    size_t first = 0;               ///< its first question
    std::vector<int> ids;
    int state_len = 0;              ///< tokens read both ways as the state
    std::vector<int> question;      ///< each token's question, 1.., -1 on the state
    std::vector<std::vector<int>> ends;  ///< each question's answer positions
    std::vector<MediaRef> media;    ///< in the order their markup sits in `ids`
    std::shared_ptr<StatePositions> positions;  ///< when a question of the sequence reads the state
    std::string text;               ///< the prefix and the first question's suffix
};

/// A readout over vocabulary tokens: each option's group (max-pooled), its tokens in first-seen order.
struct Table {
    std::vector<int> tokens;
    std::vector<std::vector<int>> groups;  ///< indices into tokens
};

struct Slot {
    enum class Kind { Codes, Start, End };
    Kind kind = Kind::Codes;
    size_t seq = 0;
    int pos = 0;
    size_t question = 0;
    std::shared_ptr<const Table> table;  ///< Codes
    double temperature = 1.0;            ///< Codes: the option answers' calibration temperature, 1 when typed
    size_t width = 0;                    ///< Start / End: the pointer mask's length
    int cap = 0;                         ///< Start / End: the longest span
};

struct Plan {
    std::vector<Sequence> seqs;
    std::vector<Slot> slots;  ///< per question, in slot order; a read's start then end
    long long usage = 0;
};

/// Scores at each slot: Codes, one logit per table token (any shift); Start / End, q.k / sqrt(D) per state
/// position below `width` (masked ones are ignored).
using Logits = std::vector<std::vector<double>>;

class Contract {
public:
    Contract(Config config, EncodeFn encode, BytesFn token_bytes);

    const Config& config() const { return config_; }

    /// The request body {"state", "questions", "media", "score_readout", "abstain_below", "set_size"}.
    Request parse(const PyValue& body) const;
    /// Every sequence and slot; `markup` expands each media item.
    Plan plan(const Request& request, const MarkupFn& markup) const;
    /// {"answers": {...}, "usage": {"input_tokens": n, "output_tokens": 0}}
    PyValue answers(const Request& request, const Plan& plan, const Logits& logits) const;

    // ---- pieces (tests)
    ustr plain(const ustr& text) const;
    std::pair<ustr, std::vector<long>> plain_offsets(const ustr& text) const;
    /// ids and each token's character span (tokenizer(..., return_offsets_mapping=True), untrimmed)
    std::pair<std::vector<int>, std::vector<std::pair<long, long>>> encode_offsets(const ustr& text) const;
    std::vector<int> encode(const ustr& text) const;
    std::vector<std::pair<std::string, int>> aliases(const std::vector<std::string>& labels) const;
    std::string state_block(const PyValue& state) const;
    std::string prefix_text(const PyValue& state, const std::string& media) const;
    std::string question_block(const Question& q) const;
    /// The suffix (a spoken clip at U+E000) and each slot's offset from its last token.
    std::pair<std::string, std::vector<int>> suffix_layout(const Question& q) const;
    StatePositions state_positions(const PyValue& state, const ustr& prefix, const ustr& full,
                                   const std::vector<std::pair<long, long>>& offsets) const;

    struct SlotReadout {
        enum class Kind { Noul, Score, Choice, Number, Start, End } kind;
        size_t options = 0;                  ///< Score / Choice: the readout's option count
        Grid grid;                           ///< Number
        int scale = 1;                       ///< Number
        std::vector<std::string> labels;     ///< Choice: the option names
    };
    std::vector<SlotReadout> question_slots(const Question& q) const;
    std::shared_ptr<const Table> table(const SlotReadout& s) const;

private:
    Config config_;
    EncodeFn encode_;
    BytesFn bytes_;

    mutable std::mutex mu_;
    mutable std::unordered_map<std::string, std::optional<int>> single_;  // text -> its one token, if one
    mutable std::map<std::vector<std::string>, std::vector<std::pair<std::string, int>>> aliases_;
    mutable std::map<std::string, std::shared_ptr<const Table>> tables_;
    mutable std::map<std::tuple<double, double, int, int>, std::optional<std::vector<std::vector<int>>>> numbers_;

    std::optional<int> single(const std::string& text) const;
    std::vector<int> ids(const std::vector<std::string>& texts) const;
    const std::optional<std::vector<std::vector<int>>>& number_ids(const Grid& grid, int scale) const;
    std::pair<Grid, int> edge_grid() const;
    std::string edge_legend() const;
    std::string decode_one(int id) const;
    std::pair<std::string, std::vector<int>> marked_suffix(const std::string& body, const std::vector<std::string>& names,
                                                           const std::string& after) const;
    Question ask(const PyValue& q) const;
    PyValue answer(const Request& r, const Question& q, const std::vector<std::vector<double>>& probs,
                   const StatePositions::Span* span, double found) const;
};

}  // namespace flm::d1
