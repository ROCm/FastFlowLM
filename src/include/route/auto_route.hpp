/// \file auto_route.hpp
/// \brief Pure automatic model routing for WP-41: deterministic signal extraction,
///        bounded two-question d3 payload/reply helpers, Q2 virtual capability
///        aggregation, and the pure candidate filter + rule table.
/// \note  Free of engine, HTTP, Boost, and file I/O dependencies so host T1 tests
///        cover every rule on any plain CPU runner.
#pragma once

#include <nlohmann/json.hpp>

#include "whisper/whisper_family.hpp"
#include "chat/tool_images.hpp"
#include <algorithm>
#include <cctype>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace flm::route {

using ojson = nlohmann::ordered_json;

// -----------------------------------------------------------------------------
// Two-question d3 routing prompts (kept in one header for future calibration)

inline constexpr const char* kDifficultyInstructions =
    "How hard is this request for a language model to answer well?";
inline constexpr const char* kDifficultyEasy =
    "A short factual answer, small talk, a simple rewrite, classification or extraction";
inline constexpr const char* kDifficultyMedium =
    "A few steps of reasoning, a short function or a structured summary";
inline constexpr const char* kDifficultyHard =
    "Multi-step reasoning, long or subtle code, mathematics, or careful analysis of a long input";
inline constexpr const char* kBackgroundInstructions =
    "Is this an automated background job (batch classification, tagging, "
    "extraction, summarising, monitoring) rather than a person chatting and waiting for the reply?";

// -----------------------------------------------------------------------------
// Data types

struct RequestSignals {
    flm::chat::ToolImageLayout tool_images = flm::chat::ToolImageLayout::none;
    bool has_image = false;
    bool has_raw_image = false;
    bool has_audio = false;
    bool has_tools = false;  ///< effective tools (false when tools empty or tool_choice == "none")
    bool has_forced_tool_choice = false;  ///< validated tool_choice is REQUIRED or FUNCTION
    bool has_tool_history = false;        ///< role=="tool"/"function" or non-empty tool_calls in messages
    bool has_history = false;             ///< multi-turn history (assistant/tool turns, continuation, or >1 user msg)
    bool requires_multi_turn = false;  ///< assistant history or an assistant continuation
    bool needs_continue_final = false;  ///< continue_final_message == true
    bool needs_logprobs = false;  ///< logprobs == true or non-null top_logprobs
    bool needs_manual_thinking_budget = false;  ///< Anthropic thinking.budget_tokens requested
    bool stream = false;
    bool has_system = false;
    long long estimated_prompt_tokens = 0;
    long long estimated_prompt_tokens_min = 0;  ///< optimistic byte/4 floor when non-ASCII text inflates the cold estimate
    bool prompt_tokens_exact = false;
    std::optional<long long> requested_output_tokens;
};

enum class CapabilityTier : int {
    Tier0 = 0,     ///< productivity (reviewed)
    Tier1 = 1,     ///< agent-capable (reviewed)
    Tier2 = 2,     ///< general assistant (reviewed)
    Tier3 = 3,     ///< fast (reviewed)
    Unranked = 4,  ///< eligible unreviewed / custom / non-scoped backend
    Excluded = 5,  ///< dedicated or single-turn (excluded from conversational Auto)
};

inline const char* capability_tier_to_string(CapabilityTier t) {
    switch (t) {
        case CapabilityTier::Tier0: return "tier0";
        case CapabilityTier::Tier1: return "tier1";
        case CapabilityTier::Tier2: return "tier2";
        case CapabilityTier::Tier3: return "tier3";
        case CapabilityTier::Unranked: return "unranked";
        case CapabilityTier::Excluded: return "excluded";
    }
    return "unranked";
}

enum class RequestClass {
    Agent,            ///< forced tool choice or supplied tool-call/result history
    Demanding,        ///< valid d3 hard (non-Agent)
    ReliableDefault,  ///< default for ambiguous/interactive/optional-tools/no-d3
    Fast,             ///< text-only, tool-free, history-free, valid d3 easy AND background
};

inline const char* request_class_to_string(RequestClass c) {
    switch (c) {
        case RequestClass::Agent: return "agent";
        case RequestClass::Demanding: return "demanding";
        case RequestClass::ReliableDefault: return "reliable";
        case RequestClass::Fast: return "fast";
    }
    return "reliable";
}

enum class ContextCheckSource { Estimated, Exact, Unknown };

inline const char* context_check_source_to_string(ContextCheckSource s) {
    switch (s) {
        case ContextCheckSource::Estimated: return "estimated";
        case ContextCheckSource::Exact: return "exact";
        case ContextCheckSource::Unknown: return "unknown";
    }
    return "unknown";
}

struct ContextCapacityInput {
    long long rendered_tokens = 0;
    long long trim_tokens = 0;
    long long engine_lead = 0;
    long long max_length = 0;
    long long decode_cap = 0;
    bool cap_uses_rendered_tokens = false;
    bool first_token_from_prefill = false;  ///< true on _shared_generate NPU path (continue_final/qwen4)
};

/// \brief Exact output tokens offered by a backend before hitting its context cap or truncation guard.
inline long long offered_output_tokens(const ContextCapacityInput& in) {
    if (in.max_length <= 0 || in.rendered_tokens < 0) return 0;
    const long long cap = (in.decode_cap > 0 && in.decode_cap < in.max_length) ? in.decode_cap : in.max_length;
    const long long prefill = in.rendered_tokens > in.trim_tokens ? (in.rendered_tokens - in.trim_tokens) : 0;
    if (prefill >= in.max_length) return 0;
    if (in.engine_lead > 0 && prefill + in.engine_lead >= in.max_length) return 0;
    if (in.cap_uses_rendered_tokens) {
        return in.rendered_tokens < cap ? (cap - in.rendered_tokens) : 0;
    }
    const long long effective_used = prefill + in.engine_lead;
    if (effective_used >= cap) return 0;
    return (cap - effective_used) + (in.first_token_from_prefill ? 1 : 0);
}

struct OutputBudget {
    long long effective_limit = 0;  ///< 0 when unavailable (prompt leaves no room)
    bool capped = false;            ///< true when requested exceeded available or backend cap
};

/// \brief Resolve effective output cap when prompt fits (available_output > 0).
/// \note Upper bounds (requested max_tokens and backend max_output_tokens) clamp instead of rejecting;
///       callers return HTTP 400 only when effective_limit == 0.
inline OutputBudget resolve_output_budget(long long available_output,
                                          long long backend_max_output_tokens,
                                          std::optional<long long> requested) {
    if (available_output <= 0) return {};
    long long cap = available_output;
    if (backend_max_output_tokens > 0 && backend_max_output_tokens < cap) {
        cap = backend_max_output_tokens;
    }
    if (requested.has_value() && *requested > 0) {
        return {*requested <= cap ? *requested : cap, *requested > cap};
    }
    return {cap, false};
}

struct CandidateContextFit {
    ContextCheckSource source = ContextCheckSource::Estimated;
    std::optional<long long> prompt_tokens;
    std::optional<long long> max_output_tokens;
    std::string rejection_deficit;  ///< non-empty for candidate-specific non-context rejections (e.g. "prompt_incompatible")
};

enum class Difficulty { Easy, Medium, Hard };

inline const char* difficulty_to_string(Difficulty d) {
    switch (d) {
        case Difficulty::Easy: return "easy";
        case Difficulty::Medium: return "medium";
        case Difficulty::Hard: return "hard";
    }
    return "easy";
}

struct DecisionAnswer {
    Difficulty difficulty = Difficulty::Easy;
    double difficulty_confidence = 0.0;
    bool background = false;
    double background_score = 0.0;
};

struct Candidate {
    flm::chat::ToolImageLayout tool_images = flm::chat::ToolImageLayout::none;
    std::string tag;                 ///< canonical "family:size"
    std::string backend;             ///< resolved effective backend id
    std::string provider;            ///< resolved effective provider id
    std::string device;              ///< "npu", "gpu", or ""
    std::string parameter_size_raw;
    std::optional<double> parameter_size_b;
    bool completion = false;
    bool tools = false;
    bool vision = false;
    bool supports_raw_image = false;
    bool audio = false;
    bool thinking = false;
    bool single_turn = false;        ///< catalog label includes "single-turn"
    bool supports_continue_final = true;  ///< false for built-in gpt-oss and single-turn models
    bool supports_logprobs = true;        ///< from warm renderer when resident, else true
    bool supports_manual_thinking_budget = false;  ///< true only for Qwen3 native NPU (flm)
    long long context_length = 0;
    long long max_output_tokens = 0; ///< 0 = bounded by context_length - prompt
    bool installed = false;          ///< locally Ready on disk
    bool warm = false;               ///< resident on its device with matching backend/provider
    bool is_default = false;         ///< most recently used resident (last_chat)
    std::string residency_block_reason;   ///< non-empty when loading is disallowed (e.g. "hot_context", "context_limit")
    std::string residency_block_detail;   ///< human-readable explanation of the residency/load refusal
    std::optional<CandidateContextFit> context_fit;
};

struct DeviceState {
    bool npu_busy = false;
    bool gpu_busy = false;
    bool exclusive_busy = false;
    std::string warm_npu_tag;
    std::string warm_gpu_tag;
    std::string default_tag;
};

struct RouteSettings {
    long long rules_only_hard_prompt_tokens = 512;
    double background_threshold = 0.5;
    int max_d3_state_tokens = 512;
    int decision_budget_ms = 2000;
};

struct CandidateEvaluation {
    std::string tag;
    std::string device;
    std::string backend;
    std::string parameter_size;
    long long context_length = 0;
    bool warm = false;
    bool eligible = false;
    std::string rejected_reason;
    ContextCheckSource context_source = ContextCheckSource::Estimated;
    std::optional<long long> prompt_tokens;
    std::optional<long long> max_output_tokens;
};

struct RouteResult {
    bool ok = false;
    std::string model;
    std::string rule;
    std::vector<std::string> reasons;
    std::vector<std::string> warnings;
    std::vector<CandidateEvaluation> evaluations;
    std::string error_message;
    int error_status = 404;  ///< 400 when >=1 usable chat model exists but cannot satisfy hard requirements; 404 when 0 usable models exist
    bool thinking_budget_degraded = false;  ///< true when manual thinking.budget_tokens fell back to budget=0
};

struct AutoCapabilities {
    bool completion = false;
    bool tools = false;
    bool vision = false;
    bool audio = false;
    bool thinking = false;
    long long context_length = 0;
};

// -----------------------------------------------------------------------------
// Inline CLI helper (usable from vm_args.hpp without linking auto_route.cpp)

/// \brief Parse and syntactically validate `--auto-models tag,tag`.
/// Rejects empty list, empty comma-separated elements, and the recursive alias "auto".
inline bool parse_auto_models_list(std::string_view raw, std::vector<std::string>& out, std::string& error) {
    out.clear();
    error.clear();
    auto trim_sv = [](std::string_view s) {
        size_t b = 0, e = s.size();
        while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        return s.substr(b, e - b);
    };
    if (trim_sv(raw).empty()) {
        error = "--auto-models must be a non-empty comma-separated list of model tags";
        return false;
    }
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string_view piece = trim_sv(
            raw.substr(start, comma == std::string_view::npos ? std::string_view::npos : comma - start));
        if (piece.empty()) {
            error = "--auto-models contains an empty element";
            return false;
        }
        std::string lower(piece);
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower == "auto") {
            error = "--auto-models cannot contain the virtual 'auto' alias";
            return false;
        }
        out.emplace_back(piece);
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Pure routing functions (defined in src/common/route/auto_route.cpp)

/// \brief Parse catalog `details.parameter_size` primary parameter count into billions.
/// Examples: "0.8B" -> 0.8, "30B-A3B" -> 30.0, "8B+0.36B" -> 8.0, "300M" -> 0.3, "local" -> nullopt.
std::optional<double> parse_parameter_size(std::string_view raw);

/// \brief Whether a backend participates in the reviewed capability-tier lookup table.
inline bool is_capability_ranked_backend(std::string_view backend) {
    return backend == "flm" || backend == "oga-hipep";
}

/// \brief Exact reviewed capability disposition for a canonical package tag on its backend.
/// Scoped to native "flm" and "oga-hipep"; unreviewed/custom/other-backend tags return Unranked.
CapabilityTier capability_tier_for(std::string_view tag, std::string_view backend);

/// \brief Whether a candidate is excluded from the conversational Auto pool (single-turn or dedicated).
inline bool is_auto_pool_excluded(const Candidate& candidate) {
    return candidate.single_turn ||
           capability_tier_for(candidate.tag, candidate.backend) == CapabilityTier::Excluded;
}

/// \brief Deterministic request class computed independently of the candidate pool.
RequestClass classify_request(const RequestSignals& signals,
                              const std::optional<DecisionAnswer>& decision);

/// \brief Extract deterministic routing signals from a validated OpenAI Chat Completions body.
/// Never counts base64 image/audio payloads as prose tokens.
RequestSignals extract_request_signals(const ojson& request, bool tools_effective,
                                       bool needs_manual_thinking_budget = false);

/// \brief Build the bounded text-only state string for d3 from this request's system/developer
///        text and last user message, truncated cleanly on UTF-8 codepoint boundaries.
std::string build_d3_state(const ojson& messages, int max_tokens = 512);

/// \brief Build the two-question (`difficulty`, `background`) System One JSON request.
ojson build_d3_request(const std::string& state);

/// \brief Validate and parse a System One reply for the two routing questions.
/// Rejects non-200, missing/malformed answers, per-question error objects, and non-finite/out-of-range values.
bool parse_d3_decision(int http_status, const ojson& body, double background_threshold,
                       DecisionAnswer& out, std::string& error_reason);

/// \brief Q2 capability aggregation over allowed, Ready, backend-compatible Chat candidates:
///        union of tools/vision/audio, max context_length, intersection of thinking.
///        Empty pool -> empty capabilities and context_length == 0.
AutoCapabilities aggregate_auto_capabilities(const std::vector<Candidate>& candidates);

/// \brief Whether a catalog model (already past generation_model_error) is allowed for
///        explicitly named or already-selected default Chat Completions and non-`auto` preview.
/// Preserves R2T2 / Qwen3-ASR audio-via-Chat compatibility while keeping automatic literal "auto" gated on completion.
inline bool allows_direct_chat_model(bool completion, std::string_view family) {
    return completion || flm::is_qwen3_asr_family(family);
}

/// \brief Whether the model family can consume raw RGB frames through Chat Completions.
constexpr bool model_family_supports_raw_image(std::string_view family) {
    return family == "minicpm-v-4.7" || family == "minicpm-v-4.7-bf16";
}

/// \brief Filter candidates by completion, installed readiness, required capabilities, and prompt fit.
/// When exclude_auto_ineligible is true, single-turn and dedicated packages are excluded upstream.
/// Optional outputs: error_status_out (400 on hard capability/context mismatch with >=1 considered model,
/// 404 when 0 usable models), warnings_out (Tier-1 soft degradation / uncertain-estimate notices),
/// and excluded_installed_tags (named in 0-usable-model 404 diagnostics).
bool filter_candidates(const RequestSignals& signals, const std::vector<Candidate>& all_candidates,
                       std::vector<Candidate>& eligible, std::vector<CandidateEvaluation>& evaluations,
                       std::string& error_message, bool exclude_auto_ineligible = false,
                       int* error_status_out = nullptr, std::vector<std::string>* warnings_out = nullptr,
                       const std::vector<std::string>& excluded_installed_tags = {});

/// \brief Whether querying d3 can change the selected model over this eligible set.
bool decision_can_change_winner(const RequestSignals& signals, const std::vector<Candidate>& eligible,
                                const DeviceState& device_state, const RouteSettings& settings);

/// \brief Pure routing selector operating on an already-filtered eligible set.
RouteResult select_route_from_eligible(const RequestSignals& signals,
                                       const std::optional<DecisionAnswer>& decision,
                                       const std::vector<Candidate>& eligible,
                                       std::vector<CandidateEvaluation> evaluations,
                                       const DeviceState& device_state,
                                       const RouteSettings& settings,
                                       std::string_view decision_fallback_reason = {},
                                       std::vector<std::string> warnings = {});

/// \brief Pure routing selector: filters candidates, applies rule table or rules-only fallback,
///        and returns the chosen canonical tag, rule id, reasons, warnings, and diagnostics.
RouteResult select_route(const RequestSignals& signals, const std::optional<DecisionAnswer>& decision,
                         const std::vector<Candidate>& all_candidates, const DeviceState& device_state,
                         const RouteSettings& settings, std::string_view decision_fallback_reason = {},
                         const std::vector<std::string>& excluded_installed_tags = {});

}  // namespace flm::route
