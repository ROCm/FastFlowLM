/// \file openai_generation_params.hpp
/// \brief Validate sampling inputs before loading or configuring a model or committing an SSE response.
#pragma once

#include <limits>
#include "error_model.hpp"

namespace flm::openai {
using json = nlohmann::ordered_json;

inline std::optional<json> validate_generation_params(const json& request, bool chat) {
    if (!request.is_object()) return std::nullopt;  // the route reports its missing prompt or messages
    const auto number = [](const json& v, double lo, double hi) {
        return v.is_number() && lo <= v.get<double>() && v.get<double>() <= hi;
    };
    // All 32-bit bounds are exact in double, even when the incoming JSON integer is uint64.
    const auto integer = [&](const json& v, int lo, int hi) {
        return v.is_number_integer() && number(v, lo, hi);
    };
    constexpr int max_int = (std::numeric_limits<int>::max)();
    for (const auto& [key, v] : request.items()) {
        if (v.is_null()) continue;  // optional fields sent as null mean unset
        const char* why = nullptr;
        if (key == "n" && !integer(v, 1, 1)) why = "must be 1; FLM supports one choice";
        else if ((key == "max_tokens" || key == "max_completion_tokens") && !integer(v, 1, max_int))
            why = "must be a positive 32-bit integer";
        else if (key == "top_k" && !integer(v, -1, max_int)) why = "must be -1, 0, or a positive 32-bit integer";
        else if (key == "temperature" && !number(v, 0, 2)) why = "must be a number between 0 and 2";
        else if ((key == "top_p" || key == "min_p") && !number(v, 0, 1)) why = "must be a number between 0 and 1";
        else if ((key == "presence_penalty" || key == "frequency_penalty") && !number(v, -2, 2))
            why = "must be a number between -2 and 2";
        else if (key == "repetition_penalty" && (!number(v, 0, (std::numeric_limits<float>::max)()) || v.get<float>() <= 0))
            why = "must be a finite positive sampling value";
        else if ((key == "stream" || key == "think" || key == "ignore_eos" || key == "conversational_mode" ||
                  (chat && key == "logprobs")) && !v.is_boolean()) why = "must be a boolean";
        else if ((key == "model" || key == "backend" || key == "reasoning_effort") && !v.is_string()) why = "must be a string";
        else if (key == "min_tokens" && !integer(v, 0, max_int)) why = "must be a non-negative 32-bit integer";
        else if (key == "image-max-tokens" && !integer(v, (std::numeric_limits<int>::min)(), max_int)) why = "must be a 32-bit integer";
        else if (key == "repeat_last_n" && (!v.is_number_integer() || (!v.is_number_unsigned() && v.get<int64_t>() < -1)))
            why = "must be an integer: -1 for the whole reply, 0 to turn the penalties off, or a window size";
        else if (key == "seed" && !v.is_number_integer()) why = "must be an integer";
        else if (chat && key == "top_logprobs" && !integer(v, 0, 20)) why = "must be an integer between 0 and 20";
        if (why) return error_model::make_error(400, key + " " + why, key);
    }
    const auto top = request.find("top_logprobs");
    if (chat && top != request.end() && !top->is_null() &&
        (!request.contains("logprobs") || request.at("logprobs") != true))
        return error_model::make_error(400, "top_logprobs requires logprobs to be true", "top_logprobs");
    return std::nullopt;
}

/// Sentinel passed to AutoModel::generate / generate_batch when the client omitted
/// an output token budget: generation is bounded only by the active context window
/// (and any backend max_output_tokens capability), not by an arbitrary fixed ceiling.
inline constexpr int kUnboundedLengthLimit = -1;

/// Extract the requested output token budget from an OpenAI-compatible request.
/// Returns std::nullopt when neither max_tokens nor max_completion_tokens is set (or both are null).
inline std::optional<int> output_budget(const json& request) {
    for (auto key : {"max_tokens", "max_completion_tokens"}) {
        const auto it = request.find(key);
        if (it != request.end() && !it->is_null()) {
            return it->get<int>();
        }
    }
    return std::nullopt;
}

/// Resolve an optional per-request output budget into the engine length_limit.
/// An omitted budget (or <= 0, e.g. Ollama num_predict: -1) maps to kUnboundedLengthLimit (-1).
inline int resolve_length_limit(std::optional<int> budget) {
    return (budget && *budget > 0) ? *budget : kUnboundedLengthLimit;
}
}  // namespace flm::openai
