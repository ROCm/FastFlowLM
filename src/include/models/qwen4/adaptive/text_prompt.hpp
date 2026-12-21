/// \file text_prompt.hpp
/// \brief Admit the actual effort-off Qwen4 text encoding, not a second token estimate.
#pragma once

#include "models/qwen4/adaptive/vocabulary.hpp"
#include "nlohmann/json.hpp"

#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flm::qwen4::adaptive {

/// Before a package is admitted, require agreement with the pinned GGUF
/// end-of-turn ID. Do not silently turn its PAD / PLE cut into a second stop.
inline void validate_text_stops(const nlohmann::json& tok, const nlohmann::json& model) {
    const auto agrees = [](const nlohmann::json& doc) {
        const auto it = doc.find("eos_token_id");
        if (it == doc.end()) return false;
        const auto& id = it->is_array() && it->size() == 1 ? it->front() : *it;
        return id.is_number_integer() && id == 248046;
    };
    if (!tok.contains("bos_token") || !tok["bos_token"].is_null() ||
        !tok.contains("add_bos_token") || tok["add_bos_token"] != false ||
        (tok.contains("add_eos_token") && tok["add_eos_token"] != false) ||
        !tok.contains("eos_token") || tok["eos_token"] != "<|im_end|>" ||
        !tok.contains("pad_token") || tok["pad_token"] != "<|endoftext|>" ||
        !model.contains("text_config") || !model["text_config"].contains("vocab_size") ||
        !model["text_config"]["vocab_size"].is_number_integer() ||
        model["text_config"]["vocab_size"] != kStoredRows)
        throw std::invalid_argument("incompatible Qwen4 vocabulary or special tokens");
    if (!agrees(tok) || !agrees(model["text_config"]) || (model.contains("eos_token_id") && !agrees(model)))
        throw std::invalid_argument("conflicting Qwen4 stop IDs");
}

struct TextPrompt {
    std::vector<int> ids;
    int output_tokens; // Includes the first sample taken at the end of prefill.

    static void check_messages(const nlohmann::ordered_json& messages) {
        if (!messages.is_array() || messages.empty())
            throw std::invalid_argument("expected Qwen4 text messages");
        for (const auto& m : messages) {
            if (m.size() != 2 || !m.contains("role") || !m.contains("content") ||
                (m["role"] != "user" && m["role"] != "assistant" &&
                 m["role"] != "system" && m["role"] != "developer"))
                throw std::invalid_argument("unsupported Qwen4 message");
            const auto& body = m["content"];
            if (body.is_string()) continue;
            if (!body.is_array()) throw std::invalid_argument("expected Qwen4 text content");
            for (const auto& part : body)
                if (part.size() != 2 || !part.contains("type") || part["type"] != "text" ||
                    !part.contains("text") || !part["text"].is_string())
                    throw std::invalid_argument("expected Qwen4 text part");
        }
    }

    /// Use only with the authenticated text assets. The server supplies its
    /// resolved optional output_budget, not the generic generation default.
    static TextPrompt prepare(const nlohmann::ordered_json& messages, std::optional<int> cap,
                              auto&& encode_off) {
        constexpr int context = 2048;
        if (cap && (*cap < 1 || *cap >= context))
            throw std::invalid_argument("invalid Qwen4 output budget");
        check_messages(messages);
        auto ids = encode_off(messages);
        if (ids.size() >= context || cap.value_or(1) > context - static_cast<int>(ids.size()))
            throw std::invalid_argument("Qwen4 prompt and output exceed 2048 tokens");
        const int output = cap.value_or(context - static_cast<int>(ids.size()));

        // The flat tokenizer recognizes added tokens even when marked
        // special=false. Only template frames may contain them. Check *after*
        // joining text parts and trimming history so split literals cannot pass.
        constexpr int first_control = 248044, start = 248045, end = 248046;
        constexpr int user_id = 846, system_id = 8678, assistant_id = 74455;
        constexpr int newline = 198, think = 248068, close_think = 248069;
        auto it = ids.cbegin();
        const auto take = [&](std::initializer_list<int> expected) {
            for (int id : expected)
                if (it == ids.cend() || *it++ != id)
                    throw std::invalid_argument("unexpected Qwen4 control or template frame");
        };
        // <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n
        take({start, system_id, newline, 24342, 286, 4879, 369, 716, 310, 974, 13, end, newline});
        for (const auto& m : messages) {
            const auto& role = m["role"];
            if (role == "assistant") {
                take({start, assistant_id, newline, think, close_think});
            } else {
                take({start, role == "user" ? user_id : system_id});
                // The role newline can merge with leading body whitespace.
                if (it == ids.cend() || *it < 0 || *it >= first_control)
                    throw std::invalid_argument("missing Qwen4 text separator");
            }
            while (it != ids.cend() && *it >= 0 && *it < first_control) ++it;
            take({end, newline});
        }
        take({start, assistant_id, newline, think, close_think});
        if (it != ids.cend()) throw std::invalid_argument("trailing Qwen4 prompt tokens");
        return {std::move(ids), output};
    }
};

} // namespace flm::qwen4::adaptive
