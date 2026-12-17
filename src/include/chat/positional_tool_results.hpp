/// \file positional_tool_results.hpp
/// \brief Bind parallel tool results before a positional chat template drops their IDs.
#pragma once

#include <nlohmann/json.hpp>
#include "chat/tool_images.hpp"
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flm::chat {

struct tool_history_error {
    std::string param;
    std::string message;
};

// In a native image batch even the siblings must be representable. In particular, Gemma
// renders tool audio before the caller's own audio, whereas the payload is in message order.
inline std::optional<tool_history_error> image_batch_result_error(const nlohmann::ordered_json& row,
                                                                  const std::string& path) {
    const auto audio = row.find("audios");
    if (audio != row.end() && !audio->empty())
        return tool_history_error{path + ".audios", "Image-bearing tool batches accept only text and inline images"};
    const auto parts = row.find("content");
    if (parts == row.end() || parts->is_null() || parts->is_string()) return std::nullopt;
    if (!parts->is_array()) return tool_history_error{path + ".content", "Expected text or a list of tool result parts"};
    for (std::size_t i = 0; i < parts->size(); ++i) {
        const auto& part = (*parts)[i];
        const auto type = part.find("type");
        if (type == part.end() || (*type != "text" && *type != "image_url"))
            return tool_history_error{path + ".content[" + std::to_string(i) + "].type",
                                      "Image-bearing tool batches accept only text and inline images"};
    }
    return std::nullopt;
}

/// \brief Order each multi-call assistant turn's contiguous results. Discard the request copy on error.
inline std::optional<tool_history_error> order_parallel_tool_results(
    nlohmann::ordered_json& messages, const std::vector<std::size_t>& original_indices = {},
    bool image_batches_only = false) {
    using json = nlohmann::ordered_json;
    auto has_role = [](const json& msg, const char* role) {
        const auto it = msg.find("role");
        return it != msg.end() && *it == role;
    };
    auto id_field = [](const json& obj, const char* key) -> const std::string* {
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : it->get_ptr<const std::string*>();
    };
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& assistant = messages[i];
        if (!has_role(assistant, "assistant")) {
            if (image_batches_only && tool_image_result(assistant))
                return tool_history_error{"messages[" + std::to_string(i) + "].tool_call_id",
                    "Tool image requires a matching call in the preceding assistant turn"};
            continue;
        }
        const auto calls = assistant.find("tool_calls");
        if (calls == assistant.end() || !calls->is_array() || calls->empty()) continue;
        if (image_batches_only) {
            bool has_image = false;
            for (size_t j = i + 1; j < messages.size() && has_role(messages[j], "tool"); ++j)
                has_image |= tool_image_result(messages[j]);
            if (!has_image) continue;
        } else if (calls->size() < 2) continue;

        auto path = [&](std::size_t m) {
            return "messages[" + std::to_string(original_indices.empty() ? m : original_indices[m]) + "]";
        };
        if (image_batches_only && assistant.contains("tool_responses") && !assistant["tool_responses"].empty())
            return tool_history_error{path(i) + ".tool_responses",
                                      "Send separate tool results; embedded tool_responses would hide the image results"};
        auto call_path = [&](std::size_t j) {
            return path(i) + ".tool_calls[" + std::to_string(j) + "].id";
        };
        std::unordered_map<std::string, std::size_t> positions;
        for (std::size_t j = 0; j < calls->size(); ++j) {
            const auto* id = id_field((*calls)[j], "id");
            if (!id || id->empty())
                return tool_history_error{call_path(j), "Tool calls require a non-empty string ID"};
            if (!positions.emplace(*id, j).second)
                return tool_history_error{call_path(j), "Duplicate tool call ID in this assistant turn"};
        }
        std::vector<json> results(calls->size());
        for (std::size_t r = i + 1; r < messages.size() && has_role(messages[r], "tool"); ++r) {
            const auto* id = id_field(messages[r], "tool_call_id");
            auto pos = id ? positions.find(*id) : positions.end();
            if (pos == positions.end() || !results[pos->second].is_null()) {
                return tool_history_error{path(r) + ".tool_call_id",
                    pos == positions.end() ? "Result must identify a tool call in the preceding assistant turn"
                                           : "Duplicate result for this tool call"};
            }
            if (image_batches_only) {
                if (auto err = image_batch_result_error(messages[r], path(r))) return err;
            }
            results[pos->second] = std::move(messages[r]);
        }
        for (std::size_t j = 0; j < results.size(); ++j) {
            if (results[j].is_null())
                return tool_history_error{call_path(j), "No result for this tool call before the next turn or end of history"};
            messages[i + 1 + j] = std::move(results[j]);
        }
        i += results.size();
    }
    return std::nullopt;
}

} // namespace flm::chat
