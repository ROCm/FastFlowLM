/// \file chat_gemma4_tools.cpp
/// \brief Prepare a request's tools for the Gemma4 chat template
#include "chat/chat_gemma4_tools.hpp"
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
/// \brief Rewrite the list and nullable types in a JSON schema and in the schemas it holds, as the
///        template upper-cases a type and minja cannot do that to a list
/// \param items the schema is an array's items, whose type the template may write as a list
/// \note Only the schemas whose type the template upper-cases are followed, so literal values
///       such as an enum's are left alone
void write_nullable_types(nlohmann::ordered_json& schema, bool items = false) {
    if (!schema.is_object()) {
        return;
    }
    // [T] -> T, [T, "null"] -> T, nullable: true; of a union only the first type is written,
    // the grammar still takes any of them. An items type may stay a union: the template writes
    // a list there type by type.
    auto type = schema.find("type");
    if (type != schema.end() && type->is_array()) {
        nlohmann::ordered_json first = "null";
        size_t types = 0;
        bool nullable = false;
        for (const auto& name : *type) {
            if (name == "null") {
                nullable = true;
            } else if (name.is_string()) {
                types++;
                if (first == "null") first = name;
            }
        }
        if (!items || types <= 1) {
            *type = first;
            if (nullable && first != "null") schema["nullable"] = true;
        }
    }
    if (schema.contains("properties") && schema["properties"].is_object()) {
        for (auto& property : schema["properties"]) {
            write_nullable_types(property);
        }
    }
    // an object without properties has its other keys rendered as parameters, additionalProperties among them
    for (const char* key : {"items", "additionalProperties"}) {
        if (schema.contains(key)) {
            write_nullable_types(schema[key], std::string(key) == "items");
        }
    }
}
} // namespace

nlohmann::ordered_json gemma4_template_tools(nlohmann::ordered_json tools) {
    for (auto& tool : tools) {
        if (tool.is_object() && tool.contains("function") && tool["function"].is_object() &&
            tool["function"].contains("parameters")) {
            write_nullable_types(tool["function"]["parameters"]);
        }
    }
    return tools;
}

nlohmann::ordered_json gemma4_template_messages(nlohmann::ordered_json messages) {
    for (auto& message : messages) {
        if (!message.is_object() || !message.contains("tool_calls") || !message["tool_calls"].is_array()) continue;
        for (auto& tool_call : message["tool_calls"]) {
            // the template reads tool_call['function']['name']: without them it raises, or writes call:None{}
            if (!tool_call.is_object() || !tool_call.contains("function") || !tool_call["function"].is_object()) {
                throw std::invalid_argument("tool_calls[].function must be an object with the call's name and arguments");
            }
            auto& function = tool_call["function"];
            if (!function.contains("name") || !function["name"].is_string() || function["name"].get<std::string>().empty()) {
                throw std::invalid_argument("tool_calls[].function.name must be a non-empty string");
            }
            if (!function.contains("arguments")) continue;
            auto& arguments = function["arguments"];
            if (arguments.is_string()) {
                const auto raw = arguments.get<std::string>();
                arguments = raw.empty() ? nlohmann::ordered_json::object()
                                        : nlohmann::ordered_json::parse(raw, nullptr, /* allow_exceptions= */ false);
            }
            if (!arguments.is_object() && !arguments.is_null()) {
                throw std::invalid_argument("tool_calls[].function.arguments of the call to \"" +
                                            function["name"].get<std::string>() + "\" must be a JSON object");
            }
        }
    }
    return messages;
}

nlohmann::ordered_json gemma4_tool_responses(nlohmann::ordered_json messages) {
    using json = nlohmann::ordered_json;
    json converted_messages = json::array();

    size_t i = 0;
    while (i < messages.size()) {
        const auto& msg = messages[i];

        if (msg.value("role", "") != "assistant" || !msg.contains("tool_calls") ||
            !msg.at("tool_calls").is_array() || msg.at("tool_calls").empty()) {
            converted_messages.push_back(msg);
            i++;
            continue;
        }

        // An image-bearing batch must stay native so the package emits its image tokens.
        // Other batches still fold structured text exactly as they did before this turn.
        size_t end = i + 1;
        bool has_image = false;
        for (; end < messages.size() && messages[end].value("role", "") == "tool"; ++end) {
            const auto images = messages[end].find("images");
            has_image |= images != messages[end].end() && images->is_array() && !images->empty();
        }
        if (has_image) {
            while (i < end) converted_messages.push_back(std::move(messages[i++]));
            continue;
        }

        // Map tool_call_id -> function name, for matching tool responses below.
        std::unordered_map<std::string, std::string> id_to_name;
        // Preserve call order so unmatched tool responses can fall back positionally.
        std::vector<std::string> call_names_in_order;

        // the arguments stay as sent: gemma4_template_messages decodes them, and decoding twice
        // would turn a JSON string holding an object into an object
        for (const auto& tc : msg.at("tool_calls")) {
            std::string name;
            if (tc.contains("function") && tc["function"].is_object()) {
                const auto& fn = tc["function"];
                if (fn.contains("name") && fn["name"].is_string()) {
                    name = fn["name"].get<std::string>();
                }
            }
            if (tc.contains("id") && tc["id"].is_string()) {
                id_to_name[tc["id"].get<std::string>()] = name;
            }
            call_names_in_order.push_back(name);
        }

        // Collect consecutive following "tool" role messages as tool_responses.
        json tool_responses = json::array();
        size_t j = i + 1;
        size_t response_index = 0;
        while (j < end) {
            const auto& tool_msg = messages[j];

            // Resolve the function name: prefer matching by tool_call_id, then by
            // an explicit name field, then by positional order of the tool_calls.
            std::string name;
            if (tool_msg.contains("tool_call_id") && tool_msg["tool_call_id"].is_string()) {
                auto it = id_to_name.find(tool_msg["tool_call_id"].get<std::string>());
                if (it != id_to_name.end()) name = it->second;
            }
            if (name.empty() && tool_msg.contains("name") && tool_msg["name"].is_string()) {
                name = tool_msg["name"].get<std::string>();
            }
            if (name.empty() && response_index < call_names_in_order.size()) {
                name = call_names_in_order[response_index];
            }

            // The template renders an object as its fields and an array as a list. Any other text
            // stays the text the tool returned: parsed, "1.10" would reach the model as 1.1.
            json response_value;
            if (tool_msg.contains("content")) {
                response_value = tool_msg.at("content");
                if (response_value.is_string()) {
                    json parsed = json::parse(response_value.get<std::string>(), nullptr, /* allow_exceptions= */ false);
                    if (parsed.is_object() || parsed.is_array()) {
                        response_value = std::move(parsed);
                    }
                }
            }

            tool_responses.push_back({
                {"name", name},
                {"response", response_value},
            });

            response_index++;
            j++;
        }

        json merged = {
            {"role", "assistant"},
            {"tool_calls", msg.at("tool_calls")},
        };
        if (!tool_responses.empty()) {
            merged["tool_responses"] = tool_responses;
        }
        if (msg.contains("content") && !msg.at("content").is_null()) {
            merged["content"] = msg.at("content");
        }
        if (msg.contains("reasoning_content") && !msg.at("reasoning_content").is_null()) {
            merged["reasoning_content"] = msg.at("reasoning_content");
        }

        converted_messages.push_back(merged);
        i = j;
    }

    return converted_messages;
}

void gemma4_image_turn_boundaries(nlohmann::ordered_json& messages) {
    using json = nlohmann::ordered_json;
    json prepared = json::array();
    bool batch_has_image = false;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& msg = messages[i];
        if (msg.value("role", "") == "tool") {
            const auto parts = msg.find("content");
            if (parts != msg.end() && parts->is_array()) {
                for (const auto& part : *parts)
                    if (part.is_object() && part.value("type", "") == "image") batch_has_image = true;
            }
        } else {
            batch_has_image = false;
        }
        if (!prepared.empty()) prepared.push_back(std::move(messages[i]));
        if (!batch_has_image || (i + 1 < messages.size() && messages[i + 1].value("role", "") == "tool")) continue;
        const bool terminal = i + 1 == messages.size();
        if (!terminal && messages[i + 1].value("role", "") != "assistant") continue;
        // The package coalesces consecutive assistant turns across tools. Both spellings
        // print the model role, but only literal "assistant" suppresses the NEXT header.
        // An empty assistant closes the tool turn for the generation footer; on replay
        // an empty model closes the same turn and lets the real answer emit that header.
        // Insert *after the entire batch* so the native tool scan still sees every ID.
        if (prepared.empty()) for (size_t j = 0; j <= i; ++j) prepared.push_back(std::move(messages[j]));
        prepared.push_back({{"role", terminal ? "assistant" : "model"}, {"content", ""}});
        batch_has_image = false;
    }
    if (!prepared.empty()) messages = std::move(prepared);
}

std::string gemma4_continue_tool_turn(std::string prompt) {
    static const std::string turn_end = "<turn|>\n";
    static const std::string response_end = "<tool_response|>";
    if (prompt.size() < turn_end.size() ||
        prompt.compare(prompt.size() - turn_end.size(), turn_end.size(), turn_end) != 0) {
        return prompt;
    }
    const size_t response = prompt.rfind(response_end);
    if (response == std::string::npos) {
        return prompt;
    }
    const size_t text_begin = response + response_end.size();
    const size_t text_end = prompt.size() - turn_end.size();
    // only the assistant's own text after its tool responses, in the same turn
    if (text_end <= text_begin || prompt.find("<|turn>", text_begin) != std::string::npos ||
        prompt.find("<turn|>", text_begin) != text_end) {
        return prompt;
    }
    prompt.resize(text_end);
    return prompt;
}
