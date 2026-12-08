/// \file chat_gemma4_tools.cpp
/// \brief Prepare a request's tools for the Gemma4 chat template
#include "chat/chat_gemma4_tools.hpp"
#include <stdexcept>
#include <string>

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
