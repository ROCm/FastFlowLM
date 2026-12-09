/// \file chat_gemma4_tools.hpp
/// \brief Prepare a request's tools for the Gemma4 chat template
#pragma once

#include <nlohmann/json.hpp>

/// \brief The tools with every nullable type, such as ["string", "null"], written as the
///        template's own form: the remaining type and nullable: true
/// \note The template upper-cases a parameter's type, which minja cannot do to a list, so
///       a single nullable parameter would fail the whole request. A type that still lists
///       more than one type after dropping "null" is left as it is.
nlohmann::ordered_json gemma4_template_tools(nlohmann::ordered_json tools);

/// \brief The messages with every tool call's arguments as the JSON object the template renders
/// \note OpenAI-style clients send arguments serialized; an empty string is no arguments ({}).
///       The template refuses any arguments that are not an object or null, and cannot render a
///       call without a function object and name (it raises, or writes call:None{}), so those
///       throw std::invalid_argument, naming the problem, instead of failing in the template.
nlohmann::ordered_json gemma4_template_messages(nlohmann::ordered_json messages);

/// \brief The messages with each assistant turn's tool calls and the tool messages after it
///        merged into one assistant message carrying tool_responses ({name, response} entries),
///        the form the gemma4-it templates take natively
/// \note A tool's text reaches the model as the text it returned: only text that is a JSON
///       object or array becomes a value, which the template renders as fields or a list.
///       Tool call arguments are left for gemma4_template_messages.
nlohmann::ordered_json gemma4_tool_responses(nlohmann::ordered_json messages);
