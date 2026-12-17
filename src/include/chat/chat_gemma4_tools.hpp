/// \file chat_gemma4_tools.hpp
/// \brief Prepare a request's tools for the Gemma4 chat template
#pragma once

#include <nlohmann/json.hpp>
#include <string>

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
///       Tool call arguments are left for gemma4_template_messages. Image-bearing
///       tool turns stay separate so the vision template can render image tokens.
nlohmann::ordered_json gemma4_tool_responses(nlohmann::ordered_json messages);

/// Prepare *render inputs only* for the E2B package: start a new model turn after native
/// image results, whether requesting that turn or replaying its answer. Never modify API history.
void gemma4_image_turn_boundaries(nlohmann::ordered_json& messages);

/// \brief The prompt with a tool turn left open for the model to continue
/// \note An assistant message with text and tool calls renders as its calls, the tool responses,
///       then its text and "<turn|>\n". When the tool responses end the conversation, the template
///       opens no new model turn after that, so the model is asked to write past a closed turn:
///       E2B/E4B stop at once and 12B with thinking on writes "thought" as text. The next request
///       renders the same turn going on after the text ("<tool_response|>TEXT<|tool_call>..."),
///       so the turn end is dropped and generation continues there.
std::string gemma4_continue_tool_turn(std::string prompt);
