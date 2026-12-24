/// \file message_roles.hpp
/// \brief Instruction messages (`system`, `developer`) put where the model's chat template renders them, and the
///        merge of consecutive messages that FLM does before every chat template: instruction messages always, user
///        messages only on a template that rejects two in a row. Merged messages are joined with a blank line.
/// \note OpenAI defines `developer` as `system` under a new name and allows either role anywhere in the conversation.
///       Templates differ: Qwen3 drops a `developer` message, Qwen3.5 raises on it and on a `system` message after the
///       first turn, gpt-oss renders a leading `developer` message itself. What a template does is found once, by
///       rendering (probe_message_roles), never from the model name. A later instruction is never moved: an agent
///       appends one on many turns, and moving it would change the prompt prefix that prefix reuse resumes from.
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace flm::chat {

/// \brief What a chat template does with instruction messages, found by rendering (probe_message_roles)
struct message_role_support {
    /// \brief a leading `developer` message is rendered as a role of its own (gpt-oss); otherwise it is sent as `system`
    bool renders_developer = false;
    /// \brief a `system` message after the first turn is rendered in place; otherwise it is sent as a user turn,
    ///        wrapped in <system-reminder> tags, at the same position
    bool accepts_later_system = true;
    /// \brief two user messages in a row are rendered as two turns (Gemma 4, Qwen); otherwise they are merged into one
    ///        (Gemma 3, whose template needs the roles to alternate)
    bool accepts_consecutive_user = false;
    /// \brief a `tool` message followed by a `user` message renders without merging; otherwise, when
    ///        `accepts_consecutive_user` is false, `tool` messages become `user` messages before merging
    bool accepts_tool_role = true;
};

inline constexpr const char* system_reminder_open = "<system-reminder>";
inline constexpr const char* system_reminder_close = "</system-reminder>";

/// \brief Render `messages` with the model's template; may throw
using message_renderer = std::function<std::string(const nlohmann::ordered_json& messages)>;

/// \brief Find what a template does with `developer`, with a `system` message after the first turn and with two user
///        messages in a row
/// \note A render that throws, or leaves the needle out, counts as not supported. A template that renders any role
///       name as written (generic ChatML) renders `developer` too, but the model was not trained on it, so
///       `renders_developer` also needs the template to leave out a role it cannot know. A later `system` message
///       counts as accepted only when it is rendered after the turns before it: a template that moves every system
///       message to the top would change the prompt prefix on every turn. Two user messages count as accepted only
///       when both are rendered, in order, with something between them (the end of one turn and the start of the next).
///       The probe renders without tools and with the model's current options; templates seen so far (Qwen2.5, Qwen3,
///       Qwen3.5, Gemma3, gpt-oss) give the same answer with tools.
inline message_role_support probe_message_roles(const message_renderer& render) {
    using json = nlohmann::ordered_json;
    const std::string needle = "<FLM Role Needle>";
    const std::string answer = "<FLM Probe Answer>";
    const auto rendered = [&](const json& messages) {
        try {
            return render(messages);
        } catch (...) {
            return std::string();
        }
    };
    const auto renders = [&](const json& messages) { return rendered(messages).find(needle) != std::string::npos; };
    const auto leading = [&](const char* role) {
        return json::array({{{"role", role}, {"content", needle}}, {{"role", "user"}, {"content", "Hello."}}});
    };
    message_role_support support;
    support.renders_developer = renders(leading("developer")) && !renders(leading("flm-probe-unknown-role"));
    const std::string later = rendered(json::array({
        {{"role", "system"}, {"content", "You are a helpful assistant."}},
        {{"role", "user"}, {"content", "Hello."}},
        {{"role", "assistant"}, {"content", answer}},
        {{"role", "system"}, {"content", needle}},
        {{"role", "user"}, {"content", "Go on."}},
    }));
    const auto at_answer = later.find(answer), at_needle = later.find(needle);
    support.accepts_later_system =
        at_needle != std::string::npos && at_answer != std::string::npos && at_needle > at_answer;
    const std::string second = "<FLM Second User>";
    const std::string twice = rendered(json::array({{{"role", "user"}, {"content", needle}},
                                                    {{"role", "user"}, {"content", second}}}));
    const auto at_first = twice.find(needle), at_second = twice.find(second);
    support.accepts_consecutive_user = at_first != std::string::npos && at_second != std::string::npos &&
                                       at_second > at_first + needle.size();
    const std::string tool_then_user = rendered(json::array({
        {{"role", "user"}, {"content", "Hello."}},
        {{"role", "assistant"}, {"content", answer}},
        {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", needle}},
        {{"role", "user"}, {"content", second}},
    }));
    const auto at_tool = tool_then_user.find(needle), at_after_tool = tool_then_user.find(second);
    support.accepts_tool_role =
        at_tool != std::string::npos && at_after_tool != std::string::npos && at_after_tool > at_tool + needle.size();
    return support;
}

/// \brief A request whose messages cannot be normalized; the server answers 400 with what()
class message_error : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

namespace detail {

inline bool is_instruction_role(const std::string& role) {
    return role == "system" || role == "developer";
}

inline bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/// \brief Whether `text`, without surrounding whitespace, is already one <system-reminder> block
inline bool is_system_reminder(const std::string& text) {
    std::size_t begin = 0, end = text.size();
    while (begin < end && is_space(text[begin])) ++begin;
    while (end > begin && is_space(text[end - 1])) --end;
    const std::string open = system_reminder_open, close = system_reminder_close;
    return end - begin >= open.size() + close.size() && text.compare(begin, open.size(), open) == 0 &&
           text.compare(end - close.size(), close.size(), close) == 0;
}

/// \brief `text` as one <system-reminder> block
inline std::string wrap_system_reminder(const std::string& text) {
    if (is_system_reminder(text)) return text;
    return system_reminder_open + std::string("\n") + text + "\n" + system_reminder_close;
}

/// \brief The text of an instruction message's content, its text parts joined as the server joins them
///        (normalize_template); a missing or null content is empty
/// \throws message_error for content that is not a string, an array of text parts, or null: a part that is not
///         text would bypass the server's rule that only a user message holds images, and content that cannot be
///         read would be dropped without a word
inline std::string instruction_text(const nlohmann::ordered_json& message, std::size_t index) {
    const std::string where = "messages[" + std::to_string(index) + "]";
    const std::string role = message.value("role", "");
    const auto content = message.find("content");
    if (content == message.end() || content->is_null()) return std::string();
    if (content->is_string()) return content->get<std::string>();
    if (!content->is_array()) throw message_error(where + ".content: must be a string or an array of content parts");
    std::string text;
    for (std::size_t c = 0; c < content->size(); ++c) {
        const auto& part = (*content)[c];
        const auto t = part.is_object() ? part.find("text") : part.end();
        const bool is_text = part.is_object() && (!part.contains("type") || part["type"] == "text");
        if (!is_text || t == part.end() || !t->is_string()) {
            const std::string type = part.is_object() && part.contains("type") && part["type"].is_string()
                                         ? part["type"].get<std::string>() : std::string("?");
            throw message_error(where + ".content[" + std::to_string(c) + "]: a '" + role +
                                "' message holds text parts only, not '" + type + "'");
        }
        text += t->get<std::string>();
    }
    return text;
}

/// \brief Whether `message` has nothing to render: no content, null, an empty string or no parts
inline bool has_no_content(const nlohmann::ordered_json& message) {
    const auto content = message.find("content");
    return content == message.end() || content->is_null() || (content->is_string() && content->get<std::string>().empty()) ||
           (content->is_array() && content->empty());
}

/// \brief Whether `parts` hold a text part with text in it
inline bool has_text(const nlohmann::ordered_json& parts) {
    for (const auto& part : parts) {
        if (!part.is_object() || part.value("type", "text") != "text") continue;
        const auto t = part.find("text");
        if (t != part.end() && t->is_string() && !t->get_ref<const std::string&>().empty()) return true;
    }
    return false;
}

/// \brief Append the content of `message` to `parts` as typed parts, after a blank line when both hold text (the
///        server joins text parts with nothing between them); an empty string adds nothing
inline void append_content_parts(nlohmann::ordered_json& parts, const nlohmann::ordered_json& message) {
    const auto content = message.find("content");
    if (content == message.end()) return;
    nlohmann::ordered_json added = nlohmann::ordered_json::array();
    if (content->is_array()) {
        added = *content;
    } else if (content->is_string() && !content->get_ref<const std::string&>().empty()) {
        added.push_back({{"type", "text"}, {"text", content->get<std::string>()}});
    }
    if (has_text(parts) && has_text(added)) parts.push_back({{"type", "text"}, {"text", "\n\n"}});
    for (const auto& part : added) parts.push_back(part);
}

/// \brief Rewrite a `tool` message as a `user` message in minja's `polyfill_tool_responses` shape so it can merge
///        with adjacent `user` / `tool` messages on templates that require alternating roles
inline void polyfill_tool_message(nlohmann::ordered_json& message) {
    using json = nlohmann::ordered_json;
    message["role"] = "user";
    json obj = {{"tool_response", json::object()}};
    if (message.contains("name")) obj["tool_response"]["tool"] = message.at("name");
    json content = message.contains("content") ? message.at("content") : json("");
    json media = json::array();
    if (content.is_array()) {
        std::string text;
        for (const auto& part : content) {
            if (part.is_object() && part.value("type", "") == "text") text += part.value("text", "");
            else media.push_back(part);
        }
        content = std::move(text);
    } else if (content.is_null()) {
        content = "";
    }
    obj["tool_response"]["content"] = std::move(content);
    if (message.contains("tool_call_id")) obj["tool_response"]["tool_call_id"] = message.at("tool_call_id");
    if (media.empty()) {
        message["content"] = obj.dump(2);
    } else {
        const json text_part = {{"type", "text"}, {"text", obj.dump(2)}};
        media.insert(media.begin(), text_part);
        message["content"] = std::move(media);
    }
    message.erase("name");
    message.erase("tool_call_id");
}

}  // namespace detail

/// \brief What place_instruction_messages did with a message
enum class placement {
    kept,             ///< left as it was, or given the role the template renders
    left_out,         ///< an instruction message with no text whose role had to change: it would only add an empty turn
    system_reminder,  ///< a later instruction sent as a user turn, wrapped in <system-reminder> tags
};

/// \brief Give every `system` and `developer` message a role and a position the template renders
/// \return for each message, what was done with it
/// \throws message_error for a later instruction that becomes a user turn and holds anything but text
/// \note The leading run of instruction messages becomes one role: `developer` when the template renders it and the
///       run has a `developer` message, else `system`. A later instruction message stays where it is: as `system` when
///       the template accepts that, else as a user turn wrapped in <system-reminder> tags. No instruction with text is
///       dropped or moved, so a conversation that only grows keeps rendering the same prefix.
inline std::vector<placement> place_instruction_messages(nlohmann::ordered_json& messages, const message_role_support& support) {
    std::vector<placement> placed(messages.is_array() ? messages.size() : 0, placement::kept);
    if (!messages.is_array()) return placed;
    std::size_t lead = 0;
    bool lead_has_developer = false;
    for (; lead < messages.size(); ++lead) {
        if (!messages[lead].is_object()) break;
        const std::string role = messages[lead].value("role", "");
        if (!detail::is_instruction_role(role)) break;
        lead_has_developer = lead_has_developer || role == "developer";
    }
    const char* lead_role = support.renders_developer && lead_has_developer ? "developer" : "system";
    for (std::size_t i = 0; i < messages.size(); ++i) {
        auto& message = messages[i];
        if (!message.is_object()) continue;
        const std::string role = message.value("role", "");
        if (!detail::is_instruction_role(role)) continue;
        if (i >= lead && !support.accepts_later_system) {
            const std::string text = detail::instruction_text(message, i);
            if (text.empty()) {
                placed[i] = placement::left_out;
            } else {
                message["content"] = detail::wrap_system_reminder(text);
                placed[i] = placement::system_reminder;
            }
            message["role"] = "user";
            continue;
        }
        const std::string role_placed = i < lead ? lead_role : "system";
        if (role_placed != role && detail::has_no_content(message)) placed[i] = placement::left_out;
        message["role"] = role_placed;
    }
    return placed;
}

/// \brief Normalize a chat request's messages before the chat template
/// \param messages the request's messages
/// \param support what the model's template does with instruction and user messages
/// \param original_indices if set, receives the request index of each normalized message
/// \return the messages with instruction messages placed (place_instruction_messages), merged into one message with
///         typed content, a blank line between the texts: consecutive instruction messages of the same role, a
///         <system-reminder> turn and the user messages next to it, `tool` messages rewritten as `user` messages when
///         the template accepts neither consecutive user turns nor native `tool` turns, and consecutive user messages
///         when the template does not accept two in a row; earlier reasoning is removed from assistant messages
/// \throws message_error when a message cannot be placed (place_instruction_messages)
inline nlohmann::ordered_json normalize_messages(nlohmann::ordered_json messages, const message_role_support& support,
                                                 std::vector<std::size_t>* original_indices = nullptr) {
    using json = nlohmann::ordered_json;
    if (messages.empty()) return messages;
    const std::vector<placement> placed = place_instruction_messages(messages, support);
    if (!support.accepts_consecutive_user && !support.accepts_tool_role && messages.is_array()) {
        for (auto& message : messages) {
            if (message.is_object() && message.value("role", "") == "tool") detail::polyfill_tool_message(message);
        }
    }
    std::vector<std::size_t> kept;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        if (i >= placed.size() || placed[i] != placement::left_out) kept.push_back(i);
    }
    const auto is_reminder = [&](std::size_t i) { return i < placed.size() && placed[i] == placement::system_reminder; };
    // Whether message b, right after message a, joins a's turn
    const auto joins = [&](std::size_t a, std::size_t b) {
        const std::string role = messages[a].value("role", "");
        if (messages[b].value("role", "") != role) return false;
        if (role != "user") return detail::is_instruction_role(role);
        return !support.accepts_consecutive_user || is_reminder(a) || is_reminder(b);
    };

    json normalized = json::array();
    for (std::size_t k = 0; k < kept.size(); k++) {
        const std::size_t first = kept[k];
        if (original_indices) original_indices->push_back(first);
        auto current_msg = messages[first];
        const std::string role = current_msg.value("role", "");

        if (role == "user" || detail::is_instruction_role(role)) {
            json merged_content_array = json::array();
            while (true) {
                detail::append_content_parts(merged_content_array, messages[kept[k]]);
                if (k + 1 < kept.size() && joins(kept[k], kept[k + 1])) k++;
                else break;
            }
            current_msg["content"] = merged_content_array;
        }
        else if (role == "assistant") {
            // History drops reasoning by default. The Qwen GPU tool-call policy is applied
            // separately, once the final user-turn boundaries are visible to the template.
            current_msg.erase("thinking");
            current_msg.erase("reasoning");
            current_msg.erase("reasoning_content");
        }
        normalized.push_back(current_msg);
    }
    return normalized;
}

}  // namespace flm::chat
