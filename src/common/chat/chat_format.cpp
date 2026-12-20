/// \file chat_format.cpp
/// \brief Chat format detection and prefill computation

#include "chat/chat_format.hpp"

#include <cctype>

namespace {

struct format_name_entry {
    chat_format_kind kind;
    const char* name;
};

const format_name_entry FORMAT_NAMES[] = {
    {chat_format_kind::CONTENT_ONLY, "content_only"},
    {chat_format_kind::HERMES_JSON, "hermes_json"},
    {chat_format_kind::QWEN_XML, "qwen_xml"},
    {chat_format_kind::LFM2_PYTHONIC, "lfm2_pythonic"},
    {chat_format_kind::GEMMA4, "gemma4"},
    {chat_format_kind::HARMONY, "harmony"},
    {chat_format_kind::GLM_XML, "glm_xml"},
    {chat_format_kind::INKLING, "inkling"},
    {chat_format_kind::MINICPM_XML, "minicpm_xml"},
    {chat_format_kind::MUSE, "muse"},
};

bool is_call_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_name_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.' || c == ':';
}

/// \brief A GLM call opens with the function's name, then its first argument or the end of the call
chat_call_head glm_call_head(const chat_format_spec& spec, const std::string& text, size_t pos) {
    static const std::string KEY_OPEN = "<arg_key>";
    size_t end = pos;
    while (end < text.size() && is_name_char(text[end])) {
        end++;
    }
    if (end == pos) {
        return chat_call_head::PROSE;
    }
    while (end < text.size() && is_call_space(text[end])) {
        end++;
    }
    const size_t avail = text.size() - end;
    if (avail == 0) {
        return chat_call_head::UNSURE;
    }
    for (const std::string* next : {&KEY_OPEN, &spec.tool_end}) {
        if (text.compare(end, next->size(), *next) == 0) {
            return chat_call_head::CALL;
        }
        if (avail < next->size() && next->compare(0, avail, text, end, avail) == 0) {
            return chat_call_head::UNSURE;
        }
    }
    return chat_call_head::PROSE;
}

/// \brief A MiniCPM call's opener goes on with the function's name and the attribute's close
chat_call_head minicpm_call_head(const std::string& text, size_t pos) {
    static const std::string NAME_CLOSE = "\">";
    size_t end = pos;
    while (end < text.size() && is_name_char(text[end])) {
        end++;
    }
    if (end == text.size()) {
        return chat_call_head::UNSURE;
    }
    if (end == pos) {
        return chat_call_head::PROSE;
    }
    const size_t avail = text.size() - end;
    if (text.compare(end, NAME_CLOSE.size(), NAME_CLOSE) == 0) {
        return chat_call_head::CALL;
    }
    return avail < NAME_CLOSE.size() && NAME_CLOSE.compare(0, avail, text, end, avail) == 0 ? chat_call_head::UNSURE
                                                                                          : chat_call_head::PROSE;
}

/// \brief The first "</function>" from from on that no CDATA section holds
/// \note The template wraps a value that holds "<" in CDATA, so only there can the tag be text.
size_t minicpm_tool_end(const chat_format_spec& spec, const std::string& text, size_t from, bool is_partial) {
    static const std::string CDATA_OPEN = "<![CDATA[";
    static const std::string CDATA_CLOSE = "]]>";
    size_t p = from;
    while (true) {
        const size_t end = text.find(spec.tool_end, p);
        const size_t cdata = text.find(CDATA_OPEN, p);
        if (cdata == std::string::npos || (end != std::string::npos && end < cdata)) {
            return end;
        }
        const size_t close = text.find(CDATA_CLOSE, cdata + CDATA_OPEN.size());
        if (close == std::string::npos) {
            // still inside the section; a finished output that never closed it ends at the first tag after it
            return is_partial ? std::string::npos : text.find(spec.tool_end, cdata + CDATA_OPEN.size());
        }
        p = close + CDATA_CLOSE.size();
    }
}

} // namespace

const char* chat_format_name(chat_format_kind kind) {
    for (const auto& entry : FORMAT_NAMES) {
        if (entry.kind == kind) {
            return entry.name;
        }
    }
    return "unknown";
}

bool chat_format_from_name(const std::string& name, chat_format_kind& kind) {
    for (const auto& entry : FORMAT_NAMES) {
        if (name == entry.name) {
            kind = entry.kind;
            return true;
        }
    }
    return false;
}

chat_format_spec chat_format_make(chat_format_kind kind, bool with_reasoning) {
    chat_format_spec spec;
    spec.kind = kind;
    if (with_reasoning) {
        spec.reasoning_start = "<think>";
        spec.reasoning_end = "</think>";
    }
    switch (kind) {
        case chat_format_kind::CONTENT_ONLY:
            break;
        case chat_format_kind::HERMES_JSON:
        case chat_format_kind::QWEN_XML:
        case chat_format_kind::GLM_XML:
            spec.tool_start = "<tool_call>";
            spec.tool_end = "</tool_call>";
            break;
        case chat_format_kind::LFM2_PYTHONIC:
            spec.tool_start = "<|tool_call_start|>";
            spec.tool_end = "<|tool_call_end|>";
            break;
        case chat_format_kind::GEMMA4:
            // Gemma4 always reasons in its own channel, never in <think>
            spec.reasoning_start = "<|channel>thought";
            spec.reasoning_end = "<channel|>";
            spec.tool_start = "<|tool_call>";
            spec.tool_end = "<tool_call|>";
            // the model hands the turn to the tool here; anything after is not its answer
            spec.stop_marker = "<|tool_response>";
            spec.extra_stops = {"<|tool_response>"};
            break;
        case chat_format_kind::HARMONY:
            // channels, not tags; the harmony parser knows its own markers
            spec.reasoning_start.clear();
            spec.reasoning_end.clear();
            // a call ends the turn, the tool answers next; gpt-oss only lists <|return|> as eos
            spec.extra_stops = {"<|call|>"};
            break;
        case chat_format_kind::INKLING:
            // typed messages, not tags; the inkling parser knows its own markers. Every
            // turn opens with a thinking message, at any reasoning effort
            spec.reasoning_start = "<|content_thinking|>";
            spec.reasoning_end = "<|end_message|>";
            spec.reasoning_forced = true;
            // taking this token away is enough to keep the model from calling a tool
            spec.tool_start = "<|content_invoke_tool_json|>";
            spec.tool_end = "<|end_message|>";
            break;
        case chat_format_kind::MINICPM_XML:
            // no block around the calls: each call is one, its name the rest of the opener
            spec.tool_start = "<function name=\"";
            spec.tool_end = "</function>";
            break;
        case chat_format_kind::MUSE:
            // messages addressed to a recipient, not tags; the muse parser knows its own
            // markers. <|eom|> ends a message and the turn goes on, so it is no stop
            spec.reasoning_start.clear();
            spec.reasoning_end.clear();
            break;
    }
    return spec;
}

chat_format_spec chat_format_detect(const std::string& template_src,
                                    const std::function<bool(const std::string&)>& is_token) {
    auto in_template = [&template_src](const char* marker) {
        return template_src.find(marker) != std::string::npos;
    };
    auto known = [&](const char* marker) {
        return in_template(marker) || is_token(marker);
    };

    const bool with_reasoning = known("<think>") && known("</think>");

    // most specific first: these markers are unique to one family
    if (known("<|content_invoke_tool_json|>") && known("<|message_model|>")) {
        return chat_format_make(chat_format_kind::INKLING, false);
    }
    // Muse Glimmer heads its messages like harmony, with no channels and atem calls
    if (known("<|eom|>") && known("<|message|>") && in_template("<atem:function_calls>")) {
        return chat_format_make(chat_format_kind::MUSE, false);
    }
    if (known("<|channel|>") && known("<|message|>")) {
        return chat_format_make(chat_format_kind::HARMONY, false);
    }
    if (known("<|tool_call>") && known("<|channel>")) {
        return chat_format_make(chat_format_kind::GEMMA4, false);
    }
    // MiniCPM5 names the function and its parameters in attributes, with no <tool_call> around the calls
    if (in_template("<function name=") && in_template("<param name=")) {
        return chat_format_make(chat_format_kind::MINICPM_XML, with_reasoning);
    }
    // a template that renders <function=...><parameter=...> is Qwen-style XML even when its vocabulary also carries
    // LFM2's <|tool_call_start|> (LFM3 does: the token is inherited, the model calls tools with <tool_call>)
    if (in_template("<function=") && in_template("<parameter=")) {
        return chat_format_make(chat_format_kind::QWEN_XML, with_reasoning);
    }
    // GLM-style arguments inside <tool_call>, so ahead of the Hermes check below. Hy-Memory also
    // writes <arg_key>, but with <tool_sep> after the name, which the GLM parser does not read.
    if (in_template("<arg_key>") && in_template("<arg_value>") && !in_template("<tool_sep>")) {
        return chat_format_make(chat_format_kind::GLM_XML, with_reasoning);
    }
    if (known("<|tool_call_start|>")) {
        return chat_format_make(chat_format_kind::LFM2_PYTHONIC, with_reasoning);
    }
    // only trust <tool_call> when the template renders it: some vocabularies carry
    // the token without the model ever being trained to call tools with it
    if (in_template("<tool_call>")) {
        return chat_format_make(chat_format_kind::HERMES_JSON, with_reasoning);
    }
    chat_format_spec spec = chat_format_make(chat_format_kind::CONTENT_ONLY, with_reasoning);
    // DeepSeek-R1 and its distills were trained to always open with reasoning;
    // after a tool result the template does not open <think>, yet they reason anyway
    spec.reasoning_forced = with_reasoning && in_template("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>");
    return spec;
}

chat_call_head chat_format_call_head(const chat_format_spec& spec, const std::string& text, size_t pos) {
    if (spec.kind == chat_format_kind::MINICPM_XML) {
        return minicpm_call_head(text, pos);
    }
    static const std::vector<std::string> QWEN_XML_OPENERS = {"<function="};
    static const std::vector<std::string> HERMES_OPENERS = {"{", "["};
    const std::vector<std::string>* openers = spec.kind == chat_format_kind::QWEN_XML    ? &QWEN_XML_OPENERS
                                              : spec.kind == chat_format_kind::HERMES_JSON ? &HERMES_OPENERS
                                                                                           : nullptr;
    if (openers == nullptr && spec.kind != chat_format_kind::GLM_XML) {
        return chat_call_head::CALL;
    }
    while (pos < text.size() && is_call_space(text[pos])) {
        pos++;
    }
    const size_t avail = text.size() - pos;
    if (avail == 0) {
        return chat_call_head::UNSURE;
    }
    if (spec.kind == chat_format_kind::GLM_XML) {
        return glm_call_head(spec, text, pos);
    }
    if (spec.kind == chat_format_kind::HERMES_JSON && text[pos] == '[') {
        // a list of calls is a list of objects; "[docs]" is prose
        return chat_format_call_head(spec, text, pos + 1);
    }
    bool unsure = false;
    for (const auto& opener : *openers) {
        if (text.compare(pos, opener.size(), opener) == 0) {
            return chat_call_head::CALL;
        }
        unsure = unsure || (avail < opener.size() && opener.compare(0, avail, text, pos, avail) == 0);
    }
    return unsure ? chat_call_head::UNSURE : chat_call_head::PROSE;
}

size_t chat_format_tool_end(const chat_format_spec& spec, const std::string& text, size_t from, bool is_partial,
                            size_t& hold) {
    static const std::string FUNCTION_CLOSE = "</function>";
    hold = std::string::npos;
    if (spec.kind == chat_format_kind::MINICPM_XML) {
        return minicpm_tool_end(spec, text, from, is_partial);
    }
    const size_t first = text.find(spec.tool_end, from);
    if (spec.kind != chat_format_kind::QWEN_XML || first == std::string::npos) {
        return first;
    }
    // look no further than the next call
    size_t next_call = first;
    chat_call_head head = chat_call_head::PROSE;
    while (head == chat_call_head::PROSE && (next_call = text.find(spec.tool_start, next_call)) != std::string::npos) {
        next_call += spec.tool_start.size();
        head = chat_format_call_head(spec, text, next_call);
    }
    const bool settled = head == chat_call_head::CALL || !is_partial;
    for (size_t end = first; end != std::string::npos && (end < next_call || next_call == std::string::npos);
         end = text.find(spec.tool_end, end + 1)) {
        // at most one whitespace character between, as the grammar has it
        size_t e = end > from && std::isspace(static_cast<unsigned char>(text[end - 1])) ? end - 1 : end;
        if (e >= from + FUNCTION_CLOSE.size() &&
            text.compare(e - FUNCTION_CLOSE.size(), FUNCTION_CLOSE.size(), FUNCTION_CLOSE) == 0) {
            return end;
        }
    }
    if (!settled) {
        hold = first;
        return std::string::npos;
    }
    return first;
}

namespace {

/// \brief The markup of a tool call the prompt opened and did not close
std::string open_tool_call(const chat_format_spec& spec, const std::string& prompt_tail) {
    if (spec.tool_start.empty()) {
        return "";
    }
    size_t open = prompt_tail.rfind(spec.tool_start);
    if (open == std::string::npos ||
        chat_format_call_head(spec, prompt_tail, open + spec.tool_start.size()) == chat_call_head::PROSE) {
        return "";
    }
    // the message goes on, so an end tag that only might close the call does not
    size_t hold = std::string::npos;
    if (chat_format_tool_end(spec, prompt_tail, open + spec.tool_start.size(), true, hold) != std::string::npos) {
        return "";
    }
    return prompt_tail.substr(open);
}

} // namespace

std::string chat_format_prefill(const chat_format_spec& spec, const std::string& prompt_tail, bool continuing,
                                bool tool_calls) {
    if (spec.kind == chat_format_kind::HARMONY || spec.kind == chat_format_kind::MUSE) {
        // the generation prompt ends with an open "<|start|>assistant" header, and
        // may have started a channel (harmony) or named the recipient too; the header
        // is parsed with the output
        size_t start = prompt_tail.rfind("<|start|>");
        if (start == std::string::npos) {
            return "";
        }
        // a continued message's text is the client's, not output: only its header is
        size_t body = continuing ? prompt_tail.find("<|message|>", start) : std::string::npos;
        return prompt_tail.substr(start + 9, body == std::string::npos ? std::string::npos : body + 11 - (start + 9));
    }
    if (spec.kind == chat_format_kind::INKLING) {
        // a new turn opens with the model's own <|message_model|>; a continued message
        // hands on its open header, which the output finishes
        size_t open = continuing ? prompt_tail.rfind("<|message_model|>") : std::string::npos;
        if (open == std::string::npos || prompt_tail.find("<|end_message|>", open) != std::string::npos) {
            return "";
        }
        return prompt_tail.substr(open);
    }
    // a continued message may stop in the middle of a call, which the output finishes
    const std::string call = continuing && tool_calls ? open_tool_call(spec, prompt_tail) : "";
    if (!spec.has_reasoning()) {
        return call;
    }
    // a reasoning block opened by the template and not closed yet is where the
    // output starts; one closed by the template (thinking disabled) is not
    size_t open = prompt_tail.rfind(spec.reasoning_start);
    size_t close = prompt_tail.rfind(spec.reasoning_end);
    if (open == std::string::npos || (close != std::string::npos && close > open)) {
        // a call quoted in the reasoning is not one
        if (!call.empty() && (close == std::string::npos || prompt_tail.size() - call.size() > close)) {
            return call;
        }
        return spec.reasoning_forced && !continuing ? spec.reasoning_start : "";
    }
    // only the tag: what follows it in the prompt is whitespace, and some
    // decoders render that as byte tokens like <0x0A>
    return spec.reasoning_start;
}

bool chat_format_reasoning_closed(const chat_format_spec& spec, const std::string& prompt_tail) {
    if (!spec.has_reasoning() || spec.reasoning_start.empty() || spec.reasoning_forced) {
        return false;
    }
    auto is_space = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
    size_t end = prompt_tail.size();
    while (end > 0 && is_space(prompt_tail[end - 1])) end--;
    const std::string& close = spec.reasoning_end;
    if (end < close.size() || prompt_tail.compare(end - close.size(), close.size(), close) != 0) {
        return false;
    }
    end -= close.size();
    while (end > 0 && is_space(prompt_tail[end - 1])) end--;
    const std::string& open = spec.reasoning_start;
    return end >= open.size() && prompt_tail.compare(end - open.size(), open.size(), open) == 0;
}
