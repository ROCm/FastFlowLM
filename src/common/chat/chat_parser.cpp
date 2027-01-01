/// \file chat_parser.cpp
/// \brief Output parser for every chat format

#include "chat/chat_parser.hpp"

#include <algorithm>
#include <initializer_list>
#include <set>
#include <vector>

#include "chat/chat_args.hpp"

namespace {

using json = nlohmann::ordered_json;

constexpr size_t npos = std::string::npos;

bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

std::string trim(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && is_ws(s[b])) b++;
    while (e > b && is_ws(s[e - 1])) e--;
    return s.substr(b, e - b);
}

std::string trim_end(const std::string& s) {
    size_t e = s.size();
    while (e > 0 && is_ws(s[e - 1])) e--;
    return s.substr(0, e);
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && is_ws(s[pos])) pos++;
    return pos;
}

bool starts_with_at(const std::string& s, size_t pos, const std::string& prefix) {
    return s.compare(pos, prefix.size(), prefix) == 0;
}

/// \brief Drop a tail of s that could be the start of one of the markers
/// \note The tail is held back, not lost: the next parse sees more text and
///       either completes the marker or shows the tail as text.
std::string cut_partial_marker(const std::string& s, std::initializer_list<const std::string*> markers) {
    size_t cut = 0;
    for (const std::string* marker : markers) {
        if (marker->empty()) {
            continue;
        }
        size_t max_len = std::min(s.size(), marker->size() - 1);
        for (size_t len = max_len; len > cut; len--) {
            if (s.compare(s.size() - len, len, *marker, 0, len) == 0) {
                cut = len;
                break;
            }
        }
    }
    return s.substr(0, s.size() - cut);
}

/// \brief Index of the first marker found from pos, and which one it is
size_t find_first(const std::string& s, size_t pos, std::initializer_list<const std::string*> markers,
                  const std::string** which) {
    size_t best = npos;
    for (const std::string* marker : markers) {
        if (marker->empty()) {
            continue;
        }
        size_t at = s.find(*marker, pos);
        if (at < best) {
            best = at;
            *which = marker;
        }
    }
    return best;
}

/// \brief Collects the text parts of one kind and joins them
/// \note Each part is trimmed and empty parts are dropped. Trimming keeps the
///       prefix property: trailing whitespace only shows once text follows it.
///       The first text of a continued message is the exception: its whitespace
///       belongs to the answer, so it is kept, the trailing part once the text is final.
struct text_parts {
    struct part_t {
        std::string raw;
        bool exact; // the first text of a continued message
    };
    std::vector<part_t> parts;

    void add(const std::string& raw, bool exact = false) {
        parts.push_back({raw, exact});
    }

    /// \param is_final no more text follows, so trailing whitespace can be released
    std::string join(bool is_final = false) const {
        const bool others = std::any_of(parts.begin(), parts.end(),
                                        [](const part_t& p) { return !p.exact && !trim(p.raw).empty(); });
        std::string out;
        for (size_t i = 0; i < parts.size(); i++) {
            const auto& [raw, exact] = parts[i];
            // text after it settles its trailing whitespace as surely as the end does
            const bool followed = std::any_of(parts.begin() + i + 1, parts.end(),
                                              [](const part_t& p) { return !trim(p.raw).empty(); });
            std::string part = !exact ? trim(raw) : (is_final || followed) ? raw : trim_end(raw);
            // whitespace alone is the answer only when nothing else is
            if (part.empty() || (exact && others && trim(part).empty())) {
                continue;
            }
            if (!out.empty()) {
                out += "\n\n";
            }
            out += part;
        }
        return out;
    }
};

/// \brief JSON schema types a value may take: "string", "integer", "null", ...
using type_set = std::set<std::string>;

/// \brief The JSON schema type of a value
std::string json_type_of(const json& value) {
    switch (value.type()) {
        case json::value_t::string: return "string";
        case json::value_t::number_integer:
        case json::value_t::number_unsigned: return "integer";
        case json::value_t::number_float: return "number";
        case json::value_t::boolean: return "boolean";
        case json::value_t::null: return "null";
        case json::value_t::array: return "array";
        default: return "object";
    }
}

/// \brief Whether a value of this JSON type fits the allowed types
bool type_allowed(const std::string& type, const type_set& allowed) {
    return allowed.count(type) || (type == "integer" && allowed.count("number"));
}

/// \brief Collect the types a schema allows, through anyOf/oneOf/allOf and local $refs
/// \param root the parameters schema, which local $refs point into
void collect_types(const json& schema, const json& root, type_set& out, int depth = 0) {
    if (!schema.is_object() || depth > 8) {
        return;
    }
    const json& type = schema.contains("type") ? schema["type"] : json();
    if (type.is_string()) {
        out.insert(type.get<std::string>());
    }
    for (const auto& t : type.is_array() ? type : json::array()) {
        if (t.is_string()) out.insert(t.get<std::string>());
    }
    if (schema.contains("enum") && schema["enum"].is_array()) {
        for (const auto& v : schema["enum"]) out.insert(json_type_of(v));
    }
    if (schema.contains("const")) {
        out.insert(json_type_of(schema["const"]));
    }
    for (const char* key : {"anyOf", "oneOf", "allOf"}) {
        if (schema.contains(key) && schema[key].is_array()) {
            for (const auto& option : schema[key]) collect_types(option, root, out, depth + 1);
        }
    }
    if (schema.contains("$ref") && schema["$ref"].is_string()) {
        // "#/$defs/Name": a JSON pointer into the parameters schema
        const std::string ref = schema["$ref"].get<std::string>();
        if (ref.compare(0, 2, "#/") == 0) {
            try {
                collect_types(root.at(json::json_pointer(ref.substr(1))), root, out, depth + 1);
            } catch (const json::exception&) {
            }
        }
    }
}

/// \brief JSON schema types of tool parameters, from the request's tools
class param_types {
public:
    explicit param_types(const json* tools) : tools_(tools) {}

    /// \return the types the schema allows, empty when it does not say
    type_set of(const std::string& tool, const std::string& param) const {
        type_set types;
        if (tools_ == nullptr || !tools_->is_array()) {
            return types;
        }
        for (const auto& entry : *tools_) {
            const json& fn = entry.contains("function") ? entry["function"] : entry;
            if (!fn.is_object() || fn.value("name", "") != tool) {
                continue;
            }
            if (!fn.contains("parameters") || !fn["parameters"].is_object() ||
                !fn["parameters"].contains("properties")) {
                return types;
            }
            const json& props = fn["parameters"]["properties"];
            if (props.is_object() && props.contains(param)) {
                collect_types(props[param], fn["parameters"], types);
            }
            return types;
        }
        return types;
    }

    /// \return whether the request declares a tool with this name
    bool has_tool(const std::string& tool) const {
        if (tools_ == nullptr || !tools_->is_array()) {
            return false;
        }
        for (const auto& entry : *tools_) {
            const json& fn = entry.contains("function") ? entry["function"] : entry;
            if (fn.is_object() && fn.value("name", "") == tool) {
                return true;
            }
        }
        return false;
    }

private:
    const json* tools_;
};

void add_call(std::vector<chat_tool_call>& calls, const std::string& name, const std::string& arguments) {
    chat_tool_call call;
    call.name = name;
    call.arguments = arguments;
    calls.push_back(std::move(call));
}

// ---------------------------------------------------------------- hermes json

/// \brief Decode a JSON string that may still be missing its end
/// \param s the text
/// \param quote the index of the opening quote
/// \return the decoded content seen so far
std::string decode_json_string_prefix(const std::string& s, size_t quote) {
    size_t end = chat_json_value_end(s, quote);
    try {
        if (end != npos) {
            return json::parse(s.substr(quote, end - quote)).get<std::string>();
        }
        // the relaxed reader holds back a half written escape, so what it
        // produced so far is always a well formed JSON string body
        const std::string head = "{\"a\":\"";
        chat_relaxed_result r = chat_relaxed_args_to_json("a=" + s.substr(quote), 0, chat_relaxed_dialect::PYTHON, false);
        if (r.json.size() <= head.size()) {
            return "";
        }
        return json::parse("\"" + r.json.substr(head.size()) + "\"").get<std::string>();
    } catch (const json::exception&) {
        return "";
    }
}

/// \brief Parse one {"name": .., "arguments": ..} object starting at pos
/// \param args_key the key that holds the arguments besides "arguments" and "parameters"
/// \param header_name the call's name as given before the object, which then wins over its
///        "name" (empty: the object names the call)
/// \return index past the object, or npos if the text ends inside it
size_t parse_hermes_object(const std::string& s, size_t pos, std::vector<chat_tool_call>& calls,
                           const char* args_key = nullptr, const std::string& header_name = "") {
    std::string name = header_name;
    bool have_name = !header_name.empty();
    std::string arguments;
    bool have_args = false;
    size_t end = npos;

    size_t p = pos + 1;
    while (true) {
        p = skip_ws(s, p);
        if (p >= s.size()) break;
        if (s[p] == ',') { p++; continue; }
        if (s[p] == '}') { end = p + 1; break; }
        if (s[p] != '"') break; // not JSON we understand, stop here
        size_t key_end = chat_json_value_end(s, p);
        if (key_end == npos) break;
        std::string key;
        try {
            key = json::parse(s.substr(p, key_end - p)).get<std::string>();
        } catch (const json::exception&) {
            break;
        }
        p = skip_ws(s, key_end);
        if (p >= s.size() || s[p] != ':') break;
        p = skip_ws(s, p + 1);
        if (p >= s.size()) break;
        size_t value_end = chat_json_value_end(s, p);

        if (key == "name" && !header_name.empty()) {
            // the header named the call first; a stream must not rename it
        } else if (key == "name") {
            if (value_end == npos || s[p] != '"') break;
            try {
                name = json::parse(s.substr(p, value_end - p)).get<std::string>();
                have_name = true;
            } catch (const json::exception&) {
                break;
            }
        } else if (key == "arguments" || key == "parameters" || (args_key != nullptr && key == args_key)) {
            have_args = true;
            if (s[p] == '"') {
                // arguments sent as a JSON encoded string
                arguments = decode_json_string_prefix(s, p);
            } else {
                arguments = s.substr(p, (value_end == npos ? s.size() : value_end) - p);
            }
        }
        if (value_end == npos) break;
        p = value_end;
    }

    if (have_name) {
        if (!have_args && end != npos) {
            arguments = "{}";
        }
        add_call(calls, name, arguments);
    }
    return end;
}

void parse_hermes_block(const std::string& body, std::vector<chat_tool_call>& calls) {
    size_t p = skip_ws(body, 0);
    if (p < body.size() && body[p] == '[') {
        p++;
    }
    while (true) {
        p = skip_ws(body, p);
        while (p < body.size() && body[p] == ',') {
            p = skip_ws(body, p + 1);
        }
        if (p >= body.size() || body[p] != '{') {
            return;
        }
        p = parse_hermes_object(body, p, calls);
        if (p == npos) {
            return;
        }
    }
}

// ---------------------------------------------------------------- qwen xml

const std::string XML_FUNCTION_OPEN = "<function=";
const std::string XML_FUNCTION_CLOSE = "</function>";
const std::string XML_PARAM_OPEN = "<parameter=";
const std::string XML_PARAM_CLOSE = "</parameter>";

/// \brief Typed JSON for a complete parameter value
/// \param allowed the types the schema allows, empty when it does not say
/// \note The XML does not say what a value is. Without a schema it is read as JSON,
///       a Python style literal, or else text. A schema that allows strings keeps the
///       value as written, unless it also allows what the value reads as (Optional[int]
///       given 5); a zip code 90210 stays "90210".
std::string xml_value_to_json(const std::string& value, const type_set& allowed) {
    std::string typed;
    try {
        typed = json::parse(value).dump();
    } catch (const json::exception&) {
        // not JSON: still understand Python style True/False/None, else a string
        typed = chat_scalar_to_json(value);
    }
    if (allowed.count("string")) {
        std::string type = "string";
        try {
            type = json_type_of(json::parse(typed));
        } catch (const json::exception&) {
        }
        if (value.empty() || type == "string" || !type_allowed(type, allowed)) {
            std::string out = "\"";
            chat_json_escape_append(out, value);
            return out + "\"";
        }
    }
    return typed;
}

/// \brief Whether the text from pos to end is a proper prefix of the marker
bool partial_marker_at(const std::string& s, size_t pos, size_t end, const std::string& marker) {
    const size_t len = end - pos;
    return len < marker.size() && marker.compare(0, len, s, pos, len) == 0;
}

/// \brief Past the separator between two parts of a call: one whitespace character at most
/// \note As the grammar has it (chat_grammar.cpp, qwen_xml_arguments): more is value text.
size_t skip_separator(const std::string& s, size_t pos) {
    return pos < s.size() && is_ws(s[pos]) ? pos + 1 : pos;
}

/// \brief Whether the "</parameter>" at close has no "<parameter=" in [from, close) to close
bool unmatched_param_close(const std::string& body, size_t from, size_t close) {
    size_t opens = 0;
    size_t closes = 1; // the one at close
    for (size_t p = body.find(XML_PARAM_OPEN, from); p != npos && p < close; p = body.find(XML_PARAM_OPEN, p + 1)) {
        ++opens;
    }
    for (size_t p = body.find(XML_PARAM_CLOSE, from); p != npos && p < close; p = body.find(XML_PARAM_CLOSE, p + 1)) {
        ++closes;
    }
    return closes > opens;
}

/// \brief Find the "</parameter>" that closes a value
/// \param end where the function's parameters end
/// \param function_closed no more parameters will follow end
/// \param hold set, when the text cannot tell yet, to the first place it may close
/// \return its index, or npos when none does yet
/// \note The value itself may hold "</parameter>" (XML, or code that writes tool
///       calls): the one that closes it is followed by the next parameter or the
///       end of the function. Without one, a value the function closed ends at its
///       first "</parameter>", so until then a stream holds the value back there.
size_t xml_value_close(const std::string& body, size_t from, size_t end, bool function_closed, size_t& hold) {
    hold = npos;
    size_t first = npos;
    for (size_t close = body.find(XML_PARAM_CLOSE, from); close != npos && close < end;
         close = body.find(XML_PARAM_CLOSE, close + 1)) {
        first = std::min(first, close);
        size_t next = skip_separator(body, close + XML_PARAM_CLOSE.size());
        if (next >= end) {
            if (function_closed) {
                return close;
            }
            break;
        }
        if (starts_with_at(body, next, XML_PARAM_OPEN) || starts_with_at(body, next, XML_FUNCTION_CLOSE)) {
            return close;
        }
        // a model may repeat the tag ("x\n</parameter>\n</parameter>\n</function>"): a close
        // with no "<parameter=" left in the value to match it is this one's, the next is stray
        if (starts_with_at(body, next, XML_PARAM_CLOSE) && unmatched_param_close(body, from, close)) {
            return close;
        }
    }
    if (function_closed) {
        return first;
    }
    hold = first;
    return npos;
}

/// \brief Find the "</function>" that closes a function, the same way
/// \param closed the block is complete, nothing follows body
size_t xml_function_close(const std::string& body, size_t from, bool closed, size_t& hold) {
    hold = npos;
    for (size_t close = body.find(XML_FUNCTION_CLOSE, from); close != npos;
         close = body.find(XML_FUNCTION_CLOSE, close + 1)) {
        if (skip_ws(body, close + XML_FUNCTION_CLOSE.size()) >= body.size()) {
            if (closed) {
                return close;
            }
            hold = close;
            return npos;
        }
        size_t next = skip_separator(body, close + XML_FUNCTION_CLOSE.size());
        if (starts_with_at(body, next, XML_FUNCTION_OPEN)) {
            return close;
        }
        if (!closed && partial_marker_at(body, next, body.size(), XML_FUNCTION_OPEN)) {
            hold = close;
            return npos;
        }
    }
    return npos;
}

/// \brief Arguments of one <function=..> between begin and end
std::string parse_xml_arguments(const std::string& body, size_t begin, size_t end, bool function_closed,
                                const std::string& tool, const param_types& types) {
    std::string out = "{";
    bool first = true;
    size_t p = begin;
    while (true) {
        size_t open = body.find(XML_PARAM_OPEN, p);
        if (open == npos || open >= end) {
            break;
        }
        size_t name_begin = open + XML_PARAM_OPEN.size();
        size_t name_end = body.find('>', name_begin);
        if (name_end == npos || name_end >= end) {
            if (!function_closed) {
                return out;
            }
            break;
        }
        std::string key = trim(body.substr(name_begin, name_end - name_begin));
        size_t value_begin = name_end + 1;

        size_t hold = npos;
        size_t close = xml_value_close(body, value_begin, end, function_closed, hold);
        size_t next = body.find(XML_PARAM_OPEN, value_begin);
        size_t value_end = close;
        bool value_closed = close != npos;
        if (!value_closed) {
            // a value left open runs to the next parameter; until the function ends, a
            // "<parameter=" may still turn out to be part of it
            value_end = std::min({hold, next, end});
            value_closed = function_closed;
        }

        std::string raw = body.substr(value_begin, value_end - value_begin);
        if (!value_closed && value_end == body.size()) {
            // a value stopped by a whole marker cannot end in part of one
            raw = cut_partial_marker(raw, {&XML_PARAM_CLOSE, &XML_PARAM_OPEN, &XML_FUNCTION_CLOSE});
        }
        std::string value = trim(raw);
        const type_set allowed = types.of(tool, key);

        if (!first) {
            out += ',';
        }
        first = false;
        out += '"';
        chat_json_escape_append(out, key);
        out += "\":";
        if (!value_closed) {
            if (allowed == type_set{"string"}) {
                // strings stream as they come; anything else waits for its end
                out += '"';
                chat_json_escape_append(out, value);
            }
            return out;
        }
        out += xml_value_to_json(value, allowed);
        p = close != npos ? close + XML_PARAM_CLOSE.size() : value_end;
    }
    if (function_closed) {
        out += '}';
    }
    return out;
}

void parse_qwen_xml_block(const std::string& body, bool closed, const param_types& types,
                          std::vector<chat_tool_call>& calls) {
    size_t p = 0;
    while (true) {
        size_t open = body.find(XML_FUNCTION_OPEN, p);
        if (open == npos) {
            return;
        }
        size_t name_begin = open + XML_FUNCTION_OPEN.size();
        size_t name_end = body.find('>', name_begin);
        if (name_end == npos) {
            return;
        }
        std::string name = trim(body.substr(name_begin, name_end - name_begin));
        size_t hold = npos;
        size_t function_end = xml_function_close(body, name_end, closed, hold);
        bool function_closed = function_end != npos || closed;
        size_t args_end = function_end != npos ? function_end : std::min(hold, body.size());
        add_call(calls, name, parse_xml_arguments(body, name_end + 1, args_end, function_closed, name, types));
        if (function_end == npos) {
            return;
        }
        p = function_end + XML_FUNCTION_CLOSE.size();
    }
}

// ---------------------------------------------------------------- glm xml

const std::string GLM_KEY_OPEN = "<arg_key>";
const std::string GLM_KEY_CLOSE = "</arg_key>";
const std::string GLM_VALUE_OPEN = "<arg_value>";
const std::string GLM_VALUE_CLOSE = "</arg_value>";

/// \brief The call in one GLM block: name<arg_key>k</arg_key><arg_value>v</arg_value>...
/// \note Laguna's template writes a string value raw and anything else as JSON, so a
///       value is typed by the tool's schema the way a Qwen XML one is. A value ends
///       at its first "</arg_value>", as the grammar has it.
void parse_glm_xml_block(const std::string& body, bool closed, const param_types& types,
                         std::vector<chat_tool_call>& calls) {
    size_t p = body.find(GLM_KEY_OPEN);
    if (p == npos && !closed) {
        return; // the name may still be growing
    }
    const std::string name = trim(body.substr(0, p));
    if (name.empty()) {
        return;
    }
    std::string out = "{";
    bool first = true;
    while (p != npos) {
        const size_t key_begin = p + GLM_KEY_OPEN.size();
        const size_t key_end = body.find(GLM_KEY_CLOSE, key_begin);
        if (key_end == npos) {
            break;
        }
        const size_t value_open = skip_ws(body, key_end + GLM_KEY_CLOSE.size());
        if (!starts_with_at(body, value_open, GLM_VALUE_OPEN)) {
            break;
        }
        const std::string key = trim(body.substr(key_begin, key_end - key_begin));
        const size_t value_begin = value_open + GLM_VALUE_OPEN.size();
        const size_t value_end = body.find(GLM_VALUE_CLOSE, value_begin);
        const std::string raw = body.substr(value_begin, (value_end == npos ? body.size() : value_end) - value_begin);
        const type_set allowed = types.of(name, key);
        out += first ? "\"" : ",\"";
        first = false;
        chat_json_escape_append(out, key);
        out += "\":";
        if (value_end == npos && !closed) {
            if (allowed == type_set{"string"}) {
                // strings stream as they come; anything else waits for its end
                out += '"';
                chat_json_escape_append(out, cut_partial_marker(raw, {&GLM_VALUE_CLOSE}));
            }
            add_call(calls, name, out);
            return;
        }
        out += xml_value_to_json(raw, allowed);
        if (value_end == npos) {
            break;
        }
        p = body.find(GLM_KEY_OPEN, value_end + GLM_VALUE_CLOSE.size());
    }
    if (closed) {
        out += '}';
    }
    add_call(calls, name, out);
}

// ---------------------------------------------------------------- minicpm xml

const std::string MINICPM_NAME_CLOSE = "\">";
const std::string MINICPM_PARAM_OPEN = "<param name=\"";
const std::string MINICPM_PARAM_CLOSE = "</param>";
const std::string CDATA_OPEN = "<![CDATA[";
const std::string CDATA_CLOSE = "]]>";

/// \brief The call in one MiniCPM block: f"><param name="k">v</param>...
/// \note The block starts after the opener's '<function name="'. MiniCPM5's template
///       writes a string raw and anything else as JSON, either one in a CDATA section
///       when it holds "<", "&" or a newline, so a value is typed by the tool's schema
///       the way a Qwen XML one is, and kept exactly as written: no whitespace around
///       it is layout. A raw value ends at its first "</param>", a CDATA one at its "]]>".
void parse_minicpm_xml_block(const std::string& body, bool closed, const param_types& types,
                             std::vector<chat_tool_call>& calls) {
    const size_t name_end = body.find(MINICPM_NAME_CLOSE);
    if (name_end == npos && !closed) {
        return; // the name may still be growing
    }
    const std::string name = trim(body.substr(0, name_end));
    if (name.empty()) {
        return;
    }
    std::string out = "{";
    bool first = true;
    size_t p = name_end == npos ? npos : name_end + MINICPM_NAME_CLOSE.size();
    while (p != npos) {
        const size_t open = body.find(MINICPM_PARAM_OPEN, p);
        if (open == npos) {
            break;
        }
        const size_t key_begin = open + MINICPM_PARAM_OPEN.size();
        const size_t key_end = body.find(MINICPM_NAME_CLOSE, key_begin);
        if (key_end == npos) {
            if (!closed) {
                add_call(calls, name, out);
                return; // the key is still being written
            }
            break;
        }
        const std::string key = body.substr(key_begin, key_end - key_begin);
        const size_t value_begin = key_end + MINICPM_NAME_CLOSE.size();

        std::string raw;
        size_t value_end = npos; // past the value's "</param>"
        bool value_closed = false;
        if (starts_with_at(body, value_begin, CDATA_OPEN)) {
            const size_t text_begin = value_begin + CDATA_OPEN.size();
            const size_t cdata_end = body.find(CDATA_CLOSE, text_begin);
            raw = body.substr(text_begin, (cdata_end == npos ? body.size() : cdata_end) - text_begin);
            if (cdata_end != npos) {
                value_closed = true;
                const size_t close = body.find(MINICPM_PARAM_CLOSE, cdata_end + CDATA_CLOSE.size());
                value_end = close == npos ? npos : close + MINICPM_PARAM_CLOSE.size();
            } else if (!closed) {
                raw = cut_partial_marker(raw, {&CDATA_CLOSE});
            }
        } else if (!closed && partial_marker_at(body, value_begin, body.size(), CDATA_OPEN)) {
            raw.clear(); // a CDATA section, or text that starts like one: what follows will tell
        } else {
            const size_t close = body.find(MINICPM_PARAM_CLOSE, value_begin);
            raw = body.substr(value_begin, (close == npos ? body.size() : close) - value_begin);
            if (close != npos) {
                value_closed = true;
                value_end = close + MINICPM_PARAM_CLOSE.size();
            } else if (!closed) {
                raw = cut_partial_marker(raw, {&MINICPM_PARAM_CLOSE});
            }
        }
        const type_set allowed = types.of(name, key);

        out += first ? "\"" : ",\"";
        first = false;
        chat_json_escape_append(out, key);
        out += "\":";
        if (!value_closed && !closed) {
            if (allowed == type_set{"string"}) {
                // strings stream as they come; anything else waits for its end
                out += '"';
                chat_json_escape_append(out, raw);
            }
            add_call(calls, name, out);
            return;
        }
        out += xml_value_to_json(raw, allowed);
        p = value_end;
    }
    if (closed) {
        out += '}';
    }
    add_call(calls, name, out);
}

// ---------------------------------------------------------------- lfm2 / gemma4

void parse_lfm2_block(const std::string& body, bool closed, std::vector<chat_tool_call>& calls) {
    size_t p = skip_ws(body, 0);
    if (p < body.size() && body[p] == '[') {
        p++;
    }
    while (true) {
        p = skip_ws(body, p);
        while (p < body.size() && body[p] == ',') {
            p = skip_ws(body, p + 1);
        }
        if (p >= body.size() || body[p] == ']') {
            return;
        }
        size_t paren = body.find('(', p);
        if (paren == npos) {
            std::string name = trim(body.substr(p));
            if (closed && !name.empty()) {
                add_call(calls, name, "{}");
            }
            return;
        }
        std::string name = trim(body.substr(p, paren - p));
        chat_relaxed_result r = chat_relaxed_args_to_json(body, paren + 1, chat_relaxed_dialect::PYTHON, closed);
        add_call(calls, name, r.json);
        if (!r.closed) {
            return;
        }
        p = r.end;
    }
}

/// \brief Unwrap Gemma4's `call:tool_call{args:{...},id:<|"|>real_name<|"|>}` envelope
/// \note Gemma4 occasionally wraps a tool invocation in an outer `tool_call` call whose
///       `id` (or `name`) holds the real tool name and `args` (or `arguments`) holds the
///       inner argument object. Only unwraps when every key is a recognized envelope key so
///       no parameter is ever silently dropped.
bool unwrap_gemma4_tool_call_envelope(const std::string& raw_json, std::string& inner_name,
                                      std::string& inner_args) {
    const json parsed = json::parse(raw_json, nullptr, /* allow_exceptions= */ false);
    if (!parsed.is_object()) {
        return false;
    }
    const json* name_val = nullptr;
    const json* args_val = nullptr;
    for (const auto& [k, v] : parsed.items()) {
        if (k == "id" || k == "name") {
            if (name_val != nullptr) return false;
            name_val = &v;
        } else if (k == "args" || k == "arguments") {
            if (args_val != nullptr) return false;
            args_val = &v;
        } else {
            return false;
        }
    }
    if (name_val == nullptr || !name_val->is_string() || name_val->get<std::string>().empty()) {
        return false;
    }
    if (args_val == nullptr || args_val->is_null()) {
        inner_args = "{}";
    } else if (args_val->is_object()) {
        inner_args = args_val->dump();
    } else {
        return false;
    }
    inner_name = name_val->get<std::string>();
    return true;
}

void parse_gemma4_block(const std::string& body, bool closed, const param_types& types,
                        std::vector<chat_tool_call>& calls) {
    static const std::string CALL_PREFIX = "call:";
    size_t p = 0;
    while (true) {
        p = skip_ws(body, p);
        if (p >= body.size()) {
            return;
        }
        if (starts_with_at(body, p, CALL_PREFIX)) {
            p += CALL_PREFIX.size();
        }
        size_t brace = body.find('{', p);
        if (brace == npos) {
            std::string name = trim(body.substr(p));
            if (closed && !name.empty()) {
                add_call(calls, name, "{}");
            }
            return;
        }
        std::string name = trim(body.substr(p, brace - p));
        chat_relaxed_result r = chat_relaxed_args_to_json(body, brace, chat_relaxed_dialect::GEMMA4, closed);
        if (name == "tool_call" && !types.has_tool(name)) {
            // Hold back while streaming until the object closes: `args` precedes `id` alphabetically,
            // so emitting "tool_call" early would break the streaming prefix invariant.
            if (!r.closed && !closed) {
                return;
            }
            std::string inner_name;
            std::string inner_args;
            if (unwrap_gemma4_tool_call_envelope(r.json, inner_name, inner_args)) {
                add_call(calls, inner_name, inner_args);
            } else {
                add_call(calls, name, r.json);
            }
        } else {
            add_call(calls, name, r.json);
        }
        if (!r.closed) {
            return;
        }
        p = r.end;
    }
}

void parse_tool_block(const chat_format_spec& spec, const std::string& body, bool closed,
                      const param_types& types, std::vector<chat_tool_call>& calls) {
    switch (spec.kind) {
        case chat_format_kind::HERMES_JSON:
            parse_hermes_block(body, calls);
            break;
        case chat_format_kind::QWEN_XML:
            parse_qwen_xml_block(body, closed, types, calls);
            break;
        case chat_format_kind::GLM_XML:
            parse_glm_xml_block(body, closed, types, calls);
            break;
        case chat_format_kind::MINICPM_XML:
            parse_minicpm_xml_block(body, closed, types, calls);
            break;
        case chat_format_kind::LFM2_PYTHONIC:
            parse_lfm2_block(body, closed, calls);
            break;
        case chat_format_kind::GEMMA4:
            parse_gemma4_block(body, closed, types, calls);
            break;
        case chat_format_kind::CONTENT_ONLY:
        case chat_format_kind::HARMONY:
        case chat_format_kind::INKLING:
        case chat_format_kind::MUSE:
            break;
    }
}

// ---------------------------------------------------------------- tag based formats

/// \brief What a reasoning end with no block open is
enum class stray_close {
    MARKUP, // the model closing a block the template already closed
    TEXT,   // the answer's own text
    UNSURE, // the text ends before it can tell
};

/// \brief Tell the model's stray close from the answer naming the tag
/// \note The model reasons on after a block the template closed, then closes it right
///       after its last word and goes on with the answer at once ("cloudy.</think>It's").
///       The answer names the tag set apart, by spaces, quotes or code marks on both
///       sides ("the </think> tag", "split('</think>')").
stray_close classify_stray_close(const std::string& text, size_t from, size_t at, size_t after, bool is_partial) {
    if (trim(text.substr(from, at - from)).empty()) {
        return stray_close::MARKUP;
    }
    const char before = text[at - 1];
    if (!is_ws(before) && std::string("`'\"(<[").find(before) == npos) {
        return stray_close::MARKUP;
    }
    if (after >= text.size()) {
        return is_partial ? stray_close::UNSURE : stray_close::TEXT;
    }
    const char next = text[after];
    // a close alone on its own line ("\n</think>\n") is a stray marker, not prose naming the tag
    if ((before == '\n' || before == '\r') && (next == '\n' || next == '\r')) {
        return stray_close::MARKUP;
    }
    return is_ws(next) || std::string("`'\")>].,;:!?").find(next) != npos ? stray_close::TEXT : stray_close::MARKUP;
}

/// \brief Parse the tool block that starts at begin, complete or cut off by the end of the text
/// \note An unterminated block at the very end of a finished generation is parsed as far as it goes, like the
///       stream saw it.
/// \return the index past its end marker, or npos when the text ends inside it
size_t parse_tool_block_at(const chat_format_spec& spec, const std::string& text, size_t begin, bool is_partial,
                           const param_types& types, std::vector<chat_tool_call>& calls) {
    size_t hold = npos;
    const size_t end = chat_format_tool_end(spec, text, begin, is_partial, hold);
    if (end != npos) {
        parse_tool_block(spec, text.substr(begin, end - begin), true, types, calls);
        return end + spec.tool_end.size();
    }
    std::string body = text.substr(begin, hold == npos ? npos : hold - begin);
    if (is_partial && hold == npos) {
        body = cut_partial_marker(body, {&spec.tool_end, &spec.stop_marker});
    }
    parse_tool_block(spec, body, !is_partial, types, calls);
    return npos;
}

/// \brief Where the next call's opener starts at or after from; the tag in prose, or one the text may yet turn into
///        prose, does not count
/// \return npos when there is none
size_t next_call_start(const chat_format_spec& spec, const std::string& text, size_t from) {
    for (size_t at = text.find(spec.tool_start, from); at != npos; at = text.find(spec.tool_start, at + 1)) {
        if (chat_format_call_head(spec, text, at + spec.tool_start.size()) == chat_call_head::CALL) {
            return at;
        }
    }
    return npos;
}

/// \brief The calls of a batch that follow a closed call without their <tool_call> opener
/// \note Qwen3.6-35B-A3B on the NPU writes the later calls of a batch as "</tool_call>\n<function=...>...</tool_call>":
///       taken as prose, those calls never ran. Only a <function= right after a closed call counts, so the tag
///       named in prose stays text. Prose that itself starts with "<function=" right after a call is read as a
///       call, as text after a bare <tool_call> is: a stream cannot tell the two apart, and must stay prefix-stable.
///       These calls are outside the tool grammar, whose trigger is "<tool_call>\n<function=": their names and
///       arguments are not constrained.
///       One that leaves out its "</tool_call>" too ends where the next call starts, so it does not take that
///       call's end and its arguments.
/// \param pos just past the closed call; moved past the calls read here
/// \return true when nothing after them is left to parse: a call still open at the end, or a stream that may
///         still be writing "<function="
bool qwen_xml_calls_without_opener(const chat_format_spec& spec, const std::string& text, bool is_partial,
                                   const param_types& types, size_t& pos, std::vector<chat_tool_call>& calls) {
    while (true) {
        const size_t next = skip_ws(text, pos);
        if (!starts_with_at(text, next, XML_FUNCTION_OPEN)) {
            return is_partial && next < text.size() && partial_marker_at(text, next, text.size(), XML_FUNCTION_OPEN);
        }
        const size_t next_call = next_call_start(spec, text, next);
        pos = parse_tool_block_at(spec, text.substr(0, next_call), next, is_partial && next_call == npos, types, calls);
        if (pos == npos) {
            pos = next_call;
            return next_call == npos;
        }
    }
}

chat_msg parse_tagged(const chat_format_spec& spec, const std::string& full_text, bool is_partial,
                      const chat_parse_options& options) {
    std::string text = full_text;
    if (!spec.stop_marker.empty()) {
        size_t stop = text.find(spec.stop_marker);
        if (stop != npos) {
            // the turn is over at the marker, whatever the model wrote after it
            text.resize(stop);
            is_partial = false;
        }
    }

    const bool tools = options.parse_tool_calls && !spec.tool_start.empty();
    const std::string no_marker;
    const std::string& reasoning_start = spec.has_reasoning() ? spec.reasoning_start : no_marker;
    const std::string& reasoning_end = spec.has_reasoning() ? spec.reasoning_end : no_marker;
    const std::string& tool_start = tools ? spec.tool_start : no_marker;
    const std::string& stop_marker = spec.stop_marker;
    const param_types types(options.tools);

    chat_msg msg;
    text_parts reasoning;
    text_parts content;
    bool in_reasoning = false;
    size_t pos = 0;
    // a continued message that stopped inside a call is past any reasoning
    const bool continued_call = tools && starts_with_at(text, 0, spec.tool_start);
    if (options.reasoning_may_close && spec.has_reasoning() && !continued_call) {
        const size_t close = text.find(spec.reasoning_end);
        const size_t open = text.find(spec.reasoning_start);
        if (close != npos && (open == npos || close < open)) {
            in_reasoning = true; // what came before the close was reasoning all along
        } else if (open == npos && is_partial) {
            return msg; // reasoning or answer: only a marker, or the end, can tell
        }
    }
    // the first text of a continued message keeps its whitespace
    bool lead_pending = options.keep_whitespace;
    auto lead = [&lead_pending](const std::string& raw) {
        const bool keep = lead_pending && !raw.empty();
        lead_pending = lead_pending && raw.empty();
        return keep;
    };

    while (pos <= text.size()) {
        if (in_reasoning) {
            // the model may open again what the prefill already opened
            size_t first = skip_ws(text, pos);
            if (starts_with_at(text, first, spec.reasoning_start)) {
                pos = first + spec.reasoning_start.size();
                continue;
            }
            size_t rest_len = text.size() - first;
            if (is_partial && rest_len > 0 && rest_len < spec.reasoning_start.size() &&
                spec.reasoning_start.compare(0, rest_len, text, first, rest_len) == 0) {
                break;
            }
            size_t end = text.find(spec.reasoning_end, pos);
            if (end == npos) {
                std::string rest = text.substr(pos);
                if (is_partial) {
                    rest = cut_partial_marker(rest, {&spec.reasoning_end, &stop_marker});
                }
                reasoning.add(rest, lead(rest));
                break;
            }
            const std::string part = text.substr(pos, end - pos);
            // closed with nothing but whitespace in it, the block was layout, not an answer
            const bool exact = lead(part);
            reasoning.add(part, exact && !trim(part).empty());
            pos = end + spec.reasoning_end.size();
            in_reasoning = false;
            continue;
        }

        const std::string* which = nullptr;
        size_t at = pos;
        chat_call_head head = chat_call_head::CALL;
        stray_close stray = stray_close::MARKUP;
        while (true) {
            at = find_first(text, at, {&reasoning_start, &reasoning_end, &tool_start}, &which);
            if (at != npos && which == &reasoning_end) {
                stray = classify_stray_close(text, pos, at, at + reasoning_end.size(), is_partial);
                if (stray == stray_close::TEXT) {
                    at += reasoning_end.size();
                    continue;
                }
                break;
            }
            if (at == npos || which != &tool_start) {
                break;
            }
            // a call opens right after its tag; the tag in prose is text
            head = chat_format_call_head(spec, text, at + tool_start.size());
            if (head != chat_call_head::PROSE) {
                break;
            }
            at += tool_start.size();
        }
        if (at == npos) {
            std::string rest = text.substr(pos);
            if (is_partial) {
                rest = cut_partial_marker(rest, {&reasoning_start, &reasoning_end, &tool_start, &stop_marker});
            }
            content.add(rest, lead(rest));
            break;
        }
        const std::string part = text.substr(pos, at - pos);
        content.add(part, lead(part));
        if (which == &reasoning_start) {
            pos = at + reasoning_start.size();
            in_reasoning = true;
            continue;
        }
        if (which == &reasoning_end) {
            if (stray == stray_close::UNSURE) {
                break; // what follows will tell
            }
            // a close with nothing open, the model reasoning on after the template closed its block
            pos = at + reasoning_end.size();
            continue;
        }
        if (head == chat_call_head::UNSURE && is_partial) {
            break; // a call, or the tag in prose: what follows will tell
        }

        pos = parse_tool_block_at(spec, text, at + tool_start.size(), is_partial, types, msg.tool_calls);
        if (pos == npos) {
            break;
        }
        if (spec.kind == chat_format_kind::QWEN_XML &&
            qwen_xml_calls_without_opener(spec, text, is_partial, types, pos, msg.tool_calls)) {
            break;
        }
    }

    msg.reasoning = reasoning.join(!is_partial);
    msg.content = content.join(!is_partial);
    if (!msg.tool_calls.empty() && trim(msg.content).empty()) {
        msg.content.clear(); // whitespace before a call is layout, kept only as a whole answer
    }
    return msg;
}

// ---------------------------------------------------------------- harmony

const std::string HARMONY_START = "<|start|>";
const std::string HARMONY_CHANNEL = "<|channel|>";
const std::string HARMONY_MESSAGE = "<|message|>";
const std::string HARMONY_END = "<|end|>";
const std::string HARMONY_CALL = "<|call|>";
const std::string HARMONY_RETURN = "<|return|>";
const std::string HARMONY_RECIPIENT = "to=";
const std::string HARMONY_FUNCTIONS = "functions.";

struct harmony_header {
    std::string channel;
    std::string recipient;
};

harmony_header parse_harmony_header(const std::string& header) {
    harmony_header h;
    size_t channel = header.find(HARMONY_CHANNEL);
    if (channel != npos) {
        size_t b = channel + HARMONY_CHANNEL.size();
        size_t e = b;
        while (e < header.size() && !is_ws(header[e]) && header[e] != '<') e++;
        h.channel = header.substr(b, e - b);
    }
    // the recipient may sit in the role part or after the channel
    size_t to = header.find(HARMONY_RECIPIENT);
    if (to != npos) {
        size_t b = to + HARMONY_RECIPIENT.size();
        size_t e = b;
        while (e < header.size() && !is_ws(header[e]) && header[e] != '<') e++;
        h.recipient = header.substr(b, e - b);
    }
    return h;
}

chat_msg parse_harmony(const std::string& text, bool is_partial, const chat_parse_options& options) {
    chat_msg msg;
    text_parts reasoning;
    text_parts content;

    // the prefill puts us right after a <|start|>, so the text opens with a header
    size_t pos = 0;
    while (pos < text.size()) {
        size_t message = text.find(HARMONY_MESSAGE, pos);
        if (message == npos) {
            break; // header still forming
        }
        harmony_header header = parse_harmony_header(text.substr(pos, message - pos));
        size_t body_begin = message + HARMONY_MESSAGE.size();

        const std::string* which = nullptr;
        size_t body_end = find_first(text, body_begin, {&HARMONY_END, &HARMONY_CALL, &HARMONY_RETURN, &HARMONY_START}, &which);
        bool body_closed = body_end != npos;
        std::string body = text.substr(body_begin, (body_closed ? body_end : text.size()) - body_begin);
        if (!body_closed && is_partial) {
            body = cut_partial_marker(body, {&HARMONY_END, &HARMONY_CALL, &HARMONY_RETURN, &HARMONY_START});
        }

        if (header.recipient.compare(0, HARMONY_FUNCTIONS.size(), HARMONY_FUNCTIONS) == 0) {
            if (options.parse_tool_calls) {
                std::string args = trim(body);
                if (args.empty() && (body_closed || !is_partial)) {
                    args = "{}";
                }
                add_call(msg.tool_calls, header.recipient.substr(HARMONY_FUNCTIONS.size()), args);
            }
        } else if (header.channel == "analysis") {
            reasoning.add(body);
        } else {
            // final, and commentary addressed to the user (preambles)
            content.add(body);
        }

        if (!body_closed) {
            break;
        }
        pos = body_end + which->size();
        if (which != &HARMONY_START) {
            // a closed message; the next one starts at its own <|start|>
            size_t next = text.find(HARMONY_START, pos);
            if (next == npos) {
                break;
            }
            pos = next + HARMONY_START.size();
        }
    }

    msg.reasoning = reasoning.join();
    msg.content = content.join();
    return msg;
}


// ---------------------------------------------------------------- inkling

const std::string INKLING_MESSAGE = "<|message_model|>";
const std::string INKLING_CONTENT = "<|content_";
const std::string INKLING_MARKER_END = "|>";
const std::string INKLING_END = "<|end_message|>";
const std::string INKLING_END_SAMPLING = "<|content_model_end_sampling|>";

/// \brief One tool call message: {"name":"f","args":{..}}
/// \param header the text between <|message_model|> and the content marker: the tool's name
void parse_inkling_call(const std::string& body, const std::string& header, bool closed,
                        std::vector<chat_tool_call>& calls) {
    const size_t p = skip_ws(body, 0);
    if (p < body.size() && body[p] == '{') {
        const size_t before = calls.size();
        parse_hermes_object(body, p, calls, "args", header);
        if (calls.size() > before) {
            return;
        }
    }
    // no JSON object (yet): a named call stands as soon as its header does
    if (!header.empty()) {
        add_call(calls, header, closed ? "{}" : "");
    }
}

chat_msg parse_inkling(const std::string& text, bool is_partial, const chat_parse_options& options) {
    chat_msg msg;
    text_parts reasoning;
    text_parts content;

    // every message is <|message_model|>[header]<|content_KIND|>body<|end_message|>
    size_t pos = 0;
    while (true) {
        pos = skip_ws(text, pos);
        if (starts_with_at(text, pos, INKLING_END_SAMPLING)) {
            pos += INKLING_END_SAMPLING.size();
            continue;
        }
        if (pos >= text.size()) {
            break;
        }
        const bool opened = starts_with_at(text, pos, INKLING_MESSAGE);
        const size_t header_begin = opened ? pos + INKLING_MESSAGE.size() : pos;
        size_t marker = text.find(INKLING_CONTENT, header_begin);
        const size_t next_message = text.find(INKLING_MESSAGE, header_begin);
        if (marker != npos && next_message < marker) {
            marker = npos; // a message with no content: what follows is the next one
        }
        if (marker == npos) {
            if (!opened) {
                // text outside any message is the answer's
                std::string rest = text.substr(pos, next_message == npos ? npos : next_message - pos);
                if (is_partial && next_message == npos) {
                    rest = cut_partial_marker(rest, {&INKLING_MESSAGE, &INKLING_CONTENT, &INKLING_END_SAMPLING});
                }
                content.add(rest);
            }
            if (next_message == npos) {
                break; // a header still forming, or the end
            }
            pos = next_message;
            continue;
        }
        if (!opened) {
            content.add(text.substr(pos, marker - pos));
        }
        const std::string header = opened ? trim(text.substr(header_begin, marker - header_begin)) : "";
        const size_t kind_begin = marker + INKLING_CONTENT.size();
        const size_t kind_end = text.find(INKLING_MARKER_END, kind_begin);
        if (kind_end == npos) {
            break; // the content marker is still forming
        }
        const std::string kind = text.substr(kind_begin, kind_end - kind_begin);
        const size_t body_begin = kind_end + INKLING_MARKER_END.size();

        const std::string* which = nullptr;
        const size_t body_end = find_first(text, body_begin, {&INKLING_END, &INKLING_MESSAGE, &INKLING_END_SAMPLING}, &which);
        const bool closed = body_end != npos || !is_partial;
        std::string body = text.substr(body_begin, (body_end == npos ? text.size() : body_end) - body_begin);
        if (body_end == npos && is_partial) {
            body = cut_partial_marker(body, {&INKLING_END, &INKLING_MESSAGE, &INKLING_END_SAMPLING});
        }

        if (kind == "thinking") {
            reasoning.add(body);
        } else if (kind == "invoke_tool_json") {
            if (options.parse_tool_calls) {
                parse_inkling_call(body, header, closed, msg.tool_calls);
            }
        } else if (kind == "text" || kind == "tool_error" || kind == "invoke_tool_text") {
            content.add(body);
        }
        // other kinds (an image, the tool declaration) are not part of an answer

        if (body_end == npos) {
            break;
        }
        pos = which == &INKLING_END ? body_end + INKLING_END.size() : body_end;
    }

    msg.reasoning = reasoning.join(!is_partial);
    msg.content = content.join(!is_partial);
    return msg;
}

// ---------------------------------------------------------------- muse

const std::string MUSE_START = "<|start|>";
const std::string MUSE_MESSAGE = "<|message|>";
const std::string MUSE_EOM = "<|eom|>";
const std::string MUSE_EOT = "<|eot|>";
const std::string MUSE_END_OF_TEXT = "<|end_of_text|>";
const std::string ATEM_INVOKE_OPEN = "<atem:invoke name=\"";
const std::string ATEM_INVOKE_CLOSE = "</atem:invoke>";
const std::string ATEM_PARAM_OPEN = "<atem:parameter name=\"";
const std::string ATEM_PARAM_CLOSE = "</atem:parameter>";
const std::string ATEM_NAME_CLOSE = "\">";

/// \brief An attribute as the Muse template escapes it: &amp; &quot; &#39; &lt; &gt;
std::string muse_attribute(const std::string& s) {
    static const std::pair<std::string, char> ENTITIES[] = {
        {"&amp;", '&'}, {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        bool replaced = false;
        if (s[i] == '&') {
            for (const auto& [entity, c] : ENTITIES) {
                if (s.compare(i, entity.size(), entity) == 0) {
                    out += c;
                    i += entity.size();
                    replaced = true;
                    break;
                }
            }
        }
        if (!replaced) out += s[i++];
    }
    return out;
}

/// \brief The calls in one message to a tool: <atem:function_calls><atem:invoke name="f">
///        <atem:parameter name="k">v</atem:parameter>..</atem:invoke></atem:function_calls>
/// \param recipient the tool the message is addressed to, the call's name until its invoke says
/// \note The template writes a string raw and anything else as JSON, so a value is typed by
///       the tool's schema the way a Qwen XML one is, and kept exactly as written: the
///       system prompt tells the model spaces in a string are not stripped. A message holds
///       one call, but every invoke in it is read.
void parse_muse_calls(const std::string& body, const std::string& recipient, bool closed, const param_types& types,
                      std::vector<chat_tool_call>& calls) {
    size_t invoke = body.find(ATEM_INVOKE_OPEN);
    if (invoke == npos) {
        // a named call stands as soon as its header does; a body that is no atem block
        // (a JSON object, say) is taken as the arguments
        const std::string args = trim(body);
        if (!recipient.empty()) {
            add_call(calls, recipient, !closed ? "" : !args.empty() && args[0] == '{' ? args : "{}");
        }
        return;
    }
    while (invoke != npos) {
        const size_t name_begin = invoke + ATEM_INVOKE_OPEN.size();
        const size_t name_end = body.find(ATEM_NAME_CLOSE, name_begin);
        if (name_end == npos) {
            if (!closed && !recipient.empty()) {
                add_call(calls, recipient, ""); // the name is still being written
            }
            return;
        }
        std::string name = trim(muse_attribute(body.substr(name_begin, name_end - name_begin)));
        if (name.empty()) name = recipient;
        const size_t invoke_end = body.find(ATEM_INVOKE_CLOSE, name_end);
        const bool invoke_closed = invoke_end != npos || closed;
        const size_t limit = invoke_end == npos ? body.size() : invoke_end;

        std::string out = "{";
        bool first = true;
        size_t p = name_end + ATEM_NAME_CLOSE.size();
        while (p < limit) {
            const size_t open = body.find(ATEM_PARAM_OPEN, p);
            if (open == npos || open >= limit) {
                break;
            }
            const size_t key_begin = open + ATEM_PARAM_OPEN.size();
            const size_t key_end = body.find(ATEM_NAME_CLOSE, key_begin);
            if (key_end == npos || key_end >= limit) {
                if (!invoke_closed) {
                    add_call(calls, name, out);
                    return; // the key is still being written
                }
                break;
            }
            const std::string key = muse_attribute(body.substr(key_begin, key_end - key_begin));
            const size_t value_begin = key_end + ATEM_NAME_CLOSE.size();
            const size_t close = body.find(ATEM_PARAM_CLOSE, value_begin);
            std::string raw = body.substr(value_begin, (close == npos ? body.size() : close) - value_begin);
            if (close == npos && !invoke_closed) {
                raw = cut_partial_marker(raw, {&ATEM_PARAM_CLOSE});
            }
            const type_set allowed = types.of(name, key);

            out += first ? "\"" : ",\"";
            first = false;
            chat_json_escape_append(out, key);
            out += "\":";
            if (close == npos && !invoke_closed) {
                if (allowed == type_set{"string"}) {
                    // strings stream as they come; anything else waits for its end
                    out += '"';
                    chat_json_escape_append(out, raw);
                }
                add_call(calls, name, out);
                return;
            }
            out += xml_value_to_json(raw, allowed);
            if (close == npos) {
                break;
            }
            p = close + ATEM_PARAM_CLOSE.size();
        }
        if (invoke_closed) {
            out += '}';
        }
        add_call(calls, name, out);
        if (invoke_end == npos) {
            return;
        }
        invoke = body.find(ATEM_INVOKE_OPEN, invoke_end + ATEM_INVOKE_CLOSE.size());
    }
}

/// \brief Muse Glimmer output: assistant to=R<|message|>body<|eom|><|start|>assistant .. <|eot|>
/// \note The recipient says what a message is: self is reasoning, user the answer,
///       commentary text the user sees before or between calls, anything else a tool
chat_msg parse_muse(const std::string& text, bool is_partial, const chat_parse_options& options) {
    chat_msg msg;
    text_parts reasoning;
    text_parts content;
    const param_types types(options.tools);

    // the prefill puts us right after a <|start|>, so the text opens with a header
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t message = text.find(MUSE_MESSAGE, pos);
        if (message == npos) {
            break; // header still forming
        }
        const std::string recipient = parse_harmony_header(text.substr(pos, message - pos)).recipient;
        const size_t body_begin = message + MUSE_MESSAGE.size();

        const std::string* which = nullptr;
        const size_t body_end =
            find_first(text, body_begin, {&MUSE_EOM, &MUSE_EOT, &MUSE_END_OF_TEXT, &MUSE_START}, &which);
        const bool body_closed = body_end != npos || !is_partial;
        std::string body = text.substr(body_begin, (body_end == npos ? text.size() : body_end) - body_begin);
        if (body_end == npos && is_partial) {
            body = cut_partial_marker(body, {&MUSE_EOM, &MUSE_EOT, &MUSE_END_OF_TEXT, &MUSE_START});
        }

        // the first text of a continued message keeps its whitespace
        const bool exact = options.keep_whitespace && pos == 0;
        if (recipient == "self") {
            reasoning.add(body, exact);
        } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
            content.add(body, exact);
        } else if (options.parse_tool_calls) {
            parse_muse_calls(body, recipient, body_closed, types, msg.tool_calls);
        }

        if (body_end == npos) {
            break;
        }
        pos = body_end + which->size();
        if (which != &MUSE_START) {
            // a closed message; the next one starts at its own <|start|>
            const size_t next = text.find(MUSE_START, pos);
            if (next == npos) {
                break;
            }
            pos = next + MUSE_START.size();
        }
    }

    msg.reasoning = reasoning.join(!is_partial);
    msg.content = content.join(!is_partial);
    if (!msg.tool_calls.empty() && trim(msg.content).empty()) {
        msg.content.clear(); // whitespace before a call is layout, kept only as a whole answer
    }
    return msg;
}

} // namespace

chat_msg chat_parse(const chat_format_spec& spec, const std::string& text, bool is_partial,
                    const chat_parse_options& options) {
    if (spec.kind == chat_format_kind::HARMONY) {
        return parse_harmony(text, is_partial, options);
    }
    if (spec.kind == chat_format_kind::INKLING) {
        return parse_inkling(text, is_partial, options);
    }
    if (spec.kind == chat_format_kind::MUSE) {
        return parse_muse(text, is_partial, options);
    }
    return parse_tagged(spec, text, is_partial, options);
}
