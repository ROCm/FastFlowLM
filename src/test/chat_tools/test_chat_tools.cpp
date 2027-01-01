/// \file test_chat_tools.cpp
/// \brief Tool calling without a model: the output parser on what models write, the decoding grammar
///        against the calls the chat templates render, and the constraint a request gets. No NPU needed.
#include "AutoModel/muse_glimmer_media.hpp"
#include "AutoModel/reasoning_effort_levels.hpp"
#include "chat/chat_constraint.hpp"
#include "chat/chat_format.hpp"
#include "chat/chat_gemma4_tools.hpp"
#include "chat/chat_grammar.hpp"
#include "chat/chat_parser.hpp"
#include "chat/positional_tool_results.hpp"
#include "minja/chat-template.hpp"
#include "minja/minja.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);           \
            failures++;                                                             \
        }                                                                           \
    } while (0)

#define CHECK_EQ(actual, expected)                                                  \
    do {                                                                            \
        const std::string a_ = (actual), e_ = (expected);                           \
        if (a_ != e_) {                                                             \
            std::printf("  FAIL %s:%d: %s\n    got:      [%s]\n    expected: [%s]\n", \
                        __FILE__, __LINE__, #actual, a_.c_str(), e_.c_str());       \
            failures++;                                                             \
        }                                                                           \
    } while (0)

using json = nlohmann::ordered_json;

const chat_format_spec QWEN_XML = chat_format_make(chat_format_kind::QWEN_XML, true);
const chat_format_spec HERMES = chat_format_make(chat_format_kind::HERMES_JSON, true);

// How LFM3 and Qwen3.5+ render an assistant's tool calls, verbatim from LFM3's chat_template.jinja
const std::string RENDER_CALLS = R"JINJA(
{%- macro render_value(v) -%}
    {%- if v is string -%}
        {{- v -}}
    {%- elif v is boolean -%}
        {{- "true" if v else "false" -}}
    {%- elif v is none -%}
        {{- "null" -}}
    {%- elif v is mapping or (v is sequence and v is not string) -%}
        {{- v | tojson -}}
    {%- else -%}
        {{- v -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if not loop.first -%}{{- "\n\n" -}}{%- endif -%}
        {%- set func = tool_call["function"] if "function" in tool_call else tool_call -%}
        {%- set func_args = func.get("arguments") -%}
        {{- "<tool_call>\n<function=" + func["name"] + ">\n" -}}
        {%- if func_args is mapping -%}
            {%- for arg_name, arg_value in func_args.items() -%}
                {{- "<parameter=" + arg_name + ">\n" + render_value(arg_value) + "\n</parameter>\n" -}}
            {%- endfor -%}
        {%- endif -%}
        {{- "</function>\n</tool_call>" -}}
    {%- endfor -%}
{%- endmacro -%}
{{- render_tool_calls(calls) -}}
)JINJA";

std::string render_calls(const json& calls) {
    auto tmpl = minja::Parser::parse(RENDER_CALLS, {true, true, false});
    return tmpl->render(minja::Context::make(minja::Value(json{{"calls", calls}})));
}

const chat_format_spec GLM_XML = chat_format_make(chat_format_kind::GLM_XML, true);

// How Laguna-2.1 renders an assistant's tool calls, verbatim from its chat_template.jinja
const std::string GLM_RENDER_CALLS = R"JINJA(
{%- for tool_call in calls -%}
  {%- set function_data = tool_call.function -%}
  {{- '<tool_call>' + function_data.name -}}
  {%- set _args = function_data.arguments -%}
  {%- for k, v in _args.items() -%}
    {{- "<arg_key>" ~ k ~ "</arg_key>" -}}
    {{- "<arg_value>" -}}{{- v | tojson(ensure_ascii=False) if v is not string else v -}}{{- "</arg_value>" -}}
  {%- endfor -%}
  {{- "</tool_call>" -}}
{%- endfor -%}
)JINJA";

std::string render_glm_calls(const json& calls) {
    auto tmpl = minja::Parser::parse(GLM_RENDER_CALLS, {true, true, false});
    return tmpl->render(minja::Context::make(minja::Value(json{{"calls", calls}})));
}

json call(const std::string& name, const json& arguments) {
    return {{"type", "function"}, {"function", {{"name", name}, {"arguments", arguments}}}};
}

json tool(const std::string& name, const json& parameters) {
    json fn = {{"name", name}, {"description", name}};
    if (!parameters.is_null()) fn["parameters"] = parameters;
    return {{"type", "function"}, {"function", fn}};
}

json object_schema(const json& properties, const json& required = json::array()) {
    return {{"type", "object"}, {"properties", properties}, {"required", required}};
}

const json TOOLS = json::array({
    tool("ping", object_schema(json::object())),
    tool("now", nullptr),
    tool("status", {{"type", "object"}}),
    tool("get_weather", object_schema({{"city", {{"type", "string"}}},
                                       {"unit", {{"type", "string"}, {"enum", {"celsius", "fahrenheit"}}}}},
                                      {"city"})),
    tool("write_file", object_schema({{"path", {{"type", "string"}}}, {"content", {{"type", "string"}}}},
                                     {"path", "content"})),
    tool("set_flag", object_schema({{"on", {{"type", "boolean"}}}, {"count", {{"type", "integer"}}}}, {"on"})),
    tool("lookup", {{"type", "object"},
                    {"properties",
                     {{"zip", {{"anyOf", {{{"type", "string"}}, {{"type", "null"}}}}}},
                      {"limit", {{"anyOf", {{{"type", "integer"}}, {{"type", "null"}}}}}},
                      {"code", {{"$ref", "#/$defs/Code"}}},
                      {"level", {{"enum", {"1", "2"}}}},
                      {"note", {{"type", {"string", "null"}}}},
                      {"anything", json::object()},
                      {"filter", {{"type", "object"}, {"properties", {{"a", {{"type", "integer"}}}}}}}}},
                    {"$defs", {{"Code", {{"type", "string"}}}}}}),
});

chat_msg parse(const chat_format_spec& spec, const std::string& text, bool is_partial = false,
               bool parse_tool_calls = true, bool reasoning_may_close = false) {
    chat_parse_options options;
    options.tools = &TOOLS;
    options.parse_tool_calls = parse_tool_calls;
    options.reasoning_may_close = reasoning_may_close;
    return chat_parse(spec, text, is_partial, options);
}

bool is_prefix(const std::string& prefix, const std::string& s) {
    return s.compare(0, prefix.size(), prefix) == 0 && prefix.size() <= s.size();
}

/// \brief Streaming safety: every partial parse only extends the previous one and leads to the final one
void check_prefix_stable(const chat_format_spec& spec, const std::string& text, const char* label) {
    const chat_msg final_msg = parse(spec, text);
    chat_msg prev;
    for (size_t i = 0; i <= text.size(); i++) {
        const chat_msg cur = i == text.size() ? final_msg : parse(spec, text.substr(0, i), true);
        bool ok = is_prefix(prev.reasoning, cur.reasoning) && is_prefix(prev.content, cur.content) &&
                  prev.tool_calls.size() <= cur.tool_calls.size();
        for (size_t c = 0; ok && c < prev.tool_calls.size(); c++) {
            ok = prev.tool_calls[c].name == cur.tool_calls[c].name &&
                 is_prefix(prev.tool_calls[c].arguments, cur.tool_calls[c].arguments);
        }
        if (!ok) {
            std::printf("  FAIL %s: the parse of %zu bytes does not extend the one before\n", label, i);
            failures++;
            return;
        }
        prev = cur;
    }
}

// ---------------------------------------------------------------- grammar

/// \brief A grammar engine over a vocabulary of single characters, enough to match text
class grammar_fixture {
public:
    explicit grammar_fixture(const chat_format_spec& spec = QWEN_XML) : spec_(spec) {
        json vocab = json::object();
        for (int c = 1; c < 127; c++) vocab[std::string(1, static_cast<char>(c))] = c;
        // a plain decoder: every token is the text it stands for
        json tokenizer = {{"model", {{"type", "BPE"}, {"vocab", vocab}}},
                          {"decoder", {{"type", "Fuse"}}},
                          {"added_tokens", json::array()}};
        path_ = (std::filesystem::temp_directory_path() / "flm_test_chat_tools_tokenizer.json").string();
        std::ofstream(path_) << tokenizer.dump();
        chat_vocab v;
        v.size = 128;
        v.tokenizer_json = path_;
        engine_ = std::make_unique<chat_grammar_engine>(v, spec_);
    }
    ~grammar_fixture() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    /// \brief Whether the request's grammar takes the text, without reporting
    bool takes(const chat_constraint_request& request, const std::string& text) {
        std::string error;
        return engine_->accepts(spec_, request, "", text, error);
    }

    bool accepts(const chat_constraint_request& request, const std::string& text, const char* label) {
        std::string error;
        if (!engine_->accepts(spec_, request, "", text, error)) {
            std::printf("  FAIL %s: the grammar rejects the template's call: %s\n", label, error.c_str());
            failures++;
            return false;
        }
        return true;
    }

    /// \brief The request's constraint, started on prefill
    std::shared_ptr<decode_constraint> constraint(const chat_constraint_request& request, const std::string& prefill = "") {
        std::shared_ptr<decode_constraint> c = engine_->make(spec_, request);
        if (c) c->start(prefill);
        return c;
    }

private:
    chat_format_spec spec_;
    std::string path_;
    std::unique_ptr<chat_grammar_engine> engine_;
};

chat_constraint_request tools_request(chat_tool_choice choice = chat_tool_choice::AUTO, const std::string& fn = "") {
    chat_constraint_request request;
    request.tools = &TOOLS;
    request.tool_choice = choice;
    request.function_name = fn;
    request.allow_reasoning = false;
    return request;
}

void test_qwen_xml_grammar_takes_template_calls() {
    std::printf("qwen_xml grammar takes every call the template renders\n");
    grammar_fixture grammar;
    auto forced_request=tools_request(chat_tool_choice::REQUIRED);
    forced_request.allow_reasoning=true;
    auto constrained=grammar.constraint(forced_request);
    CHECK(!constrained->failed());
    constrained->accept_forced('!'); // neither a reasoning nor a required tool opener
    CHECK(constrained->failed());
    const std::vector<std::pair<const char*, json>> calls = {
        {"no arguments", json::array({call("ping", json::object())})},
        {"no parameters schema", json::array({call("now", json::object())})},
        {"bare object schema", json::array({call("status", json::object())})},
        {"one argument", json::array({call("get_weather", {{"city", "Paris"}})})},
        {"optional argument", json::array({call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})})},
        {"value holding </parameter>",
         json::array({call("write_file", {{"path", "a.xml"},
                                          {"content", "<config>\n  <parameter name=\"x\">1</parameter>\n</config>"}})})},
        {"value holding </function>", json::array({call("write_file", {{"path", "a"}, {"content", "x</function>y"}})})},
        {"boolean and integer", json::array({call("set_flag", {{"on", true}, {"count", 3}})})},
        {"parallel, one without arguments",
         json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})})},
    };
    for (const auto& [label, c] : calls) {
        grammar.accepts(tools_request(), render_calls(c), label);
        grammar.accepts(tools_request(chat_tool_choice::REQUIRED), render_calls(c), label);
    }
    grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "ping"), render_calls(json::array({call("ping", json::object())})),
                    "forced call without arguments");
    grammar.accepts(tools_request(), "Let me check.\n" + render_calls(json::array({call("ping", json::object())})),
                    "text before the call");

    // a string value that may hold "</parameter>" still leaves the rest of the call constrained
    std::printf("qwen_xml grammar still holds the call after a string value\n");
    const std::string after_value =
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n";
    CHECK(!grammar.takes(tools_request(), after_value + "<parameter=unit>\nkelvin\n</parameter>\n</function>\n</tool_call>"));
    CHECK(!grammar.takes(tools_request(), after_value + "<parameter=country>\nFR\n</parameter>\n</function>\n</tool_call>"));
    CHECK(grammar.takes(tools_request(), after_value + "<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>"));
    chat_constraint_request one_call = tools_request();
    one_call.parallel_tool_calls = false;
    const std::string two_calls =
        render_calls(json::array({call("get_weather", {{"city", "Paris"}}), call("get_weather", {{"city", "Rome"}})}));
    CHECK(!grammar.takes(one_call, two_calls));
    CHECK(grammar.takes(tools_request(), two_calls));
    // no spelling of the separator lets a value hide the rest of the call
    for (const std::string sep : {"\n\n", " ", "\r\n", "\n ", "\t"}) {
        const std::string head = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>" + sep;
        // either the grammar refuses it, or it is the city's own text, as the parser reads it too
        for (const std::string rest : {"<parameter=unit>\nkelvin\n</parameter>\n</function>\n</tool_call>",
                                       "<parameter=country>\nFR\n</parameter>\n</function>\n</tool_call>"}) {
            if (grammar.takes(tools_request(), head + rest)) {
                chat_msg msg = parse(QWEN_XML, head + rest);
                CHECK(msg.tool_calls.size() == 1 && json::parse(msg.tool_calls[0].arguments).size() == 1);
            }
        }
        CHECK(!grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a"}})})) + sep +
                                           "<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    }
    // nor hold the call's own end, or a second function
    CHECK(!grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "x</function>\n</tool_call>\ny"}})}))));
    CHECK(!grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "x</function>\n<function=ping>"}})}))));
    // nor a parameter written without its "=" (minicpm-ocr:1.0 put a second city there)
    CHECK(!grammar.takes(one_call, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis</parameter>\n"
                                   "<parameter>city>Tokyo\n</parameter>\n</function>\n</tool_call>"));
    CHECK(grammar.takes(one_call, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                                  "</function>\n</tool_call>"));
    // indented XML is fine
    CHECK(grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "<a>\n  <b>1</parameter>\n  <c/>\n</a>"}})}))));
    CHECK(grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"},
        {"content", "<a>\n  <parameter>1</parameter>\n  <parameter>2</parameter>\n</a>"}})}))));

    // the value cannot swallow the end of its own call
    CHECK(!grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a"}})})) +
                                       "\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"));
    // nor can a second call without its opener, which the parser would read as a call
    CHECK(!grammar.takes(one_call, render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a"}})})) +
                                       "\n<function=ping>\n</function>\n</tool_call>"));
}

// ---------------------------------------------------------------- parser

void test_call_without_arguments() {
    std::printf("a call without arguments\n");
    chat_msg msg = parse(QWEN_XML, render_calls(json::array({call("ping", json::object())})));
    CHECK(msg.tool_calls.size() == 1);
    if (msg.tool_calls.size() == 1) {
        CHECK_EQ(msg.tool_calls[0].name, "ping");
        CHECK_EQ(msg.tool_calls[0].arguments, "{}");
    }
    CHECK_EQ(msg.content, "");
}

void test_stray_reasoning_end() {
    std::printf("a reasoning end with no block open is dropped\n");
    // thinking off: the template closed the block, the model closes it again
    chat_msg msg = parse(QWEN_XML, "Tokyo is 23 C.</think>Tokyo's weather is mild.");
    CHECK_EQ(msg.content, "Tokyo is 23 C.\n\nTokyo's weather is mild.");
    CHECK_EQ(msg.reasoning, "");
    // thinking on: a second close after the real one
    msg = parse(QWEN_XML, "<think>plan</think>answer</think> more");
    CHECK_EQ(msg.reasoning, "plan");
    CHECK_EQ(msg.content, "answer\n\nmore");
    // while streaming, a close still being written is held back
    CHECK_EQ(parse(QWEN_XML, "answer</thi", true).content, "answer");
    check_prefix_stable(QWEN_XML, "Tokyo is 23 C.</think>Tokyo's weather is mild.", "stray close");
    // the answer's own text: quoted, in code, set apart in prose, or a second one
    CHECK_EQ(parse(QWEN_XML, "Use `s.split('</think>')` to drop it.").content, "Use `s.split('</think>')` to drop it.");
    CHECK_EQ(parse(QWEN_XML, "The tag </think> closes it.").content, "The tag </think> closes it.");
    CHECK_EQ(parse(QWEN_XML, "A.</think>B.</think>C").content, "A.\n\nB.\n\nC");
    // what the model writes: its last word, the close, the answer
    CHECK_EQ(parse(QWEN_XML, "I said \"18 C and cloudy.\"</think>You asked about Paris.").content,
             "I said \"18 C and cloudy.\"\n\nYou asked about Paris.");
    CHECK_EQ(parse(QWEN_XML, "with city \"Tokyo\".</think>```json\n{}\n```").content, "with city \"Tokyo\".\n\n```json\n{}\n```");
    // while streaming, a close set apart waits for the next character
    CHECK_EQ(parse(QWEN_XML, "The tag </think>", true).content, "The tag");
    check_prefix_stable(QWEN_XML, "I said \"x.\"</think>You asked. The tag </think> closes.", "quoted close");
    CHECK_EQ(parse(QWEN_XML, "<think>x</think>```\nre.sub('</think>', '', s)\n```").content,
             "```\nre.sub('</think>', '', s)\n```");
    check_prefix_stable(QWEN_XML, "The tag </think> closes it. A.</think>B", "kept close");
    // a close standing alone on its own line is a stray marker (#1379, #1658, #1659)
    msg = parse(QWEN_XML, "<think>plan</think>Final answer: 42\n</think>\nThe sum is 42.");
    CHECK_EQ(msg.reasoning, "plan");
    CHECK_EQ(msg.content, "Final answer: 42\n\nThe sum is 42.");
    check_prefix_stable(QWEN_XML, "<think>plan</think>Final answer: 42\n</think>\nThe sum is 42.", "bare line close");
    // a wrapped prose mention keeps the tag
    CHECK_EQ(parse(QWEN_XML, "The tag\n</think> closes it.").content, "The tag\n</think> closes it.");
    CHECK_EQ(parse(QWEN_XML, "The tag </think>\ncloses it.").content, "The tag </think>\ncloses it.");
}

void test_tool_tag_in_prose() {
    std::printf("the tool tag named in prose is text, not a call\n");
    const std::string prose = "Each call goes in a <tool_call> tag, closed by </tool_call>. More text follows.";
    chat_msg msg = parse(QWEN_XML, prose);
    CHECK_EQ(msg.content, prose);
    CHECK(msg.tool_calls.empty());
    check_prefix_stable(QWEN_XML, prose, "prose tag");

    const std::string mixed = "I will use <tool_call> now.\n" + render_calls(json::array({call("ping", json::object())}));
    msg = parse(QWEN_XML, mixed);
    CHECK_EQ(msg.content, "I will use <tool_call> now.");
    CHECK(msg.tool_calls.size() == 1);
    check_prefix_stable(QWEN_XML, mixed, "prose tag then call");

    // hermes: a call is a JSON object
    msg = parse(HERMES, "Wrap it as <tool_call> like this. Done.");
    CHECK_EQ(msg.content, "Wrap it as <tool_call> like this. Done.");
    msg = parse(HERMES, "<tool_call>\n{\"name\": \"ping\", \"arguments\": {}}\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1);
    CHECK_EQ(parse(HERMES, "See <tool_call>[docs] then do X").content, "See <tool_call>[docs] then do X");
    msg = parse(HERMES, "<tool_call>\n[{\"name\": \"ping\", \"arguments\": {}}]\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1);

    // a tag at the very end of a stream may still open a call
    CHECK_EQ(parse(QWEN_XML, "Sure.\n<tool_call>\n", true).content, "Sure.");
    // and a cut off generation leaves no tag behind
    CHECK_EQ(parse(QWEN_XML, "Sure.\n<tool_call>\n").content, "Sure.");
}

void test_call_without_opener_after_call() {
    std::printf("a parallel call that left out its <tool_call> opener is still a call\n");
    // Qwen3.6-35B-A3B on the NPU writes the second call of a batch this way: after the first </tool_call> it goes
    // straight to <function=...>, and still closes with </tool_call>. Taken as prose, that call never ran.
    const std::string text = "I'll start by writing the spec.\n\n"
                             "<tool_call>\n<function=write_file>\n<parameter=path>\n/a/SPEC.md\n</parameter>\n"
                             "<parameter=content>\nx\n</parameter>\n</function>\n</tool_call>\n"
                             "<function=set_flag>\n<parameter=on>\ntrue\n</parameter>\n<parameter=count>\n5\n"
                             "</parameter>\n</function>\n</tool_call>";
    chat_msg msg = parse(QWEN_XML, text);
    CHECK_EQ(msg.content, "I'll start by writing the spec.");
    CHECK(msg.tool_calls.size() == 2);
    if (msg.tool_calls.size() == 2) {
        CHECK_EQ(msg.tool_calls[0].name, "write_file");
        CHECK_EQ(msg.tool_calls[1].name, "set_flag");
        CHECK_EQ(msg.tool_calls[1].arguments, "{\"on\":true,\"count\":5}");
    }
    check_prefix_stable(QWEN_XML, text, "call without opener after a call");

    // a third one the same way, and one cut off by the end of the generation
    const std::string three = text + "\n<function=ping>\n</function>\n</tool_call>\n<function=set_flag>\n<parameter=on>\nfalse\n";
    msg = parse(QWEN_XML, three);
    CHECK(msg.tool_calls.size() == 4);
    CHECK_EQ(msg.content, "I'll start by writing the spec.");
    check_prefix_stable(QWEN_XML, three, "calls without opener, the last cut off");

    // only right after a call: "<function=" elsewhere is text
    CHECK_EQ(parse(QWEN_XML, "Write <function=name> to start a call.").content, "Write <function=name> to start a call.");
    const std::string after_prose = render_calls(json::array({call("ping", json::object())})) +
                                    "\nThen <function=ping> again.";
    msg = parse(QWEN_XML, after_prose);
    CHECK(msg.tool_calls.size() == 1);
    CHECK_EQ(msg.content, "Then <function=ping> again.");
    check_prefix_stable(QWEN_XML, after_prose, "prose naming <function= after a call");
    // known limit: prose that starts with the tag right after a call is read as a call, as after a bare <tool_call>
    msg = parse(QWEN_XML, render_calls(json::array({call("ping", json::object())})) +
                          "\n<function=name> is the tag that starts a call.");
    CHECK(msg.tool_calls.size() == 2);

    // one that left out its </tool_call> too ends where the next call starts, rather than taking that call's end
    const std::string call_a = render_calls(json::array({call("write_file", {{"path", "/a"}, {"content", "x"}})}));
    const std::string call_c = render_calls(json::array({call("write_file", {{"path", "/c"}, {"content", "z"}})}));
    const std::string unclosed = call_a + "\n<function=write_file>\n<parameter=path>\n/b\n</parameter>\n"
                                          "<parameter=content>\ny\n</parameter>\n</function>\n" + call_c;
    msg = parse(QWEN_XML, unclosed);
    CHECK(msg.tool_calls.size() == 3);
    if (msg.tool_calls.size() == 3) {
        CHECK_EQ(msg.tool_calls[1].arguments, json({{"path", "/b"}, {"content", "y"}}).dump());
        CHECK_EQ(msg.tool_calls[2].arguments, json({{"path", "/c"}, {"content", "z"}}).dump());
    }
    CHECK_EQ(msg.content, "");
    check_prefix_stable(QWEN_XML, unclosed, "call without opener or end before a call");
}

void test_value_holding_closing_tags() {
    std::printf("a string value may hold </parameter> and </function>\n");
    const std::string content = "<config>\n  <parameter name=\"x\">1</parameter>\n</config>\nend</function>.";
    const std::string text = render_calls(json::array({call("write_file", {{"path", "a.xml"}, {"content", content}})}));
    chat_msg msg = parse(QWEN_XML, text);
    CHECK(msg.tool_calls.size() == 1);
    if (msg.tool_calls.size() == 1) {
        CHECK_EQ(msg.tool_calls[0].arguments, json({{"path", "a.xml"}, {"content", content}}).dump());
    }
    CHECK_EQ(msg.content, "");
    check_prefix_stable(QWEN_XML, text, "value with closing tags");

    // the block's end tag inside a value
    const std::string doc_tags = "Calls are wrapped in <tool_call> and end with </tool_call>.\nThat is all.";
    const std::string tags_call = render_calls(json::array({call("write_file", {{"path", "n.md"}, {"content", doc_tags}})}));
    msg = parse(QWEN_XML, tags_call);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == json({{"path", "n.md"}, {"content", doc_tags}}).dump());
    CHECK_EQ(msg.content, "");
    check_prefix_stable(QWEN_XML, tags_call, "value with the end tag");

    // markers written a byte at a time never retract streamed text
    check_prefix_stable(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nx<</parameter>\n</function>\n</tool_call>",
                        "value ending in <");
    check_prefix_stable(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nhello</<parameter=path>\np\n"
                                  "</parameter>\n</function>\n</tool_call>",
                        "value ending in </");

    // as the grammar has it, a "<parameter=" before the "</parameter>" that closes a value is part of it
    const std::string doc = "Calls look like\n<parameter=city>\nParis";
    const std::string doc_call = render_calls(json::array({call("write_file", {{"path", "d.md"}, {"content", doc}})}));
    msg = parse(QWEN_XML, doc_call);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == json({{"path", "d.md"}, {"content", doc}}).dump());
    check_prefix_stable(QWEN_XML, doc_call, "value with a parameter tag");

    // a call that left out "</function>" still ends at its end tag
    msg = parse(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>\n</tool_call>\nThe answer follows.");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"x\"}");
    CHECK_EQ(msg.content, "The answer follows.");
    const std::string two = "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>\n</tool_call>\n"
                            "<tool_call>\n<function=set_flag>\n<parameter=count>\n5\n</parameter>\n</function>\n</tool_call>";
    msg = parse(QWEN_XML, two);
    CHECK(msg.tool_calls.size() == 2);
    if (msg.tool_calls.size() == 2) {
        CHECK_EQ(msg.tool_calls[0].arguments, "{\"content\":\"x\"}");
        CHECK_EQ(msg.tool_calls[1].arguments, "{\"count\":5}");
    }
    check_prefix_stable(QWEN_XML, two, "call without </function>");
    msg = parse(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</tool_call>\nDone.");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"x\"}");
    CHECK_EQ(msg.content, "Done.");
    msg = parse(QWEN_XML, "<tool_call>\n<function=ping>\n</function>\nok\n</tool_call>\nAfter text.");
    CHECK_EQ(msg.content, "After text.");
    // and a closing tag spelled out with more space is still one, when nothing else closes the value
    msg = parse(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>\n\n</function>\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"x\"}");
    // a repeated "</parameter>" is stray, not part of the value (#1183: Qwen3.5-9B wrote
    // "</parameter></parameter>" under sampling penalties)
    for (const std::string sep : {"", "\n"}) {
        const std::string doubled = "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>" + sep +
                                    "</parameter>\n</function>\n</tool_call>";
        msg = parse(QWEN_XML, doubled);
        CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"x\"}");
        check_prefix_stable(QWEN_XML, doubled, "repeated </parameter>");
        // and before another parameter
        const std::string then_next = "<tool_call>\n<function=write_file>\n<parameter=content>\nx\n</parameter>" + sep +
                                      "</parameter>\n<parameter=path>\np\n</parameter>\n</function>\n</tool_call>";
        msg = parse(QWEN_XML, then_next);
        CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"x\",\"path\":\"p\"}");
        check_prefix_stable(QWEN_XML, then_next, "repeated </parameter> before a parameter");
    }
    // a value that holds a whole <parameter=..>..</parameter> keeps it
    const std::string nested = "<tool_call>\n<function=write_file>\n<parameter=content>\na <parameter=k>v</parameter>\n"
                               "</parameter>\n</function>\n</tool_call>";
    msg = parse(QWEN_XML, nested);
    CHECK(msg.tool_calls.size() == 1 &&
          msg.tool_calls[0].arguments == json({{"content", "a <parameter=k>v</parameter>"}}).dump());
    for (const std::string text : {"<tool_call><function=write_file><parameter=content></parameter><</function>>",
                                   "<tool_call>\n<function=write_file>\n<parameter=content>\nx</parameter>\n</</function>\n"
                                   "</parameter>\n</function>\n</tool_call>"}) {
        check_prefix_stable(QWEN_XML, text, "held function end");
    }

    // a value the model left open ends at the next parameter, or at the function's end
    msg = parse(QWEN_XML, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n<parameter=unit>\ncelsius\n"
                          "</function>\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"city\":\"Paris\",\"unit\":\"celsius\"}");
}

void test_argument_types() {
    std::printf("arguments take the types their schema allows\n");
    auto args = [](const json& arguments) {
        chat_msg msg = parse(QWEN_XML, render_calls(json::array({call("lookup", arguments)})));
        return msg.tool_calls.size() == 1 ? msg.tool_calls[0].arguments : std::string("<no call>");
    };
    CHECK_EQ(args({{"zip", "90210"}}), "{\"zip\":\"90210\"}");    // Optional[str]
    CHECK_EQ(args({{"zip", "true"}}), "{\"zip\":\"true\"}");
    CHECK_EQ(args({{"zip", nullptr}}), "{\"zip\":null}");
    CHECK_EQ(args({{"zip", ""}}), "{\"zip\":\"\"}");
    CHECK_EQ(args({{"limit", 5}}), "{\"limit\":5}");             // Optional[int]
    CHECK_EQ(args({{"limit", nullptr}}), "{\"limit\":null}");
    CHECK_EQ(args({{"code", "007"}}), "{\"code\":\"007\"}");     // a $ref to a string
    CHECK_EQ(args({{"level", "1"}}), "{\"level\":\"1\"}");       // a string enum
    CHECK_EQ(args({{"note", "42"}}), "{\"note\":\"42\"}");       // ["string", "null"]
    CHECK_EQ(args({{"anything", 42}}), "{\"anything\":42}");     // no type: read as it looks
    CHECK_EQ(args({{"filter", {{"a", 1}}}}), "{\"filter\":{\"a\":1}}");

    chat_msg msg = parse(QWEN_XML, render_calls(json::array({call("set_flag", {{"on", true}, {"count", 3}})})));
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"on\":true,\"count\":3}");
    // Python's True from templates that render with |string
    msg = parse(QWEN_XML, "<tool_call>\n<function=set_flag>\n<parameter=on>\nTrue\n</parameter>\n</function>\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"on\":true}");

    // plain strings stream as they come
    msg = parse(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nhello wor", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello wor");
}

void test_streams_extend() {
    std::printf("every stream of tool calls only grows\n");
    const std::vector<std::string> texts = {
        render_calls(json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})})),
        "Let me check.\n" + render_calls(json::array({call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})})),
        "<think>Should call.</think>" + render_calls(json::array({call("set_flag", {{"on", false}})})),
        render_calls(json::array({call("lookup", {{"zip", "90210"}, {"limit", 3}, {"filter", {{"a", 1}}}})})),
        render_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a</parameter>\nb</parameter>c"}})})),
    };
    for (size_t i = 0; i < texts.size(); i++) {
        check_prefix_stable(QWEN_XML, texts[i], ("stream " + std::to_string(i)).c_str());
    }
}

// ---------------------------------------------------------------- continue_final_message

void test_continued_call() {
    std::printf("a continued message that stops inside a call\n");
    const std::string tail = "Checking now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\n";
    const std::string prefill = chat_format_prefill(QWEN_XML, tail, true, true);
    CHECK_EQ(prefill, "<tool_call>\n<function=get_weather>\n<parameter=city>\n");
    chat_msg msg = parse(QWEN_XML, prefill + "Paris\n</parameter>\n</function>\n</tool_call>");
    CHECK(msg.tool_calls.size() == 1);
    if (msg.tool_calls.size() == 1) {
        CHECK_EQ(msg.tool_calls[0].name, "get_weather");
        CHECK_EQ(msg.tool_calls[0].arguments, "{\"city\":\"Paris\"}");
    }
    CHECK_EQ(msg.content, "");

    // with thinking on, the call streams and stays a call even when its value closes a think tag
    const std::string tail2 = "<tool_call>\n<function=write_file>\n<parameter=content>\nab";
    const std::string prefill2 = chat_format_prefill(QWEN_XML, tail2, true, true);
    CHECK_EQ(prefill2, tail2);
    msg = parse(QWEN_XML, prefill2 + "cd", true, true, true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"abcd");
    msg = parse(QWEN_XML, prefill2 + "cd.split('</think>')\n</parameter>\n</function>\n</tool_call>", false, true, true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"abcd.split('</think>')\"}");
    // a value that mentions the end tag leaves the call open
    CHECK_EQ(chat_format_prefill(QWEN_XML, "<tool_call>\n<function=write_file>\n<parameter=content>\nwrite </tool_call> then", true, true),
             "<tool_call>\n<function=write_file>\n<parameter=content>\nwrite </tool_call> then");

    // without tools the markup is the client's own text
    CHECK_EQ(chat_format_prefill(QWEN_XML, tail, true, false), "");
    // nor is a call when not continuing
    CHECK_EQ(chat_format_prefill(QWEN_XML, tail, false, true), "");
    // a closed call, the tag in prose, or a call quoted in reasoning hand nothing on
    CHECK_EQ(chat_format_prefill(QWEN_XML, render_calls(json::array({call("ping", json::object())})) + "\nDone", true, true), "");
    CHECK_EQ(chat_format_prefill(QWEN_XML, "I write a <tool_call> tag", true, true), "");
    CHECK_EQ(chat_format_prefill(QWEN_XML, "<think>maybe <tool_call>\n<function=ping></think>Sure", true, true), "");
    CHECK_EQ(chat_format_prefill(QWEN_XML, "<think>maybe <tool_call>\n<function=ping>", true, true), "<think>");
}

// ---------------------------------------------------------------- the request's constraint

void test_no_tools_after_tool_turns() {
    std::printf("a request without tools after tool turns may not call\n");
    const json history = json::array({
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({call("get_weather", {{"city", "Paris"}})})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "18 C"}},
        {{"role", "user"}, {"content", "And Rome?"}},
    });
    const json no_tools = json::array();
    auto choice = [](const json& request, const json& tools) {
        chat_constraint_request out;
        std::string error;
        CHECK(chat_constraint_request_from_openai(request, tools, out, error));
        return out.tool_choice;
    };
    CHECK(choice({{"messages", history}}, no_tools) == chat_tool_choice::NONE);
    CHECK(choice({{"messages", history}, {"tools", no_tools}, {"tool_choice", "auto"}}, no_tools) == chat_tool_choice::NONE);
    CHECK(choice({{"messages", history}, {"tools", TOOLS}}, TOOLS) == chat_tool_choice::AUTO);
    // a plain chat keeps no constraint at all, so speculative decoding stays on
    const json plain = {{"messages", json::array({{{"role", "user"}, {"content", "Hi"}}})}};
    CHECK(choice(plain, no_tools) == chat_tool_choice::AUTO);

    chat_constraint_request request;
    std::string error;
    chat_constraint_request_from_openai({{"messages", history}}, no_tools, request, error);
    chat_vocab vocab;
    vocab.size = 64;
    vocab.encode = [](const std::string& text) { return text == "<tool_call>" ? std::vector<int>{7} : std::vector<int>{1, 2}; };
    auto never = []() -> chat_grammar_engine& { throw std::logic_error("no grammar expected"); };
    std::shared_ptr<decode_constraint> constraint = chat_make_constraint(QWEN_XML, request, vocab, never);
    CHECK(constraint != nullptr);
    if (constraint) {
        std::vector<uint32_t> mask;
        CHECK(constraint->fill_mask(mask));
        CHECK(mask.size() == 2 && (mask[0] & (1u << 7)) == 0 && (mask[0] & (1u << 6)) != 0);
    }
    chat_constraint_request plain_request;
    chat_constraint_request_from_openai(plain, no_tools, plain_request, error);
    CHECK(chat_make_constraint(QWEN_XML, plain_request, vocab, never) == nullptr);
}

void test_openrouter_reasoning() {
    auto check = [](json req, const char* level, const char* path, bool valid = true) {
        const auto before = req;
        std::string param, error;
        CHECK(normalize_chat_reasoning(req, param, error) == valid);
        CHECK_EQ(param, path);
        if (valid && level) {
            auto expected = before;
            expected["reasoning_effort"] = level;
            CHECK(req == expected);
            const json tools = json::array();
            chat_constraint_request constraint;
            CHECK(chat_constraint_request_from_openai(req, tools, constraint, error));
            CHECK(constraint.allow_reasoning == (std::string(level) != "none"));
        } else {
            CHECK(req == before);
        }
        CHECK(valid == error.empty());
    };
    for (const char* level : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) {
        check({{"reasoning", {{"effort", level}}}}, level, "reasoning.effort");
        check({{"reasoning", {{"effort", level}}}, {"reasoning_effort", level}}, level, "reasoning.effort");
    }
    check({{"reasoning", {{"enabled", true}}}}, "medium", "reasoning.enabled");
    check({{"reasoning", {{"enabled", false}}}}, "none", "reasoning.enabled");
    check({{"reasoning", {{"enabled", true}}}, {"reasoning_effort", "high"}}, "high", "reasoning.enabled");
    check({{"reasoning", {{"effort", "low"}, {"enabled", true}}}, {"think", true}}, "low", "reasoning.effort");
    for (auto no_op : {json(nullptr), json::object(), json{{"effort", nullptr}, {"enabled", nullptr},
                                                            {"max_tokens", nullptr}, {"exclude", nullptr}}}) {
        check({{"reasoning", no_op}, {"reasoning_effort", "no_think"}}, nullptr, "reasoning_effort");
    }
    check({{"reasoning_effort", "0.5"}}, nullptr, "reasoning_effort");
    check({{"reasoning", false}}, nullptr, "reasoning", false);
    for (auto bad : {json("0.5"), json("no_think"), json("HIGH"), json(3)}) {
        check({{"reasoning", {{"effort", bad}}}}, nullptr, "reasoning.effort", false);
    }
    check({{"reasoning", {{"effort", "xhigh"}}}, {"reasoning_effort", "max"}}, nullptr, "reasoning.effort", false);
    check({{"reasoning", {{"enabled", true}}}, {"reasoning_effort", "0.5"}}, nullptr, "reasoning_effort", false);
    check({{"reasoning", {{"effort", "none"}, {"enabled", true}}}}, nullptr, "reasoning.enabled", false);
    check({{"reasoning", {{"enabled", "false"}}}}, nullptr, "reasoning.enabled", false);
    check({{"reasoning", {{"exclude", false}, {"summary", "concise"}}}, {"reasoning_effort", "no_think"}},
          nullptr, "reasoning_effort");
    check({{"reasoning", {{"effort", "low"}, {"exclude", false}, {"future_option", 1}}}},
          "low", "reasoning.effort");
    for (auto bad : {json(true), json("false")}) {
        check({{"reasoning", {{"exclude", bad}}}}, nullptr, "reasoning.exclude", false);
    }
    check({{"reasoning", {{"max_tokens", 1}}}, {"max_tokens", 64}}, "medium", "reasoning.max_tokens");
    check({{"reasoning", {{"max_tokens", json::number_unsigned_t{1} << 63}}}}, "medium", "reasoning.max_tokens");
    check({{"reasoning", {{"max_tokens", 16}, {"enabled", true}}}}, "medium", "reasoning.enabled");
    check({{"reasoning", {{"max_tokens", 16}, {"enabled", false}}}}, "none", "reasoning.enabled");
    for (bool value : {false, true}) {
        check({{"reasoning", {{"max_tokens", 16}}}, {"think", value}}, nullptr, "reasoning_effort");
        check({{"reasoning", {{"max_tokens", 16}}}, {"chat_template_kwargs", {{"enable_thinking", value}}}},
              nullptr, "reasoning_effort");
    }
    check({{"reasoning", {{"max_tokens", 16}, {"enabled", true}}}, {"think", false}},
          nullptr, "reasoning.enabled", false);
    check({{"reasoning", {{"max_tokens", 16}, {"effort", "none"}}}}, nullptr, "reasoning.max_tokens", false);
    check({{"reasoning", {{"max_tokens", 16}}}, {"reasoning_effort", "high"}}, nullptr, "reasoning.max_tokens", false);
    for (auto bad : {json(0), json(-1), json(4.0), json("4"), json(true)}) {
        check({{"reasoning", {{"max_tokens", bad}}}}, nullptr, "reasoning.max_tokens", false);
    }
    check({{"reasoning", {{"max_tokens", 16}}}, {"chat_template_kwargs", {{"enable_thinking", "false"}}}},
          "medium", "reasoning.max_tokens");
    check({{"reasoning", {{"max_tokens", 16}}}, {"chat_template_kwargs", {{"enable_thinking", "false"}}},
           {"think", false}}, nullptr, "reasoning_effort");
    check({{"reasoning", {{"enabled", true}}}, {"think", false}}, nullptr, "reasoning.enabled", false);
    check({{"reasoning", {{"effort", "none"}}}, {"chat_template_kwargs", {{"enable_thinking", true}}}},
          nullptr, "reasoning.effort", false);
    check({{"reasoning", {{"enabled", true}}}, {"think", 1}}, nullptr, "think", false);
}

void test_reasoning_effort_levels() {
    std::printf("reasoning_effort parses the seven OpenAI levels and rejects anything else\n");
    auto parse = [](const json& request, std::optional<std::string>& out, std::string& error) {
        error.clear();
        return chat_reasoning_effort_from_openai(request, out, error);
    };
    std::optional<std::string> out;
    std::string error;

    // absent or null reads as no override
    CHECK(parse(json::object(), out, error) && !out.has_value());
    CHECK(parse({{"reasoning_effort", nullptr}}, out, error) && !out.has_value());

    // the seven OpenAI levels map to the four canonical FLM levels
    const std::vector<std::pair<std::string, std::string>> expected = {
        {"none", "none"},
        {"minimal", "low"},
        {"low", "low"},
        {"medium", "medium"},
        {"high", "high"},
        {"xhigh", "high"},
        {"max", "high"},
    };
    for (const auto& [raw, canonical] : expected) {
        CHECK(parse({{"reasoning_effort", raw}}, out, error));
        CHECK(out.has_value() && *out == canonical);
        // grammar allow_reasoning agrees with the parser
        chat_constraint_request constraint;
        std::string constraint_error;
        const json no_tools = json::array();
        CHECK(chat_constraint_request_from_openai({{"reasoning_effort", raw}}, no_tools, constraint, constraint_error));
        CHECK(constraint.allow_reasoning == (canonical != "none"));
    }

    // reasoning_effort is applied after think, so grammar allow_reasoning follows that precedence
    {
        chat_constraint_request constraint;
        std::string constraint_error;
        const json no_tools = json::array();
        CHECK(chat_constraint_request_from_openai({{"think", false}}, no_tools, constraint, constraint_error));
        CHECK(!constraint.allow_reasoning);
        CHECK(chat_constraint_request_from_openai({{"think", false}, {"reasoning_effort", "xhigh"}}, no_tools, constraint, constraint_error));
        CHECK(constraint.allow_reasoning);
        CHECK(chat_constraint_request_from_openai({{"think", false}, {"reasoning_effort", "minimal"}}, no_tools, constraint, constraint_error));
        CHECK(constraint.allow_reasoning);
        CHECK(chat_constraint_request_from_openai({{"think", true}, {"reasoning_effort", "none"}}, no_tools, constraint, constraint_error));
        CHECK(!constraint.allow_reasoning);
    }

    // undefined strings and wrong JSON types are refused and name the field
    const std::vector<json> bad_values = {
        "bogus", "", "HIGH", "no_think", "0.5", 1, 0.5, true, false, json::array(), json::object(),
    };
    for (const auto& bad : bad_values) {
        CHECK(!parse({{"reasoning_effort", bad}}, out, error));
        CHECK(!out.has_value());
        CHECK(error.find("reasoning_effort") != std::string::npos);
    }

    // Hy-Memory also takes its own no_think, passed on as is; every other model refuses it (above)
    auto parse_hy_memory = [](const json& request, std::optional<std::string>& out, std::string& error) {
        error.clear();
        return chat_reasoning_effort_from_openai(request, out, error, true);
    };
    CHECK(parse_hy_memory({{"reasoning_effort", "no_think"}}, out, error));
    CHECK(out.has_value() && *out == "no_think");
    for (const auto& [raw, canonical] : expected) {
        CHECK(parse_hy_memory({{"reasoning_effort", raw}}, out, error));
        CHECK(out.has_value() && *out == canonical);
    }
    for (const auto& bad : bad_values) {
        if (bad == "no_think") continue;
        CHECK(!parse_hy_memory({{"reasoning_effort", bad}}, out, error));
        CHECK(!out.has_value());
        CHECK(error.find("no_think") != std::string::npos || !bad.is_string());
    }
    {
        chat_constraint_request constraint;
        std::string constraint_error;
        const json no_tools = json::array();
        CHECK(chat_constraint_request_from_openai({{"think", true}, {"reasoning_effort", "no_think"}}, no_tools, constraint, constraint_error));
        CHECK(!constraint.allow_reasoning);
    }
}

void test_model_reasoning_effort_levels() {
    std::printf("Hy-Memory and Inkling-2 read reasoning_effort into their template levels\n");
    // Hy-Memory's template knows no_think, low and high
    const std::vector<std::pair<std::string, std::string>> hy_memory = {
        {"none", "no_think"}, {"no_think", "no_think"}, {"low", "low"}, {"medium", "high"}, {"high", "high"},
    };
    for (const auto& [effort, level] : hy_memory) {
        const auto got = flm::hy_memory_reasoning_effort(effort);
        CHECK(got.has_value() && *got == level);
    }
    // the server maps minimal/xhigh/max before the model sees them; anything else is refused
    for (const char* effort : {"minimal", "xhigh", "max", "", "HIGH", "think", "0.5"}) {
        CHECK(!flm::hy_memory_reasoning_effort(effort).has_value());
    }

    // Inkling-2: the seven OpenAI names verbatim, or a plain decimal in [0, 0.99]
    for (const char* effort : {"none", "minimal", "low", "medium", "high", "xhigh", "max",
                               "0", "0.0", "0.5", ".5", "0.99", "00.25"}) {
        CHECK(flm::inkling_valid_effort(effort));
    }
    for (const char* effort : {"", "HIGH", "no_think", "1", "1.0", "0.991", "-0", "-0.5", "+0.5", " 0.5", "0.5 ",
                               "0x0.8", "0x1p-1", "inf", "nan", "NaN", "0.5x", "e", ".", "1e-400x"}) {
        CHECK(!flm::inkling_valid_effort(effort));
    }
    double level = -1.0;
    CHECK(flm::parse_inkling_numeric_effort("0.5", level) && level == 0.5);
    CHECK(flm::parse_inkling_numeric_effort(".25", level) && level == 0.25);
    CHECK(flm::parse_inkling_numeric_effort("0", level) && level == 0.0);
    CHECK(flm::parse_inkling_numeric_effort("0.99", level) && level == 0.99);
    // names are not numbers: the template gets them as strings
    level = -1.0;
    CHECK(!flm::parse_inkling_numeric_effort("high", level) && level == -1.0);
    CHECK(!flm::parse_inkling_numeric_effort("1", level) && level == -1.0);
    CHECK(!flm::parse_inkling_numeric_effort("0x0.8", level) && level == -1.0);
}

void test_thinking_switch_in_chat_template_kwargs() {
    std::printf("chat_template_kwargs.enable_thinking is the Qwen spelling of think\n");
    // returns: 0 no override, 1 override on, 2 override off, -1 rejected (message in error)
    auto resolve = [](const json& request, std::string* message = nullptr) {
        std::optional<bool> override_value;
        std::string error;
        const bool ok = chat_thinking_override_from_openai(request, override_value, error);
        if (message != nullptr) {
            *message = error;
        }
        return !ok ? -1 : !override_value.has_value() ? 0 : *override_value ? 1 : 2;
    };
    CHECK(resolve({{"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"chat_template_kwargs", {{"enable_thinking", false}}}}) == 2);
    // absent or null at either level means no override, as for every other optional field
    CHECK(resolve(json::object()) == 0);
    CHECK(resolve({{"chat_template_kwargs", nullptr}}) == 0);
    CHECK(resolve({{"chat_template_kwargs", json::object()}}) == 0);
    CHECK(resolve({{"chat_template_kwargs", {{"enable_thinking", nullptr}}}}) == 0);
    // only the named key: a neighbouring template variable changes nothing
    CHECK(resolve({{"chat_template_kwargs", {{"add_generation_prompt", false}, {"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"chat_template_kwargs", {{"preserve_thinking", true}}}}) == 0);
    // wrong types name the field
    std::string message;
    CHECK(resolve({{"chat_template_kwargs", "yes"}}, &message) == -1);
    CHECK(message.find("chat_template_kwargs") != std::string::npos);
    CHECK(resolve({{"chat_template_kwargs", {{"enable_thinking", "yes"}}}}, &message) == -1);
    CHECK(message.find("chat_template_kwargs.enable_thinking") != std::string::npos);
    CHECK(resolve({{"chat_template_kwargs", {{"enable_thinking", 1}}}}) == -1);
    // an agreeing native control is accepted, a contradicting one is not
    CHECK(resolve({{"think", true}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"think", false}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == 2);
    CHECK(resolve({{"reasoning_effort", "none"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == 2);
    CHECK(resolve({{"reasoning_effort", "high"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"reasoning_effort", "minimal"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"reasoning_effort", "xhigh"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"reasoning_effort", "max"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == 1);
    CHECK(resolve({{"think", false}, {"chat_template_kwargs", {{"enable_thinking", true}}}}, &message) == -1);
    CHECK(message.find("think") != std::string::npos);
    CHECK(resolve({{"think", true}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == -1);
    CHECK(resolve({{"reasoning_effort", "none"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == -1);
    CHECK(resolve({{"reasoning_effort", "low"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == -1);
    CHECK(resolve({{"reasoning_effort", "minimal"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}, &message) == -1);
    CHECK(message.find("reasoning_effort") != std::string::npos);
    CHECK(resolve({{"reasoning_effort", "xhigh"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}, &message) == -1);
    CHECK(message.find("reasoning_effort") != std::string::npos);
    CHECK(resolve({{"reasoning_effort", "max"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}, &message) == -1);
    CHECK(message.find("reasoning_effort") != std::string::npos);
    // Hy-Memory's no_think is off
    CHECK(resolve({{"reasoning_effort", "no_think"}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == 2);
    CHECK(resolve({{"reasoning_effort", "no_think"}, {"chat_template_kwargs", {{"enable_thinking", true}}}}) == -1);
    // null native controls count as absent
    CHECK(resolve({{"think", nullptr}, {"chat_template_kwargs", {{"enable_thinking", false}}}}) == 2);
    // without the nested field the native controls are not examined here
    CHECK(resolve({{"think", false}, {"reasoning_effort", "high"}}) == 0);
}

void test_gemma4_nullable_types() {
    std::printf("gemma4 template gets nullable types in its own form\n");
    const json tools = json::array({tool(
        "f", object_schema({
                 {"note", {{"type", {"string", "null"}}}},
                 {"tags", {{"type", "array"}, {"items", {{"type", {"null", "integer"}}}}}},
                 {"one", {{"type", {"string"}}}},
                 {"either", {{"type", {"string", "number"}}}},
                 {"either_or_null", {{"type", {"string", "number", "null"}}}},
                 {"only_null", {{"type", {"null"}}}},
                 {"shape", {{"type", "object"}, {"enum", {{{"type", {"string", "null"}}}}}}},
                 {"labels", {{"type", "object"}, {"additionalProperties", {{"type", {"string", "null"}}}}}},
                 {"mixed_items", {{"type", "array"}, {"items", {{"type", {"string", "integer"}}}}}},
                 {"one_item", {{"type", "array"}, {"items", {{"type", {"integer"}}}}}},
                 // anyOf is left as it is: the template renders it as an empty type, and does not fail
                 {"maybe", {{"anyOf", {{{"type", "string"}}, {{"type", "null"}}}}}},
             }))});
    const json out = gemma4_template_tools(tools)[0]["function"]["parameters"]["properties"];
    CHECK(out["note"] == (json{{"type", "string"}, {"nullable", true}}));
    CHECK(out["tags"]["items"] == (json{{"type", "integer"}, {"nullable", true}}));
    CHECK(out["one"] == (json{{"type", "string"}}));
    CHECK(out["either"] == (json{{"type", "string"}}));
    CHECK(out["either_or_null"] == (json{{"type", "string"}, {"nullable", true}}));
    CHECK(out["only_null"] == (json{{"type", "null"}}));
    // a literal value is not a schema, even when it looks like one
    CHECK(out["shape"]["enum"][0] == (json{{"type", {"string", "null"}}}));
    CHECK(out["labels"]["additionalProperties"] == (json{{"type", "string"}, {"nullable", true}}));
    // an items union stays a list, which the template writes type by type; one type is unwrapped
    CHECK(out["mixed_items"]["items"] == (json{{"type", {"string", "integer"}}}));
    CHECK(out["one_item"]["items"] == (json{{"type", "integer"}}));
    CHECK(out["maybe"] == (json{{"anyOf", {{{"type", "string"}}, {{"type", "null"}}}}}));
    // what the template does with a parameter's type, which minja cannot do to a list
    auto tmpl = minja::Parser::parse("{{ value['type'] | upper }}{% if value['nullable'] %} nullable{% endif %}",
                                     {true, true, false});
    auto render = [&](const char* name) {
        return tmpl->render(minja::Context::make(minja::Value(json{{"value", out[name]}})));
    };
    CHECK_EQ(render("note"), "STRING nullable");
    CHECK_EQ(render("one"), "STRING");
    CHECK_EQ(render("either"), "STRING");
    CHECK_EQ(render("either_or_null"), "STRING nullable");
}

/// \brief One tool whose string parameter has length bounds, as test_tool_calls.py sends it
const json NOTE_TOOLS = json::array({tool(
    "save_note", object_schema({{"text", {{"type", "string"}, {"minLength", 2}, {"maxLength", 6}, {"pattern", "\\S"}}},
                                {"tags", {{"type", "array"}, {"items", {{"type", "string"}, {"maxLength", 3}}}}}},
                               {"text"}))});

chat_constraint_request note_request() {
    chat_constraint_request request = tools_request(chat_tool_choice::FUNCTION, "save_note");
    request.tools = &NOTE_TOOLS;
    return request;
}

void test_gemma4_string_length() {
    std::printf("gemma4 grammar holds a string to its minLength/maxLength\n");
    grammar_fixture grammar(chat_format_make(chat_format_kind::GEMMA4, true));
    auto note = [](const std::string& text, const std::string& more = "") {
        return "<|tool_call>call:save_note{" + more + "text:<|\"|>" + text + "<|\"|>}<tool_call|>";
    };
    CHECK(grammar.takes(note_request(), note("ab")));
    CHECK(grammar.takes(note_request(), note("abcdef")));
    CHECK(!grammar.takes(note_request(), note("a")));
    CHECK(!grammar.takes(note_request(), note("abcdefg")));
    // "<" counts as one character, and "<|" still cannot occur in the text
    CHECK(grammar.takes(note_request(), note("a<b")));
    CHECK(grammar.takes(note_request(), note("abcd<e")));
    CHECK(!grammar.takes(note_request(), note("abcde<f")));
    CHECK(grammar.takes(note_request(), note("<a")));
    CHECK(!grammar.takes(note_request(), note("a<|b")));
    // array items keep their bounds too
    CHECK(grammar.takes(note_request(), note("ab", "tags:[<|\"|>x<|\"|>,<|\"|>xyz<|\"|>],")));
    CHECK(!grammar.takes(note_request(), note("ab", "tags:[<|\"|>wxyz<|\"|>],")));
}


void test_gemma4_nested_objects() {
    std::printf("gemma4 grammar holds nested objects to their declared properties\n");
    grammar_fixture grammar(chat_format_make(chat_format_kind::GEMMA4, true));
    const json caption = {{"type", "string"}, {"minLength", 1}, {"maxLength", 512}, {"pattern", "\\S"}};
    const json point = {{"type", "object"}, {"required", {"x"}}, {"additionalProperties", false},
                        {"properties", {{"x", {{"type", "number"}}}, {"label", {{"type", "string"}}}}}};
    // test_tool_calls.py function_nested_long_bounded_pattern, plus a list of objects and an open object
    static const json tools = json::array({tool(
        "draw_chart", object_schema({{"spec", {{"type", "object"}, {"required", {"caption"}}, {"additionalProperties", false},
                                               {"properties", {{"caption", caption},
                                                               {"points", {{"type", "array"}, {"items", point}}}}}}},
                                     {"extra", {{"type", "object"}}}},
                                    {"spec"}))});
    chat_constraint_request request;
    request.tools = &tools;
    request.tool_choice = chat_tool_choice::FUNCTION;
    request.function_name = "draw_chart";
    request.allow_reasoning = false;
    const std::string Q = "<|\"|>";
    auto call = [](const std::string& args) { return "<|tool_call>call:draw_chart{" + args + "}<tool_call|>"; };
    CHECK(grammar.takes(request, call("spec:{caption:" + Q + "Monthly sales" + Q + "}")));
    // a key the nested object does not declare, before or after the declared one
    CHECK(!grammar.takes(request, call("spec:{caption:" + Q + "x" + Q + ",data:" + Q + "y" + Q + "}")));
    CHECK(!grammar.takes(request, call("spec:{data:" + Q + "y" + Q + ",caption:" + Q + "x" + Q + "}")));
    // a required nested property, and its minLength, which stays when maxLength is past the repeat limit
    CHECK(!grammar.takes(request, call("spec:{}")));
    CHECK(!grammar.takes(request, call("spec:{caption:" + Q + Q + "}")));
    // objects in a list keep their properties too, in the template's sorted key order
    CHECK(grammar.takes(request, call("spec:{caption:" + Q + "c" + Q + ",points:[{label:" + Q + "a" + Q + ",x:1},{x:2.5}]}")));
    CHECK(!grammar.takes(request, call("spec:{caption:" + Q + "c" + Q + ",points:[{x:1,y:2}]}")));
    CHECK(!grammar.takes(request, call("spec:{caption:" + Q + "c" + Q + ",points:[{label:" + Q + "a" + Q + "}]}")));
    CHECK(!grammar.takes(request, call("spec:{caption:" + Q + "c" + Q + ",points:[{x:1,label:" + Q + "a" + Q + "}]}")));
    // an object that does not close its properties takes any keys
    CHECK(grammar.takes(request, call("extra:{anything:1,more:" + Q + "x" + Q + "},spec:{caption:" + Q + "c" + Q + "}")));
}

void test_lfm2_nested_objects() {
    std::printf("lfm2 grammar holds nested objects to their declared properties\n");
    grammar_fixture grammar(chat_format_make(chat_format_kind::LFM2_PYTHONIC, true));
    const json caption = {{"type", "string"}, {"minLength", 1}, {"maxLength", 512}, {"pattern", "\\S"}};
    const json point = {{"type", "object"}, {"required", {"x"}}, {"additionalProperties", false},
                        {"properties", {{"x", {{"type", "number"}}}, {"label", {{"type", "string"}}}}}};
    // test_tool_calls.py function_nested_long_bounded_pattern (#1514), plus a list of objects and an open object
    static const json tools = json::array({tool(
        "draw_chart", object_schema({{"spec", {{"type", "object"}, {"required", {"caption"}}, {"additionalProperties", false},
                                               {"properties", {{"caption", caption},
                                                               {"points", {{"type", "array"}, {"items", point}}}}}}},
                                     {"extra", {{"type", "object"}}}},
                                    {"spec"}))});
    chat_constraint_request request;
    request.tools = &tools;
    request.tool_choice = chat_tool_choice::FUNCTION;
    request.function_name = "draw_chart";
    request.allow_reasoning = false;
    auto call = [](const std::string& args) { return "<|tool_call_start|>[draw_chart(" + args + ")]<|tool_call_end|>"; };
    CHECK(grammar.takes(request, call("spec={\"caption\": \"Monthly sales\"}")));
    CHECK(grammar.takes(request, call("spec={'caption':'Monthly sales'}")));
    // a key the nested object does not declare, before or after the declared one
    CHECK(!grammar.takes(request, call("spec={\"caption\": \"x\", \"type\": \"bar\"}")));
    CHECK(!grammar.takes(request, call("spec={\"type\": \"bar\", \"caption\": \"x\"}")));
    // a bare key is the argument list's form, not a dict's
    CHECK(!grammar.takes(request, call("spec={caption=\"x\"}")));
    // a required nested property, and its minLength, which stays when maxLength is past the repeat limit
    CHECK(!grammar.takes(request, call("spec={}")));
    CHECK(!grammar.takes(request, call("spec={\"caption\": \"\"}")));
    // objects in a list keep their properties too, in declaration order
    CHECK(grammar.takes(request, call("spec={\"caption\": \"c\", \"points\": [{\"x\": 1, \"label\": \"a\"}, {\"x\": 2.5}]}")));
    CHECK(!grammar.takes(request, call("spec={\"caption\": \"c\", \"points\": [{\"x\": 1, \"y\": 2}]}")));
    CHECK(!grammar.takes(request, call("spec={\"caption\": \"c\", \"points\": [{\"label\": \"a\"}]}")));
    // an object that does not close its properties takes any keys
    CHECK(grammar.takes(request, call("spec={\"caption\": \"c\"}, extra={\"anything\": 1, \"more\": \"x\"}")));
}

void test_lfm2_string_length() {
    std::printf("lfm2 grammar holds a string to its minLength/maxLength\n");
    grammar_fixture grammar(chat_format_make(chat_format_kind::LFM2_PYTHONIC, true));
    auto note = [](const std::string& text) {
        return "<|tool_call_start|>[save_note(text=" + text + ")]<|tool_call_end|>";
    };
    CHECK(grammar.takes(note_request(), note("\"abcdef\"")));
    CHECK(grammar.takes(note_request(), note("'ab'")));
    CHECK(!grammar.takes(note_request(), note("\"a\"")));
    CHECK(!grammar.takes(note_request(), note("\"abcdefg\"")));
    // an escape is one character of the value
    CHECK(grammar.takes(note_request(), note("\"abcd\\\"e\"")));
    CHECK(!grammar.takes(note_request(), note("\"abcde\\\"f\"")));
}

chat_constraint_request string_schema_request(const json& property) {
    chat_constraint_request request;
    request.allow_reasoning = false;
    request.json_schema = {{"type", "object"}, {"properties", {{"v", property}}}, {"required", {"v"}},
                           {"additionalProperties", false}};
    return request;
}

void test_string_pattern() {
    std::printf("a string pattern matches anywhere, as JSON Schema reads it\n");
    grammar_fixture grammar(HERMES);
    auto takes = [&grammar](const json& property, const std::string& value) {
        return grammar.takes(string_schema_request(property), "{\"v\": \"" + value + "\"}");
    };
    auto pattern = [](const std::string& p) { return json{{"type", "string"}, {"pattern", p}}; };
    CHECK(takes(pattern("\\S"), "Paris"));
    CHECK(takes(pattern("\\S"), "a"));
    CHECK(!takes(pattern("\\S"), " "));
    CHECK(takes(pattern("\\d{5}"), "zip 90210"));
    // anchored at both ends: as sent
    CHECK(takes(pattern("^\\d{4}$"), "2024"));
    CHECK(!takes(pattern("^\\d{4}$"), "x2024"));
    CHECK(takes(pattern("^ab"), "abc"));
    CHECK(!takes(pattern("^ab"), "cab"));
    CHECK(takes(pattern("^$"), ""));
    CHECK(!takes(pattern("^$"), "a"));
    // each alternative keeps its own anchor
    CHECK(takes(pattern("^a|b"), "ax"));
    CHECK(takes(pattern("^a|b"), "xbx"));
    CHECK(!takes(pattern("^a|b"), "xa"));
    // an anchor inside a group, which xgrammar would ignore: left as sent
    CHECK(takes(pattern("(?:^abc)"), "abc"));
    CHECK(!takes(pattern("(?:^abc)"), "xabc"));
    // padding never ends the string: a non-ASCII pattern is compiled without xgrammar's
    // JSON string guard, where ".*" took "x\", \"k\": \"y" and added a key
    CHECK(takes(pattern("(\xC3\xA9|x)"), "ax"));
    CHECK(!takes(pattern("(\xC3\xA9|x)"), "x\", \"k\": \"y"));
    // a lone class folds its length bounds
    const json bounded = {{"type", "string"}, {"minLength", 2}, {"maxLength", 5}, {"pattern", "\\S"}};
    CHECK(takes(bounded, "abcde"));
    CHECK(!takes(bounded, "abcdef"));
    CHECK(!takes(bounded, "a"));
    // past xgrammar's repetition limit the bounds stay and the pattern goes, nested too
    const json caption = {{"type", "string"}, {"minLength", 1}, {"maxLength", 512}, {"pattern", "\\S"}};
    chat_constraint_request nested = string_schema_request(
        {{"type", "object"}, {"properties", {{"caption", caption}}}, {"required", {"caption"}}, {"additionalProperties", false}});
    CHECK(grammar.takes(nested, "{\"v\": {\"caption\": \"Monthly sales\"}}"));
}

void test_string_pattern_inline_flag() {
    std::printf("a pattern opening with an inline flag is left as sent\n");
    grammar_fixture grammar(HERMES);
    // padded, it would read ".*((?i)abc).*", which xgrammar cannot build
    CHECK(grammar.takes(string_schema_request({{"type", "string"}, {"pattern", "(?i)abc"}}), "{\"v\": \"abc\"}"));
}

void test_schema_literals_untouched() {
    std::printf("literal values and \"not\" are not rewritten as schemas\n");
    grammar_fixture grammar(HERMES);
    // a property named like a keyword is still a schema
    chat_constraint_request request;
    request.allow_reasoning = false;
    request.json_schema = {{"type", "object"},
                           {"properties", {{"default", {{"type", "string"}, {"pattern", "\\S"}}}}},
                           {"required", {"default"}},
                           {"additionalProperties", false}};
    CHECK(grammar.takes(request, "{\"default\": \"Paris\"}"));
    // an enum value shaped like a string schema is a value: it is matched as sent
    request.json_schema = {{"type", "object"},
                           {"properties", {{"v", {{"enum", {{{"type", "string"}, {"pattern", "\\S"}}}}}}}},
                           {"required", {"v"}},
                           {"additionalProperties", false}};
    CHECK(grammar.takes(request, "{\"v\": {\"type\":\"string\",\"pattern\":\"\\\\S\"}}"));
}

void test_positional_tool_results() {
    auto shelf = [](const char* id, const char* args) {
        auto c = call("read_shelf", args);
        c["id"] = id;
        return c;
    };
    const json assistant = {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array({
        shelf("z", R"({"shelf":"red"})"), shelf("a", R"({"shelf":"blue"})"), shelf("m", R"({"shelf":"green"})")})}};
    const json red = {{"role", "tool"}, {"tool_call_id", "z"}, {"content", "731"}};
    const json blue = {{"role", "tool"}, {"tool_call_id", "a"}, {"content", "482"}};
    const json green = {{"role", "tool"}, {"tool_call_id", "m"}, {"content", json::array({
        {{"type", "text"}, {"text", "993"}}})}};
    const json boundary = {{"role", "user"}, {"content", "again"}};
    const json group = json::array({assistant, red, blue, green});
    // Two outstanding groups may reuse the same IDs; keep every part of the messages intact.
    for (const json& separator : {boundary, json{{"role", "assistant"}, {"content", "done"}}}) {
        json history = {assistant, green, red, blue, separator, assistant, blue, green, red};
        CHECK(!flm::chat::order_parallel_tool_results(history));
        CHECK(history == json::array({assistant, red, blue, green, separator, assistant, red, blue, green}));
    }
    auto invalid = [](json history, const std::string& path) {
        auto err = flm::chat::order_parallel_tool_results(history);
        CHECK(err && err->param == path && !err->message.empty());
    };
    for (const json& bad_id : {json(nullptr), json(7), json("")}) {
        json history = group;
        history[0]["tool_calls"][1]["id"] = bad_id;
        invalid(history, "messages[0].tool_calls[1].id");
        history = group;
        history[2]["tool_call_id"] = bad_id;
        invalid(history, "messages[2].tool_call_id");
    }
    json missing = group;
    missing[0]["tool_calls"][1].erase("id");
    invalid(missing, "messages[0].tool_calls[1].id");
    invalid(json::array({assistant, blue, green, boundary, red}), "messages[0].tool_calls[0].id");
    invalid(json::array({assistant, blue, green, assistant, red}), "messages[0].tool_calls[0].id");
    invalid(json::array({assistant, blue, green}), "messages[0].tool_calls[0].id");
    invalid(json::array({assistant, red, blue, green, red}), "messages[4].tool_call_id");
    json single = assistant;
    single["tool_calls"] = json::array({assistant["tool_calls"][0]});
    json history = json::array({single, red});
    CHECK(!flm::chat::order_parallel_tool_results(history));
    CHECK(history == json::array({single, red}));
}

// ---------------------------------------------------------------- glm xml (Laguna 2.1)

void test_glm_detection() {
    std::printf("a template that writes <arg_key>/<arg_value> is GLM XML, ahead of Hermes\n");
    auto no_token = [](const std::string&) { return false; };
    const chat_format_spec spec = chat_format_detect("<think></think>" + GLM_RENDER_CALLS, no_token);
    CHECK_EQ(chat_format_name(spec.kind), "glm_xml");
    CHECK(spec.has_reasoning());
    CHECK_EQ(spec.tool_start, "<tool_call>");
    CHECK_EQ(spec.tool_end, "</tool_call>");
    // Nemotron 3.5 and Step 3.5 write Qwen XML inside <tool_call>
    CHECK(chat_format_detect("<tool_call>\n<function=f>\n<parameter=k>\n", no_token).kind == chat_format_kind::QWEN_XML);
    CHECK(chat_format_detect("<tool_call>\n{\"name\": f}\n</tool_call>", no_token).kind == chat_format_kind::HERMES_JSON);
    // Hy-Memory (NPU) puts <tool_sep> after the name: it stays on Hermes
    CHECK(chat_format_detect("<tool_calls>\n<tool_call>f<tool_sep>\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n"
                             "</tool_call>\n</tool_calls>",
                             no_token)
              .kind == chat_format_kind::HERMES_JSON);
}

void test_glm_parse() {
    std::printf("glm xml: the calls Laguna's template renders parse back\n");
    auto one = [](const json& c) {
        chat_msg msg = parse(GLM_XML, render_glm_calls(json::array({c})));
        return msg.tool_calls.size() == 1 ? msg.tool_calls[0].name + " " + msg.tool_calls[0].arguments
                                          : std::string("<no call>");
    };
    CHECK_EQ(one(call("ping", json::object())), "ping {}");
    CHECK_EQ(one(call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})),
             "get_weather {\"city\":\"Paris\",\"unit\":\"celsius\"}");
    CHECK_EQ(one(call("set_flag", {{"on", true}, {"count", 3}})), "set_flag {\"on\":true,\"count\":3}");
    // a string is written raw, so a string schema keeps what looks like a number; the rest is JSON
    CHECK_EQ(one(call("lookup", {{"zip", "90210"}, {"limit", 5}, {"code", "007"}, {"filter", {{"a", 1}}}})),
             "lookup {\"zip\":\"90210\",\"limit\":5,\"code\":\"007\",\"filter\":{\"a\":1}}");
    CHECK_EQ(one(call("write_file", {{"path", "a.md"}, {"content", "line 1\nuse <tool_call> here\n"}})),
             "write_file {\"path\":\"a.md\",\"content\":\"line 1\\nuse <tool_call> here\\n\"}");
    CHECK_EQ(one(call("write_file", {{"path", "caf\xC3\xA9"}, {"content", "\xE2\x9C\x93"}})),
             "write_file {\"path\":\"caf\xC3\xA9\",\"content\":\"\xE2\x9C\x93\"}");

    std::printf("glm xml: text, reasoning and parallel calls around it\n");
    const std::string two =
        render_glm_calls(json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})}));
    chat_msg msg = parse(GLM_XML, "<think>Need both.</think>Checking." + two);
    CHECK_EQ(msg.reasoning, "Need both.");
    CHECK_EQ(msg.content, "Checking.");
    CHECK(msg.tool_calls.size() == 2);
    // a call opens with a name, then <arg_key> or </tool_call>; the tag in prose is text
    const std::string prose = "Each call goes in a <tool_call> tag, closed by </tool_call>. A <tool_call>name is fine.";
    msg = parse(GLM_XML, prose);
    CHECK_EQ(msg.content, prose);
    CHECK(msg.tool_calls.empty());
    check_prefix_stable(GLM_XML, prose, "glm prose tag");

    std::printf("glm xml: streams only grow\n");
    const std::vector<std::string> texts = {
        two,
        "<think>plan</think>Let me check." +
            render_glm_calls(json::array({call("lookup", {{"zip", "90210"}, {"limit", 3}, {"filter", {{"a", 1}}}})})),
        render_glm_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a</arg_key>b<arg_value>c"}})})),
    };
    for (size_t i = 0; i < texts.size(); i++) {
        check_prefix_stable(GLM_XML, texts[i], ("glm stream " + std::to_string(i)).c_str());
    }
    // a string streams as it comes, held back from a close still being written
    msg = parse(GLM_XML, "<tool_call>write_file<arg_key>content</arg_key><arg_value>hello wor", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello wor");
    msg = parse(GLM_XML, "<tool_call>write_file<arg_key>content</arg_key><arg_value>hello</arg_v", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello");
    // a name still being written is no call yet, nor text
    msg = parse(GLM_XML, "Sure.<tool_call>get_wea", true);
    CHECK_EQ(msg.content, "Sure.");
    CHECK(msg.tool_calls.empty());
    // a generation cut off inside a value keeps what it wrote
    msg = parse(GLM_XML, "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"city\":\"Paris\"}");
    // a continued message that stops inside a call hands the call on
    CHECK_EQ(chat_format_prefill(GLM_XML, "Checking.<tool_call>get_weather<arg_key>city</arg_key><arg_value>", true, true),
             "<tool_call>get_weather<arg_key>city</arg_key><arg_value>");
}

void test_glm_grammar() {
    std::printf("glm xml grammar takes every call Laguna's template renders\n");
    grammar_fixture grammar(GLM_XML);
    const std::vector<std::pair<const char*, json>> calls = {
        {"no arguments", json::array({call("ping", json::object())})},
        {"no parameters schema", json::array({call("now", json::object())})},
        {"bare object schema", json::array({call("status", {{"any", "thing"}, {"n", 2}})})},
        {"one argument", json::array({call("get_weather", {{"city", "Paris"}})})},
        {"optional argument", json::array({call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})})},
        {"value with markup", json::array({call("write_file", {{"path", "a.xml"}, {"content", "<a>\n  <arg_value>1</a>\n"}})})},
        {"boolean and integer", json::array({call("set_flag", {{"on", true}, {"count", 3}})})},
        {"raw strings and JSON values",
         json::array({call("lookup", {{"zip", "90210"}, {"limit", 5}, {"code", "007"}, {"level", "2"}, {"note", "n"},
                                      {"anything", "x"}, {"filter", {{"a", 1}}}})})},
        {"parallel", json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})})},
    };
    for (const auto& [label, c] : calls) {
        grammar.accepts(tools_request(), render_glm_calls(c), label);
        grammar.accepts(tools_request(chat_tool_choice::REQUIRED), render_glm_calls(c), label);
    }
    grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "get_weather"),
                    render_glm_calls(json::array({call("get_weather", {{"city", "Paris"}})})), "forced call");
    grammar.accepts(tools_request(), "Let me check." + render_glm_calls(json::array({call("ping", json::object())})),
                    "text before the call");

    std::printf("glm xml grammar holds a call to its tool's schema\n");
    auto takes = [&grammar](const json& c) { return grammar.takes(tools_request(), render_glm_calls(json::array({c}))); };
    CHECK(!takes(call("get_weather", {{"city", "Paris"}, {"unit", "kelvin"}})));
    CHECK(!takes(call("get_weather", {{"city", "Paris"}, {"country", "FR"}})));
    CHECK(!takes(call("get_weather", {{"unit", "celsius"}})));
    CHECK(!takes(call("set_flag", {{"on", "yes"}})));
    CHECK(!takes(call("unknown", json::object())));
    // a raw value holds neither its own end nor the call's
    CHECK(!grammar.takes(tools_request(), "<tool_call>write_file<arg_key>path</arg_key><arg_value>p</arg_value>"
                                          "<arg_key>content</arg_key><arg_value>a</tool_call>b</arg_value></tool_call>"));
    chat_constraint_request one_call = tools_request();
    one_call.parallel_tool_calls = false;
    CHECK(!grammar.takes(one_call, render_glm_calls(json::array({call("ping", json::object()), call("ping", json::object())}))));
}

void test_glm_string_length() {
    std::printf("glm xml grammar holds a raw string to its minLength/maxLength\n");
    grammar_fixture grammar(GLM_XML);
    auto note = [](const std::string& text, const std::string& more = "") {
        return "<tool_call>save_note<arg_key>text</arg_key><arg_value>" + text + "</arg_value>" + more + "</tool_call>";
    };
    CHECK(grammar.takes(note_request(), note("ab")));
    CHECK(grammar.takes(note_request(), note("abcdef")));
    CHECK(!grammar.takes(note_request(), note("a")));
    CHECK(!grammar.takes(note_request(), note("abcdefg")));
    // "<" counts as one character, and "</" still cannot occur in the text
    CHECK(grammar.takes(note_request(), note("a<b")));
    CHECK(grammar.takes(note_request(), note("abcd<e")));
    CHECK(!grammar.takes(note_request(), note("abcde<f")));
    CHECK(!grammar.takes(note_request(), note("a</b")));
    // array items, written as JSON, keep their bounds too
    CHECK(grammar.takes(note_request(), note("ab", "<arg_key>tags</arg_key><arg_value>[\"x\", \"xyz\"]</arg_value>")));
    CHECK(!grammar.takes(note_request(), note("ab", "<arg_key>tags</arg_key><arg_value>[\"wxyz\"]</arg_value>")));
}

// ---------------------------------------------------------------- minja on the new templates

void test_minja_tojson_ensure_ascii() {
    std::printf("minja's tojson takes ensure_ascii, as the Step 3.5 and Laguna 2.1 templates write it\n");
    auto render = [](const std::string& source, const json& context) {
        auto tmpl = minja::Parser::parse(source, {true, true, false});
        return tmpl->render(minja::Context::make(minja::Value(context)));
    };
    const json ctx = {{"v", {{"city", "Z\xC3\xBCrich \xE2\x9C\x93 \xF0\x9F\x98\x80"}, {"n", 1}}}};
    const std::string raw = "{\"city\": \"Z\xC3\xBCrich \xE2\x9C\x93 \xF0\x9F\x98\x80\", \"n\": 1}";
    CHECK_EQ(render("{{ v | tojson }}", ctx), raw);
    CHECK_EQ(render("{{ v | tojson(ensure_ascii=False) }}", ctx), raw);
    CHECK_EQ(render("{{ v | tojson(ensure_ascii=True) }}", ctx),
             "{\"city\": \"Z\\u00fcrich \\u2713 \\ud83d\\ude00\", \"n\": 1}");
    CHECK_EQ(render("{{ v | tojson(indent=2, ensure_ascii=False) }}", json{{"v", {{"a", 1}}}}), "{\n  \"a\": 1\n}");
}

void test_minja_call_postfix() {
    std::printf("minja indexes and calls on the result of a call, as the Step 3.5 template does\n");
    auto render = [](const std::string& source, const json& context) {
        auto tmpl = minja::Parser::parse(source, {true, true, false});
        return tmpl->render(minja::Context::make(minja::Value(context)));
    };
    // Step-3.5-Flash's search for the last user query that is not a tool response
    const std::string last_query =
        "{% macro render_content(content) %}{% if content is string %}{{- content }}{% endif %}{% endmacro %}"
        "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}"
        "{%- for message in messages[::-1] %}"
        "{%- set index = (messages|length - 1) - loop.index0 %}"
        "{%- if ns.multi_step_tool and message.role == \"user\" and render_content(message.content) is string and "
        "not(render_content(message.content).startswith('<tool_response>') and "
        "render_content(message.content).endswith('</tool_response>')) %}"
        "{%- set ns.multi_step_tool = false %}{%- set ns.last_query_index = index %}"
        "{%- endif %}{%- endfor %}{{ ns.last_query_index }}";
    const json messages = json::array({
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", "Checking."}},
        {{"role", "user"}, {"content", "<tool_response>18 C</tool_response>"}},
    });
    CHECK_EQ(render(last_query, json{{"messages", messages}}), "0");
    CHECK_EQ(render("{{ range(5)[2] }} {{ namespace(a=7).a }} {{ 'Ab'.upper().lower() }}", json::object()), "2 7 ab");
}

// Laguna-XS-2.1's chat_template.jinja without its comments and its literal BOS
const std::string LAGUNA_TEMPLATE = R"JINJA(
{%- set enable_thinking = enable_thinking | default(false) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set system_message = "You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through natural language conversations." -%}
{%- if messages and messages[0].role == "system" -%}
  {%- set system_message = messages[0].content -%}
  {%- set messages = messages[1:] -%}
{%- endif -%}
{%- set has_sys = system_message and system_message.strip() -%}
{%- if has_sys or tools or enable_thinking -%}
  {{- "<system>" -}}
  {%- if has_sys -%}
    {{- system_message.rstrip() -}}
    {%- if tools -%}{{- "\n\n" -}}{%- endif -%}
  {%- endif -%}
  {%- if tools -%}
    {{- "### Tools\n\n" -}}
    {{- "You may call functions to assist with the user query.\n" -}}
    {{- "All available function signatures are listed below:\n" -}}
    {{- "<available_tools>\n" -}}
    {%- for tool in tools -%}
      {{- (tool | tojson) ~ "\n" -}}
    {%- endfor -%}
    {{- "</available_tools>" -}}
  {%- endif -%}
  {{- "</system>\n" -}}
{%- endif -%}
{%- for message in messages -%}
  {%- set content = message.content if message.content is string else "" -%}
  {%- if message.role == "user" -%}
    {{- "<user>" + content + "</user>\n" -}}
  {%- elif message.role == "assistant" -%}
    {%- generation -%}
      {{- "<assistant>" -}}
      {%- set reasoning_content = '' -%}
      {%- if message.reasoning is string -%}
        {%- set reasoning_content = message.reasoning -%}
      {%- elif message.reasoning_content is string -%}
        {%- set reasoning_content = message.reasoning_content -%}
      {%- endif -%}
      {%- if enable_thinking -%}
        {{- '<think>' + reasoning_content + '</think>' -}}
      {%- else -%}
        {{- '</think>' -}}
      {%- endif -%}
      {%- if content -%}
        {{- content -}}
      {%- endif -%}
      {%- if message.tool_calls -%}
        {%- for tool_call in message.tool_calls -%}
          {%- set function_data = tool_call.function -%}
          {{- '<tool_call>' + function_data.name -}}
          {%- set _args = function_data.arguments -%}
          {%- for k, v in _args.items() -%}
            {{- "<arg_key>" ~ k ~ "</arg_key>" -}}
            {{- "<arg_value>" -}}{{- v | tojson(ensure_ascii=False) if v is not string else v -}}{{- "</arg_value>" -}}
          {%- endfor -%}
          {{- "</tool_call>" -}}
        {%- endfor -%}
      {%- endif -%}
      {{- "</assistant>\n" -}}
    {%- endgeneration -%}
  {%- elif message.role == "tool" -%}
    {{- "<tool_response>" + content + "</tool_response>\n" -}}
  {%- elif message.role == "system" -%}
    {{- "<system>" + content + "</system>\n" -}}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {{- "<assistant>" -}}
  {%- if enable_thinking -%}
    {{- '<think>' -}}
  {%- else -%}
    {{- '</think>' -}}
  {%- endif -%}
{%- endif -%}
)JINJA";

void test_glm_template_capabilities() {
    std::printf("minja renders Laguna's tool calls and tool responses itself, not as polyfilled JSON\n");
    minja::chat_template laguna(LAGUNA_TEMPLATE, "", "");
    const minja::chat_template_caps& caps = laguna.original_caps();
    CHECK(caps.supports_tools);
    CHECK(caps.supports_tool_calls);
    CHECK(caps.requires_object_arguments);
    CHECK(caps.supports_tool_responses);
    // Hy-Memory's calls, with <tool_sep> after the name, keep the polyfills
    minja::chat_template hy_memory("{%- for message in messages -%}"
                                   "{%- if message.tool_calls -%}"
                                   "{%- for tool in message.tool_calls -%}"
                                   "{{- '<tool_call>' + tool.function.name + '<tool_sep>\\n' -}}"
                                   "{%- for key, value in tool.function.arguments.items() -%}"
                                   "{{- '<arg_key>' + key + '</arg_key>\\n<arg_value>' + value + '</arg_value>\\n' -}}"
                                   "{%- endfor -%}"
                                   "{{- '</tool_call>\\n' -}}"
                                   "{%- endfor -%}"
                                   "{%- else -%}{{- message.content -}}{%- endif -%}"
                                   "{%- endfor -%}",
                                   "", "");
    CHECK(!hy_memory.original_caps().supports_tool_calls);
    minja::chat_template_inputs inputs;
    // as an OpenAI client sends it back: the arguments are a JSON string
    inputs.messages = json::array({
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({call("get_weather", "{\"city\": \"Paris\", \"days\": 3}")})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "18 C"}},
    });
    inputs.tools = TOOLS;
    const std::string prompt = laguna.apply(inputs);
    CHECK(prompt.find("<assistant></think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
                      "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call></assistant>\n"
                      "<tool_response>18 C</tool_response>\n<assistant></think>") != std::string::npos);
    CHECK(prompt.find("\"tool_calls\"") == std::string::npos);

    // Step 3.5 lists its tools with tojson(ensure_ascii=False); a template that throws there has no tools
    minja::chat_template step("{%- if tools %}<tools>{%- for tool in tools %}\n{{- tool | tojson(ensure_ascii=False) }}"
                              "{%- endfor %}\n</tools>{%- endif %}{%- for m in messages %}{{ m.content }}{%- endfor %}",
                              "", "");
    CHECK(step.original_caps().supports_tools);
}

// Flint 1.1's chat_template.jinja, verbatim
const std::string FLINT_TEMPLATE = R"JINJA({%- macro flint_text(t) -%}
{%- if t is string -%}
{{- t | replace("\x00", "") | replace("<think>", "") | replace("</think>", "") | replace("<|begin_of_text|>", "&lt;|begin_of_text|&gt;") | replace("<|end_of_text|>", "&lt;|end_of_text|&gt;") | replace("<|system|>", "&lt;|system|&gt;") | replace("<|developer|>", "&lt;|developer|&gt;") | replace("<|user|>", "&lt;|user|&gt;") | replace("<|assistant|>", "&lt;|assistant|&gt;") | replace("<|observation|>", "&lt;|observation|&gt;") -}}
{%- else -%}
{{- t -}}
{%- endif -%}
{%- endmacro -%}
{%- set tool_preamble -%}
{%- if tools %}<|system|>
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{%- for tool in tools %}
{%- set fn = tool.function if tool.function is defined else tool %}
{{ fn | tojson(ensure_ascii=False) }}
{%- endfor %}
</tools>

For each function call, output the function name and arguments within the following XML format:
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>
{% endif -%}
{%- endset -%}
{%- set ns = namespace(tools_pending=true) -%}
{%- for m in messages -%}
{%- if ns.tools_pending and m.role != 'system' -%}
{{ tool_preamble }}
{%- set ns.tools_pending = false -%}
{%- endif -%}
{%- if m.role == 'system' -%}
<|system|>{{ flint_text(m.content) }}
{%- elif m.role == 'developer' -%}
<|developer|>{{ flint_text(m.content) }}
{%- elif m.role == 'user' -%}
<|user|>{{ flint_text(m.content) }}
{%- elif m.role == 'assistant' -%}
<|assistant|>
{%- if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif -%}
{%- if m.content %}{{ m.content }}{% endif -%}
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
{%- set fn = tc.function if tc.function is defined else tc -%}
<tool_call>{{ fn.name }}
{%- for k, v in fn.arguments.items() -%}
<arg_key>{{ k }}</arg_key><arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>
{%- endfor -%}
</tool_call>
{%- endfor -%}
{%- endif -%}
{%- elif m.role == 'tool' -%}
<|observation|><tool_response>{{ flint_text(m.content) }}</tool_response>
{%- endif -%}
{%- endfor -%}
{%- if ns.tools_pending -%}
{{ tool_preamble }}
{%- endif -%}
{%- if add_generation_prompt -%}
<|assistant|>
{%- endif -%}
)JINJA";

void test_flint_template() {
    std::printf("Flint's template renders string arguments as GLM XML and lists its tools after the system turns\n");
    auto no_token = [](const std::string&) { return false; };
    CHECK_EQ(chat_format_name(chat_format_detect(FLINT_TEMPLATE, no_token).kind), "glm_xml");
    minja::chat_template flint(FLINT_TEMPLATE, "", "");
    const minja::chat_template_caps& caps = flint.original_caps();
    CHECK(caps.supports_tools);
    CHECK(caps.supports_tool_calls);
    CHECK(caps.requires_object_arguments);
    CHECK(caps.supports_tool_responses);
    minja::chat_template_inputs inputs;
    // as an OpenAI client sends it back: the arguments are a JSON string
    inputs.messages = json::array({
        {{"role", "system"}, {"content", "Be brief."}},
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({call("get_weather", "{\"city\": \"Paris\", \"days\": 3}")})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "18 C"}},
    });
    inputs.tools = TOOLS;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    const std::string prompt = flint.apply(inputs, opt);
    CHECK(prompt.rfind("<|system|>Be brief.<|system|>\n# Tools\n", 0) == 0);
    CHECK(prompt.find("</tools>\n\nFor each function call") != std::string::npos);
    CHECK(prompt.find("</tool_call>\n<|user|>Weather in Paris?<|assistant|><tool_call>get_weather"
                      "<arg_key>city</arg_key><arg_value>Paris</arg_value>"
                      "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>"
                      "<|observation|><tool_response>18 C</tool_response><|assistant|>") != std::string::npos);
    CHECK(prompt.find("\"tool_calls\"") == std::string::npos);

    // flint_text drops NULs and <think> markers from what users write and escapes the turn tokens,
    // which takes minja's replace filter and its "\x00"
    minja::chat_template_inputs typed;
    typed.messages = json::array({{{"role", "user"}, {"content", std::string("a<think>b\0x00</think><|user|>c", 30)}}});
    typed.add_generation_prompt = false;
    CHECK_EQ(flint.apply(typed, opt), "<|user|>abx00&lt;|user|&gt;c");
}

void test_minja_template_exception() {
    std::printf("minja raise_exception throws TemplateException while other errors stay runtime_error\n");
    // Template calling raise_exception inside nested control flow must surface minja::TemplateException
    // with the clean message (so AutoModel::_render_chat_template can turn it into HTTP 400).
    minja::chat_template strict(
        "{%- for m in messages -%}"
        "{%- if m.role == 'bad' -%}{{ raise_exception('roles must alternate') }}{%- endif -%}"
        "{{- m.content -}}"
        "{%- endfor -%}",
        "", "");
    minja::chat_template_inputs inputs;
    inputs.messages = json::array({{{"role", "bad"}, {"content", "hi"}}});
    bool caught_template = false;
    std::string caught_msg;
    try {
        (void)strict.apply(inputs);
    } catch (const minja::TemplateException& e) {
        caught_template = true;
        caught_msg = e.what();
    } catch (const std::exception&) {
        caught_template = false;
    }
    CHECK(caught_template);
    CHECK_EQ(caught_msg, "roles must alternate");

    // Ordinary render errors (e.g. calling an unsupported method) must remain std::runtime_error,
    // NOT minja::TemplateException (so they stay HTTP 500).
    minja::chat_template broken("{{- messages.no_such_method() -}}", "", "");
    inputs.messages = json::array({{{"role", "user"}, {"content", "hi"}}});
    bool caught_runtime_only = false;
    try {
        (void)broken.apply(inputs);
    } catch (const minja::TemplateException&) {
        caught_runtime_only = false;
    } catch (const std::runtime_error&) {
        caught_runtime_only = true;
    }
    CHECK(caught_runtime_only);
}

// ---------------------------------------------------------------- minicpm xml (MiniCPM5)

const chat_format_spec MINICPM_XML = chat_format_make(chat_format_kind::MINICPM_XML, true);

// How MiniCPM5 renders an assistant's tool calls, verbatim from its chat_template.jinja
const std::string MINICPM_RENDER_CALLS = R"JINJA(
{{- content }}
{%- for tool_call in calls %}
    {%- if (loop.first and content) or (not loop.first) %}
        {{- '\n' }}
    {%- endif %}
    {%- if tool_call.function %}
        {%- set tool_call = tool_call.function %}
    {%- endif %}
    {{- '<function name="' ~ tool_call.name ~ '">' }}
    {%- if tool_call.arguments is mapping %}
        {%- set args_dict = tool_call.arguments %}
        {%- for param_name, param_value in args_dict.items() %}
            {%- if param_value is string %}
                {%- set val_str = param_value %}
            {%- else %}
                {%- set val_str = param_value | tojson(ensure_ascii=False) %}
            {%- endif %}
            {{- '<param name="' ~ param_name ~ '">' }}
            {%- if '<' in val_str or '&' in val_str or '\n' in val_str %}
                {{- '<![CDATA[' + val_str + ']]>' }}
            {%- else %}
                {{- val_str }}
            {%- endif %}
            {{- '</param>' }}
        {%- endfor %}
    {%- endif %}
    {{- '</function>' }}
{%- endfor %}
)JINJA";

std::string render_minicpm_calls(const json& calls, const std::string& content = "") {
    auto tmpl = minja::Parser::parse(MINICPM_RENDER_CALLS, {true, true, false});
    return tmpl->render(minja::Context::make(minja::Value(json{{"calls", calls}, {"content", content}})));
}

void test_minicpm_detection() {
    std::printf("a template that writes <function name=..><param name=..> is MiniCPM XML\n");
    auto no_token = [](const std::string&) { return false; };
    const chat_format_spec spec = chat_format_detect("<think></think>" + MINICPM_RENDER_CALLS, no_token);
    CHECK_EQ(chat_format_name(spec.kind), "minicpm_xml");
    CHECK(spec.has_reasoning());
    CHECK_EQ(spec.tool_start, "<function name=\"");
    CHECK_EQ(spec.tool_end, "</function>");
    chat_format_kind kind;
    CHECK(chat_format_from_name("minicpm_xml", kind) && kind == chat_format_kind::MINICPM_XML);
    // Qwen XML writes <function=f> inside <tool_call>: it stays Qwen XML
    CHECK(chat_format_detect("<tool_call>\n<function=f>\n<parameter=k>\n", no_token).kind == chat_format_kind::QWEN_XML);
}

void test_minicpm_parse() {
    std::printf("minicpm xml: the calls MiniCPM5's template renders parse back\n");
    auto one = [](const json& c) {
        chat_msg msg = parse(MINICPM_XML, render_minicpm_calls(json::array({c})));
        return msg.tool_calls.size() == 1 ? msg.tool_calls[0].name + " " + msg.tool_calls[0].arguments
                                          : std::string("<no call>");
    };
    CHECK_EQ(one(call("ping", json::object())), "ping {}");
    CHECK_EQ(one(call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})),
             "get_weather {\"city\":\"Paris\",\"unit\":\"celsius\"}");
    CHECK_EQ(one(call("set_flag", {{"on", true}, {"count", 3}})), "set_flag {\"on\":true,\"count\":3}");
    // a string is written raw, so a string schema keeps what looks like a number; the rest is JSON
    CHECK_EQ(one(call("lookup", {{"zip", "90210"}, {"limit", 5}, {"code", "007"}, {"filter", {{"a", 1}}}})),
             "lookup {\"zip\":\"90210\",\"limit\":5,\"code\":\"007\",\"filter\":{\"a\":1}}");
    // a value with < & or a newline goes in CDATA, which may hold the end tags themselves
    CHECK_EQ(one(call("write_file", {{"path", "a.md"}, {"content", "line 1\nuse </param></function> & <b>\n"}})),
             "write_file {\"path\":\"a.md\",\"content\":\"line 1\\nuse </param></function> & <b>\\n\"}");
    CHECK_EQ(one(call("write_file", {{"path", "caf\xC3\xA9"}, {"content", "\xE2\x9C\x93"}})),
             "write_file {\"path\":\"caf\xC3\xA9\",\"content\":\"\xE2\x9C\x93\"}");
    // JSON that holds < goes in CDATA too
    CHECK_EQ(one(call("lookup", {{"filter", {{"a", 1}, {"b", "<x>"}}}})), "lookup {\"filter\":{\"a\":1,\"b\":\"<x>\"}}");

    std::printf("minicpm xml: text, reasoning and parallel calls around it\n");
    const json pair = json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})});
    chat_msg msg = parse(MINICPM_XML, "<think>\nNeed both.\n</think>\n\n" + render_minicpm_calls(pair, "Checking."));
    CHECK_EQ(msg.reasoning, "Need both.");
    CHECK_EQ(msg.content, "Checking.");
    CHECK(msg.tool_calls.size() == 2);
    // a call opens with a name and ">; the tag in prose is text
    const std::string prose = "A <function name=\"get weather\"> tag is text.";
    msg = parse(MINICPM_XML, prose);
    CHECK_EQ(msg.content, prose);
    CHECK(msg.tool_calls.empty());
    const std::string prose2 = "Write <function name=\"a b\"></function> to call.";
    msg = parse(MINICPM_XML, prose2);
    CHECK_EQ(msg.content, prose2);
    CHECK(msg.tool_calls.empty());
    check_prefix_stable(MINICPM_XML, prose2, "minicpm prose tag");

    std::printf("minicpm xml: streams only grow\n");
    const std::vector<std::string> texts = {
        render_minicpm_calls(pair),
        "<think>\nplan\n</think>\n\n" +
            render_minicpm_calls(json::array({call("lookup", {{"zip", "90210"}, {"limit", 3}, {"filter", {{"a", 1}}}})}),
                                 "Let me check."),
        render_minicpm_calls(json::array({call("write_file", {{"path", "p"}, {"content", "a</param>b</function>c\n]]"}})})),
        render_minicpm_calls(json::array({call("set_flag", {{"on", false}}), call("write_file", {{"path", "q"}, {"content", "x&y"}})})),
    };
    for (size_t i = 0; i < texts.size(); i++) {
        check_prefix_stable(MINICPM_XML, texts[i], ("minicpm stream " + std::to_string(i)).c_str());
    }
    // a string streams as it comes, held back from a close still being written
    msg = parse(MINICPM_XML, "<function name=\"write_file\"><param name=\"content\">hello wor", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello wor");
    msg = parse(MINICPM_XML, "<function name=\"write_file\"><param name=\"content\">hello</par", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello");
    msg = parse(MINICPM_XML, "<function name=\"write_file\"><param name=\"content\"><![CDATA[hello <wor", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"hello <wor");
    msg = parse(MINICPM_XML, "<function name=\"write_file\"><param name=\"content\"><![CDATA[a</function>b]]", true);
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"content\":\"a</function>b");
    // a name still being written is no call yet, nor text
    msg = parse(MINICPM_XML, "Sure.<function name=\"get_wea", true);
    CHECK_EQ(msg.content, "Sure.");
    CHECK(msg.tool_calls.empty());
    // a generation cut off inside a value keeps what it wrote
    msg = parse(MINICPM_XML, "<function name=\"get_weather\"><param name=\"city\">Paris");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"city\":\"Paris\"}");
    // a continued message that stops inside a call hands the call on
    CHECK_EQ(chat_format_prefill(MINICPM_XML, "Checking.\n<function name=\"get_weather\"><param name=\"city\">", true, true),
             "<function name=\"get_weather\"><param name=\"city\">");
}

void test_minicpm_grammar() {
    std::printf("minicpm xml grammar takes every call MiniCPM5's template renders\n");
    grammar_fixture grammar(MINICPM_XML);
    const std::vector<std::pair<const char*, json>> calls = {
        {"no arguments", json::array({call("ping", json::object())})},
        {"no parameters schema", json::array({call("now", json::object())})},
        {"bare object schema", json::array({call("status", {{"any", "thing"}, {"n", 2}})})},
        {"one argument", json::array({call("get_weather", {{"city", "Paris"}})})},
        {"optional argument", json::array({call("get_weather", {{"city", "Paris"}, {"unit", "celsius"}})})},
        {"value in CDATA", json::array({call("write_file", {{"path", "a.xml"}, {"content", "<a>\n  </param>1</a>\n"}})})},
        {"boolean and integer", json::array({call("set_flag", {{"on", true}, {"count", 3}})})},
        {"raw strings and JSON values",
         json::array({call("lookup", {{"zip", "90210"}, {"limit", 5}, {"code", "007"}, {"level", "2"}, {"note", "n"},
                                      {"anything", "x"}, {"filter", {{"a", 1}}}})})},
        {"JSON value in CDATA", json::array({call("status", {{"html", "<b>"}, {"obj", {{"k", "a&b"}}}})})},
        {"parallel", json::array({call("ping", json::object()), call("get_weather", {{"city", "Tokyo"}})})},
    };
    for (const auto& [label, c] : calls) {
        grammar.accepts(tools_request(), render_minicpm_calls(c), label);
        grammar.accepts(tools_request(chat_tool_choice::REQUIRED), render_minicpm_calls(c), label);
    }
    grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "get_weather"),
                    render_minicpm_calls(json::array({call("get_weather", {{"city", "Paris"}})})), "forced call");
    grammar.accepts(tools_request(),
                    render_minicpm_calls(json::array({call("ping", json::object())}), "Let me check."),
                    "text before the call");

    std::printf("minicpm xml grammar holds a call to its tool's schema\n");
    auto takes = [&grammar](const json& c) {
        return grammar.takes(tools_request(), render_minicpm_calls(json::array({c})));
    };
    CHECK(!takes(call("get_weather", {{"city", "Paris"}, {"unit", "kelvin"}})));
    CHECK(!takes(call("get_weather", {{"city", "Paris"}, {"country", "FR"}})));
    CHECK(!takes(call("get_weather", {{"unit", "celsius"}})));
    CHECK(!takes(call("set_flag", {{"on", "yes"}})));
    CHECK(!takes(call("unknown", json::object())));
    // a raw value holds neither < nor &, only CDATA does
    CHECK(!grammar.takes(tools_request(), "<function name=\"write_file\"><param name=\"path\">p</param>"
                                          "<param name=\"content\">a<b</param></function>"));
    CHECK(!grammar.takes(tools_request(), "<function name=\"write_file\"><param name=\"path\">p</param>"
                                          "<param name=\"content\">a</function>b</param></function>"));
    chat_constraint_request one_call = tools_request();
    one_call.parallel_tool_calls = false;
    CHECK(!grammar.takes(one_call,
                         render_minicpm_calls(json::array({call("ping", json::object()), call("ping", json::object())}))));

    std::printf("minicpm xml grammar holds a string to its minLength/maxLength, raw or in CDATA\n");
    auto note = [](const std::string& text, const std::string& more = "") {
        return "<function name=\"save_note\"><param name=\"text\">" + text + "</param>" + more + "</function>";
    };
    CHECK(grammar.takes(note_request(), note("ab")));
    CHECK(grammar.takes(note_request(), note("abcdef")));
    CHECK(!grammar.takes(note_request(), note("a")));
    CHECK(!grammar.takes(note_request(), note("abcdefg")));
    CHECK(grammar.takes(note_request(), note("<![CDATA[a<b]]>")));
    CHECK(grammar.takes(note_request(), note("<![CDATA[a\nb&c]]>")));
    CHECK(!grammar.takes(note_request(), note("<![CDATA[a]]>")));
    CHECK(!grammar.takes(note_request(), note("<![CDATA[abc<efg]]>")));
    // array items, written as JSON, keep their bounds too
    CHECK(grammar.takes(note_request(), note("ab", "<param name=\"tags\">[\"x\", \"xyz\"]</param>")));
    CHECK(!grammar.takes(note_request(), note("ab", "<param name=\"tags\">[\"wxyz\"]</param>")));
}

// MiniCPM5-15B-A2.5B's chat_template.jinja, verbatim
const std::string MINICPM5_TEMPLATE = R"JINJA({{- bos_token }}{%- if tools %}
    {%- set tool_definitions %}
        {{- "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
        {%- for tool in tools %}
            {{- "\n" }}
            {{- tool | tojson(ensure_ascii=False) }}
        {%- endfor %}
        {{- '\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name="function-name"><param name="param-name">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name="param-name"><![CDATA[...multi-line value...]]></param>' }}
    {%- endset %}
    
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {%- if '<tool_def_sep>' in messages[0].content %}
            {{- messages[0].content.replace('<tool_def_sep>', tool_definitions) }}
        {%- else %}
            {{- messages[0].content + '\n\n' + tool_definitions }}
        {%- endif %}
    {%- else %}
        {{- tool_definitions.lstrip() }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}
        {%- set ns.multi_step_tool = false %}
        {%- set ns.last_query_index = index %}
    {%- endif %}
{%- endfor %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        
        {%- if reasoning_content %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
        {%- elif '<think>' not in content and '</think>' not in content %}
            {{- '<|im_start|>' + message.role + '\n<think>\n\n</think>\n\n' + content.lstrip('\n') }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<function name="' ~ tool_call.name ~ '">' }}
                {%- if tool_call.arguments is mapping %}
                    {%- set args_dict = tool_call.arguments %}
                    {%- for param_name, param_value in args_dict.items() %}
                        {%- if param_value is string %}
                            {%- set val_str = param_value %}
                        {%- else %}
                            {%- set val_str = param_value | tojson(ensure_ascii=False) %}
                        {%- endif %}
                        {{- '<param name="' ~ param_name ~ '">' }}
                        {%- if '<' in val_str or '&' in val_str or '\n' in val_str %}
                            {{- '<![CDATA[' + val_str + ']]>' }}
                        {%- else %}
                            {{- val_str }}
                        {%- endif %}
                        {{- '</param>' }}
                    {%- endfor %}
                {%- elif tool_call.arguments is string and tool_call.arguments | trim %}
                    {{- raise_exception("tool_call.arguments must be a dict/mapping, got a string — please json.loads() it before calling apply_chat_template.") }}
                {%- endif %}
                {{- '</function>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {%- if message.content is string %}
            {{- content }}
        {%- else %}
            {{- message.content | tojson(ensure_ascii=False) }}
        {%- endif %}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
)JINJA";

void test_minicpm_template() {
    std::printf("minja renders MiniCPM5's template as HF transformers does\n");
    minja::chat_template minicpm(MINICPM5_TEMPLATE, "<s>", "</s>");
    const minja::chat_template_caps& caps = minicpm.original_caps();
    CHECK(caps.supports_tools);
    CHECK(caps.supports_tool_calls);
    CHECK(caps.requires_object_arguments);
    CHECK(caps.supports_tool_responses);
    minja::chat_template_inputs inputs;
    // as an OpenAI client sends it back: the arguments are a JSON string
    inputs.messages = json::array({
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({call("get_weather", "{\"city\": \"Paris\", \"days\": 3}")})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "18 C"}},
    });
    inputs.tools = json::array({tool("get_weather", object_schema({{"city", {{"type", "string"}}}}, {"city"}))});
    inputs.extra_context = {{"enable_thinking", false}};
    // expected: transformers' apply_chat_template on the same messages
    CHECK_EQ(minicpm.apply(inputs),
             "<s><|im_start|>system\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML "
             "tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": "
             "\"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, "
             "\"required\": [\"city\"]}}}\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no "
             "function calls are needed, just answer normally and do not include any <function ... </function>.\n- When "
             "calling a function, return an XML object within <function ... </function> using:\n<function "
             "name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be "
             "multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param "
             "name=\"param-name\"><![CDATA[...multi-line value...]]></param><|im_end|>\n<|im_start|>user\nWeather in "
             "Paris?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<function name=\"get_weather\"><param "
             "name=\"city\">Paris</param><param name=\"days\">3</param></function><|im_end|>\n<|im_start|>user\n"
             "<tool_response>\n18 C\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");

    inputs.messages = json::array({
        {{"role", "user"}, {"content", "Save it"}},
        {{"role", "assistant"}, {"content", "Saving."},
         {"tool_calls", json::array({call("write_file", {{"path", "a.md"}, {"content", "x < y\nz"}}),
                                     call("set_flag", {{"on", true}, {"count", 3}})})}},
    });
    inputs.tools = json();
    inputs.add_generation_prompt = false;
    inputs.extra_context = json::object();
    CHECK_EQ(minicpm.apply(inputs),
             "<s><|im_start|>user\nSave it<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nSaving.\n<function "
             "name=\"write_file\"><param name=\"path\">a.md</param><param name=\"content\"><![CDATA[x < y\nz]]></param>"
             "</function>\n<function name=\"set_flag\"><param name=\"on\">true</param><param name=\"count\">3</param>"
             "</function><|im_end|>\n");
}

void test_inkling() {
    std::printf("inkling: typed messages, reasoning, answers and calls\n");
    const chat_format_spec spec = chat_format_make(chat_format_kind::INKLING, false);
    CHECK(chat_format_detect("{{ '<|message_model|>' }}", [](const std::string& t) {
              return t == "<|content_invoke_tool_json|>";
          }).kind == chat_format_kind::INKLING);
    // as the model writes a turn; the end token is dropped before parsing, or kept
    const std::string answer = "<|message_model|><|content_thinking|>84 * 3 = 252, / 2 = 126.<|end_message|>"
                               "<|message_model|><|content_text|>126<|end_message|>";
    chat_msg msg = parse(spec, answer);
    CHECK_EQ(msg.reasoning, "84 * 3 = 252, / 2 = 126.");
    CHECK_EQ(msg.content, "126");
    CHECK(msg.tool_calls.empty());
    CHECK_EQ(parse(spec, answer + "<|content_model_end_sampling|>").content, "126");
    check_prefix_stable(spec, answer, "inkling answer");

    const std::string calls = "<|message_model|><|content_thinking|>Need the weather.<|end_message|>"
                              "<|message_model|>get_weather<|content_invoke_tool_json|>"
                              "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"celsius\"}}<|end_message|>"
                              "<|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>";
    msg = parse(spec, calls);
    CHECK_EQ(msg.reasoning, "Need the weather.");
    CHECK_EQ(msg.content, "");
    CHECK(msg.tool_calls.size() == 2);
    if (msg.tool_calls.size() == 2) {
        CHECK_EQ(msg.tool_calls[0].name, "get_weather");
        CHECK_EQ(msg.tool_calls[0].arguments, "{\"city\":\"Paris\",\"unit\":\"celsius\"}");
        CHECK_EQ(msg.tool_calls[1].name, "ping");
        CHECK_EQ(msg.tool_calls[1].arguments, "{}");
    }
    check_prefix_stable(spec, calls, "inkling calls");
    // tool calls not asked for are dropped, not shown as text
    msg = parse(spec, calls, false, false);
    CHECK(msg.tool_calls.empty() && msg.content.empty());
    // a call with no JSON stands by its header
    msg = parse(spec, "<|message_model|>now<|content_invoke_tool_json|><|end_message|>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].name == "now" && msg.tool_calls[0].arguments == "{}");
    // text before any message is the answer's
    msg = parse(spec, "hello");
    CHECK_EQ(msg.content, "hello");
    // a stream stops at a half written marker
    msg = parse(spec, "<|message_model|><|content_text|>Hi<|end_mes", true);
    CHECK_EQ(msg.content, "Hi");

    // a continued answer hands its open message on
    CHECK_EQ(chat_format_prefill(spec, "<|end_message|><|message_model|><|content_text|>The", true), "<|message_model|><|content_text|>The");
    CHECK_EQ(chat_format_prefill(spec, "<|message_user|><|content_text|>hi<|end_message|>"), "");

    grammar_fixture grammar(spec);
    const std::string think = "<|message_model|><|content_thinking|>Let me see.<|end_message|>";
    const std::string weather = "<|message_model|>get_weather<|content_invoke_tool_json|>"
                                "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"celsius\"}}<|end_message|>";
    CHECK(grammar.accepts(tools_request(), think + weather, "inkling auto call"));
    CHECK(grammar.accepts(tools_request(), think + "<|message_model|><|content_text|>Hi.<|end_message|>", "inkling auto text"));
    CHECK(grammar.accepts(tools_request(chat_tool_choice::REQUIRED), think + weather, "inkling required"));
    CHECK(grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "get_weather"), weather, "inkling function"));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::REQUIRED), think + "<|message_model|><|content_text|>Hi.<|end_message|>"));
    // a forced call gets one thinking message: a second one would let the model loop
    CHECK(!grammar.takes(tools_request(chat_tool_choice::REQUIRED), think + think + weather));
    CHECK(grammar.accepts(tools_request(), think + think + weather, "inkling auto two thoughts"));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::FUNCTION, "ping"), weather));
    CHECK(!grammar.takes(tools_request(), think + "<|message_model|>get_weather<|content_invoke_tool_json|>"
                                                  "{\"name\":\"get_weather\",\"args\":{\"unit\":\"celsius\"}}<|end_message|>"));
    chat_constraint_request schema = string_schema_request({{"type", "string"}});
    CHECK(grammar.accepts(schema, think + "<|message_model|><|content_text|>{\"v\": \"x\"}<|end_message|>", "inkling schema"));
    CHECK(!grammar.takes(schema, think + "<|message_model|><|content_text|>x<|end_message|>"));
}

// ---------------------------------------------------------------- muse

// Muse Glimmer 1.5's chat_template.jinja, verbatim. Two literals: MSVC caps one at 16 KB
const std::string MUSE_TEMPLATE = R"JINJA({%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set cutoff_date = cutoff_date | default('2026-02-28') -%}
{%- set current_date = current_date | default(strftime_now('%Y-%m-%d') if strftime_now is defined else none) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}
{%- endif -%}
{%- set deferred_render_mode = deferred_render_mode | default('tool_name_and_description') -%}

{#- Neutralise control sequences in caller-supplied text so it cannot be
    tokenized as structure. "<|" is broken because every special token has the
    form "<|...|>"; the bare media placeholders are broken because the
    multimodal processor rewrites them positionally and a literal one in text
    would desynchronise placeholders from the attached media. -#}
{%- macro esc(value) -%}
    {{- value | string
        | replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>') -}}
{%- endmacro -%}

{%- macro esc_header(value) -%}
    {{- esc(value) | replace('\r', ' ') | replace('\n', ' ') -}}
{%- endmacro -%}

{%- macro esc_attr(value) -%}
    {{- esc_header(value)
        | replace('&', '&amp;')
        | replace('"', '&quot;')
        | replace("'", '&#39;')
        | replace('<', '&lt;')
        | replace('>', '&gt;') -}}
{%- endmacro -%}

{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- esc(content) -}}
    {%- elif content is not none -%}
        {%- for part in content -%}
            {%- set part_type = part.get('type', '') -%}
            {%- if part_type in ['image', 'input_image', 'image_url'] -%}
                {{- '<|patch|>' -}}
            {%- elif part_type in ['video', 'input_video', 'video_url'] -%}
                {{- '<|video|>' -}}
            {%- elif part_type in ['text', 'input_text', 'output_text'] -%}
                {{- esc(part.get('text', '')) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_atem(tc) -%}
    {%- set args = tc.function.arguments -%}
    {%- if args is not mapping -%}
        {{- raise_exception('This chat template requires tool_call.function.arguments to be a dict (mapping). The jinja sandbox has no JSON parser, so deserialize the arguments string before calling apply_chat_template.') -}}
    {%- endif -%}
    {{- '<atem:function_calls>\n<atem:invoke name="' -}}{{- esc_attr(tc.function.name) -}}{{- '">\n' -}}
    {%- for k, v in args.items() -%}
        {{- '<atem:parameter name="' -}}{{- esc_attr(k) -}}{{- '">' -}}
        {%- if v is boolean -%}
            {%- if v -%}
                true
            {%- else -%}
                false
            {%- endif -%}
        {%- elif v is none -%}
            null
        {%- elif v is mapping or (v is iterable and v is not string) -%}
            {{- esc(v | tojson) -}}
        {%- else -%}
            {{- esc(v) -}}
        {%- endif -%}
        {{- '</atem:parameter>\n' -}}
    {%- endfor -%}
    {{- '</atem:invoke>\n</atem:function_calls>' -}}
{%- endmacro -%}

{#- One function line, as the training renderer prints it. Deferred: name plus description and annotation
    (tool_name_and_description) or annotation only (tool_name_only). Full: "additionalProperties": false is added
    when the schema lacks it, and empty parameters become an empty object schema. -#}
{%- macro fn_line(name, fn, deferred) -%}
    {%- set desc = fn.description if fn.description is defined and fn.description else '' -%}
    {%- set p = fn.parameters if fn.parameters is defined and fn.parameters else {} -%}
    {%- if deferred -%}
        {%- set desc = ('' if deferred_render_mode == 'tool_name_only' else desc ~ ' ') ~ '[deferred: use tool_search to load full schema]' -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "defer_loading": true}' -}}
    {%- else -%}
        {%- if p is mapping and p | length == 0 -%}
            {%- set p = '{"type": "object", "properties": {}, "additionalProperties": false}' -%}
        {%- elif p is mapping and 'additionalProperties' not in p -%}
            {%- set p = (p | tojson)[:-1] ~ ', "additionalProperties": false}' -%}
        {%- else -%}
            {%- set p = p | tojson -%}
        {%- endif -%}
        {{- '\n{"name": ' ~ esc(name | tojson) ~ ', "description": ' ~ esc(desc | tojson) ~ ', "parameters": ' ~ esc(p) ~ '}' -}}
    {%- endif -%}
{%- endmacro -%}

{#- tools: OpenAI function tools, plus namespace tools {"type": "namespace", "name", "description", "defer_loading",
    "tools": [function, ...]}. In a deferred namespace, functions without their own flag inherit the deferral; only
    when some are true and some explicitly false do the explicitly eager ones keep their full schema. -#}
{%- macro render_tool_defs(tools) -%}
    {{- 'In this environment you have access to a set of tools you can use to answer the user\'s question.\n\n' -}}
    {{- 'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n' -}}
    {{- 'Here are the functions available in JSONSchema format:\n' -}}
    {%- set td = namespace(meta='', fns='', loose=false) -%}
    {%- for tool in tools -%}
        {%- if tool.type is defined and tool.type == 'namespace' -%}
            {%- set ns_deferred = tool.defer_loading is defined and tool.defer_loading -%}
            {%- set ns_desc = tool.description if tool.description is defined and tool.description else '' -%}
            {%- set members = tool.tools if tool.tools is defined and tool.tools else [] -%}
            {%- set flags = namespace(t=false, f=false) -%}
            {%- for m in members -%}
                {%- set d = (m.function if m.function is defined else m).defer_loading -%}
                {%- set flags.t = flags.t or d is not sameas false -%}
                {%- set flags.f = flags.f or d is sameas false -%}
            {%- endfor -%}
            {%- if ns_deferred -%}
                {%- set ns_desc = '[deferred: use tool_search to load descriptions and schemas]' if deferred_render_mode == 'tool_name_only' else (ns_desc ~ ' ' if ns_desc else '') ~ '[deferred: use tool_search to discover functions]' -%}
            {%- endif -%}
            {%- set td.meta = td.meta ~ '\n{"name": ' ~ esc(tool.name | tojson) ~ ', "description": ' ~ esc(ns_desc | tojson) ~ (', "has_deferred_functions": true}' if ns_deferred else '}') -%}
            {%- for m in members -%}
                {%- set mfn = m.function if m.function is defined else m -%}
                {%- set eager = flags.t and flags.f and mfn.defer_loading is defined and mfn.defer_loading is sameas false -%}
                {%- if not ns_deferred or eager or deferred_render_mode == 'tool_name_only' -%}
                    {%- set td.fns = td.fns ~ fn_line(tool.name ~ '.' ~ mfn.name, mfn, (not eager) if ns_deferred else (mfn.defer_loading is defined and mfn.defer_loading)) -%}
                {%- endif -%}
            {%- endfor -%}
        {%- else -%}
            {%- set fn = tool.function if tool.function is defined else tool -%}
            {%- set td.meta = td.meta ~ ('' if td.loose else '\n{"name": "", "description": ""}') -%}
            {%- set td.loose = true -%}
            {%- set td.fns = td.fns ~ fn_line(fn.name, fn, fn.defer_loading is defined and fn.defer_loading) -%}
        {%- endif -%}
    {%- endfor -%}
    {{- '// Tool metadata' ~ td.meta ~ '\n// Function schemas' ~ td.fns -}}
    {{- '\n\n' -}}
    {{- 'Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n' -}}
    {{- '(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n' -}}
    {{- 'to=example_tool_name_1.example_function_name_1\n\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n' -}}
)JINJA"
                                  R"JINJA(    {{- '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n' -}}
    {{- '</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'to=example_tool_name_2.example_function_name_2\n\n' -}}
    {{- '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n' -}}
    {{- '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n"multiple" lines\n</atem:parameter>\n' -}}
    {{- '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n' -}}
    {{- '</atem:invoke>\n</atem:function_calls>\n\n' -}}
    {{- 'Tool Use Constraints:\n' -}}
    {{- 'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.' -}}
{%- endmacro -%}

{%- macro render_valid_recipients(tools) -%}
    {%- set rns = namespace(recipients=[]) -%}
    {{- 'Use the appropriate recipient for each message:\n\n' -}}
    {%- set rns.recipients = rns.recipients + ['"self"'] -%}
    {{- '- "self": private reasoning and tool planning.\n' -}}
    {%- set rns.recipients = rns.recipients + ['"commentary"'] -%}
    {{- '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n' -}}
    {%- if tools -%}
        {%- set rt = namespace(first=none, names=[]) -%}
        {%- for tool in tools -%}
            {%- if tool.type is defined and tool.type == 'namespace' -%}
                {%- set rt.names = rt.names + [tool.name ~ '.*'] -%}
            {%- elif rt.first is none -%}
                {%- set rt.first = (tool.function if tool.function is defined else tool).name -%}
                {%- set rt.names = rt.names + ['[func_name] (e.g., ' ~ rt.first ~ ')'] -%}
            {%- endif -%}
        {%- endfor -%}
        {#- Sorted by code point, as the training renderer does. -#}
        {%- for name in rt.names | unique(case_sensitive=true) | sort(case_sensitive=true) -%}
            {%- set rns.recipients = rns.recipients + ['"' ~ esc_header(name) ~ '"'] -%}
        {%- endfor -%}
        {{- '- "tool" or "[tool name]": the name of the tool to call.\n' -}}
    {%- endif -%}
    {%- set rns.recipients = rns.recipients + ['"user"'] -%}
    {{- '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n' -}}
    {{- '\n# Valid recipients: ' ~ rns.recipients | join(', ') ~ '.' -}}
{%- endmacro -%}

{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = render_content(messages[0]['content'])
          | replace('Reasoning effort', 'Reasoning strength')
          | replace('Reasoning Effort', 'Reasoning Strength')
          | replace('reasoning effort', 'reasoning strength')
          | replace('REASONING EFFORT', 'REASONING STRENGTH') -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{%- set sys = namespace(parts=['You are an open source large language model trained by Meta Superintelligence Labs', 'Knowledge cutoff: ' ~ cutoff_date ~ '.']) -%}
{%- if current_date -%}
    {%- set sys.parts = sys.parts + ['Current date: ' ~ current_date ~ '.'] -%}
{%- endif -%}
{%- if ns.instructions -%}
    {%- set sys.parts = sys.parts + [ns.instructions] -%}
{%- endif -%}
{%- if tools -%}
    {%- set sys.parts = sys.parts + [render_tool_defs(tools) | trim] -%}
{%- endif -%}
{%- if response_format is defined and response_format is mapping and response_format.get('type') == 'json_schema' and response_format.get('json_schema') is mapping and response_format.json_schema.get('schema') is mapping -%}
    {%- set sys.parts = sys.parts + ["In your final response to the user's latest message the output must adhere to the following json schema: " ~ esc(response_format.json_schema.schema | tojson)] -%}
{%- endif -%}
{%- if 'reasoning strength:' not in ((ns.instructions if ns.instructions else '') | lower) -%}
    {%- set sys.parts = sys.parts + ['Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.'] -%}
{%- endif -%}
{%- set sys.parts = sys.parts + [render_valid_recipients(tools) | trim] -%}
{{- '<|start|>system<|message|>' ~ sys.parts | join('\n\n') ~ '<|eot|>' -}}
{%- for message in ns.rest -%}
    {%- set role = message['role'] -%}
    {%- set end_token = '<|eom|>' if (not loop.last and ns.rest[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}
    {%- if role in ['system', 'developer'] -%}
        {{- '<|start|>' + role + '<|message|>' -}}
        {{- render_content(message['content']) -}}
        {{- '<|eot|>' -}}
    {%- elif role == 'user' -%}
        {{- '<|start|>user<|message|>' -}}
        {%- if message.get('render_timestamp') and message.get('timestamp') -%}
            {%- set ts = message['timestamp'] -%}
            {%- if ts is string -%}
                {{- '[' ~ esc_header(ts) ~ '] ' -}}
            {%- elif ts.strftime is defined -%}
                {{- '[' ~ (ts.strftime('%a %Y-%m-%d %H:%M %Z') | trim) ~ '] ' -}}
            {%- endif -%}
        {%- endif -%}
        {{- render_content(message['content']) -}}
        {{- '<|eot|>' -}}
    {%- elif role == 'tool' -%}
        {%- set tname = message.get('name') -%}
        {%- if not tname -%}
            {%- set tcid = message.get('tool_call_id') -%}
            {%- set tns = namespace(name=tcid if tcid else '') -%}
            {%- for m in messages -%}
                {%- if m.get('tool_calls') -%}
                    {%- for tc in m['tool_calls'] -%}
                        {%- if tcid is not none and tc.id is defined and tc.id == tcid -%}
                            {%- set tns.name = tc.function.name -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- endif -%}
            {%- endfor -%}
            {%- set tname = tns.name -%}
        {%- endif -%}
        {%- if not tname -%}
            {{- raise_exception('tool message has no name and no matching tool_call_id') -}}
        {%- endif -%}
        {{- '<|start|>tool ' -}}{{- esc_header(tname) -}}{{- '<|message|><tool_output name="' -}}{{- esc_attr(tname) -}}{{- '">\n' -}}
        {{- render_content(message['content']) -}}
        {{- '\n</tool_output><|eot|>' -}}
    {%- elif role == 'assistant' -%}
        {%- generation %}
        {%- set reasoning = message.get('reasoning_content') or message.get('reasoning') -%}
        {%- if reasoning -%}
            {{- '<|start|>assistant to=self<|message|>' -}}{{- esc(reasoning) -}}{{- '<|eom|>' -}}
        {%- endif -%}
        {%- set body = render_content(message.get('content')) -%}
        {%- if message.get('tool_calls') -%}
            {%- if body -%}
                {{- '<|start|>assistant to=commentary<|message|>' + body + '<|eom|>' -}}
            {%- endif -%}
            {%- for tc in message['tool_calls'] -%}
                {{- '<|start|>assistant to=' -}}{{- esc_header(tc.function.name) -}}{{- '<|message|>' -}}
                {{- render_atem(tc) -}}
                {{- (end_token if loop.last else '<|eom|>') -}}
            {%- endfor -%}
        {%- elif body or not reasoning -%}
            {%- set recipient = message.get('recipient') or 'user' -%}
            {%- if recipient == 'user' -%}
                {%- set end_turn = true -%}
            {%- elif recipient in ['self', 'commentary'] -%}
                {%- set end_turn = false -%}
            {%- elif message.get('end_turn') is not none -%}
                {%- set end_turn = message.get('end_turn') -%}
            {%- else -%}
                {%- set end_turn = false -%}
            {%- endif -%}
            {{- '<|start|>assistant to=' -}}{{- esc_header(recipient) -}}{{- '<|message|>' -}}
            {{- body -}}
            {{- ('<|eot|>' if end_turn else '<|eom|>') -}}
        {%- endif -%}
        {%- endgeneration %}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|start|>assistant' -}}
{%- endif -%}
)JINJA";

void test_minja_jinja_tests_and_filters() {
    std::printf("minja: `is sameas`, sort and unique(case_sensitive) as Jinja has them\n");
    auto render = [](const std::string& src, const json& context) {
        auto tmpl = minja::Parser::parse(src, {true, true, false});
        return tmpl->render(minja::Context::make(minja::Value(context)));
    };
    const std::string same = "{{ 'y' if x is sameas false else 'n' }}{{ 'y' if x is not sameas false else 'n' }}";
    CHECK_EQ(render(same, {{"x", false}}), "yn");
    CHECK_EQ(render(same, {{"x", 0}}), "ny");
    CHECK_EQ(render(same, {{"x", nullptr}}), "ny");
    CHECK_EQ(render(same, json::object()), "ny");
    CHECK_EQ(render("{{ 'y' if x is sameas none else 'n' }}", {{"x", nullptr}}), "y");
    CHECK_EQ(render("{{ 'y' if x is sameas 1 else 'n' }}", {{"x", 1}}), "y");
    CHECK_EQ(render("{{ 'y' if x is sameas 1 else 'n' }}", {{"x", "1"}}), "n");
    const json words = {{"w", {"b", "B", "a", "C", "A"}}};
    CHECK_EQ(render("{{ w | sort | join(',') }}", words), "a,A,b,B,C");
    CHECK_EQ(render("{{ w | sort(case_sensitive=true) | join(',') }}", words), "A,B,C,a,b");
    CHECK_EQ(render("{{ w | sort(reverse=true) | join(',') }}", words), "C,b,B,a,A");
    CHECK_EQ(render("{{ w | unique | join(',') }}", words), "b,a,C");
    CHECK_EQ(render("{{ w | unique(case_sensitive=true) | join(',') }}", words), "b,B,a,C,A");
}

void test_muse_template() {
    std::printf("minja renders Muse Glimmer's template as HF transformers does\n");
    minja::chat_template muse(MUSE_TEMPLATE, "<|begin_of_text|>", "<|eot|>");
    const minja::chat_template_caps& caps = muse.original_caps();
    CHECK(caps.supports_tools);
    CHECK(caps.supports_tool_calls);
    CHECK(caps.requires_object_arguments);
    minja::chat_template_options options;
    options.polyfill_tool_responses = false;
    minja::chat_template_inputs inputs;
    inputs.messages = json::array({
        {{"role", "user"}, {"content", "Hi"}},
        {{"role", "assistant"}, {"content", "Hello!"}, {"reasoning_content", "Greet back."}},
        {{"role", "user"}, {"content", "Again"}},
    });
    inputs.extra_context = {{"current_date", "2026-12-18"}};
    // expected: transformers' apply_chat_template on the same messages
    CHECK_EQ(muse.apply(inputs, options),
             "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superin"
             "telligence Labs\n"
             "\n"
             "Knowledge cutoff: 2026-02-28.\n"
             "\n"
             "Current date: 2026-12-18.\n"
             "\n"
             "Reasoning strength: 512.\n"
             "\n"
             "Use the appropriate recipient for each message:\n"
             "\n"
             "- \"self\": private reasoning and tool planning.\n"
             "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messa"
             "ges sent to the user before or between tool calls.\n"
             "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
             "waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
             "\n"
             "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assist"
             "ant to=self<|message|>Greet back.<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|><|start|>user<|messa"
             "ge|>Again<|eot|><|start|>assistant");

    // as an OpenAI client sends it back: the arguments are a JSON string, which the template
    // would refuse; minja hands it the object
    inputs.messages = json::array({
        {{"role", "user"}, {"content", "Weather in Paris?"}},
        {{"role", "assistant"}, {"content", ""},
         {"tool_calls", json::array({{{"id", "call_1"}, {"type", "function"},
                                      {"function", {{"name", "get_weather"}, {"arguments", "{\"city\": \"Paris\"}"}}}}})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"name", "get_weather"}, {"content", "18C"}},
        {{"role", "assistant"}, {"content", "It is 18C in Paris."}},
        {{"role", "user"}, {"content", "Thanks"}},
    });
    json weather = tool("get_weather", object_schema({{"city", {{"type", "string"}}}}, {"city"}));
    weather["function"]["description"] = "Get the weather for a city";
    inputs.tools = json::array({weather});
    CHECK_EQ(muse.apply(inputs, options),
             "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superin"
             "telligence Labs\n"
             "\n"
             "Knowledge cutoff: 2026-02-28.\n"
             "\n"
             "Current date: 2026-12-18.\n"
             "\n"
             "In this environment you have access to a set of tools you can use to answer the user's question.\n"
             "\n"
             "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
             "<atem:function_calls>\n"
             "<atem:invoke name=\"$FUNCTION_NAME\">\n"
             "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
             "...\n"
             "</atem:invoke>\n"
             "</atem:function_calls>\n"
             "\n"
             "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note t"
             "hat spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with r"
             "egular expressions.\n"
             "Here are the functions available in JSONSchema format:\n"
             "// Tool metadata\n"
             "{\"name\": \"\", \"description\": \"\"}\n"
             "// Function schemas\n"
             "{\"name\": \"get_weather\", \"description\": \"Get the weather for a city\", \"parameters\": {\"type\": \"obje"
             "ct\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"], \"additionalProperties\": "
             "false}}\n"
             "\n"
             "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its"
             " own message (one tool call per message) in consecutive messages, as shown below:\n"
             "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than"
             " `example_tool_name_1.example_function_name_1`)\n"
             "\n"
             "to=example_tool_name_1.example_function_name_1\n"
             "\n"
             "<atem:function_calls>\n"
             "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
             "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
             "</atem:invoke>\n"
             "</atem:function_calls>\n"
             "\n"
             "to=example_tool_name_2.example_function_name_2\n"
             "\n"
             "<atem:function_calls>\n"
             "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
             "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
             "that can span\n"
             "\"multiple\" lines\n"
             "</atem:parameter>\n"
             "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
             "</atem:invoke>\n"
             "</atem:function_calls>\n"
             "\n"
             "Tool Use Constraints:\n"
             "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
             "separate messages in the same assistant turn, one per message.\n"
             "\n"
             "Reasoning strength: 512.\n"
             "\n"
             "Use the appropriate recipient for each message:\n"
             "\n"
             "- \"self\": private reasoning and tool planning.\n"
             "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messa"
             "ges sent to the user before or between tool calls.\n"
             "- \"tool\" or \"[tool name]\": the name of the tool to call.\n"
             "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
             "waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
             "\n"
             "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., get_weather)\", \"user\".<|eot|><|start|>us"
             "er<|message|>Weather in Paris?<|eot|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
             "<atem:invoke name=\"get_weather\">\n"
             "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
             "</atem:invoke>\n"
             "</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n"
             "18C\n"
             "</tool_output><|eot|><|start|>assistant to=user<|message|>It is 18C in Paris.<|eot|><|start|>user<|message|>Th"
             "anks<|eot|><|start|>assistant");

    inputs.extra_context["reasoning_effort"] = "low";
    CHECK(muse.apply(inputs, options).find("Reasoning strength: 8.") != std::string::npos);
}

void test_muse() {
    std::printf("muse: messages to a recipient, reasoning, answers and atem calls\n");
    const chat_format_spec spec = chat_format_make(chat_format_kind::MUSE, false);
    CHECK(chat_format_detect(MUSE_TEMPLATE, [](const std::string& t) {
              return t == "<|eom|>" || t == "<|message|>" || t == "<|start|>";
          }).kind == chat_format_kind::MUSE);
    CHECK(!spec.has_reasoning());
    CHECK_EQ(chat_format_prefill(spec, "Hi<|eot|><|start|>assistant"), "assistant");
    // a continued message hands on its header; its text is the client's, not output
    CHECK_EQ(chat_format_prefill(spec, "Hi<|eot|><|start|>assistant to=user<|message|>The capital is", true),
             "assistant to=user<|message|>");

    // as the model writes a turn after the prefill "assistant"; the end token is dropped before parsing, or kept
    const std::string answer = "assistant to=self<|message|>What is 17*23?\n\n17*23 = 391.<|eom|>"
                               "<|start|>assistant to=user<|message|>17 x 23 = **391**";
    chat_msg msg = parse(spec, answer);
    CHECK_EQ(msg.reasoning, "What is 17*23?\n\n17*23 = 391.");
    CHECK_EQ(msg.content, "17 x 23 = **391**");
    CHECK(msg.tool_calls.empty());
    CHECK_EQ(parse(spec, answer + "<|eot|>").content, "17 x 23 = **391**");
    check_prefix_stable(spec, answer, "muse answer");
    // without the role, as a client's raw text may be
    CHECK_EQ(parse(spec, " to=user<|message|>Hi").content, "Hi");

    // parallel calls, one per message, typed by the tools' schemas
    const std::string calls =
        "assistant to=self<|message|>Need the weather.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        "<atem:parameter name=\"city\">New York </atem:parameter>\n<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=set_flag<|message|><atem:function_calls>\n<atem:invoke name=\"set_flag\">\n"
        "<atem:parameter name=\"on\">true</atem:parameter>\n<atem:parameter name=\"count\">3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    msg = parse(spec, calls);
    CHECK_EQ(msg.reasoning, "Need the weather.");
    CHECK_EQ(msg.content, "Checking.");
    CHECK(msg.tool_calls.size() == 2);
    if (msg.tool_calls.size() == 2) {
        CHECK_EQ(msg.tool_calls[0].name, "get_weather");
        CHECK_EQ(msg.tool_calls[0].arguments, "{\"city\":\"New York \",\"unit\":\"celsius\"}");
        CHECK_EQ(msg.tool_calls[1].name, "set_flag");
        CHECK_EQ(msg.tool_calls[1].arguments, "{\"on\":true,\"count\":3}");
    }
    check_prefix_stable(spec, calls, "muse calls");
    // tool calls not asked for are dropped, not shown as text
    msg = parse(spec, calls, false, false);
    CHECK(msg.tool_calls.empty());
    CHECK_EQ(msg.content, "Checking.");
    // a call with no arguments, a JSON object for its arguments, and an escaped name
    msg = parse(spec, "assistant to=ping<|message|><atem:function_calls>\n<atem:invoke name=\"ping\">\n</atem:invoke>\n"
                      "</atem:function_calls>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].name == "ping" && msg.tool_calls[0].arguments == "{}");
    msg = parse(spec, "assistant to=lookup<|message|>{\"zip\": \"90210\"}");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"zip\": \"90210\"}");
    msg = parse(spec, "assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n"
                      "<atem:parameter name=\"zip\">90210</atem:parameter>\n<atem:parameter name=\"filter\">{\"a\": 1}"
                      "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    CHECK(msg.tool_calls.size() == 1 && msg.tool_calls[0].arguments == "{\"zip\":\"90210\",\"filter\":{\"a\":1}}");
    // a stream stops at a half written marker
    msg = parse(spec, "assistant to=user<|message|>Hi<|eo", true);
    CHECK_EQ(msg.content, "Hi");

    grammar_fixture grammar(spec);
    const std::string think = " to=self<|message|>Let me see.<|eom|><|start|>assistant";
    const std::string weather = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                                "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                "<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
                                "</atem:invoke>\n</atem:function_calls><|eot|>";
    const std::string text = " to=user<|message|>Hi.<|eot|>";
    CHECK(grammar.accepts(tools_request(), think + weather, "muse auto call"));
    CHECK(grammar.accepts(tools_request(), think + text, "muse auto text"));
    CHECK(grammar.accepts(tools_request(chat_tool_choice::REQUIRED), think + weather, "muse required"));
    CHECK(grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "get_weather"), weather, "muse function"));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::REQUIRED), think + text));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::FUNCTION, "ping"), weather));
    // a forced call is the whole reply: one reasoning message may come first, no commentary
    const std::string commentary = " to=commentary<|message|>Checking.<|eom|><|start|>assistant";
    CHECK(grammar.accepts(tools_request(chat_tool_choice::FUNCTION, "get_weather"), think + weather,
                          "muse function after reasoning"));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::FUNCTION, "get_weather"), commentary + weather));
    CHECK(!grammar.takes(tools_request(chat_tool_choice::FUNCTION, "get_weather"), think + think + weather));
    CHECK(grammar.accepts(tools_request(chat_tool_choice::REQUIRED), think + commentary + weather,
                          "muse required after commentary"));
    // a string keeps its minLength/maxLength
    auto note = [](const std::string& text) {
        return " to=save_note<|message|><atem:function_calls>\n<atem:invoke name=\"save_note\">\n"
               "<atem:parameter name=\"text\">" + text + "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    };
    CHECK(grammar.accepts(note_request(), note("ab"), "muse note min"));
    CHECK(grammar.accepts(note_request(), note("a<b>ef"), "muse note max"));
    CHECK(!grammar.takes(note_request(), note("a")));
    CHECK(!grammar.takes(note_request(), note("abcdefg")));
    CHECK(!grammar.takes(note_request(), note("a</b")));
    // city is required
    CHECK(!grammar.takes(tools_request(), " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                                          "<atem:parameter name=\"unit\">celsius</atem:parameter>\n"));
    // a typed value is JSON
    const std::string flag = " to=set_flag<|message|><atem:function_calls>\n<atem:invoke name=\"set_flag\">\n"
                             "<atem:parameter name=\"on\">";
    CHECK(grammar.accepts(tools_request(), flag + "true</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
                          "muse boolean"));
    CHECK(!grammar.takes(tools_request(), flag + "yes</atem:parameter>"));
    // parallel calls: one per message, each but the last ending with <|eom|>
    chat_constraint_request parallel = tools_request();
    parallel.parallel_tool_calls = true;
    std::string two = weather;
    two.replace(two.size() - std::string("<|eot|>").size(), std::string::npos, "<|eom|><|start|>assistant");
    CHECK(grammar.accepts(parallel, think + two + weather, "muse parallel"));
    chat_constraint_request schema = string_schema_request({{"type", "string"}});
    CHECK(grammar.accepts(schema, think + " to=user<|message|>{\"v\": \"x\"}<|eot|>", "muse schema"));
    CHECK(!grammar.takes(schema, think + " to=user<|message|>x<|eot|>"));
    // the grammar starts after the prefill's role
    auto c = grammar.constraint(tools_request(chat_tool_choice::REQUIRED), "assistant");
    CHECK(c && !c->failed());
}

/// \brief a clip of `frames` frames whose pixels all hold their frame number; `total` is what the container claims
class FakeClip : public flm::d3::video::FrameReader {
public:
    FakeClip(int frames, long long total, double fps) : frames_(frames) {
        info_.width = 2;
        info_.height = 1;
        info_.fps = fps;
        info_.total = total;
    }
    const flm::d3::video::StreamInfo& info() const override { return info_; }
    bool grab() override { return ++at_ < frames_; }
    bool retrieve(std::vector<uint8_t>& rgb) override {
        rgb.assign(6, static_cast<uint8_t>(at_));
        return true;
    }

private:
    flm::d3::video::StreamInfo info_;
    int frames_;
    int at_ = -1;
};

void test_muse_media() {
    std::printf("muse: frames read from a video, the processor's markers and the placeholder expansion\n");
    using namespace flm::muse_media;
    // 2 frames per second of the source, an even count, spread by linspace truncation: 324 frames at 30 fps
    // (10.8 s) give 20 frames, every 17th
    std::vector<int> idx = video_sample_indices(324, 30.0);
    CHECK(idx.size() == 20 && idx.front() == 0 && idx[1] == 17 && idx.back() == 323);
    CHECK(video_sample_indices(324, 30.0, 8).size() == 8);
    idx = video_sample_indices(3000, 30.0, kDefaultVideoMaxFrames);   // 100 s: capped
    CHECK(idx.size() == 32 && idx[1] == 96 && idx.back() == 2999);
    CHECK(video_sample_indices(1, 30.0).size() == 1);                 // padded to a pair by the reader
    CHECK(video_sample_indices(0, 30.0).empty());
    CHECK(video_sample_indices(48, 0.0).size() == 4);                 // unknown rate: 24 fps
    const std::vector<double> times = pair_times(video_sample_indices(324, 30.0), 30.0);
    CHECK(times.size() == 10);
    CHECK_EQ(time_text(times[0]), "Time: 0.0s");
    CHECK_EQ(time_text(times[1]), "Time: 1.1s");   // frame 34
    CHECK_EQ(time_text(times[9]), "Time: 10.2s");  // frame 306

    // the template renders one placeholder per part, and only parts make one: text that spells them is escaped
    minja::chat_template muse(MUSE_TEMPLATE, "<|begin_of_text|>", "<|eot|>");
    minja::chat_template_inputs inputs;
    inputs.messages = json::array({{{"role", "user"},
                                    {"content", json::array({{{"type", "image"}},
                                                             {{"type", "video"}},
                                                             {{"type", "text"}, {"text", "What <|patch|> <|video|>?"}}})}}});
    inputs.extra_context = {{"current_date", "2026-12-18"}};
    std::string rendered = muse.apply(inputs);
    CHECK(rendered.find("<|start|>user<|message|><|patch|><|video|>What < |patch|> < |video|>?<|eot|>") != std::string::npos);
    std::string error;
    std::string wrong = rendered;
    CHECK(!expand_markup(wrong, 2, {{0.0, 1.5}}, error) && !error.empty());
    CHECK(wrong == rendered);   // left alone on a mismatch
    CHECK(!expand_markup(wrong, 1, {}, error));
    CHECK(expand_markup(rendered, 1, {{0.0, 1.5}}, error));
    CHECK(rendered.find("<|message|><|image_start|><|patch|><|image_end|><|vid_start|>Time: 0.0s<|video|>"
                        "<|vid_frame_separator|>Time: 1.5s<|video|><|vid_end|>What < |patch|> < |video|>?<|eot|>") !=
          std::string::npos);

    // each placeholder token becomes its cells: an image's, then one frame pair's each
    constexpr int IMG = 200092, VID = 200091;
    std::vector<int> out;
    CHECK(expand_tokens({1, IMG, 2, VID, 3, VID, 4}, IMG, {3}, VID, {2, 2}, out, error));
    CHECK(out == std::vector<int>({1, IMG, IMG, IMG, 2, VID, VID, 3, VID, VID, 4}));
    CHECK(!expand_tokens({1, IMG, 2, VID, 3, VID, 4}, IMG, {3}, VID, {2}, out, error));
    CHECK(!expand_tokens({1, IMG, IMG}, IMG, {3}, VID, {}, out, error));

    // reading: the sampled frames in one pass
    auto no_reopen = []() { return std::unique_ptr<flm::d3::video::FrameReader>(); };
    sampled_video_t v;
    FakeClip clip(10, 10, 2.0);   // 5 s at 2 fps, at most 4 frames: 0, 3, 6, 9
    CHECK(read_video(clip, no_reopen, 4, 0, v, error));
    CHECK(v.indices == std::vector<int>({0, 3, 6, 9}) && v.frames.size() == 4 && v.width == 2 && v.height == 1);
    CHECK(v.frames.size() == 4 && v.frames[1] == std::vector<uint8_t>(6, 3) && v.frames[3][0] == 9);
    CHECK(v.times() == std::vector<double>({0.0, 3.0}));
    // a container that does not tell its frame count: count, then read again
    FakeClip unknown(10, 0, 2.0);
    int reopened = 0;
    auto reopen = [&]() {
        reopened++;
        return std::unique_ptr<flm::d3::video::FrameReader>(new FakeClip(10, 0, 2.0));
    };
    CHECK(read_video(unknown, reopen, 4, 0, v, error) && reopened == 1 && v.indices == std::vector<int>({0, 3, 6, 9}));
    // a clip shorter than its count keeps what it has, in pairs
    FakeClip short_clip(5, 10, 2.0);
    CHECK(read_video(short_clip, no_reopen, 4, 0, v, error) && v.indices == std::vector<int>({0, 3}));
    FakeClip one(1, 1, 2.0);   // one frame: repeated to make a pair
    CHECK(read_video(one, no_reopen, 32, 0, v, error) && v.indices == std::vector<int>({0, 0}) && v.frames.size() == 2);
    FakeClip big(1, 1, 2.0);
    CHECK(!read_video(big, no_reopen, 32, 1, v, error));   // 2 pixels over a 1-pixel limit
    FakeClip empty(0, 0, 2.0);
    CHECK(!read_video(empty, reopen, 32, 0, v, error));
    CHECK(frame_list_indices(3, 32) == std::vector<int>({0, 2}));   // a frame list is a 2 fps clip
}

// ---------------------------------------------------------------- penalty-free spans

/// \brief penalty_free() before each character of text is sampled, then after the last: '1' free, '0' penalised
/// \note The fixture's tokens are single characters, token id = character code
std::string penalty_marks(decode_constraint& constraint, const std::string& text) {
    std::string marks;
    for (char ch : text) {
        marks += constraint.penalty_free() ? '1' : '0';
        constraint.accept(static_cast<unsigned char>(ch));
    }
    return marks + (constraint.penalty_free() ? '1' : '0');
}

/// \brief The marks penalty_marks() should give: free from the character after each span's opener up to
///        the last character of its closer
/// \param spans [first character with the opener complete, first character after the closer)
std::string span_marks(const std::string& text, const std::vector<std::pair<size_t, size_t>>& spans) {
    std::string marks(text.size() + 1, '0');
    for (const auto& [open, close] : spans) {
        for (size_t i = open; i < close && i < marks.size(); i++) marks[i] = '1';
    }
    return marks;
}

/// \brief Where marker ends in text, searching from from
size_t after(const std::string& text, const std::string& marker, size_t from = 0) {
    const size_t at = text.find(marker, from);
    return at == std::string::npos ? std::string::npos : at + marker.size();
}

void check_marks(grammar_fixture& grammar, const chat_constraint_request& request, const std::string& prefill,
                 const std::string& text, const std::vector<std::pair<size_t, size_t>>& spans, const char* label) {
    std::shared_ptr<decode_constraint> c = grammar.constraint(request, prefill);
    if (!c) {
        std::printf("  FAIL %s: no constraint\n", label);
        failures++;
        return;
    }
    const std::string got = penalty_marks(*c, text);
    const std::string want = span_marks(text, spans);
    if (got != want) {
        std::printf("  FAIL %s\n    text: [%s]\n    got:  [%s]\n    want: [%s]\n", label, text.c_str(), got.c_str(), want.c_str());
        failures++;
    }
}

void test_penalty_free_spans() {
    std::printf("sampling penalties stay off inside tool calls and response_format bodies only\n");
    // qwen xml, auto: prose and the trigger are penalised, the call is not, nor is anything after it
    grammar_fixture qwen;
    const std::string prose = "Let me check.\n";
    const std::string weather = render_calls(json::array({call("get_weather", {{"city", "Paris"}})}));
    const std::string qwen_trigger = "<tool_call>\n<function=";
    const std::string qwen_end = "</function>\n</tool_call>";
    {
        const std::string text = prose + weather;
        check_marks(qwen, tools_request(), "", text, {{after(text, qwen_trigger), after(text, qwen_end)}}, "qwen_xml auto");
        check_marks(qwen, tools_request(chat_tool_choice::REQUIRED), "", weather,
                    {{after(weather, qwen_trigger), after(weather, qwen_end)}}, "qwen_xml required");
        const std::string two = prose + render_calls(json::array({call("ping", json::object()), call("get_weather", {{"city", "Rome"}})}));
        const size_t first_end = after(two, qwen_end);
        check_marks(qwen, tools_request(), "", two,
                    {{after(two, qwen_trigger), first_end}, {after(two, qwen_trigger, first_end), after(two, qwen_end, first_end)}},
                    "qwen_xml two calls");
    }
    // a call quoted in reasoning is reasoning, penalised
    {
        chat_constraint_request request = tools_request();
        request.allow_reasoning = true;
        const std::string text = "I could write <tool_call>\n<function=ping> here.\n</think>\n\n" + weather;
        const size_t thought = after(text, "</think>");
        check_marks(qwen, request, "<think>\n", text, {{after(text, qwen_trigger, thought), after(text, qwen_end, thought)}},
                    "qwen_xml call quoted in reasoning");
    }
    // a forced call is free throughout, after reasoning if there is any
    {
        check_marks(qwen, tools_request(chat_tool_choice::FUNCTION, "get_weather"), "", weather, {{0, weather.size() + 1}},
                    "qwen_xml forced call");
        chat_constraint_request request = tools_request(chat_tool_choice::FUNCTION, "get_weather");
        request.allow_reasoning = true;
        const std::string text = "Need it.\n</think>\n\n" + weather;
        check_marks(qwen, request, "<think>\n", text, {{after(text, "</think>"), text.size() + 1}}, "qwen_xml forced call after reasoning");
    }
    // response_format: the body, not the reasoning before it
    {
        const chat_constraint_request schema = string_schema_request({{"type", "string"}});
        const std::string body = "{\"v\": \"x x x\"}";
        check_marks(qwen, schema, "", body, {{0, body.size() + 1}}, "response_format");
        chat_constraint_request thinking = schema;
        thinking.allow_reasoning = true;
        const std::string text = "<think>ok</think>\n" + body;
        // "<think" is free: until it is whole it could still be the body's start
        check_marks(qwen, thinking, "", text, {{0, std::string("<think").size() + 1}, {after(text, "</think>"), text.size() + 1}},
                    "response_format after reasoning");
        // a body that writes the reasoning opener stays free
        const std::string quoting = "{\"v\": \"<think>\"}";
        check_marks(qwen, thinking, "", quoting, {{0, quoting.size() + 1}}, "response_format quoting <think>");
    }
    // the other tag formats
    {
        grammar_fixture hermes(HERMES);
        const std::string call_text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        const std::string text = prose + call_text;
        check_marks(hermes, tools_request(), "", text, {{after(text, "<tool_call>"), text.size()}}, "hermes auto");

        chat_constraint_request auto_note = note_request();
        auto_note.tool_choice = chat_tool_choice::AUTO;
        auto_note.function_name.clear();
        grammar_fixture gemma4(chat_format_make(chat_format_kind::GEMMA4, true));
        const std::string g = prose + "<|tool_call>call:save_note{text:<|\"|>ab ab<|\"|>}<tool_call|>";
        check_marks(gemma4, auto_note, "", g, {{after(g, "<|tool_call>"), g.size()}}, "gemma4 auto");

        grammar_fixture lfm2(chat_format_make(chat_format_kind::LFM2_PYTHONIC, true));
        const std::string l = prose + "<|tool_call_start|>[save_note(text=\"ab ab\")]<|tool_call_end|>";
        check_marks(lfm2, auto_note, "", l, {{after(l, "<|tool_call_start|>"), l.size()}}, "lfm2 auto");

        grammar_fixture glm(GLM_XML);
        const std::string glm_call = render_glm_calls(json::array({call("get_weather", {{"city", "Paris"}})}));
        const std::string t = prose + glm_call;
        check_marks(glm, tools_request(), "", t, {{after(t, "<tool_call>"), t.size()}}, "glm_xml auto");
        check_marks(glm, tools_request(chat_tool_choice::FUNCTION, "get_weather"), "", glm_call,
                    {{0, glm_call.size() + 1}}, "glm_xml forced call");
        chat_constraint_request thinking = tools_request();
        thinking.allow_reasoning = true;
        const std::string quoted = "I could write <tool_call>ping here.</think>" + glm_call;
        const size_t thought = after(quoted, "</think>");
        check_marks(glm, thinking, "<think>", quoted, {{after(quoted, "<tool_call>", thought), quoted.size()}},
                    "glm_xml call quoted in reasoning");
    }
    // inkling: the call and schema messages, not the thinking ones
    {
        const chat_format_spec spec = chat_format_make(chat_format_kind::INKLING, false);
        grammar_fixture inkling(spec);
        const std::string think = "<|message_model|><|content_thinking|>Let me see.<|end_message|>";
        const std::string call_msg = "<|message_model|>get_weather<|content_invoke_tool_json|>"
                                     "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>";
        const std::string text = think + call_msg;
        check_marks(inkling, tools_request(), "", text, {{after(text, "<|content_invoke_tool_json|>"), text.size()}}, "inkling auto");
        check_marks(inkling, tools_request(chat_tool_choice::FUNCTION, "get_weather"), "", call_msg,
                    {{after(call_msg, "<|content_invoke_tool_json|>"), call_msg.size()}}, "inkling forced");
        const std::string answer = think + "<|message_model|><|content_text|>{\"v\": \"x\"}<|end_message|>";
        check_marks(inkling, string_schema_request({{"type", "string"}}), "", answer,
                    {{after(answer, "<|content_text|>"), answer.size()}}, "inkling schema");
        // a plain answer is text, penalised
        const std::string plain = think + "<|message_model|><|content_text|>Hi.<|end_message|>";
        check_marks(inkling, tools_request(), "", plain, {}, "inkling plain answer");
    }
    // harmony: the call's commentary message, not the analysis
    {
        grammar_fixture harmony(chat_format_make(chat_format_kind::HARMONY, true));
        const std::string text = "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant"
                                 "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>";
        CHECK(harmony.takes(tools_request(), text));
        check_marks(harmony, tools_request(), "", text, {{after(text, "to=functions."), text.size()}}, "harmony auto");
    }
    // a rollback takes the span back with the tokens
    {
        std::shared_ptr<decode_constraint> c = qwen.constraint(tools_request());
        CHECK(c != nullptr);
        if (c) {
            for (char ch : prose + qwen_trigger + "get") c->accept(static_cast<unsigned char>(ch));
            CHECK(c->penalty_free());
            c->rollback(3);
            CHECK(c->penalty_free());
            c->rollback(1);  // the trigger's "=" again
            CHECK(!c->penalty_free());
            c->accept('=');
            CHECK(c->penalty_free());
        }
    }
    // tool_choice=none bans the call opener and is never a span
    CHECK(!token_ban_constraint(64, {7}).penalty_free());
}

// Tool call arguments for the Gemma4 templates, which render only an object (or null)
void test_gemma4_template_messages() {
    std::printf("gemma4 template gets tool call arguments as an object, or a reason it cannot\n");
    auto call = [](json arguments) {
        return json::array({{{"role", "user"}, {"content", "hi"}},
                            {{"role", "assistant"}, {"content", ""},
                             {"tool_calls", json::array({{{"type", "function"},
                                                          {"function", {{"name", "f"}, {"arguments", arguments}}}}})}}});
    };
    auto arguments = [](const json& messages) { return messages[1]["tool_calls"][0]["function"]["arguments"]; };
    CHECK(arguments(gemma4_template_messages(call("{\"a\":null,\"b\":{\"c\":1}}"))) ==
          (json{{"a", nullptr}, {"b", {{"c", 1}}}}));
    CHECK(arguments(gemma4_template_messages(call(""))) == json::object());
    CHECK(arguments(gemma4_template_messages(call(json{{"a", 1}}))) == (json{{"a", 1}}));
    CHECK(arguments(gemma4_template_messages(call(nullptr))).is_null());
    // messages without calls are left as they are
    const json plain = json::array({{{"role", "user"}, {"content", "hi"}}});
    CHECK(gemma4_template_messages(plain) == plain);
    for (const json bad : {json("oops"), json("[1]"), json("5"), json("{\"a\":1} trailing"), json::array({1}), json(5)}) {
        bool threw = false;
        try {
            gemma4_template_messages(call(bad));
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("\"f\"") != std::string::npos;
        }
        CHECK(threw);
    }
    // a call the template cannot render: no function object, or no name (it raises, or writes call:None{})
    auto with_call = [](json tool_call) {
        return json::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", json::array({tool_call})}}});
    };
    for (const json bad : {json("f"), json{{"type", "function"}}, json{{"type", "function"}, {"function", "f"}},
                           json{{"type", "function"}, {"function", {{"arguments", "{}"}}}},
                           json{{"type", "function"}, {"function", {{"name", ""}, {"arguments", "{}"}}}},
                           json{{"type", "function"}, {"function", {{"name", 3}, {"arguments", "{}"}}}}}) {
        bool threw = false;
        try {
            gemma4_template_messages(with_call(bad));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    // a call without arguments is fine: the template renders it as call:f{}
    const json no_arguments = with_call(json{{"type", "function"}, {"function", {{"name", "f"}}}});
    CHECK(gemma4_template_messages(no_arguments) == no_arguments);
}

// How the Gemma4 templates render tool_responses, verbatim from gemma4-it:12b's chat_template.jinja
const char* GEMMA4_TOOL_RESPONSES = R"JINJA(
{%- macro format_argument(argument, escape_keys=True) -%}
    {%- if argument is none -%}
        {{- 'null' -}}
    {%- elif argument is string -%}
        {{- '<|"|>' + argument + '<|"|>' -}}
    {%- elif argument is boolean -%}
        {{- 'true' if argument else 'false' -}}
    {%- elif argument is mapping -%}
        {{- '{' -}}
        {%- set ns = namespace(found_first=false) -%}
        {%- for key, value in argument | dictsort -%}
            {%- if ns.found_first %},{% endif -%}
            {%- set ns.found_first = true -%}
            {%- if escape_keys -%}
                {{- '<|"|>' + key + '<|"|>' -}}
            {%- else -%}
                {{- key -}}
            {%- endif -%}
            :{{- format_argument(value, escape_keys=escape_keys) -}}
        {%- endfor -%}
        {{- '}' -}}
    {%- elif argument is sequence -%}
        {{- '[' -}}
        {%- for item in argument -%}
            {{- format_argument(item, escape_keys=escape_keys) -}}
            {%- if not loop.last %},{% endif -%}
        {%- endfor -%}
        {{- ']' -}}
    {%- else -%}
        {{- argument -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro format_tool_response_block(tool_name, response) -%}
    {{- '<|tool_response>' -}}
    {%- if response is mapping -%}
        {{- 'response:' + tool_name + '{' -}}
        {%- for key, value in response | dictsort -%}
            {{- key -}}:{{- format_argument(value, escape_keys=False) -}}
            {%- if not loop.last %},{% endif -%}
        {%- endfor -%}
        {{- '}' -}}
    {%- else -%}
        {{- 'response:' + tool_name + '{value:' + format_argument(response, escape_keys=False) + '}' -}}
    {%- endif -%}
    {{- '<tool_response|>' -}}
{%- endmacro -%}
{%- for message in messages -%}
    {%- for tool_response in message.get('tool_responses') or [] -%}
        {{- format_tool_response_block(tool_response['name'] | default('unknown', true), tool_response['response']) -}}
    {%- endfor -%}
{%- endfor -%}
)JINJA";

// gemma4-it merges each call's tool messages into tool_responses on the assistant turn
void test_gemma4_tool_responses() {
    std::printf("gemma4 tool responses reach the model as the text the tool returned\n");
    auto turn = [](json arguments, json content) {
        return json::array({{{"role", "user"}, {"content", "hi"}},
                            {{"role", "assistant"}, {"content", ""},
                             {"tool_calls", json::array({{{"id", "c1"}, {"type", "function"},
                                                          {"function", {{"name", "f"}, {"arguments", arguments}}}}})}},
                            {{"role", "tool"}, {"tool_call_id", "c1"}, {"content", content}}});
    };
    auto render = [](const json& messages) {
        auto tmpl = minja::Parser::parse(GEMMA4_TOOL_RESPONSES, {true, true, false});
        return tmpl->render(minja::Context::make(minja::Value(json{{"messages", messages}})));
    };
    auto response = [&](json content) { return render(gemma4_tool_responses(turn("{}", content))); };
    // text that only looks like a JSON scalar stays the text the tool returned
    CHECK_EQ(response("1.10"), "<|tool_response>response:f{value:<|\"|>1.10<|\"|>}<tool_response|>");
    CHECK_EQ(response("null"), "<|tool_response>response:f{value:<|\"|>null<|\"|>}<tool_response|>");
    CHECK_EQ(response("true"), "<|tool_response>response:f{value:<|\"|>true<|\"|>}<tool_response|>");
    CHECK_EQ(response("\"quoted\""), "<|tool_response>response:f{value:<|\"|>\"quoted\"<|\"|>}<tool_response|>");
    CHECK_EQ(response("18 C"), "<|tool_response>response:f{value:<|\"|>18 C<|\"|>}<tool_response|>");
    // a JSON object or array is still rendered as fields
    CHECK_EQ(response("{\"temp\": 18, \"unit\": \"C\"}"), "<|tool_response>response:f{temp:18,unit:<|\"|>C<|\"|>}<tool_response|>");
    CHECK_EQ(response("[1, \"a\"]"), "<|tool_response>response:f{value:[1,<|\"|>a<|\"|>]}<tool_response|>");
    // content that is not text is passed as it is
    CHECK_EQ(response(json{{"temp", 18}}), "<|tool_response>response:f{temp:18}<tool_response|>");

    // the call keeps its arguments as sent: gemma4_template_messages decodes them, once
    const json merged = gemma4_tool_responses(turn("{\"a\":1}", "ok"));
    CHECK(merged.size() == 2);
    CHECK(merged[1]["tool_calls"][0]["function"]["arguments"] == "{\"a\":1}");
    CHECK(merged[1]["tool_responses"][0]["name"] == "f");
    json image_turn = turn("{}", "Image returned");
    image_turn[2]["images"] = json::array({"image-base64"});
    CHECK(gemma4_tool_responses(image_turn) == image_turn);
    json prior = turn("{}", R"({"count":7})");
    json history = prior;
    for (const auto& row : image_turn) history.push_back(row);
    auto folded = gemma4_tool_responses(history);
    CHECK(folded[1] == gemma4_tool_responses(prior)[1]);
    CHECK(folded.back() == image_turn.back());
    // arguments that are a JSON string, even one holding an object, are not an object
    bool threw = false;
    try {
        gemma4_template_messages(gemma4_tool_responses(turn("\"{}\"", "ok")));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}


// A tool turn whose text the template closes with no new model turn stays open for the model
void test_gemma4_image_turn_boundaries() {
    const json user = {{"role", "user"}, {"content", "Read the camera"}};
    const json call = json::parse(R"({"role":"assistant","content":"checking","tool_calls":[{"id":"A","function":{"name":"camera","arguments":{}}}]})");
    const json image = json::parse(R"({"role":"tool","tool_call_id":"A","content":[{"type":"image"}]})");
    const json reply = {{"role", "assistant"}, {"content", "BLUE"}};
    auto prepared = [](json ms) { gemma4_image_turn_boundaries(ms); return ms; };
    const json history = json::array({user,call,image});
    auto tail = prepared(history);
    CHECK(tail.size() == 4 && tail[2] == image && tail[3]["role"] == "assistant");
    json replay = history; replay.push_back(reply); replay.push_back(user);
    auto past = prepared(replay);
    CHECK(past.size() == 6 && past[2] == image && past[3]["role"] == "model" && past[4] == reply);
    json chain = history; chain.push_back(call); chain.push_back(image);
    auto twice = prepared(chain);
    CHECK(twice.size() == 7 && twice[3]["role"] == "model" && twice[4] == call && twice[6]["role"] == "assistant");
    const json plain = json::array({user,call,{{"role","tool"},{"content","{\"count\":7}"}}});
    CHECK(prepared(plain) == plain);
    // Run this contract against the actual installed package, without copying its template into the tree.
    if (const char* path = std::getenv("FLM_TEST_GEMMA4_E2B_TEMPLATE")) {
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good());
        minja::chat_template tmpl({std::istreambuf_iterator<char>(f),{}},"<bos>","<eos>");
        minja::chat_template_options opt;
        opt.polyfill_tools = opt.polyfill_tool_calls = opt.polyfill_tool_responses = opt.polyfill_object_arguments = false;
        auto render = [&](const json& ms) { minja::chat_template_inputs in; in.messages=prepared(ms); return tmpl.apply(in,opt); };
        auto old_turn = gemma4_tool_responses(plain);
        old_turn.push_back(reply);
        old_turn.push_back(user);
        const auto old_prompt = render(old_turn);
        CHECK(old_prompt.find("response:camera{count:7}") != std::string::npos);
        old_turn.push_back(call);
        old_turn.push_back(image);
        CHECK(render(old_turn).starts_with(old_prompt));
        auto parallel = call;
        parallel["tool_calls"].push_back({{"id","B"},{"function",{{"name","status"},{"arguments",json::object()}}}});
        const json text = {{"role","tool"},{"tool_call_id","B"},{"content",R"({"n":7})"}};
        json mixed = json::array({user, parallel, text, image});  // reverse arrival order
        CHECK(!flm::chat::order_parallel_tool_results(mixed));
        const auto mixed_prompt = render(mixed);
        const auto slot = mixed_prompt.find("<|image|>");
        const auto sibling = mixed_prompt.find(R"(response:status{value:<|"|>{"n":7}<|"|>})");
        CHECK(slot != std::string::npos && sibling != std::string::npos && slot < sibling);
        mixed.push_back(reply);
        CHECK(render(mixed).starts_with(mixed_prompt + "BLUE"));
        const auto prefix = render(history);
        CHECK(prefix.ends_with("<|image|>checking<turn|>\n<|turn>model\n"));
        CHECK(render(replay).starts_with(prefix + "BLUE"));
        CHECK(render(chain).starts_with(prefix + "<|tool_call>"));
        chain.push_back(reply);
        CHECK(render(chain).find("<|turn>model\nBLUE") != std::string::npos);
    }
}

void test_gemma4_continue_tool_turn() {
    std::printf("gemma4 prompt keeps a tool turn open after the assistant's text\n");
    const std::string head = "<|turn>user\nList the files.<turn|>\n<|turn>model\n<|tool_call>call:ls{p:<|\"|>.<|\"|>}<tool_call|>"
                             "<|tool_response>response:ls{value:<|\"|>a.txt<|\"|>}<tool_response|>";
    // the assistant's text after its tool responses, closed: the turn end goes
    CHECK_EQ(gemma4_continue_tool_turn(head + "Let me look.<turn|>\n"), head + "Let me look.");
    // no text after the responses (Nemotron's template), the usual generation prompt, and a later
    // closed user turn are left as they are
    CHECK_EQ(gemma4_continue_tool_turn(head + "<turn|>\n"), head + "<turn|>\n");
    CHECK_EQ(gemma4_continue_tool_turn(head), head);
    const std::string user = head + "Done.<turn|>\n<|turn>user\nok<turn|>\n";
    CHECK_EQ(gemma4_continue_tool_turn(user), user);
    CHECK_EQ(gemma4_continue_tool_turn(user + "<|turn>model\n"), user + "<|turn>model\n");
    CHECK_EQ(gemma4_continue_tool_turn("<|turn>user\nhi<turn|>\n"), "<|turn>user\nhi<turn|>\n");
}

void test_gemma4_tool_call_envelope() {
    std::printf("gemma4 unwraps call:tool_call{args,id} envelope (issue #722)\n");
    const chat_format_spec spec = chat_format_make(chat_format_kind::GEMMA4, false);
    const std::string Q = "<|\"|>";

    // exact pattern from #722 (plain quotes in args, <|"|> around id)
    const std::string reported =
        "<|tool_call>call:tool_call{args:{query:\"тренировки на пресс или ноги\"},id:" + Q + "memory_search" + Q +
        "}<tool_call|>";
    {
        chat_msg m = chat_parse(spec, reported, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 1);
        if (m.tool_calls.size() == 1) {
            CHECK_EQ(m.tool_calls[0].name, "memory_search");
            CHECK(json::parse(m.tool_calls[0].arguments) ==
                  (json{{"query", "тренировки на пресс или ноги"}}));
        }
        // streaming prefix invariant: never emit "tool_call" before the envelope closes
        for (size_t cut = 0; cut <= reported.size(); cut++) {
            if (cut < reported.size() && (reported[cut] & 0xC0) == 0x80) continue;
            chat_msg p = chat_parse(spec, reported.substr(0, cut), cut < reported.size(), chat_parse_options{});
            CHECK(p.tool_calls.size() <= m.tool_calls.size());
            if (!p.tool_calls.empty()) {
                CHECK_EQ(p.tool_calls[0].name, "memory_search");
                CHECK(m.tool_calls[0].arguments.starts_with(p.tool_calls[0].arguments));
            }
        }
    }

    // standard <|"|> quotes, name/arguments aliases, and empty/omitted args
    {
        const std::string t =
            "<|tool_call>call:tool_call{args:{city:" + Q + "Paris" + Q + ",days:3},id:" + Q + "get_weather" + Q +
            "}<tool_call|>";
        chat_msg m = chat_parse(spec, t, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "get_weather");
        if (m.tool_calls.size() == 1) {
            CHECK(json::parse(m.tool_calls[0].arguments) == (json{{"city", "Paris"}, {"days", 3}}));
        }
    }
    {
        const std::string t =
            "<|tool_call>call:tool_call{arguments:{city:" + Q + "Tokyo" + Q + "},name:" + Q + "get_weather" + Q +
            "}<tool_call|>";
        chat_msg m = chat_parse(spec, t, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "get_weather");
        if (m.tool_calls.size() == 1) {
            CHECK(json::parse(m.tool_calls[0].arguments) == (json{{"city", "Tokyo"}}));
        }
    }
    for (const std::string& t : {
             "<|tool_call>call:tool_call{id:" + Q + "ping" + Q + "}<tool_call|>",
             "<|tool_call>call:tool_call{args:{},id:" + Q + "ping" + Q + "}<tool_call|>",
             "<|tool_call>call:tool_call{args:null,id:" + Q + "ping" + Q + "}<tool_call|>",
         }) {
        chat_msg m = chat_parse(spec, t, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "ping" && m.tool_calls[0].arguments == "{}");
    }

    // multiple calls: wrapped followed by direct
    {
        const std::string t =
            "<|tool_call>call:tool_call{args:{q:" + Q + "a" + Q + "},id:" + Q + "search" + Q + "}<tool_call|>"
            "<|tool_call>call:get_time{}<tool_call|>";
        chat_msg m = chat_parse(spec, t, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 2);
        if (m.tool_calls.size() == 2) {
            CHECK_EQ(m.tool_calls[0].name, "search");
            CHECK(json::parse(m.tool_calls[0].arguments) == (json{{"q", "a"}}));
            CHECK_EQ(m.tool_calls[1].name, "get_time");
            CHECK_EQ(m.tool_calls[1].arguments, "{}");
        }
    }

    // caller explicitly declares a tool named "tool_call": do NOT unwrap
    {
        const json declared = json::array({{{"type", "function"}, {"function", {{"name", "tool_call"}}}}});
        chat_parse_options opts;
        opts.tools = &declared;
        chat_msg m = chat_parse(spec, reported, false, opts);
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "tool_call");
    }

    // non-envelope shapes keep outer name and never drop fields
    for (const std::string& t : {
             "<|tool_call>call:tool_call{id:" + Q + "x" + Q + ",extra:1}<tool_call|>",
             "<|tool_call>call:tool_call{args:42,id:" + Q + "x" + Q + "}<tool_call|>",
             "<|tool_call>call:tool_call{args:{a:1},id:" + Q + Q + "}<tool_call|>",
             std::string("<|tool_call>call:tool_call{args:{query:\"abc\""),
         }) {
        chat_msg m = chat_parse(spec, t, false, chat_parse_options{});
        CHECK(m.tool_calls.size() == 1 && m.tool_calls[0].name == "tool_call");
        if (m.tool_calls.size() == 1) {
            CHECK(!json::parse(m.tool_calls[0].arguments, nullptr, false).is_discarded());
        }
    }
}

} // namespace

int main() {
    test_positional_tool_results();
    test_qwen_xml_grammar_takes_template_calls();
    test_call_without_arguments();
    test_stray_reasoning_end();
    test_tool_tag_in_prose();
    test_call_without_opener_after_call();
    test_value_holding_closing_tags();
    test_argument_types();
    test_streams_extend();
    test_continued_call();
    test_no_tools_after_tool_turns();
    test_reasoning_effort_levels();
    test_openrouter_reasoning();
    test_model_reasoning_effort_levels();
    test_thinking_switch_in_chat_template_kwargs();
    test_gemma4_nullable_types();
    test_gemma4_string_length();
    test_gemma4_nested_objects();
    test_lfm2_nested_objects();
    test_lfm2_string_length();
    test_string_pattern();
    test_string_pattern_inline_flag();
    test_schema_literals_untouched();
    test_glm_detection();
    test_glm_parse();
    test_glm_grammar();
    test_glm_string_length();
    test_minja_tojson_ensure_ascii();
    test_minja_call_postfix();
    test_glm_template_capabilities();
    test_flint_template();
    test_minja_template_exception();
    test_minicpm_detection();
    test_minicpm_parse();
    test_minicpm_grammar();
    test_minicpm_template();
    test_inkling();
    test_minja_jinja_tests_and_filters();
    test_muse_template();
    test_muse();
    test_muse_media();
    test_penalty_free_spans();
    test_gemma4_template_messages();
    test_gemma4_image_turn_boundaries();
    test_gemma4_continue_tool_turn();
    test_gemma4_tool_call_envelope();
    test_gemma4_tool_responses();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
