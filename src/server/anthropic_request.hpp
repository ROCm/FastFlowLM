/// \file anthropic_request.hpp
/// \brief Convert Anthropic Messages input into the shared chat request.
#pragma once
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <nlohmann/json.hpp>
#include "AutoModel/reasoning_effort_levels.hpp"
#include "chat/positional_tool_results.hpp"

namespace flm::anthropic {
using json = nlohmann::ordered_json;
using fields = std::initializer_list<std::string_view>;

struct request_error : std::invalid_argument {
    request_error(const std::string& path, const std::string& what)
        : std::invalid_argument(path + ": " + what) {}
};

inline void keys(const json& obj, const std::string& path, fields allowed) {
    if (!obj.is_object()) throw request_error(path.empty() ? "body" : path, "expected an object");
    for (auto it = obj.begin(); it != obj.end(); ++it)
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
            throw request_error(path.empty() ? it.key() : path + "." + it.key(), "unsupported field");
}

inline const json& member(const json& obj, const char* key, const std::string& path, json::value_t type) {
    auto it = obj.find(key);
    if (it == obj.end() || it->type() != type)
        throw request_error(path.empty() ? key : path + "." + key, "missing or incorrect type");
    return *it;
}
inline std::string text(const json& obj, const char* key, const std::string& path) {
    return member(obj, key, path, json::value_t::string).get<std::string>();
}
inline int integer(const json& obj, const char* key, const std::string& path, int min) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer() || *it < min || *it > std::numeric_limits<int>::max())
        throw request_error(path.empty() ? key : path + "." + key, "expected an integer in range");
    return it->get<int>();
}
inline std::string at_index(const std::string& p, size_t i) { return p + "[" + std::to_string(i) + "]"; }

inline std::string text_blocks(const json& content, const std::string& p) {
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) throw request_error(p, "expected text or text blocks");
    std::string result;
    for (size_t i = 0; i < content.size(); ++i) {
        const auto at = at_index(p,i);
        const auto& b = content[i];
        if (text(b,"type",at) != "text") throw request_error(at+".type","only text supported here");
        keys(b,at,{"type","text","cache_control"});
        if (i) result += "\n";
        result += text(b,"text",at);
    }
    return result;
}

inline json image_block(const json& b, const std::string& p, std::string& first_image, bool tool = false) {
    if (first_image.empty()) first_image = p;
    keys(b,p,{"type","source","cache_control"});
    const auto& src = member(b,"source",p,json::value_t::object);
    const auto sp = p+".source";
    if (text(src,"type",sp) != "base64") throw request_error(sp+".type","send an inline base64 image");
    keys(src,sp,{"type","media_type","data"});
    const auto mime = text(src,"media_type",sp);
    if (mime!="image/png" && mime!="image/jpeg" && mime!="image/webp" && (tool || mime!="image/gif"))
        throw request_error(sp+".media_type","unsupported image media type");
    return {{"type","image_url"},{"_source_path",sp+".data"},
            {"image_url",{{"url","data:"+mime+";base64,"+text(src,"data",sp)}}}};
}

inline json tool_result_content(const json& content, const std::string& p, std::string& first_image) {
    if (content.is_string()) return content;
    if (!content.is_array()) throw request_error(p,"expected text or image blocks");
    json parts = json::array();
    std::string joined_text;
    bool has_image = false;
    size_t run_length = 0;
    bool run_has_text = false;
    for (size_t i = 0; i < content.size(); ++i) {
        const auto at = at_index(p,i);
        const auto& b = content[i];
        const auto type = text(b,"type",at);
        if (type == "text") {
            keys(b,at,{"type","text","cache_control"});
            if (i) joined_text += "\n";
            const auto value = text(b,"text",at);
            joined_text += value;
            // After an image, defer leading blank lines until a real caption arrives. This keeps
            // all its separators, without turning empty results into an unsupported Gemma layout.
            const size_t breaks = !has_image || run_has_text ? (run_length ? 1 : 0) :
                                  value.empty() ? 0 : run_length;
            parts.push_back({{"type","text"},{"text",std::string(breaks, '\n') + value},{"_source_path",at+".text"}});
            ++run_length;
            run_has_text |= !value.empty();
        } else if (type == "image") {
            parts.push_back(image_block(b,at,first_image,true));
            run_length = 0;
            run_has_text = false;
            has_image = true;
        } else throw request_error(at+".type","only text or image supported here");
    }
    return has_image ? parts : json(joined_text);
}

inline bool provided(const json& obj, const char* key) {
    const auto it = obj.find(key);
    return it != obj.end() && !it->is_null();
}

inline json prompt_fields(const json& req, std::string& first_image) {
    json result = json::object(), out = json::array();
    if (provided(req,"system")) out.push_back({{"role","system"},{"content",text_blocks(req.at("system"),"system")}});
    std::set<std::string> seen, pending;
    const auto& messages = member(req,"messages","",json::value_t::array);
    if (messages.empty()) throw request_error("messages","expected at least one turn");
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto at = at_index("messages",i);
        const auto& msg = messages[i];
        keys(msg,at,{"role","content"});
        const auto role = text(msg,"role",at);
        if (role != "user" && role != "assistant") throw request_error(at+".role","expected user or assistant");
        if (!msg.contains("content")) throw request_error(at+".content","required");
        const auto& c = msg["content"];
        if (c.is_string()) {
            if (!pending.empty()) throw request_error(at+".content","missing tool results");
            out.push_back(msg);
            continue;
        }
        if (!c.is_array() || c.empty()) throw request_error(at+".content","expected text or nonempty blocks");
        json parts = json::array(), calls = json::array();
        bool user_text_seen = false;
        std::string reasoning, answer;
        if (role == "assistant" && !pending.empty()) throw request_error(at,"missing tool results");
        for (size_t j = 0; j < c.size(); ++j) {
            const auto p = at_index(at+".content",j);
            const auto& b = c[j];
            const auto type = text(b,"type",p);
            if (type == "tool_result" && role == "user") {
                keys(b,p,{"type","tool_use_id","content","is_error","cache_control"});
                const auto id = text(b,"tool_use_id",p);
                if (!parts.empty() || !pending.erase(id)) throw request_error(p+".tool_use_id","late, unknown, or duplicate tool result");
                if (provided(b,"is_error") && member(b,"is_error",p,json::value_t::boolean).get<bool>())
                    throw request_error(p+".is_error","error results are not representable");
                out.push_back({{"role","tool"},{"tool_call_id",id},{"content",provided(b,"content") ?
                    tool_result_content(b["content"],p+".content",first_image) : json("")}});
            } else if (type == "tool_use" && role == "assistant") {
                keys(b,p,{"type","id","name","input","cache_control"});
                const auto id = text(b,"id",p), name = text(b,"name",p);
                if (id.empty() || !seen.insert(id).second) throw request_error(p+".id","empty or duplicate tool ID");
                if (name.empty()) throw request_error(p+".name","expected a tool name");
                pending.insert(id);
                calls.push_back({{"id",id},{"type","function"},{"function",{{"name",name},
                    {"arguments",member(b,"input",p,json::value_t::object).dump()}}}});
            } else if (type == "thinking" && role == "assistant") {
                keys(b,p,{"type","thinking","signature","cache_control"});
                if (!answer.empty() || !calls.empty() || !text(b,"signature",p).empty())
                    throw request_error(p,"only leading, unsigned local thinking can be replayed");
                reasoning += text(b,"thinking",p);
            } else if (type == "text") {
                keys(b,p,{"type","text","cache_control"});
                if (!pending.empty()) throw request_error(p,"text cannot precede outstanding tool results or follow a tool call");
                const auto value = text(b,"text",p);
                if (role == "assistant") answer += value;
                else {
                    user_text_seen |= !value.empty();
                    parts.push_back({{"type","text"},{"text",value}});
                }
            } else if (type == "image" && role == "user") {
                if (user_text_seen) throw request_error(p,"the local prompt accepts images before the turn's text only");
                if (!pending.empty()) throw request_error(p,"expected tool results first");
                parts.push_back(image_block(b,p,first_image));
            } else throw request_error(p+".type","unsupported "+role+" block: "+type);
        }
        if (role == "assistant") {
            json a = {{"role",role},{"content",answer}};
            if (!reasoning.empty()) a["reasoning_content"] = std::move(reasoning);
            if (!calls.empty()) a["tool_calls"] = std::move(calls);
            out.push_back(std::move(a));
        } else {
            if (!pending.empty()) throw request_error(at+".content","missing tool results");
            if (!parts.empty()) {
                if (parts.size()==1 && parts[0]["type"]=="text") out.push_back({{"role",role},{"content",parts[0]["text"]}});
                else out.push_back({{"role",role},{"content",std::move(parts)}});
            }
        }
    }
    if (!pending.empty()) throw request_error("messages","missing tool results");
    if (auto e = flm::chat::order_parallel_tool_results(out)) throw request_error("messages",e->message);
    result["messages"] = std::move(out);
    if (provided(req,"tools")) {
        const auto& tools = member(req,"tools","",json::value_t::array);
        result["tools"] = json::array();
        for (size_t i=0; i<tools.size(); ++i) {
            const auto at = at_index("tools",i);
            const auto& t = tools[i];
            if (provided(t,"type") && t["type"] != "custom") throw request_error(at+".type","only client tools are supported");
            keys(t,at,{"type","name","description","input_schema","cache_control","eager_input_streaming"});
            if (provided(t,"eager_input_streaming")) member(t,"eager_input_streaming",at,json::value_t::boolean);
            json fn = {{"name",text(t,"name",at)},{"parameters",member(t,"input_schema",at,json::value_t::object)}};
            if (fn["name"]=="") throw request_error(at+".name","expected a tool name");
            if (provided(t,"description")) fn["description"] = text(t,"description",at);
            result["tools"].push_back({{"type","function"},{"function",std::move(fn)}});
        }
    }
    return result;
}

struct generation_request { json chat; int thinking_budget = 0; bool show_local_thinking = true; std::string first_image; };
inline generation_request convert(const json& req) {
    keys(req,"",{"model","max_tokens","messages","system","tools","tool_choice","thinking","output_config",
                 "stream","temperature","top_p","top_k","frequency_penalty","presence_penalty","seed",
                 "stop_sequences","metadata","service_tier","cache_control"});
    generation_request out;
    out.chat = prompt_fields(req, out.first_image);
    if (req.at("messages").back().at("role")=="assistant")
        throw request_error(at_index("messages",req.at("messages").size()-1)+".role",
                            "final assistant prefill is not supported");
    auto& c = out.chat;
    c["model"] = text(req,"model","");
    if (c["model"]=="") throw request_error("model","expected a model name");
    const int total = integer(req,"max_tokens","",1);
    c["max_tokens"] = total;
    if (provided(req,"stream")) c["stream"] = member(req,"stream","",json::value_t::boolean);
    for (const char* k : {"temperature","top_p"}) if (provided(req,k)) {
        if (!req[k].is_number() || req[k]<0 || req[k]>1) throw request_error(k,"expected a number from 0 to 1");
        c[k] = req[k];
    }
    if (provided(req,"top_k")) c["top_k"] = integer(req,"top_k","",0);
    for (const char* k : {"frequency_penalty","presence_penalty"}) if (provided(req,k)) {
        const auto& value = req.at(k);
        if (!value.is_number() || value.get<double>() < -2.0 || value.get<double>() > 2.0)
            throw request_error(k,"expected a number from -2 to 2");
        c[k] = value;
    }
    if (provided(req,"seed")) {
        if (!req.at("seed").is_number_integer()) throw request_error("seed","expected an integer");
        c["seed"] = req.at("seed");
    }
    if (provided(req,"stop_sequences") && !member(req,"stop_sequences","",json::value_t::array).empty())
        throw request_error("stop_sequences","matched stop sequences are not available");
    if (provided(req,"tool_choice")) {
        const auto& choice = req["tool_choice"];
        const auto mode = text(choice,"type","tool_choice");
        if (mode == "tool") {
            keys(choice,"tool_choice",{"type","name","disable_parallel_tool_use"});
            c["tool_choice"] = {{"type","function"},{"function",{{"name",text(choice,"name","tool_choice")}}}};
        } else {
            keys(choice,"tool_choice",{"type","disable_parallel_tool_use"});
            if (mode!="auto" && mode!="any" && mode!="none") throw request_error("tool_choice.type","unsupported mode");
            c["tool_choice"] = mode=="any" ? "required" : mode;
        }
        if (provided(choice,"disable_parallel_tool_use"))
            c["parallel_tool_calls"] = !member(choice,"disable_parallel_tool_use","tool_choice",json::value_t::boolean).get<bool>();
    }
    std::optional<std::string> effort;
    if (provided(req,"output_config")) {
        const auto& config = member(req,"output_config","",json::value_t::object);
        keys(config,"output_config",{"effort"});
        if (provided(config,"effort")) {
            effort = text(config,"effort","output_config");
            if (!flm::inkling_valid_effort(*effort))
                throw request_error("output_config.effort",
                    "expected none, minimal, low, medium, high, xhigh, max, or a number in [0, 0.99]");
        }
    }
    auto read_display = [&](const json& t) {
        if (!provided(t,"display")) return;
        const auto mode = text(t,"display","thinking");
        if (mode!="summarized" && mode!="omitted")
            throw request_error("thinking.display","expected summarized or omitted");
        // Local models have no summarizer. Withhold raw reasoning rather than
        // mislabel it as a summary or replay fabricated text on the next turn.
        out.show_local_thinking = false;
    };
    if (provided(req,"thinking")) {
        const auto& t = req["thinking"];
        const auto mode = text(t,"type","thinking");
        if (mode=="enabled") {
            keys(t,"thinking",{"type","budget_tokens","display"});
            read_display(t);
            out.thinking_budget = integer(t,"budget_tokens","thinking",1024);
            if (out.thinking_budget >= total) throw request_error("thinking.budget_tokens","must be below max_tokens");
            c["reasoning_effort"] = effort.value_or("medium");
        } else if (mode=="adaptive") {
            keys(t,"thinking",{"type","display"});
            read_display(t);
            if (effort) c["reasoning_effort"] = *effort;
        } else if (mode=="disabled") {
            keys(t,"thinking",{"type"});
            if (effort && *effort != "none")
                throw request_error("output_config.effort","conflicts with thinking.type disabled");
            c["reasoning_effort"] = "none";
        } else throw request_error("thinking.type","expected enabled, adaptive or disabled");
    } else if (effort) {
        c["reasoning_effort"] = *effort;
    }
    return out;
}
} // namespace flm::anthropic
