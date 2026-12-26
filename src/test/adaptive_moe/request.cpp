/// \file request.cpp
/// \brief Host-only Chat policy. No catalog files, model, devices or sockets.
#include "../../server/adaptive_chat.hpp"
#include "../phi4_core/test_support.hpp"

#include <filesystem>
#include <fstream>
#include <utility>

namespace {
using Json = nlohmann::ordered_json;
using flm::qwen4::adaptive::check_text_chat;
const std::string tag = "demo-adaptive-moe:local";
const Json message{{"role", "user"}, {"content", "Hello"}};
const Json chat{{"messages", Json::array({message})}};

struct Catalog {
    std::string rectify_model_tag(const std::string& name) const {
        return name == "demo-adaptive-moe" ? tag : name;
    }
};

void invalid(Json request, const char* param, int status = 400) {
    const auto before = request;
    const auto answer = check_text_chat(request, Catalog{}, tag);
    TEST_REQUIRE(answer && request == before);
    const auto& e = answer->at("error");
    TEST_REQUIRE(e.at("type") == "invalid_request_error" && e.at("code") == status);
    TEST_REQUIRE(e.at("param") == param);
}

void selection() {
    for (const auto& model : Json::array({nullptr, "model-faker", "demo-adaptive-moe", tag})) {
        auto request = chat;
        request["model"] = model;
        for (const auto& backend : Json::array({"flm", "oga-hipep", "builtin", true, "adaptive-moe "})) {
            request["backend"] = backend;
            invalid(request, "backend");
        }
        for (const auto& backend : Json::array({nullptr, "", "adaptive-moe"})) {
            auto good = request;
            good["backend"] = backend;
            TEST_REQUIRE(!check_text_chat(good, Catalog{}, tag) && good.at("model") == tag);
            // Re-check after waiting; the preflighted spelling is not authority.
            invalid(Json{{"model", good["model"]}, {"backend", "flm"}, {"messages", chat["messages"]}}, "backend");
            TEST_REQUIRE(check_text_chat(good, Catalog{}, "other:local").value().at("error").at("code") == 404);
        }
    }
    auto missing = chat;
    missing["backend"] = "core";
    invalid(missing, "backend");
    for (const auto& model : Json::array({"auto", "", "other:local", "demo-adaptive-moe:other"})) {
        auto request = chat;
        request["model"] = model;
        invalid(request, "model", 404);
    }
}

void capabilities() {
    const std::vector<std::pair<const char*, Json>> bad{
        {"batch_messages", Json::array()}, {"tools", Json::array({Json::object()})},
        {"tool_choice", "required"}, {"tool_choice", {{"type", "function"}}},
        {"response_format", {{"type", "json_object"}}}, {"functions", Json::array({Json::object()})},
        {"continue_final_message", true}, {"add_generation_prompt", false}, {"ignore_eos", true}, {"min_tokens", 1},
        {"n", 2}, {"think", true}, {"enable_thinking", true}, {"reasoning_effort", "low"},
        {"thinking", {{"budget_tokens", 8}}}, {"thinking", {{"type", "enabled"}}}, {"logprobs", true},
        {"stop", "x"}, {"stop", Json::array({"x"})}, {"stop_token_ids", Json::array({198})}, {"logit_bias", {{"1", 5}}}, {"modalities", Json::array({"audio"})},
        {"grammar", "root"}, {"json_schema", {{"type", "object"}}}, {"guided_choice", Json::array({"a"})},
        {"structured_outputs", {{"regex", "a"}}}, {"stream_options", {{"include_usage", 1}}}, {"stream_options", 1}
    };
    for (const auto& [key, value] : bad) {
        auto request = chat;
        request["stream"] = true;
        request[key] = value;
        invalid(request, key);
    }
    for (const auto& item : Json::array({
        Json{{"role", "tool"}, {"content", "Hello"}},
        Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", Json::array({Json::object()})}},
        Json{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", Json::array()}},
        Json{{"role", "assistant"}, {"content", "x"}, {"function_call", {{"name", "f"}}}},
        Json{{"role", "assistant"}, {"content", "x"}, {"prefix", true}},
        Json{{"role", "user"}, {"content", "x"}, {"images", Json::array({"x"})}},
        Json{{"role", "critic"}, {"content", "x"}},
        Json{{"role", "user"}, {"content", Json::array({{{"type", "image_url"}, {"text", "x"}}})}},
        Json{{"role", "user"}, {"content", Json::array({{{"type", "text"}, {"text", "x"}, {"image_url", "x"}}})}}
    })) invalid({{"messages", Json::array({item, message})}}, "messages");
    // A name nobody knows is ignored below; one that turns thinking on is not.
    for (const auto* key : {"reasoning", "chat_template_kwargs"}) {
        for (const auto& nested : Json::array({true, Json::array(), Json{{"enabled", true}}, Json{{"effort", "high"}},
                Json{{"enable_thinking", true}}, Json{{"reasoning_effort", "high"}}, Json{{"max_tokens", 1}}})) {
            auto request = chat;
            request["reasoning_effort"] = "none";
            request[key] = nested;
            invalid(request, key);
        }
    }
}

void options() {
    auto request = chat;
    request.update(Json{{"stream", true}, {"stream_options", {{"include_usage", true}}},
                        {"temperature", 0}, {"seed", 0}, {"n", 1}, {"max_tokens", nullptr},
                        {"max_completion_tokens", nullptr}, {"think", false}, {"tools", Json::array()},
                        {"response_format", {{"type", "text"}}}, {"reasoning", {{"enabled", false}}},
                        {"chat_template_kwargs", {{"enable_thinking", false}, {"reasoning_effort", "off"}}},
                        {"request_id", "demo"}, {"input_audio", nullptr}, {"reasoning_effort", "none"}});
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag) && request.at("model") == tag);
    TEST_REQUIRE(!flm::openai::output_budget(request));
    request["max_completion_tokens"] = 2;
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag) && flm::openai::output_budget(request) == 2);
    request["max_tokens"] = 1;
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag) && flm::openai::output_budget(request) == 1);
    for (auto key : {"max_tokens", "max_completion_tokens"}) {
        for (const auto& cap : Json::array({false, 0, -1, 1.0, "1", 4294967297ULL})) {
            auto malformed = request;
            malformed[key] = cap;
            invalid(malformed, key);
        }
    }
}

// What other servers ignore, this one ignores too, and says so once. Nothing
// it does not obey may reach later code.
void ignored() {
    auto request = chat;
    request["messages"] = Json::array({
        Json{{"role", "system"}, {"content", Json::array({{{"type", "text"}, {"text", "Be brief."},
                                                         {"cache_control", {{"type", "ephemeral"}}}}})}},
        Json{{"role", "user"}, {"content", "Hi"}, {"name", "Ann"}},
        Json{{"role", "assistant"}, {"content", "Hello"}, {"tool_calls", Json::array()}, {"refusal", nullptr},
             {"reasoning_content", "hidden"}},
        Json{{"role", "assistant"}, {"content", "Yes?"}, {"reasoning_content", "hidden"}},
        message});
    request.update(Json{{"user", "me"}, {"store", false}, {"metadata", {{"a", 1}}}, {"parallel_tool_calls", true},
                        {"tool_choice", "auto"}, {"stop", Json::array()}, {"logprobs", false}, {"typical_p", 0.5},
                        {"image-max-tokens", 32}, {"prompt", "x"}, {"modalities", Json::array({"text"})},
                        {"stream_options", {{"include_usage", true}, {"x", 1}}},
                        {"chat_template_kwargs", {{"enable_thinking", false}, {"custom", 1}}}});
    std::string names;
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag, &names));
    TEST_REQUIRE((request == Json{
        {"messages", Json::array({
            Json{{"role", "system"}, {"content", Json::array({{{"type", "text"}, {"text", "Be brief."}}})}},
            Json{{"role", "user"}, {"content", "Hi"}}, Json{{"role", "assistant"}, {"content", "Hello"}},
            Json{{"role", "assistant"}, {"content", "Yes?"}}, message})},
        {"user", "me"}, {"stream_options", {{"include_usage", true}}},
        {"think", false}, {"model", tag}}));
    for (const char* name : {"messages[].cache_control", "messages[].name", "messages[].reasoning_content", "store",
                             "typical_p", "chat_template_kwargs.custom"})
        TEST_REQUIRE(names.find(name) != std::string::npos);
    TEST_REQUIRE(names.find("reasoning_content") == names.rfind("reasoning_content"));
    TEST_REQUIRE(names.find("Ann") == std::string::npos && names.find("hidden") == std::string::npos);
    // Every spelling of "off" reaches later code as the one that it knows.
    for (const auto& off : {Json{{"think", false}}, Json{{"reasoning_effort", "off"}}, Json{{"reasoning_effort", "none"}},
                            Json{{"thinking", {{"type", "disabled"}}}}, Json{{"enable_thinking", false}},
                            Json{{"reasoning", {{"effort", "off"}}}}, Json{{"reasoning", {{"enabled", false}}}},
                            Json{{"chat_template_kwargs", {{"reasoning_effort", "off"}}}}}) {
        auto plain = chat;
        plain.update(off);
        TEST_REQUIRE(!check_text_chat(plain, Catalog{}, tag, &names) && names.empty());
        TEST_REQUIRE((plain == Json{{"messages", chat["messages"]}, {"think", false}, {"model", tag}}));
    }
    const auto once = request;
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag, &names) && request == once && names.empty());

    // A client chooses these names. They must not forge or flood a log line.
    request["bad\n[FLM] name"] = 1;
    for (int i = 0; i < 100; ++i) request["x" + std::to_string(i) + std::string(500, 'y')] = 1;
    TEST_REQUIRE(!check_text_chat(request, Catalog{}, tag, &names) && request == once);
    TEST_REQUIRE(names.size() < 500 && names.find('\n') == std::string::npos && names.starts_with("bad?[FLM]?name"));
}

// The router runs this check outside its handler try: every wrong shape must
// come back as a 400, never as an exception.
void hostile() {
    for (const auto& body : Json::array({nullptr, true, 7, "text", Json::array({message})})) {
        auto request = body;
        const auto answer = check_text_chat(request, Catalog{}, tag);
        TEST_REQUIRE(answer && answer->at("error").at("code") == 400 && request == body);
    }
    auto request = chat;
    for (const auto& model : Json::array({7, true, Json::array(), Json::object()})) {
        request["model"] = model;
        invalid(request, "model");
    }
    request.erase("model");
    for (const auto& messages : Json::array({
             "Hi", Json::object(), Json::array(), Json::array({1}), Json::array({"Hi"}),
             Json::array({Json::array({"role", "content"})}), Json::array({{{"role", 1}, {"content", "x"}}}),
             Json::array({{{"role", "user"}, {"content", Json::array({1})}}}),
             Json::array({{{"role", "user"}, {"content", Json::array({Json::array({"type", "text"})})}}})})) {
        request["messages"] = messages;
        invalid(request, "messages");
    }
    request.erase("messages");
    invalid(request, "messages");
}

// The server sources need the product engines and cannot be built here. These
// check the order of the guards in them, independent of line breaks.
std::string source(const char* file) {
    std::ifstream in(std::filesystem::path(__FILE__).parent_path() / "../../server" / file);
    TEST_REQUIRE(in.good());
    std::string text, word;
    while (in >> word) text += word + ' ';
    return text;
}

std::string between(const std::string& text, const std::string& from, const std::string& to) {
    const auto begin = text.find(from);
    if (begin == std::string::npos) throw std::runtime_error("source no longer has: " + from);
    const auto end = text.find(to, begin + from.size());
    if (end == std::string::npos) throw std::runtime_error("source no longer has: " + to);
    return text.substr(begin, end - begin);
}

void ordered(const std::string& text, const std::string& guard, const std::string& effect) {
    const auto g = text.find(guard), e = text.find(effect);
    if (g == std::string::npos) throw std::runtime_error("source no longer has guard: " + guard);
    if (e == std::string::npos) throw std::runtime_error("source no longer has: " + effect);
    if (e < g) throw std::runtime_error("'" + effect + "' runs before '" + guard + "'");
}

void wiring() {
    const auto routes = source("server_routes.cpp");
    // A failed dedicated load must not bind a port.
    ordered(routes, "if (local) rest_handler = std::make_shared<RestHandler>(", "std::make_unique<WebServer>(");
    const auto local = between(routes, "if (local) { server->set_single_local_chat();", "} else if (args.auto_model)");
    TEST_REQUIRE(local.find("rest_handler->prepare_local_chat(") != std::string::npos);
    TEST_REQUIRE(routes.find("if (!local) server->register_handler(\"GET\", \"/v1/flm/devices\"") != std::string::npos);
    TEST_REQUIRE(routes.find("if (!local) minicpm_v_q80_serve_defaults(") != std::string::npos);
    TEST_REQUIRE(routes.find("local ? 0 : RestHandler::minicpm_v_batch_slots()") != std::string::npos);
}

void handler_order() {
    const auto rest = source("rest_handler.cpp");
    const auto ctor = between(rest, "RestHandler::RestHandler(", "void RestHandler::load_both_models(");
    for (const char* aux : {"kv_spill_.open(", "ensure_embed_model_loaded(", "ensure_tts_model_loaded(",
                            "ensure_decision_model_loaded("})
        ordered(ctor, "chat_models[0] = std::move(record); return; }", aux);

    const auto load = between(rest, "RestHandler::ChatModel* RestHandler::ensure_model_loaded(", "evict_chat(");
    ordered(load, "if (supported_models.single_local())", "prepare_device(");
    ordered(load, "if (requested_backend == flm::backend::kAdaptiveMoeBackendId) return nullptr;",
            "resolve_model_load(");

    const auto openai = between(rest, "void RestHandler::handle_openai_chat_completion(",
                                "static bool resolve_chat_reasoning_effort(");
    ordered(openai, "prepare_local_chat(request", "preflight_openai_chat(request");
    ordered(openai, "send_response(AdaptiveMoeBackendError());", "run_chat_batch(");
    ordered(openai, "send_response(AdaptiveMoeBackendError());", "run_chat_turn(");

    // An ordinary server refuses the request field before it loads or changes anything.
    for (const auto& [from, to] : {std::pair{"void RestHandler::handle_generate(", "void RestHandler::handle_chat("},
                                   std::pair{"void RestHandler::handle_chat(", "void RestHandler::handle_models("},
                                   std::pair{"void RestHandler::handle_openai_completion(", "->insert("}}) {
        const auto handler = between(rest, from, to);
        ordered(handler, "ordinary_backend_error(", "ensure_model_loaded(");
    }
    // Engine refusals (context, options) happen at admission; settings follow it.
    TEST_REQUIRE(rest.find("if (!local) { configure();") != std::string::npos);
    TEST_REQUIRE(rest.find("local->insert_text(meta_info, uniformed_input, cancellation_token->stop_token(), configure)") !=
                 std::string::npos);
}
} // namespace

int main() {
    RunTest(hostile, "wrong JSON shapes are refused without throwing");
    RunTest(wiring, "server_routes: load before bind, preflight installed, no NPU sampler or batching");
    RunTest(handler_order, "rest_handler: no auxiliaries, no cold load, refusals before settings");
    RunTest(selection, "canonical, bare, omitted, null and model-faker cannot bypass backend checks");
    RunTest(capabilities, "text-only before normalization, no nested reasoning, tools, media or batch");
    RunTest(ignored, "unknown fields are dropped and named once; stored text fields are not");
    RunTest(options, "nullable off options, native cap precedence and numeric bounds");
}
