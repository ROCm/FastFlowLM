/// \file request.cpp
/// \brief Host-only Chat policy. No catalog files, model, devices or sockets.
#include "../../server/adaptive_chat.hpp"
#include "../phi4_core/test_support.hpp"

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
    const Json bad{
        {"batch_messages", Json::array()}, {"tools", Json::array({Json::object()})}, {"tool_choice", "required"},
        {"parallel_tool_calls", true}, {"response_format", {{"type", "json_object"}}}, {"functions", Json::array()},
        {"continue_final_message", true}, {"ignore_eos", true}, {"min_tokens", 1}, {"n", 2}, {"think", true},
        {"reasoning_effort", "low"}, {"thinking", {{"budget_tokens", 8}}}, {"logprobs", true},
        {"image-max-tokens", 32}, {"modalities", Json::array({"audio"})}, {"prompt", "not Chat"},
        {"stream_options", {{"include_usage", 1}}}, {"backend_provider", "builtin"}, {"other", false}
    };
    for (const auto& [key, value] : bad.items()) {
        auto request = chat;
        request["stream"] = true;
        request[key] = value;
        invalid(request, key.c_str());
    }
    for (const auto& item : Json::array({
        Json{{"role", "tool"}, {"content", "Hello"}},
        Json{{"role", "assistant"}, {"content", ""}, {"tool_calls", Json::array()}},
        Json{{"role", "user"}, {"content", Json::array({{{"type", "image_url"}, {"text", "x"}}})}},
        Json{{"role", "assistant"}, {"content", "x"}, {"reasoning_content", "x"}}
    })) invalid({{"messages", Json::array({item, message})}}, "messages");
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
} // namespace

int main() {
    RunTest(selection, "canonical, bare, omitted, null and model-faker cannot bypass backend checks");
    RunTest(capabilities, "text-only before normalization, no nested reasoning, tools, media or batch");
    RunTest(options, "nullable off options, native cap precedence and numeric bounds");
}
