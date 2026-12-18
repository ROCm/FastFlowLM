/// \file text_prompt.cpp
/// \brief Pinned Qwen4 token fixtures. The live Minja + Tokenizer probe is separate.
#include "models/qwen4/adaptive/text_prompt.hpp"
#include "models/qwen4/chat_template.hpp"
#include "../phi4_core/test_support.hpp"

#include <limits>

namespace {
using flm::qwen4::adaptive::TextPrompt;
using Messages = nlohmann::ordered_json;
const auto user = Messages::array({{{"role", "user"}, {"content", "Hello"}}});
const std::vector<int> hello{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
                             248045, 846, 198, 9419, 248046, 198, 248045, 74455, 198, 248068, 248069};

void budget() {
    int encodes = 0;
    auto ids = hello;
    const auto prepare = [&](std::optional<int> cap) {
        return TextPrompt::prepare(user, cap, [&](const auto& messages) {
            TEST_REQUIRE(messages == user);
            ++encodes;
            return ids;
        });
    };
    const auto prompt = prepare(std::nullopt);
    TEST_REQUIRE(encodes == 1 && prompt.ids == hello && prompt.output_tokens == 2024);
    TEST_REQUIRE(prepare(2024).output_tokens == 2024);
    TEST_REQUIRE(prepare(2).output_tokens == 2);
    for (int cap : {-1, 0, 2025, std::numeric_limits<int>::max()})
        RequireThrows<std::invalid_argument>([&] { prepare(cap); });
    ids.insert(ids.begin() + 16, 2047 - hello.size(), 0);
    TEST_REQUIRE(prepare(std::nullopt).output_tokens == 1);
    TEST_REQUIRE(prepare(1).ids == ids);
    RequireThrows<std::invalid_argument>([&] { prepare(2); });
    for (int size : {2048, 2049}) {
        ids.insert(ids.begin() + 16, 0);
        TEST_REQUIRE(ids.size() == static_cast<size_t>(size));
        RequireThrows<std::invalid_argument>([&] { prepare(std::nullopt); });
        RequireThrows<std::invalid_argument>([&] { prepare(1); });
    }
    TEST_REQUIRE(prompt.ids == hello);
}

void framing() {
    auto ids = hello;
    const auto prepare = [&] { return TextPrompt::prepare(user, 1, [&](const auto&) { return ids; }); };
    for (int id = 248044; id <= 248077; ++id) {
        ids[16] = id; // Includes every added token and the first padded row.
        RequireThrows<std::invalid_argument>(prepare);
    }
    for (int i : {0, 9, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23}) {
        ids = hello;
        ids[i] = i == 14 || i == 16 ? -1 : 1;
        RequireThrows<std::invalid_argument>(prepare);
    }
    ids = hello;
    ids[16] = 248043;
    TEST_REQUIRE(prepare().ids == ids);
    ids.push_back(0);
    RequireThrows<std::invalid_argument>(prepare);
    for (size_t n = hello.size(); n-- > 0;) {
        ids.resize(n);
        RequireThrows<std::invalid_argument>(prepare);
    }
}

void text_only() {
    int encodes = 0;
    const auto encode = [&](const auto&) { ++encodes; return hello; };
    const auto refuse = [&](const Messages& messages) {
        RequireThrows<std::invalid_argument>([&] { TextPrompt::prepare(messages, 1, encode); });
    };
    refuse(Messages::array());
    refuse(user.front());
    for (const char* field : {"images", "tool_calls", "reasoning_content", "reasoning"}) {
        auto messages = user;
        messages[0][field] = "not text";
        refuse(messages);
    }
    auto messages = user;
    messages[0]["role"] = "tool";
    refuse(messages);
    messages = user;
    messages[0]["content"] = nullptr;
    refuse(messages);
    messages[0]["content"] = Messages::array({{{"type", "image_url"}, {"text", "Hello"}}});
    refuse(messages);
    TEST_REQUIRE(encodes == 0);
    messages[0]["content"][0]["type"] = "text";
    TEST_REQUIRE(TextPrompt::prepare(messages, 1, encode).ids == hello && encodes == 1);
}

void template_source() {
    const std::string sort = "{%- set order.pending = order.pending | sort(attribute='position') -%}";
    std::string source = "before" + sort + "after";
    flm::qwen4::prepare_chat_template(source);
    TEST_REQUIRE(source.starts_with("before") && source.ends_with("after"));
    TEST_REQUIRE(source.find(sort) == std::string::npos);
    RequireContains(source, "for position in range(order.call_ids | length)");
    RequireContains(source, "if item.position == position");
    const auto once = source;
    flm::qwen4::prepare_chat_template(source);
    TEST_REQUIRE(source == once);
    source = "{{ unrelated | sort(attribute='position') }}";
    flm::qwen4::prepare_chat_template(source);
    TEST_REQUIRE(source == "{{ unrelated | sort(attribute='position') }}");
}

void stops() {
    using flm::qwen4::adaptive::validate_text_stops;
    using Json = nlohmann::json;
    const Json tok{{"add_bos_token", false}, {"bos_token", nullptr}, {"pad_token", "<|endoftext|>"},
                   {"eos_token", "<|im_end|>"}, {"eos_token_id", Json::array({248046})}};
    const Json model{{"text_config", {{"eos_token_id", 248046}, {"vocab_size", 248320}}}};
    validate_text_stops(tok, model);
    for (const auto& bad : Json::array({nullptr, true, 248046.0, "248046", -1, 248044, 248077,
                                       Json::array(), Json::array({248046, 248044}),
                                       Json::array({248046, 248046}), Json::array({248046.0})})) {
        auto wrong = tok;
        wrong["eos_token_id"] = bad;
        RequireThrows<std::invalid_argument>([&] { validate_text_stops(wrong, model); });
        auto other = model;
        other["text_config"]["eos_token_id"] = bad;
        RequireThrows<std::invalid_argument>([&] { validate_text_stops(tok, other); });
    }
    auto wrong = tok;
    wrong["eos_token_id"] = Json::array({248046, 248044});
    auto other = model;
    other["text_config"]["eos_token_id"] = 248044;
    RequireThrows<std::invalid_argument>([&] { validate_text_stops(wrong, other); });
    for (const auto* key : {"eos_token", "pad_token", "bos_token", "add_bos_token", "eos_token_id"}) {
        wrong = tok;
        wrong.erase(key);
        RequireThrows<std::invalid_argument>([&] { validate_text_stops(wrong, model); });
    }
    wrong = tok;
    wrong["add_bos_token"] = true;
    RequireThrows<std::invalid_argument>([&] { validate_text_stops(wrong, model); });
    wrong = tok;
    wrong["add_eos_token"] = true;
    RequireThrows<std::invalid_argument>([&] { validate_text_stops(wrong, model); });
    other = model;
    other["eos_token_id"] = 248044;
    RequireThrows<std::invalid_argument>([&] { validate_text_stops(tok, other); });
    other = model;
    other["text_config"]["vocab_size"] = 248077;
    RequireThrows<std::invalid_argument>([&] { validate_text_stops(tok, other); });
}
} // namespace

int main() {
    RunTest(budget, "one encoding, one shared prompt and output budget including the first sample");
    RunTest(framing, "effort off, roles, control tokens, invalid rows and truncated frames");
    RunTest(text_only, "refuse non-text history before calling the renderer");
    RunTest(template_source, "apply the existing Qwen4 Minja compatibility rule exactly once");
    RunTest(stops, "no implicit BOS, EOS union, padding as a stop or storage vocabulary shrink");
}
