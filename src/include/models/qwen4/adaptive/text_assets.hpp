/// \file text_assets.hpp
/// \brief Load the adaptive text frontend without reopening any package paths.
#pragma once

#include "minja/chat-template.hpp"
#include "models/qwen4/adaptive/package_files.hpp"
#include "models/qwen4/adaptive/text_prompt.hpp"
#include "models/qwen4/chat_template.hpp"
#include "tokenizer/tokenizer.hpp"

namespace flm::qwen4::adaptive {

/// The two owners can be moved directly into AutoModel. Never call the
/// ordinary path-based tokenizer setup on an adaptive package.
struct TextAssets {
    std::unique_ptr<Tokenizer> tokenizer;
    std::unique_ptr<minja::chat_template> chat;

    explicit TextAssets(const PackageFiles& files) {
        validate_text_stops(nlohmann::json::parse(files.text("tokenizer_config.json")),
                            nlohmann::json::parse(files.text("config.json")));
        tokenizer = std::make_unique<Tokenizer>(Tokenizer::FromJson{}, files.text("tokenizer.json"));
        if (tokenizer->vocab_size() != kTextRows || tokenizer->token_to_id("<|endoftext|>") != 248044 ||
            tokenizer->token_to_id("<|im_start|>") != 248045 || tokenizer->token_to_id("<|im_end|>") != 248046 ||
            tokenizer->token_to_id("<think>") != 248068 || tokenizer->token_to_id("</think>") != 248069)
            throw std::invalid_argument("incompatible Qwen4 tokenizer IDs");
        auto source = files.text("chat_template.jinja");
        prepare_chat_template(source);
        chat = std::make_unique<minja::chat_template>(source, "", "<|im_end|>");
    }

    static std::string render(const minja::chat_template& tmpl, const nlohmann::ordered_json& messages) {
        minja::chat_template_inputs inputs;
        inputs.messages = messages;
        inputs.add_generation_prompt = true;
        inputs.extra_context = {{"reasoning_effort", "off"}};
        minja::chat_template_options options;
        options.polyfill_tool_responses = false;
        return tmpl.apply(inputs, options);
    }

    TextPrompt prepare(const nlohmann::ordered_json& messages, std::optional<int> cap) const {
        return TextPrompt::prepare(messages, cap, [&](const auto& checked) {
            return tokenizer->encode(render(*chat, checked));
        });
    }
};

} // namespace flm::qwen4::adaptive
