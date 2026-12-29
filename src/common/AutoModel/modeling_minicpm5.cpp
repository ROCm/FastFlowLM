/// \file modeling_minicpm5.cpp
/// \brief MiniCPM5 class
/// \author FastFlowLM Team
/// \date 2026-12-03
/// \note Portions of this file consist of AI-generated content.
/// \note OpenBMB MiniCPM5: ChatML, `<think>` opened by the template when thinking is on, MiniCPM XML tool calls
///       (`<function name="f"><param name="k">v</param></function>`).

#include <algorithm>
#include <cstdlib>
#include "AutoModel/modeling_minicpm5.hpp"
#include "models/minicpm5_moe/flm/aie2p/minicpm5_moe_npu.hpp"
#include "utils/utils.hpp"
#include "metrices.hpp"

/// \brief may the engine take two chunks of 4096 tokens at a time? The same switches as in its setup_gpu(), which
///        also looks at the GPU. That needs Windows.
static bool wants_two_chunks() {
#ifdef _WIN32
    const char* heads_env = std::getenv("MINICPM5_MOE_GPU_HEADS");
    const char* dual_env = std::getenv("MINICPM5_MOE_DUAL_CHUNK");
    const std::string heads = heads_env ? heads_env : "", dual = dual_env ? dual_env : "";
    if (heads.empty() || heads == "0") return false;
    return dual.empty() ? heads == "auto" : dual == "1";
#else
    return false;
#endif
}

/************              MiniCPM5 family            **************/
MiniCPM5::MiniCPM5(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "MiniCPM5") {}

void MiniCPM5::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();
    this->enable_think = true;   // the upstream template thinks by default

    // the model card's general thinking-mode setting: temperature 1.0, top_p 0.95, min_p 0;
    // no top_k, so transformers' 50
    sampler_config config;
    config.top_k = 50;
    config.top_p = 0.95f;
    config.min_p = 0.0f;
    config.temperature = 1.0f;
    config.rep_penalty = 1.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    _prefix_attach(lm_engine, minicpm5_moe_npu_state_api(lm_engine));
}

std::string MiniCPM5::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    minja::chat_template_options opt;
    opt.polyfill_tool_responses = false;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    if (!tools.empty() && this->tools_enabled())
        inputs.tools = tools;
    return this->_render_chat_template(inputs, continue_final_message, opt);
}

bool MiniCPM5::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    if (!input.messages.empty()) { // already formatted messages, usually from the REST API
        templated_text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else if (!meta_info.text_completion) { // a plain text prompt, usually from the CLI
        nlohmann::ordered_json messages;
        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = _encode_prompt(meta_info, input, templated_text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    static const bool two_chunks = wants_two_chunks();
    if (two_chunks && meta_info.max_prefill_len > 0) meta_info.max_prefill_len = std::max(meta_info.max_prefill_len, 8192);

    // Prefix slots. The next turn renders this reply as "<|im_start|>assistant\n<think>" + "\n\n</think>\n\n" (reasoning
    // dropped, "\n\n" one token) or + "\n" + reasoning, so the "\n" ending a thinking generation prompt is held back and
    // fed by generate(). "...<think>\n\n</think>\n\n" (thinking off) is rendered as is: save it whole. A continued
    // message keeps all its tokens: they are the client's text. Boundary marker "<|im_start|>user".
    const size_t n = tokens.size();
    this->think_nl_held = !meta_info.preserve_prompt_tokens() && n >= 2 && tokens[n - 1] == kNewlineId &&
                          tokens[n - 2] == kThinkStartId;
    const size_t trim = this->think_nl_held ? 1 : 0;
    if (this->_prefix_slot_mode(meta_info, tokens.size(), trim)) {
        return this->_prefix_text_insert(meta_info, tokens, trim, "<|im_start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();
    tokens.resize(n - trim);

    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string MiniCPM5::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    if (this->think_nl_held) {
        this->think_nl_held = false;
        if (this->total_tokens + 1 >= this->decode_cap()) {
            header_print("WARNING", "Max length reached, stopping generation...");
            meta_info.stop_reason = MAX_LENGTH_REACHED;
            return "";
        }
        // the rest of the generation prompt: fed for the KV cache only, it never reaches the output
        this->_skip_insert_sample(meta_info);
        this->token_history.push_back(kNewlineId);
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(kNewlineId);
        this->profiler_list[DECODING_TIME].stop(1);
        this->total_tokens++;
        this->last_token = this->_sample(y, meta_info);
        meta_info.insert_sample_pending = true;
    }
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string MiniCPM5::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
