/// \file modeling_gpt_oss.cpp
/// \brief modeling_gpt_oss class
/// \author FastFlowLM Team
/// \date 2025-10-01
/// \version 0.9.24
/// \note This is a source file for the gpt-oss class
#include "AutoModel/modeling_gpt_oss.hpp"
#include "models/gpt_oss/flm/aie2p/gpt_oss_npu.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>

namespace {
std::string trim_left(const std::string& text) {
    const auto first = std::find_if(text.begin(), text.end(), [](unsigned char c) { return !std::isspace(c); });
    return std::string(first, text.end());
}

std::string trim_right(const std::string& text) {
    const auto last = std::find_if(text.rbegin(), text.rend(), [](unsigned char c) { return !std::isspace(c); });
    return std::string(text.begin(), last.base());
}
} // namespace

GPT_OSS::GPT_OSS(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "gpt-oss") {}

void GPT_OSS::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->model_path = model_path;
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->tokenizer = std::make_unique<Tokenizer>(model_path);

    this->setup_tokenizer(model_path);
    this->sampler.reset();

    sampler_config config;
    config.top_k = 10;
    config.top_p = 0.95;
    config.min_p = 0.1;
    config.temperature = 0.6;
    config.rep_penalty = 1.05;
    config.freq_penalty = 0.0f;

    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    // The OGA engine has no NPU prefix-slot table. Not calling the export also keeps
    // the NPU engine DLL unloaded, so a host without the NPU driver can run OGA.
    const flm_state_api* state = this->backend_id() == flm::backend::kOgaHipepBackendId
                                     ? nullptr
                                     : gpt_oss_npu_state_api(lm_engine);
    _prefix_attach(lm_engine, state);
}

void GPT_OSS::setup_tokenizer(std::string model_path){
    auto tokenizer_config = this->_shared_setup_tokenizer(model_path);
}

std::string GPT_OSS::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    inputs.extra_context["enable_thinking"] = this->enable_think;
    inputs.extra_context["reasoning_effort"] = this->reasoning_effort;
    inputs.extra_context["model_identity"] = this->model_identity;
    inputs.extra_context["role"] = this->role;
    //inputs.tools = tools;

    return this->_render_chat_template(inputs, continue_final_message);
}

bool GPT_OSS::_continue_verbatim(std::vector<int>& tokens, std::optional<int> requested_max_new_tokens) {
    const std::vector<int>& ran = this->token_history;
    const std::vector<int>& held = this->checkpoint_his;
    const size_t cp = held.size();
    // an engine that ran the reply's <|return|> holds it where the prompt has <|end|>
    if (cp == 0 || ran.size() <= cp || tokens.size() <= cp || this->is_eos(ran.back()) ||
        static_cast<size_t>(this->lm_engine->get_current_context_length()) != ran.size() ||
        !std::equal(held.begin(), held.end(), ran.begin()) || !std::equal(held.begin(), held.end(), tokens.begin())) {
        return false;
    }
    const std::vector<int> channel = this->tokenizer->encode("<|channel|>");
    const std::vector<int> message = this->tokenizer->encode("<|message|>");
    const std::vector<int> end = this->tokenizer->encode("<|end|>");
    if (channel.size() != 1 || message.size() != 1 || end.size() != 1) {
        return false;
    }
    // the prompt's copy of the last reply ends at the first <|end|> after the checkpoint
    const auto reply_end = std::find(tokens.begin() + cp, tokens.end(), end[0]);
    if (reply_end == tokens.end()) {
        return false;
    }
    const auto channel_name = [&](std::vector<int>::const_iterator open, std::vector<int>::const_iterator body) {
        const std::string header = this->tokenizer->decode(std::vector<int>(open, body));
        return header.substr(0, header.find_first_of(" \t\r\n<"));
    };
    // The template leaves the analysis of earlier replies out, so a reply with analysis runs as rendered.
    for (auto open = std::find(ran.begin() + cp, ran.end(), channel[0]); open != ran.end();
         open = std::find(open + 1, ran.end(), channel[0])) {
        const auto body = std::find(open + 1, ran.end(), message[0]);
        if (body == ran.end()) break;
        const auto stop = std::find(body + 1, ran.end(), end[0]);
        if (channel_name(open + 1, body) == "analysis" &&
            !trim_right(trim_left(this->tokenizer->decode(std::vector<int>(body + 1, stop)))).empty()) {
            return false;
        }
    }
    // The text of the last message in [begin, stop), when that message is on the final channel.
    const auto final_text = [&](std::vector<int>::const_iterator begin, std::vector<int>::const_iterator stop) -> std::optional<std::string> {
        const auto open = std::find(std::make_reverse_iterator(stop), std::make_reverse_iterator(begin), channel[0]);
        if (open == std::make_reverse_iterator(begin)) return std::nullopt;
        const auto body = std::find(open.base(), stop, message[0]);
        if (body == stop) return std::nullopt;
        if (channel_name(open.base(), body) != "final") return std::nullopt;
        return this->tokenizer->decode(std::vector<int>(body + 1, stop));
    };
    const std::optional<std::string> generated_text = final_text(ran.begin() + cp, ran.end());
    const std::optional<std::string> sent_text = final_text(tokens.begin() + cp, reply_end);
    if (!generated_text || !sent_text) {
        return false;
    }
    const std::string generated = trim_left(*generated_text);
    const std::string sent = trim_right(trim_left(*sent_text));
    std::vector<int> continued(ran);
    if (trim_right(generated) != sent) {
        // A reply cut at the length limit lacks its last sampled token, which the client did get.
        if (generated.empty() || sent.size() <= generated.size() || sent.compare(0, generated.size(), generated) != 0) {
            return false;
        }
        const std::vector<int> rest = this->tokenizer->encode(sent.substr(generated.size()));
        continued.insert(continued.end(), rest.begin(), rest.end());
    }
    continued.insert(continued.end(), reply_end, tokens.end());
    // the history keeps an empty analysis the rendered prompt leaves out, so it can be the longer one
    try {
        this->_shared_validate_capacity(continued.size(), requested_max_new_tokens);
    } catch (const ModelRequestError&) {
        return false;
    }
    header_print("FLM", "Continuing the " << ran.size() << " tokens the engine ran, last reply included");
    tokens = std::move(continued);
    return true;
}

bool GPT_OSS::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled)
{
    // preprocess
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    std::string templated_text;
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    // On OGA a request with images is refused, not answered without them. A
    // ModelRequestError: the handlers turn only that into an HTTP 400.
    if (this->backend_id() == flm::backend::kOgaHipepBackendId) {
        bool images = !input.images.empty();
        for (const auto& message : input.messages) {
            images = images || (message.contains("images") && !message["images"].empty());
        }
        if (images) {
            throw ModelRequestError(400, false,
                "the loaded backend '" + this->backend_id() + "' does not accept image input",
                "invalid_request_error");
        }
    }
    if (!input.messages.empty()) { // already a formated messages, usually from REST API
        templated_text = this->apply_chat_template(input.messages);
        //templated_text = this->apply_chat_template(input.messages, input.tools);
    }
    else if (!meta_info.text_completion) { // a pure text, usually from the cli
        nlohmann::ordered_json messages;

        messages.push_back({ {"role", "user"}, {"content", input.prompt} });
        templated_text = this->apply_chat_template(messages);
    }

    std::vector<int> tokens = _encode_prompt(meta_info, input, templated_text);

    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());
    
    // hardware
    int restore_idx = -1;

    // Prefix slots. The generation prompt ("<|start|>assistant") is how the next turn renders this reply's header: save the whole prompt.
    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|start|>user", is_cancelled);
    }
    this->_prefix_legacy_path();

    // An engine that would replay the whole history after a restore continues
    // the history it ran instead, when the prompt is that history going on.
    const bool continued = meta_info.restore_allowed && this->backend_ &&
                           !this->backend_->keeps_state_on_restore() &&
                           this->_continue_verbatim(tokens, input.requested_max_new_tokens);
    if (meta_info.restore_allowed && !checkpoint_his.empty() && !continued) {
        restore_idx = this->lm_engine->restore();
        this->total_tokens = restore_idx;
        this->token_history = checkpoint_his; // restore the token history to be consistent with the restored KV cache, which is crucial for correct functioning of _shared_insert's prefix-matching logic
    }
    bool success = this->_shared_insert(meta_info, tokens, is_cancelled, nullptr);

    checkpoint_his = token_history;
    int checkpoint_idx = this->lm_engine->checkpoint();

    return success;
}

std::string GPT_OSS::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    os << "<|start|>" << std::flush;
    os << "assistant" << std::flush;
    std::vector<int> sampled_tokens;
    std::string result;
    if (length_limit > 0){
        sampled_tokens.reserve(length_limit);
    }
    else{
        sampled_tokens.reserve(4096);
    }
    assert(this->last_token != -1);

    stop_reason_t reason = EOT_DETECTED;
    int last_sampled_token = this->last_token;

 
    token_history.push_back(last_token);
    // the sample insert() took is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1){
        std::string token_str = this->tokenizer->run_time_decoder(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;

    }
    if (this->is_eos(last_sampled_token)){
        // Sampled from the prefill, so no engine has run it.
        token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }
    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();
    if (this->total_tokens >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    }
    else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
        reason = MAX_LENGTH_REACHED;
    }
    else while (true){
        // Running out of window is a truncation: test it here so it is recorded.
        if (this->total_tokens >= this->MAX_L){
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }
        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);
        this->total_tokens++;
        last_sampled_token = sampled_token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(sampled_token)){ // filter out special tokens
            std::string token_str = this->tokenizer->run_time_decoder(sampled_token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        token_history.push_back(sampled_token);
        if (this->is_eos(sampled_token)){
            meta_info.generated_tokens++;
            // Its row is past the end of the engine's KV window once the context is
            // full: forwarding it there corrupts the engine for every later request,
            // so the next prompt has to carry it instead, as it does for a backend
            // that opts out of the forward.
            if (this->total_tokens < this->MAX_L && (!this->backend_ || this->backend_->forwards_past_eos())) {
                this->lm_engine->forward(last_sampled_token);
            } else {
                this->token_history.pop_back();
            }
            break;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)){
            reason = MAX_LENGTH_REACHED;
            break;
        }
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    if (reason != EOT_DETECTED) {
        // Cut short after sampling its last token: no engine has run that one,
        // so the next prompt has to carry it.
        token_history.pop_back();
    }
    if (this->total_tokens >= this->MAX_L){
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    std::cout << std::endl;
    this->print_raw_output(result);

    os << "<|end|>" << std::flush;
    return "<|start|>assistant" + result + "<|end|>";
}

std::string GPT_OSS::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    os << "<|start|>" << std::flush;
    os << "assistant" << std::flush;
    std::string result = this->_shared_generate(meta_info, length_limit, os);
    os << "<|end|>" << std::flush;
    return "<|start|>assistant" + result + "<|end|>";
}
