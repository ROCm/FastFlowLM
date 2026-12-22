// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_sweep_next_edit.cpp
/// \brief Sweep Next-Edit frontend (raw completion, greedy by default)
/// \author FastFlowLM Team

#include "AutoModel/modeling_sweep_next_edit.hpp"
#include "models/sweep_next_edit/flm/aie2p/sweep_next_edit_npu.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace {

/// prompt lookup: the k tokens that followed the most recent earlier match of the last n tokens of ctx (n = 4..2).
/// A guess cut short by the end of ctx goes on as a repeat of itself (the match is `period` tokens back).
struct sne_guess {
    std::vector<int> ids;
    int n = 0;
};

sne_guess sne_draft(const std::vector<int>& ctx, int k) {
    sne_guess g;
    const int len = static_cast<int>(ctx.size());
    for (int n = 4; n >= 2; n--) {
        if (len < n + 1) continue;
        const int* key = ctx.data() + len - n;
        for (int i = len - n - 1; i >= 0; i--) {
            if (!std::equal(key, key + n, ctx.data() + i)) continue;
            const int from = i + n;
            const int period = len - from;
            g.n = n;
            for (int j = 0; j < k; j++) {
                g.ids.push_back(j < period ? ctx[from + j] : g.ids[j - period]);
            }
            return g;
        }
    }
    return g;
}

/// The reply's speculation bookkeeping: per match class (0: the last 4 tokens matched, 1: only 3 or 2) the running
/// keep rate that decides whether a check pass pays, the shadow that scores a guess for free, and the summary counts.
struct sne_spec_state {
    static constexpr float ALPHA = 0.3f;
    static constexpr float MARGIN = 0.3f;
    float keep[2] = {-1.0f, -1.0f};
    int cls = 0;
    std::vector<int> shadow;
    size_t shadow_at = 0;
    float shadow_enough = 0.0f;
    int windows = 0, kept = 0, plain = 0, no_draft = 0, skipped = 0;
    double pass_ms = 0.0;

    void learn(int k) {
        float& e = this->keep[this->cls];
        e = e < 0.0f ? static_cast<float>(k) : e + ALPHA * (static_cast<float>(k) - e);
    }

    /// a plain step made `token`: score the shadow's guesses until the first miss, the last guess, or enough matches
    void shadow_step(int token) {
        if (this->shadow.empty()) return;
        const bool hit = token == this->shadow[this->shadow_at];
        if (hit) this->shadow_at++;
        const int k = static_cast<int>(this->shadow_at) + 1;
        if (!hit || this->shadow_at == this->shadow.size() || static_cast<float>(k) > this->shadow_enough) {
            this->learn(k);
            this->shadow.clear();
            this->shadow_at = 0;
        }
    }
};

}  // namespace

SweepNextEdit::SweepNextEdit(flm_rt::device* npu_device_inst) : AutoModel(npu_device_inst, "SweepNextEdit") {}

void SweepNextEdit::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    this->_shared_load_backend(model_path, model_info, default_context_length, enable_preemption, backend);
    this->_shared_setup_tokenizer(model_path);
    this->sampler.reset();

    sampler_config config;
    config.top_k = 1;
    config.top_p = 1.0f;
    config.min_p = 0.0f;
    config.temperature = 0.0f;
    config.rep_penalty = 1.0f;
    config.freq_penalty = 0.0f;
    this->set_sampler(config);
    for (size_t i = 0; i < PROFILER_TYPE_NUM; i++) {
        this->profiler_list[i].reset();
    }
    this->_prefix_attach(this->lm_engine, sweep_next_edit_npu_state_api(this->lm_engine));
}

std::string SweepNextEdit::apply_chat_template(nlohmann::ordered_json& messages, nlohmann::ordered_json tools, bool continue_final_message) {
    minja::chat_template_inputs inputs;
    inputs.messages = messages;
    inputs.extra_context = this->extra_context;
    return this->_render_chat_template(inputs, continue_final_message);
}

bool SweepNextEdit::insert(chat_meta_info_t& meta_info, lm_uniform_input_t& input, std::function<bool()> is_cancelled) {
    this->profiler_list[TKOEN_ENCODE_TIME].start();
    if (input.messages.empty() && input.prompt.empty()) {
        header_print("WARNING", "No messages or prompt provided");
        return false;
    }
    std::string text;
    if (!input.messages.empty()) {
        text = this->apply_chat_template(input.messages, input.tools, meta_info.continue_final_message);
    }
    else {
        text = input.prompt;
    }

    std::vector<int> tokens = this->tokenizer->encode(text);
    this->profiler_list[TKOEN_ENCODE_TIME].stop(tokens.size());

    if (this->_prefix_slot_mode(meta_info, tokens.size(), 0)) {
        return this->_prefix_text_insert(meta_info, tokens, 0, "<|file_sep|>current/", is_cancelled);
    }
    this->_prefix_legacy_path();
    return this->_shared_insert(meta_info, tokens, is_cancelled);
}

std::string SweepNextEdit::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    auto* engine = dynamic_cast<sweep_next_edit_npu*>(this->lm_engine);
    // FLM_DISABLE_SPECULATION=1: plain decoding with the check pass loaded, to compare on the same build
    const char* disabled = std::getenv("FLM_DISABLE_SPECULATION");
    const bool off = disabled != nullptr && disabled[0] != '\0' && std::strcmp(disabled, "0") != 0;
    // greedy only: the sampler's top_k == 1 path takes the argmax and draws nothing, so rows can be picked ahead
    const bool penalties = !this->sampler->penalties_paused && this->sampler->repeat_last_n != 0 &&
        (this->sampler->rep_penalty != 1.0f || this->sampler->freq_penalty != 0.0f || this->sampler->pre_penalty != 0.0f);
    const bool greedy = this->sampler->top_k == 1 && !penalties && !meta_info.constraint &&
                        meta_info.logprobs_top_n < 0 && !meta_info.reasoning_closed;
    if (engine && !off && greedy && engine->supports_speculation()) {
        return this->_speculative_generate(*engine, meta_info, length_limit, os, std::move(is_cancelled));
    }
    return this->_shared_generate(meta_info, length_limit, os, is_cancelled);
}

std::string SweepNextEdit::_speculative_generate(sweep_next_edit_npu& engine, chat_meta_info_t& meta_info, int length_limit,
                                                 std::ostream& os, std::function<bool()> is_cancelled) {
    const int rows_max = engine.speculation_rows();
    const int vocab = this->sampler->in_features;
    sne_spec_state st;
    std::string result = this->_shared_generate(meta_info, length_limit, os, std::move(is_cancelled), [&](int anchor, int budget) {
        // the anchor is the last sample (token_history's last token), not yet in the engine
        st.shadow_step(anchor);
        std::vector<int> out;
        if (budget < 2 || !st.shadow.empty() || this->_eos_masked(meta_info, rows_max) || !engine.speculation_fits()) {
            st.plain++;
            return out;
        }
        const sne_guess draft = sne_draft(this->token_history, rows_max - 1);
        if (draft.ids.empty()) {
            st.no_draft++;
            st.plain++;
            return out;
        }
        const int n_guess = std::min<int>(static_cast<int>(draft.ids.size()), budget - 1);
        st.cls = draft.n == 4 ? 0 : 1;
        const float pays = engine.speculation_break_even() + sne_spec_state::MARGIN;
        const float keep = st.keep[st.cls];
        if (keep < 0.0f || std::min(keep, static_cast<float>(n_guess + 1)) <= pays) {
            st.shadow.assign(draft.ids.begin(), draft.ids.begin() + n_guess);
            st.shadow_at = 0;
            st.shadow_enough = pays;
            st.skipped++;
            st.plain++;
            return out;
        }
        std::vector<int> ids(1, anchor);
        ids.insert(ids.end(), draft.ids.begin(), draft.ids.begin() + n_guess);
        const int L0 = this->lm_engine->get_current_context_length();
        const auto t0 = std::chrono::steady_clock::now();
        size_t stride = 0;
        const bf16* rows = engine.check_rows(ids, stride);
        if (stride < static_cast<size_t>(vocab)) {
            throw std::runtime_error("check pass rows are shorter than the vocabulary");
        }
        // as _sample_draft(): row i follows ids[i]; keep while the sampler picks the next guess, then its pick
        for (int i = 0; i <= n_guess; i++) {
            buffer<bf16> row(const_cast<bf16*>(rows) + static_cast<size_t>(i) * stride, static_cast<size_t>(vocab));
            this->profiler_list[SAMPLING_TIME].start();
            const int token = this->_sample(row, meta_info, i);
            this->profiler_list[SAMPLING_TIME].stop(1);
            out.push_back(token);
            if (this->is_eos(token) || i == n_guess || token != draft.ids[i]) break;
        }
        // the rows of the anchor and the kept guesses stay; the last pick is pending, as after forward()
        this->lm_engine->set_context_length(L0 + static_cast<int>(out.size()));
        st.pass_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st.windows++;
        st.kept += static_cast<int>(out.size());
        st.learn(static_cast<int>(out.size()));
        return out;
    });
    if (st.windows > 0) {
        std::ostringstream ss;
        ss << std::fixed;
        ss.precision(2);
        ss << "Speculative decoding: " << st.windows << " check passes kept " << st.kept << " tokens ("
           << static_cast<double>(st.kept) / st.windows << " per pass), " << st.plain << " plain steps ("
           << st.no_draft << " without a guess, " << st.skipped << " where a pass would not pay), "
           << st.pass_ms / st.windows << " ms per pass";
        header_print("FLM", ss.str());
    }
    return result;
}

std::string SweepNextEdit::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}
