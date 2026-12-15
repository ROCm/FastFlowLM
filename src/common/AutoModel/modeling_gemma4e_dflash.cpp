/// \file modeling_gemma4e_dflash.cpp
/// \brief Gemma4e_DFlash: DFlash speculative decoding for nemotron3.5-bolt-dflash:e4b
///
/// One cycle (dflash-bolt.md section 1.1): the engine drafts up to 7 tokens after the last sampled token, the target
/// verifies [last, drafts...] in one go and hands back one logits row per position. The wrapper then samples row i
/// with the user's sampler and accepts while the sample equals the draft (D11): every emitted token is a sample of the
/// target conditional on the accepted prefix, so sampling stays distribution-exact and only the tokens that are really
/// emitted touch the sampler's RNG and penalty history.
#include "AutoModel/modeling_gemma4e.hpp"
#include "AutoModel/automodel.hpp"
#include "models/gemma4e_dflash/flm/aie2p/gemma4e_dflash.hpp"
#include "models/gemma4e_dflash_flash/flm/aie2p/gemma4e_dflash_flash.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace {
/// FLM_DFLASH=0 turns speculation off (the tag then behaves like the plain model)
bool dflash_env_enabled() {
    const char* v = std::getenv("FLM_DFLASH");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

bool is_mtp_assistant_package(const std::string& draft_dir) {
    std::error_code ec;
    return std::filesystem::is_regular_file(std::filesystem::path(draft_dir) / "mtp_weight.q4nx", ec);
}
}

gemma4e_engine_config_t Gemma4e_DFlash::engine_config() const {
    return read_gemma4e_engine_config<gemma4e_dflash>(this->lm_engine);
}

const flm_state_api* Gemma4e_DFlash::engine_state_api() const {
    return gemma4e_dflash_state_api(this->lm_engine);
}

void Gemma4e_DFlash::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    Gemma4e::load_model(model_path, model_info, default_context_length, enable_preemption, backend);
    auto* engine = dynamic_cast<gemma4e_dflash*>(this->lm_engine);
    if (engine == nullptr) {
        header_print("WARNING", "Gemma4e_DFlash: the engine is not gemma4e_dflash, speculation is off");
        return;
    }
    engine->set_stop_tokens(this->eos_token_ids);
    if (this->draft_model_path.empty()) {
        header_print("WARNING", "Gemma4e_DFlash: no draft package, decoding without speculation");
        return;
    }
    if (!dflash_env_enabled()) {
        header_print("FLM", "Speculative decoding disabled by FLM_DFLASH=0");
        return;
    }
    const bool is_mtp = is_mtp_assistant_package(this->draft_model_path);
    const bool ok = is_mtp ? engine->load_mtp_assistant(this->draft_model_path)
                           : engine->load_draft(this->draft_model_path);
    if (ok) {
        header_print("FLM", (is_mtp ? "MTP assistant loaded from " : "DFlash draft loaded from ") << this->draft_model_path);
    } else {
        header_print("WARNING", "Gemma4e_DFlash: the draft package could not be loaded, decoding without speculation");
    }
}

template <class Engine>
std::string Gemma4e::_speculative_loop(Engine* engine, chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled, bool single_turn) {
    std::string result;
    assert(this->last_token != -1);

    stop_reason_t reason = EOT_DETECTED;

    // Every verify row is sampled under the current constraint; only sampled tokens advance it.
    // draft_ready() is asked per cycle below: the engine's adaptive guard (it turns speculation off while it cannot win and re-probes
    // later) and the headroom check change from cycle to cycle, so only the static conditions are fixed for the whole turn.
    const bool spec_enabled = engine != nullptr && dflash_env_enabled() && engine->supports_speculation();
    // A seeded request must give the same text every time: the engine's guard then decides from the tokens, not from timings.
    if (engine != nullptr) engine->set_deterministic_guard(this->seeded_request());
    const int SPEC_MAX_DRAFT = 7;
    const int vocab = engine != nullptr ? engine->vocab_size() : 0;
    if (spec_enabled) {
        header_print("FLM", (is_mtp_assistant_package(this->draft_model_path)
                                 ? "Speculative decoding enabled (MTP assistant)."
                                 : "Speculative decoding enabled (DFlash draft)."));
    }

    int last_sampled_token = this->last_token;
    this->token_history.push_back(this->last_token);
    // the sample insert() took is the reply's first token, and counts toward the limit
    meta_info.generated_tokens++;
    if (this->is_normal_token(last_sampled_token) && last_sampled_token != -1) {
        std::string token_str = this->tokenizer->run_time_decoder(last_sampled_token);
        result += token_str;
        os << token_str << std::flush;
    }
    if (this->is_eos(last_sampled_token)) {
        // Sampled from the prefill, so no engine has run it.
        this->token_history.pop_back();
        meta_info.stop_reason = reason;
        return result;
    }
    this->profiler_list[DECODING_TIME].reset();
    this->profiler_list[TKOEN_DECODE_TIME].reset();

    // Commit one token: stream it, record it, test the stop rules. Shared by the plain and the speculative branch.
    auto consume = [&](int token) -> bool {
        this->total_tokens++;
        last_sampled_token = token;

        this->profiler_list[TKOEN_DECODE_TIME].start();
        if (this->is_normal_token(token)) { // filter out special tokens
            std::string token_str = this->tokenizer->run_time_decoder(token);
            os << token_str << std::flush;
            result += token_str;
        }
        this->profiler_list[TKOEN_DECODE_TIME].stop(1);
        this->token_history.push_back(token);
        if (this->is_eos(token)) {
            meta_info.generated_tokens++;
            // The engine never ran the stop token: supply its KV row (it is the last token of a cycle, see below).
            // Single-turn: the KV is discarded by the next request's restore to the pin, so skip it.
            // Its row is past the end of the engine's KV window once the context is full:
            // forwarding it there corrupts the engine, so the next prompt carries it instead.
            if (single_turn || this->total_tokens >= this->MAX_L) {
                this->token_history.pop_back();    // as Gemma4e_Flash::generate: the engine never ran the stop token
            } else {
                this->lm_engine->forward(token);
            }
            return false;
        }
        meta_info.generated_tokens++;
        if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
            reason = MAX_LENGTH_REACHED;
            return false;
        }
        return true;
    };

    if (this->total_tokens >= this->MAX_L) {
        header_print("WARNING", "Max length reached, stopping generation...");
        reason = MAX_LENGTH_REACHED;
    } else if ((length_limit > 0) && (meta_info.generated_tokens >= length_limit)) {
        reason = MAX_LENGTH_REACHED;
    } else while (true) {
        if (this->total_tokens >= this->MAX_L) {
            reason = MAX_LENGTH_REACHED;
            break;
        }
        if (is_cancelled()) {
            reason = CANCEL_DETECTED;
            break;
        }

        // A cycle emits up to n_drafts + 1 tokens, all but the last already in the caches: cap it at the tokens left so
        // the limit lands on the last one. With one token left, decode it plainly. The same goes for the context: the engine
        // checks its own window, which can be larger than MAX_L (rounded up to a power of two), so cap the cycle at MAX_L here.
        const int tokens_left = std::min<int>((length_limit > 0) ? length_limit - meta_info.generated_tokens : SPEC_MAX_DRAFT + 1,
                                              static_cast<int>(this->MAX_L - this->total_tokens));
        if (spec_enabled && tokens_left > 1 && engine->draft_ready()) {
            int drafts[SPEC_MAX_DRAFT];
            this->profiler_list[DECODING_TIME].start();
            int n_drafts = engine->dflash_draft(last_sampled_token, drafts);
            if (n_drafts > tokens_left - 1) n_drafts = tokens_left - 1;
            const bf16* rows = n_drafts > 0 ? engine->dflash_verify(last_sampled_token, drafts, n_drafts) : nullptr;
            this->profiler_list[DECODING_TIME].stop(0);   // time only; tokens are counted below

            if (rows != nullptr) {
                // sample-and-compare: s_i from row i; accept while s_i == drafts[i]; the first mismatch (or row n) is the bonus
                const size_t logprobs_before = meta_info.logprobs.size();
                this->profiler_list[SAMPLING_TIME].start();
                std::vector<int> emitted = this->_sample_draft(rows, vocab, drafts, n_drafts, meta_info);
                this->profiler_list[SAMPLING_TIME].stop((int)emitted.size());

                // Streaming associates newly appended logprobs with each flush, so publish them one token at a time.
                std::vector<chat_token_logprob> batch_logprobs;
                if (meta_info.logprobs_top_n >= 0) {
                    for (size_t i = logprobs_before; i < meta_info.logprobs.size(); ++i) {
                        batch_logprobs.push_back(std::move(meta_info.logprobs[i]));
                    }
                    meta_info.logprobs.resize(logprobs_before);
                }

                // rows kept in the caches: [last, accepted drafts...]; the last emitted token has no KV row (as after forward())
                const int n_keep = (int)emitted.size();
                this->profiler_list[DECODING_TIME].start();
                engine->dflash_commit(n_keep);
                this->profiler_list[DECODING_TIME].stop(n_keep);
                if (const uint64_t prime_us = engine->last_speculation_prime_us()) {
                    this->profiler_list[DECODING_TIME].add_time(-(int64_t)prime_us);
                    this->profiler_list[PREFILL_TIME].add_time((int64_t)prime_us);
                }

                bool go_on = true;
                size_t logprob_idx = 0;
                for (int tok : emitted) {
                    if (meta_info.logprobs_top_n >= 0 && this->is_normal_token(tok)) {
                        meta_info.logprobs.push_back(std::move(batch_logprobs[logprob_idx++]));
                    }
                    if (!(go_on = consume(tok))) break;
                }
                if (!go_on) break;
                continue;
            }
            // declined (no room, draft not primed, ...): fall through to the plain step, state untouched
        }

        this->profiler_list[DECODING_TIME].start();
        buffer<bf16> y = this->lm_engine->forward(last_sampled_token);
        this->profiler_list[DECODING_TIME].stop(1);

        this->profiler_list[SAMPLING_TIME].start();
        int sampled_token = this->_sample(y, meta_info);
        this->profiler_list[SAMPLING_TIME].stop(1);

        if (!consume(sampled_token)) break;
    }
    meta_info.decoding_duration = (uint64_t)(time_utils::cast_to_us(this->profiler_list[DECODING_TIME].get_total_time()).first) * 1e3;
    meta_info.stop_reason = reason;
    // a turn ending on eos at the cap fills the window too, but nothing was stopped
    if (reason == MAX_LENGTH_REACHED && this->total_tokens >= this->MAX_L) {
        header_print("WARNING", "Max length reached, stopping generation...");
    }
    std::cout << std::endl;
    this->print_raw_output(result);
    if (spec_enabled && engine->speculation_cycles() > 0) {
        header_print("FLM", engine->speculation_stats());
    }

    if (reason != EOT_DETECTED) {
        // Cut short after its last token was sampled: no engine has run that one, so the next prompt has to carry it.
        this->token_history.pop_back();
    }
    // Single-turn: the only checkpoint is the pinned system prefix, which _pin_system_prefix() owns.
    if (!single_turn && !this->thinking_enabled()) {
        // the history the checkpoint holds: an eos ending the turn was run, a cut-off token was not
        this->lm_engine->checkpoint();
        this->_checkpoint_history();
    }
    return result;
}

std::string Gemma4e_DFlash::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_speculative_loop(dynamic_cast<gemma4e_dflash*>(this->lm_engine), meta_info, length_limit, os, is_cancelled, false);
}

std::string Gemma4e_DFlash::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    if (this->thinking_enabled()) {
        os << "<think>\n" << std::flush;
    }
    int checkpoint_idx = this->lm_engine->checkpoint();
    int restore_idx = this->lm_engine->restore();
    header_print_r("FLM", "Checkpoint before generation: " << checkpoint_idx << ", restore point: " << restore_idx << ", user context length: " << this->token_history.size());
    return this->_speculative_loop(dynamic_cast<gemma4e_dflash*>(this->lm_engine), meta_info, length_limit, os, [] { return false; }, false);
}

void Gemma4e_DFlash::clear_context() {
    Gemma4e::clear_context();
    if (auto* engine = dynamic_cast<gemma4e_dflash*>(this->lm_engine)) {
        engine->reset_speculation_stats();
    }
}

std::string Gemma4e_DFlash::show_profile() {
    std::string profile = Gemma4e::show_profile();
    if (auto* engine = dynamic_cast<gemma4e_dflash*>(this->lm_engine)) {
        if (engine->speculation_cycles() > 0) {
            profile += engine->speculation_timing();
        }
    }
    return profile;
}

/************              Gemma4e_DFlash_Flash            **************/
gemma4e_engine_config_t Gemma4e_DFlash_Flash::engine_config() const {
    return read_gemma4e_engine_config<gemma4e_dflash_flash>(this->lm_engine);
}

const flm_state_api* Gemma4e_DFlash_Flash::engine_state_api() const {
    return nullptr;
}

void Gemma4e_DFlash_Flash::load_model(std::string model_path, json model_info, int default_context_length, bool enable_preemption, const std::string& backend) {
    Gemma4e::load_model(model_path, model_info, default_context_length, enable_preemption, backend);
    auto* engine = dynamic_cast<gemma4e_dflash_flash*>(this->lm_engine);
    if (engine == nullptr) {
        header_print("WARNING", "Gemma4e_DFlash_Flash: the engine is not gemma4e_dflash_flash, speculation is off");
        return;
    }
    engine->set_stop_tokens(this->eos_token_ids);
    if (this->draft_model_path.empty()) {
        header_print("WARNING", "Gemma4e_DFlash_Flash: no draft package, decoding without speculation");
        return;
    }
    if (!dflash_env_enabled()) {
        header_print("FLM", "Speculative decoding disabled by FLM_DFLASH=0");
        return;
    }
    const bool is_mtp = is_mtp_assistant_package(this->draft_model_path);
    const bool ok = is_mtp ? engine->load_mtp_assistant(this->draft_model_path)
                           : engine->load_draft(this->draft_model_path);
    if (ok) {
        header_print("FLM", (is_mtp ? "MTP assistant loaded from " : "DFlash draft loaded from ") << this->draft_model_path);
    } else {
        header_print("WARNING", "Gemma4e_DFlash_Flash: the draft package could not be loaded, decoding without speculation");
    }
}

std::string Gemma4e_DFlash_Flash::generate(chat_meta_info_t& meta_info, int length_limit, std::ostream& os, std::function<bool()> is_cancelled) {
    return this->_speculative_loop(dynamic_cast<gemma4e_dflash_flash*>(this->lm_engine), meta_info, length_limit, os, is_cancelled, true);
}

std::string Gemma4e_DFlash_Flash::generate_with_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, int length_limit, std::ostream& os) {
    if (!this->insert(meta_info, input)) {
        return "";
    }
    return this->generate(meta_info, length_limit, os);
}

void Gemma4e_DFlash_Flash::clear_context() {
    Gemma4e_Flash::clear_context(); // the pinned system prefix goes too
    if (auto* engine = dynamic_cast<gemma4e_dflash_flash*>(this->lm_engine)) {
        engine->reset_speculation_stats();
    }
}

std::string Gemma4e_DFlash_Flash::show_profile() {
    std::string profile = Gemma4e::show_profile();
    if (auto* engine = dynamic_cast<gemma4e_dflash_flash*>(this->lm_engine)) {
        if (engine->speculation_cycles() > 0) {
            profile += engine->speculation_timing();
        }
    }
    return profile;
}
