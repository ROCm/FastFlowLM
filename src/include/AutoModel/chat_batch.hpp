/// \file chat_batch.hpp
/// \brief Independent conversations run together as the rows of one batch: the part every model shares
/// \note A batch is a backend feature (flm::backend::BackendFeature::kChatBatch), not something every
///       model has, so nothing of it is in AutoModel or ModelBackend, which all models and all backends
///       share. A model runs a batch when three things are stated, each where it belongs:
///       - the registration of its family's backend names the feature (builtin_backends.cpp);
///       - that backend implements flm::backend::BatchBackend (batch_backend.hpp);
///       - its frontend class derives from BatchChatModel instead of AutoModel, and states how it
///         renders one conversation (render_batch_prompt).
///       The rest of a batch is here once, for every such model: which conversations run together,
///       the sampling of each row, where a row ends, the usage and the reply text.
/// \note Header only, so a target that compiles a frontend needs no source file it did not list.
#pragma once

#include "AutoModel/automodel.hpp"
#include "AutoModel/batch_backend.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// \brief One conversation of a batch (BatchChatModel::generate_batch)
struct chat_batch_turn_t {
    /// \brief the conversation, as insert() takes it
    lm_uniform_input_t input;
    /// \brief the request and, once the batch ran, its usage and stop reason, as insert() and generate() leave them
    /// \note prefill_duration is the batch's: the prompts run together. decoding_duration ends with the turn's last token.
    chat_meta_info_t meta_info;
    /// \brief the reply, as generate() returns it
    std::string text;
};

/// \brief A frontend that can run independent conversations together
/// \note Whether a loaded model does is the backend's to say: batch_rows() is 0 unless the backend it
///       was loaded on implements flm::backend::BatchBackend. A class that is the frontend of several
///       backends (MiniCPM_V: the NPU and oga-hipep) therefore runs a batch on the ones that have it
///       and is an AutoModel like any other on the rest.
class BatchChatModel : public AutoModel {
public:
    using AutoModel::AutoModel;

    /// \brief The most conversations generate_batch() runs together; 0 when the loaded model runs no batch
    size_t batch_rows() const {
        const flm::backend::BatchBackend* backend = this->batch_backend();
        return backend ? backend->batch_rows() : 0;
    }

    /// \brief Run independent conversations together, each as insert() and generate() run one
    /// \param turns the conversations; each gets its reply and its meta_info
    /// \param length_limit the most tokens one reply may have, 0 for no limit of its own
    /// \note A batch is not a turn of the conversation the model holds: it reads none of it and
    ///       leaves it as it is. The sampling of the model applies to every row, each with a
    ///       penalty history of its own. No constraint, no logprobs.
    /// \note Conversations whose prompts have one length run as the rows of one batch, at most
    ///       batch_rows() of them; the rest run in batches of their own, one after the other.
    /// \throws ModelRequestError 400 when a conversation cannot run; then none has
    void generate_batch(std::vector<chat_batch_turn_t>& turns, int length_limit,
                        std::function<bool()> is_cancelled = [] { return false; });

protected:
    /// \brief One conversation of a batch as the engine takes it: all a model class states of a batch
    struct batch_prompt {
        /// \brief the whole prompt, the generation prompt included
        std::vector<int> tokens;
        /// \brief what the engine's prefill() takes with the tokens (the pictures), or null
        void* payload = nullptr;
        /// \brief whatever `payload` points into; dropped once the conversation has run
        std::shared_ptr<void> payload_owner;
        /// \brief how many of the last tokens the model's insert() does not count as the prompt
        /// \note A model whose insert() holds the end of the generation prompt back for decode() (a think
        ///       prefix) reports a prompt without those tokens. A batch prefills them, and reports the same.
        size_t held_back = 0;
        /// \brief the text the reply starts with, before its first token: what decode() echoes of the tokens held back
        std::string reply_start;
        /// \brief the pictures of the conversation, for the log
        size_t pictures = 0;
    };

    /// \brief Render one conversation as insert() would, without running it
    /// \return false for a conversation that cannot run, with meta_info.error_message when there is one to give
    virtual bool render_batch_prompt(chat_meta_info_t& meta_info, lm_uniform_input_t& input, batch_prompt& out) = 0;

private:
    /// \brief the batch interface of the backend the model is loaded on, or null
    flm::backend::BatchBackend* batch_backend() const {
        return dynamic_cast<flm::backend::BatchBackend*>(this->backend_.get());
    }

    /// \brief Run the conversations `members` names, whose prompts have one length, as the rows of one batch
    /// \param prompts as render_batch_prompt left them; the members' are used up
    void run_batch_rows(flm::backend::BatchBackend& backend, std::vector<chat_batch_turn_t>& turns,
                        std::vector<batch_prompt>& prompts, const std::vector<size_t>& members, int length_limit,
                        const std::function<bool()>& is_cancelled);
};

inline void BatchChatModel::generate_batch(std::vector<chat_batch_turn_t>& turns, int length_limit,
                                           std::function<bool()> is_cancelled) {
    this->_shared_guard_poisoned();
    flm::backend::BatchBackend* backend = this->batch_backend();
    const size_t most = backend ? backend->batch_rows() : 0;
    if (most == 0) {
        throw ModelRequestError(400, false, "Backend '" + this->backend_id() + "' runs no batch of conversations for this model");
    }
    constexpr size_t kTailTokens = 32; // what _begin_turn reads
    // Every conversation is rendered before any runs, so one that cannot run refuses them all.
    std::vector<batch_prompt> prompts(turns.size());
    for (size_t i = 0; i < turns.size(); i++) {
        chat_meta_info_t& meta = turns[i].meta_info;
        if (meta.continue_final_message || meta.constraint || meta.ignore_eos || meta.min_tokens > 0 || meta.logprobs_top_n >= 0) {
            throw ModelRequestError(400, false, "A batch takes no continued message, constraint, ignore_eos, min_tokens or logprobs");
        }
        batch_prompt& prompt = prompts[i];
        if (!this->render_batch_prompt(meta, turns[i].input, prompt) || prompt.tokens.size() <= prompt.held_back) {
            throw ModelRequestError(400, false, "Conversation " + std::to_string(i) + " of the batch cannot run" +
                                                    (meta.error_message.empty() ? std::string() : ": " + meta.error_message));
        }
        const std::vector<int>& tokens = prompt.tokens;
        this->_shared_validate_capacity(tokens.size(), turns[i].input.requested_max_new_tokens);
        // as insert() reports a prompt: without the tokens it holds back
        const size_t shown = tokens.size() - prompt.held_back;
        meta.prompt_tokens = (int)shown;
        meta.cached_prompt_tokens = 0;
        meta.generated_tokens = 0;
        this->_begin_turn(meta, std::vector<int>(tokens.begin() + (shown > kTailTokens ? shown - kTailTokens : 0), tokens.begin() + shown));
        turns[i].text.clear();
    }

    // The rows of a batch are prompts of one length. Each batch takes the first conversation not run yet and the next ones
    // of its length, so conversations given in an order that puts equal lengths together run in that order.
    std::vector<char> taken(turns.size(), 0);
    for (size_t first = 0; first < turns.size(); first++) {
        if (taken[first]) {
            continue;
        }
        if (is_cancelled()) {
            for (size_t i = first; i < turns.size(); i++) {
                if (!taken[i]) turns[i].meta_info.stop_reason = CANCEL_DETECTED;
            }
            return;
        }
        std::vector<size_t> members;
        for (size_t i = first; i < turns.size() && members.size() < most; i++) {
            if (!taken[i] && prompts[i].tokens.size() == prompts[first].tokens.size()) {
                members.push_back(i);
                taken[i] = 1;
            }
        }
        try {
            this->run_batch_rows(*backend, turns, prompts, members, length_limit, is_cancelled);
        } catch (const ModelRequestError&) {
            throw;
        } catch (...) {
            // as a failed inference of one conversation: the conversation the model holds is dropped
            const bool poisoned = this->backend_ && this->backend_->poisoned();
            this->_shared_after_inference_failure(poisoned);
            throw ModelRequestError(500, true, poisoned
                ? "Inference failed; unload/reload is required because the model is poisoned"
                : "Inference failed; the current conversation was cleared");
        }
    }
}

inline void BatchChatModel::run_batch_rows(flm::backend::BatchBackend& backend, std::vector<chat_batch_turn_t>& turns,
                                           std::vector<batch_prompt>& prompts, const std::vector<size_t>& members,
                                           int length_limit, const std::function<bool()>& is_cancelled) {
    struct row_state {
        std::vector<int> reply;
        stop_reason_t reason = EOT_DETECTED;
        std::chrono::steady_clock::time_point end;
    };
    const size_t length = prompts[members.front()].tokens.size();
    // Some backends refuse to decode past a limit of their own, below MAX_L.
    const uint32_t decode_cap = this->decode_cap();
    std::vector<flm::backend::BatchRow> rows;
    // The model's sampling for every row, each with a penalty window and a random sequence of its own.
    std::vector<Sampler> samplers;
    std::vector<row_state> state(members.size());
    rows.reserve(members.size());
    samplers.reserve(members.size());
    size_t pictures = 0;
    for (const size_t member : members) {
        batch_prompt& prompt = prompts[member];
        pictures += prompt.pictures;
        rows.push_back({std::move(prompt.tokens), prompt.payload});
        samplers.push_back(*this->sampler);
        samplers.back().reset_penalties();
        samplers.back().set_seed(this->sampler->rng_());
    }

    // As decode() ends a turn, in its order. The rows are at one position, so the cap ends them together.
    const flm::backend::BatchPick pick = [&](std::size_t row, const float* logits, std::size_t count) -> std::optional<int> {
        if (count < static_cast<std::size_t>(samplers[row].in_features)) {
            throw std::runtime_error("Backend returned fewer logits than the frontend vocabulary");
        }
        row_state& s = state[row];
        chat_meta_info_t& meta = turns[members[row]].meta_info;
        const int token = samplers[row].sample(logits, nullptr, nullptr);
        s.reply.push_back(token);
        meta.generated_tokens++;
        if (this->is_eos(token)) {
            s.reason = EOT_DETECTED; // not run by the engine, as decode() leaves it on a backend that does not forward past EOS
        } else if (length_limit > 0 && meta.generated_tokens >= length_limit) {
            s.reason = MAX_LENGTH_REACHED;
        } else if (length + (size_t)meta.generated_tokens - 1 >= decode_cap) {
            s.reason = MAX_LENGTH_REACHED;
        } else if (is_cancelled()) {
            s.reason = CANCEL_DETECTED;
        } else {
            return token;
        }
        s.end = std::chrono::steady_clock::now();
        return std::nullopt;
    };

    const auto start = std::chrono::steady_clock::now();
    const flm::backend::BatchTimes times = backend.run_batch(rows, pick);

    int generated = 0;
    for (size_t row = 0; row < members.size(); row++) {
        chat_batch_turn_t& turn = turns[members[row]];
        const row_state& s = state[row];
        std::string& text = turn.text;
        text += prompts[members[row]].reply_start;
        for (const int token : s.reply) {
            if (this->is_normal_token(token)) text += this->tokenizer->run_time_decoder(token); // filter out special tokens
        }
        const uint64_t until_end = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(s.end - start).count();
        turn.meta_info.prefill_duration = times.prefill;
        turn.meta_info.decoding_duration = until_end > times.prefill ? until_end - times.prefill : 0;
        turn.meta_info.stop_reason = s.reason;
        generated += turn.meta_info.generated_tokens;
        this->print_raw_output(text);
        prompts[members[row]] = batch_prompt{}; // the pictures of a conversation that has run
    }
    header_print("FLM", "Batch of " << members.size() << " conversation(s) of " << length << " prompt tokens, " << pictures
                            << " picture(s) in all: prefill " << std::fixed << std::setprecision(3) << times.prefill / 1e9
                            << " s, decode " << times.decode / 1e9 << " s for " << generated << " tokens");
}
