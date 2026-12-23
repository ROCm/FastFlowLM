/// \file backend.hpp
/// \brief One admitted text turn through FLM's frozen causal_lm interface.
#pragma once

#include "AutoModel/model_backend.hpp"
#include "models/qwen4/adaptive/admission.hpp"
#include "models/qwen4/adaptive/readout.hpp"
#include "models/qwen4/adaptive/sequence.hpp"
#include "models/qwen4/adaptive/text_prompt.hpp"

#include <stop_token>
#include <utility>

namespace flm::qwen4::adaptive {

template<class Generation> class TextFrontend;

struct TextCancelled : std::runtime_error {
    TextCancelled() : std::runtime_error("Qwen4 text request cancelled") {}
};

struct TextRefused : std::runtime_error {
    const Assessment assessment;
    explicit TextRefused(Assessment a) : std::runtime_error("Qwen4 text request not admitted"), assessment(a) {}
};

inline constexpr Assessment kHardStop{Condition::Critical, Refusal::HardStop, {}, 0, 0};

inline void check_text_stop(std::stop_token request, bool hard) {
    if (hard) throw TextRefused(kHardStop);
    if (request.stop_requested()) throw TextCancelled();
}

/// Generation owns the prepared decoder, leases and drain policy. Its check()
/// must revalidate identity and headroom, and its run() must observe the
/// request stop and any independent hard stop through completion. Single owner.
template<class Generation, class Assets = std::nullptr_t>
class TextBackend final : public backend::ModelBackend, private causal_lm {
    enum class Turn { Idle, Prompt, Output };

public:
    explicit TextBackend(std::unique_ptr<Generation> generation, Assets assets = {})
        : owner_(std::move(generation)), plans_(owner_ ? owner_->plans() : TextPlans{}),
          sequence_(plans_), row_(kTextRows), assets_(std::move(assets)) {}

    static constexpr backend::BackendTraits traits() {
        return {false, false, attention_capacity, false, {}};
    }
    causal_lm& engine() override { return *this; }
    std::string id() const override { return backend::kAdaptiveMoeBackendId; }
    uint32_t max_decode_length() const override { return attention_capacity; }
    bool supports_preemption() const override { return false; }
    bool forwards_past_eos() const override { return false; }
    bool keeps_state_on_restore() const override { return false; }
    bool poisoned() const noexcept override { return sequence_.poisoned(); }
    uint64_t replayed_tokens() const override { return sequence_.replayed_tokens(); }
    std::optional<std::vector<int>> forced_eos_ids() const override { return std::vector<int>{248046}; }

    // Call with the authenticated rendering before altering frontend history.
    // _shared_insert erases a prefix from its input, so hold a bounded copy.
    void begin(const TextPrompt& prompt, std::stop_token stop, bool restore_allowed = true) {
        require(Turn::Idle);
        const auto n = prompt.ids.size();
        if (!n || n >= attention_capacity || prompt.output_tokens < 1 ||
            prompt.output_tokens > attention_capacity - static_cast<int>(n) ||
            std::ranges::any_of(prompt.ids, [](int id) { return id < 0 || id >= kTextRows; }))
            throw std::invalid_argument("invalid Qwen4 prompt or output budget");
        check_text_stop(stop, owner_->hard_stopped());
        owner_->check_current();
        const bool restore = restore_allowed && sequence_.should_restore(prompt.ids);
        admit_prompt(prompt.output_tokens > 1 || (restore && sequence_.checkpoint_uses_decode()), stop);
        restore_ = restore;
        std::ranges::copy(prompt.ids, expected_.begin());
        count_ = n;
        remaining_ = prompt.output_tokens;
        stop_ = stop;
        turn_ = Turn::Prompt;
    }

    bool should_restore() const {
        require(Turn::Prompt);
        return restore_ && sequence_.should_restore(prompt());
    }

    void finish() {
        require(Turn::Output);
        const bool hard = owner_->hard_stopped();
        if (hard || stop_.stop_requested()) {
            abort();
            if (hard) throw TextRefused(kHardStop);
            throw TextCancelled();
        }
        end();
    }

    // Includes cancellation between two calls, when no decoder work is live.
    void abort() {
        if (!poisoned()) sequence_.clear();
        end();
    }

    void expect_prefill(const std::vector<int>& ids) override {
        validate_suffix(ids, true);
    }
    void skip_next_logits() override {
        require(Turn::Prompt);
        skip_ = true;
    }

private:
    friend class TextFrontend<Generation>;

    // The registry passes only ModelBackend to AutoModel. Carry the validated
    // text owners with this generation until the paired frontend takes them.
    const auto& package() const { return owner_->package(); }

    // Called at the sampling point for a successful, nonempty engine result.
    std::span<const float> sampling_logits() const {
        require(Turn::Output);
        check_text_stop(stop_, owner_->hard_stopped());
        return owner_->logits().first(kTextRows);
    }

    // There can be a gap between insert and the first write to the sink.
    // Recheck the remaining work before publishing the pending sample.
    void before_output(bool decode) const {
        require(Turn::Output);
        check_text_stop(stop_, owner_->hard_stopped());
        if (decode) admit(Phase::Decode);
        check_text_stop(stop_, owner_->hard_stopped());
    }

    bool stopping() const { return owner_->hard_stopped() || stop_.stop_requested(); }

    void end() {
        turn_ = Turn::Idle;
        stop_ = {};
        skip_ = false;
    }
    void require(Turn turn) const {
        if (turn_ != turn || poisoned()) throw std::logic_error("Qwen4 text turn unavailable");
    }
    std::span<const int> prompt() const { return {expected_.data(), count_}; }
    void validate_suffix(std::span<const int> ids, bool last) const {
        require(Turn::Prompt);
        const auto history = sequence_.history();
        if (ids.empty() || history.size() >= count_ || ids.size() > count_ - history.size() ||
            last != (ids.size() == count_ - history.size()) ||
            !std::ranges::equal(history, prompt().first(history.size())) ||
            !std::ranges::equal(ids, prompt().subspan(history.size(), ids.size())))
            throw std::invalid_argument("Qwen4 prefill differs from admitted IDs");
    }
    Assessment check(Phase phase) const {
        if (owner_->plans() != plans_) return {Condition::Critical, Refusal::Identity, {}, 0, 0};
        return owner_->check(phase);
    }
    static bool allowed(const Assessment& a) {
        return a.reason == Refusal::None &&
               (a.pressure == Condition::Normal || a.pressure == Condition::Pressure);
    }
    void admit(Phase phase) const {
        if (const auto a = check(phase); !allowed(a)) throw TextRefused(a);
    }
    void admit_prompt(bool decode, std::stop_token stop) const {
        const auto prefill = check(Phase::Prefill);
        if (!allowed(prefill) && prefill.reason != Refusal::Transient) throw TextRefused(prefill);
        // A retry cannot fix an independently disqualified decode phase.
        if (decode) admit(Phase::Decode);
        check_text_stop(stop, owner_->hard_stopped());
        if (!allowed(prefill)) throw TextRefused(prefill);
    }

    buffer<bf16> consume(Phase phase, std::span<const int> ids, bool logits) {
        std::optional<Assessment> refused;
        const auto rc = sequence_.consume(plans_, phase, ids, logits, [&](const TextStep& step) {
            if (stopping()) return Drain::Cancelled;
            const auto a = check(step.phase);
            if (!allowed(a)) {
                refused = a;
                return Drain::Cancelled; // between drained steps; no new submission
            }
            if (stopping()) return Drain::Cancelled;
            const auto result = owner_->run(step, a.pressure, stop_);
            if (result != Drain::Complete) return result;
            if (stopping()) return Drain::Cancelled;
            if (step.logits) write_sampling_logits(owner_->logits(), row_);
            return stopping() ? Drain::Cancelled : Drain::Complete;
        });
        if (rc != Drain::Complete) {
            const auto request = stop_;
            end();
            if (rc != Drain::Cancelled) throw std::runtime_error("Qwen4 text execution not drained");
            // Cancelled describes a drained operation, not who stopped it.
            // Only the request's own stop may become a clean client abort.
            if (owner_->hard_stopped()) throw TextRefused(kHardStop);
            if (refused) throw TextRefused(*refused);
            if (request.stop_requested()) throw TextCancelled();
            throw TextRefused(kHardStop);
        }
        if (!logits) return {};
        --remaining_; // prefill's first sample counts too; only FLM samples
        turn_ = Turn::Output;
        return {row_.data(), row_.size()}; // borrowed until the next call
    }

    buffer<bf16> prefill(std::vector<int>& ids, void* payload) override {
        const bool last = !std::exchange(skip_, false);
        if (payload) throw std::invalid_argument("Qwen4 adaptive text does not accept payloads");
        validate_suffix(ids, last);
        return consume(Phase::Prefill, ids, last);
    }
    buffer<bf16> forward(int id) override {
        skip_ = false;
        require(Turn::Output);
        if (!remaining_ || id == 248046) throw std::logic_error("Qwen4 text output already complete");
        return consume(Phase::Decode, std::span(&id, 1), true);
    }

    int get_current_context_length() override { return static_cast<int>(sequence_.history().size()); }
    int checkpoint() override {
        require(Turn::Output);
        check_text_stop(stop_, owner_->hard_stopped());
        return sequence_.checkpoint();
    }
    int restore() override {
        if (!should_restore()) return -1;
        check_text_stop(stop_, owner_->hard_stopped());
        admit_prompt(sequence_.checkpoint_uses_decode(), stop_);
        return sequence_.restore(plans_);
    }
    void clear_context() override {
        sequence_.clear();
        skip_ = false;
        // _shared_insert may clear a divergent prefix just before prefill.
        if (turn_ == Turn::Output) end();
    }
    void set_context_length(int length) override {
        if (!length) clear_context();
        else if (length != get_current_context_length())
            throw std::logic_error("Qwen4 text requires checkpoint replay, not arbitrary rewind");
    }
    void update_max_length(uint32_t length) override {
        if (length != attention_capacity) throw std::invalid_argument("Qwen4 text context is fixed at 2048");
    }
    void load_weights(Q4NX&) override { throw std::logic_error("Q4NX unavailable for Qwen4 adaptive text"); }
    buffer<bf16> get_k_cache(int, int) override { throw std::logic_error("no Qwen4 K snapshots"); }
    buffer<bf16> get_v_cache(int, int) override { throw std::logic_error("no Qwen4 V snapshots"); }

    std::unique_ptr<Generation> owner_;
    const TextPlans plans_;
    TextSequence sequence_;
    buffer<bf16> row_;
    Assets assets_;
    std::array<int, attention_capacity> expected_{};
    size_t count_ = 0;
    int remaining_ = 0;
    std::stop_token stop_;
    Turn turn_ = Turn::Idle;
    bool skip_ = false, restore_ = false;
};

} // namespace flm::qwen4::adaptive
