/// \file sequence.hpp
/// \brief One consumed-token journal and one checkpoint, not a second decoder state.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/execution.hpp"
#include "models/qwen4/adaptive/vocabulary.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace flm::qwen4::adaptive {

/// Single owner. Append only after admission. A checkpoint is always a prefix
/// of this same journal, so replacing it only needs two cursor values.
class TextSequence {
    struct Cursor { size_t tokens = 0, chunks = 0; };
    // Only the tile width is small. Never narrow an absolute position.
    static_assert(TextPlans::max_rows <= std::numeric_limits<uint16_t>::max());
    struct Chunk { uint16_t rows; Phase phase; };
    enum class State { Ready, Partial, Restore, Running, Poisoned };

    constexpr void require_idle() const {
        if (state_ == State::Running || poisoned())
            throw std::logic_error("Qwen4 sequence unavailable");
    }

    constexpr void discard() {
        live_ = saved_ = {};
        state_ = State::Ready;
    }

public:
    constexpr explicit TextSequence(TextPlans plans, size_t capacity = attention_capacity) : plans_(plans) {
        // The engine checkpoint ABI returns an int. Reserve all journal
        // storage once, including the worst case of one row per chunk.
        if (!plans.valid() || capacity < 2 || capacity > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid Qwen4 text plans or journal capacity");
        ids_.resize(capacity);
        chunks_.resize(capacity);
    }
    TextSequence(const TextSequence&) = delete;
    TextSequence& operator=(const TextSequence&) = delete;

    constexpr bool poisoned() const noexcept { return state_ == State::Poisoned; }
    constexpr uint64_t replayed_tokens() const { return replayed_; }

    constexpr std::span<const int32_t> history() const {
        require_idle();
        return {ids_.data(), live_.tokens};
    }

    /// A strict live prefix wins. An identical prompt still needs last logits.
    constexpr bool should_restore(std::span<const int32_t> prompt) const {
        if (state_ != State::Ready) throw std::logic_error("unfinished Qwen4 turn");
        const auto live = history();
        if (!saved_.tokens || saved_.tokens >= prompt.size()) return false;
        if (live.size() <= prompt.size() && std::equal(live.begin(), live.end(), prompt.begin())) return false;
        return std::ranges::equal(live.first(saved_.tokens), prompt.first(saved_.tokens));
    }

    constexpr int checkpoint() {
        if (state_ != State::Ready || !live_.tokens)
            throw std::logic_error("no completed Qwen4 step");
        saved_ = live_;
        return static_cast<int>(saved_.tokens);
    }

    /// Only select the logical prefix here. AutoModel samples its replay
    /// counter AFTER restore and BEFORE the next prefill call.
    constexpr int restore(const TextPlans& active) {
        if (state_ != State::Ready || active != plans_)
            throw std::logic_error("cannot restore Qwen4 sequence");
        if (!saved_.tokens) return -1;
        live_ = saved_;
        state_ = State::Restore;
        return static_cast<int>(live_.tokens);
    }

    constexpr void clear() {
        require_idle();
        discard();
    }

    /// One admitted prefill call or one forward input. The callback executes
    /// and drains one step; it never samples or publishes a token. Only the
    /// final fresh chunk can request logits. No replay on validation failure.
    constexpr Drain consume(const TextPlans& active, Phase phase, std::span<const int32_t> fresh,
                            bool logits, auto&& execute) {
        require_idle();
        const size_t remaining = ids_.size() - live_.tokens;
        const size_t reserve = logits ? 1 : 2; // first sample, plus a final prompt row if partial
        if (active != plans_ || (phase != Phase::Prefill && phase != Phase::Decode) ||
            (phase == Phase::Decode && (!live_.tokens || fresh.size() != 1 || !logits ||
                                        state_ == State::Partial)) ||
            fresh.empty() || remaining < reserve || fresh.size() > remaining - reserve ||
            std::ranges::any_of(fresh, [](int32_t id) { return id < 0 || id >= kTextRows; }))
            throw std::invalid_argument("invalid Qwen4 text step");
        if (state_ == State::Restore && live_.tokens > std::numeric_limits<uint64_t>::max() - replayed_)
            throw std::overflow_error("Qwen4 replay counter exhausted");

        const size_t end = live_.tokens + fresh.size();
        std::copy(fresh.begin(), fresh.end(), ids_.begin() + live_.tokens);
        Cursor cursor = state_ == State::Restore ? Cursor{} : live_;
        state_ = State::Running;
        while (cursor.tokens < end) {
            const bool replay = cursor.chunks < live_.chunks;
            const auto chunk = replay ? chunks_[cursor.chunks] :
                Chunk{static_cast<uint16_t>(plans_.tile(end - cursor.tokens)), phase};
            const size_t next = cursor.tokens + chunk.rows;
            const auto plan = plans_.select(chunk.phase, chunk.rows);
            const TextStep step{chunk.phase, plan, {ids_.data(), next}, cursor.tokens,
                                replay, !replay && logits && next == end};
            Drain result;
            try {
                result = execute(step);
            } catch (...) {
                state_ = State::Poisoned;
                throw;
            }
            if (result == Drain::Cancelled) {
                // Even a drained partial pass may have overwritten KV or a carry.
                discard();
                return result;
            }
            if (result != Drain::Complete) {
                state_ = State::Poisoned; // retain borrowed storage through teardown
                return Drain::Uncertain;
            }
            if (replay) replayed_ += chunk.rows;
            else chunks_[cursor.chunks] = chunk;
            cursor.tokens = next;
            ++cursor.chunks;
        }
        live_ = cursor;
        state_ = logits ? State::Ready : State::Partial;
        return Drain::Complete;
    }

private:
    const TextPlans plans_;
    std::vector<int32_t> ids_;
    std::vector<Chunk> chunks_;
    Cursor live_, saved_;
    State state_ = State::Ready;
    uint64_t replayed_ = 0;
};

} // namespace flm::qwen4::adaptive
