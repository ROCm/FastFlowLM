/// \file benchmark.hpp
/// \brief Optional single-turn measurements. No request text, event list or device queries.
#pragma once

#include "models/qwen4/adaptive/execution.hpp"

#include <chrono>
#include <optional>

namespace flm::qwen4::adaptive {

struct TurnMeter {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start{};
    size_t turn = 0;
    int output_budget = 0;
    std::optional<int64_t> prefill_start_ns, prefill_ns, first_sample_ns, first_commit_ns, last_commit_ns;
    std::optional<size_t> prefix_credited;
    size_t prompt = 0, prefill_rows = 0, replayed = 0, prefill_tiles = 0;
    size_t committed = 0, pad = 0, eos = 0;

    int64_t now() const noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }

    // Restore, whole-suffix validation and the first chunk can each be
    // the first required work. Later chunks must not restart this clock.
    void begin_prefill() noexcept {
        if (!prefill_start_ns) prefill_start_ns = now();
    }

    // A replay can have decode geometry. Only the first fresh prefill
    // tile gives the logical prefix, before HTTP debits the replayed rows.
    constexpr void step(const TextStep& s) noexcept {
        if (!s.replay && s.phase != Phase::Prefill) return;
        const size_t rows = s.tokens.size() - s.past;
        ++prefill_tiles;
        prefill_rows += rows;
        if (s.replay) replayed += rows;
        else if (!prefix_credited) prefix_credited = s.past;
    }

    // Only accepted target IDs enter here. A group shares one timestamp.
    // PAD and EOS use budget but are not useful output in the local view.
    constexpr void commit(std::span<const int> accepted, int64_t ns) noexcept {
        for (int id : accepted) {
            if (id == 248044) ++pad;
            else if (id == 248046) ++eos;
            else {
                if (!committed) first_commit_ns = ns;
                ++committed;
                last_commit_ns = ns;
            }
        }
    }
};

} // namespace flm::qwen4::adaptive
