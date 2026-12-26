/// \file execution.hpp
/// \brief Contracts shared by Qwen4 text steps and expert dispatches.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace flm::qwen4::adaptive {

enum class Phase : uint8_t { Prefill, Decode };
// Cancelled certifies that all users have drained, not just that a stop was requested.
enum class Drain { Complete, Cancelled, Uncertain };
// Pressure lowers read concurrency. No caller reports it today.
enum class Condition { Normal, Pressure, Critical };

/// Handles in one immutable, prepared generation (package, layout and code).
/// The one-row prefill tail is not a decode, even if they share machine code.
struct TextPlans {
    static constexpr size_t max_rows = 2048;
    uint64_t generation, prefill, tail, decode;
    size_t rows; // the widest tile
    bool operator==(const TextPlans&) const = default;

    constexpr bool valid() const {
        return generation && prefill && tail && decode && rows && rows <= max_rows &&
               (rows <= 33 || (rows >= 64 && !(rows & (rows - 1)))) &&
               prefill != tail && prefill != decode && tail != decode;
    }

    /// Prepared widths, widest first: rows, its halves down to 64, then 33..1.
    static constexpr size_t narrower(size_t n) { return n > 64 ? n / 2 : n == 64 ? 33 : n - 1; }
    constexpr size_t widths() const {
        size_t count = 0;
        for (auto n = rows; n; n = narrower(n)) ++count;
        return count;
    }
    /// The widest prepared tile that `left` tokens fill.
    constexpr size_t tile(size_t left) const {
        auto n = rows;
        while (n > left) n = narrower(n);
        return n;
    }

    constexpr uint64_t select(Phase phase, size_t count) const {
        return phase == Phase::Decode ? decode : count == 1 ? tail : prefill;
    }
};

/// Borrowed until drain. Position zero must start from empty KV, recurrent and
/// convolution state. The prefix is available for PLE, never fed a second time.
struct TextStep {
    Phase phase;
    uint64_t plan;
    std::span<const int32_t> tokens;
    size_t past;
    bool replay, logits;

    constexpr std::span<const int32_t> input() const { return tokens.subspan(past); }
};

} // namespace flm::qwen4::adaptive
