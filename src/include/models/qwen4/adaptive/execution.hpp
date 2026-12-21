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

/// Handles in one immutable, prepared generation (package, layout and code).
/// The one-row prefill tail is not a decode, even if they share machine code.
struct TextPlans {
    static constexpr size_t max_rows = 33; // derived prefill guards checked for 2..33, plus the separate tail
    uint64_t generation, prefill, tail, decode;
    size_t rows;
    bool operator==(const TextPlans&) const = default;

    bool valid() const {
        return generation && prefill && tail && decode && rows && rows <= max_rows &&
               prefill != tail && prefill != decode && tail != decode;
    }

    uint64_t select(Phase phase, size_t count) const {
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

    std::span<const int32_t> input() const { return tokens.subspan(past); }
};

} // namespace flm::qwen4::adaptive
