/// \file activation.hpp
/// \brief Serial split boundaries for one Qwen4 step. No provider scratch or weights.
#pragma once

#include "models/qwen4/adaptive/execution.hpp"
#include "models/qwen4/adaptive/vocabulary.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace flm::qwen4::adaptive {

enum class Split {
    Token, Ple, PleGate, PleConv, PleJoin, AttentionMix, Attention, GdnConv, GdnUpdate,
    GdnOutput, Combine, FfnMix, Router, Routed, Shared, Head
};

/// Non-owning device spans. PLE and the mixers never need the same input
/// buffer concurrently. The two PLE planes, block results and logits also
/// have disjoint lifetimes. Only the two residuals must survive a combine.
struct ActivationFrame {
    static constexpr size_t x = 2048 * sizeof(float), row = 4 * x, logits = kStoredRows * sizeof(float);
    std::span<std::byte> residual, alternate, mixed, scratch;
    std::span<std::byte> post, ones, positions, slots, mask, ids, coefficients, packed, indices;

    static constexpr size_t bytes(size_t width) {
        size_t total = 0;
        for (auto n : sizes(width)) total += align(n);
        return total;
    }

    ActivationFrame(std::span<std::byte> arena, size_t width) {
        if (arena.size() < bytes(width) || reinterpret_cast<uintptr_t>(arena.data()) % 256)
            throw std::invalid_argument("short or misaligned Qwen4 activation frame");
        const auto lengths = sizes(width);
        const std::array fields{&residual, &alternate, &mixed, &scratch, &post, &ones, &positions,
                                &slots, &mask, &ids, &coefficients, &packed, &indices};
        static_assert(fields.size() == lengths.size());
        for (size_t i = 0; i < fields.size(); ++i) {
            *fields[i] = arena.first(lengths[i]);
            arena = arena.subspan(align(lengths[i]));
        }
    }

private:
    static constexpr size_t align(size_t n) { return (n + 255) & ~size_t{255}; }

    static constexpr std::array<size_t, 13> sizes(size_t n) {
        if (!n || n > TextPlans::max_rows) throw std::invalid_argument("invalid Qwen4 frame width");
        return {row * n, row * n, x * n, std::max(2 * row * n, logits),
                16 * n, 128 * n, 4 * n, 8 * n, 4096 * n, 32 * n, 32 * n, 1152, 64};
    }
};

} // namespace flm::qwen4::adaptive
