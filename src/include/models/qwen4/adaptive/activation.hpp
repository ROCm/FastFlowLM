/// \file activation.hpp
/// \brief Serial split boundaries for one Qwen4 step. No provider scratch or weights.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/execution.hpp"
#include "models/qwen4/adaptive/vocabulary.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace flm::qwen4::adaptive {

enum class Split {
    Token, Ple, PleGate, PleConv, PleJoin, AttentionMix, Attention, GdnConv, GdnUpdate,
    GdnOutput, Combine, FfnMix, Router, Routed, Shared, Head,
    // Contexts past the dense window only. LongAttention binds Attention's weights.
    IndexKeys, IndexPool, IndexSelect, LongAttention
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
                16 * n, 128 * n, 4 * n, 8 * n, attention_capacity * sizeof(uint16_t) * n,
                32 * n, 32 * n, 1152 * n, 64 * n};
    }
};

/// Extra device spans of a context past the dense window. The constants are
/// rewritten when the state resets; the rest is per tile. One layer's selection
/// is consumed by that layer's attention before the next overwrites it.
struct IndexFrame {
    std::span<std::byte> mask, visible, tail, scales, positions, blocks, unhidden;

    static constexpr size_t bytes(size_t width, size_t capacity) {
        size_t total = 0;
        for (auto n : sizes(width, capacity)) total += align(n);
        return total;
    }

    IndexFrame(std::span<std::byte> arena, size_t width, size_t capacity) {
        if (arena.size() < bytes(width, capacity) || reinterpret_cast<uintptr_t>(arena.data()) % 256)
            throw std::invalid_argument("short or misaligned Qwen4 index frame");
        const auto lengths = sizes(width, capacity);
        const std::array fields{&mask, &visible, &tail, &scales, &positions, &blocks, &unhidden};
        static_assert(fields.size() == lengths.size());
        for (size_t i = 0; i < fields.size(); ++i) {
            *fields[i] = arena.first(lengths[i]);
            arena = arena.subspan(align(lengths[i]));
        }
    }

private:
    static constexpr size_t align(size_t n) { return (n + 255) & ~size_t{255}; }

    static constexpr std::array<size_t, 7> sizes(size_t n, size_t capacity) {
        if (!n || n > TextPlans::max_rows || !needs_indexer(capacity) || !valid_context(capacity))
            throw std::invalid_argument("invalid Qwen4 index frame");
        const size_t pools = capacity / 4;
        return {capacity * sizeof(uint16_t) * n, pools * sizeof(uint16_t) * n, 3 * sizeof(int32_t) * n,
                4 * sizeof(float) * n, index_pools_per_tile(n) * sizeof(int32_t), 4 * sizeof(int32_t) * pools,
                capacity * sizeof(uint16_t)};
    }
};

} // namespace flm::qwen4::adaptive
