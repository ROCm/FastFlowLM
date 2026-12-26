/// \file state.hpp
/// \brief State bindings for the 40 active Qwen4 layers, not the NextN head.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/execution.hpp"

#include <limits>

namespace flm::qwen4::adaptive {

/// Borrowed regions of one reserved arena. Never dereference device bytes
/// on the host. Only the two donated SET_ROWS outputs may alias their inputs.
struct FullState {
    std::span<std::byte> key, value;
    // Past the dense window only: this layer's staged raw keys (the carry of
    // an incomplete pool first) and its normalized, rotated pools.
    std::span<std::byte> staged{}, pools{};

    void bind(std::span<void*, 39> attention) const {
        attention[19] = attention[20] = key.data();
        attention[23] = attention[24] = value.data();
    }
};

struct GdnState {
    std::span<std::byte> history, delta, convolved, updated;

    void bind(std::span<void*, 6> conv, std::span<void*, 33> update, std::span<void*, 12> out) const {
        conv[4] = history.data();
        conv[5] = update[0] = convolved.data();
        update[31] = delta.data();
        update[32] = out[4] = updated.data();
    }
};

struct PleState {
    std::span<std::byte> history, output;

    void bind(std::span<void*, 4> conv, std::span<void*, 5> join) const {
        conv[2] = history.data();
        conv[3] = join[1] = output.data();
    }
};

/// One persistent arena, then room for a single layer's paired exports.
/// Other activations, compiler scratch and transfer buffers are separate.
/// The owner must retain the entire allocation until all work has drained.
class DecoderState {
    static constexpr size_t kv_row = 512 * sizeof(uint16_t), planes = 10 * 2;
    static constexpr size_t row = 8192 * sizeof(float);
    static constexpr size_t qkv = 3 * row, delta = 32 * 128 * 128 * sizeof(float), ple = 9 * row;
    static constexpr size_t recurrent = 30 * (qkv + delta) + ple;
    static_assert(ple <= qkv + delta);
    // Per full layer past the dense window: the raw keys staged for one tile's
    // pools, then one pool per 4 positions plus one formation of slack.
    static constexpr size_t index_row = 128 * sizeof(float), full_layers = 10;
    static constexpr size_t staged_bytes(size_t width) { return 4 * index_pools_per_tile(width) * index_row; }
    static constexpr size_t pool_bytes(size_t width, size_t capacity) {
        return (capacity / 4 + index_pools_per_tile(width)) * index_row;
    }
    static constexpr size_t index_bytes(size_t width, size_t capacity) {
        return needs_indexer(capacity) ? full_layers * (staged_bytes(width) + pool_bytes(width, capacity)) : 0;
    }

public:
    // Only KV and the index pools grow with context. The paired exports are
    // sized by tile width, and the recurrent histories grow with neither.
    static constexpr size_t bytes(size_t rows, size_t capacity = attention_capacity) {
        if (!rows || rows > TextPlans::max_rows) throw std::invalid_argument("invalid Qwen4 state width");
        const size_t fixed = recurrent + qkv + rows * row + delta + rows * (row / 2);
        if (capacity < 2 || capacity > std::numeric_limits<int32_t>::max() ||
            capacity > (std::numeric_limits<size_t>::max() - fixed) / (planes * kv_row + index_row * full_layers))
            throw std::invalid_argument("invalid Qwen4 state capacity");
        return fixed + capacity * planes * kv_row + index_bytes(rows, capacity);
    }

    DecoderState(std::span<std::byte> arena, size_t width, size_t capacity = attention_capacity)
        : arena_(arena), width_(width), capacity_(capacity) {
        if (arena.size() < bytes(width, capacity) || reinterpret_cast<uintptr_t>(arena.data()) % 256)
            throw std::invalid_argument("short or misaligned Qwen4 state arena");
    }
    DecoderState(const DecoderState&) = delete;
    DecoderState& operator=(const DecoderState&) = delete;

    /// Called by the text step executor. Each operation returns Complete
    /// only after its last user drains. The full/recurrent callbacks own the
    /// entire layer including mixers and FFN; PLE precedes layer 1's mixer.
    Drain layers(const TextStep& step, auto& work) {
        if (locked_) throw std::logic_error("Qwen4 state in use or not drained");
        if (step.past >= step.tokens.size() || step.tokens.size() >= capacity_ ||
            step.input().size() > width_ || (step.past && step.past != next_))
            throw std::invalid_argument("invalid Qwen4 state position or width");

        locked_ = true; // an exception or uncertain completion keeps the arena quarantined
        const auto result = run(step, work);
        if (result == Drain::Complete || result == Drain::Cancelled) {
            next_ = result == Drain::Complete ? step.tokens.size() : 0;
            locked_ = false;
        }
        return result;
    }

private:
    Drain run(const TextStep& step, auto& work) const {
        const size_t kv = capacity_ * kv_row;
        const size_t histories = planes * kv;
        const size_t deltas = histories + 30 * qkv;
        const size_t index = histories + recurrent;
        const size_t scratch_offset = index + index_bytes(width_, capacity_);
        if (!step.past) {
            const auto reset = work.zero(arena_.first(scratch_offset));
            if (reset != Drain::Complete) return reset;
        }
        const auto rows = step.input().size();
        const auto scratch = arena_.subspan(scratch_offset);
        for (int layer = 0; layer < 40; ++layer) {
            if (layer == 1) {
                const PleState p{arena_.subspan(index - ple, ple), scratch.first(rows * row + ple)};
                auto rc = work.ple(p);
                if (rc != Drain::Complete) return rc;
                rc = work.copy(p.history, p.output.last(ple));
                if (rc != Drain::Complete) return rc;
            }
            if (layer % 4 == 3) {
                const size_t k = (layer / 4) * (2 * kv);
                FullState a{arena_.subspan(k, kv), arena_.subspan(k + kv, kv)};
                if (needs_indexer(capacity_)) {
                    const auto staged = staged_bytes(width_), pools = pool_bytes(width_, capacity_);
                    const auto at = index + (layer / 4) * (staged + pools);
                    a.staged = arena_.subspan(at, staged);
                    a.pools = arena_.subspan(at + staged, pools);
                }
                const auto rc = work.full(layer, a);
                if (rc != Drain::Complete) return rc;
            } else {
                const size_t i = layer - layer / 4;
                const size_t conv_bytes = rows * row + qkv;
                const GdnState g{arena_.subspan(histories + i * qkv, qkv),
                                 arena_.subspan(deltas + i * delta, delta),
                                 scratch.first(conv_bytes),
                                 scratch.subspan(conv_bytes, rows * (row / 2) + delta)};
                auto rc = work.recurrent(layer, g);
                if (rc != Drain::Complete) return rc;
                rc = work.copy(g.history, g.convolved.last(qkv));
                if (rc != Drain::Complete) return rc;
                rc = work.copy(g.delta, g.updated.last(delta));
                if (rc != Drain::Complete) return rc;
            }
        }
        return Drain::Complete;
    }

    std::span<std::byte> arena_;
    const size_t width_, capacity_;
    size_t next_ = 0;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive
