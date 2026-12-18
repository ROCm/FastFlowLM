/// \file state.hpp
/// \brief State bindings for the 40 active Qwen4 layers, not the NextN head.
#pragma once

#include "models/qwen4/adaptive/attention.hpp"
#include "models/qwen4/adaptive/execution.hpp"

namespace flm::qwen4::adaptive {

/// Borrowed regions of one reserved arena. Never dereference device bytes
/// on the host. Only the two donated SET_ROWS outputs may alias their inputs.
struct FullState {
    std::span<std::byte> key, value;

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
    static constexpr size_t kv = attention_capacity * 512 * sizeof(uint16_t);
    static constexpr size_t row = 8192 * sizeof(float);
    static constexpr size_t qkv = 3 * row, delta = 32 * 128 * 128 * sizeof(float), ple = 9 * row;
    static constexpr size_t histories = 10 * 2 * kv;
    static constexpr size_t deltas = histories + 30 * qkv;
    static constexpr size_t normalized = deltas + 30 * delta;
    static constexpr size_t persistent = normalized + ple;
    static_assert(ple <= qkv + delta);

public:
    static constexpr size_t bytes(size_t rows) {
        if (!rows || rows > TextPlans::max_rows) throw std::invalid_argument("invalid Qwen4 state width");
        return persistent + qkv + rows * row + delta + rows * (row / 2);
    }

    DecoderState(std::span<std::byte> arena, size_t width) : arena_(arena), width_(width) {
        if (arena.size() < bytes(width) || reinterpret_cast<uintptr_t>(arena.data()) % 256)
            throw std::invalid_argument("short or misaligned Qwen4 state arena");
    }
    DecoderState(const DecoderState&) = delete;
    DecoderState& operator=(const DecoderState&) = delete;

    /// Called by the text step executor. Each operation returns Complete
    /// only after its last user drains. The full/recurrent callbacks own the
    /// entire layer including mixers and FFN; PLE precedes layer 1's mixer.
    Drain layers(const TextStep& step, auto& work) {
        if (locked_) throw std::logic_error("Qwen4 state in use or not drained");
        if (step.past >= step.tokens.size() || step.tokens.size() >= attention_capacity ||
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
        if (!step.past) {
            const auto reset = work.zero(arena_.first(persistent));
            if (reset != Drain::Complete) return reset;
        }
        const auto rows = step.input().size();
        const auto scratch = arena_.subspan(persistent);
        for (int layer = 0; layer < 40; ++layer) {
            if (layer == 1) {
                const PleState p{arena_.subspan(normalized, ple), scratch.first(rows * row + ple)};
                auto rc = work.ple(p);
                if (rc != Drain::Complete) return rc;
                rc = work.copy(p.history, p.output.last(ple));
                if (rc != Drain::Complete) return rc;
            }
            if (layer % 4 == 3) {
                const size_t k = (layer / 4) * (2 * kv);
                const FullState a{arena_.subspan(k, kv), arena_.subspan(k + kv, kv)};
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
    size_t width_, next_ = 0;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive
