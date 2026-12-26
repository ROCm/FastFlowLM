/// \file decoder.hpp
/// \brief Ordered handoff between precompiled Qwen4 text splits.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/reads.hpp"
#include "models/qwen4/adaptive/state.hpp"

#include <cmath>
#include <numeric>
#include <optional>
#include <vector>

namespace flm::qwen4::adaptive {

/// The one device arena of a decoder: state, activations, then the index frame.
constexpr size_t decoder_arena_bytes(size_t width, size_t capacity = attention_capacity) {
    return DecoderState::bytes(width, capacity) + ActivationFrame::bytes(width) +
           (needs_indexer(capacity) ? IndexFrame::bytes(width, capacity) : 0);
}

/// One admitted generation and one owner. Work supplies the prepared weights
/// and plans; run() receives only the external non-weight slots and the two
/// demand-loaded IQ4 windows. It must not retain host arguments, even on error.
/// An uncertain device completion quarantines the entire generation. A
/// comparison can substitute the storage policy without changing execution.
template<class Transport, class Work, class Storage = RoutedStorage<Transport>>
class SerialDecoder {
    using Bytes = std::span<std::byte>;
    using View = std::span<const std::byte>;
    using Frame = ActivationFrame;

    static size_t checked(const TextPlans& plans, Bytes arena, size_t capacity) {
        if (!plans.valid() || !valid_context(capacity) || arena.size() < bytes(plans.rows, capacity))
            throw std::invalid_argument("invalid Qwen4 plans or decoder arena");
        return DecoderState::bytes(plans.rows, capacity);
    }

public:
    static constexpr size_t bytes(size_t width, size_t capacity = attention_capacity) {
        return decoder_arena_bytes(width, capacity);
    }

    SerialDecoder(TextPlans plans, Layout layout, ReadQueue<Transport>& queue, Work& work,
                  Bytes arena, Bytes retained, size_t capacity = attention_capacity)
        : plans_(plans), queue_(queue), work_(work), capacity_(capacity),
          state_(arena.first(checked(plans, arena, capacity)), plans.rows, capacity),
          frame_(arena.subspan(DecoderState::bytes(plans.rows, capacity)), plans.rows),
          storage_(layout, queue, retained), mask_(plans.rows * attention_capacity), packed_(plans.rows * 1152) {
        if (!needs_indexer(capacity)) return;
        index_.emplace(arena.subspan(DecoderState::bytes(plans.rows, capacity) + Frame::bytes(plans.rows)),
                       plans.rows, capacity);
        visible_.resize(plans.rows * (capacity / 4));
        blocks_.resize(4 * (capacity / 4)); // pool p holds tokens 4p..4p+3
        std::iota(blocks_.begin(), blocks_.end(), 0);
        scales_.assign(4 * plans.rows, 1.0f / std::sqrt(128.0f)); // one per head and row
    }

    Drain run(const TextStep& step, Condition pressure, std::stop_token stop) {
        if (locked_) throw std::logic_error("Qwen4 decoder busy or not drained");
        if (step.past >= step.tokens.size() || step.tokens.size() >= capacity_ ||
            (step.past && step.past != next_) || step.input().size() > plans_.rows ||
            (pressure != Condition::Normal && pressure != Condition::Pressure) ||
            (step.phase != Phase::Prefill && step.phase != Phase::Decode) ||
            (step.phase == Phase::Decode && (!step.past || step.input().size() != 1 || step.logits == step.replay)) ||
            (step.replay && step.logits) || step.plan != plans_.select(step.phase, step.input().size()) ||
            std::ranges::any_of(step.tokens, [](int32_t t) { return t < 0 || t >= kTextRows; }))
            throw std::invalid_argument("invalid Qwen4 decoder step");

        locked_ = true;
        Pass pass{*this, step, pressure, stop, frame_, step.input().size()};
        auto rc = stop.stop_requested() ? Drain::Cancelled : pass.inputs();
        if (rc == Drain::Complete) rc = state_.layers(step, pass);
        if (rc == Drain::Complete && step.logits) rc = pass.head();
        if (rc == Drain::Complete && stop.stop_requested()) rc = Drain::Cancelled;
        if (rc != Drain::Complete && rc != Drain::Cancelled) return Drain::Uncertain;
        next_ = rc == Drain::Complete ? step.tokens.size() : 0;
        locked_ = false;
        return rc;
    }

private:
    struct Pass {
        SerialDecoder& owner;
        const TextStep& step;
        Condition pressure;
        std::stop_token stop;
        Frame f;
        size_t rows;
        int layer = -1;

        Drain checked(auto&& operation) const {
            if (stop.stop_requested()) return Drain::Cancelled;
            const auto rc = operation();
            return rc == Drain::Complete && stop.stop_requested() ? Drain::Cancelled : rc;
        }
        Drain split(Split kind, std::span<void*> data) const {
            return checked([&] { return owner.work_.run(kind, layer, step, data); });
        }
        Drain upload(Bytes dst, View src) const {
            return checked([&] { return owner.work_.upload(dst.first(src.size()), src); });
        }
        // One staging copy holds kReadBytes; a wide tile's masks can exceed it.
        Drain upload_all(Bytes dst, View src) const {
            auto rc = Drain::Complete;
            for (size_t at = 0; rc == Drain::Complete && at < src.size(); at += kReadBytes)
                rc = upload(dst.subspan(at), src.subspan(at, std::min<size_t>(kReadBytes, src.size() - at)));
            return rc;
        }
        Drain zero(Bytes dst) const {
            return checked([&] { return owner.work_.zero(dst); });
        }
        Drain copy(Bytes dst, View src) const {
            return checked([&] { return owner.work_.copy(dst, src); });
        }
        Drain transfer(uint64_t offset, View src) const {
            return checked([&] { return owner.work_.expert(offset, src); });
        }
        Drain transfer(const Binding& binding, View src) const {
            const auto result = transfer(binding.device_offset, src);
            if constexpr (requires { owner.work_.observe_expert(binding); }) {
                if (result == Drain::Complete) owner.work_.observe_expert(binding);
            }
            return result;
        }

        // A wide tile uses nearly every expert, so its next layer needs no
        // router to say which to read. Called when the most work is queued.
        // The router's readback drains the copies before a kernel uses them.
        Drain look_ahead() const {
            if constexpr (requires { owner.work_.looks_ahead(rows); }) {
                struct Beside {
                    const Pass& pass;
                    Drain transfer(uint64_t offset, View src) const {
                        return pass.checked([&] { return pass.owner.work_.expert_beside(offset, src); });
                    }
                } beside{*this};
                if (owner.work_.looks_ahead(rows))
                    return owner.storage_.ahead(layer, owner.work_.weights(layer), pressure, stop, beside);
            }
            return Drain::Complete;
        }

        Drain embed(Split kind, Bytes dst) const {
            constexpr size_t window_bytes = 1152; // one row's token, or its 16 PLE entries
            const bool token = kind == Split::Token;
            const auto packed = std::span(owner.packed_).first(rows * window_bytes);
            std::ranges::fill(packed, std::byte{});
            std::vector<Iq4Window::Read> reads;
            std::vector<int32_t> indices;
            for (size_t i = 0; i < rows; ++i) {
                const auto id = step.input()[i];
                const auto window = token ? Iq4Window::token(id) :
                    Iq4Window::ple_for(id, step.tokens.first(step.past + i));
                for (auto read : window.reads()) {
                    read.packed_offset += i * window_bytes;
                    reads.push_back(read);
                }
                for (const auto slot : window.indices())
                    indices.push_back(static_cast<int32_t>(i * window.table_rows()) + slot);
            }
            auto rc = read_rows(owner.queue_, token ? 0 : 1, reads, packed, pressure, stop);
            if (rc == Drain::Complete) rc = upload(f.packed, packed);
            if (rc == Drain::Complete) rc = upload(f.indices, std::as_bytes(std::span(indices)));
            std::array<void*, 3> data{f.packed.data(), f.indices.data(), dst.data()};
            return rc == Drain::Complete ? split(kind, data) : rc;
        }

        Drain inputs() const {
            std::vector<int32_t> pos(rows);
            std::vector<int64_t> kv(rows);
            const std::vector<float> ones(rows * 32, 1.0f);
            const auto mask = std::span(owner.mask_).first(rows * attention_capacity);
            // Only the dense prefix can share this one upload across layers.
            static_assert(attention_capacity / detail::pool_width <= detail::kept_pools);
            const bool wide = past_window();
            if (!wide) prepare_attention(step.past, attention_capacity, pos, kv, mask);
            else for (size_t i = 0; i < rows; ++i) kv[i] = pos[i] = static_cast<int32_t>(step.past + i);
            auto rc = upload(f.positions, std::as_bytes(std::span(pos)));
            if (rc == Drain::Complete) rc = upload(f.slots, std::as_bytes(std::span(kv)));
            if (rc == Drain::Complete && !wide) rc = upload_all(f.mask, std::as_bytes(mask));
            if (rc == Drain::Complete) rc = upload(f.ones, std::as_bytes(std::span(ones)));
            if (rc == Drain::Complete && owner.index_) rc = index_inputs();
            return rc == Drain::Complete ? embed(Split::Token, f.residual) : rc;
        }

        // Keys past the dense window: the wider cache and the learned mask.
        bool past_window() const { return step.past + rows > attention_capacity; }
        // Key rows of this tile's selection and attention graphs.
        size_t window() const {
            return rows == 1 ? row_window(step.past + 1, owner.capacity_) : owner.capacity_;
        }

        Drain index_inputs() const {
            const auto& x = *owner.index_;
            auto rc = Drain::Complete;
            if (!step.past) { // constants, rewritten whenever the state resets
                rc = upload(x.blocks, std::as_bytes(std::span(owner.blocks_)));
                if (rc == Drain::Complete) rc = upload(x.scales, std::as_bytes(std::span(owner.scales_)));
                if (rc == Drain::Complete) rc = zero(x.unhidden);
            }
            // This tile completes pools from past / 4 on.
            if (rc == Drain::Complete && (step.past % 4 + rows) / 4) {
                std::vector<int32_t> formed(index_pools_per_tile(rows));
                for (size_t j = 0; j < formed.size(); ++j)
                    formed[j] = static_cast<int32_t>((step.past / 4 + j) * 4);
                rc = upload(x.positions, std::as_bytes(std::span(formed)));
            }
            if (rc != Drain::Complete || !past_window()) return rc;
            const auto visible = std::span(owner.visible_).first(rows * (window() / 4));
            std::vector<int32_t> cells(3 * rows);
            prepare_pool_window(step.past, visible, cells);
            rc = upload_all(x.visible, std::as_bytes(visible)); // shared by all layers
            return rc == Drain::Complete ? upload(x.tail, std::as_bytes(std::span(cells))) : rc;
        }

        // One layer's keys for this tile, then, past the dense window, its mask.
        Drain select_keys(const FullState& state) const {
            constexpr size_t key = 128 * sizeof(float);
            const auto& x = *owner.index_;
            const size_t carried = step.past % 4, complete = (carried + rows) / 4, left = (carried + rows) % 4;
            std::array<void*, 3> keys{nullptr, f.mixed.data(), state.staged.data() + carried * key};
            auto rc = split(Split::IndexKeys, keys);
            if (rc == Drain::Complete && complete) {
                std::array<void*, 15> pools{};
                pools[0] = state.staged.data();
                pools[13] = x.positions.data();
                pools[14] = state.pools.data() + step.past / 4 * key;
                rc = split(Split::IndexPool, pools);
                // The incomplete pool's keys move to the front for the next tile.
                if (rc == Drain::Complete && left)
                    rc = copy(state.staged.first(left * key), state.staged.subspan(complete * 4 * key, left * key));
            }
            if (rc != Drain::Complete || !past_window()) return rc;
            std::array<void*, 18> select{};
            select[1] = f.mixed.data();
            select[7] = f.positions.data();
            select[9] = state.pools.data();
            select[10] = x.scales.data();
            select[11] = x.visible.data();
            select[14] = x.unhidden.data();
            select[15] = x.blocks.data();
            select[16] = x.tail.data();
            select[17] = x.mask.data();
            return split(Split::IndexSelect, select);
        }

        Drain ple(const PleState& state) {
            layer = 1;
            auto rc = embed(Split::Ple, f.mixed);
            if (rc != Drain::Complete) return rc;
            std::array<void*, 11> gate{};
            std::array<void*, 4> conv{};
            std::array<void*, 5> join{};
            state.bind(conv, join);
            gate[1] = f.mixed.data();
            gate[6] = join[3] = f.residual.data();
            gate[10] = join[0] = f.scratch.data();
            conv[0] = f.scratch.data() + rows * Frame::row;
            join[4] = f.alternate.data();
            rc = split(Split::PleGate, gate);
            if (rc == Drain::Complete) rc = split(Split::PleConv, conv);
            if (rc == Drain::Complete) rc = split(Split::PleJoin, join);
            if (rc == Drain::Complete) std::swap(f.residual, f.alternate);
            return rc;
        }

        Drain mix(Split kind) const {
            std::array<void*, 18> a{};
            a[0] = f.residual.data();
            a[14] = f.mixed.data();
            a[16] = f.ones.data();
            a[17] = f.post.data();
            return split(kind, a);
        }
        Drain combine(void* block) {
            std::array<void*, 4> a{block, f.residual.data(), f.post.data(), f.alternate.data()};
            const auto rc = split(Split::Combine, a);
            if (rc == Drain::Complete) std::swap(f.residual, f.alternate);
            return rc;
        }
        Drain full(int index, const FullState& state) {
            layer = index;
            std::array<void*, 39> a{};
            state.bind(a);
            a[1] = f.mixed.data();
            a[8] = f.positions.data();
            a[18] = f.slots.data();
            a[30] = past_window() ? owner.index_->mask.data() : f.mask.data();
            a[38] = f.scratch.data();
            auto rc = mix(Split::AttentionMix);
            if (rc == Drain::Complete) rc = look_ahead(); // before the graphs that wait for the GPU
            if (rc == Drain::Complete && owner.index_) rc = select_keys(state);
            if (rc == Drain::Complete) rc = split(past_window() ? Split::LongAttention : Split::Attention, a);
            return rc == Drain::Complete ? feed_forward(true) : rc;
        }
        Drain recurrent(int index, const GdnState& state) {
            layer = index;
            std::array<void*, 6> conv{};
            std::array<void*, 33> update{};
            std::array<void*, 12> out{};
            state.bind(conv, update, out);
            conv[1] = update[16] = out[1] = f.mixed.data();
            update[21] = f.ones.data();
            out[11] = f.scratch.data();
            auto rc = mix(Split::AttentionMix);
            if (rc == Drain::Complete) rc = split(Split::GdnConv, conv);
            if (rc == Drain::Complete) rc = split(Split::GdnUpdate, update);
            if (rc == Drain::Complete) rc = split(Split::GdnOutput, out);
            return rc == Drain::Complete ? feed_forward() : rc;
        }

        Drain routed(const RoutedRegion& region) const {
            // Replace expert IDs only. Reuse the original coefficient buffer.
            bool grouped = false;
            if constexpr (requires { owner.work_.group_routes(region.ids()); }) grouped = owner.work_.group_routes(region.ids());
            const auto rc = grouped ? Drain::Complete : upload(f.ids, std::as_bytes(region.ids()));
            if (rc != Drain::Complete) return rc;
            std::array<void*, 26> a{};
            a[1] = f.mixed.data();
            a[2] = f.ids.data();
            a[9] = f.coefficients.data();
            a[25] = f.scratch.data();
            return split(Split::Routed, a);
        }
        Drain feed_forward(bool loaded = false) {
            auto rc = combine(f.scratch.data());
            if (rc == Drain::Complete) rc = mix(Split::FfnMix);
            if (rc != Drain::Complete) return rc;
            std::array<void*, 10> router{};
            router[1] = f.mixed.data();
            router[4] = f.ids.data();
            router[9] = f.coefficients.data();
            rc = split(Split::Router, router);
            if (rc == Drain::Complete && !loaded) rc = look_ahead();
            if (rc != Drain::Complete) return rc;
            std::vector<Pick> selected(rows * 8);
            rc = checked([&] {
                return owner.work_.read_router(f.ids.first(rows * 32), f.coefficients.first(rows * 32), selected, stop);
            });
            if (rc != Drain::Complete) return rc;
            rc = owner.storage_.run(layer, owner.work_.weights(layer), selected, step.phase, pressure, stop, *this);
            if (rc != Drain::Complete) return rc;
            std::array<void*, 16> shared{};
            shared[1] = f.mixed.data();
            shared[14] = f.scratch.data();
            shared[15] = f.scratch.data() + rows * Frame::x;
            rc = split(Split::Shared, shared);
            return rc == Drain::Complete ? combine(shared[15]) : rc;
        }
        Drain head() {
            layer = -1;
            std::array<void*, 17> a{};
            a[0] = f.residual.data() + (rows - 1) * Frame::row;
            a[16] = f.scratch.data();
            const auto rc = split(Split::Head, a);
            if (rc != Drain::Complete) return rc;
            return checked([&] { return owner.work_.read_logits(f.scratch.first(Frame::logits)); });
        }
    };

    const TextPlans plans_;
    ReadQueue<Transport>& queue_;
    Work& work_;
    const size_t capacity_;
    DecoderState state_;
    Frame frame_;
    Storage storage_;
    std::vector<uint16_t> mask_, visible_;
    std::vector<std::byte> packed_; // one tile's token or PLE rows
    std::optional<IndexFrame> index_; // only past the dense window
    std::vector<int32_t> blocks_;
    std::vector<float> scales_;
    size_t next_ = 0;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive
