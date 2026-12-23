/// \file decoder.hpp
/// \brief Ordered handoff between precompiled Qwen4 text splits.
#pragma once

#include "models/qwen4/adaptive/activation.hpp"
#include "models/qwen4/adaptive/reads.hpp"
#include "models/qwen4/adaptive/state.hpp"

namespace flm::qwen4::adaptive {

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

    static size_t checked(const TextPlans& plans, Bytes arena) {
        if (!plans.valid() || arena.size() < bytes(plans.rows))
            throw std::invalid_argument("invalid Qwen4 plans or decoder arena");
        return DecoderState::bytes(plans.rows);
    }

public:
    static constexpr size_t bytes(size_t width) {
        return DecoderState::bytes(width) + Frame::bytes(width);
    }

    SerialDecoder(TextPlans plans, Layout layout, ReadQueue<Transport>& queue, Work& work,
                  Bytes arena, Bytes retained)
        : plans_(plans), queue_(queue), work_(work), state_(arena.first(checked(plans, arena)), plans.rows),
          frame_(arena.subspan(DecoderState::bytes(plans.rows)), plans.rows),
          storage_(layout, queue, retained), mask_(plans.rows * attention_capacity) {}

    Drain run(const TextStep& step, Condition pressure, std::stop_token stop) {
        if (locked_) throw std::logic_error("Qwen4 decoder busy or not drained");
        if (step.past >= step.tokens.size() || step.tokens.size() >= attention_capacity ||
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

        Drain embed(Split kind, Bytes dst) const {
            const auto stride = kind == Split::Token ? Frame::row : Frame::x;
            for (size_t i = 0; i < rows; ++i) {
                const auto id = step.input()[i];
                const auto window = kind == Split::Token ? Iq4Window::token(id) :
                    Iq4Window::ple_for(id, step.tokens.first(step.past + i));
                std::array<std::byte, 1152> packed;
                auto rc = read_window(owner.queue_, window, packed, pressure, stop);
                if (rc != Drain::Complete) return rc;
                rc = upload(f.packed, packed);
                if (rc != Drain::Complete) return rc;
                rc = upload(f.indices, std::as_bytes(window.indices()));
                if (rc != Drain::Complete) return rc;
                std::array<void*, 3> data{f.packed.data(), f.indices.data(), dst.data() + i * stride};
                rc = split(kind, data);
                if (rc != Drain::Complete) return rc;
            }
            return Drain::Complete;
        }

        Drain inputs() const {
            std::array<int32_t, TextPlans::max_rows> positions;
            std::array<int64_t, TextPlans::max_rows> slots;
            std::array<float, TextPlans::max_rows * 32> ones;
            ones.fill(1.0f);
            const auto pos = std::span(positions).first(rows);
            const auto kv = std::span(slots).first(rows);
            const auto mask = std::span(owner.mask_).first(rows * attention_capacity);
            prepare_attention(static_cast<int>(step.past), pos, kv, mask);
            auto rc = upload(f.positions, std::as_bytes(pos));
            if (rc == Drain::Complete) rc = upload(f.slots, std::as_bytes(kv));
            if (rc == Drain::Complete) rc = upload(f.mask, std::as_bytes(mask));
            if (rc == Drain::Complete) rc = upload(f.ones, std::as_bytes(std::span(ones).first(rows * 32)));
            return rc == Drain::Complete ? embed(Split::Token, f.residual) : rc;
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
            a[30] = f.mask.data();
            a[38] = f.scratch.data();
            auto rc = mix(Split::AttentionMix);
            if (rc == Drain::Complete) rc = split(Split::Attention, a);
            return rc == Drain::Complete ? feed_forward() : rc;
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
            const auto rc = upload(f.ids, std::as_bytes(region.ids()));
            if (rc != Drain::Complete) return rc;
            std::array<void*, 26> a{};
            a[1] = f.mixed.data();
            a[2] = f.ids.data();
            a[9] = f.coefficients.data();
            a[25] = f.scratch.data();
            return split(Split::Routed, a);
        }
        Drain feed_forward() {
            auto rc = combine(f.scratch.data());
            if (rc == Drain::Complete) rc = mix(Split::FfnMix);
            if (rc != Drain::Complete) return rc;
            std::array<void*, 10> router{};
            router[1] = f.mixed.data();
            router[4] = f.ids.data();
            router[9] = f.coefficients.data();
            rc = split(Split::Router, router);
            if (rc != Drain::Complete) return rc;
            std::array<Pick, 8 * TextPlans::max_rows> picks;
            const auto selected = std::span(picks).first(rows * 8);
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
    DecoderState state_;
    Frame frame_;
    Storage storage_;
    std::vector<uint16_t> mask_;
    size_t next_ = 0;
    bool locked_ = false;
};

} // namespace flm::qwen4::adaptive
