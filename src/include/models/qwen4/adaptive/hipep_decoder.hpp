/// \file hipep_decoder.hpp
/// \brief Connect the serialized text path to one qualified HIP EP context and allocation set.
#pragma once

#include "models/qwen4/adaptive/decoder.hpp"
#include "models/qwen4/adaptive/hipep_program.hpp"
#include "models/qwen4/adaptive/hip_transfers.hpp"
#include "models/qwen4/adaptive/kernels.hpp"
#include "models/qwen4/adaptive/weight_plan.hpp"

namespace flm::qwen4::adaptive {

/// One synchronized copy covers both exports: in the activation frame the
/// coefficients follow the ids in the same allocation, at most one 256-byte
/// alignment gap later. A wider spread is rejected, not read.
inline Drain download_router(HipTransfers& io, std::span<const std::byte> ids,
                             std::span<const std::byte> coefficients, std::span<Pick> picks, std::stop_token stop) {
    constexpr size_t most = 8 * TextPlans::max_rows * sizeof(int32_t);
    if (picks.empty() || picks.size() % 8 || picks.size() > 8 * TextPlans::max_rows ||
        ids.size() != picks.size() * sizeof(int32_t) || coefficients.size() != picks.size() * sizeof(float))
        throw std::invalid_argument("wrong Qwen4 Top-8 readback size");
    const auto begin = reinterpret_cast<uintptr_t>(ids.data());
    const auto at = reinterpret_cast<uintptr_t>(coefficients.data());
    if (at < begin || at - begin < ids.size() || at - begin > ((most + 255) & ~size_t{255}))
        throw std::invalid_argument("Qwen4 Top-8 exports not adjacent");
    const size_t offset = at - begin;
    std::vector<std::byte> host(offset + coefficients.size());
    if (stop.stop_requested()) return Drain::Cancelled;
    const auto rc = io.download(host, ids.data());
    if (rc != Drain::Complete) return rc;
    if (stop.stop_requested()) return Drain::Cancelled;
    for (size_t i = 0; i < picks.size(); ++i) {
        std::memcpy(&picks[i].expert, host.data() + i * sizeof(int32_t), sizeof(int32_t));
        std::memcpy(&picks[i].coefficient, host.data() + offset + i * sizeof(float), sizeof(float));
    }
    return Drain::Complete;
}

/// The owner supplies one immutable generation: leased files, admitted HIP
/// resources and an independently verified context for the same device.
/// No registration, library load, allocator or implicit initialization here.
template<class Transport>
class HipepDecoder {
    using Bytes = std::span<std::byte>;
    using View = std::span<const std::byte>;

    struct Work {
        HipTransfers& io;
        const WeightPlan plan;
        const DeviceBlocks fixed;
        const DeviceRange bank;
        std::span<float> output;
        std::optional<HipepProgram> program;
        std::optional<HipKernels> kernels; // instead of the program's graphs for the splits it handles

        Drain zero(Bytes dst) { return io.zero(dst); }
        Drain copy(Bytes dst, View src) { return io.copy(dst, src); }
        Drain upload(Bytes dst, View src) {
            if (dst.size() != src.size()) throw std::invalid_argument("wrong Qwen4 upload size");
            return io.upload(dst.data(), src);
        }
        Drain prepared(uint64_t offset, View src) { return io.upload(fixed.at(offset, src.size()), src); }
        Drain expert(uint64_t offset, View src) { return io.upload(bank.at(offset, src.size()), src); }

        // Reading a whole layer pays only beside kernels that keep the GPU busy.
        bool looks_ahead(size_t rows) const { return kernels && io.has_side() && rows >= 512; }
        Drain expert_beside(uint64_t offset, View src) { return io.upload_beside(bank.at(offset, src.size()), src); }

        // No hot slots can be published until every load has drained. Use
        // the first MiB of the empty bank to assemble one PLE tile at a time.
        Drain stage(uint64_t offset, View src) {
            if (offset >= kReadBytes || src.size() > kReadBytes - offset)
                throw std::invalid_argument("Qwen4 widening tile exceeded");
            return expert(offset, src);
        }
        Drain widen(PleTile tile, uint64_t offset) {
            const auto n = widen_bytes(tile);
            const auto rc = io.settle();
            if (rc != Drain::Complete) return rc;
            return program->widen(tile, bank.at(0, n), fixed.at(offset, 2 * n));
        }

        const Weights& weights(int layer) const { return plan.weights(layer); }

        Drain run(Split kind, int layer, const TextStep& step, std::span<void*> data) {
            const auto& table = plan.operands();
            const auto weights_of = kind == Split::LongAttention ? Split::Attention : kind; // same weights
            if (const auto it = table.find({weights_of, layer}); it != table.end()) {
                for (const auto& arg : it->second) {
                    if (arg.index >= data.size() || data[arg.index])
                        throw std::logic_error("Qwen4 operand collision");
                    data[arg.index] = (arg.bank ? bank : fixed).at(arg.offset, arg.bytes);
                }
            }
            if (kernels && HipKernels::handles(kind)) return kernels->run(kind, layer, step.input().size(), data);
            const auto rc = io.settle(); // the EP runs on its own stream
            return rc == Drain::Complete ? program->run(kind, layer, step, data) : rc;
        }

        /// FLM's kernels take the routes grouped by the host, HIP EP's graph from the device.
        bool group_routes(std::span<const int32_t> slots) {
            if (kernels) kernels->routes(slots);
            return kernels.has_value();
        }

        Drain read_router(View ids, View coefficients, std::span<Pick> picks, std::stop_token stop) {
            return download_router(io, ids, coefficients, picks, stop);
        }

        Drain read_logits(View src) {
            if (src.size() != output.size_bytes()) throw std::invalid_argument("wrong Qwen4 head size");
            return io.download(std::as_writable_bytes(output), src.data());
        }
    };

public:
    HipepDecoder(TextPlans plans, WeightPlan plan,
                 ReadQueue<Transport>& queue, HipTransfers& io, DeviceBlocks fixed, DeviceRange bank,
                 Bytes arena, Bytes retained, std::span<float> output, const std::optional<KernelBinding>& kernels = {})
        : plans_(plans), queue_(queue), work_{io, std::move(plan), fixed, bank, output, {}, {}},
          decoder_(plans, work_.plan.layout(), queue, work_, arena, retained, work_.plan.capacity()) {
        const DeviceRange state(arena.data(), arena.size());
        io.check_separate(retained);
        io.check_separate(std::as_bytes(output));
        auto devices = fixed.blocks();
        devices.insert(devices.end(), {bank, state});
        if (kernels) {
            devices.push_back(kernels->scratch);
            work_.kernels.emplace(io, *kernels, work_.plan.layout(), plans.rows);
        }
        bool aliased = false;
        for (size_t i = 0; i < devices.size(); ++i) {
            io.check_separate(devices[i]);
            if (devices[i].overlaps(retained) || devices[i].overlaps(std::as_bytes(output)))
                throw std::invalid_argument("Qwen4 host buffers alias device memory");
            for (size_t j = 0; j < i; ++j) aliased = aliased || devices[i].overlaps(devices[j]);
        }
        if (fixed.size() != WeightPlan::bytes(work_.plan.layout(), work_.plan.capacity()) ||
            bank.size() != kHotBankBytes ||
            overlaps_storage(retained.data(), retained.size(), output.data(), output.size_bytes()) ||
            aliased || output.size() != kStoredRows)
            throw std::invalid_argument("wrong or aliased Qwen4 decoder resources");
    }

    /// No code/table publication after a partial load, even on a clean stop.
    Drain prepare(HipepApi api, Condition pressure, std::stop_token stop) {
        if (phase_ != PhaseState::Cold) throw std::logic_error("Qwen4 decoder preparation already attempted");
        if (pressure != Condition::Normal && pressure != Condition::Pressure)
            throw std::invalid_argument("Qwen4 decoder preparation not admitted");
        if (stop.stop_requested()) return Drain::Cancelled;
        phase_ = PhaseState::Locked;
        work_.program.emplace(api, work_.plan.layout(), plans_, stop, work_.plan.capacity(),
                              work_.kernels.has_value());
        const auto rc = settled(work_.plan.prepare(queue_, pressure, stop, work_));
        if (rc != Drain::Complete) return rc;
        if (stop.stop_requested()) return Drain::Cancelled;
        phase_ = PhaseState::Ready;
        return Drain::Complete;
    }

    Drain run(const TextStep& step, Condition pressure, std::stop_token stop) {
        if (phase_ != PhaseState::Ready) throw std::logic_error("Qwen4 decoder not prepared or not drained");
        phase_ = PhaseState::Locked;
        has_logits_ = false;
        const auto rc = settled(decoder_.run(step, pressure, stop));
        if (rc == Drain::Complete || rc == Drain::Cancelled) phase_ = PhaseState::Ready;
        has_logits_ = rc == Drain::Complete && step.logits;
        return rc;
    }

    std::span<const float> logits() const {
        if (phase_ != PhaseState::Ready || !has_logits_) throw std::logic_error("no fresh Qwen4 logits");
        return work_.output;
    }

private:
    enum class PhaseState { Cold, Locked, Ready };
    // A pass may end, or be stopped, with transfers still running.
    Drain settled(Drain rc) {
        return rc == Drain::Uncertain || work_.io.settle() == Drain::Complete ? rc : Drain::Uncertain;
    }
    const TextPlans plans_;
    ReadQueue<Transport>& queue_;
    Work work_;
    SerialDecoder<Transport, Work> decoder_;
    PhaseState phase_ = PhaseState::Cold;
    bool has_logits_ = false;
};

} // namespace flm::qwen4::adaptive
