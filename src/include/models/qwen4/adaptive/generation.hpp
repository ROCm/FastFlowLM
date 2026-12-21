/// \file generation.hpp
/// \brief Bind a previously admitted device reservation to one Windows package generation.
#pragma once

#include "models/qwen4/adaptive/backend.hpp"
#include "models/qwen4/adaptive/direct_reads.hpp"
#include "models/qwen4/adaptive/hipep_decoder.hpp"

namespace flm::qwen4::adaptive {

/// A non-owning view of one reservation, not an allocator or an activation
/// permit. The owner already charged all buffers, including fixed retention.
struct GenerationBinding {
    TextPlans plans;
    Layout layout;
    int device;
    HipepApi ep;
    HipCopyApi hip;
    DeviceRange fixed, bank;
    std::span<std::byte> arena, staging, retained;
    std::span<float> output;
    PhaseEnvelope load, prefill, decode;
    uint64_t age_ms;
    uint32_t read_ms, drain_ms;
    std::stop_token hard_stop;
};

/// Lease owns the module, context, allocations, monitor and reservation.
/// quarantine() must transfer them together to an independent retirement
/// owner without allocating; never release the charge on a failed fence.
template<class Lease, class Package = PackageFiles, class Transport = DirectReads>
class HipepGeneration {
    using Owner = std::unique_ptr<Lease>;
    using Files = std::shared_ptr<const Package>;
    using Path = std::filesystem::path;
    static_assert(noexcept(Lease::quarantine(std::declval<Owner>())));

    static Assessment sample(Lease& lease, const GenerationBinding& b, const PhaseEnvelope& phase) {
        if (b.hard_stop.stop_requested()) return kHardStop;
        const auto [headroom, now] = lease.observe(phase.identity);
        if (b.hard_stop.stop_requested()) return kHardStop;
        // The bounds are for an existing reservation. No new optional slots.
        return assess(phase, headroom, now, b.age_ms, 0);
    }

    static Condition admit(Lease& lease, const GenerationBinding& b, const PhaseEnvelope& phase) {
        const auto a = sample(lease, b, phase);
        if (a.pressure == Condition::Critical) throw TextRefused(a);
        return a.pressure;
    }

    class Stops {
        struct Signal {
            std::stop_source& source;
            void operator()() const noexcept { source.request_stop(); }
        };
        std::stop_source source_;
        std::stop_callback<Signal> request_, hard_;
    public:
        Stops(std::stop_token request, std::stop_token hard)
            : request_(request, Signal{source_}), hard_(hard, Signal{source_}) {}
        std::stop_token token() const { return source_.get_token(); }
    };

    HipepGeneration(Owner lease, Files files, Path folder, std::stop_token stop)
        : lease_(std::move(lease)), binding_(lease_->binding), files_(std::move(files)),
          folder_(std::move(folder)), queue_(files_, binding_.read_ms, binding_.drain_ms),
          io_(binding_.hip, binding_.device, binding_.staging),
          decoder_(binding_.plans, binding_.layout, files_->directory(stop), queue_, io_, binding_.fixed,
                   binding_.bank, binding_.arena, binding_.retained, binding_.output) {}

    // Set the latch before entering code that could throw after a submission.
    Drain tracked(auto&& operation) {
        if (pending_) throw std::logic_error("Qwen4 generation not drained");
        pending_ = true;
        const auto rc = operation();
        if (rc == Drain::Complete || rc == Drain::Cancelled) pending_ = false;
        return rc;
    }

public:
    static std::unique_ptr<HipepGeneration> open(Owner lease, Files files, Path folder, std::stop_token request) {
        if (!lease || !files || folder.empty()) throw std::invalid_argument("missing Qwen4 generation");
        const auto& b = lease->binding;
        if (!b.plans.valid() || !b.hard_stop.stop_possible() || !b.age_ms ||
            !b.load.identity || !b.prefill.identity || !b.decode.identity ||
            b.load.identity == b.prefill.identity || b.load.identity == b.decode.identity ||
            b.prefill.identity == b.decode.identity)
            throw std::invalid_argument("invalid Qwen4 phase binding");
        Stops stops(request, b.hard_stop);
        const auto stop = stops.token();
        check_text_stop(request, b.hard_stop.stop_requested());
        // Later mandatory phases must be independently covered before
        // opening the read ring. Recheck each again on the actual turn.
        admit(*lease, b, b.load);
        admit(*lease, b, b.prefill);
        admit(*lease, b, b.decode);
        files->check_current(folder);
        check_text_stop(request, b.hard_stop.stop_requested());
        // No HIP submission in the constructor. From here on, even a throw
        // during preparation is covered by the final owner's destructor.
        std::unique_ptr<HipepGeneration> result(
            new HipepGeneration(std::move(lease), std::move(files), std::move(folder), stop));
        const auto pressure = admit(*result->lease_, result->binding_, result->binding_.load);
        const auto rc = result->tracked([&] {
            return result->decoder_.prepare(result->binding_.ep, pressure, stop);
        });
        if (rc == Drain::Uncertain) throw std::runtime_error("Qwen4 preparation not drained");
        check_text_stop(request, b.hard_stop.stop_requested());
        if (rc != Drain::Complete) throw TextRefused(kHardStop);
        result->check_current();
        check_text_stop(request, b.hard_stop.stop_requested());
        return result;
    }

    ~HipepGeneration() {
        if (pending_) Lease::quarantine(std::move(lease_));
    }
    HipepGeneration(const HipepGeneration&) = delete;
    HipepGeneration& operator=(const HipepGeneration&) = delete;

private:
    template<class, class> friend class TextBackend;

    const Package& package() const { return *files_; }
    bool hard_stopped() const { return binding_.hard_stop.stop_requested(); }
    TextPlans plans() const { return binding_.plans; }
    void check_current() const { files_->check_current(folder_); }
    Assessment check(Phase phase) const {
        if (pending_ || (phase != Phase::Prefill && phase != Phase::Decode))
            return {Condition::Critical, Refusal::Identity, {}, 0, 0};
        return sample(*lease_, binding_, phase == Phase::Prefill ? binding_.prefill : binding_.decode);
    }
    Drain run(const TextStep& step, Condition pressure, std::stop_token request) {
        Stops stops(request, binding_.hard_stop);
        return tracked([&] { return decoder_.run(step, pressure, stops.token()); });
    }
    std::span<const float> logits() const { return decoder_.logits(); }

    Owner lease_;
    const GenerationBinding binding_;
    const Files files_;
    const Path folder_;
    ReadQueue<Transport> queue_;
    HipTransfers io_;
    HipepDecoder<Transport> decoder_;
    bool pending_ = false;
};

} // namespace flm::qwen4::adaptive
