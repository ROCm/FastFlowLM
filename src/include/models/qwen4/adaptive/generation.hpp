/// \file generation.hpp
/// \brief Bind a previously admitted device reservation to one Windows package generation.
#pragma once

#include "models/qwen4/adaptive/backend.hpp"
#include "models/qwen4/adaptive/direct_reads.hpp"
#include "models/qwen4/adaptive/hipep_decoder.hpp"
#include "models/qwen4/adaptive/reservation.hpp"

#include <atomic>

namespace flm::qwen4::adaptive {

/// A non-owning view of one reservation, not an allocator or an activation
/// permit. The owner already charged all buffers, including fixed retention.
template<class Reservation>
struct DecoderBinding {
    TextPlans plans;
    Layout layout;
    int device;
    HipepApi ep;
    HipCopyApi hip;
    DeviceRange fixed, bank;
    std::span<std::byte> arena, staging, retained;
    std::span<float> output;
    Reservation reservation;
    uint32_t read_ms, drain_ms;
    std::stop_token hard_stop;
};
using GenerationBinding = DecoderBinding<FixedReservation>;

/// Lease owns the module, context, allocations, monitor and reservation.
/// quiescent() must prove all device users drained. release() must be
/// restartable and retain outstanding charges until teardown is confirmed.
template<class Lease, class Package = PackageFiles, class Transport = DirectReads, class Binding = GenerationBinding,
         class Plan = WeightPlan>
class HipepGeneration {
    using Files = std::shared_ptr<const Package>;
    using Path = std::filesystem::path;
    static_assert(noexcept(std::declval<Lease&>().quiescent()) && noexcept(std::declval<Lease&>().release()));

    // The dedicated server admits one generation. Reserve the slot before
    // acquisition; even a failed open may leave a charge. Keep the ring and
    // files with the lease, not just the device pointers, through retirement.
    struct Hold {
        Files files;
        std::unique_ptr<Lease> lease;
        std::optional<ReadQueue<Transport>> reads;
        bool pending = false;

        bool release() noexcept {
            reads.reset();
            return !lease || lease->release();
        }
    };
    inline static std::atomic_flag occupied_;
    // No static destructor: an unresolved owner must survive until process
    // exit, not be torn down by a timeout, a late callback or CRT shutdown.
    inline static std::atomic<Hold*> quarantine_{nullptr};
    struct Finish {
        bool operator()(Hold* held) const noexcept {
            if (held->pending || !held->release()) {
                quarantine_.store(held);
                return false;
            }
            delete held;
            occupied_.clear();
            return true;
        }
    };
    using Owner = std::unique_ptr<Hold, Finish>;

    // A monitor that disappeared without signalling is not a safe sample.
    static bool halted(const std::stop_token& hard) {
        return !hard.stop_possible() || hard.stop_requested();
    }

    static Assessment sample(Lease& lease, const Binding& b, Stage stage) {
        if (halted(b.hard_stop)) return kHardStop;
        const auto result = [&] {
            if constexpr (std::is_same_v<Binding, GenerationBinding>)
                return b.reservation.recheck(stage, lease.observe(stage));
            else
                return lease.assess(stage);
        }();
        if (halted(b.hard_stop)) return kHardStop;
        return result;
    }

    static Condition admit(Lease& lease, const Binding& b, Stage stage) {
        const auto a = sample(lease, b, stage);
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

    HipepGeneration(Owner owner, const Binding& binding, Path folder, Plan&& plan)
        : owner_(std::move(owner)), binding_(binding), folder_(std::move(folder)),
          io_(binding_.hip, binding_.device, binding_.staging),
          decoder_(binding_.plans, std::move(plan), *owner_->reads, io_,
                   binding_.fixed, binding_.bank, binding_.arena, binding_.retained, binding_.output) {}

    // Set the latch before entering code that could throw after a submission.
    Drain tracked(auto&& operation) {
        if (owner_->pending) throw std::logic_error("Qwen4 generation not drained");
        owner_->pending = true;
        const auto rc = operation();
        if (rc == Drain::Complete || rc == Drain::Cancelled) owner_->pending = false;
        return rc;
    }

    static Owner claim(Files files, const Path& folder) {
        if (!files || folder.empty()) throw std::invalid_argument("missing Qwen4 generation");
        auto fresh = std::make_unique<Hold>();
        if (occupied_.test_and_set()) throw std::logic_error("Qwen4 generation already held");
        Owner owner(fresh.release());
        owner->files = std::move(files);
        owner->files->check_current(folder);
        return owner;
    }

    static Plan preflight(const Package& files, const Path& folder, Layout layout,
                          std::stop_token stop, const auto& check) {
        check();
        try {
            Plan plan(files.directory(stop), layout);
            files.check_current(folder);
            check();
            return plan;
        } catch (const std::runtime_error&) {
            // The directory reader sees only the combined stop token.
            check();
            throw;
        }
    }

    static std::unique_ptr<HipepGeneration> prepare(Owner owner, const Binding& b, Path folder, Plan&& plan,
                                                     std::stop_token stop, const auto& check) {
        FixedReservation::require_all([&](Stage stage) { return sample(*owner->lease, b, stage); });
        owner->files->check_current(folder);
        check();
        owner->reads.emplace(owner->files, b.read_ms, b.drain_ms);
        // No HIP submission in the constructor. From here on, even a throw
        // during preparation is covered by the final owner's destructor.
        std::unique_ptr<HipepGeneration> result(
            new HipepGeneration(std::move(owner), b, std::move(folder), std::move(plan)));
        const auto pressure = admit(*result->owner_->lease, result->binding_, Stage::Load);
        const auto rc = result->tracked([&] {
            return result->decoder_.prepare(result->binding_.ep, pressure, stop);
        });
        if (rc == Drain::Uncertain) throw std::runtime_error("Qwen4 preparation not drained");
        check();
        if (rc != Drain::Complete) throw TextRefused(kHardStop);
        result->check_current();
        check();
        return result;
    }

public:
    // observe must not initialize HIP. acquire must honor the combined
    // stop, return a charged lease or leave no outstanding work or charges
    // on failure. The arithmetic here is not evidence of a driver bound.
    static std::unique_ptr<HipepGeneration> open(Initialization initial, auto&& observe, auto&& acquire,
                                                 Files files, Path folder, std::stop_token request) {
        const auto check = [&] { check_text_stop(request, halted(initial.hard_stop)); };
        check();
        auto owner = claim(std::move(files), folder);
        Stops stops(request, initial.hard_stop);
        const auto stop = stops.token();
        check();
        const auto admitted_at = [&] {
            const Initialization::Sample sample = observe();
            check();
            initial.require(sample);
            check();
            return sample.now_ms;
        };
        admitted_at();
        auto plan = preflight(*owner->files, folder, initial.layout, stop, check);
        // Header verification can outlive the first sample's freshness bound.
        const auto before = admitted_at();
        try {
            owner->lease = acquire(stop);
        } catch (const TextCancelled&) {
            // Acquisition sees a combined token. Only the original sources
            // can distinguish a client cancellation from a mandatory stop.
            if (!request.stop_requested() || halted(initial.hard_stop)) throw TextRefused(kHardStop);
            throw;
        }
        check();
        if (!owner->lease) throw std::invalid_argument("missing Qwen4 lease");
        // The exclusive hold already owns the session. Even a partial device
        // allocation in bind() now passes through release/quarantine.
        const auto b = owner->lease->bind(initial, before, stop);
        check();
        if (b.hard_stop != initial.hard_stop || b.plans.generation != initial.application.identity ||
            b.layout != initial.layout || !b.reservation.matches(b, before))
            throw std::invalid_argument("invalid Qwen4 reservation binding");
        return prepare(std::move(owner), b, std::move(folder), std::move(plan), stop, check);
    }

#ifdef FLM_ADAPTIVE_STRIX_EXPERIMENT
    // The local supervised Q31 executable has no production reservation.
    // It still claims the same lifetime owner before touching the device.
    static std::unique_ptr<HipepGeneration> open_isolated(Files files, Path folder, std::stop_token hard,
                                                          auto&& acquire)
        requires (!std::is_same_v<Binding, GenerationBinding>) {
        const auto check = [&] { check_text_stop({}, halted(hard)); };
        check();
        auto owner = claim(std::move(files), folder);
        auto plan = preflight(*owner->files, folder, Layout::D1io, hard, check);
        owner->lease = acquire();
        if (!owner->lease) throw std::invalid_argument("missing isolated Qwen4 lease");
        check();
        const auto b = owner->lease->bind(hard);
        if (b.hard_stop != hard || b.layout != Layout::D1io || !b.retained.empty())
            throw std::invalid_argument("invalid isolated Qwen4 binding");
        return prepare(std::move(owner), b, std::move(folder), std::move(plan), hard, check);
    }
#endif

    /// One bounded attempt by the teardown owner, never a retry of a turn.
    /// No release until both readers and device users have independently drained.
    static bool try_retire() noexcept {
        auto* held = quarantine_.exchange(nullptr);
        if (!held) return false;
        if (held->pending && held->reads->drain_for_teardown() && held->lease->quiescent())
            held->pending = false;
        return Finish{}(held);
    }
    static bool quarantined() noexcept { return quarantine_.load() != nullptr; }
    HipepGeneration(const HipepGeneration&) = delete;
    HipepGeneration& operator=(const HipepGeneration&) = delete;

private:
    template<class, class> friend class TextBackend;
    friend class TextFrontend<HipepGeneration>;

    const Package& package() const { return *owner_->files; }
    bool hard_stopped() const { return halted(binding_.hard_stop); }
    TextPlans plans() const { return binding_.plans; }
    void check_current() const { owner_->files->check_current(folder_); }
    Assessment check(Phase phase) const {
        if (owner_->pending || (phase != Phase::Prefill && phase != Phase::Decode))
            return {Condition::Critical, Refusal::Identity, {}, 0, 0};
        return sample(*owner_->lease, binding_, phase == Phase::Prefill ? Stage::Prefill : Stage::Decode);
    }
    Drain run(const TextStep& step, Condition pressure, std::stop_token request) {
        Stops stops(request, binding_.hard_stop);
        return tracked([&] { return decoder_.run(step, pressure, stops.token()); });
    }
    std::span<const float> logits() const { return decoder_.logits(); }

    // Destroy last: the decoder and all borrowed views are gone before the
    // owner can be published to an independent retirement thread.
    Owner owner_;
    const Binding binding_;
    const Path folder_;
    HipTransfers io_;
    HipepDecoder<Transport> decoder_;
};

} // namespace flm::qwen4::adaptive
