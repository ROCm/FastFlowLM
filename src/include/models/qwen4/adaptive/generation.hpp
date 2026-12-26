/// \file generation.hpp
/// \brief Bind one HIP EP session and its fixed buffers to one Windows package generation.
#pragma once

#include "models/qwen4/adaptive/backend.hpp"
#include "models/qwen4/adaptive/direct_reads.hpp"
#include "models/qwen4/adaptive/hipep_decoder.hpp"

#include <atomic>

namespace flm::qwen4::adaptive {

/// What one loaded generation is built for. The product loads the default;
/// other values are for qualification only.
struct GenerationConfig {
    TextPlans plans{1, 2, 3, 4, 33};
    size_t capacity = attention_capacity;
    Layout layout = Layout::D1io;
    bool kernels = false; // FLM's own kernels for the splits HipKernels handles
};

/// A non-owning view of the lease's buffers. No expert is kept in host memory.
struct DecoderBinding {
    TextPlans plans;
    int device;
    HipepApi ep;
    HipCopyApi hip;
    DeviceBlocks fixed;
    DeviceRange bank;
    std::span<std::byte> arena, staging;
    std::span<float> output;
    uint32_t read_ms, drain_ms;
    std::optional<KernelBinding> kernels{};
};

/// Lease owns the module, context and allocations. quiescent() must prove all
/// device users drained. release() must be restartable and must not report
/// success until teardown is confirmed.
template<class Lease, class Package = PackageFiles, class Transport = DirectReads, class Plan = WeightPlan>
class HipepGeneration {
    using Files = std::shared_ptr<const Package>;
    static_assert(noexcept(std::declval<Lease&>().quiescent()) && noexcept(std::declval<Lease&>().release()));

    // The dedicated server loads one generation. Take the slot before
    // acquisition; even a failed open may leave device work behind. Keep the
    // ring and files with the lease, not just the device pointers.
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

    // Work that nobody could stop is not started.
    static bool halted(const std::stop_token& hard) {
        return !hard.stop_possible() || hard.stop_requested();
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

    HipepGeneration(Owner owner, const DecoderBinding& binding, std::stop_token hard, Plan&& plan)
        : owner_(std::move(owner)), binding_(binding), hard_(std::move(hard)),
          io_(binding_.hip, binding_.device, binding_.staging),
          decoder_(binding_.plans, std::move(plan), *owner_->reads, io_,
                   binding_.fixed, binding_.bank, binding_.arena, {}, binding_.output, binding_.kernels) {}

    // Set the latch before entering code that could throw after a submission.
    Drain tracked(auto&& operation) {
        if (owner_->pending) throw std::logic_error("Qwen4 generation not drained");
        owner_->pending = true;
        const auto rc = operation();
        if (rc == Drain::Complete || rc == Drain::Cancelled) owner_->pending = false;
        return rc;
    }

    static Owner claim(Files files) {
        if (!files) throw std::invalid_argument("missing Qwen4 generation");
        auto fresh = std::make_unique<Hold>();
        if (occupied_.test_and_set()) throw std::logic_error("Qwen4 generation already held");
        Owner owner(fresh.release());
        owner->files = std::move(files);
        return owner;
    }

    static Plan preflight(const Package& files, GenerationConfig config, std::stop_token stop, const auto& check) {
        check();
        try {
            Plan plan(files.directory(stop), config.layout, config.capacity);
            check();
            return plan;
        } catch (const std::runtime_error&) {
            check(); // the directory reader reports a stop as its own error
            throw;
        }
    }

public:
    /// Nothing is acquired for a refused package. Any failure after acquire()
    /// goes through release; an unconfirmed one keeps the slot, so this
    /// process cannot load again.
    static std::unique_ptr<HipepGeneration> open(Files files, std::stop_token hard, auto&& acquire,
                                                 GenerationConfig config = {}) {
        const auto check = [&] { check_text_stop({}, halted(hard)); };
        check();
        auto owner = claim(std::move(files));
        auto plan = preflight(*owner->files, config, hard, check);
        owner->lease = acquire();
        if (!owner->lease) throw std::invalid_argument("missing Qwen4 lease");
        check();
        const auto b = owner->lease->bind(hard);
        check();
        owner->reads.emplace(owner->files, b.read_ms, b.drain_ms);
        // No HIP submission in the constructor. From here on, even a throw
        // during preparation is covered by the final owner's destructor.
        std::unique_ptr<HipepGeneration> result(new HipepGeneration(std::move(owner), b, hard, std::move(plan)));
        const auto rc = result->tracked([&] {
            return result->decoder_.prepare(result->binding_.ep, Condition::Normal, hard);
        });
        if (rc == Drain::Uncertain) throw std::runtime_error("Qwen4 preparation not drained");
        check();
        if (rc != Drain::Complete) throw TextStopped();
        return result;
    }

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
    bool hard_stopped() const { return halted(hard_); }
    TextPlans plans() const { return binding_.plans; }
    Drain run(const TextStep& step, std::stop_token request) {
        Stops stops(request, hard_);
        return tracked([&] { return decoder_.run(step, Condition::Normal, stops.token()); });
    }
    std::span<const float> logits() const { return decoder_.logits(); }

    // Destroy last: the decoder and all borrowed views are gone before the
    // owner can be published to an independent retirement thread.
    Owner owner_;
    const DecoderBinding binding_;
    const std::stop_token hard_;
    HipTransfers io_;
    HipepDecoder<Transport> decoder_;
};

} // namespace flm::qwen4::adaptive
