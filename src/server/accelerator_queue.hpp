/// \file accelerator_queue.hpp
/// \brief Bounded admission for the two resident chat engines and exclusive model operations.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <list>
#include <mutex>
#include <utility>

class AcceleratorRequestCoordinator final {
public:
    enum class Target : unsigned { npu = 1, gpu = 2, exclusive = 3 };
    enum class Admission { run_now, queued, queue_full };
    struct Status { unsigned active; std::size_t queued; };
    struct BusyState {
        bool npu = false;
        bool gpu = false;
        bool exclusive = false;
        unsigned active = 0;
        std::size_t queued = 0;
    };
    using Task = std::function<void()>;
    using Scheduler = std::function<void(Task)>;
    using Classify = std::function<Target()>;
    using Run = std::function<void(Target, bool deferred)>;

    explicit AcceleratorRequestCoordinator(Scheduler handoff, std::size_t capacity = 10)
        : handoff_(std::move(handoff)), capacity_(capacity) {}

    Admission admit(const void* key, Classify classify, Run run) {
        Target target;
        {
            std::lock_guard lock(mutex_);
            // blocked_ includes all older waiters. In particular, never look up a
            // resident during an exclusive turn (it may be replacing that record).
            target = blocked_ == both ? Target::exclusive : classify_or_exclusive(classify);
            if (blocked_ & mask(target)) {
                if (pending_.size() >= capacity_) return Admission::queue_full;
                pending_.push_back({key, std::move(classify), std::move(run)});
                blocked_ |= mask(target);
                return Admission::queued;
            }
            reserve(target);
        }
        run(target, false);
        return Admission::run_now;
    }

    // Called once, after the task has stopped using its engine, including on unwind.
    void complete(Target target) { dispatch(target, nullptr); }
    /// Acquire an immediate exclusive turn only when completely idle with no pending waiters.
    /// Never enqueues or overtakes waiters; caller must call complete(Target::exclusive) if true.
    bool try_acquire_exclusive() {
        std::lock_guard lock(mutex_);
        if (occupied_ != 0 || blocked_ != 0 || !pending_.empty()) return false;
        reserve(Target::exclusive);
        return true;
    }
    // A pending socket has no lease. Cancellation of an active socket signals its
    // generator but does not make its device available to another request.
    void cancel(const void* key) { dispatch(Target::exclusive, key); }

    void set_capacity(std::size_t capacity) {
        std::lock_guard lock(mutex_);
        capacity_ = capacity;
    }
    std::size_t capacity() const {
        std::lock_guard lock(mutex_);
        return capacity_;
    }
    Status status() const {
        std::lock_guard lock(mutex_);
        return {active_, pending_.size()};
    }
    BusyState busy_state() const {
        std::lock_guard lock(mutex_);
        return {
            (blocked_ & mask(Target::npu)) != 0,
            (blocked_ & mask(Target::gpu)) != 0,
            occupied_ == both || (!pending_.empty() && blocked_ == both),
            active_,
            pending_.size(),
        };
    }

private:
    struct Waiting { const void* key; Classify classify; Run run; };
    struct Grant { Target target; Run run; };
    static constexpr unsigned mask(Target target) { return static_cast<unsigned>(target); }
    static constexpr unsigned both = static_cast<unsigned>(Target::exclusive);

    // A catalog lookup only establishes eligibility for the parallel fast path.
    // The exclusive handler owns the normal validation and error response.
    static Target classify_or_exclusive(const Classify& classify) noexcept {
        try { return classify(); }
        catch (...) { return Target::exclusive; }
    }

    void reserve(Target target) {
        occupied_ |= mask(target);
        blocked_ |= mask(target);
        ++active_;
    }

    void dispatch(Target completed, const void* cancelled) {
        std::array<Grant, 2> ready{};
        std::size_t count = 0;
        {
            std::lock_guard lock(mutex_);
            if (cancelled) {
                auto it = std::find_if(pending_.begin(), pending_.end(),
                    [&](const Waiting& w) { return w.key == cancelled; });
                if (it == pending_.end()) return;
                pending_.erase(it);
            } else {
                occupied_ &= ~mask(completed);
                --active_;
            }
            blocked_ = occupied_;
            for (auto it = pending_.begin(); it != pending_.end() && blocked_ != both;) {
                // Re-resolve against today's records; a preceding exclusive turn
                // may have evicted even a model that was warm when it arrived.
                const Target target = classify_or_exclusive(it->classify);
                if (blocked_ & mask(target)) {
                    blocked_ |= mask(target);
                    ++it;
                } else {
                    reserve(target);
                    ready[count++] = {target, std::move(it->run)};
                    it = pending_.erase(it);
                }
            }
        }
        // The affected devices are reserved throughout their queued handoff.
        for (std::size_t i = 0; i < count; ++i) {
            handoff_([grant = std::move(ready[i])] { grant.run(grant.target, true); });
        }
    }

    Scheduler handoff_;
    mutable std::mutex mutex_;
    std::list<Waiting> pending_;
    std::size_t capacity_;
    unsigned occupied_ = 0, blocked_ = 0, active_ = 0;
};
