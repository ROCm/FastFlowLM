/// \file accelerator_queue.hpp
/// \brief Bounded admission for the two resident chat engines and exclusive model operations.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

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
    /// \brief the device a request may share with others of its kind (a batch), or none
    using ClassifyShared = std::function<std::optional<Target>()>;
    using RunShared = std::function<void(Target, bool deferred, bool shared)>;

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
                pending_.push_back({key, std::move(classify), std::move(run), {}, {}});
                blocked_ |= mask(target);
                waiting_on_ |= mask(target);
                return Admission::queued;
            }
            reserve(target);
        }
        run(target, false);
        return Admission::run_now;
    }

    /// \brief admit() for a request that may share its device with others that also may (FLM_MINICPM_V_BATCH)
    /// \note A shared lease is like a reader's lock: while one is held on a device, more requests that classify_shared
    ///       to that device join it, up to the shared limit, unless an older waiter needs the device (FIFO). Anything
    ///       else waits until the last shared holder completes. When classify_shared gives none, this is admit().
    ///       run(target, deferred, shared); a shared holder calls complete_shared(target), others complete(target).
    Admission admit_shared(const void* key, ClassifyShared classify_shared, Classify classify, RunShared run) {
        Target target;
        bool shared = false;
        {
            std::lock_guard lock(mutex_);
            const std::optional<Target> shared_target =
                blocked_ == both ? std::nullopt : classify_shared_or_none(classify_shared);
            if (shared_target) {
                target = *shared_target;
                if (!try_share(target)) {
                    if (pending_.size() >= capacity_) return Admission::queue_full;
                    pending_.push_back({key, std::move(classify), {}, std::move(classify_shared), std::move(run)});
                    blocked_ |= mask(target);
                    waiting_on_ |= mask(target);
                    return Admission::queued;
                }
                shared = true;
            } else {
                target = blocked_ == both ? Target::exclusive : classify_or_exclusive(classify);
                if (blocked_ & mask(target)) {
                    if (pending_.size() >= capacity_) return Admission::queue_full;
                    pending_.push_back({key, std::move(classify), {}, std::move(classify_shared), std::move(run)});
                    blocked_ |= mask(target);
                    waiting_on_ |= mask(target);
                    return Admission::queued;
                }
                reserve(target);
            }
        }
        run(target, false, shared);
        return Admission::run_now;
    }
    /// \brief how many requests one shared lease may hold at once
    void set_shared_limit(unsigned limit) {
        std::lock_guard lock(mutex_);
        shared_limit_ = limit;
    }

    // Called once, after the task has stopped using its engine, including on unwind.
    void complete(Target target) { dispatch(target, nullptr); }
    /// \brief complete() for a shared holder: the device frees when the last one completes
    void complete_shared(Target target) { dispatch(target, nullptr, true); }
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
    struct Waiting { const void* key; Classify classify; Run run; ClassifyShared classify_shared; RunShared run_shared; };
    struct Grant { Target target; Run run; RunShared run_shared; bool shared = false; };
    static constexpr unsigned mask(Target target) { return static_cast<unsigned>(target); }
    static constexpr unsigned both = static_cast<unsigned>(Target::exclusive);

    // A catalog lookup only establishes eligibility for the parallel fast path.
    // The exclusive handler owns the normal validation and error response.
    static Target classify_or_exclusive(const Classify& classify) noexcept {
        try { return classify(); }
        catch (...) { return Target::exclusive; }
    }

    static std::optional<Target> classify_shared_or_none(const ClassifyShared& classify) noexcept {
        if (!classify) return std::nullopt;
        try {
            const std::optional<Target> target = classify();
            if (target && (*target == Target::npu || *target == Target::gpu)) return target;
        } catch (...) {}
        return std::nullopt;
    }

    // Join the device's shared lease, or open one on a free device. Not past an older waiter for the device.
    bool try_share(Target target) {
        if (shared_on_ == mask(target)) {
            if (shared_count_ >= shared_limit_ || (waiting_on_ & mask(target))) return false;
            ++shared_count_;
            ++active_;
            return true;
        }
        if (blocked_ & mask(target)) return false;
        reserve(target);
        shared_on_ = mask(target);
        shared_count_ = 1;
        return true;
    }

    void reserve(Target target) {
        occupied_ |= mask(target);
        blocked_ |= mask(target);
        ++active_;
    }

    void dispatch(Target completed, const void* cancelled, bool shared = false) {
        std::vector<Grant> ready;
        {
            std::lock_guard lock(mutex_);
            if (cancelled) {
                auto it = std::find_if(pending_.begin(), pending_.end(),
                    [&](const Waiting& w) { return w.key == cancelled; });
                if (it == pending_.end()) return;
                pending_.erase(it);
            } else if (shared) {
                --active_;
                if (--shared_count_ == 0) {
                    shared_on_ = 0;
                    occupied_ &= ~mask(completed);
                }
            } else {
                occupied_ &= ~mask(completed);
                --active_;
            }
            blocked_ = occupied_;
            waiting_on_ = 0;
            auto it = pending_.begin();
            for (; it != pending_.end() && blocked_ != both;) {
                const std::optional<Target> shared_target = classify_shared_or_none(it->classify_shared);
                if (shared_target) {
                    if (try_share(*shared_target)) {
                        ready.push_back({*shared_target, {}, std::move(it->run_shared), true});
                        it = pending_.erase(it);
                    } else {
                        blocked_ |= mask(*shared_target);
                        waiting_on_ |= mask(*shared_target);
                        ++it;
                    }
                    continue;
                }
                // Re-resolve against today's records; a preceding exclusive turn
                // may have evicted even a model that was warm when it arrived.
                const Target target = classify_or_exclusive(it->classify);
                if (blocked_ & mask(target)) {
                    blocked_ |= mask(target);
                    waiting_on_ |= mask(target);
                    ++it;
                } else {
                    reserve(target);
                    ready.push_back({target, std::move(it->run), std::move(it->run_shared), false});
                    it = pending_.erase(it);
                }
            }
            // the rest were not looked at: they may want any device
            if (it != pending_.end()) waiting_on_ = both;
        }
        // The affected devices are reserved throughout their queued handoff.
        for (Grant& grant : ready) {
            handoff_([grant = std::move(grant)] {
                if (grant.run) grant.run(grant.target, true);
                else grant.run_shared(grant.target, true, grant.shared);
            });
        }
    }

    Scheduler handoff_;
    mutable std::mutex mutex_;
    std::list<Waiting> pending_;
    std::size_t capacity_;
    unsigned occupied_ = 0, blocked_ = 0, active_ = 0;
    unsigned waiting_on_ = 0;        ///< devices an older waiter needs: a shared lease takes no one past it
    unsigned shared_on_ = 0;         ///< the device a shared lease holds, or 0
    unsigned shared_count_ = 0, shared_limit_ = 1;
};
