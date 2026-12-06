// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file image/npu/vision_lane.hpp
/// \brief One worker thread that runs the tower's device dispatches in order, so
///        the calling thread can do host work while the NPU is busy.
///
/// Plain C++ threading (std::thread, mutex, condition_variable, packaged_task):
/// no affinity, no OpenMP and nothing platform specific. Jobs run strictly in
/// submission order, one at a time, which is also all the NPU does with them, and
/// which is what makes the staging-slot discipline in `mm_op` sufficient: a slot
/// is touched by the host only while no job on it is queued or running.
///
/// Lifetime: the owner must not destroy the lane (or anything a queued job
/// touches) with jobs outstanding. The tower guarantees that by draining every
/// future it holds before leaving a streamed stretch, exception or not.
#ifndef __MINICPM_V_4_7_Q80_NPU_VISION_LANE_HPP__
#define __MINICPM_V_4_7_Q80_NPU_VISION_LANE_HPP__

#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <thread>

namespace mcv_q80_npu {

class dispatch_lane {
public:
    dispatch_lane() = default;
    dispatch_lane(const dispatch_lane&) = delete;
    dispatch_lane& operator=(const dispatch_lane&) = delete;

    ~dispatch_lane() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
        {
            std::lock_guard<std::mutex> lk(cmu_);
            cstop_ = true;
        }
        ccv_.notify_all();
        if (cth_.joinable()) cth_.join();
    }

    /// Queue `fn`; the future carries its exception, if any. The worker thread is
    /// started on first use, so a process that never streams never has one.
    std::future<void> submit(std::function<void()> fn) {
        std::packaged_task<void()> task(std::move(fn));
        std::future<void> f = task.get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!th_.joinable()) th_ = std::thread([this] { _loop(); });
            q_.push_back(std::move(task));
        }
        cv_.notify_one();
        return f;
    }

    /// Queue a job in two parts: `start` issues a dispatch on the worker thread and returns its wait, which a second
    /// thread runs. The worker can then issue the next queued job while this one is still on the device (at most
    /// kInFlight issued and not yet waited). Waits run in issue order; the future is ready when the wait returns.
    std::future<void> submit_split(std::function<std::function<void()>()> start) {
        auto pr = std::make_shared<std::promise<void>>();
        std::future<void> f = pr->get_future();
        submit([this, start = std::move(start), pr] { _issue(start, pr); });
        return f;
    }

private:
    static constexpr int kInFlight = 2;

    struct issued {
        std::function<void()>              wait;
        std::shared_ptr<std::promise<void>> pr;
    };

    void _issue(const std::function<std::function<void()>()>& start, const std::shared_ptr<std::promise<void>>& pr) {
        {
            std::unique_lock<std::mutex> lk(cmu_);
            if (!cth_.joinable()) cth_ = std::thread([this] { _wait_loop(); });
            ccv_.wait(lk, [this] { return in_flight_ < kInFlight; });
            in_flight_++;
        }
        std::function<void()> wait;
        try {
            wait = start();
        } catch (...) {
            pr->set_exception(std::current_exception());
            {
                std::lock_guard<std::mutex> lk(cmu_);
                in_flight_--;
            }
            ccv_.notify_all();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(cmu_);
            cq_.push_back({std::move(wait), pr});
        }
        ccv_.notify_all();
    }

    void _wait_loop() {
        for (;;) {
            issued job;
            {
                std::unique_lock<std::mutex> lk(cmu_);
                ccv_.wait(lk, [this] { return cstop_ || !cq_.empty(); });
                if (cq_.empty()) return;
                job = std::move(cq_.front());
                cq_.pop_front();
            }
            try {
                if (job.wait) job.wait();
                job.pr->set_value();
            } catch (...) {
                job.pr->set_exception(std::current_exception());
            }
            {
                std::lock_guard<std::mutex> lk(cmu_);
                in_flight_--;
            }
            ccv_.notify_all();
        }
    }

    void _loop() {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !q_.empty(); });
                if (q_.empty()) return;   // stop_ and drained
                task = std::move(q_.front());
                q_.pop_front();
            }
            task();
        }
    }

    std::mutex                           mu_;
    std::condition_variable              cv_;
    std::deque<std::packaged_task<void()>> q_;
    std::thread                          th_;
    bool                                 stop_ = false;

    std::mutex                           cmu_;
    std::condition_variable              ccv_;
    std::deque<issued>                   cq_;
    std::thread                          cth_;
    int                                  in_flight_ = 0;
    bool                                 cstop_ = false;
};

}  // namespace mcv_q80_npu

#endif  // __MINICPM_V_4_7_Q80_NPU_VISION_LANE_HPP__
