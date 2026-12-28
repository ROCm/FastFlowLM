// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_pool.hpp
/// \brief the threads of the host steps of a prefill pass, which sleep when idle (a copy of minicpm5_moe_npu's
///        host_pool: inline code is not shared across engines)
/// \note Not OpenMP: libgomp's default team keeps spinning for a while after each region, and in both prefill and decode
///       every region is followed by an NPU run: the spinning cores starve the threads that feed the NPU (the command
///       writers, the driver), burn power during decode (issue #1732), and slow the host steps around the runs too (2K
///       prefill 5.43 s with the default policy, 3.86 s with OMP_WAIT_POLICY=passive). The policy is read at process
///       start, before this library loads, so it cannot be set from here. Single-token decode and verify passes call
///       run() with a small max_threads cap (4) so only those few workers wake, without keeping an OpenMP team spinning.
///       Results depend on the thread count at the rounding level (-ffast-math: vector and scalar tails of a part
///       round differently), as with OpenMP's static schedule.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace q4m {

/// \brief threads of the pool: OpenMP's default (FLM_PREFILL_THREADS overrides)
inline int pool_threads() {
    static const int nt = [] {
#ifdef _OPENMP
        int n = omp_get_max_threads();
#else
        int n = (int)std::thread::hardware_concurrency();
#endif
        if (const char* env = std::getenv("FLM_PREFILL_THREADS")) {
            const int v = std::atoi(env);
            if (v > 0) n = v;
        }
        return n < 1 ? 1 : n;
    }();
    return nt;
}

/// \brief fan-out of the pool's wake tree (Q4M_POOL_FAN, default 8; 0: one notify_all wakes every worker)
/// \note A job of n < threads() items wakes only n - 1 workers, and each woken worker wakes the next F: the caller
///       makes F futex calls, not one that walks all 31 waiters (an empty job of 8 items 23 -> 7.5 us, of 32 23 -> 19 us).
inline int pool_fan() {
    static const int f = [] {
        const char* e = std::getenv("Q4M_POOL_FAN");
        const int v = e ? std::atoi(e) : 8;
        return v < 0 ? 0 : v;
    }();
    return f;
}

/// \brief whether pool() pins its threads, one per core first (Windows; Q4M_POOL_PIN=0: off). On the Balanced power
///        plan Windows packs a job's threads onto the two threads of a core and onto few cores: a layer's delta rule
///        (32 v heads, 2K tokens) took 9-12 ms on the pool against 4 on Linux, for 2.2 ms against 1.8 for one head on
///        one thread; pinned, 6 ms. Off when the pool has more threads than the process has logical CPUs. Linux
///        spreads them by itself (and a thread made there takes its maker's pinning: the compute thread's would bind
///        the OpenMP team and the side thread to its CPU)
bool pool_pin();
/// \brief pin the calling thread to the logical CPU of pool part p when pool_pin(): parts 0 .. cores - 1 one per
///        core, then the cores' second threads. Part 0 is the caller's: the engine's compute thread pins itself to it
void pin_part(int p);

class host_pool {
public:
    /// \brief pin: each worker pins itself to its part's CPU (pin_part)
    explicit host_pool(int threads, bool pin = false)
        : T(std::max(1, threads)), F(pool_fan()), go(std::max(1, threads)) {
        for (int t = 1; t < T; t++)
            workers.emplace_back([this, t, pin] {
                if (pin) pin_part(t);
                _work(t);
            });
    }
    ~host_pool() {
        stop.store(true);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        for (int t = 1; t < T; t++) {
            go[t].v.fetch_add(1, std::memory_order_release);
            go[t].v.notify_one();
        }
        for (std::thread& w : workers) w.join();
    }
    host_pool(const host_pool&) = delete;
    host_pool& operator=(const host_pool&) = delete;
    int threads() const { return T; }

    /// \brief f(begin, end, part) over [0, n) in min(n, cap) contiguous parts (part 0 on the caller), like an OpenMP
    ///        static schedule; returns when all are done. max_threads > 0 caps the active workers to min(T, max_threads)
    ///        (with F > 0 only those workers are woken).
    /// \note One job at a time: callers on other threads wait; f must not call run().
    template <typename Fx>
    void run(int64_t n, Fx&& f, int max_threads = 0) {
        using Fn = std::remove_reference_t<Fx>;
        if (n <= 0) return;
        const int cap = max_threads > 0 ? std::min(T, max_threads) : T;
        if (cap <= 1 || n == 1) {
            f((int64_t)0, n, 0);
            return;
        }
        std::lock_guard<std::mutex> lock(busy);
        job_fn = [](void* ctx, int64_t b, int64_t e, int p) { (*static_cast<Fn*>(ctx))(b, e, p); };
        job_ctx = (void*)std::addressof(f);
        job_n = n;
        job_k = (int)std::min<int64_t>(cap, n);
        if (F > 0) {
            pending.store(job_k - 1, std::memory_order_relaxed);
            _wake(0);
        } else {
            pending.store(T - 1, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
            gen.notify_all();
        }
        _part(0);
        for (int left; (left = pending.load(std::memory_order_acquire)) != 0;) pending.wait(left, std::memory_order_acquire);
    }

private:
    struct alignas(64) slot {
        std::atomic<uint32_t> v{0};
    };
    void _part(int p) const {
        const int64_t b = job_n * p / job_k, e = job_n * (p + 1) / job_k;
        if (b < e) job_fn(job_ctx, b, e, p);
    }
    // wake part p's children in the tree of the job's job_k parts
    void _wake(int p) {
        for (int c = p * F + 1; c <= p * F + F && c < job_k; c++) {
            go[c].v.fetch_add(1, std::memory_order_release);
            go[c].v.notify_one();
        }
    }
    void _work(int t) {
        std::atomic<uint32_t>& w = F > 0 ? go[t].v : gen;
        uint32_t seen = 0;
        for (;;) {
            w.wait(seen, std::memory_order_acquire);
            seen = w.load(std::memory_order_acquire);
            if (stop.load()) return;
            if (F > 0) _wake(t);
            if (t < job_k) _part(t);
            if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
        }
    }

    const int T, F;
    std::vector<std::thread> workers;
    std::vector<slot> go;  // per worker generation (wake tree)
    std::atomic<uint32_t> gen{0};  // all workers' generation (F == 0)
    std::atomic<int> pending{0};
    std::atomic<bool> stop{false};
    std::mutex busy;
    // the job; a worker reads it only after its wake, and the caller writes the next one only after all parts are done
    void (*job_fn)(void*, int64_t, int64_t, int) = nullptr;
    void* job_ctx = nullptr;
    int64_t job_n = 0;
    int job_k = 1;
};

/// \brief one thread for a job that overlaps the caller's work (a decode pass's PLE products overlap layer 0); started on
///        the first post(), joined by the destructor
class side_thread {
public:
    side_thread() = default;
    ~side_thread() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(m);
            stop = true;
        }
        cv.notify_all();
        worker.join();
    }
    side_thread(const side_thread&) = delete;
    side_thread& operator=(const side_thread&) = delete;

    /// \brief run f on the thread; the previous job must have been waited for
    void post(std::function<void()> f) {
        if (!worker.joinable()) worker = std::thread([this] { _work(); });
        {
            std::lock_guard<std::mutex> lock(m);
            job = std::move(f);
            busy = true;
            error = nullptr;
        }
        cv.notify_all();
    }
    /// \brief wait for the posted job (none: returns at once); rethrows its exception
    void wait() {
        std::unique_lock<std::mutex> lock(m);
        cv.wait(lock, [this] { return !busy; });
        if (error) std::rethrow_exception(std::exchange(error, nullptr));
    }

private:
    void _work() {
        std::unique_lock<std::mutex> lock(m);
        for (;;) {
            cv.wait(lock, [this] { return stop || (busy && job); });
            if (stop) return;
            std::function<void()> f = std::move(job);
            job = nullptr;
            lock.unlock();
            std::exception_ptr e;
            try {
                f();
            } catch (...) {
                e = std::current_exception();
            }
            lock.lock();
            error = e;
            busy = false;
            cv.notify_all();
        }
    }

    std::thread worker;
    std::mutex m;
    std::condition_variable cv;
    std::function<void()> job;
    std::exception_ptr error;
    bool busy = false, stop = false;
};

/// \brief the pool, pool_threads() wide, made on first use (one pass runs at a time: the engine's compute thread)
inline host_pool& pool() {
    static host_pool p(pool_threads(), pool_pin());
    return p;
}

/// \brief f(i) for i in [0, n): static parts on the pool when wide, else on the caller
template <typename F>
void par_for(int64_t n, F&& f, bool wide = true) {
    if (!wide) {
        for (int64_t i = 0; i < n; i++) f(i);
        return;
    }
    pool().run(n, [&](int64_t b, int64_t e, int) {
        for (int64_t i = b; i < e; i++) f(i);
    });
}

/// \brief f(i, part) for i in [0, n), handed out one at a time to the pool's threads (uneven items)
template <typename F>
void par_dynamic(int64_t n, F&& f) {
    std::atomic<int64_t> next{0};
    pool().run(std::min<int64_t>(n, pool().threads()), [&](int64_t, int64_t, int p) {
        for (int64_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) f(i, p);
    });
}

}  // namespace q4m
