// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file inkling2_pool.hpp
/// \brief the verify's own worker threads: a team that sleeps between its regions.
///
/// The verify alternates short host regions (controllers, router, host experts, the lm_head's x and logits) with NPU runs of
/// 0.3 .. 2 ms, ~120 times per verify. On OpenMP's default wait policy the team spins for milliseconds after every region,
/// that is through the NPU runs: 15 spinning cores spend the SoC's power budget, and under a foreign CPU load the power
/// limit lowers the NPU clocks (measured on Strix Halo: verify +25% under a one-thread memory stream, back to the quiet
/// time with OMP_WAIT_POLICY=passive). The policy is the process's (libgomp reads it in its constructor, before any of
/// ours), so the verify's regions run here instead: the workers sleep on a futex between regions. The main OpenMP team
/// is not touched.
///
/// The pool has the OpenMP team's size (the caller included; a team of 1 leaves the verify's regions on OpenMP). Its
/// workers sleep as soon as a region ends and are not pinned: spinning after a region, fewer threads or pinning were all
/// slower, the first two by the host experts' share, pinning under a foreign load.
///
/// prewake(): the regions after an NPU run pay the workers' wake-up from a sleep through the run (~50-80 us per region,
/// more than a spin that ends before the run does). The caller announces the run's expected end: an alarm thread wakes
/// the workers `lead` before it and they spin until the region starts or the hold ends.
#pragma once
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#include <immintrin.h>
#include <omp.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/prctl.h>
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace inkling2_pool {

class pool;

#if defined(_MSC_VER)
#define INKLING2_NOINLINE __declspec(noinline)
#else
#define INKLING2_NOINLINE __attribute__((noinline))
#endif

/// \brief g(i) for i in [b, e), out of line: the pool's and OpenMP's loops run the same compiled body (-ffast-math lets
///        each inlined copy vectorize its sums its own way: the two paths' results differed in the last bits)
template <class G>
INKLING2_NOINLINE void run_range(G& g, int64_t b, int64_t e) {
    for (int64_t i = b; i < e; i++) g(i);
}

/// \brief one thread's view of a region: its id, the team size, the barrier and the loop splits
struct team {
    int tid, nt;
    pool* p;
    inline void barrier() const;
    /// \brief OpenMP's schedule(static): contiguous chunks, the first n % nt one longer
    template <class G>
    void for_static(int64_t n, G&& g) const {
        const int64_t q = n / nt, r = n % nt, b = tid * q + (tid < r ? tid : r), e = b + q + (tid < r);
        run_range(g, b, e);
    }
    /// \brief schedule(dynamic): next is shared by the team (the caller's, 0 at the start)
    template <class G>
    void for_dynamic(int64_t n, std::atomic<int64_t>& next, G&& g) const {
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) run_range(g, i, i + 1);
    }
};

class pool {
public:
    explicit pool(int n) : nt(n) {
        for (int i = 1; i < n; i++) this->th.emplace_back([this, i] { this->loop(i); });
    }
    ~pool() {
        this->stop.store(true, std::memory_order_relaxed);
        this->gen.fetch_add(1, std::memory_order_seq_cst);
        wake();
        for (auto& t : this->th) t.join();
#ifdef __linux__
        if (this->alarm.joinable()) {
            this->aseq.fetch_add(1, std::memory_order_seq_cst);
            syscall(SYS_futex, (uint32_t*)&this->aseq, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            this->alarm.join();
        }
#endif
    }
    pool(const pool&) = delete;
    pool& operator=(const pool&) = delete;

    int size() const { return this->nt; }

    /// \brief f(const team&) on all threads, the caller as tid 0; returns when all are done. A call from inside a region
    ///        (or while another thread's region runs) runs f alone on the calling thread
    template <class F>
    void run(F&& f) {
        if (in_region() || this->busy.exchange(true, std::memory_order_acquire)) {
            f(team{0, 1, this});
            return;
        }
        in_region() = true;
        using FD = std::remove_reference_t<F>;
        this->ctx = (void*)&f;
        this->fn = [](void* c, const team& t) { (*(FD*)c)(t); };
        this->pending.store(this->nt - 1, std::memory_order_relaxed);
        this->gen.fetch_add(1, std::memory_order_seq_cst);
        if (this->sleepers.load(std::memory_order_seq_cst) > 0) wake();
        f(team{0, this->nt, this});
        while (this->pending.load(std::memory_order_acquire) != 0) _mm_pause();
        in_region() = false;
        this->busy.store(false, std::memory_order_release);
    }

    /// \brief the sleeping workers spin from `at` until `at + hold` or the next region (a region that starts before `at`
    ///        cancels it; a later call replaces it). Not thread-safe: the thread that runs the regions calls it
    void prewake(std::chrono::steady_clock::time_point at, std::chrono::steady_clock::duration hold) {
#ifdef __linux__
        if (!this->alarm.joinable()) this->alarm = std::thread([this] { this->alarm_loop(); });
        this->a_at.store(at.time_since_epoch().count(), std::memory_order_relaxed);
        this->a_hold.store(hold.count(), std::memory_order_relaxed);
        this->a_gen.store(this->gen.load(std::memory_order_relaxed), std::memory_order_relaxed);
        this->aseq.fetch_add(1, std::memory_order_seq_cst);
        if (this->a_sleeping.load(std::memory_order_seq_cst))
            syscall(SYS_futex, (uint32_t*)&this->aseq, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
        (void)at;
        (void)hold;
#endif
    }

    /// \brief all nt threads of the region (spins: the threads are in the region)
    void barrier() {
        const uint32_t g = this->bgen.load(std::memory_order_acquire);
        if (this->bcount.fetch_add(1, std::memory_order_acq_rel) == this->nt - 1) {
            this->bcount.store(0, std::memory_order_relaxed);
            this->bgen.fetch_add(1, std::memory_order_release);
        } else
            while (this->bgen.load(std::memory_order_acquire) == g) _mm_pause();
    }

private:
    static bool& in_region() {
        static thread_local bool r = false;
        return r;
    }
    void wake() {
#ifdef __linux__
        syscall(SYS_futex, (uint32_t*)&this->gen, FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
#else
        this->gen.notify_all();
#endif
    }
    void sleep(uint32_t seen) {
#ifdef __linux__
        syscall(SYS_futex, (uint32_t*)&this->gen, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
#else
        this->gen.wait(seen, std::memory_order_seq_cst);
#endif
    }
    void loop(int tid) {
        in_region() = true;   // a region's nested call runs alone on this thread
        uint32_t seen = 0;
        for (;;) {
            uint32_t g = this->gen.load(std::memory_order_acquire);
            while (g == seen) {
                this->sleepers.fetch_add(1, std::memory_order_seq_cst);
                if ((g = this->gen.load(std::memory_order_seq_cst)) == seen) sleep(seen);
                this->sleepers.fetch_sub(1, std::memory_order_seq_cst);
                g = this->gen.load(std::memory_order_acquire);
                if (g == seen) {   // woken without a region: a prewake, spin until its hold ends
                    const int64_t until = this->warm_until.load(std::memory_order_relaxed);
                    for (int k = 1; (g = this->gen.load(std::memory_order_acquire)) == seen; k++) {
                        _mm_pause();
                        if ((k & 31) == 0 && std::chrono::steady_clock::now().time_since_epoch().count() >= until) break;
                    }
                }
            }
            seen = g;
            if (this->stop.load(std::memory_order_relaxed)) return;
            this->fn(this->ctx, team{tid, this->nt, this});
            this->pending.fetch_sub(1, std::memory_order_release);
        }
    }

#ifdef __linux__
    void alarm_loop() {
        prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);   // the default 50 us slack would eat the lead
        uint32_t seen = 0;
        for (;;) {
            uint32_t a = this->aseq.load(std::memory_order_seq_cst);
            while (a == seen) {
                this->a_sleeping.store(true, std::memory_order_seq_cst);
                if ((a = this->aseq.load(std::memory_order_seq_cst)) == seen)
                    syscall(SYS_futex, (uint32_t*)&this->aseq, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
                this->a_sleeping.store(false, std::memory_order_relaxed);
                a = this->aseq.load(std::memory_order_seq_cst);
            }
            seen = a;
            if (this->stop.load(std::memory_order_relaxed)) return;
            // steady_clock is CLOCK_MONOTONIC (libstdc++ on Linux), its count in ns
            const int64_t at = this->a_at.load(std::memory_order_relaxed);
            const timespec ts{(time_t)(at / 1000000000), (long)(at % 1000000000)};
            while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {}
            if (this->aseq.load(std::memory_order_seq_cst) != seen) continue;   // replaced
            if (this->gen.load(std::memory_order_seq_cst) != this->a_gen.load(std::memory_order_relaxed)) continue;   // the region started
            this->warm_until.store(std::chrono::steady_clock::now().time_since_epoch().count() + this->a_hold.load(std::memory_order_relaxed),
                                   std::memory_order_relaxed);
            if (this->sleepers.load(std::memory_order_seq_cst) > 0) wake();
        }
    }
#endif

    const int nt;
    std::vector<std::thread> th;
    std::thread alarm;
    void (*fn)(void*, const team&) = nullptr;
    void* ctx = nullptr;
    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<int> pending{0};
    alignas(64) std::atomic<int> sleepers{0};
    alignas(64) std::atomic<uint32_t> bgen{0};
    std::atomic<int> bcount{0};
    alignas(64) std::atomic<bool> busy{false};
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<int64_t> warm_until{0};
    alignas(64) std::atomic<uint32_t> aseq{0};
    std::atomic<bool> a_sleeping{false};
    std::atomic<int64_t> a_at{0}, a_hold{0};
    std::atomic<uint32_t> a_gen{0};
};

inline void team::barrier() const {
    if (this->nt < 2) return;
    if (this->p) this->p->barrier();
    else {
#pragma omp barrier
    }
}

/// \brief the process's verify pool (created at the first call, on the calling thread's OpenMP team size); null: off
inline pool* get() {
    static const std::unique_ptr<pool> p = []() -> std::unique_ptr<pool> {
        const int n = omp_get_max_threads();
        if (n <= 1) return nullptr;
        return std::make_unique<pool>(n);
    }();
    return p.get();
}

/// \brief f(const team&) on the verify pool, or on the OpenMP team when it is off (team::barrier is then OpenMP's)
template <class F>
void region(F&& f) {
    if (pool* p = get()) {
        p->run(f);
        return;
    }
#pragma omp parallel
    f(team{omp_get_thread_num(), omp_get_num_threads(), nullptr});
}

/// \brief for (i < n) g(i), schedule(static), on the verify pool (on the OpenMP team when it is off)
template <class G>
void for_static(int64_t n, G&& g) {
    region([&](const team& tm) { tm.for_static(n, g); });
}

/// \brief as for_static, schedule(dynamic)
template <class G>
void for_dynamic(int64_t n, G&& g) {
    std::atomic<int64_t> next{0};
    region([&](const team& tm) { tm.for_dynamic(n, next, g); });
}

}  // namespace inkling2_pool
