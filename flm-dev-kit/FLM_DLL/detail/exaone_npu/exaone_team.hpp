// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_team.hpp
/// \brief Worker threads for the host work between the NPU runs of a prompt.
///
/// A prompt has ~200 short host loops, each between two NPU runs. In flm serve they took about 50 ms more of a 2K prompt
/// than in the engine's test program, probably because an OpenMP team falls asleep during the NPU run and has to be woken
/// for every loop. These workers spin while a `hot` scope is alive and sleep otherwise.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <type_traits>
#include <vector>
#include <immintrin.h>

namespace exaone_team {

class team {
public:
    /// @param n threads including the caller
    explicit team(int n) {
        for (int i = 1; i < n; i++)
            workers.emplace_back([this, i] { loop(i); });
    }
    ~team() {
        stop.store(true, std::memory_order_relaxed);
        post();
        for (auto& w : workers)
            w.join();
    }
    team(const team&) = delete;
    team& operator=(const team&) = delete;

    /// body(i) for i in [0, n), in contiguous chunks over the workers and the caller; one caller at a time
    template <class F>
    void run(int n, F&& body) {
        using B = std::remove_reference_t<F>;
        fn = [](void* c, int from, int to) {
            for (int i = from; i < to; i++)
                (*static_cast<B*>(c))(i);
        };
        ctx = const_cast<void*>(static_cast<const void*>(&body));
        rows = n;
        pending.store((int)workers.size(), std::memory_order_relaxed);
        post();
        chunk(0);
        while (pending.load(std::memory_order_acquire) != 0)
            _mm_pause();
    }

    /// the workers spin between loops while one of these is alive
    class hot {
    public:
        explicit hot(team& t) : t(t) {
            t.awake.store(true, std::memory_order_relaxed);
            t.run(0, [](int) {});   // wake them
        }
        ~hot() { t.awake.store(false, std::memory_order_relaxed); }
        hot(const hot&) = delete;
        hot& operator=(const hot&) = delete;

    private:
        team& t;
    };

private:
    void post() {
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
    }
    void chunk(int tid) {
        const int64_t nt = (int64_t)workers.size() + 1;   // complete before the first post
        fn(ctx, (int)(rows * tid / nt), (int)(rows * (tid + 1) / nt));
    }
    void loop(int tid) {
        uint32_t seen = 0;
        for (;;) {
            uint32_t g;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (awake.load(std::memory_order_relaxed))
                    _mm_pause();
                else
                    gen.wait(seen, std::memory_order_acquire);
            }
            seen = g;
            if (stop.load(std::memory_order_relaxed))
                return;
            chunk(tid);
            pending.fetch_sub(1, std::memory_order_release);
        }
    }

    void (*fn)(void*, int, int) = nullptr;
    void* ctx = nullptr;
    int64_t rows = 0;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint32_t> gen{0};
    alignas(64) std::atomic<int> pending{0};
    alignas(64) std::atomic<bool> awake{false};
    std::atomic<bool> stop{false};
};

}  // namespace exaone_team
