/// \file load_trace.hpp
/// \brief Opt-in phase timing for model load, to line up desktop stalls with startup work.
/// \note Set FLM_LOAD_TRACE=1 to print one line per load phase on stdout, each with a UTC wall
///       clock timestamp, milliseconds since the process started, the thread count, and (where
///       known) the allocation size or exit code. Nothing is printed and nothing is paced when
///       the variable is unset.
/// \note FLM_LOAD_PACE_MS sleeps that many milliseconds after each traced phase (0..1000) so the
///       desktop can service input between heavy load steps.
/// \note FLM_LOAD_PRIORITY selects the process priority while a model loads: `normal` (default,
///       leave the priority alone), `below`, or `idle`. The previous priority is restored as soon
///       as the load finishes, so steady-state decode runs at the normal priority. This is opt-in:
///       unset means the load runs at the same priority as before this trace was added.
/// \note FLM_LOAD_TRACE_MIN_BYTES (default 1048576) is the smallest NPU buffer allocation that is
///       logged individually; smaller ones are counted only.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <tlhelp32.h>
#elif defined(__linux__)
#include <fstream>
#endif

namespace flm::load_trace {

inline constexpr int kNoCode = INT32_MIN;

inline uint64_t steady_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

/// Milliseconds since this header's first use, i.e. since the process started loading.
inline uint64_t elapsed_ms() {
    static const uint64_t origin = steady_now_ns();
    return (steady_now_ns() - origin) / 1'000'000ull;
}

inline const char* env_string(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

inline bool env_flag(const char* name) {
    const char* value = env_string(name);
    if (value[0] == '\0') return false;
    return std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
           std::strcmp(value, "TRUE") == 0 || std::strcmp(value, "yes") == 0 ||
           std::strcmp(value, "on") == 0;
}

inline bool enabled() {
    // Read on every call (one getenv) so a launcher can set the variable after the first trace
    // point and tests do not need a private reset hook. The cost is far below any NPU call.
    return env_flag("FLM_LOAD_TRACE");
}

inline uint32_t pace_ms() {
    const char* value = env_string("FLM_LOAD_PACE_MS");
    if (value[0] == '\0') return 0u;
    long parsed = std::strtol(value, nullptr, 10);
    if (parsed < 0) parsed = 0;
    if (parsed > 1000) parsed = 1000;
    return static_cast<uint32_t>(parsed);
}

inline uint64_t min_alloc_bytes() {
    const char* value = env_string("FLM_LOAD_TRACE_MIN_BYTES");
    if (value[0] == '\0') return 1ull << 20;
    long long parsed = std::strtoll(value, nullptr, 10);
    return parsed < 0 ? 0ull : static_cast<uint64_t>(parsed);
}

/// Threads in this process, or 0 when the platform cannot report it cheaply.
inline uint32_t thread_count() {
#if defined(_WIN32)
    // A snapshot walks every process on the system; keep it out of the hot path by reusing a
    // value for 100 ms. Load phases are far apart, so each still gets a fresh count.
    static std::atomic<uint64_t> sampled_at{0};
    static std::atomic<uint32_t> cached{0};
    const uint64_t now = steady_now_ns();
    const uint64_t last = sampled_at.load(std::memory_order_relaxed);
    if (last != 0 && now - last < 100'000'000ull) return cached.load(std::memory_order_relaxed);
    uint32_t count = 0;
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap != INVALID_HANDLE_VALUE) {
        const DWORD self = GetCurrentProcessId();
        THREADENTRY32 entry{};
        entry.dwSize = sizeof(entry);
        if (Thread32First(snap, &entry)) {
            do {
                if (entry.th32OwnerProcessID == self) ++count;
            } while (Thread32Next(snap, &entry));
        }
        CloseHandle(snap);
    }
    sampled_at.store(now, std::memory_order_relaxed);
    cached.store(count, std::memory_order_relaxed);
    return count;
#elif defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            return static_cast<uint32_t>(std::strtoul(line.c_str() + 8, nullptr, 10));
        }
    }
    return 0;
#else
    return 0;
#endif
}

inline void utc_timestamp(char* out, size_t capacity) {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &seconds);
#else
    gmtime_r(&seconds, &tm);
#endif
    std::snprintf(out, capacity, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900,
                  tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec,
                  static_cast<int>(ms.count()));
}

/// Print one trace line. Safe from any thread; a single line is never interleaved.
inline void line(std::string_view phase, std::string_view event, uint64_t dur_ms = 0,
                 uint64_t alloc_bytes = 0, int code = kNoCode) {
    char stamp[40];
    utc_timestamp(stamp, sizeof(stamp));
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::fprintf(stdout, "[load-trace] ts=%s elapsed_ms=%llu phase=%.*s event=%.*s",
                 stamp, static_cast<unsigned long long>(elapsed_ms()),
                 static_cast<int>(phase.size()), phase.data(),
                 static_cast<int>(event.size()), event.data());
    if (dur_ms != 0) std::fprintf(stdout, " dur_ms=%llu", static_cast<unsigned long long>(dur_ms));
    std::fprintf(stdout, " threads=%u", thread_count());
    if (alloc_bytes != 0) std::fprintf(stdout, " alloc_bytes=%llu", static_cast<unsigned long long>(alloc_bytes));
    if (code != kNoCode) std::fprintf(stdout, " code=%d", code);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

inline void pace() {
    const uint32_t ms = pace_ms();
    if (ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

/// Join a fixed prefix and a name into a single trace token: basename only, whitespace and
/// path separators folded to '_', so a line stays easy to parse.
inline std::string phase_token(std::string_view prefix, std::string_view name) {
    const size_t slash = name.find_last_of("/\\");
    if (slash != std::string_view::npos) name.remove_prefix(slash + 1);
    std::string out(prefix);
    out.push_back(':');
    for (const char c : name) {
        out.push_back(c == ' ' || c == '\t' || c == '/' || c == '\\' ? '_' : c);
    }
    return out;
}

/// Log a completed phase (start and end) around a scope.
class Scope {
public:
    explicit Scope(std::string_view phase) : phase_(phase) {
        if (enabled()) line(phase_, "begin");
    }
    Scope(std::string_view phase, uint64_t alloc_bytes) : phase_(phase), alloc_(alloc_bytes) {
        if (enabled()) line(phase_, "begin", 0, alloc_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
        if (enabled()) {
            line(phase_, "end", elapsed_ms() - start_ms_, alloc_, code_);
            pace();
        }
    }
    /// Record an exit/return code observed while the scope was open.
    void code(int value) { code_ = value; }

private:
    std::string_view phase_;
    uint64_t alloc_ = 0;
    uint64_t start_ms_ = elapsed_ms();
    int code_ = kNoCode;
};

/// Log one NPU buffer allocation, if it is large enough to matter.
inline void allocation(uint64_t requested_bytes, uint64_t padded_bytes) {
    if (!enabled()) return;
    if (padded_bytes < min_alloc_bytes()) return;
    line("bo.alloc", "alloc", 0, padded_bytes);
    (void)requested_bytes;
}

/// Count allocations below the per-allocation threshold and report the totals once.
struct AllocationTotals {
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> bytes{0};
};

inline AllocationTotals& allocation_totals() {
    static AllocationTotals totals;
    return totals;
}

inline void allocation_small(uint64_t padded_bytes) {
    if (!enabled()) return;
    if (padded_bytes >= min_alloc_bytes()) {
        allocation(padded_bytes, padded_bytes);
        return;
    }
    auto& totals = allocation_totals();
    totals.count.fetch_add(1, std::memory_order_relaxed);
    totals.bytes.fetch_add(padded_bytes, std::memory_order_relaxed);
}

inline void flush_allocation_totals() {
    if (!enabled()) return;
    auto& totals = allocation_totals();
    const uint64_t count = totals.count.exchange(0, std::memory_order_relaxed);
    const uint64_t bytes = totals.bytes.exchange(0, std::memory_order_relaxed);
    if (count != 0) line("bo.alloc.small", "summary", 0, bytes);
}

/// Lower this process's priority while a model loads, and restore it afterwards.
/// The steady-state server therefore keeps the priority it had before the load.
class ScopedLoadPriority {
public:
    ScopedLoadPriority() {
#if defined(_WIN32)
        const char* choice = env_string("FLM_LOAD_PRIORITY");
        if (choice[0] == '\0' || std::strcmp(choice, "normal") == 0 || std::strcmp(choice, "off") == 0) {
            return;
        }
        DWORD wanted = BELOW_NORMAL_PRIORITY_CLASS;
        if (std::strcmp(choice, "idle") == 0) wanted = IDLE_PRIORITY_CLASS;
        const DWORD previous = GetPriorityClass(GetCurrentProcess());
        if (previous == 0 || previous == wanted) return;
        if (SetPriorityClass(GetCurrentProcess(), wanted)) {
            previous_ = previous;
            changed_ = true;
            if (enabled()) line("process.priority", "set");
        }
#endif
    }
    ScopedLoadPriority(const ScopedLoadPriority&) = delete;
    ScopedLoadPriority& operator=(const ScopedLoadPriority&) = delete;
    ~ScopedLoadPriority() {
#if defined(_WIN32)
        if (changed_) {
            SetPriorityClass(GetCurrentProcess(), previous_);
            if (enabled()) line("process.priority", "restore");
        }
#endif
    }

private:
#if defined(_WIN32)
    DWORD previous_ = 0;
    bool changed_ = false;
#endif
};

}  // namespace flm::load_trace
