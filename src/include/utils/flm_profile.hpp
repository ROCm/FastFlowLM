/// \file flm_profile.hpp
/// \brief Request stage timers behind FLM_MINICPM_V_PROFILE=1 (off: no clock reads, no output)
///
/// Each stage prints one stderr line: "[MCVPROF] <end, steady us> <name> <ms> <extra>".
/// A point event has ms = 0. The MiniCPM-V q80 engine prints the same format (minicpm_v_q80_profile.hpp),
/// so one parser lines up server, app and engine stages on one clock.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

namespace flm_prof {

using clock = std::chrono::steady_clock;

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("FLM_MINICPM_V_PROFILE");
        return e != nullptr && std::atoi(e) >= 1;
    }();
    return v;
}

inline clock::time_point now() { return on() ? clock::now() : clock::time_point{}; }

inline long long to_us(clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
}

inline double ms_between(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline void emit(const char* name, double ms, const std::string& extra = {}) {
    if (!on()) return;
    char head[160];
    std::snprintf(head, sizeof(head), "[MCVPROF] %lld %s %.3f ", to_us(clock::now()), name, ms);
    std::cerr << (std::string(head) + extra + "\n") << std::flush;
}

inline void since(const char* name, clock::time_point t0, const std::string& extra = {}) {
    if (!on()) return;
    emit(name, ms_between(t0, clock::now()), extra);
}

inline void point(const char* name, const std::string& extra = {}) { emit(name, 0.0, extra); }

struct scope {
    const char* name;
    clock::time_point t0;
    std::string extra;
    explicit scope(const char* n) : name(n), t0(now()) {}
    ~scope() { if (on()) since(name, t0, extra); }
};

}  // namespace flm_prof
