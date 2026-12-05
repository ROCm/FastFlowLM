// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
// Engine stage timers behind FLM_MINICPM_V_PROFILE=1 (off: no clock reads, no output, no extra syncs).
// One stderr line per stage, the same format as the app's utils/flm_profile.hpp:
//   "[MCVPROF] <end, steady us> <name> <ms> <extra>"
// The namespace is this engine's own: inline statics of the same name in two engine .so would be one object per process.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace mcv_q80_prof {

using clock = std::chrono::steady_clock;

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("FLM_MINICPM_V_PROFILE");
        return e != nullptr && std::atoi(e) >= 1;
    }();
    return v;
}

inline clock::time_point now() { return on() ? clock::now() : clock::time_point{}; }

inline double ms_between(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline void emit(const char* name, double ms, const std::string& extra = {}) {
    if (!on()) return;
    const long long t_us = std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count();
    std::fprintf(stderr, "[MCVPROF] %lld %s %.3f %s\n", t_us, name, ms, extra.c_str());
}

inline void since(const char* name, clock::time_point t0, const std::string& extra = {}) {
    if (!on()) return;
    emit(name, ms_between(t0, clock::now()), extra);
}

struct scope {
    const char* name;
    clock::time_point t0;
    std::string extra;
    explicit scope(const char* n) : name(n), t0(now()) {}
    ~scope() { if (on()) since(name, t0, extra); }
};

}  // namespace mcv_q80_prof
