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
#include <utility>
#include <vector>

namespace mcv_q80_prof {

using clock = std::chrono::steady_clock;

inline int level() {
    static const int v = [] {
        const char* e = std::getenv("FLM_MINICPM_V_PROFILE");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return v;
}

inline bool on() { return level() >= 1; }
// level 2: the language prefill's stage table (pf below)
inline bool fine() { return level() >= 2; }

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

// Language prefill stage table (level 2). Only the prefill's own thread adds to it; one line per prefill:
//   "[MCVPROF] <us> eng.pf_stages <ms> L=<L> <kind>.<stage>=<ms>/<count> ..."
// kind: G = a gated delta net layer (incl. its MLP), A = an attention layer (incl. its MLP).
struct pf_table {
    std::string kind = "-";
    std::vector<std::pair<std::string, std::pair<double, int>>> rows;
    void add(const std::string& name, double ms) {
        for (auto& r : rows) {
            if (r.first == name) { r.second.first += ms; r.second.second++; return; }
        }
        rows.push_back({name, {ms, 1}});
    }
    void clear() { rows.clear(); kind = "-"; }
    std::string dump() const {
        std::string s;
        char b[64];
        for (auto& r : rows) {
            std::snprintf(b, sizeof b, "=%.3f/%d ", r.second.first, r.second.second);
            s += r.first + b;
        }
        return s;
    }
};

inline pf_table& pf() {
    static pf_table t;
    return t;
}

inline void pf_add(const char* stage, double ms) { pf().add(pf().kind + "." + stage, ms); }

// time since the previous lap() (or since construction), added under <kind>.<name>
struct pf_lap {
    clock::time_point t;
    pf_lap() : t(fine() ? clock::now() : clock::time_point{}) {}
    void reset() { if (fine()) t = clock::now(); }
    void lap(const std::string& name) {
        if (!fine()) return;
        const auto n = clock::now();
        pf().add(pf().kind + "." + name, ms_between(t, n));
        t = n;
    }
};

}  // namespace mcv_q80_prof
