// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file test_util.hpp
/// \brief What the cohere_asr kernel test hosts share: bf16 conversion (round to nearest even), error metrics, a guarded run.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace cohere_test {

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
/// round to nearest even, as the reference (PyTorch's bfloat16 cast)
inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return 0x7FC0;
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}
inline float rbf(float f) { return bf2f(f2bf(f)); }
inline bool bf_is_nan(uint16_t b) { return (b & 0x7FFF) > 0x7F80; }   // a bit test: -ffast-math drops isnan

struct err_t {
    double rel_l2 = 0, cosine = 0, max_abs = 0;
    size_t nan = 0, n = 0;
};
/// got against ref over n values
template <typename Got, typename Ref>
err_t compare(Got&& got, Ref&& ref, size_t n) {
    err_t e;
    double se = 0, sr = 0, sg = 0, dot = 0;
    for (size_t i = 0; i < n; i++) {
        const double g = got(i), r = ref(i);
        if (!(g == g) || std::fabs(g) > 3e38) { e.nan++; continue; }
        se += (g - r) * (g - r);
        sr += r * r;
        sg += g * g;
        dot += g * r;
        e.max_abs = std::max(e.max_abs, std::fabs(g - r));
    }
    e.n = n;
    e.rel_l2 = std::sqrt(se / std::max(sr, 1e-30));
    e.cosine = dot / std::max(std::sqrt(sr * sg), 1e-30);
    return e;
}

/// Starts `run` and waits at most `ms`. A run that does not complete leaves $NPU_SUSPECT_FILE (default ~/.npu_suspect) and
/// holds the hardware context 90 s, so the driver's job timeout can recover the device before the process exits.
template <typename Run>
bool guarded_run(Run& run, const char* what, int ms = 10000) {
    run.start();
    const auto st = run.wait(std::chrono::milliseconds(ms));
    if (st == ERT_CMD_STATE_COMPLETED) return true;
    const char* f = std::getenv("NPU_SUSPECT_FILE");
    const std::string path = f ? f : std::string(std::getenv("HOME")) + "/.npu_suspect";
    std::ofstream(path) << what << ": run state " << (int)st << "\n";
    std::fprintf(stderr, "%s: run did not complete (state %d); wrote %s, holding the context 90 s\n", what, (int)st, path.c_str());
    std::this_thread::sleep_for(std::chrono::seconds(90));
    return false;
}

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/// "name value" lines of an rtp_addresses.txt -> the address of `name`, or -1
inline int rtp_address(const std::string& file, const std::string& name) {
    std::ifstream f(file);
    std::string n;
    long a;
    while (f >> n >> a)
        if (n == name) return (int)a;
    return -1;
}

}  // namespace cohere_test
