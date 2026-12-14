// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#ifndef __MINICPM_V_BF16_NAN_TRACE_HPP__
#define __MINICPM_V_BF16_NAN_TRACE_HPP__

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

/// FLM_MINICPM_V_NAN_TRACE=1: one line per stage of a request (vision, prefill layers, logits, the first decode
/// steps) with the count of NaN/inf values; checking stops after the first stage that has any. =2 also checks the
/// decode layer output, which needs an extra sync_from_device of x. Off (unset or 0): one cached getenv, no checks.
/// NaN/inf are found from the bits (exponent all ones), so /fp:fast and -ffast-math cannot remove the test.
namespace mcv_bf16_nan {

inline int level() {
    static const int lv = [] {
        const char* e = std::getenv("FLM_MINICPM_V_NAN_TRACE");
        return e ? std::atoi(e) : 0;
    }();
    return lv;
}

struct trace_state {
    bool tripped = false;
    int  request = 0;
    int  decode_step = 0;
    int  prompt_len = 0;
};

inline trace_state& state() {
    static trace_state s;
    return s;
}

struct scan_result {
    size_t nan = 0;
    size_t inf = 0;
    size_t first_bad = 0;
    float  lo = std::numeric_limits<float>::max();
    float  hi = -std::numeric_limits<float>::max();
};

inline float bf16_bits_to_float(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline void scan_value(uint32_t exp_bits, uint32_t mant_bits, float v, size_t index, scan_result& r) {
    if (exp_bits) {
        if (r.nan + r.inf == 0) r.first_bad = index;
        if (mant_bits) r.nan++; else r.inf++;
        return;
    }
    if (v < r.lo) r.lo = v;
    if (v > r.hi) r.hi = v;
}

/// T is a 2-byte bf16 or a 4-byte float; ld is the row stride in elements (0 = cols).
template <typename T>
scan_result scan(const T* p, size_t rows, size_t cols, size_t ld) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "bf16 or float only");
    if (ld == 0) ld = cols;
    scan_result r;
    for (size_t row = 0; row < rows; row++) {
        const unsigned char* base = reinterpret_cast<const unsigned char*>(p + row * ld);
        for (size_t c = 0; c < cols; c++) {
            const size_t index = row * cols + c;
            if (sizeof(T) == 2) {
                uint16_t b;
                std::memcpy(&b, base + c * 2, 2);
                const uint32_t all_ones = (b & 0x7F80u) == 0x7F80u;
                scan_value(all_ones, b & 0x007Fu, bf16_bits_to_float(b), index, r);
            } else {
                uint32_t b;
                std::memcpy(&b, base + c * 4, 4);
                float v;
                std::memcpy(&v, &b, 4);
                const uint32_t all_ones = (b & 0x7F800000u) == 0x7F800000u;
                scan_value(all_ones, b & 0x007FFFFFu, v, index, r);
            }
        }
    }
    return r;
}

/// The start of a prefill (a new request): checking starts again.
inline void begin_prefill(int L) {
    if (!level()) return;
    trace_state& s = state();
    s.tripped = false;
    s.request++;
    s.decode_step = 0;
    s.prompt_len = L;
    std::fprintf(stderr, "[NAN_TRACE] request %d prefill L=%d\n", s.request, L);
    std::fflush(stderr);
}

/// One line for this stage; layer -1 = not in a layer, step 0 = prefill, k = decode step k.
template <typename T>
void check(const char* stage, int layer, const T* p, size_t rows, size_t cols, size_t ld = 0) {
    if (!level() || p == nullptr) return;
    trace_state& s = state();
    if (s.tripped) return;
    const scan_result r = scan(p, rows, cols, ld);
    const size_t bad = r.nan + r.inf;
    const size_t bad_row = cols ? r.first_bad / cols : 0;
    const size_t bad_col = cols ? r.first_bad % cols : 0;
    std::fprintf(stderr, "[NAN_TRACE] req %d %s %-28s layer %2d %zux%zu  nan %zu inf %zu",
                 s.request, s.decode_step ? "dec" : "pre", stage, layer, rows, cols, r.nan, r.inf);
    if (s.decode_step) std::fprintf(stderr, " step %d", s.decode_step);
    if (bad) std::fprintf(stderr, " first (%zu,%zu)", bad_row, bad_col);
    if (bad < rows * cols) std::fprintf(stderr, "  finite min %.4g max %.4g", r.lo, r.hi);
    if (bad) {
        std::fprintf(stderr, "  <== FIRST BAD STAGE (checks stop until the next request)");
        s.tripped = true;
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

/// For MINICPM_V_DUMP / MINICPM_V_DUMP3 in release builds: the dump points are the stage list.
template <typename T>
void dump_hook(int layer, const char* name, const T* p, size_t rows, size_t cols, size_t ld = 0) {
    check(name, layer, p, rows, cols, ld);
}

inline void dump3_hook(int layer, const char* name, const float* p, size_t a, size_t b, size_t c) {
    check(name, layer, p, a * b, c);
}

/// Decode: steps 1..3 are checked, later ones are not (a NaN in the prefill shows up at step 1 already).
inline bool decode_step_begin() {
    if (!level()) return false;
    trace_state& s = state();
    s.decode_step++;
    return s.decode_step <= 3;
}

}  // namespace mcv_bf16_nan

#endif  // __MINICPM_V_BF16_NAN_TRACE_HPP__
