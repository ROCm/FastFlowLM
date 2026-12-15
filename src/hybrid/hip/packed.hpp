/// \file packed.hpp
/// \brief Little-endian GGUF block reads shared by the HIP kernels and host byte witnesses.
#pragma once
#include <math.h>

#ifdef __HIP__
#define FLM_MOE_INLINE __host__ __device__ inline
#else
#define FLM_MOE_INLINE inline
#endif

namespace flm::hybrid::v1::hip_moe {
// Exact binary16 -> F32, including signed subnormals. The arithmetic uses
// powers of two; invalid scales propagate to the device finite check.
FLM_MOE_INLINE float scale(const unsigned char* p) {
    const unsigned bits = p[0] | (unsigned(p[1]) << 8);
    const unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
    if (exponent == 31) return NAN;
    const float value = exponent ? float(1024 + fraction) * float(1u << exponent) * 0x1p-25f
                                 : float(fraction) * 0x1p-24f;
    return bits & 0x8000 ? -value : value;
}

FLM_MOE_INLINE float q8(const unsigned char* row, unsigned col) {
    const auto* block = row + col / 32 * 34;
    const int q = block[2 + col % 32];
    return scale(block) * float(q < 128 ? q : q - 256);
}

template<bool Five>
FLM_MOE_INLINE float kquant(const unsigned char* row, unsigned col) {
    const auto* block = row + col / 256 * (Five ? 176 : 144);
    const auto* s = block + 4;
    const unsigned group = col / 32 % 8, lane = col % 32;
    // Four low six-bit fields plus four split fields for both scale and min.
    const unsigned mul = group < 4 ? s[group] & 63 : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
    const unsigned minq = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    const auto* low = block + (Five ? 48 : 16);
    unsigned q = (low[group / 2 * 32 + lane] >> (4 * (group % 2))) & 15;
    if (Five) q |= ((block[16 + lane] >> group) & 1) << 4;
    return scale(block) * float(mul) * float(q) - scale(block + 2) * float(minq);
}
} // namespace flm::hybrid::v1::hip_moe
#undef FLM_MOE_INLINE
