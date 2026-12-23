// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tq4/tq4.hpp
/// \brief Model-independent rotated-domain 4-bit TurboQuant arithmetic.
///
/// The codebook is the bf16-exact 16-level Lloyd-Max table for N(0, 1), the
/// rotation is the fixed Walsh-Hadamard `g = W D / sqrt(n)` with the same
/// deterministic sign sequence (`seed = 0x1234`), and the RMS quantiser covers
/// [0, 16] with the full 16-bit field (`step = 16 / 65535`).
///
/// Everything in this header is geometry-agnostic: head_dim is a parameter of
/// the call (or a template argument where a stack buffer is needed), not a
/// compiled-in 256. Model-specific flag plumbing and RTP names stay in the
/// engine that owns them (e.g. `verify/npu/tq4.hpp` in `qwen3_8mtp_npu`).
#ifndef __FLM_TQ4_TQ4_HPP__
#define __FLM_TQ4_TQ4_HPP__

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace flm::tq4 {

/// Rotation seed shared by host packer, engine reference and kernels.
inline constexpr uint32_t SEED = 0x1234u;

/// Largest head dimension `pack()` accepts without a heap allocation.
inline constexpr int MAX_DIM = 1024;

/// The 16-level bf16-exact Lloyd-Max centroid table (symmetric, sorted).
inline constexpr float CB[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};
/// Alias name for readers that call the table a codebook.
inline constexpr const float (&CODEBOOK)[16] = CB;

/// 16-bit RMS quantiser: [0, 16] with step 16/65535.
inline constexpr float RMS_STEP = 16.0f / 65535.0f;

inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

/// In-place fast Walsh-Hadamard transform, unnormalised.
inline void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
}

inline void signs(float* a, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
}

/// g: signs, WHT, 1/sqrt(n). The domain the centroids are stored in.
inline void to_domain(float* a, int n, uint32_t seed) {
    signs(a, n, seed);
    wht(a, n);
    const float k = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) a[i] *= k;
}

/// f: WHT, 1/sqrt(n), signs. The inverse of `to_domain`.
inline void from_domain(float* a, int n, uint32_t seed) {
    wht(a, n);
    const float k = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) a[i] *= k;
    signs(a, n, seed);
}

/// Nearest centroid index for `x` in a sorted, symmetric codebook.
inline int nearest(const float* cb, int nc, float x) {
    int lo = 0, hi = nc - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > cb[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && std::fabs(x - cb[lo - 1]) < std::fabs(x - cb[lo])) lo--;
    return lo;
}

/// Quantise one head vector into `bits`-bit indices in the rotated domain.
/// \param v     [n] the raw vector
/// \param out   [n/2] packed indices, 2 per byte, low nibble first
/// \return      the RMS the vector was normalised by (0 leaves `out` zeroed)
inline float pack(const float* v, int n, int bits, uint32_t seed,
                  const float* cb, uint8_t* out) {
    assert(n > 0 && n <= MAX_DIM);
    float tmp[MAX_DIM];
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) { tmp[i] = v[i]; ss += v[i] * v[i]; }
    const float rms = std::sqrt(ss / (float)n);
    const int nc = 1 << bits;
    const int mask = (1 << bits) - 1;
    for (int i = 0; i < n; i += 2) out[i >> 1] = 0;
    if (rms < 1e-8f) return 0.0f;

    const float inv = 1.0f / rms;
    for (int i = 0; i < n; ++i) tmp[i] *= inv;
    to_domain(tmp, n, seed);
    for (int i = 0; i < n; ++i) {
        const int idx = nearest(cb, nc, tmp[i]) & mask;
        out[i >> 1] |= (uint8_t)(idx << (4 * (i & 1)));
    }
    return rms;
}

/// One packed vector back to centroids, still in the rotated domain.
inline void unpack(const uint8_t* packed, int n, int bits, const float* cb,
                   float* out) {
    const int mask = (1 << bits) - 1;
    for (int i = 0; i < n; ++i)
        out[i] = cb[(packed[i >> 1] >> (4 * (i & 1))) & mask];
}

/// Rotate a q row into the stored domain once.
inline void q_to_domain(const float* q, int n, uint32_t seed, float* out) {
    for (int i = 0; i < n; ++i) out[i] = q[i];
    to_domain(out, n, seed);
}

/// `y = f(sum_i p_i * rms_i * c_i)`: the AV result back out of the domain.
inline void y_from_domain(float* y, int n, uint32_t seed) {
    from_domain(y, n, seed);
}

/// `round(rms / (16/65535))`, clamped to [0, 65535]. 0 stays 0.
inline uint16_t rms_to_q16(float rms) {
    // Debug-only scale for the host prefill pack; the device rope keeps the
    // production value unless the same env is built into the kernel.
    if (const char* e = std::getenv("FLM_PLANE4_HOST_RMS_SCALE"))
        rms *= std::strtof(e, nullptr);
    if (!std::isfinite(rms) || rms <= 0.0f) return 0;
    long q = std::lround(rms / RMS_STEP);
    if (q < 0) q = 0;
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

/// Inverse of `rms_to_q16`.
inline float q16_to_rms(uint16_t q) { return (float)q * RMS_STEP; }

/// Short names for the same 16-bit RMS quantiser.
inline uint16_t rms_to_q(float rms) { return rms_to_q16(rms); }
inline float q_to_rms(uint16_t q) { return q16_to_rms(q); }

/// Little-endian u16 load/store for RMS slots (unaligned-safe).
inline uint16_t load_rms16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_rms16(uint8_t* p, uint16_t v) {
    std::memcpy(p, &v, sizeof(v));
}

/// bf16 bit pattern -> float.  The staging rows are raw `uint16_t` because
/// `bf16` is a class with a private raw_bits_ in this tree; a shift is the
/// widening the kernel's `to_float` does.
inline float bf16_bits_to_float(uint16_t bits) {
    const uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// float -> bf16 bit pattern, round-to-nearest-even (the engine's `(bf16)`).
inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

/// Map a global model layer index (`il`) to its KV-layer index (`kv_layer_idx`).
///
/// Hybrid stacks interleave full-attention and linear/recurrent layers
/// (Qwen3.8: 64 layers, interval 4 -> 16 attention layers; Qwen4: 40 layers,
/// interval 4 -> 10 attention layers). Shared state/snapshot helpers should
/// index KV caches by this attention ordinal (`a = il / 4` for the standard
/// `full_attention_interval = 4` layout), never by the global model index.
/// Returns -1 when `il` is not a full-attention layer.
inline int kv_layer_idx(int il, int full_attention_interval,
                        int first_attention_offset = 3) {
    if (il < 0 || full_attention_interval <= 0) return -1;
    const int rem = il % full_attention_interval;
    if (rem != first_attention_offset) return -1;
    return il / full_attention_interval;
}

/// Generic ordinal: number of preceding full-attention layers in `layer_types`.
/// `is_full_attention` maps model layer index -> bool; returns -1 if `il` is
/// not a full-attention layer.
template <typename Pred>
inline int kv_layer_idx_of(int il, int num_layers, Pred is_full_attention) {
    if (il < 0 || il >= num_layers || !is_full_attention(il)) return -1;
    int a = 0;
    for (int i = 0; i < il; ++i)
        if (is_full_attention(i)) ++a;
    return a;
}

} // namespace flm::tq4

#endif // __FLM_TQ4_TQ4_HPP__
