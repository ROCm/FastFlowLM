// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tq4/tq4_plane4.hpp
/// \brief Geometry-parameterised host codec for the 4-bit KV plane.
///
/// One KV BO per layer, two planes (K and V). Each plane is a sequence of
/// 16-key groups; a group holds `num_cols = kv_heads / heads_per_col` column
/// chunks, and every chunk is:
///
///     [keys_per_chunk][heads_per_col][head_dim/2 B codes] | rms
///     codes : 16 keys x 2 heads x 128 B = 4096 B   (head_dim = 256)
///     rms   : 2 heads x 16 keys x 4 B  = 128 B     (u16 in low half)
///     chunk : 4224 B; for kv_heads=4 two columns -> group 8448 B
///     plane : MAX_L * 528 B; K+V -> MAX_L * 1056 B/key (4.125 bit/elem)
///
/// With `kv_heads = 2` there is one column: chunk = group = 4224 B,
/// plane = MAX_L * 264 B, K+V = MAX_L * 528 B/key for head_dim = 256.
/// Both planes share the identical byte format. Head `h` belongs to column
/// `h / heads_per_col`; the code row of key `t` is
///
///     (t/16)*GROUP + (h/2)*CHUNK + (t%16)*(2*CODE_BYTES) + (h%2)*CODE_BYTES
///
/// and its RMS slot is
///
///     (t/16)*GROUP + (h/2)*CHUNK + CHUNK_CODE + (h%2)*64 + (t%16)*4.
///
/// The code of dimension `d` is byte `d/2`, low nibble = even `d`; the RMS is
/// `round(rms / (16/65535))` little-endian u16 in the 4-byte word slot.
/// `MAX_L` must be a multiple of `keys_per_chunk` (16).
#ifndef __FLM_TQ4_TQ4_PLANE4_HPP__
#define __FLM_TQ4_TQ4_PLANE4_HPP__

#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

#include "tq4/tq4.hpp"

namespace flm::tq4 {

template <int DH_, int KV_HEADS_, int KEYS_PER_CHUNK_ = 16,
          int HEADS_PER_COL_ = 2>
struct plane4_layout {
    static constexpr int DH = DH_;
    static constexpr int HEADS = KV_HEADS_;
    static constexpr int KV_HEADS = KV_HEADS_;
    static constexpr int KEYS_PER_CHUNK = KEYS_PER_CHUNK_;
    static constexpr int CHUNK_KEYS_I = KEYS_PER_CHUNK_;
    static constexpr int HEADS_PER_COL_I = HEADS_PER_COL_;
    static constexpr int NUM_COLS = KV_HEADS_ / HEADS_PER_COL_;

    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH_ > 0 && (DH_ % 2) == 0,
                  "plane4: head_dim must be a positive even number");
    static_assert(KV_HEADS_ > 0 &&
                      (KV_HEADS_ % HEADS_PER_COL_) == 0,
                  "plane4: kv_heads must be a multiple of heads_per_col");
    static_assert(HEADS_PER_COL_ > 0 && KEYS_PER_CHUNK_ > 0,
                  "plane4: invalid chunk geometry");

    static constexpr size_t CODE_BYTES = (size_t)DH / 2;
    static constexpr size_t HEADS_PER_COL = (size_t)HEADS_PER_COL_;
    static constexpr size_t CHUNK_KEYS = (size_t)KEYS_PER_CHUNK_;
    /// The rms slot is one 32-bit word per key and head, with the u16 in its
    /// low half: the byte-element DMA folds offsets/sizes/strides to 32-bit
    /// words, so every per-key offset and run must stay word-aligned.
    static constexpr size_t RMS_KEY_STRIDE = 4;
    static constexpr size_t RMS_HEAD_BYTES = CHUNK_KEYS * RMS_KEY_STRIDE;
    static constexpr size_t RMS_KEY_BYTES =
        HEADS_PER_COL * RMS_HEAD_BYTES;
    static constexpr size_t RMS_BLOCK_KEYS = CHUNK_KEYS;
    static constexpr size_t CHUNK_CODE_BYTES =
        CHUNK_KEYS * HEADS_PER_COL * CODE_BYTES;
    static constexpr size_t CHUNK_RMS_BYTES =
        HEADS_PER_COL * CHUNK_KEYS * RMS_KEY_STRIDE;
    static constexpr size_t CHUNK_BYTES =
        CHUNK_CODE_BYTES + CHUNK_RMS_BYTES;
    static constexpr size_t GROUP_BYTES = (size_t)NUM_COLS * CHUNK_BYTES;
    static constexpr size_t KEY_BYTES = GROUP_BYTES / CHUNK_KEYS;
    static constexpr size_t LAYER_KEY_BYTES = 2 * KEY_BYTES;

    size_t max_l = 0;    ///< plane height in keys (multiple of 16)
    size_t k_plane = 0;  ///< K plane, MAX_L * KEY_BYTES
    size_t v_plane = 0;  ///< V plane, MAX_L * KEY_BYTES
    size_t total = 0;    ///< MAX_L * LAYER_KEY_BYTES

    static plane4_layout build(size_t max_l) {
        // Hard error, not an assert: under NDEBUG a partial last group would
        // silently shorten the plane and every group stride would be wrong.
        if (max_l % CHUNK_KEYS != 0)
            throw std::invalid_argument(
                "plane4_layout: MAX_L must be a multiple of 16");
        plane4_layout l;
        l.max_l = max_l;
        l.k_plane = 0;
        l.v_plane = max_l * KEY_BYTES;
        l.total = l.v_plane + max_l * KEY_BYTES;
        return l;
    }

    /// MAX_L * (K+V bytes per key).
    size_t bytes() const { return total; }
    /// Bytes per key of one plane.
    static constexpr size_t key_bytes() { return KEY_BYTES; }
    /// Bytes per key of both planes (K+V).
    static constexpr size_t layer_key_bytes() { return LAYER_KEY_BYTES; }
    /// Head stride inside a column chunk (head_dim / 2 B).
    static constexpr size_t head_code_bytes() { return CODE_BYTES; }

    /// Where 16-key group `g` begins (GROUP_BYTES).
    size_t group_at(int t) const {
        return ((size_t)t / CHUNK_KEYS) * GROUP_BYTES;
    }
    /// Where column `col`'s chunk for the group holding `t0` begins.
    size_t k_chunk_at(int t0, int col) const {
        return k_plane + group_at(t0) + (size_t)col * CHUNK_BYTES;
    }
    size_t v_chunk_at(int t0, int col) const {
        return v_plane + group_at(t0) + (size_t)col * CHUNK_BYTES;
    }
    /// The column's rms block of that chunk.
    size_t k_rms_chunk_at(int t0, int col) const {
        return k_chunk_at(t0, col) + CHUNK_CODE_BYTES;
    }
    size_t v_rms_chunk_at(int t0, int col) const {
        return v_chunk_at(t0, col) + CHUNK_CODE_BYTES;
    }

    /// Where key `t`'s code row for head `h` begins.
    size_t k_code_at(int t, int h) const {
        return k_plane + group_at(t) +
               ((size_t)h / HEADS_PER_COL) * CHUNK_BYTES +
               ((size_t)t % CHUNK_KEYS) *
                   (HEADS_PER_COL * CODE_BYTES) +
               ((size_t)h % HEADS_PER_COL) * CODE_BYTES;
    }
    size_t v_code_at(int t, int h) const {
        return v_plane + group_at(t) +
               ((size_t)h / HEADS_PER_COL) * CHUNK_BYTES +
               ((size_t)t % CHUNK_KEYS) *
                   (HEADS_PER_COL * CODE_BYTES) +
               ((size_t)h % HEADS_PER_COL) * CODE_BYTES;
    }
    /// Where key `t`'s RMS (head `h`) 4-byte slot starts.
    size_t k_rms_at(int t, int h) const {
        return k_rms_chunk_at(t, (int)((size_t)h / HEADS_PER_COL)) +
               ((size_t)h % HEADS_PER_COL) * RMS_HEAD_BYTES +
               ((size_t)t % CHUNK_KEYS) * RMS_KEY_STRIDE;
    }
    size_t v_rms_at(int t, int h) const {
        return v_rms_chunk_at(t, (int)((size_t)h / HEADS_PER_COL)) +
               ((size_t)h % HEADS_PER_COL) * RMS_HEAD_BYTES +
               ((size_t)t % CHUNK_KEYS) * RMS_KEY_STRIDE;
    }

    /// Pointer forms: `codes` is a key's code row, `rms` its u16 slot.
    uint8_t* k_codes_at(uint8_t* bo, int t, int h) const {
        return bo + k_code_at(t, h);
    }
    uint8_t* v_codes_at(uint8_t* bo, int t, int h) const {
        return bo + v_code_at(t, h);
    }
    uint16_t* k_rms_ptr(uint8_t* bo, int t, int h) const {
        return reinterpret_cast<uint16_t*>(bo + k_rms_at(t, h));
    }
    uint16_t* v_rms_ptr(uint8_t* bo, int t, int h) const {
        return reinterpret_cast<uint16_t*>(bo + v_rms_at(t, h));
    }
};

/// A readable alias for the format description (same type as the layout).
template <int DH, int KV_HEADS, int KEYS_PER_CHUNK = 16,
          int HEADS_PER_COL = 2>
using plane4_format =
    plane4_layout<DH, KV_HEADS, KEYS_PER_CHUNK, HEADS_PER_COL>;

// ==========================================================================
// Row codecs: scalar reference + AVX-512 (DH = 256 and DH = 128).
//
// The scalar `*_scalar` functions below are the original implementation and
// remain the reference for unit tests and the fallback on targets without
// AVX-512. The vector functions live only under the AVX-512F + AVX-512BW
// feature guard and require no engine types (standalone header).
// ==========================================================================

/// Pack one row into `DH/2` B of codes plus the u16 RMS slot (scalar).
/// Returns the raw RMS (before quantisation).
template <int DH>
inline float pack_row4_scalar(const float* v, uint32_t seed, const float* cb,
                              uint8_t* codes, uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    const float rms = pack(v, DH, 4, seed, cb, codes);
    *rms_slot = rms_to_q16(rms);
    return rms;
}

/// Pack one bf16 row (raw u16 bits) into `DH/2` B of codes plus the u16 RMS
/// slot (scalar).
template <int DH>
inline float pack_row4_bf16_scalar(const uint16_t* v, uint32_t seed,
                                   const float* cb, uint8_t* codes,
                                   uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    float tmp[DH];
    for (int d = 0; d < DH; ++d) tmp[d] = bf16_bits_to_float(v[d]);
    return pack_row4_scalar<DH>(tmp, seed, cb, codes, rms_slot);
}

/// Dequantise one row back to bf16-valued floats (scalar): codes -> centroids,
/// inverse rotation, multiply by the 16-bit RMS, round to bf16.
template <int DH>
inline void unpack_row4_scalar(const uint8_t* codes, uint16_t rms,
                               const float* cb, float* out,
                               float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    for (int d = 0; d < DH; ++d)
        out[d] = cb[(codes[d >> 1] >> (4 * (d & 1))) & 0xF];
    from_domain(out, DH, SEED);
    const float s = q16_to_rms(rms);
    for (int d = 0; d < DH; ++d)
        out[d] = bf16_bits_to_float(float_to_bf16_bits(out[d] * s));
    if (rms_out) *rms_out = s;
}

/// Dequantise one row directly to raw bf16 bits (scalar). The bits are
/// identical to `float_to_bf16_bits(out[d])` after `unpack_row4_scalar`.
template <int DH>
inline void unpack_row4_bf16_scalar(const uint8_t* codes, uint16_t rms,
                                    const float* cb, uint16_t* out,
                                    float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    float tmp[DH];
    unpack_row4_scalar<DH>(codes, rms, cb, tmp, rms_out);
    for (int d = 0; d < DH; ++d)
        out[d] = float_to_bf16_bits(tmp[d]);
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
namespace avx512_detail {

/// LCG sign masks (`signs(s, seed)`) for the compiled-in rotation seed,
/// precomputed per 16-lane ZMM row. Arbitrary seeds fall back to a local table.
template <int NROWS>
struct alignas(64) sign_masks_t {
    uint32_t v[NROWS][16];
    constexpr explicit sign_masks_t(uint32_t seed) : v{} {
        uint32_t s = seed;
        for (int i = 0; i < NROWS * 16; ++i) {
            s = s * 1664525u + 1013904223u;
            v[i / 16][i % 16] = (s & 0x80000000u) ? 0x80000000u : 0u;
        }
    }
};
inline constexpr sign_masks_t<16> SIGN_MASKS_256(SEED);
inline constexpr sign_masks_t<8> SIGN_MASKS_128(SEED);

// Sign masks for the in-register WHT stages (lane bit set -> negate before
// adding the shuffled partner: low lanes get x+y, high lanes get x-y).
alignas(64) inline constexpr uint32_t WHT_NEG_S1[16] = {
    0u, 0x80000000u, 0u, 0x80000000u, 0u, 0x80000000u, 0u, 0x80000000u,
    0u, 0x80000000u, 0u, 0x80000000u, 0u, 0x80000000u, 0u, 0x80000000u};
alignas(64) inline constexpr uint32_t WHT_NEG_S2[16] = {
    0u, 0u, 0x80000000u, 0x80000000u, 0u, 0u, 0x80000000u, 0x80000000u,
    0u, 0u, 0x80000000u, 0x80000000u, 0u, 0u, 0x80000000u, 0x80000000u};
alignas(64) inline constexpr uint32_t WHT_NEG_S4[16] = {
    0u, 0u, 0u, 0u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0u, 0u, 0u, 0u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
alignas(64) inline constexpr uint32_t WHT_NEG_S8[16] = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u,
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};

inline float reduce_add_ps(__m512 x) {
#if defined(_MSC_VER)
    __m256 lo = _mm512_castps512_ps256(x);
    __m256 hi = _mm256_castpd_ps(
        _mm512_extractf64x4_pd(_mm512_castps_pd(x), 1));
    __m256 s = _mm256_add_ps(lo, hi);
    __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s),
                           _mm256_extractf128_ps(s, 1));
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
#else
    return _mm512_reduce_add_ps(x);
#endif
}

/// `_mm512_xor_ps` requires AVX-512DQ; under the F+BW guard fall back to the
/// identical integer XOR (both are a single EVEX vxorps/vpXOR op).
inline __m512 bit_xor_ps(__m512 a, __m512 b) {
#if defined(__AVX512DQ__)
    return _mm512_xor_ps(a, b);
#else
    return _mm512_castsi512_ps(_mm512_xor_si512(
        _mm512_castps_si512(a), _mm512_castps_si512(b)));
#endif
}

inline __m512 wht_step(__m512 x, __m512 partner, const uint32_t* neg) {
    const __m512i m = _mm512_load_si512(static_cast<const void*>(neg));
    x = bit_xor_ps(x, _mm512_castsi512_ps(m));
    return _mm512_add_ps(x, partner);
}

/// 16-point Walsh-Hadamard transform entirely inside one ZMM register.
/// Steps 1 and 2 use per-128-bit-lane permutes; steps 4 and 8 use the
/// lane-crossing f32x4 shuffle. Each butterfly is x ^ neg + partner, which is
/// bit-identical to the scalar u+v / u-v pair.
inline __m512 wht_within16(__m512 x) {
    __m512 p = _mm512_permute_ps(x, 0xB1);  // lane i ^ 1
    x = wht_step(x, p, WHT_NEG_S1);
    p = _mm512_permute_ps(x, 0x4E);         // lane i ^ 2
    x = wht_step(x, p, WHT_NEG_S2);
    p = _mm512_shuffle_f32x4(x, x, 0xB1);   // lane i ^ 4
    x = wht_step(x, p, WHT_NEG_S4);
    p = _mm512_shuffle_f32x4(x, x, 0x4E);   // lane i ^ 8
    x = wht_step(x, p, WHT_NEG_S8);
    return x;
}

/// In-register WHT over `N` ZMM registers (N = 8 -> DH 128, N = 16 -> 256).
/// The four intra-register stages cover len 1,2,4,8; the inter-register
/// stages cover len 16,32,64 (and 128 for N = 16) with no memory traffic.
template <int N>
inline void fwht_regs(__m512 (&x)[N]) {
    static_assert(N == 8 || N == 16, "register FWHT expects DH 128 or 256");
    for (int r = 0; r < N; ++r) x[r] = wht_within16(x[r]);
    for (int r = 0; r < N; r += 2) {
        const __m512 u = x[r], v = x[r + 1];
        x[r] = _mm512_add_ps(u, v);
        x[r + 1] = _mm512_sub_ps(u, v);
    }
    for (int r = 0; r < N; r += 4)
        for (int j = 0; j < 2; ++j) {
            const __m512 u = x[r + j], v = x[r + j + 2];
            x[r + j] = _mm512_add_ps(u, v);
            x[r + j + 2] = _mm512_sub_ps(u, v);
        }
    for (int r = 0; r < N; r += 8)
        for (int j = 0; j < 4; ++j) {
            const __m512 u = x[r + j], v = x[r + j + 4];
            x[r + j] = _mm512_add_ps(u, v);
            x[r + j + 4] = _mm512_sub_ps(u, v);
        }
    if constexpr (N == 16) {
        for (int r = 0; r < 8; ++r) {
            const __m512 u = x[r], v = x[r + 8];
            x[r] = _mm512_add_ps(u, v);
            x[r + 8] = _mm512_sub_ps(u, v);
        }
    }
}

/// Apply the LCG sign sequence via sign-bit XOR (identical to unary minus on
/// finite values and signed zeros).
template <int N>
inline void apply_signs(__m512 (&x)[N], uint32_t seed) {
    if constexpr (N == 16) {
        if (seed == SEED) {
            for (int r = 0; r < 16; ++r) {
                const __m512i m = _mm512_load_si512(
                    static_cast<const void*>(SIGN_MASKS_256.v[r]));
                x[r] = bit_xor_ps(x[r], _mm512_castsi512_ps(m));
            }
            return;
        }
    } else if constexpr (N == 8) {
        if (seed == SEED) {
            for (int r = 0; r < 8; ++r) {
                const __m512i m = _mm512_load_si512(
                    static_cast<const void*>(SIGN_MASKS_128.v[r]));
                x[r] = bit_xor_ps(x[r], _mm512_castsi512_ps(m));
            }
            return;
        }
    }
    uint32_t s = seed;
    for (int r = 0; r < N; ++r) {
        alignas(64) uint32_t m[16];
        for (int lane = 0; lane < 16; ++lane) {
            s = s * 1664525u + 1013904223u;
            m[lane] = (s & 0x80000000u) ? 0x80000000u : 0u;
        }
        const __m512i mv = _mm512_load_si512(static_cast<const void*>(m));
        x[r] = bit_xor_ps(x[r], _mm512_castsi512_ps(mv));
    }
}

/// Exact-quantiser thresholds for the standard CB4 codebook: the midpoint
/// between adjacent centroids, with ties rounded to the higher index
/// (`x >= threshold`). Threshold 7 is the scalar `nearest` cutoff -2^-27:
/// because both float distances round to the same value for |x| <= 2^-27,
/// the old distance comparison keeps index 8 slightly below zero too.
alignas(64) inline constexpr float STD_THRESHOLDS[16] = {
    -2.3984375f,  -1.83984375f, -1.4375f,     -1.099609375f,
    -0.798828125f, -0.5224609375f, -0.25830078125f, -0x1p-27f,
    0.25830078125f, 0.5224609375f, 0.798828125f, 1.099609375f,
    1.4375f,        1.83984375f,  2.3984375f,   0.0f};

inline bool is_standard_cb(const float* cb) {
    for (int i = 0; i < 16; ++i)
        if (cb[i] != CB[i]) return false;
    return true;
}

/// Round to bf16 bits with the same round-to-nearest-even rule as
/// `float_to_bf16_bits` (integer bit arithmetic, exact for every float).
inline __m512i round_bf16_bits(__m512 x) {
    const __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(
        _mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
    return _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
}

/// Fold two 16-lane index vectors (each 0..15, dims 0..15 and 16..31) into
/// 16 packed code bytes (low nibble = even dim, high nibble = odd dim).
inline __m128i pack_nibble_pair(__m512i a, __m512i b) {
    const __m512i sh_a = _mm512_slli_epi32(a, 4);
    const __m512i sh_b = _mm512_slli_epi32(b, 4);
    const __m512i comb_a =
        _mm512_mask_mov_epi32(a, static_cast<__mmask16>(0xAAAA), sh_a);
    const __m512i comb_b =
        _mm512_mask_mov_epi32(b, static_cast<__mmask16>(0xAAAA), sh_b);
    const __m512i swap_adj = _mm512_setr_epi32(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    const __m512i sw_a = _mm512_permutexvar_epi32(swap_adj, comb_a);
    const __m512i sw_b = _mm512_permutexvar_epi32(swap_adj, comb_b);
    const __m512i sum_a = _mm512_add_epi32(comb_a, sw_a);
    const __m512i sum_b = _mm512_add_epi32(comb_b, sw_b);
    const __m512i gather = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14,
        16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i picked = _mm512_permutex2var_epi32(sum_a, gather, sum_b);
    return _mm512_cvtepi32_epi8(picked);
}

/// Vector pack implementation: vector RMS sum, normalize, signs, register
/// WHT, 15-threshold quantisation and nibble packing. FROM_BF16 selects raw
/// bf16 bits input instead of floats (no intermediate float buffer).
template <int N, bool FROM_BF16>
inline float pack_row4_impl(const void* v, uint32_t seed, const float* cb,
                            uint8_t* codes, uint16_t* rms_slot) {
    constexpr int DH = N * 16;
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    __m512 x[N];
    if constexpr (FROM_BF16) {
        const uint16_t* bits = static_cast<const uint16_t*>(v);
        for (int r = 0; r < N; ++r) {
            const __m256i w = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(bits + (size_t)r * 16));
            const __m512i d = _mm512_cvtepu16_epi32(w);
            x[r] = _mm512_castsi512_ps(_mm512_slli_epi32(d, 16));
        }
    } else {
        const float* fv = static_cast<const float*>(v);
        for (int r = 0; r < N; ++r)
            x[r] = _mm512_loadu_ps(fv + (size_t)r * 16);
    }

    // Sum of squares: four independent vector FMA accumulators hide the FMA
    // latency; reduce across lanes at the end.
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
    for (int r = 0; r < N; r += 4) {
        acc0 = _mm512_fmadd_ps(x[r], x[r], acc0);
        acc1 = _mm512_fmadd_ps(x[r + 1], x[r + 1], acc1);
        acc2 = _mm512_fmadd_ps(x[r + 2], x[r + 2], acc2);
        acc3 = _mm512_fmadd_ps(x[r + 3], x[r + 3], acc3);
    }
    const __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1),
                                     _mm512_add_ps(acc2, acc3));
    const float ss = reduce_add_ps(acc);
    const float rms = std::sqrt(ss / (float)DH);
    if (rms < 1e-8f) {
        std::memset(codes, 0, (size_t)DH / 2);
        *rms_slot = rms_to_q16(0.0f);
        return 0.0f;
    }

    const __m512 invv = _mm512_set1_ps(1.0f / rms);
    for (int r = 0; r < N; ++r) x[r] = _mm512_mul_ps(x[r], invv);
    apply_signs<N>(x, seed);
    fwht_regs<N>(x);
    const __m512 kv = _mm512_set1_ps(1.0f / std::sqrt((float)DH));
    for (int r = 0; r < N; ++r) x[r] = _mm512_mul_ps(x[r], kv);

    alignas(64) float local_th[16];
    const float* th = STD_THRESHOLDS;
    const bool std_cb = (cb == CB) || is_standard_cb(cb);
    if (!std_cb) {
        for (int c = 0; c < 15; ++c)
            local_th[c] = 0.5f * (cb[c] + cb[c + 1]);
        local_th[15] = 0.0f;
        th = local_th;
    }

    const __m512i one = _mm512_set1_epi32(1);
    for (int pair = 0; pair < N; pair += 2) {
        const __m512 a = x[pair], b = x[pair + 1];
        __m512i ia = _mm512_setzero_si512();
        __m512i ib = _mm512_setzero_si512();
        for (int c = 0; c < 15; ++c) {
            const __m512 tv = _mm512_set1_ps(th[c]);
            const __mmask16 ma = _mm512_cmp_ps_mask(a, tv, _CMP_GE_OQ);
            const __mmask16 mb = _mm512_cmp_ps_mask(b, tv, _CMP_GE_OQ);
            ia = _mm512_mask_add_epi32(ia, ma, ia, one);
            ib = _mm512_mask_add_epi32(ib, mb, ib, one);
        }
        const __m128i bytes = pack_nibble_pair(ia, ib);
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(codes + (size_t)pair * 8), bytes);
    }
    *rms_slot = rms_to_q16(rms);
    return rms;
}

/// Inverse-rotation dequantiser shared by the float and bf16 unpack paths.
/// Codes -> centroids (vpermps LUT), in-register WHT, 1/sqrt(DH), signs,
/// scale by q16 RMS; leaves the scaled float rows in `x`.
template <int N>
inline float unpack_regs(const uint8_t* codes, uint16_t rms, const float* cb,
                         __m512 (&x)[N]) {
    constexpr int DH = N * 16;
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    const __m512 lut = _mm512_loadu_ps(cb);
    const __m512i mask15 = _mm512_set1_epi32(0xF);
    const __m512i ilv_lo = _mm512_setr_epi32(
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i ilv_hi = _mm512_setr_epi32(
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    constexpr int CHUNKS = DH / 32;
    for (int k = 0; k < CHUNKS; ++k) {
        const __m128i b = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(codes + (size_t)k * 16));
        const __m512i b32 = _mm512_cvtepu8_epi32(b);
        const __m512i lo = _mm512_and_si512(b32, mask15);
        const __m512i hi = _mm512_srli_epi32(b32, 4);
        const __m512i idx0 = _mm512_permutex2var_epi32(lo, ilv_lo, hi);
        const __m512i idx1 = _mm512_permutex2var_epi32(lo, ilv_hi, hi);
        x[2 * k] = _mm512_permutexvar_ps(idx0, lut);
        x[2 * k + 1] = _mm512_permutexvar_ps(idx1, lut);
    }
    fwht_regs<N>(x);
    const __m512 kv = _mm512_set1_ps(1.0f / std::sqrt((float)DH));
    for (int r = 0; r < N; ++r) x[r] = _mm512_mul_ps(x[r], kv);
    apply_signs<N>(x, SEED);
    const float s = q16_to_rms(rms);
    const __m512 sv = _mm512_set1_ps(s);
    for (int r = 0; r < N; ++r) x[r] = _mm512_mul_ps(x[r], sv);
    return s;
}

} // namespace avx512_detail

/// Pack one float row with AVX-512 (DH = 256 or 128).
template <int DH>
inline float pack_row4_avx512(const float* v, uint32_t seed, const float* cb,
                              uint8_t* codes, uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    return avx512_detail::pack_row4_impl<DH / 16, false>(
        v, seed, cb, codes, rms_slot);
}

/// Pack one raw-bf16 row with AVX-512 (DH = 256 or 128).
template <int DH>
inline float pack_row4_bf16_avx512(const uint16_t* v, uint32_t seed,
                                   const float* cb, uint8_t* codes,
                                   uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    return avx512_detail::pack_row4_impl<DH / 16, true>(
        v, seed, cb, codes, rms_slot);
}

/// Dequantise one row to bf16-valued floats with AVX-512 (DH = 256 or 128).
template <int DH>
inline void unpack_row4_avx512(const uint8_t* codes, uint16_t rms,
                               const float* cb, float* out,
                               float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    __m512 x[DH / 16];
    const float s = avx512_detail::unpack_regs<DH / 16>(codes, rms, cb, x);
    for (int r = 0; r < DH / 16; ++r) {
        const __m512i bits = avx512_detail::round_bf16_bits(x[r]);
        _mm512_storeu_ps(out + (size_t)r * 16,
                         _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16)));
    }
    if (rms_out) *rms_out = s;
}

/// Dequantise one row directly to raw bf16 bits with AVX-512 (DH = 256/128).
template <int DH>
inline void unpack_row4_bf16_avx512(const uint8_t* codes, uint16_t rms,
                                    const float* cb, uint16_t* out,
                                    float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    static_assert(DH == 128 || DH == 256,
                  "AVX-512 row codec expects DH 128 or 256");
    __m512 x[DH / 16];
    const float s = avx512_detail::unpack_regs<DH / 16>(codes, rms, cb, x);
    for (int r = 0; r < DH / 16; ++r) {
        const __m512i bits = avx512_detail::round_bf16_bits(x[r]);
        const __m256i w = _mm512_cvtepi32_epi16(bits);
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(out + (size_t)r * 16), w);
    }
    if (rms_out) *rms_out = s;
}
#endif // __AVX512F__ && __AVX512BW__

/// Pack one K head vector (`DH` floats) into `DH/2` B of codes plus the u16
/// RMS slot. Returns the raw RMS (before quantisation).
template <int DH>
inline float pack_row_k4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes, uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 128 || DH == 256)
        return pack_row4_avx512<DH>(v, seed, cb, codes, rms_slot);
#endif
    return pack_row4_scalar<DH>(v, seed, cb, codes, rms_slot);
}

/// Pack one V head vector: the format is identical to K.
template <int DH>
inline float pack_row_v4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes, uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    return pack_row_k4<DH>(v, seed, cb, codes, rms_slot);
}

/// Pack one raw-bf16 K row into codes + RMS slot (no intermediate float row).
template <int DH>
inline float pack_row_k4_bf16(const uint16_t* v, uint32_t seed,
                              const float* cb, uint8_t* codes,
                              uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 128 || DH == 256)
        return pack_row4_bf16_avx512<DH>(v, seed, cb, codes, rms_slot);
#endif
    return pack_row4_bf16_scalar<DH>(v, seed, cb, codes, rms_slot);
}

/// Pack one raw-bf16 V row: identical format to K.
template <int DH>
inline float pack_row_v4_bf16(const uint16_t* v, uint32_t seed,
                              const float* cb, uint8_t* codes,
                              uint16_t* rms_slot) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
    return pack_row_k4_bf16<DH>(v, seed, cb, codes, rms_slot);
}

/// Dequantise one head back to bf16-valued floats: codes -> centroids, inverse
/// rotation, multiply by the 16-bit RMS, round to bf16.
template <int DH>
inline void unpack_row4(const uint8_t* codes, uint16_t rms, const float* cb,
                        float* out, float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 128 || DH == 256) {
        unpack_row4_avx512<DH>(codes, rms, cb, out, rms_out);
        return;
    }
#endif
    unpack_row4_scalar<DH>(codes, rms, cb, out, rms_out);
}

/// Dequantise one head directly to raw bf16 bits (no float round trip).
template <int DH>
inline void unpack_row4_bf16(const uint8_t* codes, uint16_t rms,
                             const float* cb, uint16_t* out,
                             float* rms_out = nullptr) {
    static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
                  "plane4 requires power-of-two DH <= MAX_DIM");
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if constexpr (DH == 128 || DH == 256) {
        unpack_row4_bf16_avx512<DH>(codes, rms, cb, out, rms_out);
        return;
    }
#endif
    unpack_row4_bf16_scalar<DH>(codes, rms, cb, out, rms_out);
}

/// Batch pack of `n` token rows of the K plane into `bo` (a KV BO described by
/// `lay`), starting at token `t0`. `rows` is token-major:
///   rows[(t - t0) * HEADS * DH + h * DH + d]
template <typename Layout>
inline void pack_plane(const Layout& lay, const float* rows, int n,
                       uint32_t seed, const float* cb, uint8_t* bo,
                       int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_k4<Layout::DH>(row + h * Layout::DH, seed, cb,
                                    lay.k_codes_at(bo, t, h),
                                    lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane` for the V plane; the two planes are byte-identical formats.
template <typename Layout>
inline void pack_plane_v(const Layout& lay, const float* rows, int n,
                         uint32_t seed, const float* cb, uint8_t* bo,
                         int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_v4<Layout::DH>(row + h * Layout::DH, seed, cb,
                                    lay.v_codes_at(bo, t, h),
                                    lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// Batch unpack of `n` token rows of the K plane into token-major
/// `out[(t - t0) * HEADS * DH + ...]`, bf16-valued floats.
template <typename Layout>
inline void unpack_plane(const Layout& lay, const uint8_t* bo, int n,
                         const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4<Layout::DH>(bo + lay.k_code_at(t, h),
                                    load_rms16(bo + lay.k_rms_at(t, h)), cb,
                                    row + h * Layout::DH);
        }
    }
}

/// `unpack_plane` for the V plane.
template <typename Layout>
inline void unpack_plane_v(const Layout& lay, const uint8_t* bo, int n,
                           const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4<Layout::DH>(bo + lay.v_code_at(t, h),
                                    load_rms16(bo + lay.v_rms_at(t, h)), cb,
                                    row + h * Layout::DH);
        }
    }
}

// ==========================================================================
// bf16-plane variants: the engine's staging plane holds bf16 rows with the
// same token-major geometry; converting it is what npu_attn_layer's
// to_packed()/to_bf16() do. Rows are `[t - t0][HEADS * DH]` raw bf16 bits.
// ==========================================================================

/// `pack_plane` from bf16 rows instead of float rows (K plane).
template <typename Layout>
inline void pack_plane_bf16(const Layout& lay, const uint16_t* rows, int n,
                            uint32_t seed, const float* cb, uint8_t* bo,
                            int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows +
            (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_k4_bf16<Layout::DH>(row + (size_t)h * Layout::DH, seed,
                                          cb, lay.k_codes_at(bo, t, h),
                                          lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane_bf16` for the V plane.
template <typename Layout>
inline void pack_plane_v_bf16(const Layout& lay, const uint16_t* rows, int n,
                              uint32_t seed, const float* cb, uint8_t* bo,
                              int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows +
            (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_v4_bf16<Layout::DH>(row + (size_t)h * Layout::DH, seed,
                                          cb, lay.v_codes_at(bo, t, h),
                                          lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// `unpack_plane` into bf16 rows (K plane).
template <typename Layout>
inline void unpack_plane_bf16(const Layout& lay, const uint8_t* bo, int n,
                              const float* cb, uint16_t* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4_bf16<Layout::DH>(
                bo + lay.k_code_at(t, h),
                load_rms16(bo + lay.k_rms_at(t, h)), cb,
                row + (size_t)h * Layout::DH);
        }
    }
}

/// `unpack_plane_bf16` for the V plane.
template <typename Layout>
inline void unpack_plane_v_bf16(const Layout& lay, const uint8_t* bo, int n,
                                const float* cb, uint16_t* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n > 1)
#endif
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4_bf16<Layout::DH>(
                bo + lay.v_code_at(t, h),
                load_rms16(bo + lay.v_rms_at(t, h)), cb,
                row + (size_t)h * Layout::DH);
        }
    }
}

/// \brief Row-codec dispatch label for the plane4 geometry.
inline std::string plane4_simd_name(const int DH) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (DH == 128 || DH == 256) return "AVX-512<" + std::to_string(DH) + ">";
#endif
    return "scalar<" + std::to_string(DH) + ">";
}

} // namespace flm::tq4

#endif // __FLM_TQ4_TQ4_PLANE4_HPP__
