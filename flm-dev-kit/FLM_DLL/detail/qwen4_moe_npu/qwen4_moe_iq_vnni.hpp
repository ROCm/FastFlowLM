// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// IQ* block layouts and codebook definitions follow ggml (MIT License, https://github.com/ggml-org/llama.cpp).
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_iq_vnni.hpp
/// \brief High-throughput AVX-512BW + VNNI kernels for ggml IQ* codebook formats
///        (`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`),
///        enabling zero-requantization execution of GSQ-RCO GGUF experts on Host-MoE.
#pragma once

#include "qwen4_moe_iq_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#ifndef Q4M_VNNI_AVX512
#if defined(__AVX512F__) && defined(__AVX512BW__) && (defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__)))
#define Q4M_VNNI_AVX512 1
#else
#define Q4M_VNNI_AVX512 0
#endif
#endif

namespace q4m {
namespace vnni {

// ============================================================================
// Unified Host-MoE weight format enum (covers Q3_A32/Q2_A32 and all 7 ggml IQ* types)
// ============================================================================
enum class MoeWeightFmt : uint8_t {
    NONE    = 0,
    Q3_A32  = 1,   // 116 B / 256 w (3.625 bpw)
    Q2_A32  = 2,   //  84 B / 256 w (2.625 bpw)
    IQ1_S   = 3,   //  50 B / 256 w (1.5625 bpw, ggml_type 19)
    IQ1_M   = 4,   //  56 B / 256 w (1.7500 bpw, ggml_type 29)
    IQ2_XXS = 5,   //  66 B / 256 w (2.0625 bpw, ggml_type 16)
    IQ2_XS  = 6,   //  74 B / 256 w (2.3125 bpw, ggml_type 17)
    IQ2_S   = 7,   //  82 B / 256 w (2.5625 bpw, ggml_type 22)
    IQ3_XXS = 8,   //  98 B / 256 w (3.0625 bpw, ggml_type 18)
    IQ3_S   = 9,   // 110 B / 256 w (3.4375 bpw, ggml_type 21)
};

inline constexpr bool is_iq_fmt(MoeWeightFmt f) {
    return static_cast<uint8_t>(f) >= static_cast<uint8_t>(MoeWeightFmt::IQ1_S);
}

inline constexpr size_t moe_fmt_block_bytes(MoeWeightFmt f) {
    switch (f) {
        case MoeWeightFmt::Q3_A32:  return 116;
        case MoeWeightFmt::Q2_A32:  return 84;
        case MoeWeightFmt::IQ1_S:   return 50;
        case MoeWeightFmt::IQ1_M:   return 56;
        case MoeWeightFmt::IQ2_XXS: return 66;
        case MoeWeightFmt::IQ2_XS:  return 74;
        case MoeWeightFmt::IQ2_S:   return 82;
        case MoeWeightFmt::IQ3_XXS: return 98;
        case MoeWeightFmt::IQ3_S:   return 110;
        default:                    return 0;
    }
}

inline constexpr const char* moe_fmt_suffix(MoeWeightFmt f) {
    switch (f) {
        case MoeWeightFmt::Q3_A32:  return ".q3_a32";
        case MoeWeightFmt::Q2_A32:  return ".q2_a32";
        case MoeWeightFmt::IQ1_S:   return ".iq1_s";
        case MoeWeightFmt::IQ1_M:   return ".iq1_m";
        case MoeWeightFmt::IQ2_XXS: return ".iq2_xxs";
        case MoeWeightFmt::IQ2_XS:  return ".iq2_xs";
        case MoeWeightFmt::IQ2_S:   return ".iq2_s";
        case MoeWeightFmt::IQ3_XXS: return ".iq3_xxs";
        case MoeWeightFmt::IQ3_S:   return ".iq3_s";
        default:                    return "";
    }
}

inline constexpr const char* moe_fmt_name(MoeWeightFmt f) {
    switch (f) {
        case MoeWeightFmt::Q3_A32:  return "Q3_A32";
        case MoeWeightFmt::Q2_A32:  return "Q2_A32";
        case MoeWeightFmt::IQ1_S:   return "IQ1_S";
        case MoeWeightFmt::IQ1_M:   return "IQ1_M";
        case MoeWeightFmt::IQ2_XXS: return "IQ2_XXS";
        case MoeWeightFmt::IQ2_XS:  return "IQ2_XS";
        case MoeWeightFmt::IQ2_S:   return "IQ2_S";
        case MoeWeightFmt::IQ3_XXS: return "IQ3_XXS";
        case MoeWeightFmt::IQ3_S:   return "IQ3_S";
        default:                    return "NONE";
    }
}

// ============================================================================
// Exact ggml IQ* block structs (all 256 weights per super-block)
// ============================================================================
#pragma pack(push, 1)
struct BlockIQ2XXS {
    uint16_t d;
    uint16_t qs[32];
};
struct BlockIQ2XS {
    uint16_t d;
    uint16_t qs[32];
    uint8_t  scales[8];
};
struct BlockIQ2S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
struct BlockIQ3XXS {
    uint16_t d;
    uint8_t  qs[96];
};
struct BlockIQ3S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
struct BlockIQ1S {
    uint16_t d;
    uint8_t  qs[32];
    uint16_t qh[8];
};
struct BlockIQ1M {
    uint8_t qs[32];
    uint8_t qh[16];
    uint8_t scales[8];
};
#pragma pack(pop)

static_assert(sizeof(BlockIQ2XXS) == 66,  "BlockIQ2XXS must be 66 B");
static_assert(sizeof(BlockIQ2XS)  == 74,  "BlockIQ2XS must be 74 B");
static_assert(sizeof(BlockIQ2S)   == 82,  "BlockIQ2S must be 82 B");
static_assert(sizeof(BlockIQ3XXS) == 98,  "BlockIQ3XXS must be 98 B");
static_assert(sizeof(BlockIQ3S)   == 110, "BlockIQ3S must be 110 B");
static_assert(sizeof(BlockIQ1S)   == 50,  "BlockIQ1S must be 50 B");
static_assert(sizeof(BlockIQ1M)   == 56,  "BlockIQ1M must be 56 B");

inline float iq_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// ============================================================================
// Per-256 Q8_K activation vector (strictly clamped to [-127, 127] so -x never overflows)
// ============================================================================
template <int MAX_SB>
struct QuantXQ8KT {
    static constexpr int MAX_SUPERBLOCKS = MAX_SB;
    alignas(64) int8_t qs[MAX_SB * 256];
    float d[MAX_SB];
    int16_t bsums8[MAX_SB * 32];  // sum of each 8-element slice (exact for IQ1_S & IQ1_M)

    inline void quantize(const float* x, int dim) {
        const int n_sb = dim / 256;
        for (int b = 0; b < n_sb; ++b) {
            const float* xb = x + b * 256;
            int8_t* dst = qs + b * 256;
            int16_t* bs = bsums8 + b * 32;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            __m512 vmax = _mm512_setzero_ps();
            for (int i = 0; i < 256; i += 16) {
                vmax = _mm512_max_ps(vmax, _mm512_abs_ps(_mm512_loadu_ps(xb + i)));
            }
            const float amax = _mm512_reduce_max_ps(vmax);
            const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            d[b] = scale;
            const __m512 v_inv = _mm512_set1_ps(inv);
            const __m512 v_lo = _mm512_set1_ps(-127.0f);
            const __m512 v_hi = _mm512_set1_ps(127.0f);
            const __m512i v_ones = _mm512_set1_epi8(1);
            for (int c = 0; c < 4; ++c) {
                const float* xc = xb + c * 64;
                auto q16 = [&](const float* p) -> __m128i {
                    const __m512 v = _mm512_min_ps(v_hi, _mm512_max_ps(v_lo,
                        _mm512_roundscale_ps(_mm512_mul_ps(_mm512_loadu_ps(p), v_inv),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                    return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v));
                };
                const __m128i r0 = q16(xc);
                const __m128i r1 = q16(xc + 16);
                const __m128i r2 = q16(xc + 32);
                const __m128i r3 = q16(xc + 48);
                const __m256i lo32 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
                const __m256i hi32 = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
                const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(lo32), hi32, 1);
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + c * 64), q64);
                // Sum each 8-byte lane using maddubs(1, q64) -> 32 int16 sums of 2, then pairwise horizontal adds
                const __m512i s2 = _mm512_maddubs_epi16(v_ones, q64);       // 32 x int16 (pairs)
                const __m512i s4 = _mm512_madd_epi16(s2, _mm512_set1_epi16(1)); // 16 x int32 (quads)
                alignas(64) int32_t tmp16[16];
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(tmp16), s4);
                for (int g = 0; g < 8; ++g) {
                    bs[c * 8 + g] = static_cast<int16_t>(tmp16[2 * g] + tmp16[2 * g + 1]);
                }
            }
#else
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) {
                const float av = std::fabs(xb[i]);
                if (av > amax) amax = av;
            }
            const float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            d[b] = scale;
            for (int g = 0; g < 32; ++g) {
                int s8 = 0;
                for (int j = 0; j < 8; ++j) {
                    const int qi = std::max(-127, std::min(127, static_cast<int>(std::lrintf(xb[g * 8 + j] * inv))));
                    dst[g * 8 + j] = static_cast<int8_t>(qi);
                    s8 += qi;
                }
                bs[g] = static_cast<int16_t>(s8);
            }
#endif
        }
    }
};

using QuantXQ8K      = QuantXQ8KT<16>;  // supports dim <= 4096 (D = 2048 -> 8 super-blocks, 2.3 KB)
using QuantXQ8KInter = QuantXQ8KT<2>;   // supports inter <= 512 (inter = 512 -> 2 super-blocks, 584 B)

// ============================================================================
// Chunk unpack helpers (returns 64 weights in __m512i + 64-bit sign mask + 4-way int32 scale vector)
// ============================================================================
#if Q4M_VNNI_AVX512

inline __m512i iq_scale2_i32(int32_t s0, int32_t s1) {
    return _mm512_mask_mov_epi32(_mm512_set1_epi32(s0), static_cast<__mmask16>(0xFF00), _mm512_set1_epi32(s1));
}

inline __m512i iq_scale4_i32(int32_t s0, int32_t s1, int32_t s2, int32_t s3) {
    const __m128i lo = _mm_setr_epi32(s0, s1, s2, s3);
    const __m512i bcast = _mm512_broadcast_i32x4(lo);
    const __m512i perm = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    return _mm512_permutexvar_epi32(perm, bcast);
}

inline int32_t iq_hsum_i32x4(__m128i v) {
    const __m128i hi = _mm_unpackhi_epi64(v, v);
    const __m128i s = _mm_add_epi32(v, hi);
    return _mm_cvtsi128_si32(s) + _mm_extract_epi32(s, 1);
}

inline void unpack_iq2_xxs_c64(const BlockIQ2XXS& sb, int c, __m512i& w_u8, __mmask64& sm, __m512i& v_sc) {
    uint32_t a0[2], a1[2];
    std::memcpy(a0, sb.qs + (2 * c) * 4, 8);
    std::memcpy(a1, sb.qs + (2 * c + 1) * 4, 8);
    const uint8_t* i0 = reinterpret_cast<const uint8_t*>(&a0[0]);
    const uint8_t* i1 = reinterpret_cast<const uint8_t*>(&a1[0]);
    w_u8 = _mm512_set_epi64(
        static_cast<long long>(iq2xxs_grid[i1[3]]), static_cast<long long>(iq2xxs_grid[i1[2]]),
        static_cast<long long>(iq2xxs_grid[i1[1]]), static_cast<long long>(iq2xxs_grid[i1[0]]),
        static_cast<long long>(iq2xxs_grid[i0[3]]), static_cast<long long>(iq2xxs_grid[i0[2]]),
        static_cast<long long>(iq2xxs_grid[i0[1]]), static_cast<long long>(iq2xxs_grid[i0[0]])
    );
    const uint32_t s0 = static_cast<uint32_t>(ksigns_iq2xs[a0[1] & 127u])
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0[1] >> 7) & 127u]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0[1] >> 14) & 127u]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0[1] >> 21) & 127u]) << 24);
    const uint32_t s1 = static_cast<uint32_t>(ksigns_iq2xs[a1[1] & 127u])
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1[1] >> 7) & 127u]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1[1] >> 14) & 127u]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1[1] >> 21) & 127u]) << 24);
    sm = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
    v_sc = iq_scale2_i32(static_cast<int32_t>(2u * (a0[1] >> 28) + 1u),
                         static_cast<int32_t>(2u * (a1[1] >> 28) + 1u));
}

inline void unpack_iq2_xs_c64(const BlockIQ2XS& sb, int c, __m512i& w_u8, __mmask64& sm, __m512i& v_sc) {
    uint16_t q[8];
    std::memcpy(q, sb.qs + c * 8, 16);
    w_u8 = _mm512_set_epi64(
        static_cast<long long>(iq2xs_grid[q[7] & 511u]), static_cast<long long>(iq2xs_grid[q[6] & 511u]),
        static_cast<long long>(iq2xs_grid[q[5] & 511u]), static_cast<long long>(iq2xs_grid[q[4] & 511u]),
        static_cast<long long>(iq2xs_grid[q[3] & 511u]), static_cast<long long>(iq2xs_grid[q[2] & 511u]),
        static_cast<long long>(iq2xs_grid[q[1] & 511u]), static_cast<long long>(iq2xs_grid[q[0] & 511u])
    );
    const uint32_t s0 = static_cast<uint32_t>(ksigns_iq2xs[q[0] >> 9])
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[1] >> 9]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[2] >> 9]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[3] >> 9]) << 24);
    const uint32_t s1 = static_cast<uint32_t>(ksigns_iq2xs[q[4] >> 9])
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[5] >> 9]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[6] >> 9]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[q[7] >> 9]) << 24);
    sm = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
    const uint8_t sc0 = sb.scales[2 * c];
    const uint8_t sc1 = sb.scales[2 * c + 1];
    v_sc = iq_scale4_i32(2 * (sc0 & 0xFu) + 1, 2 * (sc0 >> 4) + 1,
                         2 * (sc1 & 0xFu) + 1, 2 * (sc1 >> 4) + 1);
}

inline void unpack_iq2_s_c64(const BlockIQ2S& sb, int c, __m512i& w_u8, __mmask64& sm, __m512i& v_sc) {
    const uint8_t* qs = sb.qs + c * 8;
    const uint8_t qh0 = sb.qh[2 * c];
    const uint8_t qh1 = sb.qh[2 * c + 1];
    w_u8 = _mm512_set_epi64(
        static_cast<long long>(iq2s_grid[qs[7] | ((static_cast<uint32_t>(qh1) << 2) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[6] | ((static_cast<uint32_t>(qh1) << 4) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[5] | ((static_cast<uint32_t>(qh1) << 6) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[4] | ((static_cast<uint32_t>(qh1) << 8) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[3] | ((static_cast<uint32_t>(qh0) << 2) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[2] | ((static_cast<uint32_t>(qh0) << 4) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[1] | ((static_cast<uint32_t>(qh0) << 6) & 0x300u)]),
        static_cast<long long>(iq2s_grid[qs[0] | ((static_cast<uint32_t>(qh0) << 8) & 0x300u)])
    );
    uint64_t sm_u64 = 0;
    std::memcpy(&sm_u64, sb.qs + 32 + c * 8, 8);
    sm = static_cast<__mmask64>(sm_u64);
    const uint8_t sc0 = sb.scales[2 * c];
    const uint8_t sc1 = sb.scales[2 * c + 1];
    v_sc = iq_scale4_i32(2 * (sc0 & 0xFu) + 1, 2 * (sc0 >> 4) + 1,
                         2 * (sc1 & 0xFu) + 1, 2 * (sc1 >> 4) + 1);
}

inline void unpack_iq3_xxs_c64(const BlockIQ3XXS& sb, int c, __m512i& w_u8, __mmask64& sm, __m512i& v_sc) {
    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
    const __m512i idx = _mm512_cvtepu8_epi32(q16);
    w_u8 = _mm512_i32gather_epi32(idx, iq3xxs_grid, 4);
    uint32_t a0 = 0, a1 = 0;
    std::memcpy(&a0, sb.qs + 64 + (2 * c) * 4, 4);
    std::memcpy(&a1, sb.qs + 64 + (2 * c + 1) * 4, 4);
    const uint32_t s0 = static_cast<uint32_t>(ksigns_iq2xs[a0 & 127u])
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0 >> 7) & 127u]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0 >> 14) & 127u]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a0 >> 21) & 127u]) << 24);
    const uint32_t s1 = static_cast<uint32_t>(ksigns_iq2xs[a1 & 127u])
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1 >> 7) & 127u]) << 8)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1 >> 14) & 127u]) << 16)
                      | (static_cast<uint32_t>(ksigns_iq2xs[(a1 >> 21) & 127u]) << 24);
    sm = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
    v_sc = iq_scale2_i32(static_cast<int32_t>(2u * (a0 >> 28) + 1u),
                         static_cast<int32_t>(2u * (a1 >> 28) + 1u));
}

inline void unpack_iq3_s_c64(const BlockIQ3S& sb, int c, __m512i& w_u8, __mmask64& sm, __m512i& v_sc) {
    const __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.qs + c * 16));
    __m512i idx = _mm512_cvtepu8_epi32(q16);
    const uint16_t qh16 = static_cast<uint16_t>(sb.qh[2 * c]) | (static_cast<uint16_t>(sb.qh[2 * c + 1]) << 8);
    idx = _mm512_mask_or_epi32(idx, static_cast<__mmask16>(qh16), idx, _mm512_set1_epi32(256));
    w_u8 = _mm512_i32gather_epi32(idx, iq3s_grid, 4);
    uint64_t sm_u64 = 0;
    std::memcpy(&sm_u64, sb.signs + c * 8, 8);
    sm = static_cast<__mmask64>(sm_u64);
    const uint8_t sc = sb.scales[c];
    v_sc = iq_scale2_i32(2 * (sc & 0xFu) + 1, 2 * (sc >> 4) + 1);
}

inline void unpack_iq1_s_c64(const BlockIQ1S& sb, const uint16_t qh[8], int c, __m512i& w_u8, __m512i& v_sc, int32_t& dm0, int32_t& dm1) {
    const uint16_t qh0 = qh[2 * c];
    const uint16_t qh1 = qh[2 * c + 1];
    const uint8_t* qs = sb.qs + c * 8;
    w_u8 = _mm512_set_epi64(
        static_cast<long long>(iq1s_grid_p1[qs[7] | (((qh1 >> 9) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[6] | (((qh1 >> 6) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[5] | (((qh1 >> 3) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[4] | ((qh1 & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[3] | (((qh0 >> 9) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[2] | (((qh0 >> 6) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[1] | (((qh0 >> 3) & 7u) << 8)]),
        static_cast<long long>(iq1s_grid_p1[qs[0] | ((qh0 & 7u) << 8)])
    );
    const int32_t sc0 = static_cast<int32_t>(2u * ((qh0 >> 12) & 7u) + 1u);
    const int32_t sc1 = static_cast<int32_t>(2u * ((qh1 >> 12) & 7u) + 1u);
    dm0 = sc0 * (-7 - static_cast<int>((qh0 >> 14) & 2u));
    dm1 = sc1 * (-7 - static_cast<int>((qh1 >> 14) & 2u));
    v_sc = iq_scale2_i32(sc0, sc1);
}

inline void unpack_iq1_m_c64(const BlockIQ1M& sb, const uint16_t sc[4], int c, __m512i& w_u8, __m512i& v_sc, __m128i& v_m8) {
    const uint8_t* qs = sb.qs + c * 8;
    const uint8_t* qh = sb.qh + c * 4;
    w_u8 = _mm512_set_epi64(
        static_cast<long long>(iq1s_grid_p1[qs[7] | ((static_cast<uint32_t>(qh[3]) << 4) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[6] | ((static_cast<uint32_t>(qh[3]) << 8) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[5] | ((static_cast<uint32_t>(qh[2]) << 4) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[4] | ((static_cast<uint32_t>(qh[2]) << 8) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[3] | ((static_cast<uint32_t>(qh[1]) << 4) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[2] | ((static_cast<uint32_t>(qh[1]) << 8) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[1] | ((static_cast<uint32_t>(qh[0]) << 4) & 0x700u)]),
        static_cast<long long>(iq1s_grid_p1[qs[0] | ((static_cast<uint32_t>(qh[0]) << 8) & 0x700u)])
    );
    const uint16_t scc = sc[c];
    const int32_t dl0 = static_cast<int32_t>(2u * ((scc >> 0) & 7u) + 1u);
    const int32_t dl1 = static_cast<int32_t>(2u * ((scc >> 3) & 7u) + 1u);
    const int32_t dl2 = static_cast<int32_t>(2u * ((scc >> 6) & 7u) + 1u);
    const int32_t dl3 = static_cast<int32_t>(2u * ((scc >> 9) & 7u) + 1u);
    v_sc = iq_scale4_i32(dl0, dl1, dl2, dl3);
    v_m8 = _mm_setr_epi16(
        static_cast<short>(dl0 * (-7 - static_cast<int>((qh[0] >> 2) & 2u))),
        static_cast<short>(dl0 * (-7 - static_cast<int>((qh[0] >> 6) & 2u))),
        static_cast<short>(dl1 * (-7 - static_cast<int>((qh[1] >> 2) & 2u))),
        static_cast<short>(dl1 * (-7 - static_cast<int>((qh[1] >> 6) & 2u))),
        static_cast<short>(dl2 * (-7 - static_cast<int>((qh[2] >> 2) & 2u))),
        static_cast<short>(dl2 * (-7 - static_cast<int>((qh[2] >> 6) & 2u))),
        static_cast<short>(dl3 * (-7 - static_cast<int>((qh[3] >> 2) & 2u))),
        static_cast<short>(dl3 * (-7 - static_cast<int>((qh[3] >> 6) & 2u)))
    );
}

#endif  // Q4M_VNNI_AVX512

// ============================================================================
// Reference FP32 dequantizers (used by scalar fallback & exact unit tests)
// ============================================================================
inline void dequant_iq2_xxs_block(float* y, const BlockIQ2XXS& sb) {
    const float d = iq_f16_to_f32(sb.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32[2];
        std::memcpy(aux32, sb.qs + 4 * ib32, 8);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&aux32[0]);
        const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2xxs_grid + aux8[l]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                y[ib32 * 32 + l * 8 + j] = db * static_cast<float>(g[j]) * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq2_xs_block(float* y, const BlockIQ2XS& sb) {
    const float d = iq_f16_to_f32(sb.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(sb.scales[ib32] & 0xFu)) * 0.25f,
            d * (0.5f + static_cast<float>(sb.scales[ib32] >> 4)) * 0.25f
        };
        for (int l = 0; l < 4; ++l) {
            uint16_t qv = 0;
            std::memcpy(&qv, sb.qs + 4 * ib32 + l, 2);
            const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2xs_grid + (qv & 511u));
            const uint8_t signs = ksigns_iq2xs[qv >> 9];
            for (int j = 0; j < 8; ++j) {
                y[ib32 * 32 + l * 8 + j] = db[l / 2] * static_cast<float>(g[j]) * ((signs & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq2_s_block(float* y, const BlockIQ2S& sb) {
    const float d = iq_f16_to_f32(sb.d);
    const uint8_t* qs = sb.qs;
    const uint8_t* signs = sb.qs + 32;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(sb.scales[ib32] & 0xFu)) * 0.25f,
            d * (0.5f + static_cast<float>(sb.scales[ib32] >> 4)) * 0.25f
        };
        const uint32_t qh = sb.qh[ib32];
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = qs[ib32 * 4 + l] | ((qh << (8 - 2 * l)) & 0x300u);
            const uint8_t* g = reinterpret_cast<const uint8_t*>(iq2s_grid + idx);
            const uint8_t sg = signs[ib32 * 4 + l];
            for (int j = 0; j < 8; ++j) {
                y[ib32 * 32 + l * 8 + j] = db[l / 2] * static_cast<float>(g[j]) * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq3_xxs_block(float* y, const BlockIQ3XXS& sb) {
    const float d = iq_f16_to_f32(sb.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, sb.qs + 64 + 4 * ib32, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + sb.qs[ib32 * 8 + 2 * l + 0]);
            const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq3xxs_grid + sb.qs[ib32 * 8 + 2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[ib32 * 32 + l * 8 + j]     = db * static_cast<float>(g1[j]) * ((signs & (1u << j)) ? -1.0f : 1.0f);
                y[ib32 * 32 + l * 8 + j + 4] = db * static_cast<float>(g2[j]) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq3_s_block(float* y, const BlockIQ3S& sb) {
    const float d = iq_f16_to_f32(sb.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc = sb.scales[ib32 / 2];
        const float db = d * static_cast<float>(1 + 2 * ((ib32 & 1) ? (sc >> 4) : (sc & 0xFu)));
        const uint32_t qh = sb.qh[ib32];
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = sb.qs[ib32 * 8 + 2 * l + 0] | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = sb.qs[ib32 * 8 + 2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            const uint8_t* g1 = reinterpret_cast<const uint8_t*>(iq3s_grid + i1);
            const uint8_t* g2 = reinterpret_cast<const uint8_t*>(iq3s_grid + i2);
            const uint8_t sg = sb.signs[ib32 * 4 + l];
            for (int j = 0; j < 4; ++j) {
                y[ib32 * 32 + l * 8 + j]     = db * static_cast<float>(g1[j]) * ((sg & (1u << j)) ? -1.0f : 1.0f);
                y[ib32 * 32 + l * 8 + j + 4] = db * static_cast<float>(g2[j]) * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq1_s_block(float* y, const BlockIQ1S& sb) {
    const float d = iq_f16_to_f32(sb.d);
    for (int ib = 0; ib < 8; ++ib) {
        uint16_t qhv = 0;
        std::memcpy(&qhv, sb.qh + ib, 2);
        const float dl = d * static_cast<float>(2 * ((qhv >> 12) & 7u) + 1);
        const float delta = (qhv & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = sb.qs[ib * 4 + l] | (((qhv >> (3 * l)) & 7u) << 8);
            const uint8_t* gp1 = reinterpret_cast<const uint8_t*>(iq1s_grid_p1 + idx);
            for (int j = 0; j < 8; ++j) {
                y[ib * 32 + l * 8 + j] = dl * (static_cast<float>(static_cast<int>(gp1[j]) - 1) + delta);
            }
        }
    }
}

inline void dequant_iq1_m_block(float* y, const BlockIQ1M& sb) {
    uint16_t sc[4];
    std::memcpy(sc, sb.scales, 8);
    const uint16_t d_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                 ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = iq_f16_to_f32(d_u16);
    for (int ib = 0; ib < 8; ++ib) {
        const float dl1 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7u) + 1);
        const float dl2 = d * static_cast<float>(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7u) + 1);
        const uint8_t qh0 = sb.qh[ib * 2 + 0];
        const uint8_t qh1 = sb.qh[ib * 2 + 1];
        const uint32_t idx[4] = {
            sb.qs[ib * 4 + 0] | ((static_cast<uint32_t>(qh0) << 8) & 0x700u),
            sb.qs[ib * 4 + 1] | ((static_cast<uint32_t>(qh0) << 4) & 0x700u),
            sb.qs[ib * 4 + 2] | ((static_cast<uint32_t>(qh1) << 8) & 0x700u),
            sb.qs[ib * 4 + 3] | ((static_cast<uint32_t>(qh1) << 4) & 0x700u),
        };
        const float delta[4] = {
            (qh0 & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh0 & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh1 & 0x08u) ? -IQ1S_DELTA : IQ1S_DELTA,
            (qh1 & 0x80u) ? -IQ1S_DELTA : IQ1S_DELTA,
        };
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? dl1 : dl2;
            const uint8_t* gp1 = reinterpret_cast<const uint8_t*>(iq1s_grid_p1 + idx[l]);
            for (int j = 0; j < 8; ++j) {
                y[ib * 32 + l * 8 + j] = dl * (static_cast<float>(static_cast<int>(gp1[j]) - 1) + delta[l]);
            }
        }
    }
}

// ============================================================================
// Templated AVX-512BW + VNNI single-row & dual-row evaluators for IQ2_* / IQ3_*
// ============================================================================
template <MoeWeightFmt FMT> struct IqBlockTraits;
template <> struct IqBlockTraits<MoeWeightFmt::IQ2_XXS> {
    using Block = BlockIQ2XXS;
    static constexpr float SCALE_MUL = 0.125f;
#if Q4M_VNNI_AVX512
    static inline void unpack_c64(const Block& sb, int c, __m512i& w, __mmask64& sm, __m512i& sc) { unpack_iq2_xxs_c64(sb, c, w, sm, sc); }
#endif
    static inline void dequant(float* y, const Block& sb) { dequant_iq2_xxs_block(y, sb); }
};
template <> struct IqBlockTraits<MoeWeightFmt::IQ2_XS> {
    using Block = BlockIQ2XS;
    static constexpr float SCALE_MUL = 0.125f;
#if Q4M_VNNI_AVX512
    static inline void unpack_c64(const Block& sb, int c, __m512i& w, __mmask64& sm, __m512i& sc) { unpack_iq2_xs_c64(sb, c, w, sm, sc); }
#endif
    static inline void dequant(float* y, const Block& sb) { dequant_iq2_xs_block(y, sb); }
};
template <> struct IqBlockTraits<MoeWeightFmt::IQ2_S> {
    using Block = BlockIQ2S;
    static constexpr float SCALE_MUL = 0.125f;
#if Q4M_VNNI_AVX512
    static inline void unpack_c64(const Block& sb, int c, __m512i& w, __mmask64& sm, __m512i& sc) { unpack_iq2_s_c64(sb, c, w, sm, sc); }
#endif
    static inline void dequant(float* y, const Block& sb) { dequant_iq2_s_block(y, sb); }
};
template <> struct IqBlockTraits<MoeWeightFmt::IQ3_XXS> {
    using Block = BlockIQ3XXS;
    static constexpr float SCALE_MUL = 0.25f;
#if Q4M_VNNI_AVX512
    static inline void unpack_c64(const Block& sb, int c, __m512i& w, __mmask64& sm, __m512i& sc) { unpack_iq3_xxs_c64(sb, c, w, sm, sc); }
#endif
    static inline void dequant(float* y, const Block& sb) { dequant_iq3_xxs_block(y, sb); }
};
template <> struct IqBlockTraits<MoeWeightFmt::IQ3_S> {
    using Block = BlockIQ3S;
    static constexpr float SCALE_MUL = 1.0f;
#if Q4M_VNNI_AVX512
    static inline void unpack_c64(const Block& sb, int c, __m512i& w, __mmask64& sm, __m512i& sc) { unpack_iq3_s_c64(sb, c, w, sm, sc); }
#endif
    static inline void dequant(float* y, const Block& sb) { dequant_iq3_s_block(y, sb); }
};

template <MoeWeightFmt FMT, int M_TOK, typename QuantX>
inline void eval_iq23_row_vnni(float* out_m, const uint8_t* w_row_bytes, const QuantX* const xq[M_TOK], int cols) {
    using Traits = IqBlockTraits<FMT>;
    using Block = typename Traits::Block;
    const auto* w_row = reinterpret_cast<const Block*>(w_row_bytes);
    const int n_sb = cols / 256;
#if Q4M_VNNI_AVX512
    const __m512i v_zero = _mm512_setzero_si512();
    // Keep 512-bit vector accumulators when M_TOK <= 4 (zero per-superblock hsum);
    // switch to scalar float accumulators for larger M_TOK to avoid ZMM register spilling.
    constexpr bool VEC_ACC = (M_TOK <= 4);
    __m512 acc_v[M_TOK];
    float acc_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) acc_v[m] = _mm512_setzero_ps();
        else acc_s[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const Block& sb = w_row[b];
        const float d_sb = iq_f16_to_f32(sb.d) * Traits::SCALE_MUL;
        __m512i sb_acc[M_TOK];
        for (int m = 0; m < M_TOK; ++m) sb_acc[m] = v_zero;
        for (int c = 0; c < 4; ++c) {
            __m512i w_u8, v_sc;
            __mmask64 sm;
            Traits::unpack_c64(sb, c, w_u8, sm, v_sc);
            const int x_off = b * 256 + c * 64;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i x_adj = _mm512_mask_sub_epi8(x_i8, sm, v_zero, x_i8);
                const __m512i d16 = _mm512_dpbusd_epi32(v_zero, w_u8, x_adj);
                sb_acc[m] = _mm512_add_epi32(sb_acc[m], _mm512_mullo_epi32(d16, v_sc));
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            if constexpr (VEC_ACC) {
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[m]), _mm512_set1_ps(d_sb * xq[m]->d[b]), acc_v[m]);
            } else {
                acc_s[m] += static_cast<float>(_mm512_reduce_add_epi32(sb_acc[m])) * (d_sb * xq[m]->d[b]);
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) out_m[m] = _mm512_reduce_add_ps(acc_v[m]);
        else out_m[m] = acc_s[m];
    }
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    float w256[256];
    for (int b = 0; b < n_sb; ++b) {
        Traits::dequant(w256, w_row[b]);
        for (int m = 0; m < M_TOK; ++m) {
            float sum = 0.0f;
            const int8_t* xq_b = xq[m]->qs + b * 256;
            for (int i = 0; i < 256; ++i) sum += w256[i] * static_cast<float>(xq_b[i]);
            out_m[m] += sum * xq[m]->d[b];
        }
    }
#endif
}

template <MoeWeightFmt FMT, int M_TOK, typename QuantX>
inline void eval_iq23_dual_row_vnni(
    float* out0_m, float* out1_m,
    const uint8_t* w0_bytes, const uint8_t* w1_bytes,
    const QuantX* const xq[M_TOK], int cols
) {
#if Q4M_VNNI_AVX512
    using Traits = IqBlockTraits<FMT>;
    using Block = typename Traits::Block;
    const auto* w0_row = reinterpret_cast<const Block*>(w0_bytes);
    const auto* w1_row = reinterpret_cast<const Block*>(w1_bytes);
    const int n_sb = cols / 256;
    const __m512i v_zero = _mm512_setzero_si512();
    constexpr bool VEC_ACC = (M_TOK <= 2);
    __m512 acc0_v[M_TOK], acc1_v[M_TOK];
    float acc0_s[M_TOK], acc1_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) { acc0_v[m] = _mm512_setzero_ps(); acc1_v[m] = _mm512_setzero_ps(); }
        else { acc0_s[m] = 0.0f; acc1_s[m] = 0.0f; }
    }
    for (int b = 0; b < n_sb; ++b) {
        const Block& sb0 = w0_row[b];
        const Block& sb1 = w1_row[b];
        const float d0_sb = iq_f16_to_f32(sb0.d) * Traits::SCALE_MUL;
        const float d1_sb = iq_f16_to_f32(sb1.d) * Traits::SCALE_MUL;
        __m512i sba0[M_TOK], sba1[M_TOK];
        for (int m = 0; m < M_TOK; ++m) { sba0[m] = v_zero; sba1[m] = v_zero; }
        for (int c = 0; c < 4; ++c) {
            __m512i w0_u8, v_sc0, w1_u8, v_sc1;
            __mmask64 sm0, sm1;
            Traits::unpack_c64(sb0, c, w0_u8, sm0, v_sc0);
            Traits::unpack_c64(sb1, c, w1_u8, sm1, v_sc1);
            const int x_off = b * 256 + c * 64;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i x0 = _mm512_mask_sub_epi8(x_i8, sm0, v_zero, x_i8);
                const __m512i x1 = _mm512_mask_sub_epi8(x_i8, sm1, v_zero, x_i8);
                const __m512i d0 = _mm512_dpbusd_epi32(v_zero, w0_u8, x0);
                const __m512i d1 = _mm512_dpbusd_epi32(v_zero, w1_u8, x1);
                sba0[m] = _mm512_add_epi32(sba0[m], _mm512_mullo_epi32(d0, v_sc0));
                sba1[m] = _mm512_add_epi32(sba1[m], _mm512_mullo_epi32(d1, v_sc1));
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            const float dx = xq[m]->d[b];
            if constexpr (VEC_ACC) {
                acc0_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba0[m]), _mm512_set1_ps(d0_sb * dx), acc0_v[m]);
                acc1_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba1[m]), _mm512_set1_ps(d1_sb * dx), acc1_v[m]);
            } else {
                acc0_s[m] += static_cast<float>(_mm512_reduce_add_epi32(sba0[m])) * (d0_sb * dx);
                acc1_s[m] += static_cast<float>(_mm512_reduce_add_epi32(sba1[m])) * (d1_sb * dx);
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) {
            out0_m[m] = _mm512_reduce_add_ps(acc0_v[m]);
            out1_m[m] = _mm512_reduce_add_ps(acc1_v[m]);
        } else {
            out0_m[m] = acc0_s[m];
            out1_m[m] = acc1_s[m];
        }
    }
#else
    eval_iq23_row_vnni<FMT, M_TOK>(out0_m, w0_bytes, xq, cols);
    eval_iq23_row_vnni<FMT, M_TOK>(out1_m, w1_bytes, xq, cols);
#endif
}

// ============================================================================
// AVX-512BW + VNNI evaluators for IQ1_S and IQ1_M (shifted {0,1,2} grid + SIMD bias)
// ============================================================================
template <int M_TOK, typename QuantX>
inline void eval_iq1_s_row_vnni(float* out_m, const uint8_t* w_row_bytes, const QuantX* const xq[M_TOK], int cols) {
    const auto* w_row = reinterpret_cast<const BlockIQ1S*>(w_row_bytes);
    const int n_sb = cols / 256;
#if Q4M_VNNI_AVX512
    const __m512i v_zero = _mm512_setzero_si512();
    constexpr bool VEC_ACC = (M_TOK <= 4);
    __m512 acc_v[M_TOK];
    float acc_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) acc_v[m] = _mm512_setzero_ps();
        acc_s[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const BlockIQ1S& sb = w_row[b];
        const float d_sb = iq_f16_to_f32(sb.d);
        uint16_t qh[8];
        std::memcpy(qh, sb.qh, 16);
        __m512i sb_acc[M_TOK];
        int32_t bias_i32[M_TOK];
        for (int m = 0; m < M_TOK; ++m) { sb_acc[m] = v_zero; bias_i32[m] = 0; }
        for (int c = 0; c < 4; ++c) {
            __m512i w_u8, v_sc;
            int32_t dm0, dm1;
            unpack_iq1_s_c64(sb, qh, c, w_u8, v_sc, dm0, dm1);
            const int x_off = b * 256 + c * 64;
            const int bs_off = b * 32 + c * 8;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i d16 = _mm512_dpbusd_epi32(v_zero, w_u8, x_i8);
                sb_acc[m] = _mm512_add_epi32(sb_acc[m], _mm512_mullo_epi32(d16, v_sc));
                const int16_t* bs = xq[m]->bsums8 + bs_off;
                const int32_t s32_0 = static_cast<int32_t>(bs[0]) + bs[1] + bs[2] + bs[3];
                const int32_t s32_1 = static_cast<int32_t>(bs[4]) + bs[5] + bs[6] + bs[7];
                bias_i32[m] += dm0 * s32_0 + dm1 * s32_1;
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            const float ddx = d_sb * xq[m]->d[b];
            if constexpr (VEC_ACC) {
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[m]), _mm512_set1_ps(ddx), acc_v[m]);
                acc_s[m] += (0.125f * static_cast<float>(bias_i32[m])) * ddx;
            } else {
                acc_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sb_acc[m])) + 0.125f * static_cast<float>(bias_i32[m])) * ddx;
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + acc_s[m];
        else out_m[m] = acc_s[m];
    }
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    float w256[256];
    for (int b = 0; b < n_sb; ++b) {
        dequant_iq1_s_block(w256, w_row[b]);
        for (int m = 0; m < M_TOK; ++m) {
            float sum = 0.0f;
            const int8_t* xq_b = xq[m]->qs + b * 256;
            for (int i = 0; i < 256; ++i) sum += w256[i] * static_cast<float>(xq_b[i]);
            out_m[m] += sum * xq[m]->d[b];
        }
    }
#endif
}

template <int M_TOK, typename QuantX>
inline void eval_iq1_s_dual_row_vnni(
    float* out0_m, float* out1_m,
    const uint8_t* w0_bytes, const uint8_t* w1_bytes,
    const QuantX* const xq[M_TOK], int cols
) {
#if Q4M_VNNI_AVX512
    const auto* w0_row = reinterpret_cast<const BlockIQ1S*>(w0_bytes);
    const auto* w1_row = reinterpret_cast<const BlockIQ1S*>(w1_bytes);
    const int n_sb = cols / 256;
    const __m512i v_zero = _mm512_setzero_si512();
    constexpr bool VEC_ACC = (M_TOK <= 2);
    __m512 acc0_v[M_TOK], acc1_v[M_TOK];
    float acc0_s[M_TOK], acc1_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) { acc0_v[m] = _mm512_setzero_ps(); acc1_v[m] = _mm512_setzero_ps(); }
        acc0_s[m] = 0.0f; acc1_s[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const BlockIQ1S& sb0 = w0_row[b];
        const BlockIQ1S& sb1 = w1_row[b];
        const float d0_sb = iq_f16_to_f32(sb0.d);
        const float d1_sb = iq_f16_to_f32(sb1.d);
        uint16_t qh0[8], qh1[8];
        std::memcpy(qh0, sb0.qh, 16);
        std::memcpy(qh1, sb1.qh, 16);
        __m512i sba0[M_TOK], sba1[M_TOK];
        int32_t bi0[M_TOK], bi1[M_TOK];
        for (int m = 0; m < M_TOK; ++m) { sba0[m] = v_zero; sba1[m] = v_zero; bi0[m] = 0; bi1[m] = 0; }
        for (int c = 0; c < 4; ++c) {
            __m512i w0, vsc0, w1, vsc1;
            int32_t dm00, dm01, dm10, dm11;
            unpack_iq1_s_c64(sb0, qh0, c, w0, vsc0, dm00, dm01);
            unpack_iq1_s_c64(sb1, qh1, c, w1, vsc1, dm10, dm11);
            const int x_off = b * 256 + c * 64;
            const int bs_off = b * 32 + c * 8;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i d0 = _mm512_dpbusd_epi32(v_zero, w0, x_i8);
                const __m512i d1 = _mm512_dpbusd_epi32(v_zero, w1, x_i8);
                sba0[m] = _mm512_add_epi32(sba0[m], _mm512_mullo_epi32(d0, vsc0));
                sba1[m] = _mm512_add_epi32(sba1[m], _mm512_mullo_epi32(d1, vsc1));
                const int16_t* bs = xq[m]->bsums8 + bs_off;
                const int32_t s32_0 = static_cast<int32_t>(bs[0]) + bs[1] + bs[2] + bs[3];
                const int32_t s32_1 = static_cast<int32_t>(bs[4]) + bs[5] + bs[6] + bs[7];
                bi0[m] += dm00 * s32_0 + dm01 * s32_1;
                bi1[m] += dm10 * s32_0 + dm11 * s32_1;
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            const float dx = xq[m]->d[b];
            const float d0 = d0_sb * dx, d1 = d1_sb * dx;
            if constexpr (VEC_ACC) {
                acc0_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba0[m]), _mm512_set1_ps(d0), acc0_v[m]);
                acc1_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba1[m]), _mm512_set1_ps(d1), acc1_v[m]);
                acc0_s[m] += (0.125f * static_cast<float>(bi0[m])) * d0;
                acc1_s[m] += (0.125f * static_cast<float>(bi1[m])) * d1;
            } else {
                acc0_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sba0[m])) + 0.125f * static_cast<float>(bi0[m])) * d0;
                acc1_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sba1[m])) + 0.125f * static_cast<float>(bi1[m])) * d1;
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) {
            out0_m[m] = _mm512_reduce_add_ps(acc0_v[m]) + acc0_s[m];
            out1_m[m] = _mm512_reduce_add_ps(acc1_v[m]) + acc1_s[m];
        } else {
            out0_m[m] = acc0_s[m];
            out1_m[m] = acc1_s[m];
        }
    }
#else
    eval_iq1_s_row_vnni<M_TOK>(out0_m, w0_bytes, xq, cols);
    eval_iq1_s_row_vnni<M_TOK>(out1_m, w1_bytes, xq, cols);
#endif
}

template <int M_TOK, typename QuantX>
inline void eval_iq1_m_row_vnni(float* out_m, const uint8_t* w_row_bytes, const QuantX* const xq[M_TOK], int cols) {
    const auto* w_row = reinterpret_cast<const BlockIQ1M*>(w_row_bytes);
    const int n_sb = cols / 256;
#if Q4M_VNNI_AVX512
    const __m512i v_zero = _mm512_setzero_si512();
    constexpr bool VEC_ACC = (M_TOK <= 4);
    __m512 acc_v[M_TOK];
    float acc_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) acc_v[m] = _mm512_setzero_ps();
        acc_s[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        const BlockIQ1M& sb = w_row[b];
        uint16_t sc[4];
        std::memcpy(sc, sb.scales, 8);
        const uint16_t d_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                                     ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d_sb = iq_f16_to_f32(d_u16);
        __m512i sb_acc[M_TOK];
        __m128i bi[M_TOK];
        for (int m = 0; m < M_TOK; ++m) { sb_acc[m] = v_zero; bi[m] = _mm_setzero_si128(); }
        for (int c = 0; c < 4; ++c) {
            __m512i w_u8, v_sc;
            __m128i v_m8;
            unpack_iq1_m_c64(sb, sc, c, w_u8, v_sc, v_m8);
            const int x_off = b * 256 + c * 64;
            const int bs_off = b * 32 + c * 8;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i d16 = _mm512_dpbusd_epi32(v_zero, w_u8, x_i8);
                sb_acc[m] = _mm512_add_epi32(sb_acc[m], _mm512_mullo_epi32(d16, v_sc));
                const __m128i vbs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq[m]->bsums8 + bs_off));
                bi[m] = _mm_add_epi32(bi[m], _mm_madd_epi16(v_m8, vbs));
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            const float ddx = d_sb * xq[m]->d[b];
            const float bias_term = 0.125f * static_cast<float>(iq_hsum_i32x4(bi[m]));
            if constexpr (VEC_ACC) {
                acc_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sb_acc[m]), _mm512_set1_ps(ddx), acc_v[m]);
                acc_s[m] += bias_term * ddx;
            } else {
                acc_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sb_acc[m])) + bias_term) * ddx;
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) out_m[m] = _mm512_reduce_add_ps(acc_v[m]) + acc_s[m];
        else out_m[m] = acc_s[m];
    }
#else
    for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f;
    float w256[256];
    for (int b = 0; b < n_sb; ++b) {
        dequant_iq1_m_block(w256, w_row[b]);
        for (int m = 0; m < M_TOK; ++m) {
            float sum = 0.0f;
            const int8_t* xq_b = xq[m]->qs + b * 256;
            for (int i = 0; i < 256; ++i) sum += w256[i] * static_cast<float>(xq_b[i]);
            out_m[m] += sum * xq[m]->d[b];
        }
    }
#endif
}

template <int M_TOK, typename QuantX>
inline void eval_iq1_m_dual_row_vnni(
    float* out0_m, float* out1_m,
    const uint8_t* w0_bytes, const uint8_t* w1_bytes,
    const QuantX* const xq[M_TOK], int cols
) {
#if Q4M_VNNI_AVX512
    const auto* w0_row = reinterpret_cast<const BlockIQ1M*>(w0_bytes);
    const auto* w1_row = reinterpret_cast<const BlockIQ1M*>(w1_bytes);
    const int n_sb = cols / 256;
    const __m512i v_zero = _mm512_setzero_si512();
    constexpr bool VEC_ACC = (M_TOK <= 2);
    __m512 acc0_v[M_TOK], acc1_v[M_TOK];
    float acc0_s[M_TOK], acc1_s[M_TOK];
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) { acc0_v[m] = _mm512_setzero_ps(); acc1_v[m] = _mm512_setzero_ps(); }
        acc0_s[m] = 0.0f; acc1_s[m] = 0.0f;
    }
    for (int b = 0; b < n_sb; ++b) {
        uint16_t sc0[4], sc1[4];
        std::memcpy(sc0, w0_row[b].scales, 8);
        std::memcpy(sc1, w1_row[b].scales, 8);
        const float d0_sb = iq_f16_to_f32(static_cast<uint16_t>((sc0[0] >> 12) | ((sc0[1] >> 8) & 0x00F0u) |
                                                                ((sc0[2] >> 4) & 0x0F00u) | (sc0[3] & 0xF000u)));
        const float d1_sb = iq_f16_to_f32(static_cast<uint16_t>((sc1[0] >> 12) | ((sc1[1] >> 8) & 0x00F0u) |
                                                                ((sc1[2] >> 4) & 0x0F00u) | (sc1[3] & 0xF000u)));
        __m512i sba0[M_TOK], sba1[M_TOK];
        __m128i bi0[M_TOK], bi1[M_TOK];
        for (int m = 0; m < M_TOK; ++m) {
            sba0[m] = v_zero; sba1[m] = v_zero;
            bi0[m] = _mm_setzero_si128(); bi1[m] = _mm_setzero_si128();
        }
        for (int c = 0; c < 4; ++c) {
            __m512i w0, vsc0, w1, vsc1;
            __m128i vm0, vm1;
            unpack_iq1_m_c64(w0_row[b], sc0, c, w0, vsc0, vm0);
            unpack_iq1_m_c64(w1_row[b], sc1, c, w1, vsc1, vm1);
            const int x_off = b * 256 + c * 64;
            const int bs_off = b * 32 + c * 8;
            for (int m = 0; m < M_TOK; ++m) {
                const __m512i x_i8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xq[m]->qs + x_off));
                const __m512i d0 = _mm512_dpbusd_epi32(v_zero, w0, x_i8);
                const __m512i d1 = _mm512_dpbusd_epi32(v_zero, w1, x_i8);
                sba0[m] = _mm512_add_epi32(sba0[m], _mm512_mullo_epi32(d0, vsc0));
                sba1[m] = _mm512_add_epi32(sba1[m], _mm512_mullo_epi32(d1, vsc1));
                const __m128i vbs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xq[m]->bsums8 + bs_off));
                bi0[m] = _mm_add_epi32(bi0[m], _mm_madd_epi16(vm0, vbs));
                bi1[m] = _mm_add_epi32(bi1[m], _mm_madd_epi16(vm1, vbs));
            }
        }
        for (int m = 0; m < M_TOK; ++m) {
            const float dx = xq[m]->d[b];
            const float d0 = d0_sb * dx, d1 = d1_sb * dx;
            const float b0 = 0.125f * static_cast<float>(iq_hsum_i32x4(bi0[m]));
            const float b1 = 0.125f * static_cast<float>(iq_hsum_i32x4(bi1[m]));
            if constexpr (VEC_ACC) {
                acc0_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba0[m]), _mm512_set1_ps(d0), acc0_v[m]);
                acc1_v[m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sba1[m]), _mm512_set1_ps(d1), acc1_v[m]);
                acc0_s[m] += b0 * d0;
                acc1_s[m] += b1 * d1;
            } else {
                acc0_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sba0[m])) + b0) * d0;
                acc1_s[m] += (static_cast<float>(_mm512_reduce_add_epi32(sba1[m])) + b1) * d1;
            }
        }
    }
    for (int m = 0; m < M_TOK; ++m) {
        if constexpr (VEC_ACC) {
            out0_m[m] = _mm512_reduce_add_ps(acc0_v[m]) + acc0_s[m];
            out1_m[m] = _mm512_reduce_add_ps(acc1_v[m]) + acc1_s[m];
        } else {
            out0_m[m] = acc0_s[m];
            out1_m[m] = acc1_s[m];
        }
    }
#else
    eval_iq1_m_row_vnni<M_TOK>(out0_m, w0_bytes, xq, cols);
    eval_iq1_m_row_vnni<M_TOK>(out1_m, w1_bytes, xq, cols);
#endif
}

// ============================================================================
// Runtime format dispatchers (single-row & dual-row, M_TOK = 1..8)
// ============================================================================
template <int M_TOK, typename QuantX>
inline void eval_iq_row_m(MoeWeightFmt fmt, float* out_m, const uint8_t* w_row, const QuantX* const xq[M_TOK], int cols) {
    switch (fmt) {
        case MoeWeightFmt::IQ2_XXS: eval_iq23_row_vnni<MoeWeightFmt::IQ2_XXS, M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ2_XS:  eval_iq23_row_vnni<MoeWeightFmt::IQ2_XS,  M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ2_S:   eval_iq23_row_vnni<MoeWeightFmt::IQ2_S,   M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ3_XXS: eval_iq23_row_vnni<MoeWeightFmt::IQ3_XXS, M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ3_S:   eval_iq23_row_vnni<MoeWeightFmt::IQ3_S,   M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ1_S:   eval_iq1_s_row_vnni<M_TOK>(out_m, w_row, xq, cols); break;
        case MoeWeightFmt::IQ1_M:   eval_iq1_m_row_vnni<M_TOK>(out_m, w_row, xq, cols); break;
        default: for (int m = 0; m < M_TOK; ++m) out_m[m] = 0.0f; break;
    }
}

template <int M_TOK, typename QuantX>
inline void eval_iq_dual_row_m(
    MoeWeightFmt fmt, float* out0_m, float* out1_m,
    const uint8_t* w0_row, const uint8_t* w1_row,
    const QuantX* const xq[M_TOK], int cols
) {
    switch (fmt) {
        case MoeWeightFmt::IQ2_XXS: eval_iq23_dual_row_vnni<MoeWeightFmt::IQ2_XXS, M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ2_XS:  eval_iq23_dual_row_vnni<MoeWeightFmt::IQ2_XS,  M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ2_S:   eval_iq23_dual_row_vnni<MoeWeightFmt::IQ2_S,   M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ3_XXS: eval_iq23_dual_row_vnni<MoeWeightFmt::IQ3_XXS, M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ3_S:   eval_iq23_dual_row_vnni<MoeWeightFmt::IQ3_S,   M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ1_S:   eval_iq1_s_dual_row_vnni<M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        case MoeWeightFmt::IQ1_M:   eval_iq1_m_dual_row_vnni<M_TOK>(out0_m, out1_m, w0_row, w1_row, xq, cols); break;
        default:
            for (int m = 0; m < M_TOK; ++m) { out0_m[m] = 0.0f; out1_m[m] = 0.0f; }
            break;
    }
}

template <typename QuantX>
inline void eval_iq_row_dispatch(MoeWeightFmt fmt, float* out_m, const uint8_t* w_row, const QuantX* const* xq_ptrs, int m, int cols) {
    switch (m) {
        case 1: eval_iq_row_m<1>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 2: eval_iq_row_m<2>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 3: eval_iq_row_m<3>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 4: eval_iq_row_m<4>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 5: eval_iq_row_m<5>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 6: eval_iq_row_m<6>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 7: eval_iq_row_m<7>(fmt, out_m, w_row, xq_ptrs, cols); break;
        case 8: eval_iq_row_m<8>(fmt, out_m, w_row, xq_ptrs, cols); break;
        default: break;
    }
}

template <typename QuantX>
inline void eval_iq_dual_row_dispatch(
    MoeWeightFmt fmt, float* out0_m, float* out1_m,
    const uint8_t* w0_row, const uint8_t* w1_row,
    const QuantX* const* xq_ptrs, int m, int cols
) {
    switch (m) {
        case 1: eval_iq_dual_row_m<1>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 2: eval_iq_dual_row_m<2>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 3: eval_iq_dual_row_m<3>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 4: eval_iq_dual_row_m<4>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 5: eval_iq_dual_row_m<5>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 6: eval_iq_dual_row_m<6>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 7: eval_iq_dual_row_m<7>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        case 8: eval_iq_dual_row_m<8>(fmt, out0_m, out1_m, w0_row, w1_row, xq_ptrs, cols); break;
        default: break;
    }
}

}  // namespace vnni
}  // namespace q4m
