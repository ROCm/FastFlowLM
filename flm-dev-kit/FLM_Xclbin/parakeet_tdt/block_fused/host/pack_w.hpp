// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file pack_w.hpp
/// \brief bf16 <-> fp32, the bfp16ebs8 block encoder / decoder (../../../bfp16_gemm/host/pack_bfp16.hpp) and the packers
///        of the fused block products: weights in each array column's stream order and the memtile activation
///        layouts of seq_gen.hpp.
#pragma once
#include <omp.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "seq_gen.hpp"

namespace parakeet_block {

inline float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return 0x7FC0;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float rbf(float f) { return bf2f(f2bf(f)); }

/// 8 bf16 -> one 9 B block: shared exponent = the largest exponent field, RNE mantissas, capped at 127
inline void encode_block(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) {
        ex[i] = (v[i] >> 7) & 0xFF;
        if (ex[i] > mx) mx = ex[i];
    }
    out[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
        if (ex[i]) mag |= 0x800000;
        const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
        int sh = 17 + mx - ex[i];
        if (sh > 31) sh = 31;
        int32_t q = s >> sh;
        const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
        if (rem > half || (rem == half && (q & 1))) q++;
        if (q > 127) q = 127;
        out[1 + i] = (uint8_t)(int8_t)q;
    }
}
/// as the cores convert (to_v64bfp16ebs8, conv_even): when a value rounds past 127 the shared exponent goes up by one
/// and all 8 are rounded again at it, instead of capping at 127
inline void encode_block_hw(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) {
        ex[i] = (v[i] >> 7) & 0xFF;
        if (ex[i] > mx) mx = ex[i];
    }
    for (int bump = 0; bump < 2; bump++) {
        bool over = false;
        for (int i = 0; i < 8; i++) {
            int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
            if (ex[i]) mag |= 0x800000;
            const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
            int sh = 17 + mx + bump - ex[i];
            if (sh > 31) sh = 31;
            int32_t q = s >> sh;
            const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
            if (rem > half || (rem == half && (q & 1))) q++;
            if (q > 127) over = true;
            out[1 + i] = (uint8_t)(int8_t)q;
        }
        out[0] = (uint8_t)(mx + bump);
        if (!over) return;
    }
}
inline void decode_block(float* v, const uint8_t* in) {
    for (int i = 0; i < 8; i++) v[i] = std::ldexp((float)(int8_t)in[1 + i], (int)in[0] - 133);
}

/// v[0..8) in place: bf16, then the bfp16 block value as the cores round it
inline void bfp16_round8(float* v) {
    uint16_t b[8];
    uint8_t blk[9];
    for (int i = 0; i < 8; i++) b[i] = f2bf(v[i]);
    encode_block_hw(blk, b);
    decode_block(v, blk);
}

/// W [N][K] of a product whose first chunk is chunk g0 of every column's stream: chunk (j, kc) of column c is
/// [4 jp][16 k tiles][2][8 columns][9 B] of columns 512 j + 64 c + [0, 64), at stream (c, g % 2), place g / 2
inline void pack_w(uint8_t* dst, const float* W, int N, int K, size_t g0, size_t stream_chunks) {
    const int KC = K / 128, NB = N / 512;
    const size_t chunk_bytes = block_fused::CHUNK_WORDS * 4;
#pragma omp parallel for
    for (int n = 0; n < N; n++) {
        const int j = n / 512, c = (n / 64) % 8, jp = (n / 16) % 4, j2 = (n / 8) % 2, c8 = n % 8;
        for (int kc = 0; kc < KC; kc++) {
            const size_t g = g0 + (size_t)j * KC + kc;
            uint8_t* chunk = dst + (((size_t)c * 2 + g % 2) * stream_chunks + g / 2) * chunk_bytes;
            for (int kt = 0; kt < 16; kt++) {
                uint16_t v[8];
                for (int i = 0; i < 8; i++) v[i] = f2bf(W[(size_t)n * K + kc * 128 + kt * 8 + i]);
                encode_block(chunk + ((jp * 16 + kt) * 2 + j2) * 72 + c8 * 9, v);
            }
        }
    }
    (void)NB;
}

/// the activation row of strip s, row i of core row r
inline size_t strip_row(uint32_t S, uint32_t r, uint32_t s, uint32_t i) { return (size_t)r * 16 * S + 16 * s + i; }

/// offset in memtile m's bfp16 region (K columns) of the strip (k chunk kc, strip s); kc must be one of m's
inline size_t l2_strip_off(uint32_t S, uint32_t kc) {
    const uint32_t j = kc / 4, q = kc % 2;
    return ((size_t)j * S * 2 + q) * 2304;
}

/// bf16 x [T][K] (row pitch ld) -> the 8 memtile images of seq_gen.hpp's bfp16 layout at dst + m pitch, rounded as the
/// cores round; rows >= T are zero
inline void pack_l2(uint8_t* dst, size_t pitch, const uint16_t* x, int T, int K, size_t ld, uint32_t S) {
    const uint32_t KC = K / 128;
#pragma omp parallel for collapse(2)
    for (int r = 0; r < 4; r++)
        for (uint32_t kc = 0; kc < KC; kc++) {
            const uint32_t m = 2 * r + (kc / 2) % 2;
            for (uint32_t s = 0; s < S; s++) {
                uint8_t* strip = dst + m * pitch + l2_strip_off(S, kc) + (size_t)s * 2 * 2304;
                for (int kt = 0; kt < 16; kt++)
                    for (int i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        uint16_t v[8] = {};
                        if ((int)row < T) std::memcpy(v, x + row * ld + kc * 128 + kt * 8, 16);
                        encode_block_hw(strip + ((kt * 2 + i / 8) * 8 + i % 8) * 9, v);
                    }
            }
        }
}

/// the inverse of pack_l2 for rows < T: fp32 [T][K]
inline void unpack_l2(float* x, const uint8_t* src, size_t pitch, int T, int K, uint32_t S) {
    const uint32_t KC = K / 128;
    for (uint32_t r = 0; r < 4; r++)
        for (uint32_t kc = 0; kc < KC; kc++) {
            const uint32_t m = 2 * r + (kc / 2) % 2;
            for (uint32_t s = 0; s < S; s++) {
                const uint8_t* strip = src + m * pitch + l2_strip_off(S, kc) + (size_t)s * 2 * 2304;
                for (int kt = 0; kt < 16; kt++)
                    for (int i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        if ((int)row >= T) continue;
                        decode_block(x + row * K + kc * 128 + kt * 8, strip + ((kt * 2 + i / 8) * 8 + i % 8) * 9);
                    }
            }
        }
}

/// a bf16 y region (N columns, [j][s][k 4][16 rows][64 columns] per memtile) -> y [T][N]
inline void unpack_l2_bf16(uint16_t* y, const uint8_t* src, size_t pitch, int T, int N, uint32_t S) {
    for (uint32_t m = 0; m < 8; m++) {
        const uint32_t r = m / 2, h = m % 2;
        const uint16_t* base = (const uint16_t*)(src + m * pitch);
        for (int j = 0; j < N / 512; j++)
            for (uint32_t s = 0; s < S; s++)
                for (uint32_t k = 0; k < 4; k++)
                    for (uint32_t i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        if ((int)row >= T) continue;
                        const uint16_t* blk = base + ((((size_t)j * S + s) * 4 + k) * 16 + i) * 64;
                        std::memcpy(y + row * N + 512 * j + 64 * (4 * h + k), blk, 128);
                    }
    }
}

}  // namespace parakeet_block
