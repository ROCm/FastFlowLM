// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_npu_pack.hpp
/// \brief Host packers of the fused encoder block (parakeet_tdt_npu_seq.hpp layouts): bfp16 blocks (8 values, one shared
///        exponent), weights in each array column's stream order, the memtile image of a bfp16 x, the bf16 y read-back,
///        column slabs and the glue passes' parameter chunks. Copies of FLM_Xclbin/parakeet_tdt/block_fused/host/pack_w.hpp
///        and glue_test.hpp's packers.
#pragma once
#include <omp.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "parakeet_tdt_npu_seq.hpp"

namespace parakeet_tdt_pack {

namespace sq = parakeet_tdt_seq;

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

/// 8 bf16 -> one 9 B block (weights): shared exponent = the largest exponent field, RNE mantissas, capped at 127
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

/// activations, as the cores convert: a value that rounds past 127 raises the shared exponent by one and all 8 are
/// rounded again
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

/// W [N][K] bf16 bits whose first chunk is chunk g0 of every column's stream: chunk (j, kc) of column c is
/// [4 jp][16 k tiles][2][8 columns][9 B] of columns 512 j + 64 c + [0, 64), at stream (c, g % 2), place g / 2
inline void pack_w(uint8_t* dst, const uint16_t* W, int N, int K, size_t g0, size_t stream_chunks, int threads) {
    const int KC = K / 128;
    const size_t chunk_bytes = (size_t)sq::CHUNK_WORDS * 4;
#pragma omp parallel for num_threads(threads)
    for (int n = 0; n < N; n++) {
        const int j = n / 512, c = (n / 64) % 8, jp = (n / 16) % 4, j2 = (n / 8) % 2, c8 = n % 8;
        for (int kc = 0; kc < KC; kc++) {
            const size_t g = g0 + (size_t)j * KC + kc;
            uint8_t* chunk = dst + (((size_t)c * 2 + g % 2) * stream_chunks + g / 2) * chunk_bytes;
            for (int kt = 0; kt < 16; kt++)
                encode_block(chunk + ((jp * 16 + kt) * 2 + j2) * 72 + c8 * 9, W + (size_t)n * K + kc * 128 + kt * 8);
        }
    }
}

/// the activation row of strip s, row i of core row r
inline size_t strip_row(uint32_t S, uint32_t r, uint32_t s, uint32_t i) { return (size_t)r * 16 * S + 16 * s + i; }

/// bf16 x [T][K] (row pitch ld) -> the 8 memtile images of the bfp16 layout at dst + m pitch, rounded as the cores round;
/// rows >= T are zero
inline void pack_l2(uint8_t* dst, size_t pitch, const uint16_t* x, int T, int K, size_t ld, uint32_t S, int threads) {
    const int KC = K / 128;
#pragma omp parallel for num_threads(threads)
    for (int rk = 0; rk < 4 * KC; rk++) {
        const uint32_t r = (uint32_t)(rk / KC), kc = (uint32_t)(rk % KC);
        const uint32_t m = 2 * r + (kc / 2) % 2;
        const size_t l2 = ((size_t)(kc / 4) * S * 2 + kc % 2) * 2304;
        for (uint32_t s = 0; s < S; s++) {
            uint8_t* strip = dst + m * pitch + l2 + (size_t)s * 2 * 2304;
            for (int kt = 0; kt < 16; kt++)
                for (int i = 0; i < 16; i++) {
                    const size_t row = strip_row(S, r, s, (uint32_t)i);
                    uint16_t v[8] = {};
                    if ((int)row < T) std::memcpy(v, x + row * ld + kc * 128 + kt * 8, 16);
                    encode_block_hw(strip + ((kt * 2 + i / 8) * 8 + i % 8) * 9, v);
                }
        }
    }
}

/// a bf16 y region (N columns, [j][s][k 4][16 rows][64 columns] per memtile) -> fp32 y [T][N]
inline void unpack_y(float* y, const uint8_t* src, size_t pitch, int T, int N, uint32_t S, int threads) {
    const int J = N / 512;
#pragma omp parallel for num_threads(threads)
    for (int mj = 0; mj < 8 * J; mj++) {
        const uint32_t m = (uint32_t)(mj / J), r = m / 2, h = m % 2;
        const int j = mj % J;
        const uint16_t* base = (const uint16_t*)(src + m * pitch);
        for (uint32_t s = 0; s < S; s++)
            for (uint32_t k = 0; k < 4; k++)
                for (uint32_t i = 0; i < 16; i++) {
                    const size_t row = strip_row(S, r, s, i);
                    if ((int)row >= T) continue;
                    const uint16_t* blk = base + ((((size_t)j * S + s) * 4 + k) * 16 + i) * 64;
                    float* o = y + row * N + 512 * j + 64 * (4 * h + k);
                    for (int c = 0; c < 64; c++) o[c] = bf2f(blk[c]);
                }
    }
}

/// fp32 x [T][1024] -> bf16 column slab (u16 view): column c, chunk 2 s + j = [r 4][16 rows][64 columns 512 j + 64 c ...];
/// strips s < SP (rows of strips >= S and rows >= T are zero)
inline void pack_slab(uint16_t* g, const float* x, int T, uint32_t S, uint32_t SP, int threads) {
    constexpr int D = 1024;
#pragma omp parallel for num_threads(threads)
    for (int c = 0; c < 8; c++)
        for (uint32_t s = 0; s < SP; s++)
            for (uint32_t j = 0; j < 2; j++)
                for (uint32_t r = 0; r < 4; r++)
                    for (uint32_t i = 0; i < 16; i++) {
                        uint16_t* d = g + 2 * ((size_t)c * sq::SLAB_COL_WORDS + (2 * s + j) * sq::SLAB_WORDS + r * 512) + 64 * i;
                        const size_t row = strip_row(S, r, s, i);
                        if (s < S && (int)row < T) {
                            const float* src = x + row * D + 512 * j + 64 * c;
                            for (int q = 0; q < 64; q++) d[q] = f2bf(src[q]);
                        } else {
                            std::memset(d, 0, 128);
                        }
                    }
}

/// a column slab -> fp32 x [T][1024] (bf16 values)
inline void unpack_slab(float* x, const uint16_t* g, int T, uint32_t S, int threads) {
    constexpr int D = 1024;
#pragma omp parallel for num_threads(threads)
    for (int c = 0; c < 8; c++)
        for (uint32_t s = 0; s < S; s++)
            for (uint32_t j = 0; j < 2; j++)
                for (uint32_t r = 0; r < 4; r++)
                    for (uint32_t i = 0; i < 16; i++) {
                        const size_t row = strip_row(S, r, s, i);
                        if ((int)row >= T) continue;
                        const uint16_t* src = g + 2 * ((size_t)c * sq::SLAB_COL_WORDS + (2 * s + j) * sq::SLAB_WORDS + r * 512) + 64 * i;
                        float* d = x + row * D + 512 * j + 64 * c;
                        for (int q = 0; q < 64; q++) d[q] = bf2f(src[q]);
                    }
}

/// LN params chunk per array column c: gamma1, beta1, gamma2, beta2 of its 128 columns (512 j + 64 c + i)
inline void pack_ln_params(float* p, const float* g1, const float* b1, const float* g2, const float* b2) {
    const float* v[4] = {g1, b1, g2, b2};
    for (int c = 0; c < 8; c++) {
        float* d = p + (size_t)c * sq::CHUNK_WORDS;
        std::memset(d, 0, (size_t)sq::CHUNK_WORDS * 4);
        for (int a = 0; a < 4; a++)
            for (int j = 0; j < 2; j++)
                for (int i = 0; i < 64; i++) d[128 * a + 64 * j + i] = v[a][512 * j + 64 * c + i];
    }
}

/// conv params of half j (channels 512 j ...) per array column c: the taps (BatchNorm scale folded in, fp32) as three
/// bf16 parts [9][3][64], then the BatchNorm shift [64] at word 864
inline void pack_conv_params(float* p, int j, const float* dw /* [1024][9] */, const float* bn_scale, const float* bn_shift) {
    for (int c = 0; c < 8; c++) {
        float* d = p + (size_t)c * sq::CHUNK_WORDS;
        std::memset(d, 0, (size_t)sq::CHUNK_WORDS * 4);
        uint16_t* taps = (uint16_t*)d;
        for (int i = 0; i < 64; i++) {
            const int ch = 512 * j + 64 * c + i;
            for (int k = 0; k < 9; k++) {
                const float w = dw[ch * 9 + k] * bn_scale[ch];
                const uint16_t hi = f2bf(w), mid = f2bf(w - bf2f(hi)), lo = f2bf(w - bf2f(hi) - bf2f(mid));
                taps[192 * k + i] = hi;
                taps[192 * k + 64 + i] = mid;
                taps[192 * k + 128 + i] = lo;
            }
            d[864 + i] = bn_shift[ch];
        }
    }
}

}  // namespace parakeet_tdt_pack
