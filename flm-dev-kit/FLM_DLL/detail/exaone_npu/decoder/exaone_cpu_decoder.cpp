// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "exaone_cpu_decoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <stdexcept>

#include "bf16_util.hpp"
#include "../omp_threads.hpp"
#include "mapped_safetensors.hpp"

namespace exaone_cpu {

namespace {
struct prof_t { double mm = 0, att = 0, total = 0; } g_prof;
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- q4nx block geometry (see the header): 32 rows x 256 columns, one scale per row and 32 columns --------------
constexpr int ROWS_PER_BLOCK = 32;
constexpr int COLS_PER_BLOCK = 256;
constexpr int GROUP = 32;                                            // columns that share one scale
constexpr int SCALE_BYTES = (COLS_PER_BLOCK / GROUP) * ROWS_PER_BLOCK * 2;   // 512
constexpr int BLOCK_BYTES = SCALE_BYTES + ROWS_PER_BLOCK * COLS_PER_BLOCK;   // 8704
// Q4_K: u8 scales [8 groups][32 rows], u8 mins [8][32], u4 q [256 cols][32 rows] (even row in the low nibble),
// bf16 S [32], bf16 M [32] (stored negated): w = S * scale * q + M * min
constexpr int Q4K_MINS = 256;
constexpr int Q4K_QS = 512;
constexpr int Q4K_S = 4608;
constexpr int Q4K_M = 4672;
constexpr int Q4K_BLOCK_BYTES = 4736;
constexpr int TOKENS_PER_TILE = 8;                                   // 8 tokens x 2 zmm = 16 accumulator registers

struct q_matrix {
    int rows = 0;                 // output features (multiple of 32)
    int cols = 0;                 // input features (multiple of 256)
    const uint8_t* blocks = nullptr;
    bool q4k = false;             // Q4_K blocks, else Q8_0
    int block_bytes() const { return q4k ? Q4K_BLOCK_BYTES : BLOCK_BYTES; }
};

// round 16 floats to the nearest bf16 value (kept as floats), ties to even; same as bf16r() per lane
inline __m512 bf16_round_ps(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
    u = _mm512_and_si512(u, _mm512_set1_epi32((int)0xffff0000u));
    return _mm512_castsi512_ps(u);
}

// 16 bf16 (as uint16) -> 16 floats
inline __m512 load_bf16x16(const uint16_t* p) {
    __m512i w = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(w, 16));
}

// 16 floats -> the nearest bf16 values, ties to even
inline __m256i to_bf16x16(__m512 v) {
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(bf16_round_ps(v)), 16));
}

inline void store_bf16x16(uint16_t* p, __m512 v) { _mm256_storeu_si256((__m256i*)p, to_bf16x16(v)); }

/// RoPE of one head (80 values, cos / sin repeat after 40): bf16(bf16(v cos) + bf16(rotate_half(v) sin))
inline void rope_bf16(const uint16_t* v, const float* cos_t, const float* sin_t, uint16_t* out) {
    uint16_t twice[160];
    std::memcpy(twice, v, 80 * sizeof(uint16_t));
    std::memcpy(twice + 80, v, 80 * sizeof(uint16_t));
    const uint16_t* rot = twice + 40;   // v[40 ..], then v[0 .. 39]
    for (int c = 0; c < 80; c += 16) {
        const __mmask16 negate = c < 32 ? 0xFFFF : c == 32 ? 0x00FF : 0;
        const __m512i r0 = _mm512_castps_si512(load_bf16x16(rot + c));
        const __m512 r = _mm512_castsi512_ps(_mm512_mask_xor_epi32(r0, negate, r0, _mm512_set1_epi32((int)0x80000000u)));
        const __m512 a = bf16_round_ps(_mm512_mul_ps(load_bf16x16(v + c), _mm512_loadu_ps(cos_t + c)));
        const __m512 b = bf16_round_ps(_mm512_mul_ps(r, _mm512_loadu_ps(sin_t + c)));
        store_bf16x16(out + c, _mm512_add_ps(a, b));
    }
}

/// h = bf16(h + a) (no a: h as it is), then x = the RMSNorm of h with weight w (no w: no x); d is a multiple of 16
inline void residual_norm_bf16(uint16_t* h, const uint16_t* a, const float* w, uint16_t* x, int d, float eps) {
    __m512 ss = _mm512_setzero_ps();
    for (int i = 0; i < d; i += 16) {
        __m512 v = load_bf16x16(h + i);
        if (a) {
            v = bf16_round_ps(_mm512_add_ps(v, load_bf16x16(a + i)));
            store_bf16x16(h + i, v);
        }
        ss = _mm512_fmadd_ps(v, v, ss);
    }
    if (!w)
        return;
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(ss) / (float)d + eps));
    for (int i = 0; i < d; i += 16) {
        const __m512 t = bf16_round_ps(_mm512_mul_ps(load_bf16x16(h + i), r));
        store_bf16x16(x + i, _mm512_mul_ps(_mm512_loadu_ps(w + i), t));
    }
}

/// Y[t][row0 .. row0+31] = bf16( sum_c X[t][c] * W[row][c] ) for T tokens, one 32-row block row of a Q8_0 matrix.
/// Per column: dequantize the 32 int8 of that column (2 zmm, exact in fp32: bf16 scale x int8), then one broadcast
/// FMA per token. The dequantized column is reused by all T tokens, so the weight stream is read once per tile.
template <int T>
inline void block_row_tile(const uint8_t* row_blocks, int col_blocks, const float* X, int ldx, float* Y, int ldy) {
    __m512 acc[T][2];
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = _mm512_setzero_ps();

    for (int cb = 0; cb < col_blocks; ++cb) {
        const uint8_t* blk = row_blocks + (size_t)cb * BLOCK_BYTES;
        const uint16_t* scales = (const uint16_t*)blk;                       // [8 groups][32 rows] bf16
        const int8_t* q = (const int8_t*)(blk + SCALE_BYTES);                // [256 cols][32 rows]
        const float* x = X + (size_t)cb * COLS_PER_BLOCK;
        for (int g = 0; g < COLS_PER_BLOCK / GROUP; ++g) {
            const __m512 s0 = load_bf16x16(scales + g * ROWS_PER_BLOCK);
            const __m512 s1 = load_bf16x16(scales + g * ROWS_PER_BLOCK + 16);
            for (int cc = 0; cc < GROUP; ++cc) {
                const int c = g * GROUP + cc;
                const int8_t* col = q + (size_t)c * ROWS_PER_BLOCK;
                const __m512 w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)col))), s0);
                const __m512 w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(col + 16)))), s1);
                for (int t = 0; t < T; ++t) {
                    const __m512 bx = _mm512_set1_ps(x[(size_t)t * ldx + c]);
                    acc[t][0] = _mm512_fmadd_ps(w0, bx, acc[t][0]);
                    acc[t][1] = _mm512_fmadd_ps(w1, bx, acc[t][1]);
                }
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        _mm512_storeu_ps(Y + (size_t)t * ldy, bf16_round_ps(acc[t][0]));
        _mm512_storeu_ps(Y + (size_t)t * ldy + 16, bf16_round_ps(acc[t][1]));
    }
}

/// S * scale (or M * min) of rows 0-15 / 16-31 of one group, exact in fp32
inline void q4k_factors(const uint8_t* group_u8, const uint16_t* row_bf16, __m512& lo, __m512& hi) {
    const __m512 u0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)group_u8)));
    const __m512 u1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(group_u8 + 16))));
    lo = _mm512_mul_ps(u0, load_bf16x16(row_bf16));
    hi = _mm512_mul_ps(u1, load_bf16x16(row_bf16 + 16));
}

/// block_row_tile for a Q4_K matrix: w = a * q + b per column
template <int T>
inline void block_row_tile_q4k(const uint8_t* row_blocks, int col_blocks, const float* X, int ldx, float* Y, int ldy) {
    __m512 acc[T][2];
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = _mm512_setzero_ps();
    const __m128i nibble = _mm_set1_epi8(0x0F);

    for (int cb = 0; cb < col_blocks; ++cb) {
        const uint8_t* blk = row_blocks + (size_t)cb * Q4K_BLOCK_BYTES;
        const float* x = X + (size_t)cb * COLS_PER_BLOCK;
        for (int g = 0; g < COLS_PER_BLOCK / GROUP; ++g) {
            __m512 a0, a1, b0, b1;
            q4k_factors(blk + g * ROWS_PER_BLOCK, (const uint16_t*)(blk + Q4K_S), a0, a1);
            q4k_factors(blk + Q4K_MINS + g * ROWS_PER_BLOCK, (const uint16_t*)(blk + Q4K_M), b0, b1);
            for (int cc = 0; cc < GROUP; ++cc) {
                const int c = g * GROUP + cc;
                const __m128i z = _mm_loadu_si128((const __m128i*)(blk + Q4K_QS + (size_t)c * (ROWS_PER_BLOCK / 2)));
                const __m128i lo = _mm_and_si128(z, nibble), hi = _mm_and_si128(_mm_srli_epi16(z, 4), nibble);
                const __m512 q0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi)));   // rows 0-15
                const __m512 q1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_unpackhi_epi8(lo, hi)));   // rows 16-31
                const __m512 w0 = _mm512_fmadd_ps(a0, q0, b0);
                const __m512 w1 = _mm512_fmadd_ps(a1, q1, b1);
                for (int t = 0; t < T; ++t) {
                    const __m512 bx = _mm512_set1_ps(x[(size_t)t * ldx + c]);
                    acc[t][0] = _mm512_fmadd_ps(w0, bx, acc[t][0]);
                    acc[t][1] = _mm512_fmadd_ps(w1, bx, acc[t][1]);
                }
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        _mm512_storeu_ps(Y + (size_t)t * ldy, bf16_round_ps(acc[t][0]));
        _mm512_storeu_ps(Y + (size_t)t * ldy + 16, bf16_round_ps(acc[t][1]));
    }
}

// ---- int8 VNNI path --------------------------------------------------------------------------------------------------------
// Activations are quantized to int8 per 32-column group (scale = max|x| / 127, as Q8_0 does). vpdpbusd multiplies unsigned bytes with
// signed bytes, so the activation is stored with +128 (u8) and the error term 128 * sum(w) of the group is subtracted afterwards;
// sum(w) is one more vpdpbusd against a vector of ones per 4 columns, shared by all tokens of the tile.
constexpr int VNNI_TOKENS = 6;     // 6 tokens x (fp32 acc + int32 acc) x 2 zmm = 24 registers + weights/scales

struct quant_act {
    std::vector<uint8_t> q;        // [n][cols], int8 + 128
    std::vector<float> s;          // [n][cols / 32]
    std::vector<float> sum;        // [n][cols / 32], sum of the group's int8 (the Q4_K min term)
};

void quantize_activations(const float* X, int n, int cols, quant_act& out) {
    const int groups = cols / GROUP;
    out.q.resize((size_t)n * cols);
    out.s.resize((size_t)n * groups);
    out.sum.resize((size_t)n * groups);
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads()) schedule(static)
    for (int t = 0; t < n; ++t) {
        const float* x = X + (size_t)t * cols;
        for (int g = 0; g < groups; ++g) {
            const float* xg = x + g * GROUP;
            __m512 a = _mm512_max_ps(_mm512_abs_ps(_mm512_loadu_ps(xg)), _mm512_abs_ps(_mm512_loadu_ps(xg + 16)));
            const float amax = _mm512_reduce_max_ps(a);
            const float scale = amax / 127.0f;
            const float inv = scale > 0.f ? 127.0f / amax : 0.f;
            out.s[(size_t)t * groups + g] = scale;
            uint8_t* qg = out.q.data() + (size_t)t * cols + g * GROUP;
            int sum = 0;
            for (int i = 0; i < GROUP; ++i) {
                const float v = xg[i] * inv;
                const int r = (int)(v >= 0.f ? v + 0.5f : v - 0.5f);          // round half away from zero
                qg[i] = (uint8_t)(r + 128);
                sum += r;
            }
            out.sum[(size_t)t * groups + g] = (float)sum;
        }
    }
}

/// Byte indices for vpermi2b: out lane l (4 bytes) = rows (row0 + l) of the 4 consecutive columns k0..k3, which sit 32 bytes apart in the block
/// ([col][32 rows] int8): index = kj * 32 + row. Two zmm loads (4 columns = 128 B) are the two sources.
inline __m512i vnni_index(int row0) {
    alignas(64) uint8_t idx[64];
    for (int i = 0; i < 64; ++i) idx[i] = (uint8_t)((i % 4) * 32 + row0 + i / 4);
    return _mm512_load_si512((const void*)idx);
}

/// One 32-row block row of a matrix, interleaved for vpdpbusd once and reused by every token tile: per 32-column group, the 8 x 2
/// weight vectors (4 columns x 16 rows each), the error terms 128 * sum(w) of rows 0-15 / 16-31, the row scales as fp32 and,
/// for Q4_K (w = scale * q + min), the row mins.
struct packed_row_block {
    static constexpr int VECS = 8 * 2 + 2 + 2 + 2;   // weights, 128 * sum(w), scales, mins (Q4_K)
    std::vector<__m512i> v;                      // [groups][VECS]
};

void pack_row_block(const uint8_t* row_blocks, int col_blocks, packed_row_block& out) {
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i idx_lo = vnni_index(0), idx_hi = vnni_index(16);
    const int groups = col_blocks * (COLS_PER_BLOCK / GROUP);
    out.v.resize((size_t)groups * packed_row_block::VECS);
    __m512i* o = out.v.data();
    for (int cb = 0; cb < col_blocks; ++cb) {
        const uint8_t* blk = row_blocks + (size_t)cb * BLOCK_BYTES;
        const uint16_t* scales = (const uint16_t*)blk;
        const int8_t* q = (const int8_t*)(blk + SCALE_BYTES);
        for (int g = 0; g < COLS_PER_BLOCK / GROUP; ++g, o += packed_row_block::VECS) {
            __m512i wsum0 = _mm512_setzero_si512(), wsum1 = _mm512_setzero_si512();
            for (int j = 0; j < GROUP / 4; ++j) {
                const int8_t* col = q + (size_t)(g * GROUP + j * 4) * ROWS_PER_BLOCK;
                const __m512i z0 = _mm512_loadu_si512((const void*)col), z1 = _mm512_loadu_si512((const void*)(col + 64));
                const __m512i w0 = _mm512_permutex2var_epi8(z0, idx_lo, z1);                                // rows 0-15, k0..k3 per lane
                const __m512i w1 = _mm512_permutex2var_epi8(z0, idx_hi, z1);                                // rows 16-31
                wsum0 = _mm512_dpbusd_epi32(wsum0, ones, w0);
                wsum1 = _mm512_dpbusd_epi32(wsum1, ones, w1);
                o[2 * j] = w0;
                o[2 * j + 1] = w1;
            }
            o[16] = _mm512_slli_epi32(wsum0, 7);                                                               // 128 * sum(w)
            o[17] = _mm512_slli_epi32(wsum1, 7);
            o[18] = _mm512_castps_si512(load_bf16x16(scales + g * ROWS_PER_BLOCK));
            o[19] = _mm512_castps_si512(load_bf16x16(scales + g * ROWS_PER_BLOCK + 16));
        }
    }
}

/// pack_row_block for Q4_K: the nibbles widened to bytes in the same lane order
void pack_row_block_q4k(const uint8_t* row_blocks, int col_blocks, packed_row_block& out) {
    const __m512i ones = _mm512_set1_epi8(1), nibble = _mm512_set1_epi8(0x0F);
    // lane l, byte k = row (row0 + l) of column k: column k is 16 bytes on, two rows share a byte (lo | hi sources)
    const auto index = [](int row0) {
        alignas(64) uint8_t idx[64];
        for (int i = 0; i < 64; ++i) {
            const int row = row0 + i / 4;
            idx[i] = (uint8_t)((i % 4) * 16 + row / 2 + (row % 2) * 64);
        }
        return _mm512_load_si512((const void*)idx);
    };
    const __m512i idx_lo = index(0), idx_hi = index(16);
    const int groups = col_blocks * (COLS_PER_BLOCK / GROUP);
    out.v.resize((size_t)groups * packed_row_block::VECS);
    __m512i* o = out.v.data();
    for (int cb = 0; cb < col_blocks; ++cb) {
        const uint8_t* blk = row_blocks + (size_t)cb * Q4K_BLOCK_BYTES;
        for (int g = 0; g < COLS_PER_BLOCK / GROUP; ++g, o += packed_row_block::VECS) {
            __m512i wsum0 = _mm512_setzero_si512(), wsum1 = _mm512_setzero_si512();
            for (int j = 0; j < GROUP / 4; ++j) {
                const __m512i z = _mm512_loadu_si512((const void*)(blk + Q4K_QS + (size_t)(g * GROUP + j * 4) * (ROWS_PER_BLOCK / 2)));
                const __m512i lo = _mm512_and_si512(z, nibble), hi = _mm512_and_si512(_mm512_srli_epi16(z, 4), nibble);
                const __m512i w0 = _mm512_permutex2var_epi8(lo, idx_lo, hi);
                const __m512i w1 = _mm512_permutex2var_epi8(lo, idx_hi, hi);
                wsum0 = _mm512_dpbusd_epi32(wsum0, ones, w0);
                wsum1 = _mm512_dpbusd_epi32(wsum1, ones, w1);
                o[2 * j] = w0;
                o[2 * j + 1] = w1;
            }
            o[16] = _mm512_slli_epi32(wsum0, 7);
            o[17] = _mm512_slli_epi32(wsum1, 7);
            __m512 a0, a1, b0, b1;
            q4k_factors(blk + g * ROWS_PER_BLOCK, (const uint16_t*)(blk + Q4K_S), a0, a1);
            q4k_factors(blk + Q4K_MINS + g * ROWS_PER_BLOCK, (const uint16_t*)(blk + Q4K_M), b0, b1);
            o[18] = _mm512_castps_si512(a0);
            o[19] = _mm512_castps_si512(a1);
            o[20] = _mm512_castps_si512(b0);
            o[21] = _mm512_castps_si512(b1);
        }
    }
}

template <int T, bool MINS>
inline void block_row_tile_vnni(const packed_row_block& P, const quant_act& A, int t0, int cols, float* Y, int ldy) {
    const int groups = cols / GROUP;
    __m512 acc[T][2];
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = _mm512_setzero_ps();
    const __m512i* pw = P.v.data();
    for (int gg = 0; gg < groups; ++gg, pw += packed_row_block::VECS) {
        __m512i ai[T][2];
        for (int t = 0; t < T; ++t) ai[t][0] = ai[t][1] = _mm512_setzero_si512();
        const size_t xoff = (size_t)gg * GROUP;
        for (int j = 0; j < GROUP / 4; ++j) {
            const __m512i w0 = _mm512_load_si512((const void*)(pw + 2 * j)), w1 = _mm512_load_si512((const void*)(pw + 2 * j + 1));
            for (int t = 0; t < T; ++t) {
                int32_t four;
                std::memcpy(&four, A.q.data() + (size_t)(t0 + t) * cols + xoff + 4 * j, 4);
                const __m512i bx = _mm512_set1_epi32(four);
                ai[t][0] = _mm512_dpbusd_epi32(ai[t][0], bx, w0);
                ai[t][1] = _mm512_dpbusd_epi32(ai[t][1], bx, w1);
            }
        }
        const __m512i off0 = _mm512_load_si512((const void*)(pw + 16)), off1 = _mm512_load_si512((const void*)(pw + 17));
        const __m512 s0 = _mm512_castsi512_ps(_mm512_load_si512((const void*)(pw + 18)));
        const __m512 s1 = _mm512_castsi512_ps(_mm512_load_si512((const void*)(pw + 19)));
        for (int t = 0; t < T; ++t) {
            const __m512 sx = _mm512_set1_ps(A.s[(size_t)(t0 + t) * groups + gg]);
            acc[t][0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ai[t][0], off0)), _mm512_mul_ps(s0, sx), acc[t][0]);
            acc[t][1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(ai[t][1], off1)), _mm512_mul_ps(s1, sx), acc[t][1]);
        }
        if constexpr (MINS) {
            const __m512 b0 = _mm512_castsi512_ps(_mm512_load_si512((const void*)(pw + 20)));
            const __m512 b1 = _mm512_castsi512_ps(_mm512_load_si512((const void*)(pw + 21)));
            for (int t = 0; t < T; ++t) {
                const size_t at = (size_t)(t0 + t) * groups + gg;
                const __m512 sx = _mm512_set1_ps(A.s[at] * A.sum[at]);
                acc[t][0] = _mm512_fmadd_ps(b0, sx, acc[t][0]);
                acc[t][1] = _mm512_fmadd_ps(b1, sx, acc[t][1]);
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        _mm512_storeu_ps(Y + (size_t)t * ldy, bf16_round_ps(acc[t][0]));
        _mm512_storeu_ps(Y + (size_t)t * ldy + 16, bf16_round_ps(acc[t][1]));
    }
}

template <bool MINS>
inline void block_row_vnni(int T, const packed_row_block& P, const quant_act& A, int t0, int cols, float* y, int ldy) {
    switch (T) {
        case 1: block_row_tile_vnni<1, MINS>(P, A, t0, cols, y, ldy); break;
        case 2: block_row_tile_vnni<2, MINS>(P, A, t0, cols, y, ldy); break;
        case 3: block_row_tile_vnni<3, MINS>(P, A, t0, cols, y, ldy); break;
        case 4: block_row_tile_vnni<4, MINS>(P, A, t0, cols, y, ldy); break;
        case 5: block_row_tile_vnni<5, MINS>(P, A, t0, cols, y, ldy); break;
        default: block_row_tile_vnni<6, MINS>(P, A, t0, cols, y, ldy); break;
    }
}

void matmul_vnni(const q_matrix& W, const float* X, int n, float* Y) {
    static thread_local quant_act A;       // the caller thread owns it; the OpenMP team only reads it
    quantize_activations(X, n, W.cols, A);
    const int col_blocks = W.cols / COLS_PER_BLOCK;
    const int row_blocks = W.rows / ROWS_PER_BLOCK;
    const size_t row_block_bytes = (size_t)col_blocks * W.block_bytes();
    const quant_act& Ar = A;
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads()) schedule(dynamic)
    for (int rb = 0; rb < row_blocks; ++rb) {
        static thread_local packed_row_block P;   // one block row, interleaved once for all token tiles (<= 320 KB: stays in L2)
        const uint8_t* rbp = W.blocks + (size_t)rb * row_block_bytes;
        if (W.q4k) pack_row_block_q4k(rbp, col_blocks, P);
        else pack_row_block(rbp, col_blocks, P);
        for (int t0 = 0; t0 < n; t0 += VNNI_TOKENS) {
            const int T = std::min(VNNI_TOKENS, n - t0);
            float* y = Y + (size_t)t0 * W.rows + (size_t)rb * ROWS_PER_BLOCK;
            if (W.q4k) block_row_vnni<true>(T, P, Ar, t0, W.cols, y, W.rows);
            else block_row_vnni<false>(T, P, Ar, t0, W.cols, y, W.rows);
        }
    }
}

/// Y[n][rows] = bf16( X[n][cols] * W^T ), fp32 path, threads over the 32-row block rows.
void matmul_fp32(const q_matrix& W, const float* X, int n, float* Y) {
    const int col_blocks = W.cols / COLS_PER_BLOCK;
    const int row_blocks = W.rows / ROWS_PER_BLOCK;
    const size_t row_block_bytes = (size_t)col_blocks * W.block_bytes();
    const bool q4k = W.q4k;
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads()) schedule(static)
    for (int rb = 0; rb < row_blocks; ++rb) {
        const uint8_t* rbp = W.blocks + (size_t)rb * row_block_bytes;
        for (int t0 = 0; t0 < n; t0 += TOKENS_PER_TILE) {
            const int T = std::min(TOKENS_PER_TILE, n - t0);
            const float* x = X + (size_t)t0 * W.cols;
            float* y = Y + (size_t)t0 * W.rows + (size_t)rb * ROWS_PER_BLOCK;
#define EXAONE_TILE(N)                                                                  \
    case N:                                                                             \
        if (q4k) block_row_tile_q4k<N>(rbp, col_blocks, x, W.cols, y, W.rows);          \
        else block_row_tile<N>(rbp, col_blocks, x, W.cols, y, W.rows);                  \
        break;
            switch (T) {
                EXAONE_TILE(1)
                EXAONE_TILE(2)
                EXAONE_TILE(3)
                EXAONE_TILE(4)
                EXAONE_TILE(5)
                EXAONE_TILE(6)
                EXAONE_TILE(7)
                EXAONE_TILE(8)
                default: break;
            }
#undef EXAONE_TILE
        }
    }
}

/// Y[n][rows] = bf16( X[n][cols] * W^T ): int8 VNNI for several tokens (prefill), the exact fp32 path otherwise or with EXAONE_PREFILL_FP32=1
void matmul(const q_matrix& W, const float* X, int n, float* Y) {
    const double t_start = now_ms();
    struct stop { double s; ~stop() { g_prof.mm += now_ms() - s; } } stop_guard{t_start};
    static const bool force_fp32 = std::getenv("EXAONE_PREFILL_FP32") != nullptr;
    if (n >= 4 && !force_fp32) matmul_vnni(W, X, n, Y);
    else matmul_fp32(W, X, n, Y);
}

/// HF RMSNorm: fp32 statistics, x*rsqrt in fp32, round to bf16, then weight * that rounded to bf16 again.
void rmsnorm_row(const float* x, const float* w, float* y, int d, float eps) {
    float ss = 0.f;
    for (int i = 0; i < d; ++i) ss += x[i] * x[i];
    const float r = 1.0f / std::sqrt(ss / (float)d + eps);
    for (int i = 0; i < d; ++i) y[i] = bf16r(w[i] * bf16r(x[i] * r));
}

std::vector<float> load_bf16_vector(const mapped_tensor& t) {
    std::vector<float> v(t.bytes / 2);
    const uint16_t* p = (const uint16_t*)t.data;
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf2f(p[i]);
    return v;
}

q_matrix load_matrix(const mapped_safetensors& f, const std::string& name, int rows, int cols) {
    const mapped_tensor& t = f.get(name);
    if (t.dtype != "I8" || t.shape.size() != 3 || (t.shape[2] != (size_t)BLOCK_BYTES && t.shape[2] != (size_t)Q4K_BLOCK_BYTES) ||
        (int)t.shape[0] * ROWS_PER_BLOCK != rows || (int)t.shape[1] * COLS_PER_BLOCK != cols)
        throw std::runtime_error("unexpected Q8_0 / Q4_K tensor layout for " + name);
    return q_matrix{rows, cols, t.data, t.shape[2] == (size_t)Q4K_BLOCK_BYTES};
}

/// e^x for x in [-87, 88] (clamped outside): 2^n * p(r), r = x - n ln2 in [-ln2/2, ln2/2], p the degree-7 Taylor polynomial
/// (relative error < 1e-8, below fp32 rounding)
inline __m512 exp_ps(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(88.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);          // ln2 split in a high part exact in fp32 and the rest
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.0f / 5040);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f / 720));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f / 120));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f / 24));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f / 6));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(0.5f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(y, n);
}

constexpr int HEAD_DIM = 80;
constexpr int HEAD_VECS = HEAD_DIM / 16;                             // zmm registers per head
constexpr int HEAD_GROUP = 4;                                        // query heads per kv head

/// Causal attention of n new tokens (positions pos0 ..) over the cache rows [0, pos0 + n); HEAD_DIM wide heads, HEAD_GROUP query heads
/// per kv head. A work item is one kv head x ATT_TOKENS tokens. Keys and values are read in chunks of ATT_KEYS rows (they stay in L2)
/// and every chunk serves all queries of the item: scores 16 keys x 8 queries at a time from a transposed copy of the keys, then a
/// softmax per query, then the outputs per token with its heads sharing the value loads. fp32 inside, the output rounded to bf16 (as
/// the per-(token, head) loop).
constexpr int ATT_TOKENS = 32;
constexpr int ATT_KEYS = 256;
void attention_blocked(const float* q, const std::vector<uint16_t>& Kc, const std::vector<uint16_t>& Vc, int pos0, int n, int H, int KV, int DH,
                       float* att, std::vector<float>& Kt) {
    constexpr int group = HEAD_GROUP;
    const int DQ = H * DH, DK = KV * DH, L = pos0 + n, Lp = (L + 15) & ~15;
    const float scale = 1.0f / std::sqrt((float)DH);
    // keys transposed per kv head: Kt[kvh][d][j], zero beyond L
    Kt.assign((size_t)KV * DH * Lp, 0.f);
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
    for (int hd = 0; hd < KV * DH; ++hd) {
        const int kvh = hd / DH, d = hd % DH;
        float* dst = &Kt[(size_t)hd * Lp];
        for (int j = 0; j < L; ++j) dst[j] = bf2f(Kc[(size_t)j * DK + (size_t)kvh * DH + d]);
    }
    const int tblocks = (n + ATT_TOKENS - 1) / ATT_TOKENS;
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads()) schedule(dynamic)
    for (int item = 0; item < KV * tblocks; ++item) {
        const int kvh = item % KV, tb = tblocks - 1 - item / KV;   // longest rows first
        const int t0 = tb * ATT_TOKENS, tn = std::min(ATT_TOKENS, n - t0), QN = tn * group;
        const int Lmax = pos0 + t0 + tn, Lmax_p = (Lmax + 15) & ~15;
        static thread_local std::vector<float> S;
        S.resize((size_t)ATT_TOKENS * group * Lmax_p);
        const float* qp[ATT_TOKENS * group];
        for (int i = 0; i < QN; ++i) qp[i] = q + (size_t)(t0 + i / group) * DQ + (size_t)(kvh * group + i % group) * DH;
        // scores, key chunk by key chunk, 8 queries x 16 keys per register block
        const float* kt = &Kt[(size_t)kvh * DH * Lp];
        for (int c0 = 0; c0 < Lmax; c0 += ATT_KEYS) {
            const int c1 = std::min(Lmax, c0 + ATT_KEYS);
            for (int i0 = 0; i0 < QN; i0 += 8) {
                const int qn = std::min(8, QN - i0);
                const int qlen = pos0 + t0 + (i0 + qn - 1) / group + 1;   // the longest causal length in this group of queries
                for (int j0 = c0; j0 < std::min(c1, qlen); j0 += 16) {
                    __m512 acc[8];
                    for (int i = 0; i < qn; ++i) acc[i] = _mm512_setzero_ps();
                    for (int d = 0; d < DH; ++d) {
                        const __m512 kv = _mm512_loadu_ps(kt + (size_t)d * Lp + j0);
                        for (int i = 0; i < qn; ++i) acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(qp[i0 + i][d]), kv, acc[i]);
                    }
                    for (int i = 0; i < qn; ++i) _mm512_storeu_ps(&S[(size_t)(i0 + i) * Lmax_p + j0], _mm512_mul_ps(acc[i], _mm512_set1_ps(scale)));
                }
            }
        }
        // softmax per query over its own causal length; probabilities = e / sum (division, as before)
        for (int i = 0; i < QN; ++i) {
            const int len = pos0 + t0 + i / group + 1;
            float* s = &S[(size_t)i * Lmax_p];
            __m512 mx = _mm512_set1_ps(-INFINITY);
            for (int j = 0; j < len; j += 16) mx = _mm512_max_ps(mx, _mm512_mask_loadu_ps(_mm512_set1_ps(-INFINITY), (__mmask16)(len - j >= 16 ? 0xFFFF : (1u << (len - j)) - 1), s + j));
            const __m512 m = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
            __m512 sum = _mm512_setzero_ps();
            for (int j = 0; j < len; j += 16) {
                const __mmask16 k = (__mmask16)(len - j >= 16 ? 0xFFFF : (1u << (len - j)) - 1);
                const __m512 e = _mm512_maskz_mov_ps(k, exp_ps(_mm512_sub_ps(_mm512_loadu_ps(s + j), m)));
                sum = _mm512_add_ps(sum, e);
                _mm512_storeu_ps(s + j, e);
            }
            const __m512 den = _mm512_set1_ps(_mm512_reduce_add_ps(sum));
            for (int j = 0; j < len; j += 16) _mm512_storeu_ps(s + j, _mm512_div_ps(_mm512_loadu_ps(s + j), den));
        }
        // outputs, value chunk by value chunk; per token its heads share the value loads, partial sums kept in O between chunks
        static thread_local std::vector<float> O;
        O.assign((size_t)ATT_TOKENS * group * DH, 0.f);
        for (int c0 = 0; c0 < Lmax; c0 += ATT_KEYS) {
            const int c1 = std::min(Lmax, c0 + ATT_KEYS);
            for (int tt = 0; tt < tn; ++tt) {
                const int len = std::min(c1, pos0 + t0 + tt + 1);
                if (len <= c0) continue;
                float* o0 = &O[(size_t)(tt * group) * DH];
                __m512 ov[group][HEAD_VECS];
                for (int g = 0; g < group; ++g)
                    for (int c = 0; c < HEAD_VECS; ++c) ov[g][c] = _mm512_loadu_ps(o0 + g * DH + 16 * c);
                const float* s0 = &S[(size_t)(tt * group) * Lmax_p];
                for (int j = c0; j < len; ++j) {
                    const uint16_t* vj = &Vc[(size_t)j * DK + (size_t)kvh * DH];
                    __m512 p[group];
                    for (int g = 0; g < group; ++g) p[g] = _mm512_set1_ps(s0[(size_t)g * Lmax_p + j]);
                    for (int c = 0; c < HEAD_VECS; ++c) {
                        const __m512 v = load_bf16x16(vj + 16 * c);
                        for (int g = 0; g < group; ++g) ov[g][c] = _mm512_fmadd_ps(p[g], v, ov[g][c]);
                    }
                }
                for (int g = 0; g < group; ++g)
                    for (int c = 0; c < HEAD_VECS; ++c) _mm512_storeu_ps(o0 + g * DH + 16 * c, ov[g][c]);
            }
        }
        for (int tt = 0; tt < tn; ++tt)
            for (int g = 0; g < group; ++g) {
                float* oh = att + (size_t)(t0 + tt) * DQ + (size_t)(kvh * group + g) * DH;
                const float* src = &O[(size_t)(tt * group + g) * DH];
                for (int c = 0; c < HEAD_VECS; ++c) _mm512_storeu_ps(oh + 16 * c, bf16_round_ps(_mm512_loadu_ps(src + 16 * c)));
            }
    }
}

struct layer_weights {
    q_matrix q, k, v, o, gate, up, down;
    std::vector<float> input_norm, post_norm;
};

}  // namespace

struct decoder::impl {
    decoder_config cfg;
    mapped_safetensors file;
    std::vector<layer_weights> layers;
    q_matrix lm_head;
    const uint16_t* embed_table = nullptr;     // bf16 [vocab][hidden]
    std::vector<float> final_norm;
    std::vector<float> inv_freq;               // [head_dim/2]
    // KV cache per layer: [context][kv_heads * head_dim], bf16 (the values are bf16-rounded, so this is exact), K after norm + rope
    std::vector<std::vector<uint16_t>> k_cache, v_cache;
    std::vector<float> kt_scratch;                 // attention_blocked's transposed keys
    // the prompt path's rows (kept between prompts): residual stream, normed input, q after RoPE, RoPE tables
    std::vector<uint16_t> h_rows, x_rows, q_rows;
    std::vector<float> cos_rows, sin_rows;
    int ctx = 0;
    int peak_ctx = 0;                              // the longest context since release()
    projections* proj = nullptr;                   // the prompt's matrix products elsewhere (set_projections)

    impl(const std::string& path, decoder_config c) : cfg(c), file(path) {
        const int D = cfg.hidden, DH = cfg.head_dim;
        const int DQ = cfg.heads * DH, DK = cfg.kv_heads * DH;
        if (DH != HEAD_DIM || cfg.heads != HEAD_GROUP * cfg.kv_heads)
            throw std::runtime_error("exaone decoder: unsupported head layout");
        layers.resize(cfg.layers);
        for (int i = 0; i < cfg.layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i) + ".";
            layer_weights& L = layers[i];
            L.q = load_matrix(file, p + "self_attn.q_proj.weight", DQ, D);
            L.k = load_matrix(file, p + "self_attn.k_proj.weight", DK, D);
            L.v = load_matrix(file, p + "self_attn.v_proj.weight", DK, D);
            L.o = load_matrix(file, p + "self_attn.o_proj.weight", D, DQ);
            L.gate = load_matrix(file, p + "mlp.gate_proj.weight", cfg.inter, D);
            L.up = load_matrix(file, p + "mlp.up_proj.weight", cfg.inter, D);
            L.down = load_matrix(file, p + "mlp.down_proj.weight", D, cfg.inter);
            L.input_norm = load_bf16_vector(file.get(p + "input_layernorm.weight"));
            L.post_norm = load_bf16_vector(file.get(p + "post_attention_layernorm.weight"));
        }
        lm_head = load_matrix(file, "lm_head.weight", cfg.vocab, D);
        const mapped_tensor& embed = file.get("model.embed_tokens.weight");
        advise_random_access(embed.data, embed.bytes);
        embed_table = (const uint16_t*)embed.data;
        final_norm = load_bf16_vector(file.get("model.norm.weight"));
        // inv_freq = 1 / theta^(2i/head_dim) with llama3 scaling, in fp32 like the reference
        inv_freq.resize(DH / 2);
        const float low_wave = cfg.rope_original_ctx / cfg.rope_low_freq_factor;
        const float high_wave = cfg.rope_original_ctx / cfg.rope_high_freq_factor;
        for (int i = 0; i < DH / 2; ++i) {
            const float f = 1.0f / std::pow(cfg.rope_theta, (float)(2 * i) / (float)DH);
            const float wave = 6.283185307179586f / f;
            float scaled = wave > low_wave ? f / cfg.rope_factor : f;
            if (wave >= high_wave && wave <= low_wave) {
                const float smooth = (cfg.rope_original_ctx / wave - cfg.rope_low_freq_factor) / (cfg.rope_high_freq_factor - cfg.rope_low_freq_factor);
                scaled = (1.0f - smooth) * f / cfg.rope_factor + smooth * f;
            }
            inv_freq[i] = scaled;
        }
        k_cache.resize(cfg.layers);
        v_cache.resize(cfg.layers);
    }

    /// bf16 rope tables for one absolute position: cos/sin of pos*inv_freq in fp32, then rounded to bf16
    void rope_tables(int pos, float* cos_t, float* sin_t) const {
        const int half = cfg.head_dim / 2;
        for (int i = 0; i < half; ++i) {
            const float a = (float)pos * inv_freq[i];
            cos_t[i] = cos_t[i + half] = bf16r(std::cos(a));
            sin_t[i] = sin_t[i + half] = bf16r(std::sin(a));
        }
    }

    /// q_embed = q*cos + rotate_half(q)*sin, with bf16 rounding after each of the three ops (as in the reference)
    void apply_rope(float* v, const float* cos_t, const float* sin_t) const {
        const int DH = cfg.head_dim, half = DH / 2;
        float out[256];
        for (int i = 0; i < half; ++i) {
            out[i] = bf16r(bf16r(v[i] * cos_t[i]) + bf16r(-v[i + half] * sin_t[i]));
            out[i + half] = bf16r(bf16r(v[i + half] * cos_t[i + half]) + bf16r(v[i] * sin_t[i + half]));
        }
        std::memcpy(v, out, sizeof(float) * DH);
    }

    /// the layers of a prompt with the products and the attention elsewhere, every row in bf16; leaves the last row of the
    /// residual stream in last_h
    void prompt_layers(projections& P, const float* embeds, int n, int pos0, float* last_h) {
        const int D = cfg.hidden, DH = cfg.head_dim, H = cfg.heads, KV = cfg.kv_heads;
        const int DQ = H * DH, DK = KV * DH;
        h_rows.resize((size_t)n * D);
        x_rows.resize((size_t)n * D);
        q_rows.resize((size_t)n * DQ);
        cos_rows.resize((size_t)n * DH);
        sin_rows.resize((size_t)n * DH);
        for (int t = 0; t < n; ++t) rope_tables(pos0 + t, &cos_rows[(size_t)t * DH], &sin_rows[(size_t)t * DH]);
        const std::shared_ptr<void> ready = P.ready();
        P.for_rows(n, [&](int t) {
            uint16_t* h = &h_rows[(size_t)t * D];
            for (int i = 0; i < D; i += 16) store_bf16x16(h + i, _mm512_loadu_ps(embeds + (size_t)t * D + i));
            residual_norm_bf16(h, nullptr, layers[0].input_norm.data(), &x_rows[(size_t)t * D], D, cfg.rms_eps);
        });
        auto timed = [](auto&& f) { const double s = now_ms(); f(); g_prof.mm += now_ms() - s; };
        for (int li = 0; li < cfg.layers; ++li) {
            const layer_weights& L = layers[li];
            const float* next_norm = li + 1 < cfg.layers ? layers[li + 1].input_norm.data() : nullptr;
            std::vector<uint16_t>& Kc = k_cache[li];
            std::vector<uint16_t>& Vc = v_cache[li];
            Kc.resize((size_t)(pos0 + n) * DK);
            Vc.resize((size_t)(pos0 + n) * DK);
            timed([&] {
                P.qkv(li, x_rows.data(), n, [&](const uint16_t* y, int r0, int rows) {
                    P.for_rows(rows, [&](int r) {
                        const uint16_t* yr = y + (size_t)r * P.qkv_stride();
                        const size_t t = (size_t)(r0 + r);
                        const float* c = &cos_rows[t * DH];
                        const float* s = &sin_rows[t * DH];
                        uint16_t* kc = &Kc[(size_t)(pos0 + t) * DK];
                        for (int hd = 0; hd < KV; ++hd) rope_bf16(yr + hd * DH, c, s, kc + hd * DH);
                        std::memcpy(&Vc[(size_t)(pos0 + t) * DK], yr + DK, DK * sizeof(uint16_t));
                        for (int hd = 0; hd < H; ++hd) rope_bf16(yr + P.q_offset() + hd * DH, c, s, &q_rows[t * DQ + hd * DH]);
                    });
                });
            });

            const double att_start = now_ms();
            const uint16_t* att = P.attention(li, q_rows.data(), pos0, n, Kc.data(), Vc.data());
            g_prof.att += now_ms() - att_start;

            // a product's rows as the residual of h, then x = norm of h
            const auto residual_sink = [&](const float* norm) {
                return [&, norm](const uint16_t* y, int r0, int rows) {
                    P.for_rows(rows, [&](int r) {
                        const size_t at = (size_t)(r0 + r) * D;
                        residual_norm_bf16(&h_rows[at], y + (size_t)r * D, norm, &x_rows[at], D, cfg.rms_eps);
                    });
                };
            };
            timed([&] { P.o(li, att, n, residual_sink(L.post_norm.data())); });
            timed([&] { P.mlp(li, x_rows.data(), n, residual_sink(next_norm)); });
        }
        for (int i = 0; i < D; i += 16) _mm512_storeu_ps(last_h + i, load_bf16x16(&h_rows[(size_t)(n - 1) * D + i]));
    }

    void forward(const float* embeds, int n, std::vector<float>& last_logits) {
        const double fwd_start = now_ms();
        struct report { double s; int n; ~report() { if (std::getenv("EXAONE_PROF") && n > 8) std::fprintf(stderr, "[prof] n=%d total %.0f ms: matmul %.0f, attention %.0f, rest %.0f\n", n, now_ms() - s, g_prof.mm, g_prof.att, now_ms() - s - g_prof.mm - g_prof.att); } } rep{fwd_start, n};
        g_prof = prof_t();
        const int D = cfg.hidden, DH = cfg.head_dim, H = cfg.heads, KV = cfg.kv_heads;
        const int DQ = H * DH, DK = KV * DH, I = cfg.inter;
        const int pos0 = ctx;
        if (proj)
            proj->kv_rewritten(pos0);
        projections* P = (proj && n >= proj->min_rows()) ? proj : nullptr;
        std::vector<float> last(D), logits(cfg.vocab);
        if (P) {
            prompt_layers(*P, embeds, n, pos0, last.data());
        } else {

        std::vector<float> h(embeds, embeds + (size_t)n * D);          // residual stream, bf16-valued
        std::vector<float> x((size_t)n * D), q((size_t)n * DQ), att((size_t)n * DQ);
        std::vector<float> k((size_t)n * DK), v((size_t)n * DK), o((size_t)n * D), dn((size_t)n * D);
        std::vector<float> g((size_t)n * I), u((size_t)n * I);
        std::vector<float> cos_t((size_t)n * DH), sin_t((size_t)n * DH);
        for (int t = 0; t < n; ++t) rope_tables(pos0 + t, &cos_t[(size_t)t * DH], &sin_t[(size_t)t * DH]);

        // row t after the products: rope on q (in place) and k; the cache rows of k and v
        const auto qkv_row = [&](int li, int t, float* qt, float* kt, const float* vt) {
            for (int hd = 0; hd < H; ++hd) apply_rope(qt + hd * DH, &cos_t[(size_t)t * DH], &sin_t[(size_t)t * DH]);
            for (int hd = 0; hd < KV; ++hd) apply_rope(kt + hd * DH, &cos_t[(size_t)t * DH], &sin_t[(size_t)t * DH]);
            uint16_t* kc = &k_cache[li][(size_t)(pos0 + t) * DK];
            uint16_t* vc = &v_cache[li][(size_t)(pos0 + t) * DK];
            for (int i = 0; i < DK; ++i) {
                kc[i] = f2bf(kt[i]);
                vc[i] = f2bf(vt[i]);
            }
        };
        // row t: h = bf16(h + a) (residual), then x = the next norm of h (none after the last layer)
        const auto residual_row = [&](int t, const float* a, const float* norm) {
            float* ht = &h[(size_t)t * D];
            for (int i = 0; i < D; ++i) ht[i] = bf16r(ht[i] + a[i]);
            if (norm) rmsnorm_row(ht, norm, &x[(size_t)t * D], D, cfg.rms_eps);
        };
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
        for (int t = 0; t < n; ++t) rmsnorm_row(&h[(size_t)t * D], layers[0].input_norm.data(), &x[(size_t)t * D], D, cfg.rms_eps);
        for (int li = 0; li < cfg.layers; ++li) {
            layer_weights& L = layers[li];
            const float* next_norm = li + 1 < cfg.layers ? layers[li + 1].input_norm.data() : nullptr;
            // ---- attention block (x: the input norm of h) ----
            std::vector<uint16_t>& Kc = k_cache[li];
            std::vector<uint16_t>& Vc = v_cache[li];
            Kc.resize((size_t)(pos0 + n) * DK);
            Vc.resize((size_t)(pos0 + n) * DK);
            matmul(L.q, x.data(), n, q.data());
            matmul(L.k, x.data(), n, k.data());
            matmul(L.v, x.data(), n, v.data());
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
            for (int t = 0; t < n; ++t) qkv_row(li, t, &q[(size_t)t * DQ], &k[(size_t)t * DK], &v[(size_t)t * DK]);

            const double att_start = now_ms();
            static const bool att_scalar = std::getenv("EXAONE_ATT_SCALAR") != nullptr;   // the per-(token, head) loop below, for A/B
            if (n >= 4 && !att_scalar) {   // one-token decode: the transpose would cost more than it saves
                attention_blocked(q.data(), Kc, Vc, pos0, n, H, KV, DH, att.data(), kt_scratch);
            } else {
                // causal attention; 32 query heads share 8 kv heads (4 per group); fp32 inside, bf16 out
                const float scale = 1.0f / std::sqrt((float)DH);
                const int group = H / KV;
    #pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
                for (int th = 0; th < n * H; ++th) {      // one (token, head) pair per iteration (OpenMP 2.0: no collapse)
                    {
                        const int t = th / H, hd = th % H;
                        const float* qh = &q[(size_t)t * DQ + (size_t)hd * DH];
                        const int kvh = hd / group;
                        const int len = pos0 + t + 1;
                        std::vector<float> sc(len);
                        float mx = -INFINITY;
                        // q stays in registers for the whole key loop
                        __m512 qv[HEAD_VECS];
                        for (int c = 0; c < HEAD_VECS; ++c) qv[c] = _mm512_loadu_ps(qh + 16 * c);
                        for (int j = 0; j < len; ++j) {
                            const uint16_t* kj = &Kc[(size_t)j * DK + (size_t)kvh * DH];
                            __m512 a = _mm512_mul_ps(qv[0], load_bf16x16(kj));
                            for (int c = 1; c < HEAD_VECS; ++c) a = _mm512_fmadd_ps(qv[c], load_bf16x16(kj + 16 * c), a);
                            sc[j] = _mm512_reduce_add_ps(a) * scale;
                            mx = std::max(mx, sc[j]);
                        }
                        float den = 0.f;
                        for (int j = 0; j < len; ++j) { sc[j] = std::exp(sc[j] - mx); den += sc[j]; }
                        float* oh = &att[(size_t)t * DQ + (size_t)hd * DH];
                        __m512 ov[HEAD_VECS];
                        for (int c = 0; c < HEAD_VECS; ++c) ov[c] = _mm512_setzero_ps();
                        for (int j = 0; j < len; ++j) {
                            const uint16_t* vj = &Vc[(size_t)j * DK + (size_t)kvh * DH];
                            const __m512 pj = _mm512_set1_ps(sc[j] / den);
                            for (int c = 0; c < HEAD_VECS; ++c) ov[c] = _mm512_fmadd_ps(pj, load_bf16x16(vj + 16 * c), ov[c]);
                        }
                        for (int c = 0; c < HEAD_VECS; ++c) _mm512_storeu_ps(oh + 16 * c, ov[c]);
                        for (int d = 0; d < DH; ++d) oh[d] = bf16r(oh[d]);
                    }
                }
            }
            g_prof.att += now_ms() - att_start;
            matmul(L.o, att.data(), n, o.data());
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
            for (int t = 0; t < n; ++t) residual_row(t, &o[(size_t)t * D], L.post_norm.data());

            // ---- MLP block (SwiGLU), then x = the next layer's input norm of h ----
            matmul(L.gate, x.data(), n, g.data());
            matmul(L.up, x.data(), n, u.data());
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
            for (long long i = 0; i < (long long)n * I; i += 16) {          // n * I is a multiple of 16 (I = 7168)
                const __m512 gv = _mm512_loadu_ps(&g[i]);
                const __m512 s = bf16_round_ps(_mm512_div_ps(gv, _mm512_add_ps(_mm512_set1_ps(1.0f), exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), gv)))));   // silu in bf16
                _mm512_storeu_ps(&g[i], bf16_round_ps(_mm512_mul_ps(s, _mm512_loadu_ps(&u[i]))));
            }
            matmul(L.down, g.data(), n, dn.data());
#pragma omp parallel for num_threads(exaone_cpu::exaone_threads())
            for (int t = 0; t < n; ++t) residual_row(t, &dn[(size_t)t * D], next_norm);
        }
        std::memcpy(last.data(), &h[(size_t)(n - 1) * D], D * sizeof(float));
        }
        ctx = pos0 + n;
        peak_ctx = std::max(peak_ctx, ctx);

        // final norm + tied lm_head on the last position only
        rmsnorm_row(last.data(), final_norm.data(), last.data(), D, cfg.rms_eps);
        matmul(lm_head, last.data(), 1, logits.data());
        last_logits = std::move(logits);
    }
};

decoder::decoder(const std::string& q4nx_path, decoder_config cfg) : p_(new impl(q4nx_path, cfg)) {}
decoder::~decoder() = default;
const decoder_config& decoder::cfg() const { return p_->cfg; }
void decoder::set_projections(projections* p) { p_->proj = p; }
void decoder::embed(int token, float* out) const {
    const uint16_t* row = p_->embed_table + (size_t)token * p_->cfg.hidden;
    for (int i = 0; i < p_->cfg.hidden; ++i) out[i] = bf2f(row[i]);
}
const uint16_t* decoder::embed_row(int token) const { return p_->embed_table + (size_t)token * p_->cfg.hidden; }
void decoder::rope_row(int pos, uint16_t* out) const {
    const int half = p_->cfg.head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float a = (float)pos * p_->inv_freq[i];
        out[i] = f2bf(std::cos(a));
        out[i + half] = f2bf(std::sin(a));
    }
}
void decoder::reset() {
    p_->ctx = 0;
    for (auto& k : p_->k_cache) k.clear();
    for (auto& v : p_->v_cache) v.clear();
    if (p_->proj)
        p_->proj->kv_rewritten(0);
}
void decoder::release() {
    reset();
    if (p_->proj)
        p_->proj->kv_release();
    for (auto& k : p_->k_cache) k.shrink_to_fit();
    for (auto& v : p_->v_cache) v.shrink_to_fit();
    std::vector<float>().swap(p_->kt_scratch);
    for (auto* rows : {&p_->h_rows, &p_->x_rows, &p_->q_rows}) std::vector<uint16_t>().swap(*rows);
    for (auto* rows : {&p_->cos_rows, &p_->sin_rows}) std::vector<float>().swap(*rows);
    p_->peak_ctx = 0;
}
int decoder::context_length() const { return p_->ctx; }
void decoder::set_context_length(int rows) {
    p_->ctx = rows;
    p_->peak_ctx = std::max(p_->peak_ctx, rows);
}
int decoder::peak_context_length() const { return p_->peak_ctx; }
void decoder::kv_data(int layer, int from, const uint16_t*& k, const uint16_t*& v) const {
    const size_t DK = (size_t)p_->cfg.kv_heads * p_->cfg.head_dim;
    k = p_->k_cache[layer].data() + (size_t)from * DK;
    v = p_->v_cache[layer].data() + (size_t)from * DK;
}
void decoder::import_kv(int layer, int rows, const uint16_t* k, const uint16_t* v) {
    const size_t DK = (size_t)p_->cfg.kv_heads * p_->cfg.head_dim;
    p_->k_cache[layer].assign(k, k + (size_t)rows * DK);
    p_->v_cache[layer].assign(v, v + (size_t)rows * DK);
    if (p_->proj)
        p_->proj->kv_rewritten(0);
}
void decoder::forward(const float* embeds, int n, std::vector<float>& last_logits) { p_->forward(embeds, n, last_logits); }

}  // namespace exaone_cpu
