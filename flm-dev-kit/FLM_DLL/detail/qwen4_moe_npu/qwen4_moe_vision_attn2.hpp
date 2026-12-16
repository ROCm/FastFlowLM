// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
// Vision tower attention on vision_attn2.xclbin (FLM_Xclbin/Qwen4/vision_attention): 16 heads of 72, every query of an
// image against the keys of the same image, q / K / V^T as bfp16 tiles made here on the host (rope, q scale and packing
// in one pass over the qkv projection's output).
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

// MSVC's /openmp is OpenMP 2.0, which has no simd directive (C7660); GCC and clang keep the hint.
#if defined(_MSC_VER) && !defined(__clang__)
#define Q4M_VA2_SIMD
#else
#define Q4M_VA2_SIMD _Pragma("omp simd")
#endif

namespace q4m_va2 {

// RTP addresses of vision_attn2.xclbin (FLM_Xclbin/rtp_addresses.lock.txt)
static constexpr uint32_t kv_blocks_address = 64192;
static constexpr uint32_t rounds_address = 64224;
static constexpr uint32_t l_valid_address = 64256;

static constexpr int heads = 16;
static constexpr int dh = 72;
static constexpr int D = heads * dh;
static constexpr int dh_blocks = dh / 8;
static constexpr int row_bytes = dh * 9 / 8;               // 81: one row (query or key) of a head as bfp16
static constexpr int rows_per_round = 2048;                // 4 column pairs x 512 rows
static constexpr int rows_per_cu = 512;
static constexpr int rows_per_memtile = 256;
static constexpr int block_keys = 64;
static constexpr int block_bytes = 2 * block_keys * row_bytes;   // K then V^T of 64 keys: 10368

// Query rows padded to a whole round, keys to a whole memtile buffer (two 64-key blocks).
inline int lq_pad(int L) { return (L + rows_per_round - 1) / rows_per_round * rows_per_round; }
inline int kv_blocks(int L) { return (L + 127) / 128 * 2; }
inline size_t q_bytes(int L) { return (size_t)heads * lq_pad(L) * row_bytes; }
inline size_t kv_bytes(int L) { return (size_t)heads * kv_blocks(L) * block_bytes; }

// One image: o rows [o_row, o_row + lq_pad(L)) of o (row stride o_stride bf16, columns [0, D); rows past L are written
// too), q and kv at byte offsets q_off / kv_off of their buffers. Arguments: 0 o, 1 q, 2 kv.
inline void gen_seq(npu_sequence* seq, const int L, const size_t o_row, const size_t q_off, const size_t kv_off,
                    const uint32_t o_stride = D){
    const int Lq_pad = lq_pad(L);
    const int kvb = kv_blocks(L);
    const int rounds_per_head = Lq_pad / rows_per_round;
    const int rounds = heads * rounds_per_head;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kv_blocks_address, kvb);
            seq->rtp_write(tile, rounds_address, rounds);
            seq->rtp_write(tile, l_valid_address, L);
        }
    }

    for (int t = 0; t < rounds; t++){
        const int head = t / rounds_per_head;
        const int round = t % rounds_per_head;
        const int bd_offset = (t % 2) * 8;
        for (int cu = 0; cu < 4; cu++){
            const int row_base = round * rows_per_round + cu * rows_per_cu;
            for (int col = 0; col < 2; col++){
                const uint32_t y_offset = (uint32_t)((o_row + row_base + col * rows_per_memtile) * o_stride + head * dh);
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[cu][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, y_offset},
                    {1, 1, (uint32_t)rows_per_memtile, (uint32_t)dh},
                    {0, 0, o_stride, 1},
                    -1, 0, true
                );
            }
            const uint32_t qb = (uint32_t)(q_off + ((size_t)head * Lq_pad + row_base) * row_bytes);
            for (int half = 0; half < 2; half++){
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1 + half), half == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, qb + (uint32_t)(half * rows_per_memtile * row_bytes)},
                    {1, 1, (uint32_t)(rows_per_memtile * row_bytes / 128), 128},
                    {0, 0, 128, 1},
                    -1, 0, false
                );
            }
        }
        // the two memtile S2MM halves take alternate blocks: channel p sends blocks p, p + 2, ...
        for (int part = 0; part < 2; part++){
            const uint32_t kb = (uint32_t)(kv_off + ((size_t)head * kvb + part) * block_bytes);
            seq->npu_dma_memcpy_nd(
                1, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3 + part), part == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, kb},
                {1, (uint32_t)kvb / 2, (uint32_t)(block_bytes / 128), 128},
                {0, (uint32_t)(2 * block_bytes), 128, 1},
                -1, 0, false
            );
        }
        if (t > 0){
            for (int cu = 0; cu < 4; cu++){
                for (int col = 0; col < 2; col++){
                    seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int cu = 0; cu < 4; cu++){
        for (int col = 0; col < 2; col++){
            seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

// bfp16 conversion of 16 lanes of fp32 bits against per-lane shared exponents m (exponent fields): signed 8-bit
// mantissas, q = signed 24-bit mantissa >> (17 + m - exp) rounded to nearest, the shift capped at 31, saturated.
static inline __m128i mantissas(__m512i bits, __m512i e, __m512i m){
    const __m512i implicit = _mm512_maskz_set1_epi32(_mm512_test_epi32_mask(e, e), 0x800000);
    __m512i mant = _mm512_or_si512(_mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFF)), implicit);
    mant = _mm512_mask_sub_epi32(mant, _mm512_movepi32_mask(bits), _mm512_setzero_si512(), mant);
    const __m512i sh = _mm512_min_epi32(_mm512_add_epi32(_mm512_sub_epi32(m, e), _mm512_set1_epi32(17)), _mm512_set1_epi32(31));
    const __m512i half = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_sub_epi32(sh, _mm512_set1_epi32(1)));
    return _mm512_cvtsepi32_epi8(_mm512_srav_epi32(_mm512_add_epi32(mant, half), sh));
}

static inline __m512i exponents(__m512i bits){
    return _mm512_and_si512(_mm512_srli_epi32(bits, 23), _mm512_set1_epi32(0xFF));
}

// 16 floats -> two blocks of 8 consecutive values (9 bytes each: shared exponent, 8 mantissas) at d0 and d1
static inline void pack_row2(__m512 x, uint8_t* d0, uint8_t* d1){
    const __m512i bits = _mm512_castps_si512(x);
    const __m512i e = exponents(bits);
    __m512i m = _mm512_max_epi32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    m = _mm512_max_epi32(m, _mm512_shuffle_epi32(m, _MM_PERM_BADC));
    m = _mm512_max_epi32(m, _mm512_shuffle_i32x4(m, m, _MM_SHUFFLE(2, 3, 0, 1)));
    alignas(16) uint8_t b[16];
    _mm_store_si128((__m128i*)b, mantissas(bits, e, m));
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(m));
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(m, 2));
    memcpy(d0 + 1, b, 8);
    memcpy(d1 + 1, b + 8, 8);
}

static inline __m512 load_bf16(const bf16* p){
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

// Byte offset of the q / K block (dh block kb of head h, row r) and of the V^T block (column d of head h, keys t..t+7).
static inline size_t q_block(int Lq_pad, int h, int r, int kb){
    return ((size_t)h * Lq_pad + (r / 16) * 16) * row_bytes + ((kb * 2) + (r % 16) / 8) * 72 + (r % 8) * 9;
}
static inline size_t k_block(int kvb, int h, int t, int kb){
    const int blk = t / block_keys, tt = t % block_keys;
    return ((size_t)h * kvb + blk) * block_bytes + (((tt / 16) * dh_blocks + kb) * 2 + (tt % 16) / 8) * 72 + (tt % 8) * 9;
}
static inline size_t v_block(int kvb, int h, int t, int d){
    const int blk = t / block_keys, tt = t % block_keys;
    const int dblk = d / 8, kt = tt / 16, kb = (tt % 16) / 8;
    const int tile = dblk < dh_blocks - 1 ? (dblk / 2) * 16 + kt * 4 + (dblk % 2) * 2 + kb : 4 * 16 + kt * 2 + kb;
    return ((size_t)h * kvb + blk) * block_bytes + block_bytes / 2 + tile * 72 + (d % 8) * 9;
}

// rope_pack's q and k of row r of an image (Lq_pad = lq_pad(L), kvb = kv_blocks(L)): row [Q | K] bf16, c / s its 72
// cos / sin values
inline void rope_pack_qk(const uint16_t* row, const float* c, const float* s, int r, int Lq_pad, int kvb, float q_scale,
                         uint8_t* q_out, uint8_t* kv_out){
    alignas(64) float qf[D], kf[D];
    const uint16_t* q16 = row;
    const uint16_t* k16 = row + D;
    for (int h = 0; h < heads; h++){
        const int o = h * dh;
        Q4M_VA2_SIMD
        for (int d = 0; d < dh / 2; d++){
            float qa, qb, ka, kb;
            uint32_t u;
            u = (uint32_t)q16[o + d] << 16; memcpy(&qa, &u, 4);
            u = (uint32_t)q16[o + d + dh / 2] << 16; memcpy(&qb, &u, 4);
            u = (uint32_t)k16[o + d] << 16; memcpy(&ka, &u, 4);
            u = (uint32_t)k16[o + d + dh / 2] << 16; memcpy(&kb, &u, 4);
            qf[o + d] = (qa * c[d] - qb * s[d]) * q_scale;
            qf[o + d + dh / 2] = (qb * c[d + dh / 2] + qa * s[d + dh / 2]) * q_scale;
            kf[o + d] = ka * c[d] - kb * s[d];
            kf[o + d + dh / 2] = kb * c[d + dh / 2] + ka * s[d + dh / 2];
        }
    }
    for (int i = 0; i < D; i += 16){
        const int b0 = i / 8, b1 = b0 + 1;
        pack_row2(_mm512_load_ps(qf + i), q_out + q_block(Lq_pad, b0 / dh_blocks, r, b0 % dh_blocks),
                  q_out + q_block(Lq_pad, b1 / dh_blocks, r, b1 % dh_blocks));
        pack_row2(_mm512_load_ps(kf + i), kv_out + k_block(kvb, b0 / dh_blocks, r, b0 % dh_blocks),
                  kv_out + k_block(kvb, b1 / dh_blocks, r, b1 % dh_blocks));
    }
}

// rope_pack's V^T of an image's rows [r0, r0 + rn) (r0 a multiple of 8, rn <= 8): v its rows' V (bf16, row stride
// `stride` elements, from row 0 of the image)
inline void pack_v_group(const bf16* v, size_t stride, int r0, int rn, int kvb, uint8_t* kv_out){
    alignas(64) int32_t ex[16];
    alignas(16) uint8_t mb[8][16];
    for (int i = 0; i < D; i += 16){
        __m512i bits[8], e[8];
        __m512i m = _mm512_setzero_si512();
        for (int j = 0; j < 8; j++){
            bits[j] = j < rn ? _mm512_castps_si512(load_bf16(v + (size_t)(r0 + j) * stride + i)) : _mm512_setzero_si512();
            e[j] = exponents(bits[j]);
            m = _mm512_max_epi32(m, e[j]);
        }
        for (int j = 0; j < 8; j++) _mm_store_si128((__m128i*)mb[j], mantissas(bits[j], e[j], m));
        _mm512_store_si512(ex, m);
        for (int l = 0; l < 16; l++){
            const int d = i + l;
            uint8_t* dst = kv_out + v_block(kvb, d / dh, r0, d % dh);
            dst[0] = (uint8_t)ex[l];
            for (int j = 0; j < 8; j++) dst[1 + j] = mb[j][l];
        }
    }
}

// One image of L rows: qkv rows [Q | K | V] (bf16, row stride `stride` elements, K at D, V at 2 D), cos / sin [L][72]
// (fp32; nullptr: no rope). q = rope(q) * q_scale, k = rope(k), all packed into q_out / kv_out. Rows past L are not
// written: the caller zeroes both buffers once.
inline void rope_pack(const bf16* qkv, size_t stride, const float* cos, const float* sin, int L, float q_scale,
                      uint8_t* q_out, uint8_t* kv_out){
    const int Lq_pad = lq_pad(L);
    const int kvb = kv_blocks(L);
    const int groups = (L + 7) / 8;
    // one thread per core: with every hardware thread in the team, one that loses its core for a time slice holds the
    // closing barrier (1.4 ms at 16 threads vs 6-9 ms at 32 on a 16-core host with one busy core)
    const int threads = std::max(1, std::min(omp_get_max_threads(), omp_get_num_procs() / 2));
    #pragma omp parallel num_threads(threads)
    {
        alignas(64) float qf[D], kf[D];
        alignas(64) int32_t ex[16];
        alignas(16) uint8_t mb[8][16];
        #pragma omp for schedule(dynamic, 4)
        for (int g = 0; g < groups; g++){
            const int r0 = g * 8;
            const int rn = std::min(8, L - r0);
            for (int r = r0; r < r0 + rn; r++){
                const bf16* row = qkv + (size_t)r * stride;
                const uint16_t* q16 = (const uint16_t*)row;
                const uint16_t* k16 = (const uint16_t*)(row + D);
                if (cos){
                    const float* c = cos + (size_t)r * dh;
                    const float* s = sin + (size_t)r * dh;
                    for (int h = 0; h < heads; h++){
                        const int o = h * dh;
                        Q4M_VA2_SIMD
                        for (int d = 0; d < dh / 2; d++){
                            float qa, qb, ka, kb;
                            uint32_t u;
                            u = (uint32_t)q16[o + d] << 16; memcpy(&qa, &u, 4);
                            u = (uint32_t)q16[o + d + dh / 2] << 16; memcpy(&qb, &u, 4);
                            u = (uint32_t)k16[o + d] << 16; memcpy(&ka, &u, 4);
                            u = (uint32_t)k16[o + d + dh / 2] << 16; memcpy(&kb, &u, 4);
                            qf[o + d] = (qa * c[d] - qb * s[d]) * q_scale;
                            qf[o + d + dh / 2] = (qb * c[d + dh / 2] + qa * s[d + dh / 2]) * q_scale;
                            kf[o + d] = ka * c[d] - kb * s[d];
                            kf[o + d + dh / 2] = kb * c[d + dh / 2] + ka * s[d + dh / 2];
                        }
                    }
                } else {
                    for (int i = 0; i < D; i += 16){
                        _mm512_store_ps(qf + i, _mm512_mul_ps(load_bf16(row + i), _mm512_set1_ps(q_scale)));
                        _mm512_store_ps(kf + i, load_bf16(row + D + i));
                    }
                }
                for (int i = 0; i < D; i += 16){
                    const int b0 = i / 8, b1 = b0 + 1;
                    pack_row2(_mm512_load_ps(qf + i), q_out + q_block(Lq_pad, b0 / dh_blocks, r, b0 % dh_blocks),
                              q_out + q_block(Lq_pad, b1 / dh_blocks, r, b1 % dh_blocks));
                    pack_row2(_mm512_load_ps(kf + i), kv_out + k_block(kvb, b0 / dh_blocks, r, b0 % dh_blocks),
                              kv_out + k_block(kvb, b1 / dh_blocks, r, b1 % dh_blocks));
                }
            }
            // V^T: per column, one block of the group's 8 keys (missing keys are zero)
            for (int i = 0; i < D; i += 16){
                __m512i bits[8], e[8];
                __m512i m = _mm512_setzero_si512();
                for (int j = 0; j < 8; j++){
                    bits[j] = j < rn ? _mm512_castps_si512(load_bf16(qkv + (size_t)(r0 + j) * stride + 2 * D + i)) : _mm512_setzero_si512();
                    e[j] = exponents(bits[j]);
                    m = _mm512_max_epi32(m, e[j]);
                }
                for (int j = 0; j < 8; j++) _mm_store_si128((__m128i*)mb[j], mantissas(bits[j], e[j], m));
                _mm512_store_si512(ex, m);
                for (int l = 0; l < 16; l++){
                    const int d = i + l;
                    uint8_t* dst = kv_out + v_block(kvb, d / dh, r0, d % dh);
                    dst[0] = (uint8_t)ex[l];
                    for (int j = 0; j < 8; j++) dst[1 + j] = mb[j][l];
                }
            }
        }
    }
}

} // namespace q4m_va2
