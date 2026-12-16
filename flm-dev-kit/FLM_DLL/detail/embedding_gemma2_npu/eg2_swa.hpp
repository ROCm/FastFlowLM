// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_swa.hpp
/// \brief host side of the embedding_gemma2 sliding-layer attention (FLM_Xclbin/Embedding_Gemma2/
///        attention_sliding_chunked: the engine's copy of its host/seq_gen.hpp, keep in sync): fused bidirectional
///        sliding-window attention, 4 query heads over 2 kv heads of 256, query q sees keys k with |k - q| <= window
///        and k < L_valid; a query head is a column pair (8 cores x 32 rows = 256 query rows per round), kv head i
///        streams q heads 2 i, 2 i + 1 and its K and V^T from shim 4 i + 3 to columns 4 i .. 4 i + 3, over two ports
///        (one dh half each).
///          arg 0: o  bf16 [L_padded][4 DH]
///          arg 1: q  bfp16 tiles [head][L_padded / 16][DH / 8][2][72]
///          arg 2: kv [kv head][L_padded / 128][16 slots of 4608 B]: slots 0 .. 7 the K tiles [DH / 8][2][72] of the
///             block's 16-key groups, slot 8 + j V^T dh blocks 2 j, 2 j + 1 then 16 + 2 j, 17 + 2 j
///        (row_bytes = 288 per row of 256). Rows L_valid .. L_padded must be zero (encode_* of 0).
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"

namespace eg2_swa {

static constexpr int DH = 256, HEADS = 4, NKV = 2, ROWS_PER_ROUND = 256;
static constexpr size_t ROW_BYTES = DH * 9 / 8;
static constexpr size_t SLOT_BYTES = 16 * ROW_BYTES, HALF_BYTES = SLOT_BYTES / 2, BLOCK_BYTES = 128 * 2 * ROW_BYTES;

// RTP addresses (build/<MODEL_TYPE>/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t L_VALID_ADDR = 63744, Q_CHUNKS_ADDR = 63776, WINDOW_ADDR = 63808;

inline int padded(int L) { return (L + ROWS_PER_ROUND - 1) / ROWS_PER_ROUND * ROWS_PER_ROUND; }

inline size_t q_bytes(int L_padded) { return (size_t)HEADS * L_padded * ROW_BYTES; }
inline size_t kv_bytes(int L_padded) { return (size_t)2 * NKV * L_padded * ROW_BYTES; }

/// 16 floats -> two bfp16 blocks (values 0..7 into b0, 8..15 into b1): the largest exponent byte e of the 8, then
/// round-to-nearest int8 mantissas of v 2^(133 - e), saturated (truncation would floor every value, a bias that does
/// not average out over a window of keys)
inline void enc16(uint8_t* b0, uint8_t* b1, __m512 v) {
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(_mm512_castps_si512(v), 23), _mm512_set1_epi32(0xFF));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, (_MM_PERM_ENUM)0xB1));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, (_MM_PERM_ENUM)0x4E));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, 0xB1));
    e = _mm512_max_epu32(e, _mm512_set1_epi32(6));   // all-zero blocks: any exponent, keep the scale finite
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_set1_epi32(260), e), 23));
    alignas(16) uint8_t q[16], x[16];
    _mm_store_si128((__m128i*)q, _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(v, scale))));
    _mm_store_si128((__m128i*)x, _mm512_cvtepi32_epi8(e));
    b0[0] = x[0];
    std::memcpy(b0 + 1, q, 8);
    b1[0] = x[8];
    std::memcpy(b1 + 1, q + 8, 8);
}

/// one 16-row tile group at p: row r (DH floats, nullptr: zero)
inline void encode_tile_row(uint8_t* p, int r, const float* f) {
    p += (r % 16) / 8 * 72 + (r % 8) * 9;
    for (int kb = 0; kb < DH / 8; kb += 2)
        enc16(p + kb * 144, p + kb * 144 + 144, f ? _mm512_loadu_ps(f + kb * 8) : _mm512_setzero_ps());
}

/// one row r of q head base
inline void encode_q(uint8_t* base, int r, const float* f) { encode_tile_row(base + (size_t)(r / 16) * SLOT_BYTES, r, f); }

/// key t of kv head base: K slot (t % 128) / 16 of its block
inline void encode_k(uint8_t* base, int t, const float* f) {
    encode_tile_row(base + (size_t)(t / 128) * BLOCK_BYTES + (size_t)((t % 128) / 16) * SLOT_BYTES, t, f);
}

/// V^T of keys t0 .. t0 + 7 (t0 % 8 == 0) of kv head base: v(j) the DH floats of key t0 + j (nullptr: zero); dh block
/// db is in slot 8 + (db / 2) % 8, half db / 16, each half [key tile][V00 V01 V10 V11]
template <typename F>
inline void encode_vt(uint8_t* base, int t0, F v) {
    alignas(64) float c[16][8];   // 2 dh columns x 8 keys
    const float* rows[8];
    for (int j = 0; j < 8; j++) rows[j] = v(j);
    uint8_t* blk = base + (size_t)(t0 / 128) * BLOCK_BYTES;
    const int tk = ((t0 % 128) / 16) * 4 + (t0 % 16) / 8;
    for (int d0 = 0; d0 < DH; d0 += 16) {
        for (int j = 0; j < 8; j++)
            for (int i = 0; i < 16; i++) c[i][j] = rows[j] ? rows[j][d0 + i] : 0.0f;
        for (int i = 0; i < 16; i += 2) {
            const int d = d0 + i, db = d / 8, piece = db / 2;
            uint8_t* p = blk + (size_t)(8 + piece % 8) * SLOT_BYTES + (size_t)(piece / 8) * HALF_BYTES + (size_t)(tk + (db % 2) * 2) * 72 + (d % 8) * 9;
            enc16(p, p + 9, _mm512_load_ps(&c[i][0]));
        }
    }
}

/// tiles of q head h / K and V^T of kv head h
inline uint8_t* q_head(uint8_t* q, int L_padded, int h) { return q + (size_t)h * L_padded * ROW_BYTES; }
inline uint8_t* kv_head(uint8_t* kv, int L_padded, int h) { return kv + (size_t)h * L_padded * 2 * ROW_BYTES; }

inline void gen_seq(npu_sequence* seq, const int L_valid, const int L_padded, const int window) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    constexpr int rows_per_memtile = ROWS_PER_ROUND / 2;
    constexpr uint32_t row_bytes = (uint32_t)ROW_BYTES;
    assert(L_padded % ROWS_PER_ROUND == 0 && L_valid > 0 && L_valid <= L_padded);
    const int Q_chunks = L_padded / ROWS_PER_ROUND;
    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, L_VALID_ADDR, L_valid);
            seq->rtp_write(tile, Q_CHUNKS_ADDR, Q_chunks);
            seq->rtp_write(tile, WINDOW_ADDR, window);
        }
    for (int round = 0; round < Q_chunks; round++) {
        const int q0 = round * ROWS_PER_ROUND;
        // the kernel takes the same key range
        const int kv_begin = q0 - window > 0 ? ((q0 - window) & ~127) : 0;
        const int kv_end = std::min(L_padded, (q0 + ROWS_PER_ROUND + window + 127) & ~127);
        const uint32_t kv_slots = (uint32_t)(kv_end - kv_begin) / 128 * 16;
        const int bd_offset = (round % 2) * 8;
        for (int cu = 0; cu < HEADS; cu++)
            for (int col = 0; col < 2; col++) {
                const size_t y_offset = cu * DH + (size_t)(q0 + col * rows_per_memtile) * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                       {0, 0, 0, (uint32_t)y_offset}, {1, 1, (uint32_t)rows_per_memtile, (uint32_t)DH},
                                       {0, 0, (uint32_t)DH * HEADS, 1}, -1, 0, true);
            }
        // kv head j, port h: q of head 2 j + h (256 rows), then dh half h of each slot of the blocks [kv_begin, kv_end)
        for (int kvh = 0; kvh < NKV; kvh++)
            for (int h = 0; h < 2; h++) {
                const npu_it_channel ch = h ? it_channel_1 : it_channel_0;
                const uint32_t qb = (uint32_t)(((size_t)(2 * kvh + h) * L_padded + q0) * row_bytes);
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[kvh * 2 + 1][1], (npu_bd_id)(bd_offset + 1 + 2 * h), ch,
                                       {0, 0, 0, qb}, {1, 1, (uint32_t)ROWS_PER_ROUND * row_bytes / 512, 512},
                                       {0, 0, 512, 1}, -1, 0, false);
                const uint32_t kvb = (uint32_t)((size_t)kvh * L_padded * 2 * row_bytes + (size_t)kv_begin / 128 * BLOCK_BYTES
                                                + h * HALF_BYTES);
                seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[kvh * 2 + 1][1], (npu_bd_id)(bd_offset + 2 + 2 * h), ch,
                                       {0, 0, 0, kvb}, {1, 1, kv_slots, (uint32_t)HALF_BYTES},
                                       {0, 0, 2 * (uint32_t)HALF_BYTES, 1}, -1, 0, false);
            }
        if (round > 0)
            for (int cu = 0; cu < HEADS; cu++)
                for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    for (int cu = 0; cu < HEADS; cu++)
        for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    seq->cmds2seq();
}

} // namespace eg2_swa
