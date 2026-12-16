// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_global.hpp
/// \brief host side of the embedding_gemma2 global-layer attention (FLM_Xclbin/Embedding_Gemma2/attention_global_mqa:
///        the engine's copy of its host/seq_gen.hpp, keep in sync): fused bidirectional attention over all L_valid keys,
///        4 query heads sharing one kv head of 512, attention scale 1. A round is 128 positions x 4 heads, 16 query rows
///        per core; all 32 cores share one stream set: shim 3 feeds the lower tiles of the row pairs (even pieces), shim 4
///        the upper tiles (odd pieces); channel 0 carries dh quarter 0 / 1 of q of the 32 cores, then the K pieces, channel
///        1 dh quarter 2 / 3 of q, then the V^T pieces. Memtile m returns o of positions (m % 2) 64 .. + 63 of head m / 2.
///          arg 0: o  bf16 [L_padded][4 DH]
///          arg 1: q  bfp16 tiles [round][core 32][DH / 8][2][72]
///          arg 2: kv bfp16 tiles K [L_padded / 16][DH / 8][2][72], then V^T [L_padded / 128][DH / 16][key tile 8][4][72]
///        (row_bytes = 576 per row of 512). Rows L_valid .. L_padded must be zero (encode_q / encode_k / encode_vt of 0).
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"
#include "eg2_swa.hpp"

namespace eg2_global {

static constexpr int DH = 512, HEADS = 4, ROWS_PER_ROUND = 128;
static constexpr size_t ROW_BYTES = DH * 9 / 8;
static constexpr size_t Q_CORE_BYTES = 16 * ROW_BYTES;       // a core's 16 rows, per round
static constexpr uint32_t PIECE_BYTES = 2304;                // a quarter of a core's q rows, a K or V^T piece

// RTP addresses (build/<MODEL_TYPE>/xclbins/rtp_addresses.txt of the unit; the same on every core)
static constexpr uint32_t L_VALID_ADDR = 62464, ROUNDS_ADDR = 62496;

inline int padded(int L) { return (L + ROWS_PER_ROUND - 1) / ROWS_PER_ROUND * ROWS_PER_ROUND; }

inline size_t q_bytes(int L_padded) { return (size_t)HEADS * L_padded * ROW_BYTES; }
inline size_t kv_bytes(int L_padded) { return (size_t)2 * L_padded * ROW_BYTES; }

/// one row (DH floats, nullptr: zero) whose first block is at p: dh blocks 144 bytes apart
inline void encode_row(uint8_t* p, const float* f) {
    for (int kb = 0; kb < DH / 8; kb += 2)
        eg2_swa::enc16(p + kb * 144, p + kb * 144 + 144, f ? _mm512_loadu_ps(f + kb * 8) : _mm512_setzero_ps());
}

/// q row of position pos, head h: the core (row r, column c) with c = 2 h + c', pos % 128 = (2 (r % 2) + c') 16 +
/// (r / 2) 64 + i, is number 4 c + r
inline void encode_q(uint8_t* q, int pos, int h, const float* f) {
    const int off = pos % ROWS_PER_ROUND, rem = off % 64;
    const int c = 2 * h + (rem / 16) % 2, r = (off / 64) * 2 + rem / 32;
    const int i = off % 16;
    encode_row(q + ((size_t)(pos / ROWS_PER_ROUND) * 32 + 4 * c + r) * Q_CORE_BYTES + (i / 8) * 72 + (i % 8) * 9, f);
}

/// K row t
inline void encode_k(uint8_t* kv, int t, const float* f) {
    encode_row(kv + (size_t)(t / 16) * (DH / 8) * 144 + (t % 16) / 8 * 72 + (t % 8) * 9, f);
}

/// V^T of keys t0 .. t0 + 7 (t0 % 8 == 0): v(j) the DH floats of key t0 + j (nullptr: zero); per 128-key block,
/// [dh pair][key tile][V00 V01 V10 V11] (V0x: dh block 2 j, V1x: 2 j + 1; Vx0: keys 0-7 of the tile, Vx1: 8-15)
template <typename F>
inline void encode_vt(uint8_t* kv, int L_padded, int t0, F v) {
    __m512 c[8];   // dh columns 2 k, 2 k + 1 x 8 keys
    const float* rows[8];
    for (int j = 0; j < 8; j++) rows[j] = v(j);
    uint8_t* base = kv + (size_t)L_padded * ROW_BYTES;
    const size_t tb = (size_t)(t0 / 128) * 1024 + (size_t)((t0 % 128) / 16) * 4 + (t0 % 16) / 8;
    for (int d0 = 0; d0 < DH; d0 += 16) {
        eg2_swa::transpose8x16(rows, d0, c);
        for (int i = 0; i < 16; i += 2) {
            const int d = d0 + i, db = d / 8;
            uint8_t* p = base + (tb + (size_t)(db / 2) * 32 + (size_t)(db % 2) * 2) * 72 + (d % 8) * 9;
            eg2_swa::enc16(p, p + 9, c[i / 2]);
        }
    }
}

inline void gen_seq(npu_sequence* seq, const int L_valid, const int L_padded) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(L_padded % ROWS_PER_ROUND == 0 && L_valid > 0 && L_valid <= L_padded);
    const int rounds = L_padded / ROWS_PER_ROUND;
    const uint32_t kv_bytes = (uint32_t)(L_padded * ROW_BYTES);
    const uint32_t blk_bytes = (uint32_t)(128 * ROW_BYTES);
    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, L_VALID_ADDR, L_valid);
            seq->rtp_write(tile, ROUNDS_ADDR, rounds);
        }
    for (int round = 0; round < rounds; round++) {
        const int q0 = round * ROWS_PER_ROUND;
        const int bd_offset = (round % 2) * 8;
        for (int m = 0; m < 8; m++) {
            const size_t o_offset = (size_t)(q0 + (m % 2) * 64) * HEADS * DH + (m / 2) * DH;
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[m], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                   {0, 0, 0, (uint32_t)o_offset}, {1, 1, 64, (uint32_t)DH},
                                   {0, 0, (uint32_t)HEADS * DH, 1}, -1, 0, true);
        }
        for (int odd = 0; odd < 2; odd++)
            for (int port = 0; port < 2; port++) {
                const uint32_t q_offset = (uint32_t)((size_t)round * 32 * Q_CORE_BYTES + (2 * port + odd) * PIECE_BYTES);
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[3 + odd], (npu_bd_id)(bd_offset + 1 + 2 * port), port ? it_channel_1 : it_channel_0,
                                       {0, 0, 0, q_offset}, {1, 1, 32, PIECE_BYTES}, {0, 0, 4 * PIECE_BYTES, 1}, -1, 0, false);
                // port 0: K, port 1: V^T; every other piece of each 128-key block
                seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[3 + odd], (npu_bd_id)(bd_offset + 2 + 2 * port), port ? it_channel_1 : it_channel_0,
                                       {0, 0, 0, port * kv_bytes + odd * PIECE_BYTES},
                                       {1, (uint32_t)L_padded / 128, blk_bytes / PIECE_BYTES / 2, PIECE_BYTES},
                                       {0, blk_bytes, 2 * PIECE_BYTES, 1}, -1, 0, false);
            }
        if (round > 0)
            for (int m = 0; m < 8; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    }
    for (int m = 0; m < 8; m++) seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    seq->cmds2seq();
}

} // namespace eg2_global
