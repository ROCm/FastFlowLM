// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <algorithm>
#include <cassert>
#include "npu_utils/npu_utils.hpp"

// embedding_gemma2 sliding layers: bidirectional window attention, 4 q heads over 2 kv heads of 256. A q head is a column
// pair (8 cores x 32 rows = 256 query rows per round). Kv head j streams q heads 2 j, 2 j + 1 and its K and V^T from shim
// 4 j + 3 to columns 4 j .. 4 j + 3, over two ports (shim MM2S 0 and 1, one dh half each).
// The engine keeps a copy of this (FLM_DLL/detail/embedding_gemma2_npu/eg2_swa.hpp); keep the two in sync.
// RTP addresses: after a rebuild, re-read them from build/<MODEL_TYPE>/xclbins/rtp_addresses.txt
static constexpr uint32_t l_valid_address = 63744;
static constexpr uint32_t q_chunks_address = 63776;
static constexpr uint32_t window_size_address = 63808;

static constexpr int rows_per_round = 256;

inline int sliding_padded(int L) { return (L + rows_per_round - 1) / rows_per_round * rows_per_round; }

// q is bfp16 tiles (288 bytes per row of 256) [head][L_padded / 16][4608 B]. kv is [kv head][L_padded / 128][16 x 4608 B]:
// slots 0 .. 7 the K tiles of the block's 16-key groups, slot 8 + j V^T dh blocks 2 j, 2 j + 1 then 16 + 2 j, 17 + 2 j
// (gen_mha_bfp16_layout in host.cpp). A port takes one 2304-byte half of every slot. Rows L_valid .. L_padded are zero.
// o is the o projection's bfp16 x (rows of Heads DH): [L_padded / 8][Heads DH / 8][8 rows][9 B].
inline void gen_sliding_seq(npu_sequence* seq, const int L_valid, const int L_padded, const int window, const int Heads,
                            const int KV_heads, const int DH) {
    const uint32_t row_bytes = DH * 9 / 8;
    const uint32_t half_bytes = 8 * row_bytes;            // one port's half of a 16-key slot
    const uint32_t block_bytes = 128 * 2 * row_bytes;     // K and V^T of 128 keys
    const uint32_t group_bytes = (uint32_t)Heads * DH * 9;   // 8 rows of o
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(Heads == 4 && KV_heads == 2);
    assert(L_padded % rows_per_round == 0 && L_valid > 0 && L_valid <= L_padded);
    const int rows_per_memtile = rows_per_round / 2;
    const int Q_chunks = L_padded / rows_per_round;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_valid_address, L_valid);
            seq->rtp_write(tile, q_chunks_address, Q_chunks);
            seq->rtp_write(tile, window_size_address, window);
        }
    }

    for (int round = 0; round < Q_chunks; round++){
        const int q0 = round * rows_per_round;
        // the kernel takes the same key range
        const int kv_begin = q0 - window > 0 ? ((q0 - window) & ~127) : 0;
        const int kv_end = std::min(L_padded, (q0 + rows_per_round + window + 127) & ~127);
        const uint32_t kv_slots = (uint32_t)(kv_end - kv_begin) / 128 * 16;

        const int bd_offset = (round % 2) * 8;
        for (int cu = 0; cu < 4; cu++){
            for (int col = 0; col < 2; col++){
                // head cu's DH * 9 bytes of each 8-row group
                const size_t o_offset = (size_t)(q0 + col * rows_per_memtile) / 8 * group_bytes + (size_t)cu * DH * 9;
                seq->npu_dma_memcpy_nd(
                    1, 0,
                    S2MM, IT[cu][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)o_offset},
                    {1, 1, (uint32_t)rows_per_memtile / 8, (uint32_t)DH * 9},
                    {0, 0, group_bytes, 1},
                    -1, 0, true
                );
            }
        }
        // kv head j, port h: q of head 2 j + h (256 rows), then dh half h of each slot of the blocks [kv_begin, kv_end)
        for (int kvh = 0; kvh < KV_heads; kvh++){
            for (int h = 0; h < 2; h++) {
                const uint32_t q_bytes = (uint32_t)(((size_t)(2 * kvh + h) * L_padded + q0) * row_bytes);
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[kvh * 2 + 1][1],
                    (npu_bd_id)(bd_offset + 1 + 2 * h), h == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, q_bytes},
                    {1, 1, (uint32_t)rows_per_round * row_bytes / 512, 512},
                    {0, 0, 512, 1},
                    -1, 0, false
                );
                const uint32_t kv_bytes = (uint32_t)((size_t)kvh * L_padded * 2 * row_bytes + (size_t)kv_begin / 128 * block_bytes
                                                     + h * half_bytes);
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[kvh * 2 + 1][1],
                    (npu_bd_id)(bd_offset + 2 + 2 * h), h == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, kv_bytes},
                    {1, 1, kv_slots, half_bytes},
                    {0, 0, 2 * half_bytes, 1},
                    -1, 0, false
                );
            }
        }
        if (round > 0){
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
