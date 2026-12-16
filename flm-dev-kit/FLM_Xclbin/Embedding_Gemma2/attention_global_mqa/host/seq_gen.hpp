// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <algorithm>
#include <cassert>
#include "npu_utils/npu_utils.hpp"

// embedding_gemma2 global layers: bidirectional attention over all L_valid keys, 4 q heads sharing one kv head of 512.
// A round is 128 positions x 4 heads, 16 query rows per core. Group g (columns 4 g .. 4 g + 3) streams from shim 4 g + 3:
// channel 0 carries the round's q for 8 of its cores and then all of K, channel 1 the q of the other 8 and then all of V^T.
// Memtile m returns o for positions (m % 2) x 64 .. + 63 of head m / 2.
// The engine keeps a copy of this (FLM_DLL/detail/embedding_gemma2_npu/eg2_global.hpp); keep the two in sync.
// RTP addresses: after a rebuild, re-read them from build/<MODEL_TYPE>/xclbins/rtp_addresses.txt
namespace eg2_global {

static constexpr uint32_t l_valid_address = 62464;
static constexpr uint32_t rounds_address = 62496;

static constexpr int rows_per_round = 128;
static constexpr int DH = 512;
static constexpr int Heads = 4;
static constexpr uint32_t row_bytes = DH * 9 / 8;                          // one row of 512 as bfp16
static constexpr uint32_t q_port_bytes = 8 * 16 * row_bytes;               // 8 cores x 16 rows, per port and round

inline int padded(int L) { return (L + rows_per_round - 1) / rows_per_round * rows_per_round; }

// arg 0: o bf16 [L_padded][Heads x DH]
// arg 1: q bfp16 [round][group 2][port 2][q_port_bytes] (layout in gen_global_layout, host.cpp)
// arg 2: K bfp16 [L_padded / 16][DH / 8][2][72], then V^T [L_padded / 128][DH / 16][8][4][72]
// Rows L_valid .. L_padded of q, K and V are zero.
inline void gen_global_seq(npu_sequence* seq, const int L_valid, const int L_padded) {
    npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(L_padded % rows_per_round == 0 && L_valid > 0 && L_valid <= L_padded);
    const int rounds = L_padded / rows_per_round;
    const uint32_t kv_bytes = (uint32_t)L_padded * row_bytes;
    const uint32_t blk_bytes = 128 * row_bytes;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_valid_address, L_valid);
            seq->rtp_write(tile, rounds_address, rounds);
        }
    }

    for (int round = 0; round < rounds; round++){
        const int q0 = round * rows_per_round;
        const int bd_offset = (round % 2) * 8;
        for (int m = 0; m < 8; m++){
            const size_t o_offset = (size_t)(q0 + (m % 2) * 64) * Heads * DH + (m / 2) * DH;
            seq->npu_dma_memcpy_nd(
                2, 0,
                S2MM, IT[m],
                (npu_bd_id)(bd_offset + 0), it_channel_0,
                {0, 0, 0, (uint32_t)o_offset},
                {1, 1, 64, (uint32_t)DH},
                {0, 0, (uint32_t)Heads * DH, 1},
                -1, 0, true
            );
        }
        for (int g = 0; g < 2; g++){
            for (int port = 0; port < 2; port++){
                const uint32_t q_offset = (uint32_t)(((size_t)round * 2 + g) * 2 + port) * q_port_bytes;
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[4 * g + 3],
                    (npu_bd_id)(bd_offset + 1 + 2 * port), port == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, q_offset},
                    {1, 1, q_port_bytes / 512, 512},
                    {0, 0, 512, 1},
                    -1, 0, false
                );
                // port 0: K, port 1: V^T, 128 keys a block
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[4 * g + 3],
                    (npu_bd_id)(bd_offset + 2 + 2 * port), port == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, port * kv_bytes},
                    {1, (uint32_t)L_padded / 128, blk_bytes / 512, 512},
                    {0, blk_bytes, 512, 1},
                    -1, 0, false
                );
            }
        }
        if (round > 0){
            for (int m = 0; m < 8; m++){
                seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
            }
        }
    }
    for (int m = 0; m < 8; m++){
        seq->npu_dma_wait(IT[m], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace eg2_global
