// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <algorithm>
#include <cassert>
#include "npu_utils/npu_utils.hpp"

// embedding_gemma2 sliding layers: bidirectional window attention, 4 q heads over 2 kv heads of 256. A q head is a column
// pair (8 cores x 32 rows = 256 query rows per round); kv head i streams from shim 4 i + 3 to columns 4 i .. 4 i + 3.
// The engine keeps a copy of this (FLM_DLL/detail/embedding_gemma2_npu/eg2_swa.hpp); keep the two in sync.
// RTP addresses: after a rebuild, re-read them from build/<MODEL_TYPE>/xclbins/rtp_addresses.txt
static constexpr uint32_t l_valid_address = 64256;
static constexpr uint32_t q_chunks_address = 64288;
static constexpr uint32_t window_size_address = 64320;

static constexpr int rows_per_round = 256;

inline int sliding_padded(int L) { return (L + rows_per_round - 1) / rows_per_round * rows_per_round; }

// q, K and V^T are bfp16 tiles (288 bytes per row of 256): q [head][L_padded / 16][...], K [kv head][L_padded / 16][...],
// then V^T [kv head][L_padded / 128][chunk-major 36,864 B] (gen_mha_bfp16_layout in host.cpp). Rows L_valid .. L_padded are
// zero. o is bf16 [L_padded][Heads DH].
inline void gen_sliding_seq(npu_sequence* seq, const int L_valid, const int L_padded, const int window, const int Heads,
                            const int KV_heads, const int DH) {
    const uint32_t row_bytes = DH * 9 / 8;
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
        const uint32_t kv_length = (uint32_t)(kv_end - kv_begin);

        const int bd_offset = (round % 2) * 8;
        for (int cu = 0; cu < 4; cu++){
            for (int col = 0; col < 2; col++){
                const size_t y_offset = cu * DH + (size_t)(q0 + col * rows_per_memtile) * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[cu][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)y_offset},
                    {1, 1, (uint32_t)rows_per_memtile, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, true
                );
            }
            const uint32_t q_bytes = (uint32_t)((size_t)cu * L_padded + q0) * row_bytes;
            for (int half = 0; half < 2; half++) {
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1 + half), half == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, q_bytes + half * (uint32_t)rows_per_memtile * row_bytes},
                    {1, 1, (uint32_t)rows_per_memtile * row_bytes / 512, 512},
                    {0, 0, 512, 1},
                    -1, 0, false
                );
            }
        }
        // kv head i: K then V^T, 128 keys a block, through shim 4 i + 3
        for (int kvh = 0; kvh < KV_heads; kvh++){
            for (int part = 0; part < 2; part++) {
                const uint32_t kv_bytes = (uint32_t)(((size_t)(part * KV_heads + kvh) * L_padded + kv_begin) * row_bytes);
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[kvh * 2 + 1][1],
                    (npu_bd_id)(bd_offset + 3 + part), part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, kv_bytes},
                    {1, kv_length / 128, 128 * row_bytes / 512, 512},
                    {0, 128 * row_bytes, 512, 1},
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
