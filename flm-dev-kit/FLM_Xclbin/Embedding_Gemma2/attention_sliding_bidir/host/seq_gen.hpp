// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "npu_utils/npu_utils.hpp"

/// \brief bidirectional sliding-window attention, 4 query heads over 2 kv heads (head h reads kv head h / 2),
///        query q sees keys k with |k - q| <= window and k < L_valid
/// \param L_valid real rows; L_padded rows of q / kv / o, a multiple of 128
/// \note q, o: [L_padded][4 DH] bf16; kv: K [L_padded][2 DH] then V [L_padded][2 DH] bf16
inline void gen_seq_bidir(npu_sequence* seq, const int L_valid, const int L_padded, const int window, const int DH){
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    constexpr int Heads = 4, NKV = 2, num_cu = 4, lc = 16;
    assert(L_padded % (lc * 8) == 0 && L_valid > 0 && L_valid <= L_padded);
    const int Q_chunks = L_padded / (lc * 8);
    seq->clear_cmds();

    // RTPs (see kernel/attn.cc): L_valid, 128-query blocks, window
    const int l_valid_address = 61568;
    const int q_chunks_address = 11904;
    const int window_size_address = 61600;
    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_valid_address, L_valid);
            seq->rtp_write(tile, q_chunks_address, Q_chunks);
            seq->rtp_write(tile, window_size_address, window);
        }
    }

    // each CU (8 cores) works on one query head, 128 queries per round
    const int data_per_round = lc * 8;
    const size_t v_base = (size_t)L_padded * NKV * DH;
    for (int round = 0; round < Q_chunks; round++){
        const int q0 = round * data_per_round;
        // the kernel streams the same key range
        const int kv_begin = q0 - window > 0 ? ((q0 - window) & ~127) : 0;
        const int kv_end = std::min(L_padded, (q0 + data_per_round + window + 127) & ~127);
        const int kv_length = kv_end - kv_begin;

        int bd_offset = (round % 2) * 8;
        for (int cu = 0; cu < num_cu; cu++){
            for (int col = 0; col < 2; col++){
                // receive y
                size_t y_offset = cu * DH + (size_t)(q0 + col * lc * 4) * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[cu][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)y_offset},
                    {1, 1, (uint32_t)4 * lc, (uint32_t)(DH)},
                    {0, 0, (uint32_t)DH * Heads, 1},
                    -1, 0, true
                );
            }
            // send q
            size_t q_offset = cu * DH + (size_t)q0 * DH * Heads;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[cu][0],
                (npu_bd_id)(bd_offset + 1), it_channel_0,
                {0, 0, 0, (uint32_t)q_offset},
                {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                {0, 0, (uint32_t)DH * Heads, 1},
                -1, 0, false
            );
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[cu][0],
                (npu_bd_id)(bd_offset + 2), it_channel_1,
                {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                {1, 1, (uint32_t)lc * 4, (uint32_t)(DH)},
                {0, 0, (uint32_t)DH * Heads, 1},
                -1, 0, false
            );
        } // cu

        // kv head i feeds the 2 CUs of query heads 2 i and 2 i + 1
        for (int i = 0; i < NKV; i++){
            size_t k_offset = i * DH + (size_t)kv_begin * DH * NKV;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[i * 2 + 1][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * NKV, (uint32_t)DH * NKV, 1},
                -1, 0, false
            );
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[i * 2 + 1][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)(k_offset + v_base)},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * NKV, (uint32_t)DH * NKV, 1},
                -1, 0, false
            );
        }
        if (round > 0){
            for (int cu = 0; cu < num_cu; cu++){
                for (int col = 0; col < 2; col++){
                    seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                }
            }
        }
    } // round
    for (int cu = 0; cu < num_cu; cu++){
        for (int col = 0; col < 2; col++){
            seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}
