// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "npu_utils/npu_utils.hpp"

/// d1 set packing of one row, [state][q1]..[qN]: question g owns tokens [e[g], e[g + 1]), e[0] = S (the state
/// length), e[ng] <= n. Every token sees the state, the state sees every token, a question token its own question.
struct d1_set_pack {
    int n = 0;          ///< real tokens of the row
    int ng = 0;         ///< questions, <= 16
    int e[17] = {0};    ///< group edges
};

/// the RTP words of one core: slot 0 of each buffer as the causal kernel, the set packing in slots 1..7
/// (window_size: n, mode, ng, e0..e4; L_begin: e5..e11; L_end: e12..e18)
inline void d1_attn_rtps(npu_sequence* seq, npu_tiles tile, int l_begin_address, int l_end_address, int window_size_address,
                         uint32_t L_begin, uint32_t L_end, uint32_t window, const d1_set_pack* set) {
    seq->rtp_write(tile, l_begin_address, L_begin);
    seq->rtp_write(tile, l_end_address, L_end);
    seq->rtp_write(tile, window_size_address, set ? set->n : window);
    seq->rtp_write(tile, window_size_address + 4, set ? 1 : 0);
    if (!set) return;
    seq->rtp_write(tile, window_size_address + 8, set->ng);
    for (int g = 0; g <= set->ng; g++) {
        const int addr = g < 5 ? window_size_address + 4 * (3 + g)
                       : g < 12 ? l_begin_address + 4 * (g - 4) : l_end_address + 4 * (g - 11);
        seq->rtp_write(tile, addr, set->e[g]);
    }
}

void gen_seq_1_4(
    npu_sequence* seq,
    const uint32_t L_begin,
    const uint32_t L_end,
    const int MAX_L,
    const int WINDOW_SIZE,
    const int lc,
    const int DH,
    const int Heads,
    const int Num_of_d_in_KV_cache, // the column size of KV_cache
    const int KV_CACHE_SIZE,
    bool is_sliding_window = false,
    const d1_set_pack* set = nullptr
){

    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(L_begin % (lc * 8) == 0);
    assert(L_end % (lc * 8) == 0);
    int using_window_size = is_sliding_window ? WINDOW_SIZE : (L_end);
    seq->clear_cmds();

    // Core-local byte offsets of the RTP buffers, read off the linker map
    // (build/bitstream/from_iron/core_0_2.elf.map, symbols *_attn_core_2_0, minus
    // the 0x70000 own-memory base). They move whenever a core buffer changes
    // size, so they are tabulated per supported `lq`.
    int l_begin_mha_address, l_end_mha_address, window_size_address;
    if (lc == 16) {
        l_begin_mha_address = 0x3C00; l_end_mha_address = 0x6200; window_size_address = 0x9080;
    } else if (lc == 32) {
        l_begin_mha_address = 0xF080; l_end_mha_address = 0x2080; window_size_address = 0xF0A0;
    } else {
        assert(false && "no RTP address table for this lq");
        return;
    }
    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            d1_attn_rtps(seq, tile, l_begin_mha_address, l_end_mha_address, window_size_address,
                         L_begin, L_end, using_window_size, set);
        }
    }
    // each CU has 8 CTs and works on 1 head. 
    int all_data_size = L_end - L_begin;
    const int data_per_round = lc * 8; 
    const int down_rounds = (all_data_size + data_per_round - 1) / data_per_round;
    
    int num_cu = 4;
    for (int head = 0; head < Heads / num_cu; head++){
        for (int round = 0; round < down_rounds; round++){
            int Lq_current = L_begin + round * data_per_round;
            int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            int kv_length = Lq_current - kv_begin + data_per_round;
            if (set) {  // set mask: every q chunk reads all keys [0, ceil128(n))
                kv_begin = 0;
                kv_length = (set->n + 127) / 128 * 128;
            }
            
            int bd_offset = (round % 2) * 8;
            
            for (int cu = 0; cu < num_cu; cu++){
                int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++){    
                    // receive y
                    size_t y_offset = head_offset * DH + (round * data_per_round + col * lc * 4) * DH * Heads; 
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
                size_t q_offset = head_offset * DH + round * data_per_round * DH * Heads;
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

            int kv_head_offset = head;
            int kv_chunk_offset = kv_head_offset / Num_of_d_in_KV_cache;
            int kv_head_offset_in_chunk = kv_head_offset % Num_of_d_in_KV_cache;
            
            size_t k_offset = kv_chunk_offset * MAX_L * DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * DH + kv_begin * DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            size_t v_offset = kv_chunk_offset * MAX_L * DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * DH + kv_begin * DH * Num_of_d_in_KV_cache + KV_CACHE_SIZE / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(DH)},
                {0, (uint32_t)128 * DH * Num_of_d_in_KV_cache, (uint32_t)DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            if (round > 0){
                for (int cu = 0; cu < num_cu; cu++){
                    for (int col = 0; col < 2; col++){
                        seq->npu_dma_wait(
                            IT[cu][col],
                            S2MM,
                            it_channel_0
                        );
                    } // col
                } // cu
            }// round > 0
        }// round
        for (int cu = 0; cu < num_cu; cu++){
            for (int col = 0; col < 2; col++){
                seq->npu_dma_wait(
                    IT[cu][col],
                    S2MM,
                    it_channel_0
                );
            } // col
        } // cu
    } // head
    seq->cmds2seq();
}