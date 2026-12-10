// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_attn_seq.hpp
/// \brief host side of the d1 attention kernel (FLM_Xclbin/LiquidAI/d1_set_attention, the engine's copy of its
///        host/seq_gen.hpp, keep in sync): causal / sliding-window attention, and the d1 set mask.
///          arg 0: o  bf16 [rows][heads x 128] (rows from L_begin)
///          arg 1: q  bf16 [rows][heads x 128]
///          arg 2: kv bf16 K [MAX_L][4 x 128], then V [MAX_L][4 x 128] at KV_CACHE_SIZE / 2 elements
#include <cassert>
#include <cstdint>
#include "npu_utils/npu_instr_utils.hpp"

namespace d1_attn {

/// d1 set packing of one row, [state][q1]..[qN]: question g owns tokens [e[g - 1], e[g]), e[0] = S (the state
/// length), e[ng] <= n. Every token sees the state, the state sees every token, a question token its own question.
struct set_pack {
    int n = 0;          ///< real tokens of the row
    int ng = 0;         ///< questions, <= 16
    int e[17] = {0};    ///< group edges
};

// RTP addresses of the lc = 16 build (build/xclbins/rtp_addresses.txt of the unit)
static constexpr int L_BEGIN_ADDR = 0x3C00, L_END_ADDR = 0x6200, WINDOW_ADDR = 0x9080;
static constexpr int LC = 16, DH = 128, HEADS = 16, KV_HEADS = 4;

/// the RTP words of one core: slot 0 of each buffer as the causal kernel, the set packing in slots 1..7
/// (window_size: n, mode, ng, e0..e4; L_begin: e5..e11; L_end: e12..e18)
inline void rtps(npu_sequence* seq, npu_tiles tile, uint32_t L_begin, uint32_t L_end, uint32_t window, const set_pack* set) {
    seq->rtp_write(tile, L_BEGIN_ADDR, L_begin);
    seq->rtp_write(tile, L_END_ADDR, L_end);
    seq->rtp_write(tile, WINDOW_ADDR, set ? set->n : window);
    seq->rtp_write(tile, WINDOW_ADDR + 4, set ? 1 : 0);
    if (!set) return;
    seq->rtp_write(tile, WINDOW_ADDR + 8, set->ng);
    for (int g = 0; g <= set->ng; g++) {
        const int addr = g < 5 ? WINDOW_ADDR + 4 * (3 + g) : g < 12 ? L_BEGIN_ADDR + 4 * (g - 4) : L_END_ADDR + 4 * (g - 11);
        seq->rtp_write(tile, addr, set->e[g]);
    }
}

/// rows [L_begin, L_end) (multiples of 128) of one sequence whose KV holds MAX_L rows; window: the sliding window
/// (sliding layers), set: the d1 set mask (full layers; every q chunk reads the keys [0, ceil128(n)))
inline void gen_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, int MAX_L, int window, bool sliding,
                    const set_pack* set = nullptr) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(L_begin % (LC * 8) == 0 && L_end % (LC * 8) == 0);
    const int KV_CACHE_SIZE = 2 * MAX_L * DH * KV_HEADS;
    const int using_window_size = sliding ? window : (int)L_end;
    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) rtps(seq, get_tile(row, col), L_begin, L_end, using_window_size, set);
    // each CU (column pair) works on one head per pass
    const int data_per_round = LC * 8;
    const int down_rounds = ((int)(L_end - L_begin) + data_per_round - 1) / data_per_round;
    const int num_cu = 4;
    for (int head = 0; head < HEADS / num_cu; head++) {
        for (int round = 0; round < down_rounds; round++) {
            const int Lq_current = (int)L_begin + round * data_per_round;
            int kv_begin = Lq_current - using_window_size > 0 ? Lq_current - using_window_size : 0;
            int kv_length = Lq_current - kv_begin + data_per_round;
            if (set) {
                kv_begin = 0;
                kv_length = (set->n + 127) / 128 * 128;
            }
            const int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++) {
                const int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++) {
                    const size_t y_offset = head_offset * DH + (size_t)(round * data_per_round + col * LC * 4) * DH * HEADS;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset}, {1, 1, (uint32_t)4 * LC, (uint32_t)DH}, {0, 0, (uint32_t)DH * HEADS, 1},
                        -1, 0, true);
                }
                const size_t q_offset = head_offset * DH + (size_t)round * data_per_round * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset}, {1, 1, (uint32_t)LC * 4, (uint32_t)DH}, {0, 0, (uint32_t)DH * HEADS, 1},
                    -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)LC * 4 * DH * HEADS)}, {1, 1, (uint32_t)LC * 4, (uint32_t)DH},
                    {0, 0, (uint32_t)DH * HEADS, 1}, -1, 0, false);
            }
            // one KV head per pass (4 heads per chunk of the cache row)
            const size_t k_offset = (size_t)head * DH + (size_t)kv_begin * DH * KV_HEADS;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[1][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset}, {1, (uint32_t)kv_length / 128, 128, (uint32_t)DH},
                {0, (uint32_t)128 * DH * KV_HEADS, (uint32_t)DH * KV_HEADS, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[1][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)(k_offset + KV_CACHE_SIZE / 2)}, {1, (uint32_t)kv_length / 128, 128, (uint32_t)DH},
                {0, (uint32_t)128 * DH * KV_HEADS, (uint32_t)DH * KV_HEADS, 1}, -1, 0, false);
            if (round > 0)
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace d1_attn
