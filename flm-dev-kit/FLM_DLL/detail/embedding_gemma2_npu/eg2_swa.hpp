// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_swa.hpp
/// \brief host side of the embedding_gemma2 sliding-layer attention (FLM_Xclbin/Embedding_Gemma2/
///        attention_sliding_bidir: the engine's copy of its host/seq_gen.hpp, keep in sync): fused bidirectional
///        sliding-window attention, 4 query heads over 2 kv heads of 256, query q sees keys k with |k - q| <= window
///        and k < L_valid; 4 CUs of 8 cores, one query head each, 128 queries per round.
///          arg 0: o  bf16 [L_padded][4 DH]
///          arg 1: q  bf16 [L_padded][4 DH]
///          arg 2: kv bf16 K [L_padded][2 DH], then V [L_padded][2 DH]
///        Rows L_valid .. L_padded of q / kv must be zero: the matmuls run as bfp16 (8 values per shared exponent),
///        so other values there would swamp the real keys of the block they share.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"

namespace eg2_swa {

static constexpr int DH = 256, HEADS = 4, NKV = 2;

// RTP addresses (build/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t L_VALID_ADDR = 61568, Q_CHUNKS_ADDR = 11904, WINDOW_ADDR = 61600;

inline int padded(int L) { return (L + 127) / 128 * 128; }

inline void gen_seq_bidir(npu_sequence* seq, const int L_valid, const int L_padded, const int window) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    constexpr int num_cu = 4, lc = 16, data_per_round = lc * 8;
    assert(L_padded % data_per_round == 0 && L_valid > 0 && L_valid <= L_padded);
    const int Q_chunks = L_padded / data_per_round;
    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, L_VALID_ADDR, L_valid);
            seq->rtp_write(tile, Q_CHUNKS_ADDR, Q_chunks);
            seq->rtp_write(tile, WINDOW_ADDR, window);
        }
    const size_t v_base = (size_t)L_padded * NKV * DH;
    for (int round = 0; round < Q_chunks; round++) {
        const int q0 = round * data_per_round;
        // the kernel streams the same key range
        const int kv_begin = q0 - window > 0 ? ((q0 - window) & ~127) : 0;
        const int kv_end = std::min(L_padded, (q0 + data_per_round + window + 127) & ~127);
        const uint32_t kv_length = (uint32_t)(kv_end - kv_begin);
        const int bd_offset = (round % 2) * 8;
        for (int cu = 0; cu < num_cu; cu++) {
            for (int col = 0; col < 2; col++) {
                const size_t y_offset = cu * DH + (size_t)(q0 + col * lc * 4) * DH * HEADS;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                       {0, 0, 0, (uint32_t)y_offset}, {1, 1, (uint32_t)4 * lc, (uint32_t)DH},
                                       {0, 0, (uint32_t)DH * HEADS, 1}, -1, 0, true);
            }
            const size_t q_offset = cu * DH + (size_t)q0 * DH * HEADS;
            for (int ch = 0; ch < 2; ch++)
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1 + ch), ch ? it_channel_1 : it_channel_0,
                                       {0, 0, 0, (uint32_t)(q_offset + (size_t)ch * lc * 4 * DH * HEADS)},
                                       {1, 1, (uint32_t)lc * 4, (uint32_t)DH}, {0, 0, (uint32_t)DH * HEADS, 1}, -1, 0, false);
        }
        // kv head i feeds the 2 CUs of query heads 2 i and 2 i + 1
        for (int i = 0; i < NKV; i++) {
            const size_t k_offset = i * DH + (size_t)kv_begin * DH * NKV;
            for (int ch = 0; ch < 2; ch++)
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd_offset + 3 + ch), ch ? it_channel_1 : it_channel_0,
                                       {0, 0, 0, (uint32_t)(k_offset + (ch ? v_base : 0))},
                                       {1, kv_length / 128, 128, (uint32_t)DH}, {0, (uint32_t)128 * DH * NKV, (uint32_t)DH * NKV, 1},
                                       -1, 0, false);
        }
        if (round > 0)
            for (int cu = 0; cu < num_cu; cu++)
                for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    for (int cu = 0; cu < num_cu; cu++)
        for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    seq->cmds2seq();
}

} // namespace eg2_swa
