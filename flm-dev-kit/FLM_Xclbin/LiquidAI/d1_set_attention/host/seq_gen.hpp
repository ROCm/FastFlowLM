// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "npu_utils/npu_utils.hpp"

/// K / V travel in bfp16, the kernel's mmul operands: per KV head and 16-key block 32 tiles of 72 B (8 x 8 values,
/// per 8 one exponent byte + 8 int8). K tile 2 i + j holds keys 8 j .. x dims 8 i .. as [key][dim], V tile 2 i + j
/// the same values as [dim][key]. Layout: K [head][block][2304 B], then V the same.
static constexpr int D1_KV_BLOCK_BYTES = 32 * 72;
inline size_t d1_kv_bytes(int kv_heads, int MAX_L) { return (size_t)2 * kv_heads * (MAX_L / 16) * D1_KV_BLOCK_BYTES; }

/// 8 bf16 (bits) -> one bfp16 block: the largest exponent, 8 int8 mantissas rounded to nearest even
inline void d1_pack8(const uint16_t* src, uint8_t* d) {
    uint32_t e = 0;
    for (int i = 0; i < 8; i++) e = std::max<uint32_t>(e, (src[i] >> 7) & 0xFF);
    memset(d, 0, 9);
    if (e < 6) return;
    d[0] = (uint8_t)e;
    for (int i = 0; i < 8; i++) {
        uint32_t u = (uint32_t)src[i] << 16;
        float x;
        memcpy(&x, &u, 4);
        const float q = std::nearbyint(std::ldexp(x, 133 - (int)e));
        d[1 + i] = (uint8_t)(int8_t)std::max(-128.0f, std::min(127.0f, q));
    }
}

/// K [MAX_L][kv_heads x dh] and V the same (bf16 bits) into dst (d1_kv_bytes)
inline void d1_pack_kv(uint8_t* dst, const uint16_t* k, const uint16_t* v, int kv_heads, int dh, int MAX_L) {
    const size_t v_off = (size_t)kv_heads * (MAX_L / 16) * D1_KV_BLOCK_BYTES;
    std::vector<uint16_t> col(8);
    for (int h = 0; h < kv_heads; h++)
        for (int b = 0; b < MAX_L / 16; b++) {
            uint8_t* kd = dst + ((size_t)h * (MAX_L / 16) + b) * D1_KV_BLOCK_BYTES;
            uint8_t* vd = kd + v_off;
            for (int key = 0; key < 16; key++)
                for (int i = 0; i < dh / 8; i++)
                    d1_pack8(k + (size_t)(16 * b + key) * dh * kv_heads + h * dh + 8 * i,
                             kd + (2 * i + key / 8) * 72 + (key % 8) * 9);
            for (int dim = 0; dim < dh; dim++)
                for (int j = 0; j < 2; j++) {
                    for (int key = 0; key < 8; key++) col[key] = v[(size_t)(16 * b + 8 * j + key) * dh * kv_heads + h * dh + dim];
                    d1_pack8(col.data(), vd + (2 * (dim / 8) + j) * 72 + (dim % 8) * 9);
                }
        }
}

/// d1 set packing of one row, [state][q1]..[qN]: question g owns tokens [e[g], e[g + 1]), e[0] = S (the state
/// length), e[ng] <= n. Every token sees the state, the state sees every token, a question token its own question.
/// tree: the same, causally (the state a trunk, the questions its branches; S = 0: independent packed rows).
struct d1_set_pack {
    int n = 0;          ///< real tokens of the row
    bool tree = false;  ///< mode 2 (tree) instead of 1 (set)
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
    seq->rtp_write(tile, window_size_address + 4, set ? (set->tree ? 2 : 1) : 0);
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
    // size. The kernel is built for lq = 32 only (kernel/common.h).
    if (lc != 32) throw std::runtime_error("d1_set_attention: RTP addresses are known for lq = 32 only");
    const int l_begin_mha_address = 0xE980, l_end_mha_address = 0x1980, window_size_address = 0xE9A0;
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

            // packed K / V (d1_pack_kv): kv_begin and kv_length are whole 16-key blocks
            assert(kv_begin % 16 == 0 && kv_length % 128 == 0);
            const uint32_t blk_words = D1_KV_BLOCK_BYTES / 4, head_words = (uint32_t)(MAX_L / 16) * blk_words;
            const uint32_t k_word = head * head_words + kv_begin / 16 * blk_words;
            const uint32_t v_word = k_word + (uint32_t)(Heads / 4) * head_words;
            seq->npu_dma_memcpy_nd(
                4, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, k_word},
                {1, (uint32_t)kv_length / 128, 8, blk_words},
                {0, 8 * blk_words, blk_words, 1},
                -1, 0, false
            );
            seq->npu_dma_memcpy_nd(
                4, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, v_word},
                {1, (uint32_t)kv_length / 128, 8, blk_words},
                {0, 8 * blk_words, blk_words, 1},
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