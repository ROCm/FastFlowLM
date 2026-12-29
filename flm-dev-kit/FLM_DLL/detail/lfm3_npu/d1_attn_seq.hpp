// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_attn_seq.hpp
/// \brief host side of the d1 attention kernel (FLM_Xclbin/LiquidAI/d1_set_attention, the engine's copy of its
///        host/seq_gen.hpp, keep in sync): causal / sliding-window attention, and the d1 set mask.
///          arg 0: o  bf16 [rows][heads x 128] (rows from L_begin)
///          arg 1: q  bf16 [rows][heads x 128]
///          arg 2: kv bfp16 K then V, pack_kv's layout (kv_bytes(MAX_L))
#include <cassert>
#include <cstdint>
#include <cstring>
#include "npu_utils/npu_instr_utils.hpp"
#include "d1_acc16.hpp"

namespace d1_attn {

/// d1 set packing of one row, [state][q1]..[qN]: question g owns tokens [e[g - 1], e[g]), e[0] = S (the state
/// length), e[ng] <= n. Every token sees the state, the state sees every token, a question token its own question.
/// tree: the same, causally (the state a trunk, the questions its branches).
struct set_pack {
    int n = 0;          ///< real tokens of the row
    bool tree = false;  ///< mode 2 (tree) instead of 1 (set)
    int ng = 0;         ///< questions, <= 16
    int e[17] = {0};    ///< group edges
};

// RTP addresses of the lc = 32 build (the unit's seq_gen.hpp table)
static constexpr int L_BEGIN_ADDR = 0xE980, L_END_ADDR = 0x1980, WINDOW_ADDR = 0xE9A0;
static constexpr int LC = 32, DH = 128, HEADS = 16, KV_HEADS = 4;
/// q rows of one attention call are a multiple of this (8 cores x LC rows per round)
static constexpr int ROWS = LC * 8;

/// K / V travel in bfp16, the kernel's mmul operands: per KV head and 16-key block 32 tiles of 72 B (8 x 8 values,
/// per 8 one exponent byte + 8 int8, see d1_acc16::pack16). K tile 2 i + j holds keys 8 j .. x dims 8 i .. as
/// [key][dim], V tile 2 i + j the same values as [dim][key]. Layout: K [head][block][2304 B], then V the same.
static constexpr int KV_BLOCK_BYTES = 32 * 72;
inline size_t kv_bytes(int MAX_L) { return (size_t)2 * KV_HEADS * (MAX_L / 16) * KV_BLOCK_BYTES; }

/// the 16-key blocks [b0, b1) of K [MAX_L][4 x 128] and V [MAX_L][4 x 128] (bf16 bits) into dst (kv_bytes(MAX_L))
inline void pack_kv(uint8_t* dst, const uint16_t* k, const uint16_t* v, int MAX_L, int b0, int b1) {
    const size_t v_off = (size_t)KV_HEADS * (MAX_L / 16) * KV_BLOCK_BYTES;
    for (int h = 0; h < KV_HEADS; h++)
        for (int b = b0; b < b1; b++) {
            uint8_t* kd = dst + ((size_t)h * (MAX_L / 16) + b) * KV_BLOCK_BYTES;
            uint8_t* vd = kd + v_off;
            for (int key = 0; key < 16; key++) {
                const uint16_t* src = k + (size_t)(16 * b + key) * DH * KV_HEADS + h * DH;
                uint8_t* d = kd + (key / 8) * 72 + (key % 8) * 9;
                for (int i = 0; i < DH / 8; i += 2) d1_acc16::pack16(src + 8 * i, d + 2 * i * 72, d + 2 * (i + 1) * 72);
            }
            alignas(64) uint16_t col[16];
            for (int dim = 0; dim < DH; dim++) {
                for (int key = 0; key < 16; key++) col[key] = v[(size_t)(16 * b + key) * DH * KV_HEADS + h * DH + dim];
                uint8_t* d = vd + (dim / 8) * 2 * 72 + (dim % 8) * 9;
                d1_acc16::pack16(col, d, d + 72);
            }
        }
}

/// the RTP words of one core: slot 0 of each buffer as the causal kernel, the set packing in slots 1..7
/// (window_size: n, mode, ng, e0..e4; L_begin: e5..e11; L_end: e12..e18)
inline void rtps(npu_sequence* seq, npu_tiles tile, uint32_t L_begin, uint32_t L_end, uint32_t window, const set_pack* set) {
    seq->rtp_write(tile, L_BEGIN_ADDR, L_begin);
    seq->rtp_write(tile, L_END_ADDR, L_end);
    seq->rtp_write(tile, WINDOW_ADDR, set ? set->n : window);
    seq->rtp_write(tile, WINDOW_ADDR + 4, set ? (set->tree ? 2 : 1) : 0);
    if (!set) return;
    seq->rtp_write(tile, WINDOW_ADDR + 8, set->ng);
    for (int g = 0; g <= set->ng; g++) {
        const int addr = g < 5 ? WINDOW_ADDR + 4 * (3 + g) : g < 12 ? L_BEGIN_ADDR + 4 * (g - 4) : L_END_ADDR + 4 * (g - 11);
        seq->rtp_write(tile, addr, set->e[g]);
    }
}

/// rows [L_begin, L_end) (multiples of ROWS) of one sequence whose KV holds MAX_L rows; window: the sliding window
/// (sliding layers), set: the d1 set mask (full layers; every q chunk reads the keys [0, ceil128(n)))
inline void gen_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L_end, int MAX_L, int window, bool sliding,
                    const set_pack* set = nullptr) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(L_begin % (LC * 8) == 0 && L_end % (LC * 8) == 0);
    const uint32_t blk_words = KV_BLOCK_BYTES / 4, head_words = (uint32_t)(MAX_L / 16) * blk_words;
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
            // one KV head per pass: its blocks [kv_begin / 16, ..), K on channel 0, V on channel 1
            assert(kv_begin % 16 == 0 && kv_length % 128 == 0);
            const uint32_t k_word = (uint32_t)head * head_words + (uint32_t)kv_begin / 16 * blk_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[1][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, k_word}, {1, (uint32_t)kv_length / 128, 8, blk_words}, {0, 8 * blk_words, blk_words, 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[1][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, k_word + KV_HEADS * head_words}, {1, (uint32_t)kv_length / 128, 8, blk_words},
                {0, 8 * blk_words, blk_words, 1}, -1, 0, false);
            if (round > 0)
                for (int cu = 0; cu < num_cu; cu++)
                    for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
        for (int cu = 0; cu < num_cu; cu++)
            for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// 32-core switched flash attention (MuseGlimmer/prefill_overlay, variant attn_gqa4 + D1_SET_MASK):
/// 4 CUs x 4 Q heads = 16 Q / 4 KV in 1 round, DH = 128, plain bf16 K [MAX_L][512] + V [MAX_L][512].
/// Supports sliding-window causal (`sliding == true`) and d1 set mask (`set != nullptr`).
inline void gen_seq_gqa4(npu_sequence* seq, uint32_t L_begin, uint32_t L_wanted, int MAX_L,
                         int window, bool sliding, const set_pack* set = nullptr) {
    constexpr uint32_t ATTN_RTP_ADDR = 64768;
    constexpr uint32_t ATTN_OP_LOCK_REG = 0x1F000 + 16 * 15;
    constexpr uint32_t ATTN_OP_ID = 2;
    constexpr uint32_t ATTN_RTP_OP = 0, ATTN_RTP_CALLS = 1, ATTN_RTP_SWITCHED = 2;
    constexpr uint32_t ATTN_RTP_L_BEGIN = 8, ATTN_RTP_L_CHUNKS = 9, ATTN_RTP_WINDOW = 10;
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    const int lc = 16;
    const int num_cu = 4;
    const int heads_per_cu = 4;
    const int Heads = 16, KV_Heads = 4, DH = 128;
    const int data_per_round = lc * 8;   // 128
    const int Q_chunks = (int)L_wanted / data_per_round;
    const uint32_t DK = (uint32_t)(KV_Heads * DH);   // 512
    const size_t KV_HALF_ELEMS = (size_t)MAX_L * DK;
    assert(L_wanted % data_per_round == 0 && (sliding || set != nullptr));
    assert(!set || (set->ng >= 0 && set->ng <= 16));

    seq->clear_cmds();
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 8; c++) {
            const auto tile = get_tile(r + 2, c);
            seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_BEGIN, L_begin);
            seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * ATTN_RTP_L_CHUNKS, (uint32_t)Q_chunks);
            if (set) {
                seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 0), (uint32_t)set->n);
                seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 1), 1u);
                seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 2), (uint32_t)set->ng);
                for (int g = 0; g <= set->ng; g++)
                    seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 3 + g), (uint32_t)set->e[g]);
            } else {
                seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 0), (uint32_t)window);
                seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * (ATTN_RTP_WINDOW + 1), 0u);
            }
            seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * ATTN_RTP_OP, ATTN_OP_ID);
            seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * ATTN_RTP_CALLS, 1u);
            seq->rtp_write(tile, ATTN_RTP_ADDR + 4 * ATTN_RTP_SWITCHED, 1u);
        }
    }
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 8; c++)
            seq->rtp_write(get_tile(r + 2, c), ATTN_OP_LOCK_REG, 1u);

    const uint32_t row_stride = DK;
    for (int round = 0; round < Q_chunks; round++) {
        const int Lq_current = (int)L_begin + round * data_per_round;
        int kv_begin = 0, kv_length = 0;
        if (set) {
            kv_begin = 0;
            kv_length = ((set->n + data_per_round - 1) / data_per_round) * data_per_round;
        } else {
            kv_begin = std::max(Lq_current - window + 1, 0) / data_per_round * data_per_round;
            kv_length = (Lq_current + 2 * data_per_round - 1 - kv_begin) / data_per_round * data_per_round;
        }
        const int bd_offset = (round % 2) * 8;
        const uint32_t nb = (uint32_t)kv_length / 128;
        const uint32_t g = (nb + 1023) / 1024;
        const uint32_t rest = nb % g;
        const std::vector<uint32_t> kv_size = {1, nb / g, 128 * g, (uint32_t)DH};
        const std::vector<uint32_t> kv_stride = {0, 128 * g * row_stride, row_stride, 1};
        const std::vector<uint32_t> rest_size = {1, 1, 128 * rest, (uint32_t)DH};
        const std::vector<uint32_t> rest_stride = {0, 0, row_stride, 1};
        const size_t rest_offset = (size_t)(nb - rest) * 128 * row_stride;

        for (int cu = 0; cu < num_cu; cu++) {
            const int head_offset = cu * heads_per_cu;
            for (int col = 0; col < 2; col++) {
                const size_t y_offset =
                    (size_t)head_offset * DH + (size_t)(Lq_current + col * lc * 4) * DH * Heads;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd_offset + 0), it_channel_0,
                                       {0, 0, 0, (uint32_t)y_offset},
                                       {1, (uint32_t)heads_per_cu, (uint32_t)(4 * lc), (uint32_t)DH},
                                       {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, true, aggressive_cache);
            }
            const size_t q_offset = (size_t)head_offset * DH + (size_t)Lq_current * DH * Heads;
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 1), it_channel_0,
                                   {0, 0, 0, (uint32_t)q_offset},
                                   {1, (uint32_t)heads_per_cu, (uint32_t)(lc * 4), (uint32_t)DH},
                                   {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd_offset + 2), it_channel_1,
                                   {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * DH * Heads)},
                                   {1, (uint32_t)heads_per_cu, (uint32_t)(lc * 4), (uint32_t)DH},
                                   {0, (uint32_t)DH, (uint32_t)(DH * Heads), 1}, -1, 0, false, aggressive_cache);

            const size_t k_offset = (size_t)cu * DH + (size_t)kv_begin * row_stride;
            const size_t v_offset = k_offset + KV_HALF_ELEMS;
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 3), it_channel_0,
                                   {0, 0, 0, (uint32_t)k_offset}, kv_size, kv_stride, -1, 0, false, aggressive_cache);
            if (rest)
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 5), it_channel_0,
                                       {0, 0, 0, (uint32_t)(k_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                       false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 4), it_channel_1,
                                   {0, 0, 0, (uint32_t)v_offset}, kv_size, kv_stride, -1, 0, false, aggressive_cache);
            if (rest)
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd_offset + 6), it_channel_1,
                                       {0, 0, 0, (uint32_t)(v_offset + rest_offset)}, rest_size, rest_stride, -1, 0,
                                       false, aggressive_cache);
        }
        if (round > 0) {
            for (int cu = 0; cu < num_cu; cu++)
                for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
    }
    for (int cu = 0; cu < num_cu; cu++)
        for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace d1_attn
