// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "npu_utils/npu_utils.hpp"

// Qwen4 vision tower attention: 16 heads of 72, every query against keys [0, L_valid).
// RTP addresses: after a rebuild, re-read them from build/<MODEL_TYPE>/bitstream/from_iron/*.prj/input_with_addresses.mlir
static constexpr uint32_t kv_blocks_address = 64192;
static constexpr uint32_t rounds_address = 64224;
static constexpr uint32_t l_valid_address = 64256;

static constexpr int vis_heads = 16;
static constexpr int vis_dh = 72;
static constexpr int vis_row_bytes = vis_dh * 9 / 8;          // 81: one row (query or key) as bfp16
static constexpr int vis_rows_per_round = 2048;               // 4 column pairs x 512 rows
static constexpr int vis_rows_per_cu = 512;
static constexpr int vis_rows_per_memtile = 256;
static constexpr int vis_block_keys = 64;
static constexpr int vis_block_bytes = 2 * vis_block_keys * vis_row_bytes;   // K then V^T of 64 keys: 10368

// Query rows padded to a whole round, keys to a whole memtile buffer (two 64-key blocks).
inline int vis_lq_pad(int L) { return (L + vis_rows_per_round - 1) / vis_rows_per_round * vis_rows_per_round; }
inline int vis_kv_blocks(int L) { return (L + 127) / 128 * 2; }

// Buffers (arguments): 0 o [Lq_pad][16 * 72] bf16; 1 q [head][Lq_pad / 16][9][2][72 B] bfp16 (pre-scaled by 1/sqrt(72));
// 2 kv [head][kv_blocks][K 5184 B][V^T 5184 B] (layouts in host.cpp).
void gen_vision_attn_seq(npu_sequence* seq, const int L){
    const int Lq_pad = vis_lq_pad(L);
    const int kv_blocks = vis_kv_blocks(L);
    const int rounds_per_head = Lq_pad / vis_rows_per_round;
    const int rounds = vis_heads * rounds_per_head;
    const int D = vis_heads * vis_dh;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, kv_blocks_address, kv_blocks);
            seq->rtp_write(tile, rounds_address, rounds);
            seq->rtp_write(tile, l_valid_address, L);
        }
    }

    for (int t = 0; t < rounds; t++){
        const int head = t / rounds_per_head;
        const int round = t % rounds_per_head;
        const int bd_offset = (t % 2) * 8;
        for (int cu = 0; cu < 4; cu++){
            const int row_base = round * vis_rows_per_round + cu * vis_rows_per_cu;
            for (int col = 0; col < 2; col++){
                const uint32_t y_offset = (uint32_t)(row_base + col * vis_rows_per_memtile) * D + head * vis_dh;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[cu][col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, y_offset},
                    {1, 1, (uint32_t)vis_rows_per_memtile, (uint32_t)vis_dh},
                    {0, 0, (uint32_t)D, 1},
                    -1, 0, true
                );
            }
            const uint32_t q_bytes = (uint32_t)((size_t)head * Lq_pad + row_base) * vis_row_bytes;
            for (int half = 0; half < 2; half++){
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1 + half), half == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, q_bytes + (uint32_t)(half * vis_rows_per_memtile * vis_row_bytes)},
                    {1, 1, (uint32_t)(vis_rows_per_memtile * vis_row_bytes / 128), 128},
                    {0, 0, 128, 1},
                    -1, 0, false
                );
            }
        }
        // the two memtile S2MM halves take alternate blocks: channel p sends blocks p, p + 2, ...
        for (int part = 0; part < 2; part++){
            const uint32_t kv_bytes = (uint32_t)((size_t)head * kv_blocks + part) * vis_block_bytes;
            seq->npu_dma_memcpy_nd(
                1, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3 + part), part == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, kv_bytes},
                {1, (uint32_t)kv_blocks / 2, (uint32_t)(vis_block_bytes / 128), 128},
                {0, (uint32_t)(2 * vis_block_bytes), 128, 1},
                -1, 0, false
            );
        }
        if (t > 0){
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
