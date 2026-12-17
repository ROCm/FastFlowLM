// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "npu_utils/npu_utils.hpp"

// The run sequence of attn.xclbin (from MiniCPM_V_Q80/gated_attention_prefill_chunked). One pass per kv head: its 4 q
// heads go to the 4 column pairs, its K / V blocks are broadcast to all 32 cores. The engine copy must match this one.
// RTP addresses (same on all 32 cores): after a rebuild, re-read them from
// build/<MODEL_TYPE>/bitstream/from_iron/*.prj/input_with_addresses.mlir
static uint32_t l_begin_mha_address = 8960;
static uint32_t l_end_mha_address = 43392;
static uint32_t window_size_address = 54912;

// q, K and V^T are bfp16 tiles (DH * 9 / 8 bytes per row): q [head][L_wanted / 16][...] from offset 0 of its buffer,
// K [kv head][MAX_L / 16][...], then V^T [kv head][MAX_L / 128][...] (host/pack.hpp). Output: bf16 [L_wanted][Heads * DH].
void gen_mha_engine_seq(
    npu_sequence* seq,
    const uint32_t L_begin,
    const uint32_t L_wanted,
    const int MAX_L,
    const int Heads,
    const int KV_heads,
    const int DH,
    const bool decode_kv = false
){
    const uint32_t row_bytes = DH * 9 / 8;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};

    // a round: 8 cores per q head x 32 query rows
    const int data_per_round = 32 * 8;
    const int rows_per_memtile = data_per_round / 2;
    assert((L_wanted) % data_per_round == 0);
    int using_window_size = MAX_L;
    const int Q_chunks = L_wanted / data_per_round;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_begin_mha_address, L_begin);
            seq->rtp_write(tile, l_end_mha_address, Q_chunks);
            seq->rtp_write(tile, window_size_address, using_window_size);
        }
    }

    int num_cu = 4;
    // a shim channel holds at most 4 queued tasks; npu_utils takes at most 63 BD repeats
    constexpr uint32_t shim_queue_depth = 4;
    constexpr uint32_t v_bd_blocks = 63;
    auto wait_round_y = [&](){
        for (int cu = 0; cu < num_cu; cu++){
            for (int col = 0; col < 2; col++){
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
    };
    for (int head = 0; head < Heads / num_cu; head++){
        uint32_t prev_v_tasks = 0;
        for (int round = 0; round < Q_chunks; round++){
            int Lq_current = L_begin + round * data_per_round;
            int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            int kv_end = (Lq_current + data_per_round + 128 - 1) / 128 * 128;
            int kv_length = kv_end - kv_begin;

            // V tasks of this round on IT[1][1] MM2S channel 1: none of them is waited for, so when this round's
            // and the previous round's would not fit the queue together, the previous round must end first
            const uint32_t n_blocks = kv_length / 128;
            const uint32_t v_tasks = decode_kv ? (n_blocks + v_bd_blocks - 1) / v_bd_blocks : 1;
            assert(v_tasks <= shim_queue_depth);
            const bool drain_first = round > 0 && prev_v_tasks + v_tasks > shim_queue_depth;
            if (drain_first) wait_round_y();
            prev_v_tasks = v_tasks;

            int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++){
                int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++){
                    size_t y_offset = head_offset * DH + (round * data_per_round + col * rows_per_memtile) * DH * Heads;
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
                const uint32_t q_bytes = (head_offset * L_wanted + round * data_per_round) * row_bytes;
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

            if (decode_kv) {
                // K / V straight from the decode cache's bfp16 copy (FLM_DLL/detail/bonsai_npu): per column of 4 kv
                // heads [16-key chunk][head][2304 B], K columns then V columns. K: one 2304 B tile pair per chunk,
                // walked as [128-key block][8 chunks] so no BD size reaches 1024 (10-bit field) at 16K keys.
                // V^T: per 128-key block, for each dh chunk c the 288 B piece c of each of the 8 key chunks; one BD
                // (bd_offset + 4 + piece) per v_bd_blocks blocks.
                const uint32_t heads_per_col = KV_heads / 2;
                const uint32_t chunk_stride = heads_per_col * 2304;
                const uint32_t col_bytes = (uint32_t)(MAX_L / 16) * chunk_stride;
                const uint32_t head_bytes = (head / heads_per_col) * col_bytes + (head % heads_per_col) * 2304 + (kv_begin / 16) * chunk_stride;
                assert(n_blocks <= 128);
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[1][1],
                    (npu_bd_id)(bd_offset + 3), it_channel_0,
                    {0, 0, 0, head_bytes},
                    {1, n_blocks, 8, 2304},
                    {0, 8 * chunk_stride, chunk_stride, 1},
                    -1, 0, false
                );
                for (uint32_t b0 = 0, piece = 0; b0 < n_blocks; b0 += v_bd_blocks, piece++) {
                    const uint32_t nb = std::min<uint32_t>(v_bd_blocks, n_blocks - b0);
                    seq->npu_dma_memcpy_nd(
                        1, 2,
                        MM2S, IT[1][1],
                        (npu_bd_id)(bd_offset + 4 + piece), it_channel_1,
                        {0, 0, 0, 2 * col_bytes + head_bytes + b0 * 8 * chunk_stride},
                        {nb, 8, 8, 288},
                        {8 * chunk_stride, 288, chunk_stride, 1},
                        -1, 0, false
                    );
                }
            }
            for (int part = 0; part < 2 && !decode_kv; part++) {
                const uint32_t kv_bytes = ((part * KV_heads + head) * MAX_L + kv_begin) * row_bytes;
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[1][1],
                    (npu_bd_id)(bd_offset + 3 + part), part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, kv_bytes},
                    {1, (uint32_t)kv_length / 128, 128 * row_bytes / 512, 512},
                    {0, 128 * row_bytes, 512, 1},
                    -1, 0, false
                );
            }
            if (round > 0 && !drain_first) wait_round_y();
        }
        wait_round_y();
    }
    seq->cmds2seq();
}
