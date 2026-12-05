// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen4_moe_npu_sequence.hpp"

#include <algorithm>
#include <cassert>
#include <iterator>
#include "npu_sequences/GateDeltaNetPrefillRuntimeSequence.hpp"

qwen4_moe_npu_sequence::qwen4_moe_npu_sequence(const qwen4_moe_desc& model_desc, uint32_t max_l)
    : desc(&model_desc), MAX_L(max_l) {
    conv_w_size_bf16 = model_desc.get_conv_w_size() / sizeof(bf16);
    s_offset = model_desc.get_s_offset();
    kv_cache_size = model_desc.get_kv_cache_size(max_l);
}

qwen4_moe_npu_sequence::~qwen4_moe_npu_sequence() = default;

void qwen4_moe_npu_sequence::set_max_length(uint32_t max_l) {
    MAX_L = max_l;
    if (desc != nullptr) {
        kv_cache_size = desc->get_kv_cache_size(max_l);
    }
}

void qwen4_moe_npu_sequence::gen_lm_head_seq(npu_sequence* seq, int vocab_size_padded, int D, flm_dtype_t w_dtype) {
    static constexpr int y_arg_id = 0;
    static constexpr int w_arg_id = 1;
    static constexpr int x_arg_id = 2;
    static constexpr int M_PER_ROUND = 32 * 32;
    static constexpr int M = 32;
    static constexpr int M_PER_COL = M * 4;
    static constexpr int COLS = 8;
    static constexpr npu_tiles ITs[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    // Packet IDs matching FLM_Xclbin/Qwen3_5/lm_head_npu_bin/iron/q4k_mm.py
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    static constexpr int LOOKAHEAD = 3;

    assert(vocab_size_padded % M_PER_ROUND == 0);
    const int rounds = vocab_size_padded / M_PER_ROUND;
    const size_t W_PER_COL = get_quantization_byte_size(static_cast<size_t>(M_PER_COL) * D, w_dtype) / sizeof(bf16);
    const size_t W_PER_ROUND = W_PER_COL * COLS;
    const size_t W_PER_STREAM = W_PER_COL / 2;

    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        ITs[0],
        npu_bd_id(bd_0),
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, static_cast<uint32_t>(D * 2)},
        {0, 0, 0, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );

    for (int r = 0; r < rounds; ++r) {
        const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(bd_1 + bd_offset);
        const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        for (size_t col = 0; col < std::size(ITs); ++col) {
            const size_t w_col_offset = static_cast<size_t>(r) * W_PER_ROUND + col * W_PER_COL;
            const uint32_t y_offset = static_cast<uint32_t>(r * M_PER_ROUND + static_cast<int>(col) * M_PER_COL);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                y_arg_id,
                S2MM,
                ITs[col],
                bd_y,
                it_channel_0,
                {0, 0, 0, y_offset},
                {1, 1, 1, static_cast<uint32_t>(M_PER_COL)},
                {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache
            );
            // Group a: cores 0 and 1
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wa,
                it_channel_1,
                {0, 0, 0, static_cast<uint32_t>(w_col_offset)},
                {1, 1, 1, static_cast<uint32_t>(W_PER_STREAM)},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache
            );
            // Group b: cores 2 and 3 (col 0 shares MM2S channel 0 with x, so packet-switched)
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wb,
                it_channel_0,
                {0, 0, 0, static_cast<uint32_t>(w_col_offset + W_PER_STREAM)},
                {1, 1, 1, static_cast<uint32_t>(W_PER_STREAM)},
                {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );
            if (r > LOOKAHEAD - 1) {
                seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
            }
        }
    }
    for (size_t col = 0; col < std::size(ITs); ++col) {
        for (int i = 0; i < LOOKAHEAD; ++i) {
            seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
        }
    }

    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_dequant_mm_512(
    npu_sequence* seq,
    uint32_t L,
    uint32_t Din,
    uint32_t Dout,
    size_t weight_offset,
    size_t out_offset,
    int rtp_act,
    flm_dtype_t dtype
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t m = QXNX_ROW_BLOCK_SIZE;
    static constexpr uint32_t desired_m = 128;
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 64;
    static constexpr uint32_t columns = 8;

    const int K_div_k = static_cast<int>(Din / desired_k);
    assert(Din % desired_k == 0);
    assert(Dout / m / columns > 0);
    assert(Dout % (desired_n * columns) == 0);
    assert(L % (desired_m * 4) == 0);

    const int M_div_m = static_cast<int>(L / (desired_m * 4));
    const int N_div_n = static_cast<int>(Dout / desired_n / columns);

    seq->clear_cmds();

    for (int row = 2; row < 6; row += 2) {
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, static_cast<int>(col));
            seq->rtp_write(tile, CT_rtp_address_even_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_even_row, rtp_act);
        }
    }
    for (int row = 3; row < 6; row += 2) {
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, static_cast<int>(col));
            seq->rtp_write(tile, CT_rtp_address_odd_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_odd_row, rtp_act);
        }
    }

    const size_t col_w_bytes = get_quantization_byte_size(static_cast<size_t>(desired_n) * Din, dtype);
    const size_t half_w_bytes = get_quantization_byte_size(static_cast<size_t>(4) * desired_n * Din, dtype);

    for (int i = 0; i < M_div_m; ++i) {
        for (int j = 0; j < N_div_n; ++j) {
            const int round = i * N_div_n + j;
            const int bd_offset = (round % 2) * 8;
            const uint32_t y_offset = static_cast<uint32_t>(
                static_cast<size_t>(i) * desired_m * 4 * Dout +
                static_cast<size_t>(j) * desired_n * columns + out_offset
            );
            const uint32_t x_offset = static_cast<uint32_t>(static_cast<size_t>(i) * desired_m * 4 * Din);
            const size_t w_offset = get_quantization_byte_size(static_cast<size_t>(j) * desired_n * Din * columns, dtype) + weight_offset;

            const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            const npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
            const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            const npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);

            for (uint32_t col = 0; col < 4; ++col) {
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col],
                    w_bd_0,
                    it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + col * col_w_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(col_w_bytes)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col + 4],
                    w_bd_1,
                    it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + col * col_w_bytes + half_w_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(col_w_bytes)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    y_bd_0, it_channel_0,
                    {0, 0, 0, y_offset + col * desired_m * Dout},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col + 4],
                    y_bd_1, it_channel_0,
                    {0, 0, 0, y_offset + col * desired_m * Dout + 4 * desired_n},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[2 * col],
                    x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * desired_m * Din},
                    {1, static_cast<uint32_t>(K_div_k), desired_m, desired_k},
                    {0, desired_k, Din, 1},
                    -1, 0, false
                );
            }
            if (round > 0) {
                for (int r = 0; r < 4; ++r) {
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_dequant_mm_256(
    npu_sequence* seq,
    uint32_t L,
    uint32_t Din,
    uint32_t Dout,
    size_t weight_offset,
    int rtp_act,
    flm_dtype_t dtype
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t m = QXNX_ROW_BLOCK_SIZE;
    static constexpr uint32_t desired_m = 64;
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 128;
    static constexpr uint32_t columns = 8;

    const int K_div_k = static_cast<int>(Din / desired_k);
    assert(Din % desired_k == 0);
    assert(Dout / m / columns > 0);
    assert(Dout % (desired_n * columns) == 0);
    assert(L % (desired_m * 4) == 0);

    const int M_div_m = static_cast<int>(L / (desired_m * 4));
    const int N_div_n = static_cast<int>(Dout / desired_n / columns);

    seq->clear_cmds();

    for (int row = 2; row < 6; row += 2) {
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, static_cast<int>(col));
            seq->rtp_write(tile, CT_rtp_address_even_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_even_row, rtp_act);
        }
    }
    for (int row = 3; row < 6; row += 2) {
        for (uint32_t col = 0; col < columns; ++col) {
            npu_tiles tile = get_tile(row, static_cast<int>(col));
            seq->rtp_write(tile, CT_rtp_address_odd_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_odd_row, rtp_act);
        }
    }

    const size_t col_w_bytes = get_quantization_byte_size(static_cast<size_t>(desired_n) * Din, dtype);
    const size_t half_w_bytes = get_quantization_byte_size(static_cast<size_t>(4) * desired_n * Din, dtype);

    for (int i = 0; i < M_div_m; ++i) {
        for (int j = 0; j < N_div_n; ++j) {
            const int round = i * N_div_n + j;
            const int bd_offset = (round % 2) * 8;
            const uint32_t y_offset = static_cast<uint32_t>(
                static_cast<size_t>(i) * desired_m * 4 * Dout +
                static_cast<size_t>(j) * desired_n * columns
            );
            const uint32_t x_offset = static_cast<uint32_t>(static_cast<size_t>(i) * desired_m * 4 * Din);
            const size_t w_offset = get_quantization_byte_size(static_cast<size_t>(j) * desired_n * Din * columns, dtype) + weight_offset;

            const npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            const npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            const npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
            const npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            const npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);

            for (uint32_t col = 0; col < 4; ++col) {
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col],
                    w_bd_0,
                    it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + col * col_w_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(col_w_bytes)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col + 4],
                    w_bd_1,
                    it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(w_offset + col * col_w_bytes + half_w_bytes)},
                    {1, 1, 1, static_cast<uint32_t>(col_w_bytes)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    y_bd_0, it_channel_0,
                    {0, 0, 0, y_offset + col * desired_m * Dout},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col + 4],
                    y_bd_1, it_channel_0,
                    {0, 0, 0, y_offset + col * desired_m * Dout + 4 * desired_n},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[col * 2],
                    x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * desired_m * Din},
                    {1, static_cast<uint32_t>(K_div_k), desired_m, desired_k},
                    {0, desired_k, Din, 1},
                    -1, 0, false
                );
            }
            if (round > 0) {
                for (int r = 0; r < 4; ++r) {
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_attn_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L) {
    static constexpr int lc = 16;
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    assert(desc != nullptr);
    assert(L % (lc * 8) == 0);

    const int using_window_size = static_cast<int>(MAX_L);
    const int Q_chunks = static_cast<int>(L / (lc * 8));
    seq->clear_cmds();

    for (int row = 2; row < 6; ++row) {
        for (int col = 0; col < 8; ++col) {
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_begin_mha_address, L_begin);
            seq->rtp_write(tile, l_end_mha_address, Q_chunks);
            seq->rtp_write(tile, window_size_address, using_window_size);
        }
    }

    const int data_per_round = lc * 8;
    const int down_rounds = Q_chunks;
    const int Heads = static_cast<int>(desc->num_heads);
    const int DH = static_cast<int>(desc->DH);
    const int Num_of_d_in_KV_cache = static_cast<int>(desc->num_kv_heads);
    const int num_cu = 4;

    for (int head = 0; head < Heads / num_cu; ++head) {
        for (int round = 0; round < down_rounds; ++round) {
            const int Lq_current = static_cast<int>(L_begin) + round * data_per_round;
            const int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            const int kv_end = (Lq_current + 2 * data_per_round - 1) / data_per_round * data_per_round;
            const int kv_length = kv_end - kv_begin;
            const int bd_offset = (round % 2) * 8;

            for (int cu = 0; cu < num_cu; ++cu) {
                const int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; ++col) {
                    const size_t y_offset = static_cast<size_t>(head_offset) * DH +
                                            static_cast<size_t>(round * data_per_round + col * lc * 4) * DH * Heads;
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[cu][col],
                        static_cast<npu_bd_id>(bd_offset + 0), it_channel_0,
                        {0, 0, 0, static_cast<uint32_t>(y_offset)},
                        {1, 1, static_cast<uint32_t>(4 * lc), static_cast<uint32_t>(DH)},
                        {0, 0, static_cast<uint32_t>(DH * Heads), 1},
                        -1, 0, true
                    );
                }
                const size_t q_offset = static_cast<size_t>(head_offset) * DH +
                                        static_cast<size_t>(round * data_per_round) * DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    static_cast<npu_bd_id>(bd_offset + 1), it_channel_0,
                    {0, 0, 0, static_cast<uint32_t>(q_offset)},
                    {1, 1, static_cast<uint32_t>(lc * 4), static_cast<uint32_t>(DH)},
                    {0, 0, static_cast<uint32_t>(DH * Heads), 1},
                    -1, 0, false
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    static_cast<npu_bd_id>(bd_offset + 2), it_channel_1,
                    {0, 0, 0, static_cast<uint32_t>(q_offset + static_cast<size_t>(lc * 4) * DH * Heads)},
                    {1, 1, static_cast<uint32_t>(lc * 4), static_cast<uint32_t>(DH)},
                    {0, 0, static_cast<uint32_t>(DH * Heads), 1},
                    -1, 0, false
                );
            }

            const int kv_head_offset = head / 2;
            const int kv_chunk_offset = kv_head_offset / Num_of_d_in_KV_cache;
            const int kv_head_offset_in_chunk = kv_head_offset % Num_of_d_in_KV_cache;

            const size_t k_offset = static_cast<size_t>(kv_chunk_offset) * MAX_L * DH * Num_of_d_in_KV_cache +
                                    static_cast<size_t>(kv_head_offset_in_chunk) * DH +
                                    static_cast<size_t>(kv_begin) * DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                static_cast<npu_bd_id>(bd_offset + 3), it_channel_0,
                {0, 0, 0, static_cast<uint32_t>(k_offset)},
                {1, static_cast<uint32_t>(kv_length / 128), 128u, static_cast<uint32_t>(DH)},
                {0, static_cast<uint32_t>(128 * DH * Num_of_d_in_KV_cache), static_cast<uint32_t>(DH * Num_of_d_in_KV_cache), 1},
                -1, 0, false
            );

            const size_t v_offset = k_offset + kv_cache_size / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                static_cast<npu_bd_id>(bd_offset + 4), it_channel_1,
                {0, 0, 0, static_cast<uint32_t>(v_offset)},
                {1, static_cast<uint32_t>(kv_length / 128), 128u, static_cast<uint32_t>(DH)},
                {0, static_cast<uint32_t>(128 * DH * Num_of_d_in_KV_cache), static_cast<uint32_t>(DH * Num_of_d_in_KV_cache), 1},
                -1, 0, false
            );

            if (round > 0) {
                for (int cu = 0; cu < num_cu; ++cu) {
                    for (int col = 0; col < 2; ++col) {
                        seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                    }
                }
            }
        }
        for (int cu = 0; cu < num_cu; ++cu) {
            for (int col = 0; col < 2; ++col) {
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
            }
        }
    }
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_conv1d_seq(
    npu_sequence* seq,
    uint32_t L_padded,
    uint32_t D_conv,
    uint32_t L_out,
    uint32_t weight_offset
) {
    auto round_up_to_multiple = [](uint32_t x, uint32_t multiple) -> uint32_t {
        if (multiple == 0) return x;
        return ((x + multiple - 1) / multiple) * multiple;
    };

    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr uint32_t l_address = 49664;
    static constexpr uint32_t window_size = 4;
    static constexpr uint32_t d_per_column = 1024;
    static constexpr uint32_t num_compute_row = 4;
    static constexpr uint32_t num_compute_col = 8;
    static constexpr uint32_t conv1d_arg_idx = 2;
    static constexpr uint32_t conv1d_in_out_arg_idx = 1;
    static constexpr uint32_t X_transaction_block_size = 256;
    static constexpr uint32_t Y_transaction_block_size = 1024;
    static constexpr uint32_t w_bd_id = 2;
    static constexpr uint32_t x_input_bd_id = 3;

    assert(D_conv % d_per_column == 0);
    const uint32_t D_div_d_per_column = D_conv / d_per_column;
    const uint32_t num_input_L_blocks = L_padded / X_transaction_block_size;
    const uint32_t input_L_remainder = L_padded % X_transaction_block_size;
    const uint32_t num_round = round_up_to_multiple(D_div_d_per_column, num_compute_col) / num_compute_col;
    assert(num_round >= 1);

    seq->clear_cmds();

    for (uint32_t whole_array_round = 0; whole_array_round < num_round; ++whole_array_round) {
        const uint32_t num_valid_col_this_round = std::min(num_compute_col, D_div_d_per_column - whole_array_round * num_compute_col);

        for (uint32_t row = 2; row < 2 + num_compute_row; ++row) {
            for (uint32_t col_idx = 0; col_idx < num_valid_col_this_round; ++col_idx) {
                npu_tiles tile = get_tile(static_cast<int>(row), static_cast<int>(col_idx));
                seq->rtp_write(tile, l_address, L_out);
            }
        }

        for (uint32_t col_idx = 0; col_idx < num_valid_col_this_round; ++col_idx) {
            const size_t w_offset = static_cast<size_t>(whole_array_round * num_compute_col + col_idx) * d_per_column + weight_offset;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), conv1d_arg_idx,
                MM2S, IT[col_idx],
                static_cast<npu_bd_id>(w_bd_id), it_channel_1,
                {0, 0, 0, static_cast<uint32_t>(w_offset)},
                {1, 1, window_size, d_per_column},
                {0, 0, D_conv, 1},
                -1, 0, false
            );
        }

        for (uint32_t col_idx = 0; col_idx < num_valid_col_this_round; ++col_idx) {
            const uint32_t x_offset = (whole_array_round * num_compute_col + col_idx) * d_per_column;
            if (num_input_L_blocks > 0) {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), conv1d_in_out_arg_idx,
                    MM2S, IT[col_idx],
                    static_cast<npu_bd_id>(x_input_bd_id), it_channel_0,
                    {0, 0, 0, x_offset},
                    {1, num_input_L_blocks, X_transaction_block_size, d_per_column},
                    {0, X_transaction_block_size * D_conv, D_conv, 1},
                    -1, 0, false
                );
                if (input_L_remainder > 0) {
                    const uint32_t x_rem_offset = x_offset + (X_transaction_block_size * D_conv) * num_input_L_blocks;
                    seq->npu_dma_memcpy_nd(
                        sizeof(bf16), conv1d_in_out_arg_idx,
                        MM2S, IT[col_idx],
                        static_cast<npu_bd_id>(x_input_bd_id + 8), it_channel_0,
                        {0, 0, 0, x_rem_offset},
                        {1, 1, input_L_remainder, d_per_column},
                        {0, 0, D_conv, 1},
                        -1, 0, false
                    );
                }
            } else {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), conv1d_in_out_arg_idx,
                    MM2S, IT[col_idx],
                    static_cast<npu_bd_id>(x_input_bd_id), it_channel_0,
                    {0, 0, 0, x_offset},
                    {1, 1, L_padded, d_per_column},
                    {0, 0, D_conv, 1},
                    -1, 0, false
                );
            }
        }

        const uint32_t receive_round = round_up_to_multiple(L_out, Y_transaction_block_size) / Y_transaction_block_size;
        for (uint32_t receive_r = 0; receive_r < receive_round; ++receive_r) {
            const int bd_offset = static_cast<int>((receive_r % 2) * 8);
            const uint32_t rows_this_round = (receive_r + 1 == receive_round && L_out % Y_transaction_block_size != 0)
                                                 ? (L_out % Y_transaction_block_size)
                                                 : Y_transaction_block_size;
            for (uint32_t col_idx = 0; col_idx < num_valid_col_this_round; ++col_idx) {
                const size_t o_offset = static_cast<size_t>(col_idx + whole_array_round * num_compute_col) * d_per_column +
                                        static_cast<size_t>(receive_r) * Y_transaction_block_size * D_conv;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col_idx],
                    static_cast<npu_bd_id>(bd_offset + 0), it_channel_0,
                    {0, 0, 0, static_cast<uint32_t>(o_offset)},
                    {1, 1, rows_this_round, d_per_column},
                    {0, 0, D_conv, 1},
                    -1, 0, true
                );
            }
            if (receive_r > 0) {
                for (uint32_t col = 0; col < num_valid_col_this_round; ++col) {
                    seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
                }
            }
        }
        for (uint32_t col = 0; col < num_valid_col_this_round; ++col) {
            seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_deltanet_prefill_seq(npu_sequence* seq, uint32_t L, uint32_t L_padded) {
    assert(desc != nullptr);
    const uint32_t L_ssm_padded = ((L + 127u) / 128u) * 128u;
    generate_gate_delta_net_prefill_sequence(
        *seq,
        8, 4,
        desc->linear_num_v_heads / desc->linear_num_qk_heads,
        desc->linear_num_v_heads,
        128,
        L, L_ssm_padded,
        desc->Linear_DQ / desc->linear_num_qk_heads,
        desc->Linear_DK / desc->linear_num_qk_heads,
        desc->Linear_DV / desc->linear_num_v_heads,
        0,
        static_cast<uint32_t>(((desc->conv_kernel_size - 1) * desc->Linear_DQKV) / 2),
        L_padded * desc->linear_num_v_heads
    );
}

// ============================================================================
// Native Qwen4 Decode (layer.xclbin Option B: Two-Phase Host-Passthrough)
// ============================================================================

void qwen4_moe_npu_sequence::gen_set_context(npu_sequence* seq, uint32_t L) {
    seq->clear_cmds();
    for (int i = 0; i < 2; ++i) {
        seq->rtp_write(attn_qk_tiles[i], l_qk_address, L);
        seq->rtp_write(attn_kv_tiles[i], l_kv_address, L);
    }
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_decode_linear_phase1(npu_sequence* seq) {
    assert(desc != nullptr && desc->npu_layout_ready);
    const auto& wd = static_cast<const qwen4_moe_linear_layer&>(*desc->weight_desc[desc->lin_idx]);

    seq->clear_cmds();
    _send_hidden_states(seq);
    _send_linear_conv_weights(seq);

    // Receive raw ssm_out from rms_core.Y_out (Option B passthrough, no residual add)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, desc->D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    _move_linear_kv_cache(seq);
    _move_alpha_beta_weights(seq, desc->linear_num_v_heads_padded * 2, desc->D, static_cast<uint32_t>(wd.ssm_alpha.offset));
    _move_weights(seq, desc->Linear_DQKV, desc->D, wd.linear_attn_qkv);
    _receive_linear_kv_cache(seq);
    _move_s(seq);
    _move_weights(seq, desc->Linear_DV, desc->D, wd.attn_gate);
    _move_weights(seq, desc->D, desc->Linear_DV, wd.ssm_out, w_rope_rms_arg_idx);

    // Wait for both ssm_out and recurrent state S writeback before returning to host HC inject
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->npu_dma_wait(IT4, S2MM, it_channel_0);
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_decode_attn_phase1(npu_sequence* seq, uint32_t L) {
    assert(desc != nullptr && desc->npu_layout_ready);
    const auto& wd = static_cast<const qwen4_moe_attn_layer&>(*desc->weight_desc[desc->attn_idx]);

    seq->clear_cmds();
    _send_hidden_states(seq);
    _send_rope_rms_weights(seq);

    // Receive raw attn_out from rms_core.Y_out (Option B passthrough, no residual add)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, desc->D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    _receive_kv_cache(seq, L);
    _move_weights(seq, desc->DK + desc->DV, desc->D, wd.attn_k);
    _move_weights(seq, desc->DQ, desc->D, wd.attn_q);
    _move_kv_cache(seq, L);
    _move_weights(seq, desc->DQ, desc->D, wd.attn_gate);
    _move_weights(seq, desc->D, desc->DQ, wd.attn_output);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::gen_decode_moe_phase2(npu_sequence* seq) {
    assert(desc != nullptr && desc->npu_layout_ready);
    const auto& wd = *desc->weight_desc[desc->lin_idx];
    constexpr size_t CT_lock_address_base = 0x000001F000;
    constexpr int router_shimtile_configure_ready_lock = 10;

    seq->clear_cmds();
    _send_hidden_states(seq);
    _send_rms_weights(seq);

    // Receive raw combined mlp_out from rms_core.Y_out (Option B passthrough, no residual add)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, desc->D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    for (int i = 0; i < 4; ++i) {
        _setup_expert_up_gate_q4k(seq, i, static_cast<int>(desc->intermediate_size), static_cast<int>(desc->D), 4, 5, wd.ffn_up_exps.offset);
        _setup_expert_down_gate_q4k(seq, i, static_cast<int>(desc->intermediate_size), static_cast<int>(desc->D), 6, 7, wd.ffn_up_exps.offset);
    }
    for (int i = 0; i < 4; ++i) {
        _setup_expert_up_gate_q4k(seq, i, static_cast<int>(desc->intermediate_size), static_cast<int>(desc->D), 12, 13, wd.ffn_up_exps.offset);
        _setup_expert_down_gate_q4k(seq, i, static_cast<int>(desc->intermediate_size), static_cast<int>(desc->D), 14, 15, wd.ffn_up_exps.offset);
    }

    auto router_CT = get_tile(4, 5);
    seq->npu_maskwrite(router_CT, 0x32038, 0x1, 0x1);
    seq->rtp_write(router_CT, CT_lock_address_base + 16 * router_shimtile_configure_ready_lock, 1);

    _send_router_w(seq, static_cast<size_t>(desc->num_experts), desc->D, wd.ffn_gate_inp.offset);
    _move_weights(seq, 2 * desc->shared_intermediate_size, desc->D, wd.ffn_up_shexp);
    _move_weights(seq, desc->D, desc->shared_intermediate_size, wd.ffn_down_shexp);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

void qwen4_moe_npu_sequence::_send_hidden_states(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, desc->D},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

void qwen4_moe_npu_sequence::_send_rms_weights(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, desc->D * 3},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

void qwen4_moe_npu_sequence::_send_rope_rms_weights(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_2,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, desc->RoPE_DIM + desc->DH * 2},
        {0, 0, 0, 1},
        1, 0, true, no_cache
    );
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);
}

void qwen4_moe_npu_sequence::_receive_kv_cache(npu_sequence* seq, uint32_t L) {
    const uint32_t data_per_chunk = desc->num_kv_heads * desc->DH;
    const uint32_t v_offset = static_cast<uint32_t>(kv_cache_size / 2);
    const uint32_t L_offset = (L - 1) * data_per_chunk;

    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        attn_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, L_offset},
        {1, 1, 1, data_per_chunk},
        {0, 0, 0, 1},
        -1, 0, true
    );
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        attn_tile,
        bd_1,
        it_channel_0,
        {0, 0, 0, L_offset + v_offset},
        {1, 1, 1, data_per_chunk},
        {0, 0, 0, 1},
        -1, 0, true
    );
}

void qwen4_moe_npu_sequence::_move_kv_cache(npu_sequence* seq, size_t L) {
    const size_t L_padded = ((L + L_CHUNK - 1) / L_CHUNK) * L_CHUNK;
    const uint32_t data2move = static_cast<uint32_t>(L_padded * desc->DH * desc->num_kv_heads);
    const uint32_t v_offset = static_cast<uint32_t>(kv_cache_size / 2);

    seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        attn_tile,
        bd_1,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, data2move},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );

    seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        attn_tile,
        bd_2,
        it_channel_1,
        {0, 0, 0, v_offset},
        {1, 1, 1, data2move},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
}

void qwen4_moe_npu_sequence::_move_weights(npu_sequence* seq, uint32_t Dout, uint32_t Din, const weight_desc_t& weight, int arg_id) {
    const size_t w_offset = weight.offset;
    const flm_dtype_t dtype = weight.dtype;
    constexpr uint32_t m = 32;
    constexpr uint32_t k = 256;
    constexpr uint32_t columns = 4;
    const uint32_t a_block_size = static_cast<uint32_t>(get_quantization_byte_size(m * k, dtype) / sizeof(bf16));
    const uint32_t blocks_per_row = Din / k;
    constexpr uint32_t cores = columns * 4;
    assert(Dout / m / cores > 0);
    assert(Dout % (m * cores) == 0);

    for (size_t round = 0; round < Dout / m / cores; ++round) {
        const uint32_t bd_offset = static_cast<uint32_t>((round % 2) * 8);
        for (uint32_t col = 0; col < columns; ++col) {
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                arg_id,
                MM2S,
                mvm_tiles[col],
                static_cast<npu_bd_id>(bd_1 + bd_offset),
                it_channel_0,
                {0, 0, 0, static_cast<uint32_t>((round * cores + col * 4) * a_block_size * blocks_per_row + w_offset / sizeof(bf16))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                arg_id,
                MM2S,
                mvm_tiles[col],
                static_cast<npu_bd_id>(bd_2 + bd_offset),
                it_channel_1,
                {0, 0, 0, static_cast<uint32_t>((round * cores + col * 4 + 2) * a_block_size * blocks_per_row + w_offset / sizeof(bf16))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
        }
        if (round > 0) {
            for (uint32_t col = 0; col < columns; ++col) {
                seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
                seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
            }
        }
    }
    for (uint32_t col = 0; col < columns; ++col) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

void qwen4_moe_npu_sequence::_send_linear_conv_weights(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, static_cast<uint32_t>(conv_w_size_bf16 + desc->linear_v_head_dim + desc->linear_num_v_heads_padded * 2 * 2)},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(IT5, MM2S, it_channel_1);
}

void qwen4_moe_npu_sequence::_move_linear_kv_cache(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, static_cast<uint32_t>((desc->conv_kernel_size - 1) * desc->Linear_DQKV)},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(IT5, MM2S, it_channel_1);
}

void qwen4_moe_npu_sequence::_receive_linear_kv_cache(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, static_cast<uint32_t>((desc->conv_kernel_size - 1) * desc->Linear_DQKV)},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(IT5, S2MM, it_channel_1);
}

void qwen4_moe_npu_sequence::_move_s(npu_sequence* seq) {
    const uint32_t s_bf16_count = desc->linear_num_v_heads * desc->linear_v_head_dim * desc->linear_qk_head_dim * 2;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        IT4,
        bd_2,
        it_channel_0,
        {0, 0, 0, static_cast<uint32_t>(s_offset)},
        {1, 1, 1, s_bf16_count},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
    // issue_token=true so Phase 1 can strictly wait for S writeback completion on IT4.S2MM[0]
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        IT4,
        bd_3,
        it_channel_0,
        {0, 0, 0, static_cast<uint32_t>(s_offset)},
        {1, 1, 1, s_bf16_count},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
}

void qwen4_moe_npu_sequence::_move_alpha_beta_weights(npu_sequence* seq, uint32_t Dout, uint32_t Din, uint32_t w_offset) {
    constexpr uint32_t router_weight_row_block = 32;
    constexpr uint32_t router_weight_col_block = 256;
    assert(Dout % 2 == 0);
    const uint32_t alpha_beta_Dout = Dout / 2;

    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        IT5,
        npu_bd_id(bd_13),
        it_channel_0,
        {0, 0, 0, w_offset / static_cast<uint32_t>(sizeof(bf16))},
        {alpha_beta_Dout / router_weight_row_block, Din / router_weight_col_block, router_weight_col_block, router_weight_row_block},
        {router_weight_row_block, alpha_beta_Dout * router_weight_col_block, alpha_beta_Dout, 1},
        3, 0, false, aggressive_cache
    );
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        IT5,
        npu_bd_id(bd_14),
        it_channel_0,
        {0, 0, 0, w_offset / static_cast<uint32_t>(sizeof(bf16)) + alpha_beta_Dout * Din},
        {alpha_beta_Dout / router_weight_row_block, Din / router_weight_col_block, router_weight_col_block, router_weight_row_block},
        {router_weight_row_block, alpha_beta_Dout * router_weight_col_block, alpha_beta_Dout, 1},
        3, 0, false, aggressive_cache
    );
}

void qwen4_moe_npu_sequence::_send_router_w(npu_sequence* seq, size_t num_experts, size_t D, size_t w_offset_bytes) {
    constexpr uint32_t router_weight_row_block = 32;
    constexpr uint32_t router_weight_col_block = 256;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rms_arg_idx,
        MM2S,
        IT5,
        npu_bd_id(bd_12),
        it_channel_0,
        {0, 0, 0, static_cast<uint32_t>(w_offset_bytes / sizeof(bf16))},
        {static_cast<uint32_t>(num_experts / router_weight_row_block), static_cast<uint32_t>(D / router_weight_col_block), router_weight_col_block, router_weight_row_block},
        {router_weight_row_block, static_cast<uint32_t>(num_experts * router_weight_col_block), static_cast<uint32_t>(num_experts), 1},
        10, 0, false, aggressive_cache
    );
}

void qwen4_moe_npu_sequence::_setup_expert_up_gate_q4k(
    npu_sequence* seq,
    int col,
    int intermediate,
    int D,
    int bd_ch0,
    int bd_ch1,
    size_t w_offset_bytes
) {
    constexpr uint32_t m = 32;
    constexpr uint32_t k = 256;
    constexpr uint32_t num_core_per_column = 4;
    constexpr uint32_t a_block_size = (m * k) * 37 / 64;
    constexpr uint32_t SHIM_6_CONTROL_RES_PKT = 30;

    const uint32_t D_blocks = static_cast<uint32_t>(D) / k;
    const uint32_t gate_up_col_number = static_cast<uint32_t>(intermediate) / (num_core_per_column * m);
    const uint32_t cur_offset = static_cast<uint32_t>(w_offset_bytes);

    seq->npu_dma_memcpy_nd(
        sizeof(uint8_t),
        w_proj_arg_idx,
        MM2S,
        mvm_tiles[col],
        static_cast<npu_bd_id>(bd_ch0),
        it_channel_0,
        {0, 0, 0, cur_offset},
        {gate_up_col_number * 2, D_blocks, (2 * a_block_size) / 256, 256},
        {4 * a_block_size * D_blocks, 4 * a_block_size, 256, 1},
        -1, 0, false, aggressive_cache, SHIM_6_CONTROL_RES_PKT, false
    );
    seq->npu_dma_memcpy_nd(
        sizeof(uint8_t),
        w_proj_arg_idx,
        MM2S,
        mvm_tiles[col],
        static_cast<npu_bd_id>(bd_ch1),
        it_channel_1,
        {0, 0, 0, cur_offset},
        {gate_up_col_number * 2, D_blocks, (2 * a_block_size) / 256, 256},
        {4 * a_block_size * D_blocks, 4 * a_block_size, 256, 1},
        -1, 0, false, aggressive_cache, SHIM_6_CONTROL_RES_PKT, false
    );
}

void qwen4_moe_npu_sequence::_setup_expert_down_gate_q4k(
    npu_sequence* seq,
    int col,
    int intermediate,
    int D,
    int bd_ch0,
    int bd_ch1,
    size_t w_offset_bytes
) {
    constexpr uint32_t m = 32;
    constexpr uint32_t k = 256;
    constexpr uint32_t num_core_per_column = 4;
    constexpr uint32_t a_block_size = (m * k) * 37 / 64;
    constexpr uint32_t SHIM_6_CONTROL_RES_PKT = 30;

    const uint32_t int_blocks = static_cast<uint32_t>(intermediate) / k;
    const uint32_t down_col_number = static_cast<uint32_t>(D) / (num_core_per_column * m);
    const uint32_t cur_offset = static_cast<uint32_t>(w_offset_bytes);

    seq->npu_dma_memcpy_nd(
        sizeof(uint8_t),
        w_proj_arg_idx,
        MM2S,
        mvm_tiles[col],
        static_cast<npu_bd_id>(bd_ch0),
        it_channel_0,
        {0, 0, 0, cur_offset},
        {down_col_number, int_blocks, (2 * a_block_size) / 256, 256},
        {4 * a_block_size * int_blocks, 4 * a_block_size, 256, 1},
        -1, 0, false, aggressive_cache, SHIM_6_CONTROL_RES_PKT, false
    );
    seq->npu_dma_memcpy_nd(
        sizeof(uint8_t),
        w_proj_arg_idx,
        MM2S,
        mvm_tiles[col],
        static_cast<npu_bd_id>(bd_ch1),
        it_channel_1,
        {0, 0, 0, cur_offset},
        {down_col_number, int_blocks, (2 * a_block_size) / 256, 256},
        {4 * a_block_size * int_blocks, 4 * a_block_size, 256, 1},
        -1, 0, false, aggressive_cache, SHIM_6_CONTROL_RES_PKT, false
    );
}
