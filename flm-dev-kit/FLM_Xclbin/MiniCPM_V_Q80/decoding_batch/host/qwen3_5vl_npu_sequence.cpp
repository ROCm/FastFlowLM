// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include "qwen3_5vl_npu_sequence.hpp"

qwen3_5vl_npu_sequence::qwen3_5vl_npu_sequence(qwen3_5vl_desc& desc, LM_Config config, uint32_t MAX_L)
    : desc(&desc){
    conv_w_size_bf16 = desc.get_conv_w_size() / sizeof(bf16);

    s_offset = desc.get_s_offset();
    this->kv_cache_size = (uint32_t)desc.get_kv_cache_size(MAX_L);
    this->MAX_L = MAX_L;

    const uint32_t intermediate_size = desc.intermediate_size;
}

void qwen3_5vl_npu_sequence::set_max_length(const uint32_t MAX_L){
    this->MAX_L = MAX_L;
    this->kv_cache_size = MAX_L * (desc->DK + desc->DV);
}

void qwen3_5vl_npu_sequence::_set_modes(npu_sequence* seq, int proj_mode, int rms_mode){
    if (!write_proj_mode){
        return;
    }
    for (npu_tiles tile : proj_tiles){
        seq->rtp_write(tile, proj_mode_addr, proj_mode);
        seq->rtp_write(tile, proj_mode_addr + 4, run_rows);
        seq->rtp_write(tile, ct_lock_base + 16 * proj_rtp_lock_id, 1);
    }
    seq->rtp_write(rms_tile, rms_mode_addr, rms_mode);
    seq->rtp_write(rms_tile, rms_mode_addr + 4, run_rows);
    seq->rtp_write(rms_tile, rms_mode_addr + 8, run_raw);
    seq->rtp_write(rms_tile, ct_lock_base + 16 * proj_rtp_lock_id, 1);
    if (stateless && proj_mode != proj_mode_lm_head){   // the lm_head run does not use the gate core: it stays parked on its RTP lock
        seq->rtp_write(gate_tile, gate_mode_addr, proj_mode == proj_mode_attn ? gate_mode_attn : gate_mode_linear);
        seq->rtp_write(gate_tile, ct_lock_base + 16 * proj_rtp_lock_id, 1);
    }
}

void qwen3_5vl_npu_sequence::gen_layer_seq(npu_sequence* seq, const uint32_t L, bool is_attn_layer, bool is_first){
    if (is_attn_layer) {
        _gen_sequence(seq, L);
    }
    else {
        _gen_linear_sequence(seq, is_first);
    }
}

void qwen3_5vl_npu_sequence::gen_seq_conv1d(
    npu_sequence* seq,
    const uint32_t L_PADDED, // assume padded, L_OUT + (window_size-1)
    const uint32_t D,
    const uint32_t L_OUT,
    const uint32_t weight_offset
){

    auto round_up_to_multiple = [](int x, int multiple) -> int {
        if (multiple == 0) {
            return x; // Cannot divide by zero
        }
        // This uses integer division to achieve the rounding
        return ((x + multiple - 1) / multiple) * multiple;
    };

    npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    seq->clear_cmds();

    // Note: this is bind to be specific per xclbin

    const int l_address = 49664;
    uint32_t window_size = 4;
    const uint32_t d_per_column = 1024;

    assert(D % d_per_column == 0);

    uint32_t D_div_d_per_column = D / d_per_column;

    uint32_t num_compute_row = 4;
    uint32_t num_compute_col = 8;

    constexpr uint32_t conv1d_arg_idx = 2;
    constexpr uint32_t conv1d_in_out_arg_idx = 1;

    uint32_t X_transaction_block_size = 256;
    uint32_t Y_transaction_block_size = 1024;

    uint32_t L_DIV_PADD_REQUIREMENT = L_PADDED;
    int num_input_L_blocks = L_DIV_PADD_REQUIREMENT / X_transaction_block_size;
    int input_L_remainder  = L_DIV_PADD_REQUIREMENT % X_transaction_block_size;

    uint32_t w_bd_id = 2;
    uint32_t x_input_bd_id = 3;

    std::vector<int> y_output_ping_pong(8, 0);
    std::vector<int> y_ping_pong_flag(8, 0);

    uint32_t num_round = round_up_to_multiple(D_div_d_per_column, num_compute_col) / num_compute_col;
    assert(num_round >= 1);

    for(int whole_array_round = 0; whole_array_round< num_round; whole_array_round++){

        auto num_valid_col_this_round = std::min(num_compute_col, D_div_d_per_column - whole_array_round * num_compute_col);

        // first write the rtp command for this round
        for(uint32_t row = 2; row < 2 + num_compute_row; row++){
            for(uint32_t col_idx = 0; col_idx < num_valid_col_this_round; col_idx++){
                npu_tiles tile = get_tile(row, col_idx);
                seq->rtp_write(tile, l_address, L_OUT);
            }
        }

        for(int col_idx = 0; col_idx < num_valid_col_this_round; col_idx ++){
            size_t w_offset = (whole_array_round * num_compute_col + col_idx) * d_per_column + weight_offset;

            seq->npu_dma_memcpy_nd(
                sizeof(bf16), conv1d_arg_idx,
                MM2S, IT[col_idx],
                (npu_bd_id)(w_bd_id), it_channel_1,
                {0,0,0, (uint32_t)w_offset},
                {1, 1, window_size, (uint32_t)d_per_column},
                {0, 0, D, 1},
                -1, 0, false
            );
        }

        // Something special, we do a single transaction
        // now, send x and receive the output
        for(int col_idx = 0; col_idx < num_valid_col_this_round; col_idx++){

            uint32_t x_offset = (whole_array_round * num_compute_col + col_idx) * d_per_column;
            // NOTE: the logic will be more complexed if num_input_L_blocks ends up overflow, which probably not possible with small models
            if (num_input_L_blocks > 0) {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), conv1d_in_out_arg_idx,
                    MM2S, IT[col_idx],
                    (npu_bd_id)(x_input_bd_id), it_channel_0,
                    {0,0,0, x_offset},
                    {1, (uint32_t)num_input_L_blocks, (uint32_t)X_transaction_block_size, (uint32_t)d_per_column},
                    {0, (uint32_t)(X_transaction_block_size * D), (uint32_t)D, 1},
                    -1, 0, false
                );

                uint32_t x_remainder_input_offfset = x_offset + (X_transaction_block_size * D) * num_input_L_blocks;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), conv1d_in_out_arg_idx,
                    MM2S, IT[col_idx],
                    (npu_bd_id)(x_input_bd_id + 8), it_channel_0,
                    {0,0,0, x_remainder_input_offfset},
                    {1, 1, (uint32_t)input_L_remainder, (uint32_t)d_per_column},
                    {0, 0, (uint32_t)D, 1},
                    -1, 0, false
                );
            } else {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), conv1d_in_out_arg_idx,
                    MM2S, IT[col_idx],
                    (npu_bd_id)(x_input_bd_id), it_channel_0,
                    {0,0,0, x_offset},
                    {1, 1, L_DIV_PADD_REQUIREMENT, (uint32_t)d_per_column},
                    {0, 0, (uint32_t)D, 1},
                    -1, 0, false
                );
            }
        }
        // now, receive Y

        uint32_t receive_round = round_up_to_multiple(L_OUT, Y_transaction_block_size) / Y_transaction_block_size;
        for(int receive_r = 0; receive_r< receive_round; receive_r++){

            int bd_offset = (receive_r % 2) * 8;
            for(int col_idx = 0; col_idx < num_valid_col_this_round; col_idx++){
                size_t o_offset = (col_idx + whole_array_round* num_compute_col)* d_per_column + receive_r * Y_transaction_block_size * D;

                if(receive_r +1 == receive_round && L_OUT % Y_transaction_block_size != 0){
                    uint32_t L_remain = L_OUT  % Y_transaction_block_size;
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[col_idx],
                        (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)o_offset},
                        {1, 1,  (uint32_t)L_remain, (uint32_t)d_per_column},
                        {0, 0,  (uint32_t)D,        (uint32_t)1},
                        -1, 0, true
                    );
                }else{
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[col_idx],
                        (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)o_offset},
                        {1, 1,  (uint32_t)Y_transaction_block_size, (uint32_t)d_per_column},
                        {0, 0,  (uint32_t)D, (uint32_t)1},
                        -1, 0, true
                    );
                }
            }
            if (receive_r > 0){
                for (int col = 0; col < num_valid_col_this_round; col++){
                    seq->npu_dma_wait(
                        IT[col],
                        S2MM,
                        it_channel_0
                    );
                }
            }// round > 0
        }
        for (int col = 0; col < num_valid_col_this_round; col++){
            seq->npu_dma_wait(
                IT[col],
                S2MM,
                it_channel_0
            );
        }
    }

    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::gen_seq_conv1d_small(
    npu_sequence* seq,
    const uint32_t L_PADDED, // assume padded
    const uint32_t D,
    const uint32_t L_OUT,
    const uint32_t weight_offset
){
    auto round_up_to_multiple = [](int x, int multiple) -> int {
        if (multiple == 0) {
            return x; // Cannot divide by zero
        }
        // This uses integer division to achieve the rounding
        return ((x + multiple - 1) / multiple) * multiple;
    };

    npu_tiles IT[6] = {IT0, IT1, IT2, IT3, IT4, IT5};
    seq->clear_cmds();

    const int l_address = 49664;
    const uint32_t d = 1024;

    const int num_col = 6;
    for (int row = 2; row < 6; row++){
        for (int col = 0; col < num_col; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_address, L_OUT);
        }
    }

    for(int col = 0; col < num_col; col++){
        //send w
        size_t w_offset = col * d + weight_offset;
        seq->npu_dma_memcpy_nd(
            2, 2,
            MM2S, IT[col],
            (npu_bd_id)(2), it_channel_1,
            {0, 0, 0, (uint32_t)w_offset},
            {1, 1, (uint32_t)4, (uint32_t)(d)},
            {0, 0, (uint32_t)(D), (uint32_t)1},
            -1, 0, false
        );
    }
    uint32_t L_DIV_PADD_REQUIREMENT = L_PADDED;
    int num_blocks = L_DIV_PADD_REQUIREMENT / 256;
    int remainder  = L_DIV_PADD_REQUIREMENT % 256;
    //std::cout << "num_blocks: " << num_blocks << ", remainder: " << remainder << std::endl;
    // send x
    if(num_blocks > 0){
        for (int col = 0; col < num_col; col++){
            uint32_t x_offset = col * d;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col],
                (npu_bd_id)(2), it_channel_0,
                {0, 0, 0, x_offset},
                {1, (uint32_t)num_blocks, 256, (uint32_t)d},
                {0, (uint32_t)(256 * D), (uint32_t)D, (uint32_t)1},
                -1, 0, false
            );

            uint32_t x_reminder_offset = col * d + (256 * D) * (num_blocks);
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col],
                (npu_bd_id)(10), it_channel_0,
                {0, 0, 0, x_reminder_offset},
                {1, 1, (uint32_t)remainder, (uint32_t)d},
                {0, 0, (uint32_t)D, (uint32_t)1},
                -1, 0, false
            );
        }
    }else{
        for (int col = 0; col < num_col; col++){
            // send x
            uint32_t x_offset = col * d;
            seq->npu_dma_memcpy_nd(
                2, 1,
                MM2S, IT[col],
                (npu_bd_id)(2), it_channel_0,
                {0, 0, 0, x_offset},
                {1, 1, (uint32_t)L_DIV_PADD_REQUIREMENT, (uint32_t)d},
                {0, 0, (uint32_t)D, (uint32_t)1},
                -1, 0, false
            );
        } // end for col
    }

    uint32_t y_tranasction_L_size = 1024;
    uint32_t receive_round = round_up_to_multiple(L_OUT, y_tranasction_L_size) / y_tranasction_L_size;
    for (int round = 0; round < receive_round; round++){
        int bd_offset = (round % 2) * 8;
        for (int col = 0; col < num_col; col++){
            // receive o
            size_t o_offset = col * d + round * y_tranasction_L_size * D;
            if(round +1 == receive_round && L_OUT % y_tranasction_L_size != 0){
                uint32_t L_remain = L_OUT  % y_tranasction_L_size;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)o_offset},
                    {1, 1,  (uint32_t)L_remain, (uint32_t)d},
                    {0, 0,  (uint32_t)D,        (uint32_t)1},
                    -1, 0, true
                );
            }else{
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)o_offset},
                    {1, 1,  (uint32_t)y_tranasction_L_size, (uint32_t)d},
                    {0, 0,  (uint32_t)D, (uint32_t)1},
                    -1, 0, true
                );
            }
        }
        if (round > 0){
            for (int col = 0; col < num_col; col++){
                seq->npu_dma_wait(
                    IT[col],
                    S2MM,
                    it_channel_0
                );
            }
        }// round > 0
    }// round
    for (int col = 0; col < num_col; col++){
        seq->npu_dma_wait(
            IT[col],
            S2MM,
            it_channel_0
        );
    }
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::gen_mha_engine_seq(
    npu_sequence* seq,
    const uint32_t L_begin,
    const uint32_t L_wanted
){
    static constexpr int lc = 16;
    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};

    const int Heads = desc->num_heads;
    const int Num_of_d_in_KV_cache = desc->num_kv_heads;
    assert((L_wanted) % (lc * 8) == 0);
    int using_window_size = MAX_L;
    const int Q_chunks = L_wanted / (lc * 8);
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, l_begin_mha_address, L_begin);
            seq->rtp_write(tile, l_end_mha_address, Q_chunks);
            seq->rtp_write(tile, window_size_address, using_window_size);
        }
    }
    // each CU has 8 CTs and works on 1 head.
    const int data_per_round = lc * 8;
    const int down_rounds = Q_chunks;

    int num_cu = 4;
    for (int head = 0; head < Heads / num_cu; head++){
        for (int round = 0; round < down_rounds; round++){
            int Lq_current = L_begin + round * data_per_round;
            int kv_begin = ((Lq_current - using_window_size) > 0) ? (Lq_current - using_window_size) : 0;
            int kv_end = (Lq_current + 2 * data_per_round - 1) / data_per_round * data_per_round;
            int kv_length = kv_end - kv_begin;

            int bd_offset = (round % 2) * 8;
            for (int cu = 0; cu < num_cu; cu++){
                int head_offset = head * num_cu + cu;
                for (int col = 0; col < 2; col++){
                    // receive y
                    size_t y_offset = head_offset * desc->DH + (round * data_per_round + col * lc * 4) * desc->DH * Heads;
                    seq->npu_dma_memcpy_nd(
                        2, 0,
                        S2MM, IT[cu][col],
                        (npu_bd_id)(bd_offset + 0), it_channel_0,
                        {0, 0, 0, (uint32_t)y_offset},
                        {1, 1, (uint32_t)4 * lc, (uint32_t)(desc->DH)},
                        {0, 0, (uint32_t)desc->DH * Heads, 1},
                        -1, 0, true
                    );
                }
                // send q
                size_t q_offset = head_offset * desc->DH + round * data_per_round * desc->DH * Heads;
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 1), it_channel_0,
                    {0, 0, 0, (uint32_t)q_offset},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(desc->DH)},
                    {0, 0, (uint32_t)desc->DH * Heads, 1},
                    -1, 0, false
                );
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[cu][0],
                    (npu_bd_id)(bd_offset + 2), it_channel_1,
                    {0, 0, 0, (uint32_t)(q_offset + (size_t)lc * 4 * desc->DH * Heads)},
                    {1, 1, (uint32_t)lc * 4, (uint32_t)(desc->DH)},
                    {0, 0, (uint32_t)desc->DH * Heads, 1},
                    -1, 0, false
                );
            } // cu

            int kv_head_offset = head;
            int kv_chunk_offset = kv_head_offset / Num_of_d_in_KV_cache;
            int kv_head_offset_in_chunk = kv_head_offset % Num_of_d_in_KV_cache;

            size_t k_offset = kv_chunk_offset * MAX_L * desc->DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * desc->DH + kv_begin * desc->DH * Num_of_d_in_KV_cache;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 3), it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(desc->DH)},
                {0, (uint32_t)128 * desc->DH * Num_of_d_in_KV_cache, (uint32_t)desc->DH * Num_of_d_in_KV_cache, 1},
                -1, 0, false
            );
            size_t v_offset = kv_chunk_offset * MAX_L * desc->DH * Num_of_d_in_KV_cache + kv_head_offset_in_chunk * desc->DH + kv_begin * desc->DH * Num_of_d_in_KV_cache + this->kv_cache_size / 2;
            seq->npu_dma_memcpy_nd(
                2, 2,
                MM2S, IT[1][1],
                (npu_bd_id)(bd_offset + 4), it_channel_1,
                {0, 0, 0, (uint32_t)v_offset},
                {1, (uint32_t)kv_length / 128, (uint32_t)128, (uint32_t)(desc->DH)},
                {0, (uint32_t)128 * desc->DH * Num_of_d_in_KV_cache, (uint32_t)desc->DH * Num_of_d_in_KV_cache, 1},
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

void qwen3_5vl_npu_sequence::gen_dequant_mm_512(npu_sequence* seq, const uint32_t L, const uint32_t Din, const uint32_t Dout, const size_t weight_offset, const size_t out_offset, const int rtp_act){
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    static constexpr int m = QXNX_ROW_BLOCK_SIZE;
    static constexpr int k = QXNX_COL_BLOCK_SIZE;
    static constexpr uint32_t elems = m * k;
    static constexpr uint32_t desired_m = 128;
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 64;
    //  %K_div_k_2_7 = aie.buffer(%tile_7_2) {address = 54784 : i32, sym_name = "K_div_k_2_7"} : memref<16xi32>
    // %rtp_act_2_7 = aie.buffer(%tile_7_2) {address = 54848 : i32, sym_name = "rtp_act_2_7"} : memref<16xi32>
    // %K_div_k_3_0 = aie.buffer(%tile_0_3) {address = 61696 : i32, sym_name = "K_div_k_3_0"} : memref<16xi32>
    // %rtp_act_3_0 = aie.buffer(%tile_0_3) {address = 61760 : i32, sym_name = "rtp_act_3_0"} : memref<16xi32>

    uint32_t a_block_size = get_quantization_byte_size(m * k, flm_q4k);

    const uint32_t blocks_per_row = Din / k;
    int K_div_k = Din / desired_k;

    const uint32_t columns = 8;
    assert(Dout / m / columns > 0);
    assert(Dout % (m * columns) == 0);

    seq->clear_cmds();

    int M_div_m = L / (desired_m * 4); // 4 row-blocks processed per i iteration (IT[col], col=0..3)
    int N_div_n = Dout / desired_n / columns;
    assert(L % (desired_m * 4) == 0);

    for (int row = 2; row < 6; row+=2){
        for (int col = 0; col < columns; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, CT_rtp_address_even_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_even_row, rtp_act);
        }
    }
    for (int row = 3; row < 6; row+=2){
        for (int col = 0; col < columns; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, CT_rtp_address_odd_row, K_div_k);
            seq->rtp_write(tile, act_rtp_address_odd_row, rtp_act);
        }
    }

    for (int i = 0; i < M_div_m; i++){
        for (int j = 0; j < N_div_n; j++){
            int round = i * N_div_n + j;
            int is_pong = round % 2;
            int bd_offset = is_pong * 8;
            uint32_t y_offset = i * desired_m * 4 * Dout + j * desired_n * columns;
            uint32_t x_offset = i * desired_m * 4 * Din;
            int w_offset = get_quantization_byte_size((size_t)j * desired_n * Din * columns, flm_q4k) + weight_offset;

            npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
            npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);
            for (uint32_t col = 0; col < 4; col++){
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col],
                    w_bd_0,
                    it_channel_1,
                    {0, 0, 0, (uint32_t)(w_offset + get_quantization_byte_size((size_t)col * desired_n * Din, flm_q4k))},
                    {1, 1, 1, (uint32_t)get_quantization_byte_size(desired_n * Din, flm_q4k)},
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
                    {0, 0, 0, (uint32_t)(w_offset + get_quantization_byte_size((size_t)col * desired_n * Din, flm_q4k) + get_quantization_byte_size(4 * desired_n * Din, flm_q4k))},
                    {1, 1, 1, (uint32_t)get_quantization_byte_size(desired_n * Din, flm_q4k)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                // receive y
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    y_bd_0, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + col * desired_m * Dout + out_offset)},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col + 4],
                    y_bd_1, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + col * desired_m * Dout + 4 * desired_n + out_offset)},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                // send x
                seq->npu_dma_memcpy_nd(
                    2, 1,
                    MM2S, IT[2 * col],
                    x_bd, it_channel_0,
                    {0, 0, 0, x_offset + col * desired_m * Din},
                    {1, (uint32_t)K_div_k, desired_m, desired_k},
                    {0, desired_k, Din, 1},
                    -1, 0, false
                );
            }
            if (round > 0){
                for (int r = 0; r < 4; r++){
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }// end j
    } // end i
    for (int r = 0; r < 4; r++){
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::gen_lm_head_seq(npu_sequence* seq, int VOCAB_SIZE, int D){
    static constexpr int y_arg_id = 0;
    static constexpr int w_arg_id = 1;
    static constexpr int x_arg_id = 2;
    static constexpr int M_PER_ROUND = 32 * 32;
    static constexpr int M    = 32;
    static constexpr int M_PER_COL    = M * 4;
    static constexpr int COLS = 8;
    static npu_tiles ITs[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    // Packet ids for the two flows that share IT0's MM2S 0 -- must match X_PKT_ID /
    // W_PKT_ID in FLM_Xclbin/Qwen3_5/lm_head_npu_bin/iron/q4k_mm.py. Every other
    // shim MM2S port carries a single circuit-switched flow.
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT   = -1;
    // Rounds of shim BD ping-pong; also how far the y waits lag the y issues. Three
    // sets in flight ahead of the sequencer was the knee, four bought nothing.
    static constexpr int LOOKAHEAD = 3;
    assert(VOCAB_SIZE % M_PER_ROUND == 0);
    int rounds = VOCAB_SIZE / M_PER_ROUND;
    size_t W_PER_COL = q8_0_size(M_PER_COL * D) / sizeof(bf16);
    size_t W_PER_ROUND = W_PER_COL * COLS;
    // A column's four cores are fed by two independent shim MM2S channels, one per
    // pair of cores: a single channel saturates at roughly a quarter of what the
    // column can consume, which is what made this kernel purely data-movement bound.
    // reorder_cpy_lm_head has already laid the two halves out back to back in DDR.
    size_t W_PER_STREAM = W_PER_COL / 2;

    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        ITs[0],
        npu_bd_id(bd_0),
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)D * 2},
        {0, 0, 0, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );

    for (int r = 0; r < rounds; r++) {
        int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
        npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
        npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        for (size_t col = 0; col < std::size(ITs); col++){
            size_t w_col_offset = r * W_PER_ROUND + col * W_PER_COL;
            uint32_t y_offset = r * M_PER_ROUND + col * M_PER_COL;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                y_arg_id,
                S2MM,
                ITs[col],
                bd_y,
                it_channel_0,
                {0, 0, 0, (uint32_t)(y_offset)},
                {1, 1, 1, (uint32_t)M_PER_COL},
                {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache
            );
            // Group a: cores 0 and 1.
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wa,
                it_channel_1,
                {0, 0, 0, (uint32_t)(w_col_offset)},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache
            );
            // Group b: cores 2 and 3. On column 0 this port also carries x, so both
            // flows on it have to be packet-switched.
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wb,
                it_channel_0,
                {0, 0, 0, (uint32_t)(w_col_offset + W_PER_STREAM)},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );
            if (r > LOOKAHEAD - 1){
                seq->npu_dma_wait(
                    ITs[col],
                    S2MM,
                    it_channel_0
                );
            }
        }
    }
    for (size_t col = 0; col < std::size(ITs); col++){
        for (int i = 0; i < LOOKAHEAD; i++){
            seq->npu_dma_wait(
                ITs[col],
                S2MM,
                it_channel_0
            );
        }
    }

    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::gen_lm_head_in_layer_seq(npu_sequence* seq, int batch_rows, bool raw){
    // batch_rows sequences: x holds them one after another; the logits come back per 512-row round, one block per sequence
    const uint32_t rows = desc->get_lm_head_in_layer_rows() * (uint32_t)batch_rows;
    const uint32_t stream_size = desc->get_lm_head_in_layer_w_size() / qwen3_5vl_desc::lm_head_streams / sizeof(bf16);
    const uint32_t columns = 4;
    seq->clear_cmds();
    run_rows = batch_rows;
    run_raw = raw ? 1 : 0;
    _set_modes(seq, proj_mode_lm_head, rms_mode_lm_head);
    run_rows = 1;
    run_raw = 0;

    _send_hidden_states(seq, batch_rows);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)desc->D},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        logits_arg_idx,
        S2MM,
        lm_head_logits_tile,
        bd_3,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, rows},
        {0, 0, 0, 1},
        -1, 0, true
    );
    for (uint32_t col = 0; col < columns; col++){
        for (uint32_t ch = 0; ch < 2; ch++){
            const uint32_t stream = col * 2 + ch;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_1 + ch),
                ch == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, stream * stream_size},
                {1, 1, 1, stream_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
        }
    }
    seq->npu_dma_wait(
        lm_head_logits_tile,
        S2MM,
        it_channel_0
    );
    for (uint32_t col = 0; col < columns; col++){
        seq->npu_dma_wait(
            mvm_tiles[col],
            MM2S,
            it_channel_0
        );
        seq->npu_dma_wait(
            mvm_tiles[col],
            MM2S,
            it_channel_1
        );
    }
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::_gen_sequence(npu_sequence* seq, int L) {
    qwen3_5vl_attn_layer& _weight_desc = static_cast<qwen3_5vl_attn_layer&>(*desc->weight_desc[desc->attn_idx]);
    seq->clear_cmds();
    _set_modes(seq, proj_mode_attn, rms_mode_attn);
    if (stateless){
        gen_set_context(seq, L);
        _send_hidden_states(seq);
    }

    _send_rms_weights(seq);
    _send_rope_rms_weights(seq);
    // receive y
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)desc->D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    _receive_kv_cache(seq, L); // also move qkv weights
    _move_weights(seq, desc->DK + desc->DV, desc->D, _weight_desc.attn_k);
    _move_weights(seq, desc->DQ, desc->D, _weight_desc.attn_q);
    _move_kv_cache(seq, L);
    _move_weights(seq, desc->DQ, desc->D, _weight_desc.attn_gate);
    _move_weights(seq, desc->D, desc->DQ, _weight_desc.attn_output);
    _move_weights(seq, 2 * desc->intermediate_size, desc->D, _weight_desc.ffn_up);
    _move_weights(seq, desc->D, desc->intermediate_size, _weight_desc.ffn_down);

    // wait for receiving y
    seq->npu_dma_wait(
        xyr_tile,
        S2MM,
        it_channel_1
    );

    //
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::_send_hidden_states(npu_sequence* seq, int rows){
    // send x (rows vectors one after another)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        xy_arg_idx,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)desc->D * (uint32_t)rows},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

void qwen3_5vl_npu_sequence::_send_rms_weights(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)desc->D * 2},
        {0, 0, 0, 1},
        0, 0, false, aggressive_cache
    );
}

void qwen3_5vl_npu_sequence::_send_rope_rms_weights(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        xyr_tile,
        bd_2,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(desc->RoPE_DIM + desc->DH * 2)},
        {0, 0, 0, 1},
        1, 0, true, no_cache
    );
    seq->npu_dma_wait(
        xyr_tile,
        MM2S,
        it_channel_0
    );
}

void qwen3_5vl_npu_sequence::_receive_kv_cache(npu_sequence* seq, const int L){
    uint32_t data_per_chunk = desc->num_kv_heads * desc->DH;
    uint32_t data_offset = this->MAX_L * data_per_chunk;
    uint32_t L_offset = (L - 1) * data_per_chunk;
    uint32_t v_offset = this->kv_cache_size / 2;

    // receive k
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        attn_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, (uint32_t)L_offset},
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
        {0, 0, 0, (uint32_t)(L_offset + v_offset)},
        {1, 1, 1, data_per_chunk},
        {0, 0, 0, 1},
        -1, 0, true
    );
}

void qwen3_5vl_npu_sequence::_move_weights(npu_sequence* seq, const size_t Dout, const size_t Din, const weight_desc_t& weight){
    const size_t w_offset = weight.offset;
    const flm_dtype_t dtype = weight.dtype;
    const int m = 32;
    const int k = 256;
    const uint32_t columns = 4;
    const uint32_t elems = m * k;
    const uint32_t a_block_size = qwen3_5vl_desc::span_bytes(dtype) / sizeof(bf16);
    const uint32_t blocks_per_row = Din / k;
    const uint32_t cores = columns * 4;
    assert(Dout / m / cores > 0);
    assert(Dout % (m * cores) == 0);
    for (size_t round = 0; round < Dout / m / cores; round++){
        uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++){
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_1 + bd_offset),
                it_channel_0,
                {0, 0, 0, (uint32_t)((round * cores + col * 4) * a_block_size * blocks_per_row + (uint32_t)w_offset / sizeof(bf16))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_proj_arg_idx,
                MM2S,
                mvm_tiles[col],
                npu_bd_id(bd_2 + bd_offset),
                it_channel_1,
                {0, 0, 0, (uint32_t)((round * cores + col * 4 + 2) * a_block_size * blocks_per_row + (uint32_t)w_offset / sizeof(bf16))},
                {1, 1, 1, 2 * blocks_per_row * a_block_size},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
        }
        if (round > 0){
            for (uint32_t col = 0; col < columns; col++){
                seq->npu_dma_wait(
                    mvm_tiles[col],
                    MM2S,
                    it_channel_0
                );
                seq->npu_dma_wait(
                    mvm_tiles[col],
                    MM2S,
                    it_channel_1
                );
            }
        }
    }
    for (uint32_t col = 0; col < columns; col++){
        seq->npu_dma_wait(
            mvm_tiles[col],
            MM2S,
            it_channel_0
        );
        seq->npu_dma_wait(
            mvm_tiles[col],
            MM2S,
            it_channel_1
        );
    }
}

void qwen3_5vl_npu_sequence::_move_kv_cache(npu_sequence* seq, const size_t L){
    const int L_padded = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
    const uint32_t data2move = L_padded * desc->DH * desc->num_kv_heads;
    const uint32_t v_offset = this->kv_cache_size / 2;

    seq->npu_dma_wait(
        attn_tile,
        S2MM,
        it_channel_0
    );
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        attn_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, data2move},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
    seq->npu_dma_wait(
        attn_tile,
        S2MM,
        it_channel_0
    );

    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        attn_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, (uint32_t)(v_offset)},
        {1, 1, 1, data2move},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
}

void qwen3_5vl_npu_sequence::_gen_linear_sequence(npu_sequence* seq, bool is_first) {
    qwen3_5vl_linear_layer& _weight_desc = static_cast<qwen3_5vl_linear_layer&>(*desc->weight_desc[desc->lin_idx]);
    seq->clear_cmds();
    _set_modes(seq, proj_mode_linear, is_first ? rms_mode_first_linear : rms_mode_linear);

    if (is_first || stateless) {
        _send_hidden_states(seq);
    }
    if (stateless){
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            xy_arg_idx,
            S2MM,
            xyr_tile,
            bd_10,
            it_channel_1,
            {0, 0, 0, 0},
            {1, 1, 1, (uint32_t)desc->D},
            {0, 0, 0, 1},
            -1, 0, true
        );
    }
    _send_rms_weights(seq);
    _send_linear_conv_weights(seq);

    _move_linear_kv_cache(seq);
    _move_alpha_beta_weights(seq, desc->linear_num_v_heads_padded * 2, desc->D, _weight_desc.ssm_alpha.offset);
    _move_weights(seq, desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV, desc->D, _weight_desc.linear_attn_qkv);
    _receive_linear_kv_cache(seq); // also move qkv weights
    _move_s(seq);
    _move_weights(seq, desc->Linear_DV, desc->D, _weight_desc.attn_gate);
    _move_weights(seq, desc->D, desc->Linear_DV, _weight_desc.ssm_out);
    _move_weights(seq, 2 * desc->intermediate_size, desc->D, _weight_desc.ffn_up);
    _move_weights(seq, desc->D, desc->intermediate_size, _weight_desc.ffn_down);
    if (stateless){
        // the new x, and the GDN state write-back's task token (the engine waits on both)
        seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
        seq->npu_dma_wait(IT4, S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::_send_linear_conv_weights(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)conv_w_size_bf16 + desc->linear_v_head_dim + desc->linear_num_v_heads_padded * 2 * 2},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(
        IT5,
        MM2S,
        it_channel_1
    );
}

void qwen3_5vl_npu_sequence::_receive_linear_kv_cache(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(desc->conv_kernel_size - 1) * (desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV)},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(
        IT5,
        S2MM,
        it_channel_1
    );
}

void qwen3_5vl_npu_sequence::_move_alpha_beta_weights(npu_sequence* seq, const size_t Dout, const size_t Din, const size_t w_offset){
    // currently, only on DMA channel 0 of IT5
    const int m = 32;
    const int k = 256;
    const uint32_t block_size = qwen3_5vl_desc::span_bytes(desc->ab_dtype()) / sizeof(bf16);
    const uint32_t total_blocks = (Dout / m) * (Din / k);
    const uint32_t data2move = block_size * total_blocks;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        w_rope_rms_arg_idx,
        MM2S,
        IT5,
        npu_bd_id(bd_13),
        it_channel_0,
        {0, 0, 0, (uint32_t)(w_offset / sizeof(bf16))},
        {1, 1, 1, (uint32_t)data2move},
        {0, 0, 0, 1},
        -1, 0, true, aggressive_cache
    );
    seq->npu_dma_wait(
        IT5,
        MM2S,
        it_channel_0
    );
}

void qwen3_5vl_npu_sequence::_move_linear_kv_cache(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        IT5,
        bd_2,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(desc->conv_kernel_size - 1) * (desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV)},
        {0, 0, 0, 1},
        -1, 0, true, no_cache
    );
    seq->npu_dma_wait(
        IT5,
        MM2S,
        it_channel_1
    );
}

void qwen3_5vl_npu_sequence::_move_s(npu_sequence* seq){
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        MM2S,
        IT4,
        bd_2,
        it_channel_0,
        {0, 0, 0, (uint32_t)s_offset},
        {1, 1, 1, (uint32_t)(desc->linear_num_v_heads * desc->linear_v_head_dim * desc->linear_qk_head_dim * 2)},
        {0, 0, 0, 1},
        -1, 0, false, aggressive_cache
    );
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        kv_cache_arg_idx,
        S2MM,
        IT4,
        bd_3,
        it_channel_0,
        {0, 0, 0, (uint32_t)s_offset},
        {1, 1, 1, (uint32_t)(desc->linear_num_v_heads * desc->linear_v_head_dim * desc->linear_qk_head_dim * 2)},
        {0, 0, 0, 1},
        -1, 0, false, no_cache
    );

    // seq->npu_dma_wait(
    //     IT4,
    //     S2MM,
    //     it_channel_0
    // );
}
void qwen3_5vl_npu_sequence::gen_layer_rows_seq(npu_sequence* seq, bool is_attn_layer, bool is_first){
    assert(layer_rows >= 1 && (int)slot_L.size() >= layer_rows);
    if (layer_rows == 1) {
        gen_layer_seq(seq, slot_L[0], is_attn_layer, is_first);
        return;
    }
    if (is_attn_layer) {
        _gen_rows_attn_sequence(seq);
    }
    else {
        _gen_rows_linear_sequence(seq, is_first);
    }
}

void qwen3_5vl_npu_sequence::_gen_rows_attn_sequence(npu_sequence* seq){
    qwen3_5vl_attn_layer& _weight_desc = static_cast<qwen3_5vl_attn_layer&>(*desc->weight_desc[desc->attn_idx]);
    const int B = layer_rows;
    const uint32_t D = (uint32_t)desc->D;
    const uint32_t kv_row = (uint32_t)(desc->num_kv_heads * desc->DH);
    const uint32_t v_offset = this->kv_cache_size / 2;
    assert(B <= 8);    // two shim BDs per sequence on the attention tile (16 BDs)
    seq->clear_cmds();
    _set_modes(seq, proj_mode_attn, rms_mode_attn);
    for (int i = 0; i < 2; i++) {
        for (int b = 0; b < B; b++) {
            seq->rtp_write(attn_qk_tiles[i], attn_qk_addr + 4 * b, slot_L[b]);
            seq->rtp_write(attn_kv_tiles[i], attn_kv_addr + 4 * b, slot_L[b]);
        }
    }
    _send_hidden_states(seq, B);
    _send_rms_weights(seq);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), w_rope_rms_arg_idx, MM2S, xyr_tile, bd_2, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, rope_block_size() * (uint32_t)B}, {0, 0, 0, 1},
        1, 0, true, no_cache
    );
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);
    seq->npu_dma_memcpy_nd(
        sizeof(bf16), xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, D * (uint32_t)B}, {0, 0, 0, 1},
        -1, 0, true
    );

    // the new K and V rows: two tasks per sequence on one channel; sequences past the queue go in as earlier ones finish
    auto write_kv = [&](int b) {
        const uint32_t base = (uint32_t)(b * slot_stride_attn) + (slot_L[b] - 1) * kv_row;
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tile, npu_bd_id(bd_0 + 2 * b), it_channel_0,
                               {0, 0, 0, base}, {1, 1, 1, kv_row}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tile, npu_bd_id(bd_0 + 2 * b + 1), it_channel_0,
                               {0, 0, 0, base + v_offset}, {1, 1, 1, kv_row}, {0, 0, 0, 1}, -1, 0, true);
    };
    const int first = B < dma_queue_depth / 2 ? B : dma_queue_depth / 2;
    for (int b = 0; b < first; b++) {
        write_kv(b);
    }
    _move_weights(seq, desc->DK + desc->DV, desc->D, _weight_desc.attn_k);
    for (int b = first; b < B; b++) {
        seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
        seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
        write_kv(b);
    }
    _move_weights(seq, desc->DQ, desc->D, _weight_desc.attn_q);
    for (int b = 0; b < first; b++) {
        seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
        seq->npu_dma_wait(attn_tile, S2MM, it_channel_0);
    }
    // K and V streams, one task per sequence on each channel (the attention cores take the sequences in order);
    // past the task queue depth a sequence goes in when the one dma_queue_depth before it has finished
    for (int b = 0; b < B; b++) {
        const uint32_t L_padded = (slot_L[b] + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
        const uint32_t base = (uint32_t)(b * slot_stride_attn);
        const bool waited_on = b + dma_queue_depth < B;
        if (b >= dma_queue_depth) {
            seq->npu_dma_wait(attn_tile, MM2S, it_channel_0);
            seq->npu_dma_wait(attn_tile, MM2S, it_channel_1);
        }
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_tile, npu_bd_id(bd_0 + 2 * b), it_channel_0,
                               {0, 0, 0, base}, {1, 1, 1, L_padded * kv_row}, {0, 0, 0, 1}, -1, 0, waited_on, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_tile, npu_bd_id(bd_0 + 2 * b + 1), it_channel_1,
                               {0, 0, 0, base + v_offset}, {1, 1, 1, L_padded * kv_row}, {0, 0, 0, 1}, -1, 0, waited_on, aggressive_cache);
    }
    _move_weights(seq, desc->DQ, desc->D, _weight_desc.attn_gate);
    _move_weights(seq, desc->D, desc->DQ, _weight_desc.attn_output);
    _move_weights(seq, 2 * desc->intermediate_size, desc->D, _weight_desc.ffn_up);
    _move_weights(seq, desc->D, desc->intermediate_size, _weight_desc.ffn_down);
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

void qwen3_5vl_npu_sequence::_gen_rows_linear_sequence(npu_sequence* seq, bool is_first){
    qwen3_5vl_linear_layer& _weight_desc = static_cast<qwen3_5vl_linear_layer&>(*desc->weight_desc[desc->lin_idx]);
    const int B = layer_rows;
    const int Q = dma_queue_depth;
    const uint32_t D = (uint32_t)desc->D;
    const uint32_t window = (uint32_t)s_offset;    // the conv cache: (conv_kernel_size - 1) rows of qkv
    const uint32_t s_len = (uint32_t)(desc->linear_num_v_heads * desc->linear_v_head_dim * desc->linear_qk_head_dim * 2);
    auto slot = [&](int b) { return (uint32_t)(b * slot_stride_linear); };
    assert(B <= 8);    // shim BD ids below: reused in turn (window 7, alpha/beta 6, GDN state 7 pairs), each >= Q
    seq->clear_cmds();
    _set_modes(seq, proj_mode_linear, is_first ? rms_mode_first_linear : rms_mode_linear);

    _send_hidden_states(seq, B);
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
                           {0, 0, 0, 0}, {1, 1, 1, D * (uint32_t)B}, {0, 0, 0, 1}, -1, 0, true);
    _send_rms_weights(seq);
    _send_linear_conv_weights(seq);

    // old conv windows, one task per sequence; the mem tile takes them all in one BD
    for (int b = 0; b < B; b++) {
        if (b >= Q) seq->npu_dma_wait(IT5, MM2S, it_channel_1);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, IT5, npu_bd_id(bd_3 + b % 7), it_channel_1,
                               {0, 0, 0, slot(b)}, {1, 1, 1, window}, {0, 0, 0, 1}, -1, 0, true, no_cache);
    }
    for (int b = (B > Q ? B - Q : 0); b < B; b++) seq->npu_dma_wait(IT5, MM2S, it_channel_1);

    // alpha/beta weights once per sequence (the ab core runs one sequence at a time). Nothing is waited on before every weight matrix
    // is queued: a sequence's alpha/beta, GDN state and conv window move on only once the cores after it (qkv projection, gate) take data.
    const int m = 32;
    const int k = 256;
    const uint32_t ab_block = qwen3_5vl_desc::span_bytes(desc->ab_dtype()) / sizeof(bf16);
    const uint32_t ab_len = ab_block * (uint32_t)((desc->linear_num_v_heads_padded * 2 / m) * (desc->D / k));
    const uint32_t ab_off = (uint32_t)(_weight_desc.ssm_alpha.offset / sizeof(bf16));
    auto send_ab = [&](int b) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_rms_arg_idx, MM2S, IT5, npu_bd_id(bd_10 + b % 6), it_channel_0,
                               {0, 0, 0, ab_off}, {1, 1, 1, ab_len}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
    };
    for (int b = 0; b < B && b < Q; b++) {
        send_ab(b);
    }
    _move_weights(seq, desc->Linear_DQ + desc->Linear_DK + desc->Linear_DV, desc->D, _weight_desc.linear_attn_qkv);
    // 6+ sequences: the waits past the queue depth need sequences to get through the gate core, so they go in after the gate weights
    const int early = B > 5 ? Q : B;
    for (int b = Q; b < early; b++) {
        seq->npu_dma_wait(IT5, MM2S, it_channel_0);
        send_ab(b);
    }

    // GDN state of every sequence (read and written back per sequence), before the new conv windows are waited on:
    // the mem tile sends the windows back only after the conv core has run every sequence, which needs the GDN cores
    auto gdn_state = [&](int b) {
        if (b >= Q) {
            seq->npu_dma_wait(IT4, MM2S, it_channel_0);
            seq->npu_dma_wait(IT4, S2MM, it_channel_0);
        }
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, IT4, npu_bd_id(bd_2 + 2 * (b % 7)), it_channel_0,
                               {0, 0, 0, slot(b) + window}, {1, 1, 1, s_len}, {0, 0, 0, 1}, -1, 0, b + Q < B, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, IT4, npu_bd_id(bd_3 + 2 * (b % 7)), it_channel_0,
                               {0, 0, 0, slot(b) + window}, {1, 1, 1, s_len}, {0, 0, 0, 1}, -1, 0, true, no_cache);
    };
    for (int b = 0; b < early; b++) {
        gdn_state(b);
    }
    // new conv windows back, one task per sequence; past the queue depth only after every weight matrix is queued: the mem tile
    // sends the windows after the last sequence's conv, which waits for the GDN cores, which wait for the gate core (gate weights)
    auto receive_window = [&](int b) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, IT5, npu_bd_id(bd_3 + b % 7), it_channel_1,
                               {0, 0, 0, slot(b)}, {1, 1, 1, window}, {0, 0, 0, 1}, -1, 0, true, no_cache);
    };
    for (int b = 0; b < B && b < Q; b++) {
        receive_window(b);
    }

    _move_weights(seq, desc->Linear_DV, desc->D, _weight_desc.attn_gate);
    for (int b = early; b < B; b++) {
        seq->npu_dma_wait(IT5, MM2S, it_channel_0);
        send_ab(b);
    }
    for (int b = early; b < B; b++) {
        gdn_state(b);
    }
    _move_weights(seq, desc->D, desc->Linear_DV, _weight_desc.ssm_out);
    _move_weights(seq, 2 * desc->intermediate_size, desc->D, _weight_desc.ffn_up);
    _move_weights(seq, desc->D, desc->intermediate_size, _weight_desc.ffn_down);
    for (int b = Q; b < B; b++) {
        seq->npu_dma_wait(IT5, S2MM, it_channel_1);
        receive_window(b);
    }
    for (int b = (B > Q ? B - Q : 0); b < B; b++) seq->npu_dma_wait(IT5, MM2S, it_channel_0);
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    for (int b = (B > Q ? B - Q : 0); b < B; b++) {
        seq->npu_dma_wait(IT5, S2MM, it_channel_1);
        seq->npu_dma_wait(IT4, S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

qwen3_5vl_npu_sequence::~qwen3_5vl_npu_sequence() = default;
