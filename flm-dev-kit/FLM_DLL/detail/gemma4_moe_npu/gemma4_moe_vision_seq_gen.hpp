// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_vision_seq_gen.hpp
/// \brief the image encoder's attention command sequence: gen_mha_vision_attention of
///        gemma4e_npu/seq_gen.hpp (separate Q / K / V / O buffers, scale 1.0), in namespace
///        gemma4_moe_vision
#pragma once
#include <iostream>
#include <vector>
#include "npu_utils/npu_instr_utils.hpp"
#include "npu_sequences/image_attention_sequence.hpp"

namespace gemma4_moe_vision {

inline void gen_mha_vision_attention(

    npu_sequence* seq,
    std::vector<int> &seq_len_per_image,
    int vision_L_padded_requirement_for_attention,
    int vision_S_padded_requirement_for_attention,
    uint32_t vision_num_of_columns,
    uint32_t vision_num_of_rows,
    uint32_t vision_CU_mode,
    uint32_t vision_LQ_per_CT,
    uint32_t vision_LK_per_CT,
    uint32_t vision_LQ_internal,
    uint32_t vision_LK_internal,
    bool REORDER_OUTPUT_FROM_M_N_TO_NUM_DH_M_DH,
    int VISION_HIDDEN_SIZE,
    int Padded_VISION_HIDDEN_SIZE,
    int VISION_HEAD_DIM,
    int VISION_NUM_ATTENTION_HEADS
){

    if(vision_S_padded_requirement_for_attention >vision_L_padded_requirement_for_attention ){
        std::cerr << "vision S padded requirement greater than L padded requirement"<< std::endl;
        exit(1);
    }

    // support of multiple batch mha

    auto round_up_to_multiple_lambda = [](int x, int multiple) -> int {
            return ((x + multiple - 1) / multiple) * multiple;
        };

    std::vector<int> L_seq_list;
    std::vector<int> S_seq_list;
    std::vector<int> S_seq_padded_list;

    std::vector<int> Q_batch_offset_list;
    std::vector<int> K_batch_offset_list;
    std::vector<int> V_batch_offset_list;
    std::vector<int> O_batch_offset_list;

    int cur_seq_len = 0;
    for(int b = 0; b < seq_len_per_image.size(); b++){

        int start_seq_len = cur_seq_len;
        int end_seq_len = seq_len_per_image[b];

        uint32_t l_seq_padded = round_up_to_multiple_lambda(end_seq_len, vision_L_padded_requirement_for_attention);// same for L, and S
        uint32_t s_seq_padded = round_up_to_multiple_lambda(end_seq_len, vision_S_padded_requirement_for_attention);
        L_seq_list.push_back(l_seq_padded);
        S_seq_list.push_back(end_seq_len);
        S_seq_padded_list.push_back(s_seq_padded);

        // but since
        if(!REORDER_OUTPUT_FROM_M_N_TO_NUM_DH_M_DH){
            Q_batch_offset_list.push_back(start_seq_len * (Padded_VISION_HIDDEN_SIZE) );
            K_batch_offset_list.push_back(start_seq_len * Padded_VISION_HIDDEN_SIZE);
            V_batch_offset_list.push_back(start_seq_len * Padded_VISION_HIDDEN_SIZE);
            O_batch_offset_list.push_back(start_seq_len * Padded_VISION_HIDDEN_SIZE);
        }else{
            std::cout << "Currently the code only support REORDER_OUTPUT_FROM_M_N_TO_NUM_DH_M_DH = false, please set it to false" << std::endl;
            exit(-1);
            // // The buffer is now in [3*QWEN3_VISION_NUM_HEAD, batch, L_Seq_per_batch, parent_npu_ptr->GEMMA4E_VISION_HEAD_DIM]
        }

        cur_seq_len += end_seq_len;
    }

    // because q, k, v buffer all in on buffer after MM
    constexpr int ARG_Q = 1;
    constexpr int ARG_K = 2;
    constexpr int ARG_V = 3;
    constexpr int ARG_O = 0;

    AttentionConfig config = {
        (uint32_t)VISION_HEAD_DIM, (uint32_t)VISION_NUM_ATTENTION_HEADS,
        vision_LQ_per_CT, vision_LK_per_CT,
        vision_LQ_internal, vision_LK_internal,
        vision_num_of_columns, vision_num_of_rows,
        vision_CU_mode,
        (uint32_t)seq_len_per_image.size(),

        ARG_Q, ARG_K, ARG_V, ARG_O,

        Padded_VISION_HIDDEN_SIZE, Padded_VISION_HIDDEN_SIZE, Padded_VISION_HIDDEN_SIZE,
        Padded_VISION_HIDDEN_SIZE,
        REORDER_OUTPUT_FROM_M_N_TO_NUM_DH_M_DH,
        0,0,0 // since this only vailid if REORDER_OUTPUT_FROM_M_N_TO_NUM_DH_M_DH == true, and currently we only support false, so set it to -1 to avoid misuse
    };

    BatchMetadata batch_data = {
        L_seq_list, S_seq_list, S_seq_padded_list,
        Q_batch_offset_list, K_batch_offset_list, V_batch_offset_list, O_batch_offset_list
    };

    setup_SHM_configuration<bf16, bf16>(
        *seq,
        config,
        batch_data,
        1.0f// NOTE: very special for gemma4e
    );
}

}  // namespace gemma4_moe_vision
