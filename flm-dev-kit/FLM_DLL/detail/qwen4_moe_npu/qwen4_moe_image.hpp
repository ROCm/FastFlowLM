// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "typedef.hpp"
#include <string>
#include <vector>
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/qwen4_moe/qwen4_moe_npu.hpp"
#include "vision/conv3dPatchEmbedding.hpp"
#include "qwen4_moe_rot_pos_emb.hpp"
#include "vision/norm.hpp"
#include "qwen4_moe_vision_gemm.hpp"
#include "qwen4_moe_vision_launch.hpp"
#include <memory>
#include <array>

class Qwen4_MOEVLImageEncoder{

    public:

        ~Qwen4_MOEVLImageEncoder();
        void init_weights(SafeTensors &q4nx);
        Qwen4_MOEVLImageEncoder(LM_Config config, npu_xclbin_manager *npu_instance, qwen4_moe_npu* parent_npu_ptr);

        std::vector<std::vector<bf16>> encode(  void* image_payload_ptr);

        LM_Config config;
        npu_xclbin_manager *npu;
        qwen4_moe_npu* parent_npu_ptr;

        unsigned int QWEN4_MOE_VISION_EMBED_DIM;
        unsigned int QWEN4_MOE_VISION_NUM_HEADS;
        unsigned int QWEN4_MOE_VISION_HEAD_DIM;
        unsigned int _QWEN4_MOE_VISION_HIDDEN_SIZE;
        unsigned int _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE;
        unsigned int QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS;
        unsigned int QWEN4_MOE_VISION_NUM_LAYERS;
        float QWEN4_MOE_VISION_LAYER_NORM_EPSILON;
        unsigned int _QWEN4_MOE_MERGER_HIDDEN_SIZE;
        unsigned int _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;

        unsigned int Padded_QWEN4_MOE_VISION_HIDDEN_SIZE;
        unsigned int Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE;
        unsigned int Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE;
        unsigned int Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;

        uint32_t MM_tile_M;
        uint32_t MM_tile_K;
        uint32_t MM_tile_N;

        uint32_t seq_len_pad_requirement_for_MM;
        uint32_t MM_ROW_SIZE = 4;
        uint32_t MM_COL_SIZE = 8;

        // parameter for vision attention kernel
        uint32_t vision_num_of_columns = 8;
        uint32_t vision_num_of_rows = 4;
        uint32_t vision_CU_mode = 2;
        uint32_t vision_LQ_per_CT = 32;
        uint32_t vision_LK_per_CT = 512;
        uint32_t vision_LQ_internal=32;
        uint32_t vision_LK_internal=32;
        uint32_t vision_L_padded_requirement_for_attention = 512;  // padding for L_seq in vision attention
        uint32_t vision_S_padded_requirement_for_attention = vision_LK_per_CT; // padding for S_seq in vision attention
        //uint32_t vision_L_padded_requirement_for_attention = 32;

        // IF true, reorder qkv from L_Seq x (3*QWEN4_MOE_VISION_NUM_HEADS*QWEN3_VISION_HEAD_DIM) row major ->
        // [ 3, QWEN4_MOE_VISION_NUM_HEADS, L_Seq ,QWEN3_VISION_HEAD_DIM]
        bool ENABLE_QKV_REORDER = false;
        // for MM runtime sequence
        uint32_t rtp_address = 4096; // offset right after stack size
        uint32_t rtp_sync_lock_id = 10; // the rtp sync lock
        bool ENABLE_AXI4 = true;
        bool IS_B_ROW_MAJOR = false;

        // debug ptr for now
        std::string model_path;

        npu_app_manager* fla;
        npu_app_manager* proj;

        // vision_attn2.xclbin (qwen4_moe_vision_attn2.hpp): bfp16 attention, rope + packing on the host; one app per
        // image since its RTPs carry the image length. Off with Q4M_VIS_VA2=0 or when the package lacks the xclbin.
        bool va2 = false;
        npu_app_manager* fla2 = nullptr;
        std::vector<npu_app> va2_apps;
        buffer<uint8_t> va2_q;
        buffer<uint8_t> va2_kv;

        // vision_gemm.xclbin (qwen4_moe_vision_gemm.hpp): the block's four products in bfp16, the layer norms packed with A,
        // the residual kept in fp32. Needs va2; off with Q4M_VIS_VG=0 or when the package lacks the xclbin.
        std::unique_ptr<q4m_vgemm> vg;
        npu_app_manager* vg_mgr = nullptr;
        // q4m_vis.switches (FLM_Xclbin/Qwen4/vision_switches, built with this vision_gemm.xclbin and vision_attn2.xclbin):
        // with vg, the attention runs in the GEMM's hardware context (qwen4_moe_vision_launch.hpp)
        q4m_vis_launch ll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "Q4M_VIS"};
#if !defined(FLM_USE_HRX)
        std::unique_ptr<xrt::runlist> va2_rl;   // the attention window of every layer: its runs keep their arguments
#endif
        // fc2 in parts along K (Q4M_VIS_FC2_SPLIT, default 2): each part's weights stay resident in a call
        struct vg_layer { int qkv, o, fc1; std::vector<int> fc2; };
        std::vector<vg_layer> vg_layers;
        std::vector<float> vg_hidden;
        // encode_vg: the whole tower on vg (patch embed, blocks, merger); K is the hidden size D, not its padding
        std::vector<std::vector<bf16>> encode_vg(void* image_payload_ptr);
        int vg_embed = -1, vg_mfc1 = -1, vg_mfc2 = -1;
        // what depends only on the images' grids, kept from the last encode with the same grids
        struct vg_image { int L, start; size_t q_off, kv_off; };
        std::vector<std::array<int, 2>> vg_grids;
        std::vector<vg_image> vg_images;
        std::vector<int32_t> vg_row_img;   // image of each row
        std::vector<float> vg_pos, vg_cos, vg_sin;
        std::vector<bf16> vg_v;            // V of every row, for its transposed packing
        buffer<bf16> vg_att;               // the attention output, rows of Padded_QWEN4_MOE_VISION_HIDDEN_SIZE

        // define the necessary bitstream no
        npu_app flash_attention_app;
        npu_app qkv_projection_app;
        npu_app o_projection_app;
        npu_app mlp_fc1_app;
        npu_app mlp_fc2_app;

        npu_app merger_fc1_app;
        npu_app merger_fc2_app;

        // The weights
        buffer<bf16> patch_embed_proj_weight;
        buffer<bf16> patch_embed_proj_bias;
        buffer<bf16> pos_embed_weight;

        std::vector<buffer<bf16>> norm_1_weight;
        std::vector<buffer<bf16>> norm_1_bias;
        std::vector<buffer<bf16>> norm_2_weight;
        std::vector<buffer<bf16>> norm_2_bias;
        std::vector<buffer<bf16>> attn_qkv_weight;
        // std::vector<buffer<bf16>> attn_qkv_bias;
        std::vector<buffer<bf16>> o_proj_weight;
        // std::vector<buffer<bf16>> o_proj_bias;
        std::vector<buffer<bf16>> mlp_fc1_weight;
        // std::vector<buffer<bf16>> mlp_fc1_bias;
        std::vector<buffer<bf16>> mlp_fc2_weight;
        //std::vector<buffer<bf16>> mlp_fc2_bias;

        buffer<bf16> merger_fc1_weight;
        buffer<bf16> merger_fc2_weight;
        buffer<bf16> merger_norm_weight;
        buffer<bf16> merger_norm_bias;

        // the vectors
        buffer<bf16> hidden_state;
        buffer<bf16> residual_buffer;

        buffer<bf16> mm_qkv_input;
        buffer<bf16> mm_qkv_output_mha_input;
        buffer<bf16> mha_qkv_output_mm_o_input;
        buffer<bf16> mm_o_output_fc1_proj_input;
        buffer<bf16> mm_fc1_output_fc2_input;
        buffer<bf16> mm_fc2_output;

        buffer<bf16> merger_fc1_input;
        buffer<bf16> merger_fc1_output_fc2_input;
        buffer<bf16> merger_fc2_output;

        inline int round_up_to_multiple (int x, int multiple)
        {
            return ((x + multiple - 1) / multiple) * multiple;
        };
};
