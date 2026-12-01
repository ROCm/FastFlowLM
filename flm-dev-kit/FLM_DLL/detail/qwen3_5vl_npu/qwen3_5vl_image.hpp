// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#pragma once
#include "typedef.hpp"
#include <string>
#include <vector>
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/qwen3_5vl/qwen3_5vl_npu.hpp"
#include "vision/conv3dPatchEmbedding.hpp"
#include "vision/rot_pos_emb.hpp"
#include "vision/norm.hpp"
#include "qwen3_5vl_launch.hpp"

class Qwen3_5VLImageEncoder{

    public:

        ~Qwen3_5VLImageEncoder();
        void init_weights(SafeTensors &q4nx);
        Qwen3_5VLImageEncoder(LM_Config config, npu_xclbin_manager *npu_instance, qwen3_5vl_npu* parent_npu_ptr);

        std::vector<std::vector<bf16>> encode(  void* image_payload_ptr);

        LM_Config config;
        npu_xclbin_manager *npu;
        qwen3_5vl_npu* parent_npu_ptr;

        unsigned int QWEN3_5_VISION_EMBED_DIM;
        unsigned int QWEN3_5_VISION_NUM_HEADS;
        unsigned int QWEN3_5_VISION_HEAD_DIM;
        unsigned int _QWEN3_5_VISION_HIDDEN_SIZE;
        unsigned int _QWEN3_5_VISION_MLP_INTERMEDIATE_SIZE;
        unsigned int QWEN3_5_VISION_NUM_POSITION_EMBEDDINGS;
        unsigned int QWEN3_5_VISION_NUM_LAYERS;
        float QWEN3_5_VISION_LAYER_NORM_EPSILON;
        unsigned int _QWEN3_5_MERGER_HIDDEN_SIZE;
        unsigned int _QWEN3_5_VISION_OUT_HIDDEN_SIZE;

        unsigned int Padded_QWEN3_5_VISION_HIDDEN_SIZE;
        unsigned int Padded_QWEN3_5_VISION_MLP_INTERMEDIATE_SIZE;
        unsigned int Padded_QWEN3_5_MERGER_HIDDEN_SIZE;
        unsigned int Padded_QWEN3_5_VISION_OUT_HIDDEN_SIZE;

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

        // IF true, reorder qkv from L_Seq x (3*QWEN3_5_VISION_NUM_HEADS*QWEN3_VISION_HEAD_DIM) row major ->
        // [ 3, QWEN3_5_VISION_NUM_HEADS, L_Seq ,QWEN3_VISION_HEAD_DIM]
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
        // the attention as a guest in proj's context (qwen3_5vl_launch.hpp); vll.ready says so, fla is then proj
        qwen3_5vl_launch vll{{"cold_mm", "mm_then_attn", "attn_then_mm"}, "QWEN35_VISION"};

        // define the necessary bitstream no
        npu_app flash_attention_app;
        npu_app qkv_projection_app;
        npu_app o_projection_app;
        npu_app mlp_fc1_app;
        npu_app mlp_fc2_app;

        npu_app merger_fc1_app;
        npu_app merger_fc2_app;

        // The patch embedding (a conv3d whose kernel covers the whole patch, so a GEMM over the flattened patches)
        // as one more vision mm on the 4B; QWEN35_VIS_PATCH_HOST=1 (and the host path) keep the host conv
        bool patch_npu = false;
        size_t patch_k = 0; // the patch volume padded to the mm tile K
        npu_app patch_embed_app;
        buffer<bf16> patch_embed_npu_weight; // bias, then the [embed dim, patch volume] weight (vis_acc16: pack_w16)
        buffer<bf16> patch_embed_input;
        buffer<bf16> patch_embed_output;

        // threads of the row-parallel host stages (pos add, layer norms, RoPE, residual adds): 8 on the 4B
        int vis_threads = 4;

        // vision_mm_acc16.xclbin (qwen3_5vl_acc16.hpp, VISION): the vision linears with bf16 partial sums between
        // 256-k slices; their weight bos then hold pack_w16's bytes (weights and bias) and the apps take (y, x, w).
        // QWEN35_VIS_NO_BF16ACC=1 keeps vision_mm.xclbin
        bool vis_acc16 = false;
        buffer<bf16> load_w16(SafeTensors& q4nx, npu_app& app, const std::string& name, uint32_t Din, uint32_t Dout);
        void gen_mm(npu_app& app, uint32_t rows, uint32_t Din, uint32_t Dout, bool gelu, bool qkv = false);
        void mm(npu_app& app, buffer<bf16>& x, buffer<bf16>& w, buffer<bf16>& y) {
            if (vis_acc16) app(y, x, w);
            else app(x, w, y);
        }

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

        // Host path: weights are synced once at load, sequences and activation bos are kept while the padded lengths
        // repeat, position tables while the grids repeat, and only the rows the host touches are synced.
        // QWEN35_VIS_HOST_V1=1 (and HRX, which syncs whole buffers) keeps the per-encode setup.
        bool host_v1 = false;
        int cached_seq_len_padded = -1;
        int cached_merger_seq_len_padded = -1;
        std::vector<std::vector<int32_t>> cached_grid_thw;
        std::vector<bf16> cached_pos_embeds;
        std::vector<float> cached_cos_emb;
        std::vector<float> cached_sin_emb;

        size_t patch_volume() const {
            return (size_t)3 * parent_npu_ptr->QWEN3_5_TEMPORAL_PATCH_SIZE * parent_npu_ptr->QWEN3_5_PATCH_SIZE * parent_npu_ptr->QWEN3_5_PATCH_SIZE;
        }

        inline int round_up_to_multiple (int x, int multiple)
        {
            return ((x + multiple - 1) / multiple) * multiple;
        };
};
