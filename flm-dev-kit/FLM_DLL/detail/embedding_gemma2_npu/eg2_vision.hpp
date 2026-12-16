// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file eg2_vision.hpp
/// \brief embedding_gemma2_npu: the Gemma-4 vision tower (16 layers, hidden 768), its pooler and embed_vision
///        (768 -> 512). Ported from the gemma4e engine; the layers' linears run on the text engine's matmul (bfp16
///        weights and x, eg2_acc16.hpp), attention / patch embedding / pooling projection on their own xclbins, the
///        norms and rope on the host.
#pragma once
#include "typedef.hpp"
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/embedding_gemma2/embedding_gemma2_npu.hpp"
#include "eg2_tower_config.hpp"
#include "eg2_vattn.hpp"

struct eg2_launch;

namespace eg2_tower {

class EG2_VisionTower{

    public:

        ~EG2_VisionTower();
        void init_weights(SafeTensors &q4nx);
        /// mm: the text engine's matmul context (mm.xclbin), which runs the layers' linears; ll: its control-packet
        /// switches, with which the attention (switches mm_then_vattn, vattn_then_mm) is a guest in mm's context, else
        /// (nullptr, or no such switches) the attention keeps its own (vision_attn.xclbin)
        EG2_VisionTower(LM_Config config, npu_xclbin_manager *npu_instance, const eg2_tower_cfg& cfg, const std::string& xclbin_dir,
                        npu_app_manager* mm, eg2_launch* ll = nullptr);

        /// whether the attention runs in mm's context (the caller holds the array lock around encode(), eg2_launch.hpp)
        bool attn_guest() const { return guest; }

        /// \return [round_up(sum soft tokens, 512)][512] bf16; the first sum(num_soft_tokens_per_image) rows are the images'
        std::vector<bf16> encode(const eg2_image_payload_t& image_payload);
        void build_position_table(int seq_len_padded);
        std::vector<bf16> pos_table_rm_;   // [2][POSITION_EMBEDDING_SIZE][Padded hidden]: the position embedding rows the NPU product returns

        LM_Config config;
        npu_xclbin_manager *npu;
        eg2_tower_cfg cfg;

        unsigned int Padded_GEMMA4E_VISION_HIDDEN_SIZE;
        unsigned int Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE;
        unsigned int Padded_GEMMA4E_VISION_OUT_HIDDEN_SIZE;

        uint32_t MM_tile_M;
        uint32_t MM_tile_K;
        uint32_t MM_tile_N;

        uint32_t seq_len_pad_requirement_for_MM;
        uint32_t MM_ROW_SIZE = 4;
        uint32_t MM_COL_SIZE = 8;


        bool ENABLE_QKV_REORDER = false;
        // for MM runtime sequence
        uint32_t rtp_address = 4096; // offset right after stack size
        uint32_t rtp_sync_lock_id = 10; // the rtp sync lock
        bool ENABLE_AXI4 = true;
        bool IS_B_ROW_MAJOR = false;

        npu_app_manager* fla = nullptr;
        eg2_launch* ll = nullptr;
        bool guest = false;
        npu_app_manager* proj;
        npu_app_manager* proj_high_precision;

        // The attention (eg2_vattn.hpp): one app per image (its own sequence), the images' operands at their bases in
        // shared buffers. Rows past an image's L_valid stay zero while the lengths do not change.
        std::vector<npu_app> vattn_apps;
        std::vector<eg2_vattn::shape> vattn_shapes;
        std::vector<eg2_vattn::bases> vattn_bases;
        buffer<uint8_t> vattn_q, vattn_kv;
        buffer<bf16> vattn_o;
        npu_app patch_embedder_posisiton_embedding_dim_0_app;
        npu_app patch_embedder_posisiton_embedding_dim_1_app;
        npu_app patch_embedding_app;
        npu_app vision_to_language_input_projection_app;

        // The layers' linears (no biases, no clip ranges) on the matmul: qkv as one product of Dout QKV_N (q, k, v at
        // columns 0, H, 2 H), o and down of Dout OUT_N (H real columns), the GEGLU into the I hidden channels chained with
        // down in one submission, all with y as bfp16 x (act 6) that the host decodes into bf16.
        enum { MM_QKV, MM_O, MM_MLP };
        npu_app_manager* mm;
        npu_app mm_bo;
        uint32_t H = 0, I = 0, QKV_N = 0, OUT_N = 0;
        std::vector<buffer<uint8_t>> w_qkv, w_o, w_glu, w_down;   // per layer, w16 tiles
        std::map<std::tuple<int, uint32_t, uint32_t>, npu_app> mm_apps;   // (kind, first row, rows)
        uint32_t mm_rows = 0;                                     // rows the operands below hold
        uint32_t chunk_rows = 0;                                  // the layers' pipeline chunk (a multiple of 512; 0: two
                                                                  // chunks, the first the larger)
        buffer<uint8_t> mx, mq, my, mhid;                         // x (Din H), y as act 6 of qkv (Dout QKV_N) and of o / down
                                                                  // (Dout OUT_N), GEGLU channels
        npu_app& mm_app(int kind, uint32_t r0, uint32_t rows);
        int pre_seq_built_ = -1;                // padded sequence length the patch / position embedding sequences were built for
        std::vector<int> attn_seq_built_;       // per image lengths the attention sequences and operands were built for
        int final_proj_seq_built_ = -1;         // padded token count the final projection sequence was built for

        // The weights

        buffer<bf16> patch_embedder_position_embedding_table;
        buffer<bf16> patch_embd_weight;
        buffer<bf16> vision_to_language_input_projection_weight; // project into language hidden space,

        std::vector<bf16> hidden_state;
        std::vector<buffer<bf16>> q_norm_weight;
        std::vector<buffer<bf16>> k_norm_weight;
        std::vector<buffer<bf16>> post_o_norm_weight;
        std::vector<buffer<bf16>> post_ffn_norm_weight;
        std::vector<buffer<bf16>> layer_norm_1_weight;
        std::vector<buffer<bf16>> layer_norm_2_weight;

        inline int round_up_to_multiple (int x, int multiple)
        {
            return ((x + multiple - 1) / multiple) * multiple;
        };
};

} // namespace eg2_tower
