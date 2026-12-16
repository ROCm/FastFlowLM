// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file eg2_audio.hpp
/// \brief embedding_gemma2_npu: the Gemma-4 audio tower (12-layer conformer, hidden 1024, output 1536) and embed_audio
///        (1536 -> 512). Ported from the gemma4e engine; the layers' linears run on the text engine's matmul (bfp16
///        weights and x, eg2_acc16.hpp), the subsample and output projections on vision_mm(_high_precision).xclbin, the
///        attention, the depthwise conv and the norms on the host.
#pragma once
#include <map>
#include <tuple>
#include <string>
#include <utility>
#include <vector>
#include "typedef.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/embedding_gemma2/embedding_gemma2_npu.hpp"
#include "eg2_tower_config.hpp"

namespace eg2_tower {

class EG2_AudioTower{
    public:
        ~EG2_AudioTower();
        void init_weights(SafeTensors &q4nx);
        /// mm: the text engine's matmul context (mm.xclbin), which runs the layers' linears
        EG2_AudioTower(LM_Config config, npu_xclbin_manager *npu_instance, const eg2_tower_cfg& cfg, const std::string& xclbin_dir,
                       npu_app_manager* mm);

        /// \return [round_up(sum frames, 512)][512] bf16: clip i's rows start at last_start_per_audio[i], last_seq_len_per_audio[i] of them
        std::vector<bf16> encode(const eg2_audio_payload_t& audio_payload);
        std::vector<int> last_seq_len_per_audio;    // frames after the two stride-2 convolutions, per clip of the last encode
        std::vector<int> last_start_per_audio;

        LM_Config config;
        npu_xclbin_manager *npu;
        eg2_tower_cfg cfg;

        uint32_t MM_tile_M;
        uint32_t MM_tile_K;
        uint32_t MM_tile_N;

        float Gemma4E_Audio_residual_weight;
        float Gemma4E_Audio_q_scale;
        float Gemma4E_Audio_k_scale;
        int Gemma4E_Audio_attention_head_dim;
        int Gemma4E_Audio_padded_requirement_for_conv1d;

        uint32_t seq_len_pad_requirement_for_MM;
        uint32_t MM_ROW_SIZE = 4;
        uint32_t MM_COL_SIZE = 8;

        unsigned int Padded_GEMMA4E_Audio_HIDDEN_SIZE;
        unsigned int Padded_Gemma4E_Audio_Multimodal_Output_SIZE;

        inline int round_up_to_multiple (int x, int multiple)
        {
            return ((x + multiple - 1) / multiple) * multiple;
        };

        // no reorder for MM
        bool ENABLE_QKV_REORDER = false;

        // for MM runtime sequence
        uint32_t rtp_address = 4096; // offset right after stack size
        uint32_t rtp_sync_lock_id = 10; // the rtp sync lock
        bool ENABLE_AXI4 = true;
        bool IS_B_ROW_MAJOR = false;

        // The subsample projection, pre_encode and embed_audio (the apps below hold their weights): per padded row
        // count, their sequences and operands
        npu_app_manager *proj;
        npu_app_manager *proj_high_precision;
        npu_app sub_sampleConvProjection_app;
        npu_app audio_pre_encode_proj_app;
        npu_app audio_to_language_proj_app;
        struct io_set {
            npu_app ss, pre, lang;
            buffer<bf16> ss_in, ss_out, pre_in, pre_out, lang_in, lang_out;
        };
        std::map<uint32_t, io_set> io_sets;
        io_set& io(uint32_t rows);

        // The layers' linears on the matmul, y as bfp16 x (act 6) that the host decodes: q, k, v as one product of Dout
        // 3 H (their input clip ranges are equal), o and conv pw2 of H, conv pw1 of 2 H, and each FFN's up (act 7: its
        // output clip, SiLU and down's input clip in the core) chained with down in one submission. The other clips,
        // the norms and the residuals are the host passes between the products, over groups of 8 rows.
        enum { MM_QKV, MM_HH, MM_PW1, MM_FFN };   // MM_FFN + 2 layer + ffn: the clip ranges are in the sequence
        struct clip { float in_lo, in_hi, out_lo, out_hi; };
        struct layer_w {
            buffer<uint8_t> qkv, o, pw1, pw2, up[2], down[2];          // w16 tiles
            clip c_q, c_k, c_v, c_o, c_pw1, c_pw2, c_up[2], c_down[2];
            buffer<bf16> ffn_norm[2], ffn_post_norm[2];                // the post norms times residual_weight
            buffer<bf16> attn_pre_norm, attn_post_norm, conv_norm, norm_conv, norm2;
            buffer<bf16> per_dim_scale;                                 // softplus(per_dim_scale) times q_scale
            buffer<bf16> conv_dw;
            std::vector<bf16> rel_keys;                                 // [num_positions][H]: position embedding x k_rel^T
        };
        int num_positions = 0;
        std::vector<layer_w> layers;
        npu_app_manager* mm;
        npu_app mm_bo;
        uint32_t H = 0, I = 0;
        std::map<std::tuple<int, uint32_t, uint32_t>, npu_app> mm_apps;   // (kind, first row, rows): a pipeline chunk's
        npu_app& mm_app(int kind, uint32_t r0, uint32_t rows);
        uint32_t mm_rows = 0;                                     // rows the operands below hold
        buffer<uint8_t> mx, my, mhid;                             // x (Din H); y (act 6, Dout up to 3 H: a chunk's
                                                                  // in x_bytes(chunk rows, 3 H) of its own); FFN hidden channels

        // host operands: the residual stream, q / k / v / attention output [rows][H], the conv's input (per clip
        // padded_requirement zero rows, then its frames) and output
        std::vector<bf16> hidden_state, qb, kb, vb, ob, conv_in, conv_out;

        /// the subsample convolutions with their norms, channels last, into the projection's input rows (frames of clip i
        /// from row start[i])
        void subsample(const eg2_audio_payload_t& p, const std::vector<int>& start, bf16* out, int threads);
        std::vector<float> ss_w0, ss_w1, ss_n0, ss_n1;   // conv0 [kh][kw][C0], conv1 [ic][kh][kw][C1], their norms

        // the weights
        buffer<bf16> audio_embedding_projection_weight;

        buffer<bf16> audio_pre_encode_weight;
        buffer<bf16> audio_to_language_projection_weight;
};

} // namespace eg2_tower
