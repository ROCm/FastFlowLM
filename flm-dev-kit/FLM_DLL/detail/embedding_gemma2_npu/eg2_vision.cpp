// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "flm_override.hpp"
#include "eg2_vision.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include "utils/debug_utils.hpp"
#include "utils/utils.hpp"

#include "eg2_tower_ops.hpp"
#include "eg2_mm_sequence.hpp"
#include "eg2_rot_pos_emb.hpp"
#include "eg2_vision_attn_seq.hpp"
#include "eg2_host.hpp"

namespace eg2_tower {

EG2_VisionTower::~EG2_VisionTower()
{
}

EG2_VisionTower::EG2_VisionTower(LM_Config config, npu_xclbin_manager *npu_instance, const eg2_tower_cfg& cfg, const std::string& xclbin_dir)
    : config(config), npu(npu_instance), cfg(cfg)
{
    MM_tile_M = cfg.MM_tile_M;
    MM_tile_K = cfg.MM_tile_K;
    MM_tile_N = cfg.MM_tile_N;
    seq_len_pad_requirement_for_MM = MM_ROW_SIZE*MM_tile_M;
    assert( MM_tile_K % MM_tile_N == 0); // we need this for the way we generate the sequence, because k and N is interchangable at MLP (gate-down)

    Padded_GEMMA4E_VISION_HIDDEN_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_HIDDEN_SIZE, MM_tile_K);
    Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_INTERMEDIATE_SIZE, MM_tile_K);
    Padded_GEMMA4E_VISION_OUT_HIDDEN_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE, MM_tile_K);

    this->fla = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_attn.xclbin"));
    this->proj = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm.xclbin"));
    this->proj_high_precision = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm_high_precision.xclbin"));

    this->flash_attention_app = this->fla->create_app();
    this->patch_embedder_posisiton_embedding_dim_0_app = this->proj->create_app();//this->proj->create_app(); //TODO: this might not needeD?
    this->patch_embedder_posisiton_embedding_dim_1_app = this->proj->create_app();//this->proj->create_app();
    this->patch_embedding_app                          = this->proj_high_precision->create_app();//this->proj->create_app();
    this->q_proj_app = this->proj->create_app();
    this->k_proj_app = this->proj->create_app();
    this->v_proj_app = this->proj->create_app();
    this->o_proj_app = this->proj->create_app();
    this->gate_proj_app = this->proj->create_app();
    this->up_proj_app = this->proj->create_app();
    this->down_proj_app = this->proj->create_app();

    this->vision_to_language_input_projection_app = this->proj->create_app();

    for (int layer = 0; layer < cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS; layer++){
        this->q_proj_apps.push_back(this->proj->create_app());
        this->k_proj_apps.push_back(this->proj->create_app());
        this->v_proj_apps.push_back(this->proj->create_app());
        this->o_proj_apps.push_back(this->proj->create_app());
        this->gate_proj_apps.push_back(this->proj->create_app());
        this->up_proj_apps.push_back(this->proj->create_app());
        this->down_proj_apps.push_back(this->proj->create_app());
    }
    for (int op = 0; op < 7; op++){
        this->proj_seq_len_built[op].assign(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS, -1);
    }

    // // attempting to read the info that vision model needs from config.sub("vision_config")

    q_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    k_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    v_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    o_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    gate_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    up_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    down_proj_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    q_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    k_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    post_o_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    post_ffn_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    layer_norm_1_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    layer_norm_2_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
}
void EG2_VisionTower::init_weights(SafeTensors &q4nx){
    this->use_clips = q4nx.has_tensor("model.vision.0.vision_attn.q_input_min");

    {

        buffer<bf16> temp_buffer;

        q4nx.load_weights(temp_buffer,"model.vision.patch_embedder.position_embedding_table" );
        this->patch_embedder_position_embedding_table = this->patch_embedder_posisiton_embedding_dim_0_app.create_bo_buffer<bf16>(
            temp_buffer.size()
        );
        memcpy(this->patch_embedder_position_embedding_table.data(), temp_buffer.data(), temp_buffer.size()*sizeof(bf16));
    }
    {
        buffer<bf16> temp_buffer;
        q4nx.load_weights(temp_buffer,"model.vision.patch_embd.weight" );
        this->patch_embd_weight = this->patch_embedding_app.create_bo_buffer<bf16>(
            temp_buffer.size()
        );
        memcpy(this->patch_embd_weight.data(), temp_buffer.data(), temp_buffer.size()*sizeof(bf16));
    }
    {
        buffer<bf16> temp_buffer;
        q4nx.load_weights(temp_buffer,"model.vision.embedding_projection.weight" );
        this->vision_to_language_input_projection_weight = this->vision_to_language_input_projection_app.create_bo_buffer<bf16>(
            temp_buffer.size()
        );
        memcpy(this->vision_to_language_input_projection_weight.data(), temp_buffer.data(), temp_buffer.size()*sizeof(bf16));
    }

    for(int layer_id=0; layer_id < cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS; layer_id++){

        this->q_proj_weight[layer_id] = this->q_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->q_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".vision_attn.q_proj.weight"
        );

        this->k_proj_weight[layer_id] = this->k_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->k_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".vision_attn.k_proj.weight"
        );
        this->v_proj_weight[layer_id] = this->v_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->v_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".vision_attn.v_proj.weight"
        );
        this->o_proj_weight[layer_id] = this->o_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->o_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".vision_attn.out_proj.weight"
        );
        this->gate_proj_weight[layer_id] = this->gate_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE
        );
        q4nx.load_weights(this->gate_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".ffn.gate_proj.weight"
        );
        this->up_proj_weight[layer_id] = this->up_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_HIDDEN_SIZE*Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE
        );
        q4nx.load_weights(this->up_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".ffn.up_proj.weight"
        );
        this->down_proj_weight[layer_id] = this->down_proj_app.create_bo_buffer<bf16>(
            (size_t)Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE*Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->down_proj_weight[layer_id],
          "model.vision."+std::to_string(layer_id)+".ffn.down_proj.weight"
        );

        // load all norm weights
        q4nx.load_weights(
            this->q_norm_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".vision_attn.q_norm.weight"
        );
        q4nx.load_weights(
            this->k_norm_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".vision_attn.k_norm.weight"
        );
        q4nx.load_weights(
            this->post_o_norm_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".post_attn_norm.weight"
        );
        q4nx.load_weights(
            this->post_ffn_norm_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".ffn_post_norm.weight"
        );
        q4nx.load_weights(
            this->layer_norm_1_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".norm1.weight"
        );
        q4nx.load_weights(
            this->layer_norm_2_weight[layer_id],
            "model.vision."+std::to_string(layer_id)+".norm2.weight"
        );

        // the clip ranges of the clipped linears, when the package has them (gemma4-it e4b); embeddinggemma-2's vision
        // tower has use_clipped_linears false and ships none, so its linears run unclamped
        if (this->use_clips) {
            const std::string p = "model.vision." + std::to_string(layer_id) + ".";
            auto scalar = [&](const std::string& name, std::vector<bf16>& dst) {
                buffer<bf16> v;
                q4nx.load_weights(v, p + name);
                assert(v.size() == 1);
                dst.push_back(v[0]);
            };
            scalar("vision_attn.q_input_min", this->input_q_min);   scalar("vision_attn.q_input_max", this->input_q_max);
            scalar("vision_attn.q_output_min", this->output_q_min); scalar("vision_attn.q_output_max", this->output_q_max);
            scalar("vision_attn.k_input_min", this->input_k_min);   scalar("vision_attn.k_input_max", this->input_k_max);
            scalar("vision_attn.k_output_min", this->output_k_min); scalar("vision_attn.k_output_max", this->output_k_max);
            scalar("vision_attn.v_input_min", this->input_v_min);   scalar("vision_attn.v_input_max", this->input_v_max);
            scalar("vision_attn.v_output_min", this->output_v_min); scalar("vision_attn.v_output_max", this->output_v_max);
            scalar("attn_out_input_min", this->input_o_min);        scalar("attn_out_input_max", this->input_o_max);
            scalar("attn_out_output_min", this->output_o_min);      scalar("attn_out_output_max", this->output_o_max);
            scalar("ffn.gate_input_min", this->input_gate_min);     scalar("ffn.gate_input_max", this->input_gate_max);
            scalar("ffn.gate_output_min", this->output_gate_min);   scalar("ffn.gate_output_max", this->output_gate_max);
            scalar("ffn.up_input_min", this->input_up_min);         scalar("ffn.up_input_max", this->input_up_max);
            scalar("ffn.up_output_min", this->output_up_min);       scalar("ffn.up_output_max", this->output_up_max);
            scalar("ffn.down_input_min", this->input_down_min);     scalar("ffn.down_input_max", this->input_down_max);
            scalar("ffn.down_output_min", this->output_down_min);   scalar("ffn.down_output_max", this->output_down_max);
        }
    }

    DEBUG_BLOCK(1,
    std::cout << "[DBG] EG2_VisionTower::init_weights finished" << std::endl;
    );
}

// Clip ranges of the clipped linears. Without them (use_clipped_linears false) the inputs are copied unchanged and the
// NPU output clamp is disabled, with the same wide range the unclamped products of this file pass.
static float clip_out_min(const std::vector<bf16>& v, int layer) { return v.empty() ? -10000.0f : (float)v[layer]; }
static float clip_out_max(const std::vector<bf16>& v, int layer) { return v.empty() ? 1000000.0f : (float)v[layer]; }
static void clamp_or_copy(bool use_clips, const bf16* in, bf16* out, const std::vector<bf16>& lo, const std::vector<bf16>& hi,
                          int layer, size_t n) {
    if (use_clips) simd_clamp(in, out, lo[layer], hi[layer], n);
    else memcpy(out, in, n * sizeof(bf16));
}

// FLM_EG2_NO_VISION_CACHE=1 rebuilds every command sequence for every image (the behaviour before the per-layer apps)
static const bool kNoVisionCache = []{ const char* e = std::getenv("FLM_EG2_NO_VISION_CACHE"); return e && e[0] == '1'; }();

// The position embedding is a one-hot matrix product on the NPU: an x and a y one-hot row per token against the position table. A
// token's result depends only on its own table rows, so each of the table's rows is pushed through the same NPU path once (batches of
// one image's padded length) and kept in host memory, bit for bit what the product returns; images then just gather rows.
void EG2_VisionTower::build_position_table(int seq_len_padded){
    const size_t POS = cfg.GEMMA4E_POSITION_EMBEDDING_SIZE;
    const size_t H = Padded_GEMMA4E_VISION_HIDDEN_SIZE;
    buffer<bf16> one_shot_buffer = patch_embedder_posisiton_embedding_dim_0_app.create_bo_buffer<bf16>((size_t)seq_len_padded * 2 * POS);
    buffer<bf16> position_embedding_table_output = patch_embedder_posisiton_embedding_dim_0_app.create_bo_buffer<bf16>((size_t)seq_len_padded * 2 * H);
    bf16* one_shot_x = one_shot_buffer.data();
    bf16* one_shot_y = one_shot_x + (size_t)seq_len_padded * POS;
    const bf16* out_x = position_embedding_table_output.data();
    const bf16* out_y = out_x + (size_t)seq_len_padded * H;
    std::vector<bf16> table(2 * POS * H);
    for (size_t base = 0; base < POS; base += seq_len_padded){
        const size_t rows = std::min<size_t>(seq_len_padded, POS - base);
        memset(one_shot_buffer.data(), 0, one_shot_buffer.size() * sizeof(bf16));
        for (size_t t = 0; t < rows; t++){
            one_shot_x[t * POS + base + t] = 1.0f;
            one_shot_y[t * POS + base + t] = 1.0f;
        }
        one_shot_buffer.sync_to_device();
        patch_embedder_position_embedding_table.sync_to_device();
        FLM_OVERRIDE(vision_pos_embed_dim0, patch_embedder_posisiton_embedding_dim_0_app(one_shot_buffer, patch_embedder_position_embedding_table, position_embedding_table_output));
        position_embedding_table_output.sync_from_device();
        FLM_OVERRIDE(vision_pos_embed_dim1, patch_embedder_posisiton_embedding_dim_1_app(one_shot_buffer, patch_embedder_position_embedding_table, position_embedding_table_output));
        position_embedding_table_output.sync_from_device();
        memcpy(table.data() + base * H, out_x, rows * H * sizeof(bf16));
        memcpy(table.data() + (POS + base) * H, out_y, rows * H * sizeof(bf16));
    }
    this->pos_table_rm_ = std::move(table);
}

std::vector<bf16> EG2_VisionTower::encode(const eg2_image_payload_t& image_payload)
{
    eg2_host::stage_timer prof;   // EMBEDDING_GEMMA2_PROFILE=1: per-stage ms of this image batch
    // sanity checkst
    for(int i = 0; i < image_payload.num_images; i++){
        assert( image_payload.image_patch__element_per_patch[i].second  == cfg.GEMMA4E_VISION_HIDDEN_SIZE);
    }

    std::vector<int> seq_len_per_image; // unpadded seq_len per image
    std::vector<int> start_seq_len_index_per_image; // the start index in the sequence for each image1

    int seq_len = 0;
    int seq_len_of_last_image = 0;
    for(auto image_valid_patch: image_payload.valid_patch_size_per_image ){
        seq_len += image_valid_patch;
        seq_len_of_last_image = image_valid_patch;
        seq_len_per_image.push_back(image_valid_patch);

        start_seq_len_index_per_image.push_back(seq_len - image_valid_patch); // cumulative offset before this image
    }

    int seq_len_padded = round_up_to_multiple(seq_len_of_last_image , vision_L_padded_requirement_for_attention) - seq_len_of_last_image;
    seq_len_padded  += seq_len;
    seq_len_padded = round_up_to_multiple(seq_len_padded, seq_len_pad_requirement_for_MM);

    assert(cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE % MM_tile_K == 0);
    assert(cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE % MM_tile_N == 0);

    DEBUG_BLOCK(1,
    std::cout <<"seq_len_pad_requirement_for_MM is " << seq_len_pad_requirement_for_MM << std::endl;
    )
    buffer<bf16> patch_emb_input = patch_embedding_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded *this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> patch_emb_output = patch_embedding_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> q_projection_input= q_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> k_projection_input = k_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> v_projection_input = v_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> q_projection_output= q_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> k_projection_output = k_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> v_projection_output = v_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> attention_output = this->flash_attention_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> o_projection_output = o_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> gate_input = gate_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> up_input = up_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> gate_output = gate_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE
    );
    buffer<bf16> up_output = up_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE
    );
    buffer<bf16> down_output = down_proj_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    //     // memset the buffer to zero

    {

        uint32_t ADD_BIAS = false;// no bias at all for all the mm
        if (kNoVisionCache || this->pre_seq_built_ != seq_len_padded) {
        generate_mm_sequence<bf16, bf16>(*this->patch_embedding_app.seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                ADD_BIAS, 0,
                0,  -10000.0, 1000000.0, // do not clamp on output
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
        );
        }

        if (kNoVisionCache || this->pre_seq_built_ != seq_len_padded) {
        generate_mm_sequence<bf16, bf16>(*this->patch_embedder_posisiton_embedding_dim_0_app.seq(),
                    seq_len_padded, cfg.GEMMA4E_POSITION_EMBEDDING_SIZE   ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                    MM_tile_M,MM_tile_K,MM_tile_N,
                    8,8,8,
                    rtp_address, rtp_sync_lock_id,
                    MM_ROW_SIZE,MM_COL_SIZE,
                    0,0,0,
                    IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                    ADD_BIAS, 0,
                    0,  -10000.0, 1000000.0, // do not clamp on output
                    ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
        );
        }

        if (kNoVisionCache || this->pre_seq_built_ != seq_len_padded) {
        generate_mm_sequence<bf16, bf16>(*this->patch_embedder_posisiton_embedding_dim_1_app.seq(),
                    seq_len_padded, cfg.GEMMA4E_POSITION_EMBEDDING_SIZE   ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                    MM_tile_M,MM_tile_K,MM_tile_N,
                    8,8,8,
                    rtp_address, rtp_sync_lock_id,
                    MM_ROW_SIZE,MM_COL_SIZE,

                    seq_len_padded* cfg.GEMMA4E_POSITION_EMBEDDING_SIZE,
                    cfg.GEMMA4E_POSITION_EMBEDDING_SIZE* Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                    seq_len_padded* Padded_GEMMA4E_VISION_HIDDEN_SIZE,

                    IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                    ADD_BIAS, 0,
                    0,  -10000.0, 1000000.0, // do not clamp on output
                    ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
        );
        this->pre_seq_built_ = seq_len_padded;
        }

        if (kNoVisionCache || this->attn_seq_built_ != seq_len_per_image) {
        gen_mha_vision_attention(

            this->flash_attention_app.seq(),
            seq_len_per_image,
            vision_L_padded_requirement_for_attention,
            vision_S_padded_requirement_for_attention,
            vision_num_of_columns,
            vision_num_of_rows,
            vision_CU_mode,
            vision_LQ_per_CT,
            vision_LK_per_CT,
            vision_LQ_internal,
            vision_LK_internal,
            ENABLE_QKV_REORDER,
            cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            this->Padded_GEMMA4E_VISION_HIDDEN_SIZE,
            cfg.GEMMA4E_VISION_HEAD_DIM,
            cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS

        );
        this->attn_seq_built_ = seq_len_per_image;
        }
    }

    // now, apply the    pixel_values = 2 * (pixel_values - 0.5) to all valye in patch_emb_input
    memset(patch_emb_input.data(), 0, patch_emb_input.size() * sizeof(bf16));
    for(int i = 0; i < image_payload.num_images; i++){
        const bf16* raw_pixel_values_ptr = image_payload.pixel_values[i].data();
        bf16* patch_emb_input_ptr = patch_emb_input.data() + ((size_t)start_seq_len_index_per_image[i] * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
        const int hidden = cfg.GEMMA4E_VISION_HIDDEN_SIZE;
        #pragma omp parallel for num_threads(8) schedule(static)
        for(int l = 0; l < seq_len_per_image[i]; l++){
            for(int d = 0; d < hidden; d++){
                float pixel_value = (float)raw_pixel_values_ptr[(size_t)l*hidden + d];
                pixel_value = 2.0f * (pixel_value - 0.5f);
                patch_emb_input_ptr[(size_t)l*Padded_GEMMA4E_VISION_HIDDEN_SIZE + d] = (bf16)pixel_value;
            }
        }
    }

    patch_emb_input.sync_to_device();

    DEBUG_BLOCK(1,
    std::cout << "model.vision.patch_embd.weight size: " << patch_embd_weight.size() << std::endl;
    )

    patch_emb_input.sync_to_device();
    patch_embd_weight.sync_to_device();
    FLM_OVERRIDE(vision_patch_embed, patch_embedding_app(patch_emb_input,patch_embd_weight, patch_emb_output  ));
    patch_emb_output.sync_from_device();
    prof.tick("patch");

    {
        // now the _position_embeddings

        ///torch.Size([3, 2, 2520, 10240])
        // The position embedding rows come from a table kept in host memory (built once, see build_position_table).
        if (this->pos_table_rm_.empty()) this->build_position_table(seq_len_padded);
    }

    // now, compare with the python reference

    hidden_state.resize((size_t)seq_len_padded * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
    memset(hidden_state.data(), 0, hidden_state.size() * sizeof(bf16));

    // now, we sum the two dim
    //TODO: use avx512 for it later

    {

        // hidden = x position row + y position row + patch embedding, per token (same expression as before, rows in parallel)
        const size_t H = Padded_GEMMA4E_VISION_HIDDEN_SIZE;
        const size_t POS = cfg.GEMMA4E_POSITION_EMBEDDING_SIZE;
        const bf16* table_x = this->pos_table_rm_.data();
        const bf16* table_y = this->pos_table_rm_.data() + POS * H;
        for(int img = 0; img < image_payload.num_images; img++){
            const int first = start_seq_len_index_per_image[img];
            const auto& grid = image_payload.image_grid_pairs_per_image[img];
            #pragma omp parallel for num_threads(8) schedule(static)
            for(int t = 0; t < seq_len_per_image[img]; t++){
                const bf16* px = table_x + (size_t)grid[t*2] * H;
                const bf16* py = table_y + (size_t)grid[t*2 + 1] * H;
                const bf16* pe = patch_emb_output.data() + (size_t)(first + t) * H;
                bf16* dst = hidden_state.data() + (size_t)(first + t) * H;
                for(size_t d = 0; d < H; d++){
                    dst[d] = px[d] + py[d] + pe[d];
                }
            }
        }
    }

    // generate the rope,
    std::vector<bf16> cos_emb;
    std::vector<bf16> sin_emb;

    generate_gemma4_vision_rotary_pos_emb(
        image_payload.image_grid_pairs_per_image,
        seq_len_per_image,
        start_seq_len_index_per_image,
        seq_len_padded,
        (int)cfg.GEMMA4E_VISION_HEAD_DIM,
        cfg.GEMMA4E_ROPE_THETA,
        1.0f,  // attention_scaling = 1.0
        cos_emb,
        sin_emb
    );

    prof.tick("pos_rope");
    residual_buffer.resize((size_t)seq_len_padded * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
    memset(residual_buffer.data(), 0, residual_buffer.size() * sizeof(bf16));
    //TODO: FIXME:
    for(int layer_idx = 0; layer_idx < cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS; layer_idx++){
        memcpy(residual_buffer.data(), hidden_state.data(), (size_t)seq_len* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16));

        // first, comparew with f"Gemma4VisionEncoderLayer_{layer_idx}_initial_hidden_states"]

        // do the first RMS norm on hidden_states

        simd_rms_norm(
            hidden_state.data(),
            this->layer_norm_1_weight[layer_idx].data(),
            hidden_state.data(),
            seq_len, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            seq_len_padded, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );
        // compare with "Gemma4VisionEncoderLayer_{layer_idx}_initial_hidden_states" in the reference for the result

        if (kNoVisionCache || this->proj_seq_len_built[0][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->q_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 0,
                use_clips ? 1 : 0, clip_out_min(this->output_q_min, layer_idx), clip_out_max(this->output_q_max, layer_idx), // clamp output to quantization range for q_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[0][layer_idx] = (int)seq_len_padded; }

            clamp_or_copy(use_clips, hidden_state.data(), q_projection_input.data(), this->input_q_min, this->input_q_max, layer_idx,
                          (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
            memset(q_projection_input.data() + seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE, 0, (size_t)(seq_len_padded - seq_len)* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16));
            q_projection_input.sync_to_device();

        auto q_proj_run = FLM_OVERRIDE(vision_q_proj, this->q_proj_apps[layer_idx].create_run(
            q_projection_input, q_proj_weight[layer_idx], q_projection_output
        ), layer_idx);

        q_projection_input.sync_to_device();
        prof.tick("host");
        this->q_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        q_proj_run.start();

        if (kNoVisionCache || this->proj_seq_len_built[1][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->k_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 0,
                use_clips ? 1 : 0, clip_out_min(this->output_k_min, layer_idx), clip_out_max(this->output_k_max, layer_idx), // clamp output to quantization range for k_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[1][layer_idx] = (int)seq_len_padded; }
            clamp_or_copy(use_clips, hidden_state.data(), k_projection_input.data(), this->input_k_min, this->input_k_max, layer_idx,
                          (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
            memset(k_projection_input.data() + seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE, 0, (size_t)(seq_len_padded - seq_len)* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16));
            k_projection_input.sync_to_device();

        flm::npu::wait_for_completion(q_proj_run, "Gemma4 vision Q projection");
        q_projection_output.sync_from_device();

        k_projection_input.sync_to_device();
        prof.tick("host");
        this->k_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        auto k_proj_run = FLM_OVERRIDE(vision_k_proj, this->k_proj_apps[layer_idx].create_run(
            k_projection_input, k_proj_weight[layer_idx], k_projection_output
        ), layer_idx);
        k_proj_run.start();

        if (kNoVisionCache || this->proj_seq_len_built[2][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->v_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 0,
                use_clips ? 1 : 0, clip_out_min(this->output_v_min, layer_idx), clip_out_max(this->output_v_max, layer_idx), // clamp output to quantization range for v_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[2][layer_idx] = (int)seq_len_padded; }
            clamp_or_copy(use_clips, hidden_state.data(), v_projection_input.data(), this->input_v_min, this->input_v_max, layer_idx,
                          (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
            memset(v_projection_input.data() + seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE, 0, (size_t)(seq_len_padded - seq_len)* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16));
            v_projection_input.sync_to_device();

        flm::npu::wait_for_completion(k_proj_run, "Gemma4 vision K projection");
        prof.tick("npu_qk");
        k_projection_output.sync_from_device();

        v_projection_input.sync_to_device();
        prof.tick("host");
        this->v_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        auto v_proj_run = FLM_OVERRIDE(vision_v_proj, this->v_proj_apps[layer_idx].create_run(
            v_projection_input, v_proj_weight[layer_idx], v_projection_output
        ), layer_idx);
        v_proj_run.start();
            // apply norm for q, and k
            simd_rms_norm(
                q_projection_output.data(),
                this->q_norm_weight[layer_idx].data(),
                q_projection_output.data(),
                (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM,
                (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM
            );
            apply_multidimensional_rope(
                q_projection_output.data(), cos_emb.data(), sin_emb.data(),
                seq_len, cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS, cfg.GEMMA4E_VISION_HEAD_DIM);
            q_projection_output.sync_to_device();
            simd_rms_norm(
                k_projection_output.data(),
                this->k_norm_weight[layer_idx].data(),
                k_projection_output.data(),
                (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM,
                (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM
            );

            apply_multidimensional_rope(
                k_projection_output.data(), cos_emb.data(), sin_emb.data(),
                seq_len, cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS, cfg.GEMMA4E_VISION_HEAD_DIM);
            k_projection_output.sync_to_device();

        flm::npu::wait_for_completion(v_proj_run, "Gemma4 vision V projection");
        prof.tick("npu_v");
        v_projection_output.sync_from_device();

        // apply norm for v
        simd_rms_norm(
            v_projection_output.data(),
            v_projection_output.data(),
            (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM,
            (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM
        );
        v_projection_output.sync_to_device();

        auto attention_run = FLM_OVERRIDE(vision_attn_core, this->flash_attention_app.create_run(
            attention_output, q_projection_output, k_projection_output, v_projection_output
        ));
        q_projection_output.sync_to_device();
        k_projection_output.sync_to_device();
        v_projection_output.sync_to_device();
        attention_run.start();

        if (kNoVisionCache || this->proj_seq_len_built[3][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->o_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 0,
                use_clips ? 1 : 0, clip_out_min(this->output_o_min, layer_idx), clip_out_max(this->output_o_max, layer_idx), // clamp output to quantization range for v_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[3][layer_idx] = (int)seq_len_padded; }

        flm::npu::wait_for_completion(attention_run, "Gemma4 vision attention");
        prof.tick("npu_attn");
        attention_output.sync_from_device();

        if (use_clips) {
            simd_clamp(attention_output.data(), attention_output.data(), this->input_o_min[layer_idx], this->input_o_max[layer_idx],
                       (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
        }

        attention_output.sync_to_device();
        prof.tick("host");
        this->o_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        FLM_OVERRIDE(vision_o_proj, this->o_proj_apps[layer_idx](attention_output, this->o_proj_weight[layer_idx], o_projection_output ), layer_idx);
        o_projection_output.sync_from_device();
        prof.tick("npu_o");

        simd_rms_norm(
            o_projection_output.data(),
            this->post_o_norm_weight[layer_idx].data(),
            o_projection_output.data(),
            seq_len, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            seq_len_padded, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

        o_projection_output.sync_to_device();

        simd_add(
            o_projection_output.data(),
            residual_buffer.data(),
            hidden_state.data(),
            (size_t)seq_len * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

        // copy to residual buffer
        memcpy(residual_buffer.data(), hidden_state.data(), (size_t)seq_len* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16));

        simd_rms_norm(
            hidden_state.data(),
            this->layer_norm_2_weight[layer_idx].data(),
            hidden_state.data(),
            seq_len, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            seq_len_padded, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

            clamp_or_copy(use_clips, hidden_state.data(), gate_input.data(), this->input_gate_min, this->input_gate_max, layer_idx,
                          (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
            gate_input.sync_to_device();

        if (kNoVisionCache || this->proj_seq_len_built[4][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->gate_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 1, // gelu for gate
                use_clips ? 1 : 0, clip_out_min(this->output_gate_min, layer_idx), clip_out_max(this->output_gate_max, layer_idx), // clamp output to quantization range for v_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[4][layer_idx] = (int)seq_len_padded; }

        gate_input.sync_to_device();
        prof.tick("host");
        this->gate_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        auto gate_proj_run = FLM_OVERRIDE(vision_gate_proj, this->gate_proj_apps[layer_idx].create_run(
            gate_input, gate_proj_weight[layer_idx], gate_output
        ), layer_idx);
        gate_proj_run.start();

            clamp_or_copy(use_clips, hidden_state.data(), up_input.data(), this->input_up_min, this->input_up_max, layer_idx,
                          (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
            up_input.sync_to_device();
        if (kNoVisionCache || this->proj_seq_len_built[5][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->up_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false,  0,
                use_clips ? 1 : 0, clip_out_min(this->output_up_min, layer_idx), clip_out_max(this->output_up_max, layer_idx), // clamp output to quantization range for v_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[5][layer_idx] = (int)seq_len_padded; }

        flm::npu::wait_for_completion(gate_proj_run, "Gemma4 vision gate projection");
        prof.tick("npu_gate");
        gate_output.sync_from_device();

        up_input.sync_to_device();
        prof.tick("host");
        this->up_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        auto up_proj_run = FLM_OVERRIDE(vision_up_proj, this->up_proj_apps[layer_idx].create_run(
            up_input, up_proj_weight[layer_idx], up_output
        ), layer_idx);
        up_proj_run.start();

        if (kNoVisionCache || this->proj_seq_len_built[6][layer_idx] != (int)seq_len_padded) {
            generate_mm_sequence<bf16, bf16>(*this->down_proj_apps[layer_idx].seq(),
                seq_len_padded, Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE, Padded_GEMMA4E_VISION_HIDDEN_SIZE  ,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,

                IS_B_ROW_MAJOR, ENABLE_AXI4, true,
                false, 0,
                use_clips ? 1 : 0, clip_out_min(this->output_down_min, layer_idx), clip_out_max(this->output_down_max, layer_idx), // clamp output to quantization range for v_proj
                ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
            );
        this->proj_seq_len_built[6][layer_idx] = (int)seq_len_padded; }

        flm::npu::wait_for_completion(up_proj_run, "Gemma4 vision up projection");
        prof.tick("npu_up");
        up_output.sync_from_device();

        simd_mul(
            gate_output.data(),
            up_output.data(),
            gate_output.data(), // write back to gate_output buffer to save memory
            (size_t)seq_len * Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE
        );

        if (use_clips) {
            simd_clamp(gate_output.data(), gate_output.data(), this->input_down_min[layer_idx], this->input_down_max[layer_idx],
                       (size_t)seq_len * Padded_GEMMA4E_VISION_HIDDEN_SIZE);
        }

        gate_output.sync_to_device();
        prof.tick("host");
        this->down_proj_weight[layer_idx].sync_to_device();
        prof.tick("wsync");
        FLM_OVERRIDE(vision_down_proj, this->down_proj_apps[layer_idx](gate_output, this->down_proj_weight[layer_idx], down_output), layer_idx);
        down_output.sync_from_device();
        prof.tick("npu_down");

        simd_rms_norm(
            down_output.data(),
            this->post_ffn_norm_weight[layer_idx].data(),
            hidden_state.data(),
            seq_len, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            seq_len_padded, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

        simd_add(
            hidden_state.data(),
            residual_buffer.data(),
            hidden_state.data(),
            (size_t)seq_len * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

    }

    // //TODO: FIXME: DEBUG
    // {

    //     buffer<bf16> ref__hidden_states_after_ffn_residual;
    //     reference_tensor.load_weights(
    //         ref__hidden_states_after_ffn_residual,
    //         "Gemma4VisionEncoderLayer_" + std::to_string(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS-1) + "_final_hidden_states"
    //     );
    //     for(int i = 0, ref_offset=0; i < image_payload.num_images; i++){
    //         memcpy(
    //             hidden_state.data() + start_seq_len_index_per_image[i]*Padded_GEMMA4E_VISION_HIDDEN_SIZE,
    //             ref__hidden_states_after_ffn_residual.data() + ref_offset,
    //             seq_len_per_image[i] * cfg.GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16)
    //         );
    //         ref_offset+= image_payload.image_patch__element_per_patch[i].first*cfg.GEMMA4E_VISION_HIDDEN_SIZE; // use unpadded ref stride
    //     }

    // }

    // // debug, print all the content in seq_len_per_image

    prof.tick("host");
    // the vision pooler stage
    std::vector<int> k_per_image;
    std::vector<int> k_squared_per_image;
    for(int i = 0; i < image_payload.num_images; i++){

        int k = std::sqrt(   seq_len_per_image[i]/  image_payload.num_soft_tokens_per_image[i]   );
        k_per_image.push_back(k);
        k_squared_per_image.push_back(k*k);
    }

    std::vector<int> max_x;

    for(int i = 0; i < image_payload.num_images; i++){
        int cur_max_x = -1;
        for(int j = 0; j < seq_len_per_image[i]; j++){

            auto cur_x = image_payload.image_grid_pairs_per_image[i][2*j];
            if(cur_x > cur_max_x){
                cur_max_x = cur_x;
            }
        }
        max_x.push_back(cur_max_x + 1);
    }

    // now, we divide every image's image_grid_pairs_per_image by k (floor division), matching Python: kernel_idxs = floor(pos / k)
    std::vector<std::vector<int>> grid_div = image_payload.image_grid_pairs_per_image;   // the payload is const
    std::vector<std::vector<int>> kernel_idx(image_payload.num_images);
    for(int i = 0; i < image_payload.num_images; i++){

        for(int j = 0; j < seq_len_per_image[i]; j++){
            grid_div[i][2*j] /= (float)k_per_image[i]; //NOTE: store back to int, same as round_down in floor mode
            grid_div[i][2*j + 1] /= (float)k_per_image[i];

            kernel_idx.at(i).push_back(
                grid_div[i][2*j]  + (max_x[i] /k_per_image[i] ) *  grid_div[i][2*j+1]
            );
        }
    }

    // now, compare the error of kernel_idx with "Gemma4VisionPooler_kernel_idxs"

    //NOTE: num_soft_token_per_image is in image_payload.num_soft_tokens_per_image[i];
    // L_per_image is in seq_len_per_image[i]
    std::vector<bf16> pooling_output;
    //hidden_state is a row-major buffer
    // at this point, the hidden_state is in shape of [num_image,seq_len_per_image[], Padded_GEMMA4E_VISION_HIDDEN_SIZE], we will do pooling for each image separately, and the pooling weight will be generated based on kernel_idx and k_squared_per_image (which is the number of tokens in each pooling region), and the pooling weight will be shape of [num_image, seq_len_per_image, num_soft_token_per_image]
    //NOTE: seq_len_per_image[] means this varies from image to image, and num_soft_token_per_image is in image_payload.num_soft_tokens_per_image[i]

    //NOTE: the python code generates a matrix that is just too sparse, we use scatter-add instead
    // output = weights.transpose(1, 2) @ hidden_states.float()
    // equivalently: output[t, h] = (1/k²) * Σ hidden_states[l, h]  for all l where kernel_idx[l] == t

    float root_hidden_size = std::sqrt((float)cfg.GEMMA4E_VISION_HIDDEN_SIZE);
    for(int i = 0; i < image_payload.num_images; i++){
        const int cur_seq_len = seq_len_per_image[i];
        const int cur_soft_tokens = image_payload.num_soft_tokens_per_image[i];
        const int HIDDEN_SIZE = cfg.GEMMA4E_VISION_HIDDEN_SIZE;
        const float scale = 1.0f / (float)k_squared_per_image[i];

        // accumulate in float for precision
        std::vector<float> accum((size_t)cur_soft_tokens * HIDDEN_SIZE, 0.0f);

        bf16* hidden_base = hidden_state.data() + start_seq_len_index_per_image[i] * Padded_GEMMA4E_VISION_HIDDEN_SIZE;
        for(int l = 0; l < cur_seq_len; l++){
            const int t = kernel_idx[i][l];
            bf16* src = hidden_base + l * Padded_GEMMA4E_VISION_HIDDEN_SIZE;
            float* dst = accum.data() + t * HIDDEN_SIZE;
            for(int h = 0; h < HIDDEN_SIZE; h++){
                dst[h] += (float)src[h] * scale;
            }
        }

        // convert back to bf16
        int cur_pooling_output_size = pooling_output.size();
        pooling_output.resize(cur_pooling_output_size + cur_soft_tokens * Padded_GEMMA4E_VISION_HIDDEN_SIZE, bf16(0));
        for(int t = 0; t < cur_soft_tokens; t++){
            for(int h = 0; h < HIDDEN_SIZE; h++){
                // pooling_output[i][t * Padded_GEMMA4E_VISION_HIDDEN_SIZE + h] = bf16(accum[t * HIDDEN_SIZE + h]);
                pooling_output[cur_pooling_output_size + t * Padded_GEMMA4E_VISION_HIDDEN_SIZE + h] = bf16(accum[t * HIDDEN_SIZE + h] * root_hidden_size ); // add a scaling factor to prevent overflow, matching the implementation in python code
            }
        }
    }

    size_t vision_output_token_size = pooling_output.size() / this->Padded_GEMMA4E_VISION_HIDDEN_SIZE;
    size_t padded_vision_output_token_size = round_up_to_multiple(vision_output_token_size, seq_len_pad_requirement_for_MM);

    buffer<bf16> language_embed_input = this->vision_to_language_input_projection_app.create_bo_buffer<bf16>(
        padded_vision_output_token_size* Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    memset(language_embed_input.data(), 0, padded_vision_output_token_size* Padded_GEMMA4E_VISION_HIDDEN_SIZE * sizeof(bf16)); // zero padding for padded tokens

    buffer<bf16> language_embed_output = this->vision_to_language_input_projection_app.create_bo_buffer<bf16>(
        padded_vision_output_token_size * cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE
    );

    simd_rms_norm(
        pooling_output.data(),
        language_embed_input.data(),
        vision_output_token_size, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
        padded_vision_output_token_size, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE

    );

        if (kNoVisionCache || this->final_proj_seq_built_ != (int)padded_vision_output_token_size) {
    generate_mm_sequence<bf16, bf16>(*this->vision_to_language_input_projection_app.seq(),
        padded_vision_output_token_size, Padded_GEMMA4E_VISION_HIDDEN_SIZE,cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE,  //TODO: FIXME:
        MM_tile_M,MM_tile_K,MM_tile_N,
        8,8,8,
        rtp_address, rtp_sync_lock_id,
        MM_ROW_SIZE,MM_COL_SIZE,
        0,0,0,
        IS_B_ROW_MAJOR, ENABLE_AXI4, true,
        false, 0, /// no biase
        0,  -10000.0, 1000000.0, // do not clamp on output
        ENABLE_QKV_REORDER, cfg.GEMMA4E_VISION_HEAD_DIM
    );
        this->final_proj_seq_built_ = (int)padded_vision_output_token_size;
        }

    language_embed_input.sync_to_device();
    this->vision_to_language_input_projection_weight.sync_to_device();
    FLM_OVERRIDE(vision_to_language_proj, this->vision_to_language_input_projection_app(language_embed_input, this->vision_to_language_input_projection_weight, language_embed_output));
    language_embed_output.sync_from_device();
    prof.tick("pool_proj");
    prof.print(image_payload.num_images, seq_len);

    ///TODO: consider change the output type interface
    std::vector<bf16> final_res(padded_vision_output_token_size *cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE );
    memcpy(
        final_res.data(),
        language_embed_output.data(),
        padded_vision_output_token_size * cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE * sizeof(bf16)
    );

    return final_res;
}

} // namespace eg2_tower
