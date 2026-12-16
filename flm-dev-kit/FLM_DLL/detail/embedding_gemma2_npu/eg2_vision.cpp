// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "flm_override.hpp"
#include "eg2_vision.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include "utils/debug_utils.hpp"
#include "utils/utils.hpp"

#include "eg2_tower_ops.hpp"
#include "eg2_mm_sequence.hpp"
#include "eg2_rot_pos_emb.hpp"
#include "eg2_vision_attn_seq.hpp"
#include "eg2_host.hpp"
#include "eg2_acc16.hpp"
#include "eg2_launch.hpp"

namespace eg2_tower {

EG2_VisionTower::~EG2_VisionTower()
{
}

EG2_VisionTower::EG2_VisionTower(LM_Config config, npu_xclbin_manager *npu_instance, const eg2_tower_cfg& cfg, const std::string& xclbin_dir,
                                 npu_app_manager* mm, eg2_launch* ll)
    : config(config), npu(npu_instance), cfg(cfg), ll(ll), mm(mm)
{
    MM_tile_M = cfg.MM_tile_M;
    MM_tile_K = cfg.MM_tile_K;
    MM_tile_N = cfg.MM_tile_N;
    seq_len_pad_requirement_for_MM = MM_ROW_SIZE*MM_tile_M;
    assert( MM_tile_K % MM_tile_N == 0); // we need this for the way we generate the sequence, because k and N is interchangable at MLP (gate-down)

    Padded_GEMMA4E_VISION_HIDDEN_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_HIDDEN_SIZE, MM_tile_K);
    Padded_GEMMA4E_VISION_MLP_INTERMEDIATE_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_INTERMEDIATE_SIZE, MM_tile_K);
    Padded_GEMMA4E_VISION_OUT_HIDDEN_SIZE = round_up_to_multiple(cfg.GEMMA4E_VISION_IMAGE_OUTPUT_SIZE, MM_tile_K);

#if !defined(FLM_USE_HRX)
    guest = mm && ll && ll->has("mm_then_vattn") && ll->has("vattn_then_mm");
#endif
    if (guest) header_print("embedding_gemma2", "vision attention shares the mm hardware context (control-packet switches)");
    else this->fla = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_attn.xclbin"));
    this->proj = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm.xclbin"));
    this->proj_high_precision = npu->register_xclbin(utils::path_join(xclbin_dir, "vision_mm_high_precision.xclbin"));

    this->flash_attention_app = guest ? mm->create_app() : this->fla->create_app();
    this->patch_embedder_posisiton_embedding_dim_0_app = this->proj->create_app();//this->proj->create_app(); //TODO: this might not needeD?
    this->patch_embedder_posisiton_embedding_dim_1_app = this->proj->create_app();//this->proj->create_app();
    this->patch_embedding_app                          = this->proj_high_precision->create_app();//this->proj->create_app();
    this->vision_to_language_input_projection_app = this->proj->create_app();

    // the matmul's shapes: Din a multiple of 256, Dout of 512 (1024 for the GEGLU), y of the padded columns
    auto pad512 = [](uint32_t n) { return (n + 511) / 512 * 512; };
    H = cfg.GEMMA4E_VISION_HIDDEN_SIZE;
    I = cfg.GEMMA4E_VISION_INTERMEDIATE_SIZE;
    QKV_N = pad512(3 * H);
    OUT_N = pad512(H);
    if (H % eg2_acc16::K_SLICE || I % eg2_acc16::ROUND_N || 3 * H % 16)
        throw std::runtime_error("embedding_gemma2: vision shapes the matmul does not take");
    this->mm_bo = this->mm->create_app();

    // // attempting to read the info that vision model needs from config.sub("vision_config")

    w_qkv.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    w_o.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    w_glu.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    w_down.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    q_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    k_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    post_o_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    post_ffn_norm_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    layer_norm_1_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
    layer_norm_2_weight.resize(cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS);
}
// row n of a package linear of Din (the converter's [N / tile_N][Din / tile_K][tile_N x tile_K] blocks) -> Din bf16
static void tiled_row(uint16_t* dst, const bf16* w, uint32_t Din, uint32_t n, uint32_t tile_K, uint32_t tile_N) {
    for (uint32_t kb = 0; kb < Din / tile_K; kb++)
        memcpy(dst + (size_t)tile_K * kb, w + (((size_t)n / tile_N * (Din / tile_K) + kb) * tile_N + n % tile_N) * tile_K,
               tile_K * sizeof(uint16_t));
}

// a w16 weight of Din x Dout: row r from src(r, dst) (false: a zero row)
template <typename S>
static buffer<uint8_t> pack_w16(npu_app& bo, uint32_t Din, uint32_t Dout, S&& src) {
    buffer<uint8_t> w = bo.create_bo_buffer<uint8_t>(eg2_acc16::w16_bytes(Din, Dout));
    memset(w.data(), 0, w.size());
    #pragma omp parallel num_threads(8)
    {
        std::vector<uint16_t> t(Din);
        #pragma omp for schedule(static)
        for (int r = 0; r < (int)Dout; r++)
            if (src((uint32_t)r, t.data())) eg2_acc16::pack_w16_row(w.data(), Din, (uint32_t)r, t.data());
    }
    w.sync_to_device();
    return w;
}

void EG2_VisionTower::init_weights(SafeTensors &q4nx){
    if (q4nx.has_tensor("model.vision.0.vision_attn.q_input_min"))
        throw std::runtime_error("embedding_gemma2: vision linears with clip ranges are not supported");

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

        {
            const std::string p = "model.vision." + std::to_string(layer_id) + ".";
            buffer<bf16> q, k, v, o, gate, up, down;
            q4nx.load_weights(q, p + "vision_attn.q_proj.weight");
            q4nx.load_weights(k, p + "vision_attn.k_proj.weight");
            q4nx.load_weights(v, p + "vision_attn.v_proj.weight");
            q4nx.load_weights(o, p + "vision_attn.out_proj.weight");
            q4nx.load_weights(gate, p + "ffn.gate_proj.weight");
            q4nx.load_weights(up, p + "ffn.up_proj.weight");
            q4nx.load_weights(down, p + "ffn.down_proj.weight");
            const uint32_t tk = MM_tile_K, tn = MM_tile_N;
            const bf16* qkv[3] = {q.data(), k.data(), v.data()};
            w_qkv[layer_id] = pack_w16(mm_bo, H, QKV_N, [&](uint32_t r, uint16_t* t) {
                if (r >= 3 * H) return false;
                tiled_row(t, qkv[r / H], H, r % H, tk, tn);
                return true;
            });
            w_o[layer_id] = pack_w16(mm_bo, H, OUT_N, [&](uint32_t r, uint16_t* t) {
                if (r >= H) return false;
                tiled_row(t, o.data(), H, r, tk, tn);
                return true;
            });
            w_glu[layer_id] = pack_w16(mm_bo, H, 2 * I, [&](uint32_t r, uint16_t* t) {
                const auto [is_gate, ch] = eg2_acc16::glu_row(r);
                tiled_row(t, is_gate ? gate.data() : up.data(), H, ch, tk, tn);
                return true;
            });
            w_down[layer_id] = pack_w16(mm_bo, I, OUT_N, [&](uint32_t r, uint16_t* t) {
                if (r >= H) return false;
                tiled_row(t, down.data(), I, r, tk, tn);
                return true;
            });
        }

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

    }

    DEBUG_BLOCK(1,
    std::cout << "[DBG] EG2_VisionTower::init_weights finished" << std::endl;
    );
}

// FLM_EG2_NO_VISION_CACHE=1 rebuilds every command sequence for every image (the behaviour before the per-layer apps)
static const bool kNoVisionCache = []{ const char* e = std::getenv("FLM_EG2_NO_VISION_CACHE"); return e && e[0] == '1'; }();

npu_app& EG2_VisionTower::mm_app(int kind, uint32_t rows) {
    using namespace eg2_acc16;
    auto it = mm_apps.find({kind, rows});
    if (it != mm_apps.end()) return it->second;
    npu_app& a = mm_apps.emplace(std::make_pair(kind, rows), mm->create_app()).first->second;
    switch (kind) {
        case MM_QKV: gen_mm(a.seq(), rows, H, QKV_N, 0, 0, 6); break;
        case MM_O:   gen_mm(a.seq(), rows, H, OUT_N, 0, 0, 6); break;
        case MM_MLP: {
            // the GEGLU into the hidden channels (arg 3), then down (weights arg 4) reading them
            uint32_t round = 0;
            mm_begin(a.seq(), H, 5);
            mm_body(a.seq(), round, rows, H, 2 * I, 0, 0, 5, 0, 0, 0, {3, 1, 2});
            mm_next(a.seq(), round, I, 6);
            mm_body(a.seq(), round, rows, I, OUT_N, 0, 0, 6, 0, 0, 0, {0, 3, 4});
            mm_end(a.seq());
            break;
        }
    }
    return a;
}

// the x of Din of rows 0 .. rows: the real rows 0 .. n of src (pitch Din), the rest zero
static void pack_x(buffer<uint8_t>& dst, const bf16* src, uint32_t n, uint32_t rows, uint32_t Din) {
    #pragma omp parallel num_threads(8)
    {
        std::vector<uint16_t> t;
        #pragma omp for schedule(static)
        for (int g = 0; g < (int)rows / 8; g++) {
            const uint16_t* r = (const uint16_t*)src + (size_t)8 * g * Din;
            if (8 * (uint32_t)g + 8 > n) {
                t.assign((size_t)8 * Din, 0);
                if (8 * (uint32_t)g < n) std::copy(r, r + (size_t)(n - 8 * g) * Din, t.begin());
                r = t.data();
            }
            eg2_acc16::pack_group(dst.data() + eg2_acc16::x_bytes(8 * g, Din), r, Din, Din);
        }
    }
    dst.sync_range_to_device_exact(0, eg2_acc16::x_bytes(rows, Din));
}

// channels c0 .. c0 + n of rows 0 .. rows of an act 6 y of Dout -> bf16 dst, pitch n (rows % 8 == 0)
static void unpack_y(bf16* dst, const buffer<uint8_t>& y, uint32_t rows, uint32_t Dout, uint32_t c0, uint32_t n) {
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int g = 0; g < (int)rows / 8; g++)
        eg2_acc16::unpack_group((uint16_t*)dst + (size_t)8 * g * n, n, y.data() + eg2_acc16::x_bytes(8 * g, Dout) + (size_t)c0 * 9, n);
}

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

    buffer<bf16> q_projection_output = this->flash_attention_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> k_projection_output = this->flash_attention_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    buffer<bf16> v_projection_output = this->flash_attention_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );

    buffer<bf16> attention_output = this->flash_attention_app.create_bo_buffer<bf16>(
        (size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
    );
    std::vector<bf16> o_projection_output((size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE);
    std::vector<bf16> down_output((size_t)seq_len_padded * this->Padded_GEMMA4E_VISION_HIDDEN_SIZE);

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

    // the matmul's operands and sequences for Rp rows (seq_len_padded is a multiple of 512)
    const uint32_t Rp = (uint32_t)seq_len_padded, seq_len8 = (uint32_t)round_up_to_multiple(seq_len, 8);
    if (Rp % eg2_acc16::ROUND_M) throw std::logic_error("embedding_gemma2: vision rows not a multiple of 512");
    if (mm_rows < Rp) {
        mx = mm_bo.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(Rp, H));
        my = mm_bo.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(Rp, QKV_N));
        mhid = mm_bo.create_bo_buffer<uint8_t>(eg2_acc16::x_bytes(Rp, I));
        mm_rows = Rp;
    }
    npu_app& qkv_app = mm_app(MM_QKV, Rp);
    npu_app& o_app = mm_app(MM_O, Rp);
    npu_app& mlp_app = mm_app(MM_MLP, Rp);
    auto mm_run = [](npu_app& a, auto& y, auto& x, auto& w) {
        auto run = a.create_run(y, x, w);
        run.start();
        flm::npu::wait_for_completion(run, "embedding_gemma2 vision matmul");
    };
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
        // q, k, v: one product, decoded into the attention's bf16 inputs (rows from seq_len: zero x, zero y)
        pack_x(mx, hidden_state.data(), seq_len, Rp, H);
        prof.tick("host");
        mm_run(qkv_app, my, mx, w_qkv[layer_idx]);
        prof.tick("npu_qkv");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(Rp, QKV_N));
        unpack_y(q_projection_output.data(), my, Rp, QKV_N, 0, H);
        unpack_y(k_projection_output.data(), my, Rp, QKV_N, H, H);
        unpack_y(v_projection_output.data(), my, Rp, QKV_N, 2 * H, H);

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

        // apply norm for v
        simd_rms_norm(
            v_projection_output.data(),
            v_projection_output.data(),
            (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM,
            (size_t)seq_len    * (cfg.GEMMA4E_VISION_HIDDEN_SIZE / cfg.GEMMA4E_VISION_HEAD_DIM),cfg.GEMMA4E_VISION_HEAD_DIM
        );
        q_projection_output.sync_to_device();
        k_projection_output.sync_to_device();
        v_projection_output.sync_to_device();
        prof.tick("host");

#if !defined(FLM_USE_HRX)
        if (guest) {   // cold_mm, mm_then_vattn, the attention, vattn_then_mm: one submission
            std::vector<eg2_launch::hop> hops(1);
            hops[0].to = "mm_then_vattn";
            hops[0].runs.push_back(this->flash_attention_app.create_run(
                attention_output, q_projection_output, k_projection_output, v_projection_output));
            ll->window(mm, hops, "vattn_then_mm");
        } else
#endif
        FLM_OVERRIDE(vision_attn_core, this->flash_attention_app(
            attention_output, q_projection_output, k_projection_output, v_projection_output
        ));
        prof.tick("npu_attn");
        attention_output.sync_from_device();

        pack_x(mx, attention_output.data(), seq_len, Rp, H);
        prof.tick("host");
        mm_run(o_app, my, mx, w_o[layer_idx]);
        prof.tick("npu_o");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(Rp, OUT_N));
        unpack_y(o_projection_output.data(), my, seq_len8, OUT_N, 0, H);

        simd_rms_norm(
            o_projection_output.data(),
            this->post_o_norm_weight[layer_idx].data(),
            o_projection_output.data(),
            seq_len, cfg.GEMMA4E_VISION_HIDDEN_SIZE,
            seq_len_padded, this->Padded_GEMMA4E_VISION_HIDDEN_SIZE
        );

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

        // the GEGLU (tanh GELU of gate times up) and down in one submission
        pack_x(mx, hidden_state.data(), seq_len, Rp, H);
        prof.tick("host");
        {
            auto run = mlp_app.create_run(my, mx, w_glu[layer_idx], mhid, w_down[layer_idx]);
            run.start();
            flm::npu::wait_for_completion(run, "embedding_gemma2 vision mlp");
        }
        prof.tick("npu_mlp");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(Rp, OUT_N));
        unpack_y(down_output.data(), my, seq_len8, OUT_N, 0, H);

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
