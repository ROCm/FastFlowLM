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

    this->vattn_apps.push_back(guest ? mm->create_app() : this->fla->create_app());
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

// 16 floats -> bf16 as the tower ops store them (store_m512_to_bfloat16_rne: + 0x7FFF, ties away from zero)
static inline void st_hu(uint16_t* p, __m512 v) {
    const __m512i u = _mm512_add_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFF));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

// 1 / sqrt(mean(x^2) + 1e-6) of n bf16 (n % 32 == 0), summed as simd_rms_norm sums (two accumulators)
static inline float rms_scale(const uint16_t* x, uint32_t n) {
    using namespace eg2_host;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    for (uint32_t i = 0; i < n; i += 32) {
        const __m512 v0 = ld_bf(x + i), v1 = ld_bf(x + i + 16);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    return 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * (1.0f / (float)n) + 1e-6f);
}

// y = bf16(x rms_scale(x) w) (y may be x)
static inline void rms_bf(uint16_t* y, const uint16_t* x, const uint16_t* w, uint32_t n) {
    using namespace eg2_host;
    const __m512 r = _mm512_set1_ps(rms_scale(x, n));
    for (uint32_t i = 0; i < n; i += 16) st_hu(y + i, _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), ld_bf(w + i)));
}

// x = bf16(x + y)
static inline void add_bf(uint16_t* x, const uint16_t* y, uint32_t n) {
    using namespace eg2_host;
    for (uint32_t i = 0; i < n; i += 16) st_hu(x + i, _mm512_add_ps(ld_bf(x + i), ld_bf(y + i)));
}

// one head of 64 in place: rmsnorm (weight w, nullptr: none) rounded to bf16, then with the row's cos / sin ([64],
// nullptr: none) the 2-D rope: channels 0 .. 31 rotate pairs (i, i + 16) by cos / sin 0 .. 15, channels 32 .. 63 pairs
// (32 + i, 48 + i) by cos / sin 32 .. 47 (apply_multidimensional_rope)
static inline void head64(uint16_t* x, const uint16_t* w, const uint16_t* cs, const uint16_t* sn) {
    using namespace eg2_host;
    if (w) {
        rms_bf(x, x, w, 64);
    } else {
        const __m512 r = _mm512_set1_ps(rms_scale(x, 64));
        for (int i = 0; i < 64; i += 16) st_hu(x + i, _mm512_mul_ps(ld_bf(x + i), r));
    }
    if (!cs) return;
    for (int i = 0; i < 64; i += 32) {
        const __m512 c = ld_bf(cs + i), s = ld_bf(sn + i), lo = ld_bf(x + i), hi = ld_bf(x + i + 16);
        st_hu(x + i, _mm512_fmsub_ps(lo, c, _mm512_mul_ps(hi, s)));
        st_hu(x + i + 16, _mm512_fmadd_ps(hi, c, _mm512_mul_ps(lo, s)));
    }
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
    for(auto image_valid_patch: image_payload.valid_patch_size_per_image ){
        seq_len += image_valid_patch;
        seq_len_per_image.push_back(image_valid_patch);

        start_seq_len_index_per_image.push_back(seq_len - image_valid_patch); // cumulative offset before this image
    }

    int seq_len_padded = round_up_to_multiple(round_up_to_multiple(seq_len, (int)eg2_acc16::ROUND_M), seq_len_pad_requirement_for_MM);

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
            // the attention: per image its shape, bases, app and sequence; the operands zeroed (padding rows)
            const int images = (int)seq_len_per_image.size();
            vattn_shapes.clear();
            vattn_bases.clear();
            eg2_vattn::bases at;
            for (int i = 0; i < images; i++) {
                vattn_shapes.push_back(eg2_vattn::make_shape(seq_len_per_image[i], (int)cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS,
                                                             eg2_vattn::LQ));
                vattn_bases.push_back(at);
                at.o += eg2_vattn::o_elems(vattn_shapes[i]);
                at.q += eg2_vattn::q_size(vattn_shapes[i]);
                at.kv += eg2_vattn::kv_size(vattn_shapes[i]);
            }
            if (at.q > UINT32_MAX || at.kv > UINT32_MAX || at.o * sizeof(bf16) > UINT32_MAX)
                throw std::runtime_error("embedding_gemma2: too many image patches for the vision attention");
            while ((int)vattn_apps.size() < images) vattn_apps.push_back(guest ? mm->create_app() : this->fla->create_app());
            for (int i = 0; i < images; i++) eg2_vattn::gen_vattn_seq(vattn_apps[i].seq(), vattn_shapes[i], vattn_bases[i]);
            vattn_q = vattn_apps[0].create_bo_buffer<uint8_t>(at.q);
            vattn_kv = vattn_apps[0].create_bo_buffer<uint8_t>(at.kv);
            vattn_o = vattn_apps[0].create_bo_buffer<bf16>(at.o);
            memset(vattn_q.data(), 0, vattn_q.size());
            memset(vattn_kv.data(), 0, vattn_kv.size());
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
    // The layers. hidden_state is the residual stream (bf16); the host work between the products is one parallel pass
    // per product over groups of 8 rows (one bfp16 x / y group), rounding to bf16 where the per-op reference rounds.
    const uint32_t NHD = cfg.GEMMA4E_VISION_NUM_ATTENTION_HEADS, DH = cfg.GEMMA4E_VISION_HEAD_DIM;
    if (DH != 64 || NHD * DH != H || (uint32_t)cfg.GEMMA4E_VISION_HIDDEN_SIZE != H)
        throw std::logic_error("embedding_gemma2: vision heads are not 64 wide");
    const int G = (int)Rp / 8, G8 = (int)seq_len8 / 8, n = seq_len;
    std::vector<int> image_of(n);   // the image of each row
    for (size_t im = 0; im < seq_len_per_image.size(); im++)
        std::fill_n(image_of.begin() + start_seq_len_index_per_image[im], seq_len_per_image[im], (int)im);
    std::vector<uint16_t> vbuf((size_t)seq_len8 * H);   // v after its norm, bf16 [rows][H]
    const int nt = eg2_host::host_threads();
    uint16_t* hs = eg2_host::u16p(hidden_state.data());
    // group g of the next product's x from t ([8][H]; its rows from n are zeroed)
    auto pack = [&](int g, uint16_t* t) {
        for (int r = std::max(8 * g, n); r < 8 * g + 8; r++) std::memset(t + (size_t)(r - 8 * g) * H, 0, (size_t)H * 2);
        eg2_acc16::pack_group(mx.data() + eg2_acc16::x_bytes(8 * g, H), t, H, H);
    };
    // the first layer's x, norm1 of the embeddings, in every group: the groups from G8 then stay zero, so later layers
    // write only the groups below G8
    {
        const uint16_t* w1 = eg2_host::u16p(layer_norm_1_weight[0].data());
        #pragma omp parallel num_threads(nt)
        {
            std::vector<uint16_t> t((size_t)8 * H);
            #pragma omp for schedule(static)
            for (int g = 0; g < G; g++) {
                for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) rms_bf(&t[(size_t)(r - 8 * g) * H], hs + (size_t)r * H, w1, H);
                pack(g, t.data());
            }
        }
        mx.sync_range_to_device_exact(0, eg2_acc16::x_bytes(Rp, H));
    }
    for(int layer_idx = 0; layer_idx < cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS; layer_idx++){
        // q, k, v: one product, decoded per real row and head: q and k norm and the 2-D rope, v norm; q x log2(e) and K
        // encoded into the attention's operands, v kept in bf16 for V^T
        prof.tick("host");
        mm_run(qkv_app, my, mx, w_qkv[layer_idx]);
        prof.tick("npu_qkv");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(seq_len8, QKV_N));
        {
            const uint16_t* qw = eg2_host::u16p(q_norm_weight[layer_idx].data());
            const uint16_t* kw = eg2_host::u16p(k_norm_weight[layer_idx].data());
            uint16_t* vb = vbuf.data();
            const uint16_t* cs = eg2_host::u16p(cos_emb.data());
            const uint16_t* sn = eg2_host::u16p(sin_emb.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> tq((size_t)8 * H), tk((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    const uint8_t* y = my.data() + eg2_acc16::x_bytes(8 * g, QKV_N);
                    eg2_acc16::unpack_group(tq.data(), H, y, H);
                    eg2_acc16::unpack_group(tk.data(), H, y + (size_t)H * 9, H);
                    eg2_acc16::unpack_group(vb + (size_t)8 * g * H, H, y + (size_t)2 * H * 9, H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        const int im = image_of[r], t = r - start_seq_len_index_per_image[im];
                        const eg2_vattn::shape& sh = vattn_shapes[im];
                        uint8_t* q = vattn_q.data() + vattn_bases[im].q;
                        uint8_t* kv = vattn_kv.data() + vattn_bases[im].kv;
                        const uint16_t* c = cs + (size_t)r * DH;
                        const uint16_t* s = sn + (size_t)r * DH;
                        for (uint32_t h = 0; h < NHD; h++) {
                            const size_t e = (size_t)(r - 8 * g) * H + h * DH;
                            head64(&tq[e], qw, c, s);
                            head64(&tk[e], kw, c, s);
                            head64(vb + (size_t)r * H + h * DH, nullptr, nullptr, nullptr);
                            eg2_vattn::encode_q(q, sh, t, (int)h, &tq[e]);
                            eg2_vattn::encode_k(kv, sh, t, (int)h, &tk[e]);
                        }
                    }
                }
            }
            // V^T per image, head and key tile (the tiles past L_valid stay zero)
            for (size_t im = 0; im < vattn_shapes.size(); im++) {
                const eg2_vattn::shape& sh = vattn_shapes[im];
                const int tiles = (sh.L_valid + 7) / 8, first = start_seq_len_index_per_image[im];
                uint8_t* kv = vattn_kv.data() + vattn_bases[im].kv;
                #pragma omp parallel for num_threads(nt) collapse(2) schedule(static)
                for (int h = 0; h < (int)NHD; h++)
                    for (int kt = 0; kt < tiles; kt++) {
                        alignas(64) float f[8][64];
                        const float* rows[8];
                        for (int j = 0; j < 8; j++) {
                            const int t = 8 * kt + j;
                            rows[j] = nullptr;
                            if (t >= sh.L_valid) continue;
                            const uint16_t* x = vb + (size_t)(first + t) * H + h * DH;
                            for (int d = 0; d < 64; d += 16)
                                _mm512_store_ps(f[j] + d, _mm512_castsi512_ps(_mm512_slli_epi32(
                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x + d))), 16)));
                            rows[j] = f[j];
                        }
                        eg2_vattn::encode_vt(kv, sh, 8 * kt, h, rows);
                    }
            }
        }
        vattn_q.sync_to_device();
        vattn_kv.sync_to_device();
        prof.tick("host");

#if !defined(FLM_USE_HRX)
        if (guest) {   // cold_mm, mm_then_vattn, the attention of every image, vattn_then_mm: one submission
            std::vector<eg2_launch::hop> hops(1);
            hops[0].to = "mm_then_vattn";
            for (size_t im = 0; im < vattn_shapes.size(); im++)
                hops[0].runs.push_back(this->vattn_apps[im].create_run(vattn_o, vattn_q, vattn_kv));
            ll->window(mm, hops, "vattn_then_mm");
        } else
#endif
        for (size_t im = 0; im < vattn_shapes.size(); im++)
            FLM_OVERRIDE(vision_attn_core, this->vattn_apps[im](vattn_o, vattn_q, vattn_kv));
        prof.tick("npu_attn");
        vattn_o.sync_from_device();

        // o [head][rows][64] per image -> the o product's x
        {
            const uint16_t* ob = eg2_host::u16p(vattn_o.data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        const int im = image_of[r];
                        const uint16_t* src = ob + vattn_bases[im].o + (size_t)(r - start_seq_len_index_per_image[im]) * DH;
                        for (uint32_t h = 0; h < NHD; h++)
                            std::memcpy(&t[(size_t)(r - 8 * g) * H + h * DH], src + (size_t)h * vattn_shapes[im].rows * DH, DH * 2);
                    }
                    pack(g, t.data());
                }
            }
            mx.sync_range_to_device_exact(0, eg2_acc16::x_bytes(seq_len8, H));
        }
        prof.tick("host");
        mm_run(o_app, my, mx, w_o[layer_idx]);
        prof.tick("npu_o");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(seq_len8, OUT_N));
        // h = h + post_o_norm(o); x = norm2(h)
        {
            const uint16_t* wo = eg2_host::u16p(post_o_norm_weight[layer_idx].data());
            const uint16_t* w2 = eg2_host::u16p(layer_norm_2_weight[layer_idx].data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    eg2_acc16::unpack_group(t.data(), H, my.data() + eg2_acc16::x_bytes(8 * g, OUT_N), H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        rms_bf(tr, tr, wo, H);
                        add_bf(hs + (size_t)r * H, tr, H);
                        rms_bf(tr, hs + (size_t)r * H, w2, H);
                    }
                    pack(g, t.data());
                }
            }
            mx.sync_range_to_device_exact(0, eg2_acc16::x_bytes(seq_len8, H));
        }
        prof.tick("host");
        {   // the GEGLU (tanh GELU of gate times up) and down in one submission
            auto run = mlp_app.create_run(my, mx, w_glu[layer_idx], mhid, w_down[layer_idx]);
            run.start();
            flm::npu::wait_for_completion(run, "embedding_gemma2 vision mlp");
        }
        prof.tick("npu_mlp");
        my.sync_range_from_device_exact(0, eg2_acc16::x_bytes(seq_len8, OUT_N));
        // h = h + post_ffn_norm(down); the next layer's x = norm1(h)
        {
            const bool last = layer_idx + 1 == cfg.GEMMA4E_VISION_NUM_HIDDEN_LAYERS;
            const uint16_t* wf = eg2_host::u16p(post_ffn_norm_weight[layer_idx].data());
            const uint16_t* w1 = last ? nullptr : eg2_host::u16p(layer_norm_1_weight[layer_idx + 1].data());
            #pragma omp parallel num_threads(nt)
            {
                std::vector<uint16_t> t((size_t)8 * H);
                #pragma omp for schedule(static)
                for (int g = 0; g < G8; g++) {
                    eg2_acc16::unpack_group(t.data(), H, my.data() + eg2_acc16::x_bytes(8 * g, OUT_N), H);
                    for (int r = 8 * g; r < std::min(8 * g + 8, n); r++) {
                        uint16_t* tr = &t[(size_t)(r - 8 * g) * H];
                        rms_bf(tr, tr, wf, H);
                        add_bf(hs + (size_t)r * H, tr, H);
                        if (w1) rms_bf(tr, hs + (size_t)r * H, w1, H);
                    }
                    if (w1) pack(g, t.data());
                }
            }
            if (!last) mx.sync_range_to_device_exact(0, eg2_acc16::x_bytes(seq_len8, H));
        }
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
