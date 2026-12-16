// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen4_moe_image.hpp"

#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#endif
#include "utils/debug_utils.hpp"
#include "utils/error_measure.hpp"
#include "vision/pos_embed_interpolate.hpp"
#include "vision/vision_prefill_helper.hpp"
#include "qwen4_moe_rot_pos_emb.hpp"
#include "vision/norm.hpp"
#include "npu_sequences/mmRuntimeSequence.hpp"
#include "qwen4_moe_vision_seq.hpp"
#include "qwen4_moe_vision_attn2.hpp"
#include "qwen4_moe_vision_simd.hpp"
#include <cstring>
#include <functional>
#include <filesystem>

// #define DEBUG_PRINT_ENCODE_TIME_DETAIL 1
// #define DEBUG_PRINT_ENCODE_ERROR_METRICS 1

Qwen4_MOEVLImageEncoder::~Qwen4_MOEVLImageEncoder()
{
}

Qwen4_MOEVLImageEncoder::Qwen4_MOEVLImageEncoder(LM_Config config, npu_xclbin_manager *npu_instance, qwen4_moe_npu* parent_npu_ptr)
    : config(config), npu(npu_instance), model_path(config.model_path), parent_npu_ptr(parent_npu_ptr)
{
    // load parameters from json file

    {
        QWEN4_MOE_VISION_EMBED_DIM = config.sub("vision_config").value("QWEN4_MOE_VISION_EMBED_DIM", -1);
        QWEN4_MOE_VISION_NUM_HEADS = config.sub("vision_config").value("QWEN4_MOE_VISION_NUM_HEADS", -1);
        QWEN4_MOE_VISION_HEAD_DIM =config.sub("vision_config").value("QWEN4_MOE_VISION_HEAD_DIM", -1);
        _QWEN4_MOE_VISION_HIDDEN_SIZE = QWEN4_MOE_VISION_EMBED_DIM;
        _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE = config.sub("vision_config").value("QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE", -1);
        QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS = config.sub("vision_config").value("QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS", -1);
        QWEN4_MOE_VISION_NUM_LAYERS = config.sub("vision_config").value("QWEN4_MOE_VISION_NUM_LAYERS", -1);
        QWEN4_MOE_VISION_LAYER_NORM_EPSILON = config.sub("vision_config").value("QWEN4_MOE_VISION_LAYER_NORM_EPSILON", -1.0f);
        _QWEN4_MOE_MERGER_HIDDEN_SIZE = _QWEN4_MOE_VISION_HIDDEN_SIZE * (this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE*this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE);
        _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE = config.sub("vision_config").value("QWEN4_MOE_VISION_OUT_HIDDEN_SIZE", -1);

        MM_tile_M = config.sub("vision_config").value("VISION_MM_TILE_M", -1);
        MM_tile_K = config.sub("vision_config").value("VISION_MM_TILE_K", -1);
        MM_tile_N = config.sub("vision_config").value("VISION_MM_TILE_N", -1);

        seq_len_pad_requirement_for_MM = MM_ROW_SIZE*MM_tile_M;
        assert( MM_tile_K % MM_tile_N == 0); // we need this for the way we generate the sequence, because k and N is interchangable at MLP (gate-down)
    }

    Padded_QWEN4_MOE_VISION_HIDDEN_SIZE = round_up_to_multiple(_QWEN4_MOE_VISION_HIDDEN_SIZE, MM_tile_K);
    Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE = round_up_to_multiple(_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE, MM_tile_K);
    Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE = round_up_to_multiple(_QWEN4_MOE_MERGER_HIDDEN_SIZE, MM_tile_K);
    Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE = round_up_to_multiple(_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE, MM_tile_K);

    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        // print all the parameters for debug
        std::cout << "QWEN4_MOE_VISION_EMBED_DIM: " << QWEN4_MOE_VISION_EMBED_DIM << std::endl;
        std::cout << "QWEN4_MOE_VISION_NUM_HEADS: " << QWEN4_MOE_VISION_NUM_HEADS << std::endl;
        std::cout << "QWEN4_MOE_VISION_HEAD_DIM: " <<  QWEN4_MOE_VISION_HEAD_DIM << std::endl;
        std::cout << "QWEN4_MOE_VISION_HIDDEN_SIZE: " << _QWEN4_MOE_VISION_HIDDEN_SIZE << std::endl;
        std::cout << "QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE: " << _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE << std::endl;
        std::cout << "QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS: " << QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS << std::endl;
        std::cout << "QWEN4_MOE_VISION_NUM_LAYERS: " << QWEN4_MOE_VISION_NUM_LAYERS << std::endl;
        std::cout << "QWEN4_MOE_VISION_LAYER_NORM_EPSILON: " << QWEN4_MOE_VISION_LAYER_NORM_EPSILON << std::endl;
        std::cout << "QWEN4_MOE_MERGER_HIDDEN_SIZE: " << _QWEN4_MOE_MERGER_HIDDEN_SIZE << std::endl;
        std::cout << "QWEN4_MOE_VISION_OUT_HIDDEN_SIZE: " << _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE << std::endl;

        // print the padded parameters for debug
        std::cout << "Padded_QWEN4_MOE_VISION_HIDDEN_SIZE: " << Padded_QWEN4_MOE_VISION_HIDDEN_SIZE << std::endl;
        std::cout << "Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE: " << Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE << std::endl;
        std::cout << "Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE: " << Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE << std::endl;
        std::cout << "Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE: " << Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE << std::endl;

    #endif

    {
        const std::string va2_xclbin = utils::path_join(config.exec_path, "xclbins", config.model_name, "vision_attn2.xclbin");
        const char* va2_env = std::getenv("Q4M_VIS_VA2");
        this->va2 = !(va2_env && std::strcmp(va2_env, "0") == 0) && std::filesystem::exists(va2_xclbin)
            && _QWEN4_MOE_VISION_HIDDEN_SIZE == (unsigned)q4m_va2::D && QWEN4_MOE_VISION_NUM_HEADS == (unsigned)q4m_va2::heads;
        const std::string vg_xclbin = utils::path_join(config.exec_path, "xclbins", config.model_name, "vision_gemm.xclbin");
        const char* vg_env = std::getenv("Q4M_VIS_VG");
        // the weights are untiled at load with the converter's 64 x 256 tiles
        if (this->va2 && !(vg_env && std::strcmp(vg_env, "0") == 0) && std::filesystem::exists(vg_xclbin) && MM_tile_N == 64 && MM_tile_K == 256) {
            this->vg_mgr = npu->register_xclbin(vg_xclbin);
            this->vg = std::make_unique<q4m_vgemm>(this->vg_mgr);
            // runlists need preemption off
            if (!npu->is_preemption_enabled()
                && ll.ensure(this->vg_mgr, utils::path_join(config.exec_path, "xclbins", config.model_name, "q4m_vis.switches"))) {
                header_print("q4m vis", "vision attention shares the GEMM hardware context (control-packet switches)");
                this->fla2 = this->vg_mgr;
            }
        }
        if (this->va2 && !this->fla2) this->fla2 = npu->register_xclbin(va2_xclbin);
    }
    if (!this->va2) this->fla = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "vision_attn.xclbin"));
    this->proj = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "vision_mm.xclbin"));

    if (!this->va2) this->flash_attention_app = this->fla->create_app();
    this->qkv_projection_app = this->proj->create_app();
    this->o_projection_app = this->proj->create_app();
    this->mlp_fc1_app = this->proj->create_app();
    this->mlp_fc2_app = this->proj->create_app();
    this->merger_fc1_app = this->proj->create_app();
    this->merger_fc2_app = this->proj->create_app();

    // attempting to read the info that vision model needs from config.sub("vision_config")

    // resize the vectors to hold all layers weights
    norm_1_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    norm_1_bias.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    norm_2_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    norm_2_bias.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    attn_qkv_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    o_proj_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    mlp_fc1_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
    mlp_fc2_weight.resize(QWEN4_MOE_VISION_NUM_LAYERS);
}
namespace {
void vis_untile(const bf16* bo, int N, int K, uint16_t* w);
}

void Qwen4_MOEVLImageEncoder::init_weights(SafeTensors &q4nx){
    // std::cout << "Loading Qwen3VL Image Encoder weights from " << this->config.get<std::string>("vision_model_weight", "") << " ..." <<std::endl;
    q4nx.load_weights(patch_embed_proj_weight, "model.visual.patch_embed.proj.weight");
    q4nx.load_weights(patch_embed_proj_bias,"model.visual.patch_embed.proj.bias");
    q4nx.load_weights(pos_embed_weight,  "model.visual.pos_embed.weight");

    // a vision_mm BO (N bf16 biases, then the tiled [N][K] weight, vis_untile) as a vg weight of N2 rows and K2 columns:
    // its first n_real rows and K2 columns from column k0, the rest of the rows zero; the bias only with k0 = 0
    auto vg_add = [&](buffer<bf16>& bo, int N, int K, int n_real, int N2, int K2, int k0 = 0) {
        std::vector<float> bias(N2, 0.f);
        if (!k0)
            for (int n = 0; n < n_real; n++) bias[n] = static_cast<float>(bo.data()[n]);
        std::vector<uint16_t> w((size_t)N * K), w2((size_t)N2 * K2, 0);
        vis_untile(bo.data(), N, K, w.data());
        for (int n = 0; n < n_real; n++) std::memcpy(w2.data() + (size_t)n * K2, w.data() + (size_t)n * K + k0, sizeof(uint16_t) * K2);
        return vg->add_weight(w2.data(), N2, K2, bias.data());
    };
    // fc2's K (the MLP hidden) in parts of whole 128-column chunks
    static const int fc2_parts = [] {
        const char* e = std::getenv("Q4M_VIS_FC2_SPLIT");
        return e ? std::max(1, std::min(4, std::atoi(e))) : 2;
    }();
    if (vg) {
        // the patch embedding: a product of the patches' 3 x 2 x 16 x 16 values, A kept at bf16 precision (exact_a)
        const int D = _QWEN4_MOE_VISION_HIDDEN_SIZE;
        const int K = 3 * this->parent_npu_ptr->QWEN4_MOE_TEMPORAL_PATCH_SIZE * this->parent_npu_ptr->QWEN4_MOE_PATCH_SIZE
                      * this->parent_npu_ptr->QWEN4_MOE_PATCH_SIZE;
        std::vector<float> bias(D);
        for (int n = 0; n < D; n++) bias[n] = static_cast<float>(patch_embed_proj_bias.data()[n]);
        vg_embed = vg->add_weight(reinterpret_cast<const uint16_t*>(patch_embed_proj_weight.data()), D, K, bias.data(), nullptr, true);
    }

    //load each layer weights
    for(int layer_idx = 0; layer_idx < QWEN4_MOE_VISION_NUM_LAYERS; layer_idx++){
        q4nx.load_weights(
            this->norm_1_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".norm1.weight"
        );
        q4nx.load_weights(
            this->norm_1_bias[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".norm1.bias"
        );
        q4nx.load_weights(
            this->norm_2_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".norm2.weight"
        );
        q4nx.load_weights(
            this->norm_2_bias[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".norm2.bias"
        );

        this->attn_qkv_weight[layer_idx] = qkv_projection_app.create_bo_buffer<bf16>(Padded_QWEN4_MOE_VISION_HIDDEN_SIZE*(3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE) + 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
        this->o_proj_weight[layer_idx] = o_projection_app.create_bo_buffer<bf16>(Padded_QWEN4_MOE_VISION_HIDDEN_SIZE*(Padded_QWEN4_MOE_VISION_HIDDEN_SIZE) + Padded_QWEN4_MOE_VISION_HIDDEN_SIZE );

        q4nx.load_weights(this->attn_qkv_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".attn.qkv.bias",
            0
        );
        q4nx.load_weights(this->o_proj_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".attn.proj.bias",
            0
        );

        q4nx.load_weights(this->attn_qkv_weight[layer_idx],
             "model.visual.blocks." + std::to_string(layer_idx) + ".attn.qkv.weight",
             sizeof(bf16) * 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
        q4nx.load_weights(this->o_proj_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".attn.proj.weight",
            sizeof(bf16) * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
        this->attn_qkv_weight[layer_idx].sync_to_device();
        this->o_proj_weight[layer_idx].sync_to_device();

        // mlo
        this->mlp_fc1_weight[layer_idx] = mlp_fc1_app.create_bo_buffer<bf16>(Padded_QWEN4_MOE_VISION_HIDDEN_SIZE*Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE
             + Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE);
        this->mlp_fc2_weight[layer_idx] = mlp_fc2_app.create_bo_buffer<bf16>(Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            + Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);

        q4nx.load_weights(this->mlp_fc1_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc1.bias",
            0
        );
        q4nx.load_weights(this->mlp_fc2_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc2.bias",
            0
        );

        q4nx.load_weights(this->mlp_fc1_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc1.weight",
            sizeof(bf16) * Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE
        );
        q4nx.load_weights(this->mlp_fc2_weight[layer_idx],
            "model.visual.blocks." + std::to_string(layer_idx) + ".mlp.linear_fc2.weight",
            sizeof(bf16) * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
        this->mlp_fc1_weight[layer_idx].sync_to_device();
        this->mlp_fc2_weight[layer_idx].sync_to_device();
        if (vg) {
            const int H = Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, I = Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE;
            const int D = _QWEN4_MOE_VISION_HIDDEN_SIZE, Ir = _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE;
            std::vector<int> fc2;
            const int chunks = I / 128;
            for (int p = 0, c0 = 0; p < fc2_parts; p++) {
                const int c1 = chunks * (p + 1) / fc2_parts;
                fc2.push_back(vg_add(mlp_fc2_weight[layer_idx], H, I, D, D, (c1 - c0) * 128, c0 * 128));
                c0 = c1;
            }
            vg_layers.push_back({vg_add(attn_qkv_weight[layer_idx], 3 * H, H, 3 * D, 3 * D, D), vg_add(o_proj_weight[layer_idx], H, H, D, D, D),
                                 vg_add(mlp_fc1_weight[layer_idx], I, H, Ir, I, D), std::move(fc2)});
        }
    }
    q4nx.load_weights(
        this->merger_norm_weight,
        "model.visual.merger.norm.weight"
    );
    q4nx.load_weights(
        this->merger_norm_bias,
        "model.visual.merger.norm.bias"
    );

    this->merger_fc1_weight = merger_fc1_app.create_bo_buffer<bf16>(
        Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE*Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE+Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE

    );
    this->merger_fc2_weight = merger_fc2_app.create_bo_buffer<bf16>(
        Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE* Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE + Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE
    );
    q4nx.load_weights(this->merger_fc1_weight,
        "model.visual.merger.linear_fc1.bias",
        0
    );
    q4nx.load_weights(this->merger_fc2_weight,
        "model.visual.merger.linear_fc2.bias",
        0
    );
    q4nx.load_weights(this->merger_fc1_weight,
        "model.visual.merger.linear_fc1.weight",
        sizeof(bf16) * Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE
    );
    q4nx.load_weights(this->merger_fc2_weight,
        "model.visual.merger.linear_fc2.weight",
        sizeof(bf16) * Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE
    );
    if (vg) {
        const int MH = Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE, OH = Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;
        vg_mfc1 = vg_add(merger_fc1_weight, MH, MH, _QWEN4_MOE_MERGER_HIDDEN_SIZE, MH, MH);
        vg_mfc2 = vg_add(merger_fc2_weight, OH, MH, _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE, OH, MH);
    }
}

namespace {
// n a multiple of 16
inline __m512 load_bf16x16(const bf16* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
void bf16_row_to_float(const bf16* x, float* y, int n) {
    for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, load_bf16x16(x + i));
}
// round to nearest even
void float_row_to_bf16(const float* x, bf16* y, int n) {
    for (int i = 0; i < n; i += 16) {
        __m512i v = _mm512_castps_si512(_mm512_loadu_ps(x + i));
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(v, 16), _mm512_set1_epi32(1));
        v = _mm512_srli_epi32(_mm512_add_epi32(v, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff))), 16);
        _mm256_storeu_si256((__m256i*)(y + i), _mm512_cvtepi32_epi16(v));
    }
}
// y [0, n) = layernorm(x [0, n)) w + b, y [n, n_pad) = 0; n, n_pad multiples of 16
void layernorm_row(const float* x, int n, int n_pad, const bf16* w, const bf16* b, float eps, float* y) {
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(x + i));
    const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(s) / n);
    __m512 v = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(x + i), mean);
        v = _mm512_fmadd_ps(d, d, v);
    }
    const __m512 rstd = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(v) / n + eps));
    for (int i = 0; i < n; i += 16) {
        __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), mean), rstd);
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(d, load_bf16x16(w + i), load_bf16x16(b + i)));
    }
    for (int i = n; i < n_pad; i += 16) _mm512_storeu_ps(y + i, _mm512_setzero_ps());
}

// A vision_mm weight BO: N biases, then W in [N / tn][K / tk][tn][tk] tiles (the converter's vision_mm_weight_rearrange);
// tn = VISION_MM_TILE_N, tk = VISION_MM_TILE_K, N and K multiples of them
constexpr int vis_tn = 64, vis_tk = 256;
inline size_t vis_w_at(int K, int n, int k) {
    return ((size_t)(n / vis_tn) * (K / vis_tk) + k / vis_tk) * (vis_tn * vis_tk) + (size_t)(n % vis_tn) * vis_tk + k % vis_tk;
}
// the weight of such a BO as [N][K] row-major
void vis_untile(const bf16* bo, int N, int K, uint16_t* w) {
    const uint16_t* t = reinterpret_cast<const uint16_t*>(bo + N);
    #pragma omp parallel for
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k += vis_tk) std::memcpy(w + (size_t)n * K + k, t + vis_w_at(K, n, k), sizeof(uint16_t) * vis_tk);
}
// Q4M_VIS_VG_CHECK=1 (debug): y = W x + b from such a BO
void vg_ref(const bf16* bo, int N, int K, const float* x, float* y) {
    for (int n = 0; n < N; n++) {
        double s = static_cast<float>(bo[n]);
        for (int k = 0; k < K; k++) s += (double)static_cast<float>(bo[N + vis_w_at(K, n, k)]) * x[k];
        y[n] = (float)s;
    }
}
// Q4M_VIS_TRACE=1 (debug): per-layer hidden-state stats, row-major [rows][ld] of n used columns
template <typename T>
void vis_trace(const char* tag, int l, const T* h, int rows, int ld, int n) {
    static const bool on = std::getenv("Q4M_VIS_TRACE") != nullptr;
    if (!on) return;
    double mx = 0, tot = 0, best = 0; int br = 0;
    for (int r = 0; r < rows; r++) {
        double s = 0;
        for (int k = 0; k < n; k++) { double v = static_cast<float>(h[(size_t)r * ld + k]); s += v * v; mx = std::max(mx, std::fabs(v)); }
        tot += s;
        if (s > best) { best = s; br = r; }
    }
    auto rr = [&](int r) { double s = 0; for (int k = 0; k < n; k++) { double v = static_cast<float>(h[(size_t)r * ld + k]); s += v * v; } return std::sqrt(s / n); };
    std::printf("[q4m vis trace] %s L%d rms %.4g max %.4g maxrow %d (%.4g) rows0/mid/last %.4g %.4g %.4g\n", tag, l, std::sqrt(tot / ((double)rows * n)),
                mx, br, std::sqrt(best / n), rr(0), rr(rows / 2), rr(rows - 1));
}
// Q4M_VIS_VG_CHECK=1 (debug): rel rms error of every row of (h - h0) against W x + b, x = xf(r)
template <typename XF>
void vg_check_rows(const char* what, const bf16* bo, int N, int K, int D, const float* h, const float* h0, int ld, int rows, XF xf) {
    std::vector<float> err(rows);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int r = 0; r < rows; r++) {
        std::vector<float> x(K), y(N);
        xf(r, x.data());
        vg_ref(bo, N, K, x.data(), y.data());
        double e = 0, s = 0;
        for (int k = 0; k < D; k++) { double d = (double)h[(size_t)r * ld + k] - h0[(size_t)r * ld + k]; e += (d - y[k]) * (d - y[k]); s += (double)y[k] * y[k]; }
        err[r] = (float)std::sqrt(e / (s + 1e-30));
    }
    int bad = 0, worst = 0;
    for (int r = 0; r < rows; r++) { bad += err[r] > 0.02f; if (err[r] > err[worst]) worst = r; }
    std::printf("[q4m vg check] %s all rows: %d rows above 2%%, worst row %d err %.4g\n", what, bad, worst, err[worst]);
    for (int r = 0, n = 0; r < rows && n < 8; r++) if (err[r] > 0.02f) { std::printf("  bad row %d err %.4g\n", r, err[r]); n++; }
}
void vg_cmp(const char* what, const float* a, const float* ref, int n) {
    double e = 0, r = 0;
    for (int i = 0; i < n; i++) { e += (double)(a[i] - ref[i]) * (a[i] - ref[i]); r += (double)ref[i] * ref[i]; }
    std::printf("[q4m vg check] %s rel rms err %.4g (ref rms %.4g) a[0..3] %g %g %g %g ref %g %g %g %g\n", what, std::sqrt(e / (r + 1e-30)),
                std::sqrt(r / n), a[0], a[1], a[2], a[3], ref[0], ref[1], ref[2], ref[3]);
}

// Q4M_VIS_PROF=1: the encoder's stages summed over the layers, printed once per encode (us)
struct vis_prof {
    enum { SETUP, EMBED, LN1, QKV_W, QKV, ROPE, MHA, O_W, O, RES_LN2, FC_W, FC1, FC2, RES2, MERGER, N };
    const bool on = std::getenv("Q4M_VIS_PROF") != nullptr;
    double us[N] = {};
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), start = t0;
    void tick(int s) {
        if (!on) return;
        auto t = std::chrono::steady_clock::now();
        us[s] += std::chrono::duration<double, std::micro>(t - t0).count();
        t0 = t;
    }
    void print(int seq_len) const {
        if (!on) return;
        static const char* name[N] = {"setup", "embed", "ln1", "qkv_w", "qkv", "rope", "mha", "o_w", "o",
                                      "res_ln2", "fc_w", "fc1", "fc2", "res2", "merger"};
        double total = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        printf("[q4m vis] seq %d total %.1f ms:", seq_len, total / 1e3);
        for (int i = 0; i < N; i++) printf(" %s %.1f", name[i], us[i] / 1e3);
        printf("\n");
        fflush(stdout);
    }
};
}

std::vector<std::vector<bf16>> Qwen4_MOEVLImageEncoder::encode( void* image_payload_ptr)
{
    if (vg) return encode_vg(image_payload_ptr);
    vis_prof vp;
    //
    //DEBUG
    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
    SafeTensors reference_tensor(this->model_path + "/vision_data_prefill_9b.safetensors");
    std::cout << "debug Qwen4_MOEVLImageEncoder::encode called with image_payload_ptr: " << image_payload_ptr << std::endl;
    #endif
    auto encoder_start_time = std::chrono::high_resolution_clock::now();

    qwen4_moe_image_payload_t* image_payload = (qwen4_moe_image_payload_t*)image_payload_ptr;
    std::vector<std::vector<bf16>> final_res;

    std::vector<std::vector<int32_t>> image_grid_thw;
    std::vector<float> cos_emb;
    std::vector<float> sin_emb;
    int seq_len = 0;
    int seq_len_of_last_image = 0;
    for(auto img: image_payload->images ){
        int t = img.grid_h * img.grid_w;
        seq_len += t;
        seq_len_of_last_image = t;
        image_grid_thw.push_back({1, img.grid_h, img.grid_w});
    }

    int seq_len_padded = round_up_to_multiple(seq_len_of_last_image, va2 ? 1 : (int)vision_L_padded_requirement_for_attention) - seq_len_of_last_image;
    seq_len_padded += seq_len;
    seq_len_padded = round_up_to_multiple(seq_len_padded, seq_len_pad_requirement_for_MM);

    // va2: image i's queries are rows [start, start + L) of the attention output; its call also writes the padding rows
    // up to start + lq_pad(L), which the next image's call overwrites (calls run in image order).
    struct va2_image { int L; int start; size_t q_off; size_t kv_off; };
    std::vector<va2_image> va2_images;
    size_t attn_rows = seq_len_padded;
    if (va2){
        int start = 0;
        size_t q_off = 0, kv_off = 0;
        for (auto& img : image_payload->images){
            const int L = img.grid_h * img.grid_w;
            va2_images.push_back({L, start, q_off, kv_off});
            attn_rows = std::max(attn_rows, (size_t)(start + q4m_va2::lq_pad(L)));
            start += L;
            q_off += q4m_va2::q_bytes(L);
            kv_off += q4m_va2::kv_bytes(L);
        }
    }

    int merger_seq_len = (seq_len*_QWEN4_MOE_VISION_HIDDEN_SIZE) / (_QWEN4_MOE_MERGER_HIDDEN_SIZE); //NOTE: use the unpadded version for calculation
    int merger_seq_len_padded = round_up_to_multiple(merger_seq_len, seq_len_pad_requirement_for_MM);

    #if DEBUG_PRINT_ENCODE_TIME_DETAIL
        std::cout <<  "Total seq len: " << seq_len << std::endl;
        std::cout <<  "Total seq len padded: " << seq_len_padded << std::endl;
    #endif
    hidden_state.resize((size_t)seq_len_padded * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
    memset(hidden_state.data(), 0, hidden_state.size() * sizeof(bf16)); // clear the buffer to avoid reading uninitialized data in case of partial tiles

    {
        bool ADD_BIAS= true;

        // pre-generate the mm runtime sequence
        generate_mm_sequence<bf16, bf16>(*this->qkv_projection_app.seq(),
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,    3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 0,
                ENABLE_QKV_REORDER, QWEN4_MOE_VISION_HEAD_DIM
        );

        generate_mm_sequence<bf16, bf16>(*this->o_projection_app.seq(),
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,  Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 0,
                false,0
        );
        generate_mm_sequence<bf16, bf16>(*this->mlp_fc1_app.seq(),
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,  Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 1,
                false,0
        );

        generate_mm_sequence<bf16, bf16>(*this->mlp_fc2_app.seq(),
                seq_len_padded,  Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE,  Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 0,
                false,0
        );

        generate_mm_sequence<bf16, bf16>(*this->merger_fc1_app.seq(),
                merger_seq_len_padded, Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE,  Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 1, // gelu
                false,0
        );
        generate_mm_sequence<bf16, bf16>(*this->merger_fc2_app.seq(),
                merger_seq_len_padded, Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE,  Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE,
                MM_tile_M,MM_tile_K,MM_tile_N,
                8,8,8,
                rtp_address, rtp_sync_lock_id,
                MM_ROW_SIZE,MM_COL_SIZE,
                0,0,0,
                IS_B_ROW_MAJOR, ENABLE_AXI4, true, // set to false for all time
                ADD_BIAS, 0,
                false,0
        );

        if (va2){
#if !defined(FLM_USE_HRX)
            va2_rl.reset();   // (its runs carry the sequences below)
#endif
            while (va2_apps.size() < va2_images.size()) va2_apps.push_back(this->fla2->create_app());
            for (size_t i = 0; i < va2_images.size(); i++){
                const va2_image& im = va2_images[i];
                q4m_va2::gen_seq(va2_apps[i].seq(), im.L, (size_t)im.start, im.q_off, im.kv_off, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
            }
        }
        else gen_mha_vision_attention(
            this->flash_attention_app.seq(),
            image_grid_thw,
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

            this
        );
    }

    {
        // initialize the remainig buffer
        mm_qkv_input = qkv_projection_app.create_bo_buffer<bf16>((size_t)seq_len_padded * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
        mm_qkv_output_mha_input = qkv_projection_app.create_bo_buffer<bf16>((size_t)seq_len_padded*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE*3);
        mha_qkv_output_mm_o_input = o_projection_app.create_bo_buffer<bf16>(attn_rows * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
        if (va2){
            const va2_image& last = va2_images.back();
            va2_q = va2_apps[0].create_bo_buffer<uint8_t>(last.q_off + q4m_va2::q_bytes(last.L));
            va2_kv = va2_apps[0].create_bo_buffer<uint8_t>(last.kv_off + q4m_va2::kv_bytes(last.L));
            // rope_pack writes only the rows of real tokens: the padding stays zero
            memset(va2_q.data(), 0, va2_q.size());
            memset(va2_kv.data(), 0, va2_kv.size());
        }
        mm_o_output_fc1_proj_input = o_projection_app.create_bo_buffer<bf16>((size_t)seq_len_padded * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
        mm_fc1_output_fc2_input = mlp_fc1_app.create_bo_buffer<bf16>((size_t)seq_len_padded * Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE);
        mm_fc2_output = mlp_fc2_app.create_bo_buffer<bf16>((size_t)seq_len_padded * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);

        merger_fc1_input = merger_fc1_app.create_bo_buffer<bf16>((size_t)merger_seq_len_padded*Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE);
        merger_fc1_output_fc2_input = merger_fc1_app.create_bo_buffer<bf16>( (size_t)merger_seq_len_padded*Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE);
        merger_fc2_output = merger_fc2_app.create_bo_buffer<bf16>( (size_t)merger_seq_len_padded*Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE);

        memset(mm_qkv_input.data(), 0, mm_qkv_input.size() * sizeof(bf16));
        mm_qkv_input.sync_to_device();
        memset(mm_o_output_fc1_proj_input.data(), 0, mm_o_output_fc1_proj_input.size() * sizeof(bf16));
        mm_o_output_fc1_proj_input.sync_to_device();
        memset(mm_fc1_output_fc2_input.data(), 0, mm_fc1_output_fc2_input.size() * sizeof(bf16));
        mm_fc1_output_fc2_input.sync_to_device();
        memset(mm_fc2_output.data(), 0, mm_fc2_output.size() * sizeof(bf16));
        mm_fc2_output.sync_to_device();

        memset(mm_qkv_output_mha_input.data(), 0, mm_qkv_output_mha_input.size() * sizeof(bf16));
        mm_qkv_output_mha_input.sync_to_device();
        memset(mha_qkv_output_mm_o_input.data(), 0, mha_qkv_output_mm_o_input.size() * sizeof(bf16));
        mha_qkv_output_mm_o_input.sync_to_device();
    }
    vp.tick(vis_prof::SETUP);

    DEBUG_BLOCK(
        1,
        std::cout << "seq_len: " << seq_len << std::endl;
        std::cout << "seq_len_padded: " << seq_len_padded << std::endl;
        std::cout << "merger_seq_len: " << merger_seq_len << std::endl;
        std::cout << "merger_seq_len_padded: " << merger_seq_len_padded << std::endl;
    )

    auto time_start_patch_embed = std::chrono::high_resolution_clock::now();
    std::vector<bf16> patch_embed = conv3d_patch_embed_avx512_max_performance(
        image_payload->_data__processed.data(),
        patch_embed_proj_weight.data(),
        patch_embed_proj_bias.data(),
        seq_len,
        3, // r, g, b
        QWEN4_MOE_VISION_EMBED_DIM,
        this->parent_npu_ptr->QWEN4_MOE_TEMPORAL_PATCH_SIZE,
        this->parent_npu_ptr->QWEN4_MOE_PATCH_SIZE
    );
    auto time_end_patch_embed = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto duration_patch_embed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_patch_embed - time_start_patch_embed).count();
        std::cout << "Patch embedding time: " << duration_patch_embed << " ms" << std::endl;
    #endif

    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        std::cout << "Error after patch embedding comparison:" << std::endl;
        buffer<bf16> after_patch_embed;
        reference_tensor.load_weights(
            after_patch_embed,
            "hidden_states_after_patch_embed"
        );
        print_error_metrics<bf16, bf16>(
            patch_embed.data(), after_patch_embed.data(),
                1,
                seq_len, QWEN4_MOE_VISION_EMBED_DIM,
                seq_len, QWEN4_MOE_VISION_EMBED_DIM
        );

    #endif

    auto time_start_pos_emb = std::chrono::high_resolution_clock::now();
    std::vector<bf16>  pos_embeds =  fast_pos_embed_interpolate(
        image_grid_thw,
        pos_embed_weight.data(),
        std::sqrt(QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS),
        QWEN4_MOE_VISION_EMBED_DIM,
        this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE
    );
    auto time_end_pos_emb = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto duration_pos_emb = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_pos_emb - time_start_pos_emb).count();
        std::cout << "Position embedding time: " << duration_pos_emb << " ms" << std::endl;
    #endif

    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        // compare with the reference
        std::cout << "Error after pos embed comparison:" << std::endl;
        buffer<bf16> after_pos_embed;
        reference_tensor.load_weights(
            after_pos_embed,
            "pos_embeds"
        );
        print_error_metrics<bf16, bf16>(
            pos_embeds.data(), after_pos_embed.data(),
            1,
            seq_len, QWEN4_MOE_VISION_EMBED_DIM,
            seq_len, QWEN4_MOE_VISION_EMBED_DIM
        );
    #endif

    auto time_start_pose_embed_plus_patch_embed = std::chrono::high_resolution_clock::now();
    // simd_add(
    //     patch_embed.data(), pos_embeds.data(),
    //     hidden_state.data(), seq_len *QWEN4_MOE_VISION_HIDDEN_SIZE
    // );
    //note: because patch_embed is seq_len * _QWEN4_MOE_VISION_EMBED_DIM, and hidden_state is seq_len * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
    assert(QWEN4_MOE_VISION_EMBED_DIM  == _QWEN4_MOE_VISION_HIDDEN_SIZE);
    for(int ll = 0; ll < seq_len; ll++){
        simd_add(
            patch_embed.data() + ll * QWEN4_MOE_VISION_EMBED_DIM,
            pos_embeds.data() + ll * QWEN4_MOE_VISION_EMBED_DIM,
            hidden_state.data() + ll * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
            QWEN4_MOE_VISION_EMBED_DIM
        );
    }

    auto time_end_pose_embed_plus_patch_embed = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto duration_pos_embed_plus_patch_embed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_pose_embed_plus_patch_embed - time_start_pose_embed_plus_patch_embed).count();
        std::cout << "Position embedding plus patch embedding time: " << duration_pos_embed_plus_patch_embed << " ms" << std::endl;
    #endif

    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        // compare with the reference
        std::cout << "Error after hidden_states_plus_pos_embeds:" << std::endl;
        buffer<bf16> after_pos_embed_plus_patch_embed;
        reference_tensor.load_weights(
            after_pos_embed_plus_patch_embed,
            "hidden_states_after_adding_pos_emb"
        );
        print_error_metrics<bf16, bf16>(
            hidden_state.data(), after_pos_embed_plus_patch_embed.data(),
            1,
            seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
            seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
    #endif

    auto time_Start_rotary_pos_emb = std::chrono::high_resolution_clock::now();
    std::vector<float> rotary_pos_emb = rot_pos_emb_float(
        image_grid_thw,
        this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE,           // spatial_merge_size = 2
        QWEN4_MOE_VISION_HEAD_DIM / 2           // rot_dim = 64 / 2 = 32
    );
    auto time_end_rotary_pos_emb = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto duration_rotary_pos_emb = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_rotary_pos_emb - time_Start_rotary_pos_emb).count();
        std::cout << "Rotary position embedding time: " << duration_rotary_pos_emb << " ms" << std::endl;
    #endif

    auto time_start_cos_sine_pose_emb = std::chrono::high_resolution_clock::now();
    cos_sine_pose_emb(rotary_pos_emb, cos_emb, sin_emb, QWEN4_MOE_VISION_HEAD_DIM);
    auto time_end_cos_sine_pose_emb = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto duration_cos_sine_pose_emb = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_cos_sine_pose_emb - time_start_cos_sine_pose_emb).count();
        std::cout << "Cosine and Sine embedding computation time: " << duration_cos_sine_pose_emb << " ms" << std::endl;
    #endif
    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        // compare with the reference
        buffer<float> position_embeddings_cos_ptr;
        reference_tensor.load_weights(
            position_embeddings_cos_ptr,
            "position_embeddings_cos"
        );
        buffer<float> position_embeddings_sin_ptr;
        reference_tensor.load_weights(
            position_embeddings_sin_ptr,
            "position_embeddings_sin"
        );
        std::cout << "Error after position_embeddings_cos comparison:" << std::endl;
        print_error_metrics<float, float>(
            cos_emb.data(), position_embeddings_cos_ptr.data(),
            1,
            seq_len, QWEN4_MOE_VISION_HEAD_DIM,
            seq_len, QWEN4_MOE_VISION_HEAD_DIM
        );

        std::cout << "Error after position_embeddings_sin comparison:" << std::endl;
        print_error_metrics<float, float>(
            sin_emb.data(), position_embeddings_sin_ptr.data(),
            1,
            seq_len, QWEN4_MOE_VISION_HEAD_DIM,
            seq_len, QWEN4_MOE_VISION_HEAD_DIM
        );

    #endif
    residual_buffer.resize(hidden_state.size());
    // set residual buffer to 0
    memset(residual_buffer.data(), 0, sizeof(bf16)* residual_buffer.size());
    DEBUG_BLOCK(1,
    header_print_r("DEBUG", "Before all layers, hidden states");
    utils::print_matrix(hidden_state, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
    )

    constexpr bool DEBUG_NO_REGRESSION_ERROR = false;
    vp.tick(vis_prof::EMBED);

    for(int layer_idx = 0; layer_idx < QWEN4_MOE_VISION_NUM_LAYERS; layer_idx++){

    #if DEBUG_PRINT_ENCODE_TIME_DETAIL
            if  (DEBUG_NO_REGRESSION_ERROR && layer_idx!=0){
                // each layer, copy from the reference

                buffer<bf16> hidden_state_reference;
                reference_tensor.load_weights(
                    hidden_state_reference,
                    "residual_1_" + std::to_string(layer_idx) //
                );
                // memcpy(hidden_state.data(), hidden_state_reference.data(), sizeof(bf16)* seq_len* QWEN4_MOE_VISION_HIDDEN_SIZE);
                for(int ll = 0; ll < seq_len; ll++){
                    memcpy(
                        hidden_state.data() + ll * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                        hidden_state_reference.data() + ll * _QWEN4_MOE_VISION_HIDDEN_SIZE,
                        sizeof(bf16)* _QWEN4_MOE_VISION_HIDDEN_SIZE
                    );
                }
            }

    #endif

        memcpy(residual_buffer.data(), hidden_state.data(), sizeof(bf16)* seq_len* Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);

        // first, do the norm_1 output
        auto time_start_layernorm1 = std::chrono::high_resolution_clock::now();
        layernorm_parallel(
            seq_len,
            _QWEN4_MOE_VISION_HIDDEN_SIZE,
            Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
            hidden_state.data(),
            norm_1_weight[layer_idx].data(),
            norm_1_bias[layer_idx].data(),
            QWEN4_MOE_VISION_LAYER_NORM_EPSILON,
            mm_qkv_input.data()  // Use separate output buffer!
        );
        auto time_end_layernorm1 = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_layernorm1 = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_layernorm1 - time_start_layernorm1).count();
            std::cout << "Layer norm 1 time for layer " << layer_idx << ": " << duration_layernorm1 << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference
            std::cout << "Error after layernorm 1 comparison:" << std::endl;
            buffer<bf16> after_layernorm1;
            reference_tensor.load_weights(
                after_layernorm1,
                  "norm_1_" + std::to_string(layer_idx)
            );
            std::cout << "Error after norm1 layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16,bf16>(
                mm_qkv_input.data(), after_layernorm1.data(),  // Compare mm_qkv buffer which has norm output
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );

        #endif

        vp.tick(vis_prof::LN1);
        auto time_start_qkv_projection = std::chrono::high_resolution_clock::now();
        mm_qkv_input.sync_to_device();
        attn_qkv_weight[layer_idx].sync_to_device();
        vp.tick(vis_prof::QKV_W);
        qkv_projection_app( mm_qkv_input,  attn_qkv_weight[layer_idx], mm_qkv_output_mha_input   );
        mm_qkv_output_mha_input.sync_from_device();
        // Q4M_VIS_VG_CHECK=1 (debug): the old products against y = W x + b, layer 0, three rows
        static const bool old_check = std::getenv("Q4M_VIS_VG_CHECK") != nullptr;
        const bool ochk = old_check && layer_idx == 0;
        const int oH = Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, oD = _QWEN4_MOE_VISION_HIDDEN_SIZE, oI = Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE;
        const int orow[3] = {0, seq_len / 2, seq_len - 1};
        auto old_cmp = [&](const char* what, const bf16* bo, int N, int K, const bf16* x, int ldx, const bf16* y, int ldy, int n, bool gelu) {
            std::vector<float> xf(K), yr(N), ya(N);
            for (int r : orow) {
                bf16_row_to_float(x + (size_t)r * ldx, xf.data(), K);
                vg_ref(bo, N, K, xf.data(), yr.data());
                if (gelu) for (float& v : yr) v = 0.5f * v * (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                bf16_row_to_float(y + (size_t)r * ldy, ya.data(), (n + 15) / 16 * 16);
                vg_cmp(what, ya.data(), yr.data(), n);
            }
        };
        if (ochk) old_cmp("old qkv", attn_qkv_weight[0].data(), 3 * oH, oH, mm_qkv_input.data(), oH, mm_qkv_output_mha_input.data(), 3 * oH, 3 * oD, false);
        vp.tick(vis_prof::QKV);
        DEBUG_BLOCK(1,
        if (layer_idx == 0) {
            header_print_r("DEBUG", "After QKV projection, before adding bias, hidden states");
            utils::print_matrix(mm_qkv_output_mha_input, 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
        }
        )
        auto time_end_qkv_projection = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_qkv_projection = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_qkv_projection - time_start_qkv_projection).count();
            std::cout << "QKV projection time for layer " << layer_idx << ": " << duration_qkv_projection << " ms" << std::endl;
        #endif
        auto time_start_add_qkv_bias = std::chrono::high_resolution_clock::now();
        // perform the add bias of q,k,v bias - ONLY process seq_len, not seq_len_padded!
        // for(int l = 0;  l < seq_len; l++){
        //     simd_add(
        //         mm_qkv_output_mha_input.data() + l * (3*QWEN4_MOE_VISION_HIDDEN_SIZE),
        //         attn_qkv_weight[layer_idx].data(),
        //         mm_qkv_output_mha_input.data() + l * (3*QWEN4_MOE_VISION_HIDDEN_SIZE),
        //         3*QWEN4_MOE_VISION_HIDDEN_SIZE
        //     );
        // }
        auto time_end_add_qkv_bias = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_add_qkv_bias = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_add_qkv_bias - time_start_add_qkv_bias).count();
            std::cout << "Add QKV bias time for layer " << layer_idx << ": " << duration_add_qkv_bias << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference

            buffer<bf16> after_qkv_projection;
            reference_tensor.load_weights(
                after_qkv_projection,
                "vision_attention_qkv_mm_with_bias_" + std::to_string(layer_idx)
            );
            std::cout << "Error after qkv mm layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mm_qkv_output_mha_input.data(), after_qkv_projection.data(),
                1,
                seq_len, 3*_QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );

        #endif

        // now apply rope to q, k
        auto time_start_rotary_pos_emb_application = std::chrono::high_resolution_clock::now();
        // if(ENABLE_QKV_REORDER){
        //     apply_rotary_pos_emb_vision_inplace_reordered(
        //         mm_qkv_output_mha_input.data(),
        //         cos_emb.data(),
        //         sin_emb.data(),
        //         seq_len,
        //         seq_len_padded,
        //         _QWEN4_MOE_VISION_HIDDEN_SIZE,
        //         Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
        //         QWEN4_MOE_VISION_NUM_HEADS
        //     );
        // }else{
        if (va2){
            // rope, the softmax scale (exp2 domain) and bfp16 packing of q / K / V^T in one pass
            const float q_scale = 1.4426950408889634f / std::sqrt((float)q4m_va2::dh);
            for (const va2_image& im : va2_images){
                q4m_va2::rope_pack(
                    mm_qkv_output_mha_input.data() + (size_t)im.start * 3 * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                    3 * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
                    cos_emb.data() + (size_t)im.start * q4m_va2::dh, sin_emb.data() + (size_t)im.start * q4m_va2::dh,
                    im.L, q_scale,
                    va2_q.data() + im.q_off, va2_kv.data() + im.kv_off
                );
            }
        }
        else
            apply_rotary_pos_emb_vision_inplace(
                mm_qkv_output_mha_input.data(),
                cos_emb.data(),
                sin_emb.data(),
                seq_len,
                seq_len_padded,
                _QWEN4_MOE_VISION_HIDDEN_SIZE,
                Padded_QWEN4_MOE_VISION_HIDDEN_SIZE * 3,
                QWEN4_MOE_VISION_NUM_HEADS
            );
        // }

        auto time_end_rotary_pos_emb_application = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_rotary_pos_emb_application = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_rotary_pos_emb_application - time_start_rotary_pos_emb_application).count();
            std::cout << "Rotary position embedding application time for layer " << layer_idx << ": " << duration_rotary_pos_emb_application << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference
            buffer<bf16> after_q_rope;
            reference_tensor.load_weights(
                after_q_rope,
                "vision_attention_q_rotary_" + std::to_string(layer_idx)
            );
            std::cout << "Error after rotary position embedding application on qkv for layer " << layer_idx << " comparison:" << std::endl;

            print_error_metrics<bf16, bf16>(
                mm_qkv_output_mha_input.data(), after_q_rope.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );

            buffer<bf16> after_k_rope;
            reference_tensor.load_weights(
                after_k_rope,
                "vision_attention_k_rotary_" + std::to_string(layer_idx)
            );
            std::cout << "Error after rotary position embedding application on k for layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mm_qkv_output_mha_input.data() + _QWEN4_MOE_VISION_HIDDEN_SIZE, after_k_rope.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, 3*Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );

        #endif

        // now mha
        vp.tick(vis_prof::ROPE);
        auto time_start_mha = std::chrono::high_resolution_clock::now();
        if (va2){
            va2_q.sync_to_device();
            va2_kv.sync_to_device();
            // the host never reads the attention output: it goes straight to the o projection, no syncs
            for (size_t i = 0; i < va2_images.size(); i++) va2_apps[i](mha_qkv_output_mm_o_input, va2_q, va2_kv);        }
        else {
            mm_qkv_output_mha_input.sync_to_device();
            mha_qkv_output_mm_o_input.sync_to_device();
            flash_attention_app(mha_qkv_output_mm_o_input, mm_qkv_output_mha_input);
            mha_qkv_output_mm_o_input.sync_from_device();
        }
        vp.tick(vis_prof::MHA);

        DEBUG_BLOCK(1,
        if (layer_idx == 0) {
            header_print_r("DEBUG", "After MHA");
            buffer<bf16> temp = buffer<bf16>(mha_qkv_output_mm_o_input.data() + (seq_len - 2) * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, (size_t)(seq_len_padded - (seq_len - 2)) * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE); // only print the q part which is the same as mha output
            utils::print_matrix(temp, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
        }
        )

        auto time_end_mha = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_mha = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_mha - time_start_mha).count();
            std::cout << "MHA time for layer " << layer_idx << ": " << duration_mha << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference
            buffer<bf16> after_attention_output_ptr;
            reference_tensor.load_weights(
                after_attention_output_ptr,
                "vision_attention_output" + std::to_string(layer_idx)
            );
            std::cout << "Error after attention output layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mha_qkv_output_mm_o_input.data(), after_attention_output_ptr.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );
        #endif

        // now the o projection
        auto time_start_o_projection = std::chrono::high_resolution_clock::now();
        if (!va2) mha_qkv_output_mm_o_input.sync_to_device();
        o_proj_weight[layer_idx].sync_to_device();
        vp.tick(vis_prof::O_W);
        o_projection_app( mha_qkv_output_mm_o_input,  o_proj_weight[layer_idx], mm_o_output_fc1_proj_input   );
        mm_o_output_fc1_proj_input.sync_from_device();
        if (ochk) old_cmp("old o", o_proj_weight[0].data(), oH, oH, mha_qkv_output_mm_o_input.data(), oH, mm_o_output_fc1_proj_input.data(), oH, oD, false);
        vp.tick(vis_prof::O);

        DEBUG_BLOCK(1,
        if (layer_idx == 0) {
            header_print_r("DEBUG", "After O projection:");
            utils::print_matrix(mm_o_output_fc1_proj_input, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
        }
        )

        auto time_end_o_projection = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_o_projection = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_o_projection - time_start_o_projection).count();
            std::cout << "O projection time for layer " << layer_idx << ": " << duration_o_projection << " ms" << std::endl;
        #endif
        // add the bias
        auto time_start_add_o_proj_bias = std::chrono::high_resolution_clock::now();
        // for(int l = 0;  l < seq_len; l++){
        //     simd_add(
        //         mm_o_output_fc1_proj_input.data() + l * (QWEN4_MOE_VISION_HIDDEN_SIZE),
        //         o_proj_weight[layer_idx].data(),
        //         mm_o_output_fc1_proj_input.data() + l * (QWEN4_MOE_VISION_HIDDEN_SIZE),
        //         QWEN4_MOE_VISION_HIDDEN_SIZE
        //     );
        // }
        auto time_end_add_o_proj_bias = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_add_o_proj_bias = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_add_o_proj_bias - time_start_add_o_proj_bias).count();
            std::cout << "Add o projection bias time for layer " << layer_idx << ": " << duration_add_o_proj_bias << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference
            buffer<bf16> after_o_project_ptr;
            reference_tensor.load_weights(
                after_o_project_ptr,
                "vision_attention_output_proj_" + std::to_string(layer_idx)
            );
            std::cout << "Error after o projection layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mm_o_output_fc1_proj_input.data(), after_o_project_ptr.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );
        #endif

        auto time_start_residual_add_1 = std::chrono::high_resolution_clock::now();
        simd_add(
            mm_o_output_fc1_proj_input.data(),
            residual_buffer.data(),
            hidden_state.data(),
            (size_t)seq_len * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
        auto time_end_residual_add_1 = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_residual_add_1 = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_residual_add_1 - time_start_residual_add_1).count();
            std::cout << "Residual add 1 time for layer " << layer_idx << ": " << duration_residual_add_1 << " ms" << std::endl;
        #endif
        memcpy(
            residual_buffer.data(),
            hidden_state.data(),
            sizeof(bf16) * seq_len * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );

        // norm2
        auto time_start_layernorm2 = std::chrono::high_resolution_clock::now();
        layernorm_parallel(
            seq_len,
            _QWEN4_MOE_VISION_HIDDEN_SIZE,
            Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
            hidden_state.data(),
            norm_2_weight[layer_idx].data(),
            norm_2_bias[layer_idx].data(),
            QWEN4_MOE_VISION_LAYER_NORM_EPSILON,
            mm_o_output_fc1_proj_input.data()
        );
        auto time_end_layernorm2 = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_layernorm2 = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_layernorm2 - time_start_layernorm2).count();
            std::cout << "Layer norm 2 time for layer " << layer_idx << ": " << duration_layernorm2 << " ms" << std::endl;
        #endif

        // now to fc1
        auto time_start_fc1 = std::chrono::high_resolution_clock::now();
        vp.tick(vis_prof::RES_LN2);
        mm_o_output_fc1_proj_input.sync_to_device();
        mlp_fc1_weight[layer_idx].sync_to_device();
        mlp_fc2_weight[layer_idx].sync_to_device();
        vp.tick(vis_prof::FC_W);
        mlp_fc1_app( mm_o_output_fc1_proj_input,  mlp_fc1_weight[layer_idx],   mm_fc1_output_fc2_input );
        vp.tick(vis_prof::FC1);
        // mm_fc1_output_fc2_input.sync_from_device();
        auto time_end_fc1 = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_fc1 = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_fc1 - time_start_fc1).count();
            std::cout << "MLP FC1 time for layer " << layer_idx << ": " << duration_fc1 << " ms" << std::endl;
        #endif

        // Combined bias addition and GELU activation using optimized AVX-512
        auto time_start_mlp_fc1_gelu = std::chrono::high_resolution_clock::now();
        // simd_bias_add_gelu(
        //     mm_fc1_output_fc2_input.data(),
        //     mlp_fc1_weight[layer_idx].data(),
        //     mm_fc1_output_fc2_input.data(),
        //     seq_len * QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE,
        //     QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE
        // );
        auto time_end_mlp_fc1_gelu = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_mlp_fc1_gelu = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_mlp_fc1_gelu - time_start_mlp_fc1_gelu).count();
            std::cout << "MLP FC1 GELU time for layer " << layer_idx << ": " << duration_mlp_fc1_gelu << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare with the reference
            buffer<bf16> after_mlp_fc1_gelu_ptr;
            reference_tensor.load_weights(
                after_mlp_fc1_gelu_ptr,
                "vision_mlp_activated_output_" + std::to_string(layer_idx)
            );
            std::cout << "Error after mlp fc1 gelu layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mm_fc1_output_fc2_input.data(), after_mlp_fc1_gelu_ptr.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE
            );
        #endif

        // now do the fc2
        auto time_start_mlp_fc2 = std::chrono::high_resolution_clock::now();
        mlp_fc2_app( mm_fc1_output_fc2_input,  mlp_fc2_weight[layer_idx],   mm_fc2_output );
        mm_fc2_output.sync_from_device();
        if (ochk) {
            mm_fc1_output_fc2_input.sync_from_device();
            old_cmp("old fc1+gelu", mlp_fc1_weight[0].data(), oI, oH, mm_o_output_fc1_proj_input.data(), oH, mm_fc1_output_fc2_input.data(), oI, oI, true);
            old_cmp("old fc1 raw", mlp_fc1_weight[0].data(), oI, oH, mm_o_output_fc1_proj_input.data(), oH, mm_fc1_output_fc2_input.data(), oI, oI, false);
            old_cmp("old fc2", mlp_fc2_weight[0].data(), oH, oI, mm_fc1_output_fc2_input.data(), oI, mm_fc2_output.data(), oH, oD, false);
        }
        vp.tick(vis_prof::FC2);

        DEBUG_BLOCK(1,
        if (layer_idx == 0) {
            header_print_r("DEBUG", "After FC2 projection:");
            utils::print_matrix(mm_fc2_output, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
        }
        )

        auto time_end_mlp_fc2 = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_mlp_fc2 = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_mlp_fc2 - time_start_mlp_fc2).count();
            std::cout << "MLP FC2 time for layer " << layer_idx << ": " << duration_mlp_fc2 << " ms" << std::endl;
        #endif

        // add bias
        auto time_start_mlp_fc2_bias_add = std::chrono::high_resolution_clock::now();
        auto time_end_mlp_fc2_bias_add = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_mlp_fc2_bias_add = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_mlp_fc2_bias_add - time_start_mlp_fc2_bias_add).count();
            std::cout << "MLP FC2 bias add time for layer " << layer_idx << ": " << duration_mlp_fc2_bias_add << " ms" << std::endl;
        #endif

        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            //compare with the reference
            buffer<bf16> after_mlp_fc2_ptr;
            reference_tensor.load_weights(
                after_mlp_fc2_ptr,
                "vision_mlp_final_output_" + std::to_string(layer_idx)
            );
            std::cout << "Error after mlp fc2 layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                mm_fc2_output.data(), after_mlp_fc2_ptr.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );
        #endif

        auto time_start_mlp_residual_add = std::chrono::high_resolution_clock::now();
        simd_add(
            mm_fc2_output.data(),
            residual_buffer.data(),
            hidden_state.data(),
            (size_t)seq_len * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
        );
        auto time_end_mlp_residual_add = std::chrono::high_resolution_clock::now();
        #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
            auto duration_mlp_residual_add = std::chrono::duration_cast<std::chrono::milliseconds>(time_end_mlp_residual_add - time_start_mlp_residual_add).count();
            std::cout << "MLP residual add time for layer " << layer_idx << ": " << duration_mlp_residual_add << " ms" << std::endl;
        #endif
        #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
            // compare the final
            buffer<bf16> after_mlp_residual_add_ptr;
            reference_tensor.load_weights(
                after_mlp_residual_add_ptr,
                "vision_block_post_mlp_" + std::to_string(layer_idx)
            );
            std::cout << "Error after mlp residual add layer " << layer_idx << " comparison:" << std::endl;
            print_error_metrics<bf16, bf16>(
                hidden_state.data(), after_mlp_residual_add_ptr.data(),
                1,
                seq_len, _QWEN4_MOE_VISION_HIDDEN_SIZE,
                seq_len_padded, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE
            );

        #endif
        DEBUG_BLOCK(1,
        header_print_r("DEBUG", "After layer " + std::to_string(layer_idx) + ", hidden states");
        utils::print_matrix(hidden_state, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, 8, 10);
        )
        vis_trace("old", layer_idx, hidden_state.data(), seq_len, Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, _QWEN4_MOE_VISION_HIDDEN_SIZE);
        vp.tick(vis_prof::RES2);
    }

    // // do it for last layer deepstack

    std::vector<bf16> final_deepstack_hidden_vector((size_t)merger_seq_len_padded * Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE);
    int deep_stack_indx = final_res.size();

    // Apply layernorm per token AND rearrange into merged layout.
    // Python equivalent: x = self.norm(x).view(-1, self.hidden_size)
    // where self.hidden_size = spatial_merge_size^2 * embed_dim = 4 * 1152 = 4608
    // This packs every spatial_merge_size^2 consecutive tokens into one merged row.
    int spatial_merge_size_sq = this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE * this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE;
    for(int s = 0; s < seq_len; s++){
        int merged_row = s / spatial_merge_size_sq;
        int sub_idx = s % spatial_merge_size_sq;
        layernorm_high_precision(
            _QWEN4_MOE_VISION_HIDDEN_SIZE,
            hidden_state.data() + s * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE,
            merger_norm_weight.data(),
            merger_norm_bias.data(),
            QWEN4_MOE_VISION_LAYER_NORM_EPSILON,
            merger_fc1_input.data() + merged_row * Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE + sub_idx * _QWEN4_MOE_VISION_HIDDEN_SIZE
        );
    }

    merger_fc1_input.sync_to_device();
    merger_fc1_weight.sync_to_device();
    // merger_fc1_output_fc2_input.sync_to_device();
    merger_fc2_weight.sync_to_device();
    merger_fc1_app( merger_fc1_input,  merger_fc1_weight,   merger_fc1_output_fc2_input );

    //fc2

    merger_fc2_app( merger_fc1_output_fc2_input,  merger_fc2_weight,   merger_fc2_output );
    merger_fc2_output.sync_from_device();

    if (std::getenv("Q4M_VIS_VG_CHECK")) {
        const int MH = Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE, OH = Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;
        for (int m : {0, merger_seq_len / 2}) {
            std::vector<float> x(MH), mid(MH), y(OH), z(OH);
            bf16_row_to_float(merger_fc1_input.data() + (size_t)m * MH, x.data(), MH);
            vg_ref(merger_fc1_weight.data(), MH, MH, x.data(), mid.data());
            for (float& v : mid) v = 0.5f * v * (1.f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            vg_ref(merger_fc2_weight.data(), OH, MH, mid.data(), y.data());
            bf16_row_to_float(merger_fc2_output.data() + (size_t)m * OH, z.data(), OH);
            vg_cmp("merger", z.data(), y.data(), _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE);
            std::vector<float> hs(Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
            bf16_row_to_float(hidden_state.data() + (size_t)4 * m * Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, hs.data(), Padded_QWEN4_MOE_VISION_HIDDEN_SIZE);
            vg_cmp("final hidden (vs itself)", hs.data(), hs.data(), _QWEN4_MOE_VISION_HIDDEN_SIZE);
        }
    }
    memcpy(final_deepstack_hidden_vector.data(), merger_fc2_output.data(), sizeof(bf16) *merger_seq_len * Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE);
    final_res.push_back(final_deepstack_hidden_vector);
    vp.tick(vis_prof::MERGER);
    vp.print(seq_len);
    if (vp.on) printf("[q4m vis] dims layers %u embed %u heads %u head_dim %u inter %u pad %d va2 %d\n",
        QWEN4_MOE_VISION_NUM_LAYERS, QWEN4_MOE_VISION_EMBED_DIM, QWEN4_MOE_VISION_NUM_HEADS,
        QWEN4_MOE_VISION_HEAD_DIM, _QWEN4_MOE_VISION_MLP_INTERMEDIATE_SIZE, seq_len_padded, (int)va2);
    #ifdef DEBUG_PRINT_ENCODE_ERROR_METRICS
        // compare with the reference
        buffer<bf16> deepstack_output_ptr_ref;
        reference_tensor.load_weights(
            deepstack_output_ptr_ref,
            "final_hidden_states_after_merger"
        );
        std::cout << "Error after final patch merger comparison:" << std::endl;
        print_error_metrics<bf16, bf16>(
            final_deepstack_hidden_vector.data(), deepstack_output_ptr_ref.data(),
            1,
            merger_seq_len, _QWEN4_MOE_VISION_OUT_HIDDEN_SIZE,
            merger_seq_len_padded, Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE
        );

    #endif

    auto encode_time_end = std::chrono::high_resolution_clock::now();
    #ifdef DEBUG_PRINT_ENCODE_TIME_DETAIL
        auto total_encode_duration = std::chrono::duration_cast<std::chrono::milliseconds>(encode_time_end - encoder_start_time).count();
        std::cout << "Total encoding time: " << total_encode_duration << " ms" << std::endl;
    #endif

    return final_res;
}

// The tower on vision_gemm.xclbin, h fp32 [seq][D]: h = embed(patches) + pos; per block h += o(attn(rope(qkv(ln1 h))))
// and h += fc2(gelu(fc1(ln2 h))); then the merger fc2(gelu(fc1(norm(h) of 4 tokens))). The qkv product's rows go
// straight to the attention's packing (rope on q and k), V through vg_v for its transposed packing.
std::vector<std::vector<bf16>> Qwen4_MOEVLImageEncoder::encode_vg(void* image_payload_ptr)
{
    vis_prof vp;
    qwen4_moe_image_payload_t* image_payload = (qwen4_moe_image_payload_t*)image_payload_ptr;
    const int D = _QWEN4_MOE_VISION_HIDDEN_SIZE, H = Padded_QWEN4_MOE_VISION_HIDDEN_SIZE, dh = q4m_va2::dh;
    const float eps = QWEN4_MOE_VISION_LAYER_NORM_EPSILON;

    std::vector<std::array<int, 2>> grids;
    for (auto& img : image_payload->images) grids.push_back({img.grid_h, img.grid_w});
    if (grids != vg_grids) {
        vg_grids = grids;
        std::vector<std::vector<int32_t>> thw;
        vg_images.clear();
        vg_row_img.clear();
        int start = 0;
        size_t q_off = 0, kv_off = 0, attn_rows = 0;
        for (auto& g : grids) {
            const int L = g[0] * g[1];
            thw.push_back({1, g[0], g[1]});
            vg_row_img.insert(vg_row_img.end(), L, (int32_t)vg_images.size());
            vg_images.push_back({L, start, q_off, kv_off});
            attn_rows = std::max(attn_rows, (size_t)(start + q4m_va2::lq_pad(L)));
            start += L;
            q_off += q4m_va2::q_bytes(L);
            kv_off += q4m_va2::kv_bytes(L);
        }
        const int seq = start;
        std::vector<bf16> pos = fast_pos_embed_interpolate(thw, pos_embed_weight.data(), std::sqrt(QWEN4_MOE_VISION_NUM_POSITION_EMBEDDINGS),
                                                           QWEN4_MOE_VISION_EMBED_DIM, this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE);
        vg_pos.resize((size_t)seq * D);
        #pragma omp parallel for
        for (int r = 0; r < seq; r++) bf16_row_to_float(pos.data() + (size_t)r * D, vg_pos.data() + (size_t)r * D, D);
        std::vector<float> rot = rot_pos_emb_float(thw, this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE, QWEN4_MOE_VISION_HEAD_DIM / 2);
        vg_cos.clear();
        vg_sin.clear();
        cos_sine_pose_emb(rot, vg_cos, vg_sin, QWEN4_MOE_VISION_HEAD_DIM);
        vg_v.resize((size_t)seq * D);
#if !defined(FLM_USE_HRX)
        va2_rl.reset();   // (its runs carry the sequences below)
#endif
        while (va2_apps.size() < vg_images.size()) va2_apps.push_back(this->fla2->create_app());
        for (size_t i = 0; i < vg_images.size(); i++) {
            const vg_image& im = vg_images[i];
            q4m_va2::gen_seq(va2_apps[i].seq(), im.L, (size_t)im.start, im.q_off, im.kv_off, H);
        }
        vg_att = va2_apps[0].create_bo_buffer<bf16>(attn_rows * H);
        va2_q = va2_apps[0].create_bo_buffer<uint8_t>(q_off);
        va2_kv = va2_apps[0].create_bo_buffer<uint8_t>(kv_off);
        // the packing writes only the rows of real tokens: the padding stays zero
        memset(va2_q.data(), 0, va2_q.size());
        memset(va2_kv.data(), 0, va2_kv.size());
    }
    const int seq = (int)vg_row_img.size();
    vp.tick(vis_prof::SETUP);

    // patch embedding (A kept at bf16 precision) + the position embedding
    vg_hidden.assign(vg_pos.begin(), vg_pos.end());
    float* h = vg_hidden.data();
    const bf16* px = image_payload->_data__processed.data();
    const int PK = 3 * this->parent_npu_ptr->QWEN4_MOE_TEMPORAL_PATCH_SIZE * this->parent_npu_ptr->QWEN4_MOE_PATCH_SIZE
                   * this->parent_npu_ptr->QWEN4_MOE_PATCH_SIZE;
    vg->run([px, PK](int r, float* tmp) -> const float* { bf16_row_to_float(px + (size_t)r * PK, tmp, PK); return tmp; }, seq,
            {{vg_embed, h, D, q4m_vgemm::epi::add}});
    vp.tick(vis_prof::EMBED);

    const float q_scale = 1.4426950408889634f / std::sqrt((float)dh);
    const vg_image* ims = vg_images.data();
    const int32_t* row_img = vg_row_img.data();
    const float *cs = vg_cos.data(), *sn = vg_sin.data();
    uint8_t *qo = va2_q.data(), *kvo = va2_kv.data();
    bf16* vv = vg_v.data();
    const bf16* att = vg_att.data();
    std::vector<int> gbase_v;   // first V group of each image
    int ngroups = 0;
    for (const vg_image& im : vg_images) { gbase_v.push_back(ngroups); ngroups += (im.L + 7) / 8; }
    const int* gbase = gbase_v.data();
    std::unique_ptr<std::atomic<int>[]> gcount_v(new std::atomic<int>[ngroups]);
    std::atomic<int>* gcount = gcount_v.get();
    // warm switches need the array to themselves from the first layer to the last (qwen4_moe_vision_launch.hpp)
    q4m_vis_array_lock array(ll.ready);
    // layer norm `w`, `b` of rows m0 + r
    auto ln = [h, D, eps](const buffer<bf16>& w, const buffer<bf16>& b, int m0) {
        return [h, D, eps, m0, wp = w.data(), bp = b.data()](int r, float* tmp) -> const float* {
            layernorm_row(h + (size_t)(m0 + r) * D, D, D, wp, bp, eps, tmp);
            return tmp;
        };
    };
    // layer l's qkv of rows [m0, m0 + n), packed for the attention. V^T packs 8 rows at a time: the last row of a group to
    // arrive packs it (groups of an image from its row 0; the counts zeroed before the layer's first qkv rows)
    auto qkv_rows = [&](int l, int m0, int n) {
        vg->run(ln(norm_1_weight[l], norm_1_bias[l], m0), n,
                {{vg_layers[l].qkv, nullptr, 0, q4m_vgemm::epi::raw, [=](int rr, const uint16_t* y) {
                      const int r = m0 + rr, i = row_img[r];
                      const vg_image& im = ims[i];
                      const int t = r - im.start, r0 = t / 8 * 8, rn = std::min(8, im.L - r0), kvb = q4m_va2::kv_blocks(im.L);
                      q4m_va2::rope_pack_qk(y, cs + (size_t)r * dh, sn + (size_t)r * dh, t, q4m_va2::lq_pad(im.L), kvb, q_scale,
                                            qo + im.q_off, kvo + im.kv_off);
                      std::memcpy(vv + (size_t)r * D, y + 2 * D, sizeof(bf16) * D);
                      if (gcount[gbase[i] + t / 8].fetch_add(1, std::memory_order_acq_rel) == rn - 1)
                          q4m_va2::pack_v_group(vv + (size_t)im.start * D, D, r0, rn, kvb, kvo + im.kv_off);
                  }}});
    };
    auto zero_counts = [&] { for (int g = 0; g < ngroups; g++) gcount[g].store(0, std::memory_order_relaxed); };
    // layer l's o and MLP of rows [m0, m0 + n), then (next >= 0) layer next's qkv of them
    auto block_rows = [&](int l, int m0, int n, int next) {
        vg->run([att, H, D, m0](int r, float* tmp) -> const float* { bf16_row_to_float(att + (size_t)(m0 + r) * H, tmp, D); return tmp; }, n,
                {{vg_layers[l].o, h + (size_t)m0 * D, D, q4m_vgemm::epi::add}});
        vg->run_mlp(ln(norm_2_weight[l], norm_2_bias[l], m0), n, vg_layers[l].fc1, q4m_vgemm::epi::gelu_tanh, vg_layers[l].fc2,
                    h + (size_t)m0 * D, D);
        if (next >= 0) qkv_rows(next, m0, n);
    };
    // Q4M_VIS_LANES (default 2): the rows in that many parts, each on a lane of its own thread, so one part's host work
    // overlaps another's NPU calls; Q4M_VIS_LANE_THREADS host threads per lane (default threads() / lanes)
    static const int lanes = [] {
        const char* e = std::getenv("Q4M_VIS_LANES");
        return e ? std::max(1, std::min(q4m_vgemm::LANES, std::atoi(e))) : 2;
    }();
    static const int lane_threads = [] {
        const char* e = std::getenv("Q4M_VIS_LANE_THREADS");
        return e && std::atoi(e) > 0 ? std::atoi(e) : std::max(1, q4m_vsimd::threads() / lanes);
    }();
    std::vector<int> part{0};
    // split at a multiple of 256 rows (a GEMM round) where the parts can take one each: no part pays for a partial round
    // the whole image would not
    for (int k = 1; k < lanes; k++) {
        const long at = (long)seq * k / lanes;
        const int r256 = (int)((at + 128) / 256 * 256);
        part.push_back(r256 > part.back() && r256 < seq ? r256 : std::min(seq, (int)(at + 15) / 16 * 16));
    }
    part.push_back(seq);
    auto in_parts = [&](const std::function<void(int m0, int n)>& f) {
        if (lanes == 1) { f(0, seq); return; }
        std::vector<std::thread> th;
        for (int k = 1; k < lanes; k++)
            th.emplace_back([&, k] {
                q4m_vgemm::lane_scope s(k + 1);
                q4m_vsimd::lane_threads = lane_threads;
                f(part[k], part[k + 1] - part[k]);
            });
        {
            q4m_vgemm::lane_scope s(1);
            q4m_vsimd::lane_threads = lane_threads;
            f(part[0], part[1] - part[0]);
            q4m_vsimd::lane_threads = 0;
        }
        for (auto& t : th) t.join();
    };
    zero_counts();
    in_parts([&](int m0, int n) { qkv_rows(0, m0, n); });
    vp.tick(vis_prof::QKV);
    static const bool mha_prof = std::getenv("Q4MV_GEMM_PROF") != nullptr;
    for (int l = 0; l < (int)QWEN4_MOE_VISION_NUM_LAYERS; l++) {
        const auto m_t0 = std::chrono::steady_clock::now();
        va2_q.sync_to_device();
        va2_kv.sync_to_device();
        const auto m_t1 = std::chrono::steady_clock::now();
#if !defined(FLM_USE_HRX)
        if (ll.ready) {
            if (!va2_rl) {
                std::vector<q4m_vis_launch::hop> hops(1);
                hops[0].to = "mm_then_attn";
                for (size_t i = 0; i < vg_images.size(); i++) hops[0].runs.push_back(va2_apps[i].create_run(vg_att, va2_q, va2_kv));
                va2_rl = std::make_unique<xrt::runlist>(ll.build(vg_mgr, hops, "attn_then_mm"));
            }
            va2_rl->execute();
            va2_rl->wait();
        } else
#endif
            for (size_t i = 0; i < vg_images.size(); i++) va2_apps[i](vg_att, va2_q, va2_kv);
        const auto m_t2 = std::chrono::steady_clock::now();
        vg_att.sync_from_device();
        if (mha_prof) {
            auto ms = [](std::chrono::steady_clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
            std::fprintf(stderr, "[q4m_vgemm] mha l %d: sync in %.2f (q %zu kv %zu B) run %.2f sync out %.2f ms\n", l, ms(m_t1 - m_t0),
                         va2_q.size(), va2_kv.size(), ms(m_t2 - m_t1), ms(std::chrono::steady_clock::now() - m_t2));
        }
        vp.tick(vis_prof::MHA);
        const int next = l + 1 < (int)QWEN4_MOE_VISION_NUM_LAYERS ? l + 1 : -1;
        if (next >= 0) zero_counts();
        in_parts([&](int m0, int n) { block_rows(l, m0, n, next); });
        vis_trace("vg", l, h, seq, D, D);
        vp.tick(vis_prof::FC1);
    }

    // merger: each row the merger norm of 4 consecutive tokens
    const int MH = Padded_QWEN4_MOE_MERGER_HIDDEN_SIZE, OH = Padded_QWEN4_MOE_VISION_OUT_HIDDEN_SIZE;
    const int sq = this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE * this->parent_npu_ptr->QWEN4_MOE_SPATIAL_MERGE_SIZE;
    const int merger_seq = seq / sq;
    const int merger_seq_padded = round_up_to_multiple(merger_seq, seq_len_pad_requirement_for_MM);
    std::vector<float> mo((size_t)merger_seq * OH, 0.f);
    const bf16 *mw = merger_norm_weight.data(), *mb = merger_norm_bias.data();
    vg->run_mlp([=](int m, float* tmp) -> const float* {
                    for (int j = 0; j < sq; j++) layernorm_row(h + (size_t)(m * sq + j) * D, D, D, mw, mb, eps, tmp + (size_t)j * D);
                    for (int k = sq * D; k < MH; k++) tmp[k] = 0.f;
                    return tmp;
                },
                merger_seq, vg_mfc1, q4m_vgemm::epi::gelu_erf, vg_mfc2, mo.data(), OH);
    std::vector<bf16> out((size_t)merger_seq_padded * OH);
    #pragma omp parallel for
    for (int m = 0; m < merger_seq; m++) float_row_to_bf16(mo.data() + (size_t)m * OH, out.data() + (size_t)m * OH, OH);
    vp.tick(vis_prof::MERGER);
    vp.print(seq);
    std::vector<std::vector<bf16>> res;
    res.push_back(std::move(out));
    return res;
}

