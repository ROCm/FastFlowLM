// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_bf16_model_def.hpp
/// \brief The contract between model.q4nx on disk and the buffers on the device.
///
/// \note CONTRACT FILE. S1 (converter) must emit exactly the tensor names and dtypes
///       declared here; S3 (engine) and S4 (decode sequences) read the offsets back
///       out.
///
/// \warning THE ORDER OF THE *_all() VECTORS IS THE DEVICE MEMORY LAYOUT.
///          They are fed to a weight_container that hands out offsets by plain
///          accumulation, and the sequence generators read those offsets back through
///          get_*_offset(). Reordering a vector silently reorders device memory under
///          another section, and surfaces as a plausible wrong answer, not an error.
///          (ADDING_A_NEW_MODEL.md S1.1.)
///
/// Ported from qwen3_5vl_model_def.hpp with NO dimensional change: MiniCPM-V-4.7-1B's
/// text_config is identical to Qwen3.5-0.8B's except tie_word_embeddings (false here)
/// and vocab_size (248094 vs 248320, which both round up to the same 248832). The
/// tensor names are the qwen3.5 q4nx names because the weights come through the
/// existing Qwen35 converter path.
///
/// bf16 package (MiniCPM-V-4.7-1B-BF16-NPU2): every 2-D language weight is flm_bf16, stored row-major (N, K)
/// in the file. The device buffers hold the decode kernel's block layout (FLM_Xclbin/MiniCPM_V_BF16/decoding,
/// __BF16__): 32 rows x 64 columns per block, column-major inside the block, the two row blocks of a pair
/// interleaved per 64 columns (copy_weight / reorder_cpy_bf16). The host matmuls read the same blocks
/// (minicpm_v_bf16_cpu::bf16_row_block). The descriptor shapes keep the Q4 engine's {K, N} order (shape[1] is
/// the output dimension the up/gate slicing reads). minicpm_v_bf16_glu_repack is the Q4 prefill-mm layout;
/// the engine refuses the NPU prefill matmuls at load, so it is not used.
///
/// Two points the port depends on and that must not be "fixed" without re-measuring:
///   * inv_freq[32] below is rope_theta = 1e7 over RoPE_DIM = 256 * 0.25 = 64, i.e.
///     1e7^(-i/32). MiniCPM's rope_parameters are byte-identical to Qwen3.5-0.8B's.
///   * attn_gate aliases q_proj.weight. q_proj is [4096, 1024] = num_heads * head_dim * 2
///     and carries q and the output gate interleaved PER HEAD, so the loader reads the
///     same tensor twice and splits it.
#ifndef __MINICPM_V_MODEL_DEF_HPP__
#define __MINICPM_V_MODEL_DEF_HPP__
#include <memory>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
struct minicpm_v_bf16_layer_weright_def{
    weight_desc_t input_layer_norm;
    weight_desc_t post_attntion_norm;
    weight_desc_t ffn_down;
    weight_desc_t ffn_gate;
    weight_desc_t ffn_up;
    virtual ~minicpm_v_bf16_layer_weright_def() = default;
};

struct minicpm_v_bf16_linear_layer : public minicpm_v_bf16_layer_weright_def{
public:
    weight_desc_t linear_attn_qkv;
    weight_desc_t attn_gate;
    weight_desc_t ssm_a;
    weight_desc_t ssm_alpha;
    weight_desc_t ssm_beta;
    weight_desc_t ssm_conv1d;
    weight_desc_t ssm_dt;
    weight_desc_t ssm_norm;
    weight_desc_t ssm_out;
    weight_desc_t ssm_alpha_cpu;
    weight_desc_t ssm_beta_cpu;

    std::vector<weight_desc_t*> all() {
        return {
            &linear_attn_qkv, &attn_gate, &ssm_a, &ssm_alpha, &ssm_beta,
            &ssm_conv1d, &ssm_dt, &ssm_norm, &ssm_out, &input_layer_norm,
            &post_attntion_norm, &ffn_down,
            &ffn_gate, &ffn_up
        };
    }
};

struct minicpm_v_bf16_attn_layer : public minicpm_v_bf16_layer_weright_def{
public:
    weight_desc_t attn_k;
    weight_desc_t attn_k_norm;
    weight_desc_t input_layer_norm;
    weight_desc_t attn_q;
    weight_desc_t attn_q_norm;
    weight_desc_t attn_v;
    weight_desc_t post_attntion_norm;
    weight_desc_t attn_output;
    weight_desc_t attn_gate;

    std::vector<weight_desc_t*> all() {
        return {
            &attn_k, &attn_k_norm, &input_layer_norm, &attn_q, &attn_q_norm,
            &attn_v, &ffn_down,
            &ffn_gate, &ffn_up,
            &post_attntion_norm, &attn_output, &attn_gate,
        };
    }
};

/// @brief  Owns the weight-shape definition for the MiniCPM-V-4.7-1B model: the
///         model dimensions derived from LM_Config, the per-layer weight
///         descriptors, and the aggregated buffer byte sizes.
/// \brief Gate/up weights for the fused GLU matmul (mm_rtm_glu.xclbin, rtp_act 3), device layout -> device layout.
///
/// The projection is stored as slabs of 1024 output rows [up 512 | gate 512] in 32-row blocks (QXNX_ROW_BLOCK_SIZE),
/// pairs of consecutive row blocks interleaved along the column blocks (reorder_cpy, vertical_blocks = 2); one array
/// core owns one such pair (its two n slices). The fused kernel needs the up channels and the gate channels of the same
/// hidden channels in the SAME core, so pair P = 8 * (2 * slab + half) + c becomes
/// [up row block 32 * slab + 8 * half + c | gate row block 32 * slab + 16 + 8 * half + c]: a pass of 512 weight rows
/// then yields 256 hidden channels, core c channels 32 c .. 32 c + 31 of the pass. Pure block copies.
/// \param dst, src  weight regions of Dout x Din (Dout a multiple of 1024), not overlapping
inline void minicpm_v_bf16_glu_repack(u8* dst, const u8* src, uint32_t Din, uint32_t Dout){
    assert(Dout % 1024 == 0 && Din % QXNX_COL_BLOCK_SIZE == 0);
    const size_t bb = get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q4k);
    const uint32_t bpr = Din / QXNX_COL_BLOCK_SIZE;
    auto off = [&](uint32_t rb, uint32_t cb){ return ((size_t)(rb / 2) * 2 * bpr + (size_t)cb * 2 + (rb % 2)) * bb; };
    const uint32_t slabs = Dout / 1024;
    for (uint32_t sl = 0; sl < slabs; sl++)
        for (uint32_t h = 0; h < 2; h++)
            for (uint32_t c = 0; c < 8; c++){
                const uint32_t P = (2 * sl + h) * 8 + c;
                const uint32_t rb_up = 32 * sl + 8 * h + c, rb_gate = 32 * sl + 16 + 8 * h + c;
                for (uint32_t cb = 0; cb < bpr; cb++){
                    memcpy(dst + off(2 * P, cb), src + off(rb_up, cb), bb);
                    memcpy(dst + off(2 * P + 1, cb), src + off(rb_gate, cb), bb);
                }
            }
}

struct minicpm_v_bf16_desc {
    static constexpr f32 inv_freq[32] = {
        1.000000000e+00, 6.042963862e-01, 3.651741445e-01, 2.206733972e-01, 1.333521456e-01, 8.058421314e-02, 4.869675264e-02, 2.942727320e-02,
        1.778279431e-02, 1.074607857e-02, 6.493816618e-03, 3.924189601e-03, 2.371373819e-03, 1.433012658e-03, 8.659643354e-04, 5.232990952e-04,
        3.162277862e-04, 1.910952997e-04, 1.154781930e-04, 6.978305464e-05, 4.216965317e-05, 2.548296652e-05, 1.539926416e-05, 9.305720596e-06,
        5.623413472e-06, 3.398208264e-06, 2.053524895e-06, 1.240937763e-06, 7.498942409e-07, 4.531583784e-07, 2.738419767e-07, 1.654817083e-07,
    };

    int full_attention_interval = 4;
    int attn_idx;
    int lin_idx;

    // dimensions derived from config
    uint32_t num_hidden_layers = 0;
    uint32_t D = 0;
    uint32_t DH = 0;
    uint32_t DQ = 0;
    uint32_t DK = 0;
    uint32_t DV = 0;
    uint32_t num_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t Linear_DQ = 0;
    uint32_t Linear_DK = 0;
    uint32_t Linear_DV = 0;
    uint32_t Linear_DQKV = 0;
    uint32_t linear_num_qk_heads = 0;
    uint32_t linear_num_v_heads = 0;
    uint32_t linear_num_v_heads_padded = 0;
    uint32_t linear_qk_head_dim = 0;
    uint32_t linear_v_head_dim = 0;
    uint32_t conv_kernel_size = 0;
    uint32_t RoPE_DIM = 0;
    uint32_t intermediate_size = 0;
    uint32_t vocab_size = 0;
    uint32_t vocab_size_padded = 0;

    // per-layer weight descriptors
    std::vector<std::unique_ptr<minicpm_v_bf16_layer_weright_def>> weight_desc;

    // aggregated buffer byte sizes (one representative layer of each kind)
    size_t attn_total_proj_weights_byte_size = 0;
    size_t attn_rms_weights_byte_size = 0;
    size_t linear_total_proj_weights_byte_size = 0;
    size_t linear_rms_weights_byte_size = 0;
    size_t linear_ssm_weights_byte_size = 0;

    // Fused GLU matmul (FLM_MINICPM_GLU_FUSED=1 and mm_rtm_glu.xclbin in the model's xclbin folder; set by the engine before
    // the weights are created): every layer's proj_weights BO carries a second, re-packed copy of its up/gate weights
    // (minicpm_v_bf16_glu_repack) behind the regular weights, at the same offset for both layer kinds (the prefill's mlp
    // context is shared). Decode keeps reading the original copy.
    bool glu_fused = false;
    size_t glu_region_offset = 0, glu_region_bytes = 0;
    size_t proj_weights_bo_bytes(size_t total) const { return glu_fused ? glu_region_offset + glu_region_bytes : total; }
    inline uint32_t get_upgate_glu_offset() const { return (uint32_t)glu_region_offset; }
    void enable_glu_fused() {
        glu_fused = true;
        glu_region_offset = (std::max(attn_total_proj_weights_byte_size, linear_total_proj_weights_byte_size) + 4095) / 4096 * 4096;
        glu_region_bytes = get_quantization_byte_size((size_t)D * intermediate_size * 2, flm_q4k);
    }

    minicpm_v_bf16_desc() {}
    minicpm_v_bf16_desc(LM_Config config) { build(config); }

    inline bool is_attn_layer(int layer_idx) {
        return (layer_idx % full_attention_interval) == (full_attention_interval - 1);
    }

    inline size_t get_kv_cache_size(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }
    inline size_t get_linear_cache_size() { return (size_t)(conv_kernel_size - 1) * (Linear_DQ + Linear_DK + Linear_DV) * sizeof(bf16) + (size_t)linear_num_v_heads * linear_v_head_dim * linear_qk_head_dim * sizeof(float); }
    inline size_t get_lm_head_w_size() { return (size_t)vocab_size_padded * D * sizeof(bf16); }
    inline size_t get_conv_w_size() { return (size_t)conv_kernel_size * (Linear_DQ + Linear_DK + Linear_DV) * sizeof(bf16); }
    inline size_t get_s_offset() { return (size_t)(conv_kernel_size - 1) * (Linear_DQ + Linear_DK + Linear_DV); }

    inline uint32_t get_upgate_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ffn_up.offset; }
    inline uint32_t get_down_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ffn_down.offset; }

    inline uint32_t get_attn_q_offset() {return ((minicpm_v_bf16_attn_layer*)(weight_desc[attn_idx].get()))->attn_q.offset; }
    inline uint32_t get_attn_k_offset() {return ((minicpm_v_bf16_attn_layer*)(weight_desc[attn_idx].get()))->attn_k.offset; }
    inline uint32_t get_attn_v_offset() {return ((minicpm_v_bf16_attn_layer*)(weight_desc[attn_idx].get()))->attn_v.offset; }
    inline uint32_t get_attn_g_offset() {return ((minicpm_v_bf16_attn_layer*)(weight_desc[attn_idx].get()))->attn_gate.offset; }
    inline uint32_t get_attn_o_offset() {return ((minicpm_v_bf16_attn_layer*)(weight_desc[attn_idx].get()))->attn_output.offset; }

    inline uint32_t get_linear_qkv_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->linear_attn_qkv.offset; }
    inline uint32_t get_linear_g_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->attn_gate.offset; }
    inline uint32_t get_linear_o_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_out.offset; }
    inline uint32_t get_linear_ssm_norm_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_norm.offset; }
    inline uint32_t get_linear_alpha_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_alpha.offset; }
    inline uint32_t get_linear_beta_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_beta.offset; }
    inline uint32_t get_linear_A_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_a.offset; }
    inline uint32_t get_linear_dt_offset() {return ((minicpm_v_bf16_linear_layer*)(weight_desc[lin_idx].get()))->ssm_dt.offset; }

    inline void build(LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        DH = config.get("head_dim");
        DQ = config.get("head_dim") * config.get("num_attention_heads");
        DK = config.get("head_dim") * config.get("num_key_value_heads");
        DV = config.get("head_dim") * config.get("num_key_value_heads");
        num_heads = config.get("num_attention_heads");
        num_kv_heads = config.get("num_key_value_heads");
        linear_qk_head_dim = config.get("linear_key_head_dim");
        linear_v_head_dim = config.get("linear_value_head_dim");
        linear_num_qk_heads = config.get("linear_num_key_heads");
        linear_num_v_heads = config.get("linear_num_value_heads");
        linear_num_v_heads_padded = (linear_num_v_heads + 32 - 1) / 32 * 32;
        conv_kernel_size = config.get("linear_conv_kernel_dim");
        Linear_DQ = linear_qk_head_dim * linear_num_qk_heads;
        Linear_DK = linear_qk_head_dim * linear_num_qk_heads;
        Linear_DV = linear_v_head_dim * linear_num_v_heads;
        Linear_DQKV = Linear_DQ + Linear_DK + Linear_DV;
        intermediate_size = config.get("intermediate_size");
        RoPE_DIM = config.get("head_dim") * 0.25;
        JSON_GET(full_attention_interval, config._json_config, "full_attention_interval", 4, int);
        vocab_size = config.get("vocab_size");
        vocab_size_padded = (vocab_size + 1024 - 1) / 1024 * 1024;
        lin_idx = 0;
        attn_idx = full_attention_interval - 1;
        DEBUG_BLOCK(1,
        std::cout << "================ minicpm_v_bf16_desc ================" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers"        << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)"          << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)"            << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "DQ"                       << " = " << DQ << std::endl;
        std::cout << std::left << std::setw(28) << "DK"                       << " = " << DK << std::endl;
        std::cout << std::left << std::setw(28) << "DV"                       << " = " << DV << std::endl;
        std::cout << std::left << std::setw(28) << "num_heads"                << " = " << num_heads << std::endl;
        std::cout << std::left << std::setw(28) << "num_kv_heads"             << " = " << num_kv_heads << std::endl;
        std::cout << std::left << std::setw(28) << "linear_qk_head_dim"       << " = " << linear_qk_head_dim << std::endl;
        std::cout << std::left << std::setw(28) << "linear_v_head_dim"        << " = " << linear_v_head_dim << std::endl;
        std::cout << std::left << std::setw(28) << "linear_num_qk_heads"      << " = " << linear_num_qk_heads << std::endl;
        std::cout << std::left << std::setw(28) << "linear_num_v_heads"       << " = " << linear_num_v_heads << std::endl;
        std::cout << std::left << std::setw(28) << "linear_num_v_heads_padded"<< " = " << linear_num_v_heads_padded << std::endl;
        std::cout << std::left << std::setw(28) << "conv_kernel_size"         << " = " << conv_kernel_size << std::endl;
        std::cout << std::left << std::setw(28) << "Linear_DQ"                << " = " << Linear_DQ << std::endl;
        std::cout << std::left << std::setw(28) << "Linear_DK"                << " = " << Linear_DK << std::endl;
        std::cout << std::left << std::setw(28) << "Linear_DV"                << " = " << Linear_DV << std::endl;
        std::cout << std::left << std::setw(28) << "intermediate_size"        << " = " << intermediate_size << std::endl;
        std::cout << std::left << std::setw(28) << "RoPE_DIM"                 << " = " << RoPE_DIM << std::endl;
        std::cout << std::left << std::setw(28) << "full_attention_interval"  << " = " << full_attention_interval << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size"               << " = " << vocab_size << std::endl;
        std::cout << std::left << std::setw(28) << "vocab_size_padded"        << " = " << vocab_size_padded << std::endl;
        std::cout << std::left << std::setw(28) << "lin_idx"                  << " = " << lin_idx << std::endl;
        std::cout << std::left << std::setw(28) << "attn_idx"                 << " = " << attn_idx << std::endl;
        std::cout << "==================================================" << std::endl;
        )
        weight_desc.resize(num_hidden_layers);

        weight_container attn_proj_weights_helper;
        weight_container attn_rms_weights_helper;

        weight_container linear_proj_weights_helper;
        weight_container linear_rms_weights_helper;
        weight_container linear_ssm_weights_helper;
        bool is_attn_helper_initialized = false;
        bool is_linear_helper_initialized = false;
        for (size_t i = 0; i < num_hidden_layers; i++){
            if (is_attn_layer(i)){
                auto layer = std::make_unique<minicpm_v_bf16_attn_layer>();
                layer->attn_k = weight_desc_t(flm_bf16, {D, DK}, "model.layers.%d.self_attn.k_proj.weight");
                layer->attn_k_norm = weight_desc_t(flm_bf16, {DH}, "model.layers.%d.self_attn.k_norm.weight");
                layer->input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
                layer->attn_q = weight_desc_t(flm_bf16, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight");
                layer->attn_q_norm = weight_desc_t(flm_bf16, {DH}, "model.layers.%d.self_attn.q_norm.weight");
                layer->attn_v = weight_desc_t(flm_bf16, {D, DV}, "model.layers.%d.self_attn.v_proj.weight");
                layer->ffn_down = weight_desc_t(flm_bf16, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
                layer->ffn_up = weight_desc_t(flm_bf16, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
                layer->ffn_gate = weight_desc_t(flm_bf16, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
                layer->post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");
                layer->attn_output = weight_desc_t(flm_bf16, {DQ, D}, "model.layers.%d.self_attn.o_proj.weight");
                layer->attn_gate = weight_desc_t(flm_bf16, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight"); // special actully merged with q
                if (!is_attn_helper_initialized) {
                    attn_proj_weights_helper.add_weight(layer->ffn_up);
                    attn_proj_weights_helper.add_weight(layer->ffn_gate);
                    attn_proj_weights_helper.add_weight(layer->ffn_down);
                    attn_proj_weights_helper.add_weight(layer->attn_q);
                    attn_proj_weights_helper.add_weight(layer->attn_k);
                    attn_proj_weights_helper.add_weight(layer->attn_v);
                    attn_proj_weights_helper.add_weight(layer->attn_gate);
                    attn_proj_weights_helper.add_weight(layer->attn_output);

                    attn_rms_weights_helper.add_weight(layer->input_layer_norm);
                    attn_rms_weights_helper.add_weight(layer->post_attntion_norm);

                    is_attn_helper_initialized = true;
                }
                weight_desc[i] = std::move(layer);
            }
            else{
                auto layer = std::make_unique<minicpm_v_bf16_linear_layer>();
                layer->linear_attn_qkv = weight_desc_t(flm_bf16, {D, Linear_DQ + Linear_DK + Linear_DV}, "model.layers.%d.linear_attn.qkv_proj.weight");
                layer->attn_gate = weight_desc_t(flm_bf16, {D, Linear_DV}, "model.layers.%d.self_attn.gate_proj.weight");
                layer->ssm_a = weight_desc_t(flm_f32, {linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_a");
                layer->ssm_alpha = weight_desc_t(flm_bf16, {D, linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_alpha_proj.weight");
                layer->ssm_beta = weight_desc_t(flm_bf16, {D, linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_beta_proj.weight");
                layer->ssm_conv1d = weight_desc_t(flm_bf16, {Linear_DV + Linear_DQ + Linear_DK, conv_kernel_size}, "model.layers.%d.linear_attn.ssm_conv1d.weight");
                layer->ssm_dt = weight_desc_t(flm_f32, {linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_dt.bias");
                layer->ssm_norm = weight_desc_t(flm_bf16, {linear_v_head_dim}, "model.layers.%d.linear_attn.ssm_norm.weight");
                layer->ssm_out = weight_desc_t(flm_bf16, {Linear_DV, D}, "model.layers.%d.linear_attn.ssm_out_proj.weight");
                layer->ssm_alpha_cpu = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layers.%d.linear_attn.ssm_alpha_proj.bf16.weight");
                layer->ssm_beta_cpu = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layers.%d.linear_attn.ssm_beta_proj.bf16.weight");
                layer->post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");
                layer->input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
                layer->ffn_down = weight_desc_t(flm_bf16, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
                layer->ffn_up = weight_desc_t(flm_bf16, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
                layer->ffn_gate = weight_desc_t(flm_bf16, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
                if (!is_linear_helper_initialized) {
                    linear_proj_weights_helper.add_weight(layer->ffn_up);
                    linear_proj_weights_helper.add_weight(layer->ffn_gate);
                    linear_proj_weights_helper.add_weight(layer->ffn_down);
                    linear_proj_weights_helper.add_weight(layer->linear_attn_qkv);
                    linear_proj_weights_helper.add_weight(layer->attn_gate);
                    linear_proj_weights_helper.add_weight(layer->ssm_out);

                    linear_rms_weights_helper.add_weight(layer->input_layer_norm);
                    linear_rms_weights_helper.add_weight(layer->post_attntion_norm);

                    linear_ssm_weights_helper.add_weight(layer->ssm_conv1d);
                    linear_ssm_weights_helper.add_weight(layer->ssm_norm);
                    linear_ssm_weights_helper.add_weight(layer->ssm_a);
                    linear_ssm_weights_helper.add_weight(layer->ssm_dt);
                    linear_ssm_weights_helper.add_weight(layer->ssm_alpha);
                    linear_ssm_weights_helper.add_weight(layer->ssm_beta);
                    is_linear_helper_initialized = true;
                }
                weight_desc[i] = std::move(layer);
            }
        }

        attn_total_proj_weights_byte_size = attn_proj_weights_helper.get_size();
        attn_rms_weights_byte_size = attn_rms_weights_helper.get_size();

        linear_total_proj_weights_byte_size = linear_proj_weights_helper.get_size();
        linear_rms_weights_byte_size = linear_rms_weights_helper.get_size();
        linear_ssm_weights_byte_size = linear_ssm_weights_helper.get_size();
    }

    /// @brief bytes of one QXNX_ROW_BLOCK_SIZE x QXNX_COL_BLOCK_SIZE span of a weight in the device layout (the unit the decode
    ///        sequences count weight DMAs in)
    static size_t span_bytes(flm_dtype_t dtype) {
        if (dtype == flm_bf16) {
            return (size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE * sizeof(bf16);
        }
        return get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, dtype);
    }

    /// @brief the decode kernel's bf16 weight block: QXNX_ROW_BLOCK_SIZE rows x BF16_COL_BLOCK columns, column-major
    static constexpr int BF16_COL_BLOCK = 64;
    static constexpr int BF16_PAIR_BLOCKS = 2;

    /// @brief Copies one bf16 weight block (QXNX_ROW_BLOCK_SIZE rows from row0, BF16_COL_BLOCK columns from col0)
    ///        out of a row-major (rows_kept, K) matrix, column major; rows past rows_kept are zero.
    static bf16* copy_bf16_block(bf16* dst, const bf16* src, int rows_kept, int K, int row0, int col0)
    {
        for (int c = col0; c < col0 + BF16_COL_BLOCK; c++) {
            for (int r = row0; r < row0 + QXNX_ROW_BLOCK_SIZE; r++) {
                *dst++ = (r < rows_kept) ? src[(size_t)r * K + c] : bf16(0.0f);
            }
        }
        return dst;
    }

    /// @brief bf16 device layout: for each group of vertical_blocks row blocks, for each BF16_COL_BLOCK columns, the
    ///        group's blocks one after another. rows is the padded row count.
    static void reorder_cpy_bf16(u8* dst, const u8* src, int rows_kept, int rows, int K, int vertical_blocks)
    {
        assert(rows % (QXNX_ROW_BLOCK_SIZE * vertical_blocks) == 0);
        assert(K % BF16_COL_BLOCK == 0);
        const bf16* s = reinterpret_cast<const bf16*>(src);
        bf16* d = reinterpret_cast<bf16*>(dst);
        for (int group = 0; group < rows; group += QXNX_ROW_BLOCK_SIZE * vertical_blocks) {
            for (int col0 = 0; col0 < K; col0 += BF16_COL_BLOCK) {
                for (int i = 0; i < vertical_blocks; i++) {
                    d = copy_bf16_block(d, s, rows_kept, K, group + i * QXNX_ROW_BLOCK_SIZE, col0);
                }
            }
        }
    }

    /// @brief a row-major (N, K) bf16 weight from model.q4nx into the device buffer, in the decode kernel's block layout
    static void copy_weight(u8* dst, const buffer<u8>& src, int K){
        const int rows = (int)(src.size() / sizeof(bf16) / K);
        reorder_cpy_bf16(dst, src.data(), rows, rows, K, BF16_PAIR_BLOCKS);
    }

    /// @brief lm_head as a run of layer.xclbin's projection engine (mode 2): 8 weight streams one after another; stream (col, ch) holds,
    ///        per 512-row round, row-block pair round * 8 + stream in reorder_cpy_bf16's order; rows past the file are zero.
    static constexpr int lm_head_streams = 8;
    static constexpr int lm_head_rows_per_round = 512;
    inline int get_lm_head_in_layer_rows() const { return (vocab_size + lm_head_rows_per_round - 1) / lm_head_rows_per_round * lm_head_rows_per_round; }
    inline size_t get_lm_head_in_layer_w_size() const { return (size_t)get_lm_head_in_layer_rows() * D * sizeof(bf16); }

    void reorder_cpy_lm_head_in_layer(u8 *dst, const buffer<u8> &src) const
    {
        const int rows_kept = std::min<int>(src.size() / sizeof(bf16) / D, get_lm_head_in_layer_rows());
        const int rounds = get_lm_head_in_layer_rows() / lm_head_rows_per_round;
        const int pair_rows = BF16_PAIR_BLOCKS * QXNX_ROW_BLOCK_SIZE;
        const bf16* s = reinterpret_cast<const bf16*>(src.data());
        bf16* d = reinterpret_cast<bf16*>(dst);
        for (int stream = 0; stream < lm_head_streams; stream++) {
            for (int r = 0; r < rounds; r++) {
                const int row0 = (r * lm_head_streams + stream) * pair_rows;
                for (int col0 = 0; col0 < (int)D; col0 += BF16_COL_BLOCK) {
                    for (int i = 0; i < BF16_PAIR_BLOCKS; i++) {
                        d = copy_bf16_block(d, s, rows_kept, D, row0 + i * QXNX_ROW_BLOCK_SIZE, col0);
                    }
                }
            }
        }
    }

    void load_linear_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& ssm_weights, buffer<bf16>& alpha_proj_cpu, buffer<bf16>& beta_proj_cpu){
        constexpr int UP_GATE_OUTDIM_REORDEER = 512;
        minicpm_v_bf16_linear_layer& _weight_desc = static_cast<minicpm_v_bf16_linear_layer&>(*this->weight_desc[this->lin_idx]);
        //constexpr int GLU_OUTDIM = 512;
        u8* w_ptr_begin = proj_weights.data();
        {
            LOG_VERBOSE(1, "Loading qkv weights");
            weight_desc_t& desc = _weight_desc.linear_attn_qkv;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w;
            q4nx.load_weights(w, desc.format_name(layer_idx));
            LOG_VERBOSE(1, "Copying qkv weights to buffer");
            copy_weight(w_ptr, w, D);
            desc.load();
        }
        // read gate weights
        {
            LOG_VERBOSE(1, "Loading gate weights");
            weight_desc_t& desc = _weight_desc.attn_gate;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w;
            q4nx.load_weights(w, desc.format_name(layer_idx));
            LOG_VERBOSE(1, "Copying qkv weights to buffer");
            copy_weight(w_ptr, w, D);
            desc.load();
        }
        // read o weights
        {
            LOG_VERBOSE(1, "Loading o weights");
            weight_desc_t& desc = _weight_desc.ssm_out;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w;
            q4nx.load_weights(w, desc.format_name(layer_idx));
            assert(w_ptr + w.size() <= proj_weights.end());
            copy_weight(w_ptr, w, Linear_DV);
            desc.load();
        }
        // read up weights
        // read up/gate weights
        {
            LOG_VERBOSE(1, "Loading shared up/gate weights");
            weight_desc_t& desc_up = _weight_desc.ffn_up;
            weight_desc_t& desc_gate = _weight_desc.ffn_gate;
            buffer<u8> w_up;
            buffer<u8> w_gate;
            q4nx.load_weights(w_up, desc_up.format_name(layer_idx));
            q4nx.load_weights(w_gate, desc_gate.format_name(layer_idx));

            u8* w_ptr = w_ptr_begin + desc_up.offset;

            assert(desc_up.shape[1] % UP_GATE_OUTDIM_REORDEER == 0);
            assert(desc_gate.shape[1] % UP_GATE_OUTDIM_REORDEER == 0);

            int slices = desc_up.shape[1] / UP_GATE_OUTDIM_REORDEER;
            size_t slice_size = desc_up.get_size() / slices;
            for (int i = 0; i < slices; i++) {
                buffer<u8> up_slice = buffer<u8>(w_up.data() + i * slice_size, slice_size);
                buffer<u8> gate_slice = buffer<u8>(w_gate.data() + i * slice_size, slice_size);
                copy_weight(w_ptr, up_slice, D);
                w_ptr += slice_size;
                copy_weight(w_ptr, gate_slice, D);
                w_ptr += slice_size;
            }
            desc_up.load();
            desc_gate.load();
            if (glu_fused) minicpm_v_bf16_glu_repack(w_ptr_begin + glu_region_offset, w_ptr_begin + desc_up.offset, D, 2 * intermediate_size);
        }
        // read down weights
        {
            LOG_VERBOSE(1, "Loading down weights");
            weight_desc_t& desc = _weight_desc.ffn_down;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w;
            q4nx.load_weights(w, desc.format_name(layer_idx));
            copy_weight(w_ptr, w, intermediate_size);
            desc.load();
        }

        // read rms weights
        {
            LOG_VERBOSE(1, "Loading rms weights");
            buffer<bf16> w_rms_pre;
            buffer<bf16> w_rms_post;

            u8* rms_weights_begin = (u8*)rms_weights.data();
            q4nx.load_weights(w_rms_pre, _weight_desc.input_layer_norm.format_name(layer_idx));
            q4nx.load_weights(w_rms_post, _weight_desc.post_attntion_norm.format_name(layer_idx));

            // w_rms_post.memset(1);
            memcpy(rms_weights_begin + _weight_desc.input_layer_norm.offset, w_rms_pre.data(), D * sizeof(bf16));
            memcpy(rms_weights_begin + _weight_desc.post_attntion_norm.offset, w_rms_post.data(), D * sizeof(bf16));
            _weight_desc.input_layer_norm.load();
            _weight_desc.post_attntion_norm.load();
        }

        u8* other_weights_begin = (u8*)ssm_weights.data();
        {
            // load conv_weights
            LOG_VERBOSE(1, "Loading ssm conv weights");
            weight_desc_t& desc = _weight_desc.ssm_conv1d;
            u8* w_ptr = other_weights_begin + desc.offset;
            buffer<bf16> conv_weights;
            q4nx.load_weights(conv_weights, desc.format_name(layer_idx));
            memcpy(w_ptr, conv_weights.data(), conv_weights.size() * sizeof(bf16));
            desc.load();
        }

        {
            // load ssm_norm_weights
            LOG_VERBOSE(1, "Loading ssm norm weights");
            weight_desc_t& desc = _weight_desc.ssm_norm;
            u8* w_ptr = other_weights_begin + desc.offset;
            buffer<bf16> norm_weights;
            q4nx.load_weights(norm_weights, desc.format_name(layer_idx));
            memcpy(w_ptr, norm_weights.data(), linear_v_head_dim * sizeof(bf16));
            desc.load();
        }
        {
            // load ssm a, dt
            LOG_VERBOSE(1, "Loading ssm a, dt weights");
            weight_desc_t& desc_a = _weight_desc.ssm_a;
            weight_desc_t& desc_dt = _weight_desc.ssm_dt;
            buffer<float> a;
            buffer<float> dt;

            q4nx.load_weights(a, desc_a.format_name(layer_idx));
            q4nx.load_weights(dt, desc_dt.format_name(layer_idx));
            memcpy(other_weights_begin + desc_a.offset, a.data(), linear_num_v_heads * sizeof(float));
            memcpy(other_weights_begin + desc_dt.offset, dt.data(), linear_num_v_heads * sizeof(float));

            desc_a.load();
            desc_dt.load();
        }
        {
            // load ssm alpha, beta
            LOG_VERBOSE(1, "Loading ssm alpha, beta weights");
            weight_desc_t& desc_alpha = _weight_desc.ssm_alpha;
            weight_desc_t& desc_beta = _weight_desc.ssm_beta;
            buffer<bf16> alpha;
            buffer<bf16> beta;

            q4nx.load_weights(alpha, desc_alpha.format_name(layer_idx));
            q4nx.load_weights(beta, desc_beta.format_name(layer_idx));

            // the file has the 16 real heads; the rows up to linear_num_v_heads_padded are zero. One row block, so no pairs.
            reorder_cpy_bf16(other_weights_begin + desc_alpha.offset, (const u8*)alpha.data(), alpha.size() / D,
                             linear_num_v_heads_padded, D, 1);
            reorder_cpy_bf16(other_weights_begin + desc_beta.offset, (const u8*)beta.data(), beta.size() / D,
                             linear_num_v_heads_padded, D, 1);

            desc_alpha.load();
            desc_beta.load();
        }
        {
            // load cpu (bf16) ssm alpha, beta for host-side computation
            LOG_VERBOSE(1, "Loading cpu ssm alpha, beta weights");
            weight_desc_t& desc_alpha_cpu = _weight_desc.ssm_alpha_cpu;
            weight_desc_t& desc_beta_cpu = _weight_desc.ssm_beta_cpu;
            buffer<bf16> alpha;
            buffer<bf16> beta;

            q4nx.load_weights(alpha, desc_alpha_cpu.format_name(layer_idx));
            q4nx.load_weights(beta, desc_beta_cpu.format_name(layer_idx));

            memcpy(alpha_proj_cpu.data(), alpha.data(), desc_alpha_cpu.get_size());
            memcpy(beta_proj_cpu.data(), beta.data(), desc_beta_cpu.get_size());

            desc_alpha_cpu.load();
            desc_beta_cpu.load();
        }

        proj_weights.sync_to_device();
        rms_weights.sync_to_device();
        ssm_weights.sync_to_device();
    }

    void load_attn_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& rope_weights){
        constexpr int UP_GATE_OUTDIM_REORDEER = 512;
        minicpm_v_bf16_attn_layer& _weight_desc = static_cast<minicpm_v_bf16_attn_layer&>(*this->weight_desc[this->attn_idx]);
        u8* w_ptr_begin = proj_weights.data();
        {
            LOG_VERBOSE(1, "Loading qkv weights");
            weight_desc_t& desc_q = _weight_desc.attn_q;
            weight_desc_t& desc_k = _weight_desc.attn_k;
            weight_desc_t& desc_v = _weight_desc.attn_v;
            weight_desc_t& desc_gate = _weight_desc.attn_gate;
            u8* w_ptr = w_ptr_begin + desc_q.offset;
            buffer<u8> w_q;
            buffer<u8> w_k;
            buffer<u8> w_v;
            q4nx.load_weights(w_q, desc_q.format_name(layer_idx));
            q4nx.load_weights(w_k, desc_k.format_name(layer_idx));
            q4nx.load_weights(w_v, desc_v.format_name(layer_idx));
            LOG_VERBOSE(1, "Copying qkv weights to buffer");
            size_t w_q_gate_size = w_q.size();
            buffer<u8> w_q_q(w_q.data(),w_q_gate_size / 2);
            buffer<u8> w_gate(w_q.data() + w_q_gate_size / 2, w_q_gate_size / 2);
            copy_weight(w_ptr, w_q_q, D);
            w_ptr += desc_q.get_size();
            copy_weight(w_ptr, w_k, D);
            w_ptr += desc_k.get_size();
            copy_weight(w_ptr, w_v, D);
            w_ptr += desc_v.get_size();
            copy_weight(w_ptr, w_gate, D);
            desc_q.load();
            desc_k.load();
            desc_v.load();
            desc_gate.load();
        }
        // read o weights
        {
            LOG_VERBOSE(1, "Loading o weights");
            weight_desc_t& desc = _weight_desc.attn_output;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w_o;
            q4nx.load_weights(w_o, desc.format_name(layer_idx));
            copy_weight(w_ptr, w_o, DQ);
            desc.load();
        }
        // read up/gate weights
        {
            LOG_VERBOSE(1, "Loading shared up/gate weights");
            weight_desc_t& desc_up = _weight_desc.ffn_up;
            weight_desc_t& desc_gate = _weight_desc.ffn_gate;
            u8* w_ptr = w_ptr_begin + desc_up.offset;
            buffer<u8> w_up;
            buffer<u8> w_gate;
            q4nx.load_weights(w_up, desc_up.format_name(layer_idx));
            q4nx.load_weights(w_gate, desc_gate.format_name(layer_idx));

            assert(desc_up.shape[1] % UP_GATE_OUTDIM_REORDEER == 0);
            assert(desc_gate.shape[1] % UP_GATE_OUTDIM_REORDEER == 0);

            int slices = desc_up.shape[1] / UP_GATE_OUTDIM_REORDEER;

            size_t slice_size = desc_up.get_size() / slices;
            for (int i = 0; i < slices; i++) {
                buffer<u8> up_slice = buffer<u8>(w_up.data() + i * slice_size, slice_size);
                buffer<u8> gate_slice = buffer<u8>(w_gate.data() + i * slice_size, slice_size);
                copy_weight(w_ptr, up_slice, D);
                w_ptr += slice_size;
                copy_weight(w_ptr, gate_slice, D);
                w_ptr += slice_size;
            }
            desc_up.load();
            desc_gate.load();
            if (glu_fused) minicpm_v_bf16_glu_repack(w_ptr_begin + glu_region_offset, w_ptr_begin + desc_up.offset, D, 2 * intermediate_size);
        }
        // read down weights
        {
            LOG_VERBOSE(1, "Loading shared down weights");
            weight_desc_t& desc = _weight_desc.ffn_down;
            u8* w_ptr = w_ptr_begin + desc.offset;
            buffer<u8> w_down;
            q4nx.load_weights(w_down, desc.format_name(layer_idx));
            copy_weight(w_ptr, w_down, intermediate_size);
            desc.load();
        }
        // read rms weights
        {
            LOG_VERBOSE(1, "Loading rms weights");
            weight_desc_t& desc_pre = _weight_desc.input_layer_norm;
            weight_desc_t& desc_post = _weight_desc.post_attntion_norm;
            buffer<bf16> w_rms_pre;
            buffer<bf16> w_rms_post;

            u8* rms_weights_begin = (u8*)rms_weights.data();
            q4nx.load_weights(w_rms_pre, desc_pre.format_name(layer_idx));
            q4nx.load_weights(w_rms_post, desc_post.format_name(layer_idx));

            // w_rms_post.memset(1);
            memcpy(rms_weights_begin + desc_pre.offset, w_rms_pre.data(), D * sizeof(bf16));
            memcpy(rms_weights_begin + desc_post.offset, w_rms_post.data(), D * sizeof(bf16));
            desc_pre.load();
            desc_post.load();
        }
        {
            LOG_VERBOSE(1, "Loading attention norm weights");
            weight_desc_t& desc_q_norm = _weight_desc.attn_q_norm;
            weight_desc_t& desc_k_norm = _weight_desc.attn_k_norm;
            buffer<bf16> q_attn_norm;
            buffer<bf16> k_attn_norm;
            q4nx.load_weights(q_attn_norm, desc_q_norm.format_name(layer_idx));
            q4nx.load_weights(k_attn_norm, desc_k_norm.format_name(layer_idx));
            memcpy(rope_weights.data() + RoPE_DIM, q_attn_norm.data(), DH * sizeof(bf16));
            memcpy(rope_weights.data() + RoPE_DIM + DH, k_attn_norm.data(), DH * sizeof(bf16));
            desc_q_norm.load();
            desc_k_norm.load();
        }

        proj_weights.sync_to_device();
        rms_weights.sync_to_device();
        rope_weights.sync_to_device();
    }
};

#endif
