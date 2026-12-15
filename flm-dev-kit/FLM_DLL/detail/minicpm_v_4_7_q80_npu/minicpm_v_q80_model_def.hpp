// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm_v_q80_model_def.hpp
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
/// Q8_0 package (MiniCPM-V-4.7-1B-Q80-NPU2): every projection and the lm_head are flm_q80, stored as
/// [rows / 32][K / 256] blocks of 8,704 B (256 bf16 scales, then 8,192 int8, both column-major). The device
/// buffers hold the decode kernel's layout (FLM_Xclbin/MiniCPM_V_Q80/decoding, __Q8_0__): whole blocks, the two
/// row blocks of a pair interleaved per 256 columns (reorder_cpy). The host matmuls read the same blocks
/// (minicpm_v_q80_cpu::dequant_row_block). ssm_alpha / ssm_beta stay bf16 (the kernel's AB_QUANT_TYPE) in
/// the bf16 block layout (reorder_cpy_bf16). The descriptor shapes keep the Q4 engine's {K, N} order (shape[1]
/// is the output dimension the up/gate slicing reads). The prefill matmuls on the array read a second, bfp16
/// copy packed at load from the Q8_0 blocks dequantized to bf16 (dequant_q80_to_bf16, minicpm_v_q80_mm_bfp16.hpp).
///
/// Two points the port depends on and that must not be "fixed" without re-measuring:
///   * inv_freq[32] below is rope_theta = 1e7 over RoPE_DIM = 256 * 0.25 = 64, i.e.
///     1e7^(-i/32). MiniCPM's rope_parameters are byte-identical to Qwen3.5-0.8B's.
///   * attn_gate aliases q_proj.weight. q_proj is [4096, 1024] = num_heads * head_dim * 2
///     and carries q and the output gate interleaved PER HEAD, so the loader reads the
///     same tensor twice and splits it.
#ifndef __MINICPM_V_Q80_MODEL_DEF_HPP__
#define __MINICPM_V_Q80_MODEL_DEF_HPP__
#include <bit>
#include <memory>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
struct minicpm_v_q80_layer_weright_def{
    weight_desc_t input_layer_norm;
    weight_desc_t post_attntion_norm;
    weight_desc_t ffn_down;
    weight_desc_t ffn_gate;
    weight_desc_t ffn_up;
    virtual ~minicpm_v_q80_layer_weright_def() = default;
};

struct minicpm_v_q80_linear_layer : public minicpm_v_q80_layer_weright_def{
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

struct minicpm_v_q80_attn_layer : public minicpm_v_q80_layer_weright_def{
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
struct minicpm_v_q80_desc {
    static constexpr f32 inv_freq[32] = {
        1.000000000e+00, 6.042963862e-01, 3.651741445e-01, 2.206733972e-01, 1.333521456e-01, 8.058421314e-02, 4.869675264e-02, 2.942727320e-02,
        1.778279431e-02, 1.074607857e-02, 6.493816618e-03, 3.924189601e-03, 2.371373819e-03, 1.433012658e-03, 8.659643354e-04, 5.232990952e-04,
        3.162277862e-04, 1.910952997e-04, 1.154781930e-04, 6.978305464e-05, 4.216965317e-05, 2.548296652e-05, 1.539926416e-05, 9.305720596e-06,
        5.623413472e-06, 3.398208264e-06, 2.053524895e-06, 1.240937763e-06, 7.498942409e-07, 4.531583784e-07, 2.738419767e-07, 1.654817083e-07,
    };

    /// @brief every projection and the lm_head; alpha/beta stay flm_bf16
    static constexpr flm_dtype_t proj_dtype = flm_q80;
    /// @brief bytes of one 32 x 256 Q8_0 block
    static size_t q80_block_bytes() { return get_quantization_byte_size((size_t)QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, flm_q80); }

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
    std::vector<std::unique_ptr<minicpm_v_q80_layer_weright_def>> weight_desc;

    // aggregated buffer byte sizes (one representative layer of each kind)
    size_t attn_total_proj_weights_byte_size = 0;
    size_t attn_rms_weights_byte_size = 0;
    size_t linear_total_proj_weights_byte_size = 0;
    size_t linear_rms_weights_byte_size = 0;
    size_t linear_ssm_weights_byte_size = 0;

    minicpm_v_q80_desc() {}
    minicpm_v_q80_desc(LM_Config config) { build(config); }

    inline bool is_attn_layer(int layer_idx) {
        return (layer_idx % full_attention_interval) == (full_attention_interval - 1);
    }

    inline size_t get_kv_cache_size(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }
    inline size_t get_linear_cache_size() { return (size_t)(conv_kernel_size - 1) * (Linear_DQ + Linear_DK + Linear_DV) * sizeof(bf16) + (size_t)linear_num_v_heads * linear_v_head_dim * linear_qk_head_dim * sizeof(float); }
    /// @brief the DECODE=cpu lm_head buffer: the file's [rows / 32][D / 256] Q8_0 blocks, zero blocks up to vocab_size_padded rows
    inline size_t get_lm_head_w_size() { return (size_t)vocab_size_padded / QXNX_ROW_BLOCK_SIZE * (D / QXNX_COL_BLOCK_SIZE) * q80_block_bytes(); }
    inline size_t get_conv_w_size() { return (size_t)conv_kernel_size * (Linear_DQ + Linear_DK + Linear_DV) * sizeof(bf16); }
    inline size_t get_s_offset() { return (size_t)(conv_kernel_size - 1) * (Linear_DQ + Linear_DK + Linear_DV); }

    inline uint32_t get_upgate_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ffn_up.offset; }
    inline uint32_t get_down_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ffn_down.offset; }

    inline uint32_t get_attn_q_offset() {return ((minicpm_v_q80_attn_layer*)(weight_desc[attn_idx].get()))->attn_q.offset; }
    inline uint32_t get_attn_k_offset() {return ((minicpm_v_q80_attn_layer*)(weight_desc[attn_idx].get()))->attn_k.offset; }
    inline uint32_t get_attn_v_offset() {return ((minicpm_v_q80_attn_layer*)(weight_desc[attn_idx].get()))->attn_v.offset; }
    inline uint32_t get_attn_g_offset() {return ((minicpm_v_q80_attn_layer*)(weight_desc[attn_idx].get()))->attn_gate.offset; }
    inline uint32_t get_attn_o_offset() {return ((minicpm_v_q80_attn_layer*)(weight_desc[attn_idx].get()))->attn_output.offset; }

    inline uint32_t get_linear_qkv_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->linear_attn_qkv.offset; }
    inline uint32_t get_linear_g_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->attn_gate.offset; }
    inline uint32_t get_linear_o_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_out.offset; }
    inline uint32_t get_linear_ssm_norm_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_norm.offset; }
    inline uint32_t get_linear_alpha_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_alpha.offset; }
    inline uint32_t get_linear_beta_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_beta.offset; }
    inline uint32_t get_linear_A_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_a.offset; }
    inline uint32_t get_linear_dt_offset() {return ((minicpm_v_q80_linear_layer*)(weight_desc[lin_idx].get()))->ssm_dt.offset; }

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
        std::cout << "================ minicpm_v_q80_desc ================" << std::endl;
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
                auto layer = std::make_unique<minicpm_v_q80_attn_layer>();
                layer->attn_k = weight_desc_t(proj_dtype, {D, DK}, "model.layers.%d.self_attn.k_proj.weight");
                layer->attn_k_norm = weight_desc_t(flm_bf16, {DH}, "model.layers.%d.self_attn.k_norm.weight");
                layer->input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
                layer->attn_q = weight_desc_t(proj_dtype, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight");
                layer->attn_q_norm = weight_desc_t(flm_bf16, {DH}, "model.layers.%d.self_attn.q_norm.weight");
                layer->attn_v = weight_desc_t(proj_dtype, {D, DV}, "model.layers.%d.self_attn.v_proj.weight");
                layer->ffn_down = weight_desc_t(proj_dtype, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
                layer->ffn_up = weight_desc_t(proj_dtype, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
                layer->ffn_gate = weight_desc_t(proj_dtype, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
                layer->post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");
                layer->attn_output = weight_desc_t(proj_dtype, {DQ, D}, "model.layers.%d.self_attn.o_proj.weight");
                layer->attn_gate = weight_desc_t(proj_dtype, {D, DQ}, "model.layers.%d.self_attn.q_proj.weight"); // special actully merged with q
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
                auto layer = std::make_unique<minicpm_v_q80_linear_layer>();
                layer->linear_attn_qkv = weight_desc_t(proj_dtype, {D, Linear_DQ + Linear_DK + Linear_DV}, "model.layers.%d.linear_attn.qkv_proj.weight");
                layer->attn_gate = weight_desc_t(proj_dtype, {D, Linear_DV}, "model.layers.%d.self_attn.gate_proj.weight");
                layer->ssm_a = weight_desc_t(flm_f32, {linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_a");
                layer->ssm_alpha = weight_desc_t(flm_bf16, {D, linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_alpha_proj.weight");
                layer->ssm_beta = weight_desc_t(flm_bf16, {D, linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_beta_proj.weight");
                layer->ssm_conv1d = weight_desc_t(flm_bf16, {Linear_DV + Linear_DQ + Linear_DK, conv_kernel_size}, "model.layers.%d.linear_attn.ssm_conv1d.weight");
                layer->ssm_dt = weight_desc_t(flm_f32, {linear_num_v_heads_padded}, "model.layers.%d.linear_attn.ssm_dt.bias");
                layer->ssm_norm = weight_desc_t(flm_bf16, {linear_v_head_dim}, "model.layers.%d.linear_attn.ssm_norm.weight");
                layer->ssm_out = weight_desc_t(proj_dtype, {Linear_DV, D}, "model.layers.%d.linear_attn.ssm_out_proj.weight");
                layer->ssm_alpha_cpu = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layers.%d.linear_attn.ssm_alpha_proj.bf16.weight");
                layer->ssm_beta_cpu = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layers.%d.linear_attn.ssm_beta_proj.bf16.weight");
                layer->post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.post_attention_layernorm.weight");
                layer->input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layers.%d.input_layernorm.weight");
                layer->ffn_down = weight_desc_t(proj_dtype, {intermediate_size, D}, "model.layers.%d.mlp.down_proj.weight");
                layer->ffn_up = weight_desc_t(proj_dtype, {D, intermediate_size}, "model.layers.%d.mlp.up_proj.weight");
                layer->ffn_gate = weight_desc_t(proj_dtype, {D, intermediate_size}, "model.layers.%d.mlp.gate_proj.weight");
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

        check_q80_alignment(static_cast<minicpm_v_q80_attn_layer&>(*weight_desc[attn_idx]).all());
        check_q80_alignment(static_cast<minicpm_v_q80_linear_layer&>(*weight_desc[lin_idx]).all());

        attn_total_proj_weights_byte_size = attn_proj_weights_helper.get_size();
        attn_rms_weights_byte_size = attn_rms_weights_helper.get_size();

        linear_total_proj_weights_byte_size = linear_proj_weights_helper.get_size();
        linear_rms_weights_byte_size = linear_rms_weights_helper.get_size();
        linear_ssm_weights_byte_size = linear_ssm_weights_helper.get_size();
    }

    /// @brief every Q8_0 weight must start 64-byte aligned in its buffer: the kernel reads the scales with 512-bit loads,
    ///        and a 32-byte aligned block gives shifted scales, not an error
    static void check_q80_alignment(const std::vector<weight_desc_t*>& all) {
        for (weight_desc_t* d : all) {
            if (d->dtype == proj_dtype && d->offset % 64 != 0) {
                throw std::runtime_error("minicpm_v_q80_desc: " + d->format_name(0) + " offset " + std::to_string(d->offset) +
                                         " is not 64-byte aligned");
            }
        }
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
    static constexpr int PAIR_BLOCKS = 2;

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

    /// @brief a Q8_0 weight of model.q4nx ([rows / 32][K / 256] blocks) into the device buffer in the decode kernel's
    ///        layout: for each pair of row blocks, for each 256-column block, the pair's two blocks (FLM_Xclbin/MiniCPM_V_Q80/
    ///        decoding/host reorder_cpy). Every projection has an even number of row blocks.
    static void copy_weight(u8* dst, const buffer<u8>& src, int K){
        const size_t block = q80_block_bytes();
        const int blocks_per_row = K / QXNX_COL_BLOCK_SIZE;
        const size_t row_block_bytes = block * blocks_per_row;
        if (K % QXNX_COL_BLOCK_SIZE != 0 || src.size() % (row_block_bytes * PAIR_BLOCKS) != 0) {
            throw std::runtime_error("minicpm_v_q80_desc::copy_weight: " + std::to_string(src.size()) + " B is not whole Q8_0 row-block pairs of K = " +
                                     std::to_string(K));
        }
        const int row_blocks = (int)(src.size() / row_block_bytes);
        u8* d = dst;
        for (int rb = 0; rb < row_blocks; rb += PAIR_BLOCKS) {
            for (int cb = 0; cb < blocks_per_row; cb++) {
                for (int i = 0; i < PAIR_BLOCKS; i++) {
                    memcpy(d, src.data() + (size_t)(rb + i) * row_block_bytes + (size_t)cb * block, block);
                    d += block;
                }
            }
        }
    }

    /// @brief shift a positive integer right by `shift` bits, rounding to nearest even
    static uint32_t shift_right_rne(uint32_t v, int shift){
        if (shift <= 0) return v << -shift;
        const uint32_t kept = v >> shift;
        const uint32_t rest = v & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        const bool round_up = rest > half || (rest == half && (kept & 1u));
        return kept + (round_up ? 1u : 0u);
    }

    /// @brief bf16 bits of q * d, rounded to nearest even, in integer math only (exact for bf16 denormal scales whatever
    ///        the FPU's flush-to-zero mode is)
    static uint16_t q80_value_bf16(int8_t q, uint16_t d_bits){
        const uint32_t d_exp = (d_bits >> 7) & 0xFFu;
        const uint32_t d_mant = d_bits & 0x7Fu;
        const uint16_t sign = (uint16_t)((d_bits & 0x8000u) ^ (q < 0 ? 0x8000u : 0u));
        const uint32_t d_significand = d_exp ? (d_mant | 0x80u) : d_mant;
        const uint32_t product = (uint32_t)(q < 0 ? -q : q) * d_significand;
        if (product == 0) return sign;
        // d = d_significand * 2^(d_field - 134), with d_field = 1 for denormals; a bf16 result is significand * 2^(field - 134)
        const int d_field = d_exp ? (int)d_exp : 1;
        const int top_bit = (int)std::bit_width(product) - 1;
        const int result_field = d_field + top_bit - 7;
        if (result_field >= 1) {
            uint32_t significand = shift_right_rne(product, top_bit - 7);
            int field = result_field;
            if (significand == 0x100u) { significand >>= 1; field++; }
            if (field >= 0xFF) return (uint16_t)(sign | 0x7F80u);
            return (uint16_t)(sign | (uint32_t)field << 7 | (significand & 0x7Fu));
        }
        // a denormal result is exact: its mantissa field is product * 2^(d_field - 1), below 0x80
        return (uint16_t)(sign | (product << (d_field - 1)));
    }

    /// @brief a Q8_0 weight of model.q4nx ([rows / 32][K / 256] blocks) as row-major (rows, K) bf16: bf16(q * d), the values the
    ///        converter's quantizer was checked against (fake_quant "d5"; it keeps -0 where int8 has only 0). Feeds the
    ///        prefill's bfp16 packing.
    static buffer<u8> dequant_q80_to_bf16(const buffer<u8>& src, int K){
        const size_t block = q80_block_bytes();
        const int blocks_per_row = K / QXNX_COL_BLOCK_SIZE;
        const size_t row_block_bytes = block * blocks_per_row;
        if (K % QXNX_COL_BLOCK_SIZE != 0 || src.size() % row_block_bytes != 0) {
            throw std::runtime_error("minicpm_v_q80_desc::dequant_q80_to_bf16: " + std::to_string(src.size()) + " B is not whole Q8_0 row blocks of K = " +
                                     std::to_string(K));
        }
        const int row_blocks = (int)(src.size() / row_block_bytes);
        constexpr int groups = QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE;
        buffer<u8> out((size_t)row_blocks * QXNX_ROW_BLOCK_SIZE * K * sizeof(bf16));
        uint16_t* dst = reinterpret_cast<uint16_t*>(out.data());
        #pragma omp parallel for schedule(static)
        for (int rb = 0; rb < row_blocks; rb++) {
            for (int cb = 0; cb < blocks_per_row; cb++) {
                const u8* blk = src.data() + (size_t)rb * row_block_bytes + (size_t)cb * block;
                const uint16_t* scales = reinterpret_cast<const uint16_t*>(blk);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + groups * QXNX_ROW_BLOCK_SIZE * sizeof(bf16));
                for (int r = 0; r < QXNX_ROW_BLOCK_SIZE; r++) {
                    uint16_t* row = dst + ((size_t)rb * QXNX_ROW_BLOCK_SIZE + r) * K + (size_t)cb * QXNX_COL_BLOCK_SIZE;
                    for (int c = 0; c < QXNX_COL_BLOCK_SIZE; c++) {
                        const uint16_t d = scales[(c / GGML_GROUP_SIZE) * QXNX_ROW_BLOCK_SIZE + r];
                        row[c] = q80_value_bf16(qs[c * QXNX_ROW_BLOCK_SIZE + r], d);
                    }
                }
            }
        }
        return out;
    }

    /// @brief lm_head as a run of layer.xclbin's projection engine (mode 2): 8 weight streams one after another; stream (col, ch) holds,
    ///        per 512-row round, row-block pair round * 8 + stream: for each 256-column block the pair's two whole Q8_0 blocks (no halves,
    ///        no padding); row blocks past the file are zero. FLM_Xclbin/MiniCPM_V_Q80/decoding/host reorder_cpy_lm_head_in_layer_q80.
    static constexpr int lm_head_streams = 8;
    static constexpr int lm_head_rows_per_round = 512;
    inline int get_lm_head_in_layer_rows() const { return (vocab_size + lm_head_rows_per_round - 1) / lm_head_rows_per_round * lm_head_rows_per_round; }
    inline size_t get_lm_head_in_layer_w_size() const { return (size_t)get_lm_head_in_layer_rows() / QXNX_ROW_BLOCK_SIZE * (D / QXNX_COL_BLOCK_SIZE) * q80_block_bytes(); }

    void reorder_cpy_lm_head_in_layer(u8 *dst, const buffer<u8> &src) const
    {
        const size_t block = q80_block_bytes();
        const int blocks_per_row = D / QXNX_COL_BLOCK_SIZE;
        const int stored_row_blocks = (int)(src.size() / block / blocks_per_row);
        const int rounds = get_lm_head_in_layer_rows() / lm_head_rows_per_round;
        u8* d = dst;
        for (int stream = 0; stream < lm_head_streams; stream++) {
            for (int r = 0; r < rounds; r++) {
                const int pair = r * lm_head_streams + stream;
                for (int cb = 0; cb < blocks_per_row; cb++) {
                    for (int i = 0; i < PAIR_BLOCKS; i++) {
                        const int row_block = pair * PAIR_BLOCKS + i;
                        if (row_block < stored_row_blocks) {
                            memcpy(d, src.data() + ((size_t)row_block * blocks_per_row + cb) * block, block);
                        } else {
                            memset(d, 0, block);
                        }
                        d += block;
                    }
                }
            }
        }
    }

    void load_linear_weights(int layer_idx, Q4NX& q4nx, buffer<u8>& proj_weights, buffer<bf16>& rms_weights, buffer<bf16>& ssm_weights, buffer<bf16>& alpha_proj_cpu, buffer<bf16>& beta_proj_cpu){
        constexpr int UP_GATE_OUTDIM_REORDEER = 512;
        minicpm_v_q80_linear_layer& _weight_desc = static_cast<minicpm_v_q80_linear_layer&>(*this->weight_desc[this->lin_idx]);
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
        minicpm_v_q80_attn_layer& _weight_desc = static_cast<minicpm_v_q80_attn_layer&>(*this->weight_desc[this->attn_idx]);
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
