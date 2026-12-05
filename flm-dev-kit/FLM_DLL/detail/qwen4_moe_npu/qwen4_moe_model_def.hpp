// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_model_def.hpp
/// \brief Config parsing and weight layout descriptors for Qwen4-35B-A3B.
#pragma once

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "weight_desc.hpp"

struct qwen4_hc_weight_def {
    weight_desc_t hc_norm;
    weight_desc_t input_mix_down;
    weight_desc_t input_mix_up;
    weight_desc_t block_inject;
};

struct qwen4_ple_weight_def {
    weight_desc_t key_proj;
    weight_desc_t value_proj;
    weight_desc_t norm_key;
    weight_desc_t norm_query;
    weight_desc_t norm_conv;
    weight_desc_t conv1d;
};

struct qwen4_moe_layer_weight_def {
    qwen4_hc_weight_def attn_hc;
    qwen4_hc_weight_def mlp_hc;
    bool has_ple = false;
    int ple_layer_index = -1;
    qwen4_ple_weight_def ple;

    weight_desc_t ffn_down_exps;
    weight_desc_t ffn_down_shexp;
    weight_desc_t ffn_gate_exps;
    weight_desc_t ffn_gate_shexp;
    weight_desc_t ffn_up_exps;
    weight_desc_t ffn_up_shexp;
    weight_desc_t ffn_gate_inp;
    weight_desc_t ffn_gate_inp_shexp;
    virtual ~qwen4_moe_layer_weight_def() = default;
};

struct qwen4_moe_linear_layer : public qwen4_moe_layer_weight_def {
    weight_desc_t linear_attn_qkv;
    weight_desc_t attn_gate;
    weight_desc_t ssm_a;
    weight_desc_t ssm_alpha;
    weight_desc_t ssm_beta;
    weight_desc_t ssm_conv1d;
    weight_desc_t ssm_dt;
    weight_desc_t ssm_norm;
    weight_desc_t ssm_out;
};

struct qwen4_moe_attn_layer : public qwen4_moe_layer_weight_def {
    weight_desc_t attn_q;
    weight_desc_t attn_gate;  // merged with attn_q in q4nx
    weight_desc_t attn_k;
    weight_desc_t attn_v;
    weight_desc_t attn_output;
    weight_desc_t attn_q_norm;
    weight_desc_t attn_k_norm;

    // QSA Indexer
    weight_desc_t indexer_q_proj;
    weight_desc_t indexer_k_proj;
    weight_desc_t indexer_q_norm;
    weight_desc_t indexer_k_norm;
};

struct qwen4_moe_desc {
    int full_attention_interval = 4;
    int attn_idx = 3;
    int lin_idx = 0;

    // Backbone dimensions (matching Qwen3.6-35B-A3B / Qwen4-35B-A3B defaults)
    uint32_t num_hidden_layers = 40;
    uint32_t D = 2048;
    uint32_t DH = 256;
    uint32_t DQ = 4096;
    uint32_t DK = 512;
    uint32_t DV = 512;
    uint32_t num_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t linear_qk_head_dim = 128;
    uint32_t linear_v_head_dim = 128;
    uint32_t linear_num_qk_heads = 16;
    uint32_t linear_num_v_heads = 32;
    uint32_t linear_num_v_heads_padded = 32;
    uint32_t conv_kernel_size = 4;
    uint32_t Linear_DQ = 2048;
    uint32_t Linear_DK = 2048;
    uint32_t Linear_DV = 4096;
    uint32_t Linear_DQKV = 8192;
    uint32_t intermediate_size = 512;
    uint32_t shared_intermediate_size = 512;
    uint32_t RoPE_DIM = 64;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    uint32_t vocab_size = 248320;
    uint32_t vocab_size_padded = 248832;
    int num_experts = 256;
    int num_activate_experts = 8;
    bool norm_topk_prob = true;
    std::string output_gate_type = "sigmoid";

    // Qwen4-specific parameters
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 256;
    uint32_t hc_hidden_size = 8192;

    uint32_t indexer_n_heads = 4;
    uint32_t indexer_kv_heads = 1;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_compress_ratio = 4;

    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t ple_embed_dim = 2048;
    uint32_t ple_conv_kernel_size = 4;
    int64_t ngram_vocab_size_base = 10000000;
    int64_t ngram_vocab_divisor = 512;
    int64_t eos_token_id = 248044;
    uint64_t seed = 42;
    std::vector<int> ple_layer_ids;  // 1-indexed per HF config (e.g. [2] -> layer_idx == 1)
    std::vector<bool> layer_is_attn;

    std::vector<float> inv_freq;
    qwen4_hc_weight_def final_hc_mixer;
    std::vector<std::unique_ptr<qwen4_moe_layer_weight_def>> weight_desc;

    // NPU packed BO layout metadata (populated when npu_layout_compatible() is true)
    bool npu_layout_ready = false;
    size_t size_per_expert = 0;
    size_t attn_total_proj_weights_byte_size = 0;
    size_t attn_rms_weights_byte_size = 0;
    size_t linear_total_proj_weights_byte_size = 0;
    size_t linear_rms_weights_byte_size = 0;
    size_t linear_ssm_weights_byte_size = 0;

    inline bool npu_layout_compatible() const {
        return D == 2048 &&
               DH == 256 &&
               DQ == 4096 &&
               DK == 512 &&
               DV == 512 &&
               num_heads == 16 &&
               num_kv_heads == 2 &&
               Linear_DQ == 2048 &&
               Linear_DK == 2048 &&
               Linear_DV == 4096 &&
               Linear_DQKV == 8192 &&
               linear_num_qk_heads == 16 &&
               linear_num_v_heads == 32 &&
               linear_qk_head_dim == 128 &&
               linear_v_head_dim == 128 &&
               conv_kernel_size == 4 &&
               intermediate_size > 0 &&
               (intermediate_size % 512 == 0) &&
               shared_intermediate_size > 0 &&
               (shared_intermediate_size % 512 == 0) &&
               num_experts > 0;
    }

    inline bool is_attn_layer(int layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_is_attn.size()) {
            return layer_is_attn[static_cast<size_t>(layer_idx)];
        }
        return (layer_idx % full_attention_interval) == (full_attention_interval - 1);
    }

    inline int get_ple_layer_index(int layer_idx) const {
        for (size_t idx = 0; idx < ple_layer_ids.size(); ++idx) {
            if (ple_layer_ids[idx] == layer_idx + 1) {
                return static_cast<int>(idx);
            }
        }
        return -1;
    }

    inline bool is_ple_layer(int layer_idx) const {
        return get_ple_layer_index(layer_idx) >= 0;
    }

    inline size_t get_kv_cache_size(uint32_t max_len) const {
        return static_cast<size_t>(max_len) * (DK + DV);
    }

    inline size_t get_linear_cache_size() const {
        return static_cast<size_t>(conv_kernel_size - 1) * Linear_DQKV * sizeof(bf16) +
               static_cast<size_t>(linear_num_v_heads) * linear_v_head_dim * linear_qk_head_dim * sizeof(float);
    }

    inline size_t get_conv_w_size() const {
        return static_cast<size_t>(conv_kernel_size) * Linear_DQKV * sizeof(bf16);
    }

    inline size_t get_s_offset() const {
        return static_cast<size_t>(conv_kernel_size - 1) * Linear_DQKV;
    }

    inline size_t get_lm_head_w_size(flm_dtype_t dtype = flm_q80) const {
        return get_quantization_byte_size(static_cast<size_t>(vocab_size_padded) * D, dtype);
    }

    // Representative BO byte offsets (matching Qwen3.6-35B-A3B prefill xclbin expectations)
    inline uint32_t get_shexp_upgate_offset() const {
        return static_cast<uint32_t>(weight_desc[lin_idx]->ffn_up_shexp.offset);
    }
    inline uint32_t get_shexp_gate_offset() const {
        return static_cast<uint32_t>(weight_desc[lin_idx]->ffn_gate_shexp.offset);
    }
    inline uint32_t get_shexp_down_offset() const {
        return static_cast<uint32_t>(weight_desc[lin_idx]->ffn_down_shexp.offset);
    }
    inline uint32_t get_upgate_exp_offset() const {
        return static_cast<uint32_t>(weight_desc[lin_idx]->ffn_up_exps.offset);
    }
    inline size_t get_upgate_exp_offset(int exp_id) const {
        return weight_desc[lin_idx]->ffn_up_exps.offset + static_cast<size_t>(2) * exp_id * size_per_expert;
    }
    inline size_t get_down_exp_offset(int exp_id) const {
        return weight_desc[lin_idx]->ffn_down_exps.offset + static_cast<size_t>(exp_id) * size_per_expert;
    }
    inline size_t get_shexp_score_offset() const {
        return weight_desc[lin_idx]->ffn_gate_inp_shexp.offset;
    }
    inline size_t get_exp_score_offset() const {
        return weight_desc[lin_idx]->ffn_gate_inp.offset;
    }

    inline uint32_t get_attn_q_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_attn_layer*>(weight_desc[attn_idx].get())->attn_q.offset);
    }
    inline uint32_t get_attn_k_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_attn_layer*>(weight_desc[attn_idx].get())->attn_k.offset);
    }
    inline uint32_t get_attn_v_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_attn_layer*>(weight_desc[attn_idx].get())->attn_v.offset);
    }
    inline uint32_t get_attn_g_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_attn_layer*>(weight_desc[attn_idx].get())->attn_gate.offset);
    }
    inline uint32_t get_attn_o_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_attn_layer*>(weight_desc[attn_idx].get())->attn_output.offset);
    }

    inline uint32_t get_linear_qkv_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->linear_attn_qkv.offset);
    }
    inline uint32_t get_linear_g_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->attn_gate.offset);
    }
    inline uint32_t get_linear_o_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_out.offset);
    }
    inline uint32_t get_linear_ssm_norm_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_norm.offset);
    }
    inline uint32_t get_linear_alpha_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_alpha.offset);
    }
    inline uint32_t get_linear_beta_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_beta.offset);
    }
    inline uint32_t get_linear_A_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_a.offset);
    }
    inline uint32_t get_linear_dt_offset() const {
        return static_cast<uint32_t>(static_cast<const qwen4_moe_linear_layer*>(weight_desc[lin_idx].get())->ssm_dt.offset);
    }

    /// @brief Vertical block reorder at 32x256 quantization chunk granularity for XDNA2 MM/dequant_mm xclbins.
    static inline void reorder_cpy(u8* dst, const u8* src_data, size_t src_bytes, int col, flm_dtype_t dtype, int vertical_blocks = 2) {
        assert(is_quantize(dtype));
        const size_t a_block_size = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, dtype);
        const int blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
        assert(blocks_per_row > 0);
        const int rows = static_cast<int>(src_bytes / a_block_size / static_cast<size_t>(blocks_per_row));

        u8* dst_ptr = dst;
        for (int r = 0; r < rows; r += vertical_blocks) {
            for (int c = 0; c < blocks_per_row; ++c) {
                for (int i = 0; i < vertical_blocks; ++i) {
                    const int row = r + i;
                    if (row < rows) {
                        const u8* src_ptr = src_data + (static_cast<size_t>(row) * blocks_per_row + c) * a_block_size;
                        std::memcpy(dst_ptr, src_ptr, a_block_size);
                    } else {
                        std::memset(dst_ptr, 0, a_block_size);
                    }
                    dst_ptr += a_block_size;
                }
            }
        }
    }

    static inline void reorder_cpy(u8* dst, const buffer<u8>& src, int col, flm_dtype_t dtype, int vertical_blocks = 2) {
        reorder_cpy(dst, src.data(), src.size(), col, dtype, vertical_blocks);
    }

    /// @brief Dual-stream lm_head reorder matching Qwen3.5/3.6 lm_head.xclbin (2 MM2S channels per column).
    static inline void reorder_cpy_lm_head(u8* dst, const u8* src_data, size_t src_bytes, int col, flm_dtype_t dtype, int vertical_blocks = 4) {
        assert(is_quantize(dtype));
        assert(vertical_blocks % 2 == 0 && "the two weight streams split the band evenly");
        const size_t a_block_size = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, dtype);
        const int blocks_per_row = col / QXNX_COL_BLOCK_SIZE;
        assert(blocks_per_row > 0);
        const int rows = static_cast<int>(src_bytes / a_block_size / static_cast<size_t>(blocks_per_row));
        const int rows_per_stream = vertical_blocks / 2;

        u8* dst_ptr = dst;
        for (int r = 0; r < rows; r += vertical_blocks) {
            for (int half = 0; half < 2; ++half) {
                for (int c = 0; c < blocks_per_row; ++c) {
                    for (int i = 0; i < rows_per_stream; ++i) {
                        const int row = r + half * rows_per_stream + i;
                        if (row < rows) {
                            const u8* src_ptr = src_data + (static_cast<size_t>(row) * blocks_per_row + c) * a_block_size;
                            std::memcpy(dst_ptr, src_ptr, a_block_size);
                        } else {
                            std::memset(dst_ptr, 0, a_block_size);
                        }
                        dst_ptr += a_block_size;
                    }
                }
            }
        }
    }

    static inline void reorder_cpy_lm_head(u8* dst, const buffer<u8>& src, int col, flm_dtype_t dtype, int vertical_blocks = 4) {
        reorder_cpy_lm_head(dst, src.data(), src.size(), col, dtype, vertical_blocks);
    }

    inline void build(const LM_Config& config) {
        const auto& root = config._json_config;
        const auto& tc = (root.contains("text_config") && root["text_config"].is_object())
                             ? root["text_config"]
                             : root;

        num_hidden_layers = cfg_get<uint32_t>(tc, "num_hidden_layers", 40u);
        D = cfg_get<uint32_t>(tc, "hidden_size", 2048u);
        DH = cfg_get<uint32_t>(tc, "head_dim", 256u);
        num_heads = cfg_get<uint32_t>(tc, "num_attention_heads", 16u);
        num_kv_heads = cfg_get<uint32_t>(tc, "num_key_value_heads", 2u);
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;

        linear_qk_head_dim = cfg_get<uint32_t>(tc, "linear_key_head_dim", 128u);
        linear_v_head_dim = cfg_get<uint32_t>(tc, "linear_value_head_dim", 128u);
        linear_num_qk_heads = cfg_get<uint32_t>(tc, "linear_num_key_heads", 16u);
        linear_num_v_heads = cfg_get<uint32_t>(tc, "linear_num_value_heads", 32u);
        linear_num_v_heads_padded = ((linear_num_v_heads + 31u) / 32u) * 32u;
        conv_kernel_size = cfg_get<uint32_t>(tc, "linear_conv_kernel_dim", 4u);
        Linear_DQ = linear_qk_head_dim * linear_num_qk_heads;
        Linear_DK = linear_qk_head_dim * linear_num_qk_heads;
        Linear_DV = linear_v_head_dim * linear_num_v_heads;
        Linear_DQKV = Linear_DQ + Linear_DK + Linear_DV;

        uint32_t default_inter = cfg_get<uint32_t>(tc, "intermediate_size", 512u);
        intermediate_size = cfg_get<uint32_t>(tc, "moe_intermediate_size", default_inter);
        shared_intermediate_size = cfg_get<uint32_t>(tc, "shared_expert_intermediate_size", intermediate_size);

        float partial_rotary = cfg_get<float>(tc, "partial_rotary_factor", 0.25f);
        rope_theta = cfg_get<float>(tc, "rope_theta", 10000000.0f);
        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            rope_theta = cfg_get<float>(rp, "rope_theta", rope_theta);
            partial_rotary = cfg_get<float>(rp, "partial_rotary_factor", partial_rotary);
        }
        RoPE_DIM = static_cast<uint32_t>(std::round(static_cast<float>(DH) * partial_rotary));
        if (RoPE_DIM == 0) RoPE_DIM = DH;
        if (RoPE_DIM % 2 != 0) RoPE_DIM -= 1;

        rms_norm_eps = cfg_get<float>(tc, "rms_norm_eps", 1e-6f);
        full_attention_interval = cfg_get<int>(tc, "full_attention_interval", 4);
        if (full_attention_interval <= 0) full_attention_interval = 4;
        num_experts = cfg_get<int>(tc, "num_experts", 256);
        num_activate_experts = cfg_get<int>(tc, "num_experts_per_tok", 8);
        norm_topk_prob = cfg_get<bool>(tc, "norm_topk_prob", true);
        output_gate_type = cfg_get<std::string>(tc, "output_gate_type", "sigmoid");
        if (output_gate_type.empty()) {
            output_gate_type = cfg_get<std::string>(tc, "hidden_act", "silu");
        }
        vocab_size = cfg_get<uint32_t>(tc, "vocab_size", 248320u);
        vocab_size_padded = ((vocab_size + 1023u) / 1024u) * 1024u;

        hc_count = cfg_get<uint32_t>(tc, "hc_count", 4u);
        hc_lowrank = cfg_get<uint32_t>(tc, "hc_lowrank", 256u);
        hc_hidden_size = hc_count * D;

        indexer_n_heads = cfg_get<uint32_t>(tc, "indexer_n_heads", 4u);
        indexer_kv_heads = cfg_get<uint32_t>(tc, "indexer_kv_heads", 1u);
        indexer_head_dim = cfg_get<uint32_t>(tc, "indexer_head_dim", 128u);
        indexer_budget = cfg_get<uint32_t>(tc, "indexer_budget", 2048u);
        indexer_compress_ratio = cfg_get<uint32_t>(tc, "indexer_compress_ratio", 4u);

        ngram_size = cfg_get<uint32_t>(tc, "ngram_size", 3u);
        heads_per_ngram = cfg_get<uint32_t>(tc, "heads_per_ngram", 8u);
        ple_embed_dim = cfg_get<uint32_t>(tc, "ple_embed_dim", 2048u);
        ple_conv_kernel_size = cfg_get<uint32_t>(tc, "ple_conv_kernel_size", 4u);
        ngram_vocab_size_base = cfg_get<int64_t>(tc, "ngram_vocab_size_base", int64_t(10000000));
        ngram_vocab_divisor = cfg_get<int64_t>(tc, "make_ngram_vocab_size_divisible_by", int64_t(512));
        seed = cfg_get<uint64_t>(tc, "seed", 42ULL);

        eos_token_id = 248044;
        if (tc.contains("eos_token_id") && !tc["eos_token_id"].is_null()) {
            if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].empty()) {
                eos_token_id = tc["eos_token_id"][0].get<int64_t>();
            } else if (tc["eos_token_id"].is_number_integer()) {
                eos_token_id = tc["eos_token_id"].get<int64_t>();
            }
        } else if (root.contains("eos_token_id") && !root["eos_token_id"].is_null()) {
            if (root["eos_token_id"].is_array() && !root["eos_token_id"].empty()) {
                eos_token_id = root["eos_token_id"][0].get<int64_t>();
            } else if (root["eos_token_id"].is_number_integer()) {
                eos_token_id = root["eos_token_id"].get<int64_t>();
            }
        }

        ple_layer_ids.clear();
        if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
            for (const auto& v : tc["ple_layer_ids"]) {
                ple_layer_ids.push_back(v.get<int>());
            }
        }

        layer_is_attn.assign(num_hidden_layers, false);
        if (tc.contains("layer_types") && tc["layer_types"].is_array() &&
            tc["layer_types"].size() == num_hidden_layers) {
            for (uint32_t i = 0; i < num_hidden_layers; ++i) {
                std::string lt = tc["layer_types"][i].get<std::string>();
                layer_is_attn[i] = (lt != "linear_attention");
            }
        } else {
            for (uint32_t i = 0; i < num_hidden_layers; ++i) {
                layer_is_attn[i] = (static_cast<int>(i) % full_attention_interval) == (full_attention_interval - 1);
            }
        }

        inv_freq.resize(RoPE_DIM / 2);
        for (uint32_t i = 0; i < RoPE_DIM / 2; ++i) {
            inv_freq[i] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(RoPE_DIM));
        }

        lin_idx = 0;
        attn_idx = full_attention_interval - 1;
        for (uint32_t i = 0; i < num_hidden_layers; ++i) {
            if (!layer_is_attn[i]) {
                lin_idx = static_cast<int>(i);
                break;
            }
        }
        for (uint32_t i = 0; i < num_hidden_layers; ++i) {
            if (layer_is_attn[i]) {
                attn_idx = static_cast<int>(i);
                break;
            }
        }

        final_hc_mixer.hc_norm = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.hyper_connection_mixer.hc_norm.weight");
        final_hc_mixer.hc_norm.indp();
        final_hc_mixer.input_mix_down = weight_desc_t(flm_bf16, {hc_lowrank, hc_hidden_size}, "model.hyper_connection_mixer.input_mix_weight_down.weight");
        final_hc_mixer.input_mix_down.indp();
        final_hc_mixer.input_mix_up = weight_desc_t(flm_bf16, {hc_hidden_size, hc_lowrank}, "model.hyper_connection_mixer.input_mix_weight_up.weight");
        final_hc_mixer.input_mix_up.indp();

        weight_desc.resize(num_hidden_layers);
        npu_layout_ready = false;
        size_per_expert = 0;
        attn_total_proj_weights_byte_size = 0;
        attn_rms_weights_byte_size = 0;
        linear_total_proj_weights_byte_size = 0;
        linear_rms_weights_byte_size = 0;
        linear_ssm_weights_byte_size = 0;

        const bool build_npu_layout = npu_layout_compatible();
        weight_container attn_proj_weights_helper;
        weight_container attn_rms_weights_helper;
        weight_container linear_proj_weights_helper;
        weight_container linear_rms_weights_helper;
        weight_container linear_ssm_weights_helper;
        bool is_attn_helper_initialized = false;
        bool is_linear_helper_initialized = false;

        for (uint32_t i = 0; i < num_hidden_layers; ++i) {
            std::unique_ptr<qwen4_moe_layer_weight_def> base;
            qwen4_moe_attn_layer* attn_ptr = nullptr;
            qwen4_moe_linear_layer* lin_ptr = nullptr;
            if (is_attn_layer(static_cast<int>(i))) {
                auto layer = std::make_unique<qwen4_moe_attn_layer>();
                layer->attn_q = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.q_proj.weight");
                layer->attn_gate = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.q_proj.weight");
                layer->attn_k = weight_desc_t(flm_q4k, {D, DK}, "model.layer.%d.self_attn.k_proj.weight");
                layer->attn_v = weight_desc_t(flm_q4k, {D, DV}, "model.layer.%d.self_attn.v_proj.weight");
                layer->attn_output = weight_desc_t(flm_q4k, {DQ, D}, "model.layer.%d.self_attn.o_proj.weight");
                layer->attn_q_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.q_norm.weight");
                layer->attn_k_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.k_norm.weight");
                layer->indexer_q_proj = weight_desc_t(flm_bf16, {indexer_n_heads * indexer_head_dim, D}, "model.layer.%d.self_attn.indexer.q_proj.weight");
                layer->indexer_q_proj.indp();
                layer->indexer_k_proj = weight_desc_t(flm_bf16, {indexer_kv_heads * indexer_head_dim, D}, "model.layer.%d.self_attn.indexer.k_proj.weight");
                layer->indexer_k_proj.indp();
                layer->indexer_q_norm = weight_desc_t(flm_bf16, {indexer_head_dim}, "model.layer.%d.self_attn.indexer.q_layernorm.weight");
                layer->indexer_q_norm.indp();
                layer->indexer_k_norm = weight_desc_t(flm_bf16, {indexer_head_dim}, "model.layer.%d.self_attn.indexer.k_layernorm.weight");
                layer->indexer_k_norm.indp();
                attn_ptr = layer.get();
                base = std::move(layer);
            } else {
                auto layer = std::make_unique<qwen4_moe_linear_layer>();
                layer->linear_attn_qkv = weight_desc_t(flm_q4k, {D, Linear_DQKV}, "model.layer.%d.linear_attn.qkv_proj.weight");
                layer->attn_gate = weight_desc_t(flm_q4k, {D, Linear_DV}, "model.layer.%d.self_attn.gate_proj.weight");
                layer->ssm_a = weight_desc_t(flm_f32, {linear_num_v_heads}, "model.layer.%d.linear_attn.ssm_a");
                layer->ssm_alpha = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layer.%d.linear_attn.ssm_alpha_proj.weight");
                layer->ssm_beta = weight_desc_t(flm_bf16, {D, linear_num_v_heads}, "model.layer.%d.linear_attn.ssm_beta_proj.weight");
                layer->ssm_conv1d = weight_desc_t(flm_bf16, {Linear_DQKV, conv_kernel_size}, "model.layer.%d.linear_attn.ssm_conv1d.weight");
                layer->ssm_dt = weight_desc_t(flm_f32, {linear_num_v_heads}, "model.layer.%d.linear_attn.ssm_dt.bias");
                layer->ssm_norm = weight_desc_t(flm_bf16, {linear_v_head_dim}, "model.layer.%d.linear_attn.ssm_norm.weight");
                layer->ssm_out = weight_desc_t(flm_q4k, {Linear_DV, D}, "model.layer.%d.linear_attn.ssm_out_proj.weight");
                lin_ptr = layer.get();
                base = std::move(layer);
            }

            base->attn_hc.hc_norm = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.layer.%d.attn_hyper_connection.hc_norm.weight");
            base->attn_hc.hc_norm.indp();
            base->attn_hc.input_mix_down = weight_desc_t(flm_bf16, {hc_lowrank, hc_hidden_size}, "model.layer.%d.attn_hyper_connection.input_mix_weight_down.weight");
            base->attn_hc.input_mix_down.indp();
            base->attn_hc.input_mix_up = weight_desc_t(flm_bf16, {hc_hidden_size, hc_lowrank}, "model.layer.%d.attn_hyper_connection.input_mix_weight_up.weight");
            base->attn_hc.input_mix_up.indp();
            base->attn_hc.block_inject = weight_desc_t(flm_bf16, {hc_count, hc_hidden_size}, "model.layer.%d.attn_hyper_connection.block_inject_weight.weight");
            base->attn_hc.block_inject.indp();

            base->mlp_hc.hc_norm = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.layer.%d.mlp_hyper_connection.hc_norm.weight");
            base->mlp_hc.hc_norm.indp();
            base->mlp_hc.input_mix_down = weight_desc_t(flm_bf16, {hc_lowrank, hc_hidden_size}, "model.layer.%d.mlp_hyper_connection.input_mix_weight_down.weight");
            base->mlp_hc.input_mix_down.indp();
            base->mlp_hc.input_mix_up = weight_desc_t(flm_bf16, {hc_hidden_size, hc_lowrank}, "model.layer.%d.mlp_hyper_connection.input_mix_weight_up.weight");
            base->mlp_hc.input_mix_up.indp();
            base->mlp_hc.block_inject = weight_desc_t(flm_bf16, {hc_count, hc_hidden_size}, "model.layer.%d.mlp_hyper_connection.block_inject_weight.weight");
            base->mlp_hc.block_inject.indp();

            int ple_idx = get_ple_layer_index(static_cast<int>(i));
            if (ple_idx >= 0) {
                base->has_ple = true;
                base->ple_layer_index = ple_idx;
                base->ple.key_proj = weight_desc_t(flm_bf16, {hc_hidden_size, ple_embed_dim}, "model.layer.%d.ple.key_proj.weight");
                base->ple.key_proj.indp();
                base->ple.value_proj = weight_desc_t(flm_bf16, {D, ple_embed_dim}, "model.layer.%d.ple.value_proj.weight");
                base->ple.value_proj.indp();
                base->ple.norm_key = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.layer.%d.ple.norm_key.weight");
                base->ple.norm_key.indp();
                base->ple.norm_query = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.layer.%d.ple.norm_query.weight");
                base->ple.norm_query.indp();
                base->ple.norm_conv = weight_desc_t(flm_bf16, {hc_hidden_size}, "model.layer.%d.ple.norm_conv.weight");
                base->ple.norm_conv.indp();
                base->ple.conv1d = weight_desc_t(flm_bf16, {hc_hidden_size, ple_conv_kernel_size}, "model.layer.%d.ple.conv1d.weight");
                base->ple.conv1d.indp();
            }

            base->ffn_down_exps = weight_desc_t(flm_q4k, {intermediate_size, D, static_cast<uint32_t>(num_experts)}, "model.layer.%d.mlp.down_exps_proj.weight");
            base->ffn_down_shexp = weight_desc_t(flm_q4k, {shared_intermediate_size, D}, "model.layer.%d.mlp.share_down_exps_proj.weight");
            base->ffn_up_exps = weight_desc_t(flm_q4k, {D, intermediate_size, static_cast<uint32_t>(num_experts)}, "model.layer.%d.mlp.up_exps_proj.weight");
            base->ffn_up_shexp = weight_desc_t(flm_q4k, {D, shared_intermediate_size}, "model.layer.%d.mlp.share_up_exps_proj.weight");
            base->ffn_gate_exps = weight_desc_t(flm_q4k, {D, intermediate_size, static_cast<uint32_t>(num_experts)}, "model.layer.%d.mlp.gate_exps_proj.weight");
            base->ffn_gate_shexp = weight_desc_t(flm_q4k, {D, shared_intermediate_size}, "model.layer.%d.mlp.share_gate_exps_proj.weight");
            base->ffn_gate_inp = weight_desc_t(flm_bf16, {D, static_cast<uint32_t>(num_experts)}, "model.layer.%d.moe_router.weight");
            base->ffn_gate_inp_shexp = weight_desc_t(flm_bf16, {D}, "model.layer.%d.shared_expert_gate.weight");

            if (build_npu_layout) {
                if (attn_ptr != nullptr && !is_attn_helper_initialized) {
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_up_exps);
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_gate_exps);
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_down_exps);
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_up_shexp);
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_gate_shexp);
                    attn_proj_weights_helper.add_weight(attn_ptr->ffn_down_shexp);
                    attn_proj_weights_helper.add_weight(attn_ptr->attn_q);
                    attn_proj_weights_helper.add_weight(attn_ptr->attn_k);
                    attn_proj_weights_helper.add_weight(attn_ptr->attn_v);
                    attn_proj_weights_helper.add_weight(attn_ptr->attn_gate);
                    attn_proj_weights_helper.add_weight(attn_ptr->attn_output);

                    // layer.xclbin rms_core.W_in expects 3*D bf16: [0..2D) zero pad, [2D..3D) shared_expert_gate,
                    // immediately followed by [D, num_experts] router weights (see DESIGN_QWEN4.md Section 3).
                    weight_desc_t pad_in_norm(flm_bf16, {D}, "pad_in_norm");
                    weight_desc_t pad_post_norm(flm_bf16, {D}, "pad_post_norm");
                    attn_rms_weights_helper.add_weight(pad_in_norm);
                    attn_rms_weights_helper.add_weight(pad_post_norm);
                    attn_rms_weights_helper.add_weight(attn_ptr->ffn_gate_inp_shexp);
                    attn_rms_weights_helper.add_weight(attn_ptr->ffn_gate_inp);
                    is_attn_helper_initialized = true;
                }
                if (lin_ptr != nullptr && !is_linear_helper_initialized) {
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_up_exps);
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_gate_exps);
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_down_exps);
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_up_shexp);
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_gate_shexp);
                    linear_proj_weights_helper.add_weight(lin_ptr->ffn_down_shexp);
                    linear_proj_weights_helper.add_weight(lin_ptr->linear_attn_qkv);
                    linear_proj_weights_helper.add_weight(lin_ptr->attn_gate);

                    weight_desc_t pad_in_norm(flm_bf16, {D}, "pad_in_norm");
                    weight_desc_t pad_post_norm(flm_bf16, {D}, "pad_post_norm");
                    linear_rms_weights_helper.add_weight(pad_in_norm);
                    linear_rms_weights_helper.add_weight(pad_post_norm);
                    linear_rms_weights_helper.add_weight(lin_ptr->ffn_gate_inp_shexp);
                    linear_rms_weights_helper.add_weight(lin_ptr->ffn_gate_inp);

                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_conv1d);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_norm);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_a);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_dt);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_alpha);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_beta);
                    linear_ssm_weights_helper.add_weight(lin_ptr->ssm_out);

                    size_per_expert = lin_ptr->ffn_down_exps.get_size() / static_cast<size_t>(num_experts);
                    is_linear_helper_initialized = true;
                }
            }

            weight_desc[i] = std::move(base);
        }

        if (build_npu_layout && is_attn_helper_initialized && is_linear_helper_initialized) {
            attn_total_proj_weights_byte_size = attn_proj_weights_helper.get_size();
            attn_rms_weights_byte_size = attn_rms_weights_helper.get_size();
            linear_total_proj_weights_byte_size = linear_proj_weights_helper.get_size();
            linear_rms_weights_byte_size = linear_rms_weights_helper.get_size();
            linear_ssm_weights_byte_size = linear_ssm_weights_helper.get_size();
            npu_layout_ready = true;
        }
    }
};
