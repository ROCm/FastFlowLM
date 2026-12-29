// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_model_def.hpp
/// \brief weight-shape definition for MiniCPM5-15B-A2.5B (minicpm5_moe)
/// \author FastFlowLM Team
/// \date 2026-12-03
/// \note Every layer runs on one decode overlay, FLM_Xclbin/MiniCPM5/moe_decoding:
///         * layers 1..27: GQA attention with a sigmoid output gate + 160 experts,
///           top 16, plus one shared expert, all 512 wide, with a sigmoid router
///         * layer 0 (first_k_dense_replace = 1): the same attention + an 8192-wide
///           SwiGLU MLP. SwiGLU is elementwise over its width, so the MLP is the sum
///           of 16 slices of 512: the host stores them as experts 0..15, the router
///           picks those with weight 1 for this layer, and the shared expert is zero.
///       The model has 2 KV heads, the kernels 4 (one per attention CU): every k/v
///       head is loaded twice, [h0, h0, h1, h1], and the KV cache holds each twice.
///       Every projection is Q4_K (4736-byte 32x256 blocks), the lm_head is Q8_0.
///       The layouts and loaders below are ported from moe_decoding's
///       host/decoding_layer.cpp, which is checked against the Q4_K reference;
///       keep them in step with the kernels, not with other engines.
#ifndef __MINICPM5_MOE_MODEL_DEF_HPP__
#define __MINICPM5_MOE_MODEL_DEF_HPP__
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

/// @brief layer 0 (dense MLP as experts 0..15) or a routed MoE layer
enum class minicpm5_moe_layer_kind { dense, moe };

/// @brief one layer's buffers, both kinds
/// @note  proj buffer order = device order: routed up, gate, down (one region,
///        re-cut per expert, see load_layer), k, v, q, gate (one matrix to the
///        proj engine: RoPE takes K/V first, then Q, the output gate tile the
///        gate logits), o, shared up|gate, shared down.
///        rms buffer: [input_layernorm | post_attention_layernorm | router weight].
///        The two kinds differ only in how many experts the routed region holds
///        (16 for layer 0, 160 otherwise); the router weight is always 160 wide
///        (zero for layer 0: the router reads it all the same).
struct minicpm5_moe_layer_def {
    uint32_t experts = 0;   // experts stored in the routed region
    weight_desc_t ffn_up_exps, ffn_gate_exps, ffn_down_exps;
    weight_desc_t attn_k, attn_v, attn_q, attn_gate, attn_output;
    weight_desc_t ffn_up_shexp, ffn_gate_shexp, ffn_down_shexp;
    weight_desc_t input_layer_norm, post_attntion_norm, ffn_gate_inp;
    size_t proj_bytes = 0, rms_bytes = 0;
    size_t router_bias_dma_offset = 0;   // byte offset in rms buffer: [160 fp32 bias | int32 layer | 3 pad]

    std::vector<weight_desc_t*> proj_all() {
        return {&ffn_up_exps, &ffn_gate_exps, &ffn_down_exps,
                &attn_k, &attn_v, &attn_q, &attn_gate, &attn_output,
                &ffn_up_shexp, &ffn_gate_shexp, &ffn_down_shexp};
    }
    std::vector<weight_desc_t*> rms_all() { return {&input_layer_norm, &post_attntion_norm, &ffn_gate_inp}; }
    std::vector<weight_desc_t*> all() {
        std::vector<weight_desc_t*> v = proj_all();
        for (weight_desc_t* w : rms_all()) v.push_back(w);
        return v;
    }
};

struct minicpm5_moe_desc {
    // ---- values baked into the xclbins (FLM_Xclbin/MiniCPM5/*/models/*.h) ----
    // build() refuses a config.json that disagrees: the kernels would not notice.
    static constexpr uint32_t KERNEL_D = 2048;
    static constexpr uint32_t KERNEL_DH = 128;
    static constexpr uint32_t KERNEL_HEADS = 32;
    static constexpr uint32_t KERNEL_KV_HEADS = 4;        // model KV heads, each twice
    static constexpr uint32_t MODEL_KV_HEADS = 2;
    static constexpr uint32_t KERNEL_DENSE_WIDTH = 8192;  // layer 0 = TOP_K experts
    static constexpr uint32_t KERNEL_EXPERT_WIDTH = 512;
    static constexpr uint32_t KERNEL_EXPERTS = 160;
    static constexpr uint32_t KERNEL_TOP_K = 16;
    static constexpr uint32_t KERNEL_FIRST_K_DENSE = 1;   // FIRST_K_DENSE: the router's fixed-expert layers
    static constexpr uint32_t KERNEL_MAX_LAYERS = 28;     // the router's per-layer address table
    static constexpr uint32_t KERNEL_VOCAB = 131072;      // lm_head.xclbin
    static constexpr float KERNEL_ROUTER_SCALING = 3.66f; // ROUTER_SCALING

    // up/gate rows per proj round (one round = 16 cores x 32 rows = 512 values):
    // shared expert [up 256 | gate 256], routed experts [up 64 | gate 64] per column
    static constexpr int SHARED_ROWS_PER_ROUND = 256;
    static constexpr int EXPERT_ROWS_PER_ROUND = 64;
    // router weight blocks: 32 experts x 256 inputs (router_weight_row/col_block)
    static constexpr int ROUTER_ROW_BLOCK = 32;
    static constexpr int ROUTER_COL_BLOCK = 256;
    // the router memtile holds this many experts' weights; the rest go straight
    // to the router helper (MT_EXPERTS in iron/router_w_memtile.py)
    static constexpr uint32_t ROUTER_MT_EXPERTS = 128;
    // DMA-streamed router bias packet on IT5 ch1: [160 fp32 biases | int32 layer_idx | 3 pad] = 164 u32 = 328 bf16
    static constexpr uint32_t ROUTER_BIAS_DMA_WORDS = KERNEL_EXPERTS + 4;
    static constexpr size_t ROUTER_BIAS_DMA_BYTES = ROUTER_BIAS_DMA_WORDS * sizeof(uint32_t);
    // attention: 2 array columns, each holding 2 of the 4 KV heads
    static constexpr int ATTN_COLS = 2;
    // the attention reads K/V in 16-token chunks, so MAX_L must be whole chunks
    static constexpr int KV_CHUNK = 16;
    // largest KV cache the engine allocates (the 128K default context)
    static constexpr uint32_t MAX_CONTEXT = 131072;

    static constexpr size_t Q4K_BLOCK_BYTES = 4736;       // one 32 x 256 Q4_K block
    static constexpr size_t Q80_BLOCK_BYTES = 8704;       // one 32 x 256 Q8_0 block

    uint32_t num_hidden_layers;
    uint32_t D, DH, DQ, DK, DV, RoPE_DIM;
    uint32_t num_heads;
    uint32_t num_kv_heads;         // the kernels' (4): model heads duplicated
    uint32_t model_kv_heads;       // config.json's (2)
    uint32_t dense_width;          // intermediate_size, layer 0's MLP
    uint32_t expert_width;         // moe_intermediate_size (routed and shared)
    uint32_t num_experts, top_k;
    uint32_t first_k_dense;
    uint32_t vocab_size, vocab_size_padded;
    f32 rms_norm_eps;
    f32 rope_theta;
    f32 router_scaling;            // routed_scaling_factor: weights = score / sum * this
    std::vector<f32> inv_freq;     // RoPE_DIM / 2, fp32 like transformers

    minicpm5_moe_layer_def dense;  // layer 0: 16 experts
    minicpm5_moe_layer_def moe;    // layers 1..: 160 experts

    inline minicpm5_moe_layer_kind layer_kind(int idx) const {
        return idx < (int)first_k_dense ? minicpm5_moe_layer_kind::dense : minicpm5_moe_layer_kind::moe;
    }
    inline minicpm5_moe_layer_def& layer_def(int idx) {
        return layer_kind(idx) == minicpm5_moe_layer_kind::dense ? dense : moe;
    }
    inline const minicpm5_moe_layer_def& layer_def(int idx) const {
        return layer_kind(idx) == minicpm5_moe_layer_kind::dense ? dense : moe;
    }

    /// @brief one layer's KV cache in elements: [K col 0][K col 1][V col 0][V col 1],
    ///        each MAX_L x (1 true KV head x DH) -- shared across each column's 2 CUs
    inline size_t get_kv_cache_elems(uint32_t MAX_L) const {
        return (size_t)MAX_L * 2 * model_kv_heads * DH;
    }
    /// @brief zero rows after the last block (V col 1): the prefill attention reads
    ///        whole 128-row blocks up to ~380 rows past MAX_L for a chunk that ends
    ///        near it (the other blocks' overrun lands in the next block: finite,
    ///        and masked)
    static constexpr uint32_t KV_TAIL_ROWS = 512;
    /// @brief elements to allocate per layer: the cache plus its zero tail
    inline size_t get_kv_cache_alloc_elems(uint32_t MAX_L) const {
        return get_kv_cache_elems(MAX_L) + (size_t)KV_TAIL_ROWS * kv_col_row();
    }
    /// @brief elements per token of one column's K (or V) block (true model KV heads, no dup)
    inline size_t kv_col_row() const { return (size_t)(model_kv_heads / ATTN_COLS) * DH; }
    /// @brief element offset of a column's K (kv = 0) or V (kv = 1) block
    ///        (kv_cache_view::row in minicpm5_moe_prefill_ops.hpp has the same rule)
    inline size_t kv_block_offset(int col, int kv, uint32_t MAX_L) const {
        return (size_t)(2 * kv + col) * MAX_L * kv_col_row();
    }
    /// @brief rope buffer: [cos RoPE_DIM/2 | sin RoPE_DIM/2] (no q/k norm)
    inline size_t get_rope_rms_elems() const { return RoPE_DIM; }
    /// @brief lm_head buffer bytes: Q8_0, vocab padded to 1024 rows
    inline size_t get_lm_head_w_size() const {
        return (size_t)vocab_size_padded / 32 * (D / 256) * Q80_BLOCK_BYTES;
    }

    inline void build(LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        num_heads = config.get("num_attention_heads");
        model_kv_heads = config.get("num_key_value_heads", num_heads);
        num_kv_heads = KERNEL_KV_HEADS;
        DH = config.get("head_dim", D / num_heads);
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        RoPE_DIM = DH;                                   // full-head rotation (NEOX)
        dense_width = config.get("intermediate_size");
        expert_width = config.get("moe_intermediate_size");
        num_experts = config.get("n_routed_experts");
        top_k = config.get("num_experts_per_tok");
        first_k_dense = config.get("first_k_dense_replace", 1);
        vocab_size = config.get("vocab_size");
        vocab_size_padded = (vocab_size + 1024 - 1) / 1024 * 1024;
        // (eos_token_id is a list here; the tokens to stop on are the frontend's)
        rms_norm_eps = config.get<f32>("rms_norm_eps", 1e-6f);
        router_scaling = config.get<f32>("routed_scaling_factor", 1.0f);
        rope_theta = config.get<f32>("rope_theta", 10000.0f);
        inv_freq.resize(RoPE_DIM / 2);
        for (uint32_t i = 0; i < RoPE_DIM / 2; i++) {
            // fp32, as transformers builds it: theta^(-2i / dim)
            inv_freq[i] = (f32)(1.0 / std::pow((double)rope_theta, (2.0 * i) / RoPE_DIM));
        }

        DEBUG_BLOCK(1,
        std::cout << "================ minicpm5_moe_desc ================" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers" << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "first_k_dense"     << " = " << first_k_dense << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)"   << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)"     << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "DQ / DK / DV"      << " = " << DQ << " / " << DK << " / " << DV << std::endl;
        std::cout << std::left << std::setw(28) << "heads / kv (model)" << " = " << num_heads << " / " << num_kv_heads
                  << " (" << model_kv_heads << ")" << std::endl;
        std::cout << std::left << std::setw(28) << "dense_width"       << " = " << dense_width << std::endl;
        std::cout << std::left << std::setw(28) << "expert_width"      << " = " << expert_width << std::endl;
        std::cout << std::left << std::setw(28) << "experts / top_k"   << " = " << num_experts << " / " << top_k << std::endl;
        std::cout << std::left << std::setw(28) << "rms_norm_eps"      << " = " << rms_norm_eps << std::endl;
        std::cout << std::left << std::setw(28) << "rope_theta"        << " = " << rope_theta << std::endl;
        std::cout << std::left << std::setw(28) << "router_scaling"    << " = " << router_scaling << std::endl;
        std::cout << std::left << std::setw(28) << "vocab (padded)"    << " = " << vocab_size << " (" << vocab_size_padded << ")" << std::endl;
        std::cout << "==============================================" << std::endl;
        )

        _check_against_kernels();
        _build_layer(dense, dense_width / expert_width);
        _build_layer(moe, num_experts);
    }

    /// @brief one layer's weights; returns nothing, every value is in the buffers
    /// @param proj Q4_K projections in proj engine order (layer_def(idx).proj_all()),
    ///        relaid for the int8-mmul kernel
    /// @param rms [input_layernorm | post_attention_layernorm | router weight in read order]
    /// @param router_bias out: the fp32 expert bias (moe_expert_bias; zero for layer 0),
    ///        sent with RTP writes
    void load_layer(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, std::vector<float>& router_bias);

    /// @brief lm_head.weight (Q8_0) in lm_head.xclbin's read order
    void load_lm_head(Q4NX& q4nx, buffer<u8>& dst);

private:
    inline void _check_against_kernels() {
        struct { const char* name; uint32_t got, want; } checks[] = {
            {"hidden_size", D, KERNEL_D},
            {"head_dim", DH, KERNEL_DH},
            {"num_attention_heads", num_heads, KERNEL_HEADS},
            {"num_key_value_heads", model_kv_heads, MODEL_KV_HEADS},
            {"intermediate_size", dense_width, KERNEL_DENSE_WIDTH},
            {"moe_intermediate_size", expert_width, KERNEL_EXPERT_WIDTH},
            {"n_routed_experts", num_experts, KERNEL_EXPERTS},
            {"num_experts_per_tok", top_k, KERNEL_TOP_K},
            {"first_k_dense_replace", first_k_dense, KERNEL_FIRST_K_DENSE},
            {"vocab_size (padded)", vocab_size_padded, KERNEL_VOCAB},
        };
        for (auto& c : checks) {
            if (c.got != c.want) {
                throw std::runtime_error(std::string("minicpm5_moe_npu: config ") + c.name + " = " + std::to_string(c.got) +
                                         ", but the xclbins are built for " + std::to_string(c.want));
            }
        }
        if (num_hidden_layers > KERNEL_MAX_LAYERS) {
            throw std::runtime_error("minicpm5_moe_npu: the MoE router keeps addresses for " +
                                     std::to_string(KERNEL_MAX_LAYERS) + " layers only");
        }
        if (std::fabs(router_scaling - KERNEL_ROUTER_SCALING) > 1e-6f) {
            throw std::runtime_error("minicpm5_moe_npu: routed_scaling_factor " + std::to_string(router_scaling) +
                                     " differs from the router kernel's");
        }
        // layer 0's MLP is exactly the TOP_K experts the router fixes for it
        if (dense_width != top_k * expert_width) {
            throw std::runtime_error("minicpm5_moe_npu: intermediate_size must be num_experts_per_tok x moe_intermediate_size");
        }
    }

    /// @param experts how many experts the routed region holds
    inline void _build_layer(minicpm5_moe_layer_def& L, uint32_t experts) {
        L.experts = experts;
        L.ffn_up_exps = weight_desc_t(flm_q4k, {D, expert_width, experts}, "model.layer.%d.mlp.up_exps_proj.weight");
        L.ffn_gate_exps = weight_desc_t(flm_q4k, {D, expert_width, experts}, "model.layer.%d.mlp.gate_exps_proj.weight");
        L.ffn_down_exps = weight_desc_t(flm_q4k, {expert_width, D, experts}, "model.layer.%d.mlp.down_exps_proj.weight");
        L.attn_k = weight_desc_t(flm_q4k, {D, DK}, "model.layer.%d.self_attn.k_proj.weight");
        L.attn_v = weight_desc_t(flm_q4k, {D, DV}, "model.layer.%d.self_attn.v_proj.weight");
        L.attn_q = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.q_proj.weight");
        L.attn_gate = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.gate_proj.weight");
        L.attn_output = weight_desc_t(flm_q4k, {DQ, D}, "model.layer.%d.self_attn.o_proj.weight");
        L.ffn_up_shexp = weight_desc_t(flm_q4k, {D, expert_width}, "model.layer.%d.mlp.share_up_exps_proj.weight");
        L.ffn_gate_shexp = weight_desc_t(flm_q4k, {D, expert_width}, "model.layer.%d.mlp.share_gate_exps_proj.weight");
        L.ffn_down_shexp = weight_desc_t(flm_q4k, {expert_width, D}, "model.layer.%d.mlp.share_down_exps_proj.weight");
        L.input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.input_layernorm.weight");
        L.post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.post_attention_layernorm.weight");
        L.ffn_gate_inp = weight_desc_t(flm_bf16, {D, num_experts}, "model.layer.%d.moe_router.weight");

        weight_container proj_c, rms_c;
        for (weight_desc_t* w : L.proj_all()) proj_c.add_weight(*w);
        for (weight_desc_t* w : L.rms_all()) rms_c.add_weight(*w);
        L.proj_bytes = proj_c.get_size();
        L.router_bias_dma_offset = rms_c.get_size();
        L.rms_bytes = L.router_bias_dma_offset + ROUTER_BIAS_DMA_BYTES;
        // shim DMA offsets are 32-bit, and one buffer per layer keeps them small
        if (L.proj_bytes >= 512ull * 1024 * 1024) {
            throw std::runtime_error("minicpm5_moe_npu: one layer's weights do not fit 512 MB");
        }
    }
};

#endif
