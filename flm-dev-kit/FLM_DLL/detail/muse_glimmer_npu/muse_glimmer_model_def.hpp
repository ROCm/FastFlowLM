// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_model_def.hpp
/// \brief weight-shape definition for Muse-Glimmer-1.5-30B (text)
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note 52 dense layers, one layout for all of them (layer.xclbin):
///         x -> rms * input_norm -> k|v|q|gate projection
///           -> per-head q/k RMS norms (q_norm = qk_scale_factor, k_norm = 1)
///           -> RoPE (NEOX, theta 5e5) on sliding layers, none (NoPE) on full layers
///           -> attention (32 q heads, a 2048-token window on sliding layers)
///           -> o * sigmoid(gate) -> o_proj -> rms(eps 1e-8) * post_attention_norm -> + x
///           -> rms * pre_feedforward_norm -> silu(gate) * up -> down
///           -> rms(eps 1e-8) * post_feedforward_norm -> + x
///       The embedding is RMS-normed without a weight before layer 0; the final norm
///       is a plain weight; logits = cap * tanh(z * output_multiplier / cap).
///       The four layer norms are stored in model.q4nx as (1 + w) already (the GGUF
///       form): they are used as stored. model.norm is plain w.
///       The checkpoint has 2 KV heads; the kernels take 4 (2 per attention column),
///       so each KV head's k/v rows are loaded twice: q head h still reads the same
///       values (q head h -> KV head h / 8 -> checkpoint head h / 16).
///       Every projection and the lm_head are Q4_K (4736-byte 32x256 blocks).
#ifndef __MUSE_GLIMMER_MODEL_DEF_HPP__
#define __MUSE_GLIMMER_MODEL_DEF_HPP__
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

/// @brief one layer's buffers
/// @note  proj buffer order = device order: k (4 heads), v (4 heads), q, gate (one
///        matrix to the proj engine), o, up|gate (interleaved per slab), down.
///        rms buffer: [input | post_attention | pre_feedforward | post_feedforward].
///        q/k norms live in the rope buffer, placed by hand.
struct muse_glimmer_layer_def {
    weight_desc_t attn_k, attn_v, attn_q, attn_gate, attn_output;
    weight_desc_t ffn_up, ffn_gate, ffn_down;
    weight_desc_t input_norm, post_attention_norm, pre_feedforward_norm, post_feedforward_norm;
    weight_desc_t attn_q_norm, attn_k_norm;
    size_t proj_bytes = 0, rms_bytes = 0;

    std::vector<weight_desc_t*> proj_all() {
        return {&attn_k, &attn_v, &attn_q, &attn_gate, &attn_output, &ffn_up, &ffn_gate, &ffn_down};
    }
    std::vector<weight_desc_t*> rms_all() {
        return {&input_norm, &post_attention_norm, &pre_feedforward_norm, &post_feedforward_norm};
    }
    std::vector<weight_desc_t*> all() {
        std::vector<weight_desc_t*> v = proj_all();
        for (weight_desc_t* w : rms_all()) v.push_back(w);
        v.push_back(&attn_q_norm);
        v.push_back(&attn_k_norm);
        return v;
    }
};

struct muse_glimmer_desc {
    // ---- values baked into the xclbins ----
    // build() refuses a config.json that disagrees: the kernels would not notice.
    static constexpr uint32_t KERNEL_D = 6656;
    static constexpr uint32_t KERNEL_DH = 128;
    static constexpr uint32_t KERNEL_HEADS = 32;
    static constexpr uint32_t KERNEL_KV_HEADS = 4;       // the checkpoint's 2, each loaded twice
    static constexpr uint32_t KERNEL_FFN = 19968;
    static constexpr uint32_t KERNEL_VOCAB = 202752;     // vocab_size padded to 1024 rows
    // up/gate rows per proj slab: [up SLAB | gate SLAB] repeated
    static constexpr int UP_GATE_SLAB = 256;
    // attention: 2 array columns, each holding 2 of the 4 KV heads
    static constexpr int ATTN_COLS = 2;
    // the attention reads K/V in 16-token chunks, so MAX_L must be whole chunks
    static constexpr int KV_CHUNK = 16;
    // largest KV cache the engine allocates (106 KB a token over 52 layers: 13.6 GB)
    static constexpr uint32_t MAX_CONTEXT = 131072;

    static constexpr size_t Q4K_BLOCK_BYTES = 4736;       // one 32 x 256 Q4_K block

    uint32_t num_hidden_layers;
    uint32_t D, DH, DQ, DK, DV, RoPE_DIM;
    uint32_t num_heads, num_kv_heads;      // num_kv_heads: the kernels' (KERNEL_KV_HEADS)
    uint32_t ckpt_kv_heads;                // num_key_value_heads in config.json
    uint32_t ffn_width;
    uint32_t sliding_window;               // a key is kept iff q - k < sliding_window
    uint32_t vocab_size, vocab_size_padded;
    f32 rms_norm_eps;                      // input / pre-ffn / q / k / final norms
    f32 post_norm_eps;                     // post-attention / post-ffn norms
    f32 rope_theta;
    f32 qk_scale_factor;                   // the q_norm weight (checked at load)
    f32 output_multiplier, logit_softcap;
    std::vector<f32> inv_freq;             // RoPE_DIM / 2, fp32 like transformers
    std::vector<uint8_t> layer_sliding;    // layer_types == "sliding_attention"
    std::vector<uint8_t> layer_rope;       // layer_rope_theta != 0

    muse_glimmer_layer_def layer;          // every layer has this layout

    inline bool is_sliding(int idx) const { return layer_sliding[idx] != 0; }
    inline bool has_rope(int idx) const { return layer_rope[idx] != 0; }
    /// @brief keys a query at position `pos` attends to start here (inclusive)
    inline uint32_t window_begin(int idx, uint32_t pos) const {
        return is_sliding(idx) && pos + 1 > sliding_window ? pos + 1 - sliding_window : 0;
    }
    /// @brief elements of one k|v|q|gate projection row
    inline uint32_t kvqg_stride() const { return DK + DV + 2 * DQ; }

    /// @brief one layer's KV cache in elements: [K col 0][K col 1][V col 0][V col 1],
    ///        each MAX_L x (2 KV heads x DH). Full length for every layer: a
    ///        sliding layer still writes row pos, and reads its window out of it.
    inline size_t get_kv_cache_elems(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }
    /// @brief zero rows after the last block (V col 1): the prefill attention reads
    ///        whole 128-row blocks past MAX_L for a chunk that ends near it
    static constexpr uint32_t KV_TAIL_ROWS = 512;
    inline size_t get_kv_cache_alloc_elems(uint32_t MAX_L) const {
        return get_kv_cache_elems(MAX_L) + (size_t)KV_TAIL_ROWS * kv_col_row();
    }
    /// @brief elements per token of one column's K (or V) block
    inline size_t kv_col_row() const { return (size_t)(num_kv_heads / ATTN_COLS) * DH; }
    /// @brief element offset of a column's K (kv = 0) or V (kv = 1) block
    ///        (kv_cache_view::row in muse_glimmer_prefill_ops.hpp has the same rule)
    inline size_t kv_block_offset(int col, int kv, uint32_t MAX_L) const {
        return (size_t)(2 * kv + col) * MAX_L * kv_col_row();
    }
    /// @brief rope buffer: [cos RoPE_DIM/2 | sin RoPE_DIM/2 | q_norm DH | k_norm DH]
    inline size_t get_rope_rms_elems() const { return RoPE_DIM + 2 * DH; }
    /// @brief lm_head buffer bytes: Q4_K, vocab padded to 1024 rows
    inline size_t get_lm_head_w_size() const {
        return (size_t)vocab_size_padded / 32 * (D / 256) * Q4K_BLOCK_BYTES;
    }

    inline void build(LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        num_heads = config.get("num_attention_heads");
        ckpt_kv_heads = config.get("num_key_value_heads", num_heads);
        num_kv_heads = KERNEL_KV_HEADS;
        DH = config.get("head_dim", D / num_heads);
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        RoPE_DIM = DH;                                   // full-head rotation (NEOX)
        ffn_width = config.get("intermediate_size");
        sliding_window = config.get("sliding_window");
        vocab_size = config.get("vocab_size");
        vocab_size_padded = (vocab_size + 1024 - 1) / 1024 * 1024;
        rms_norm_eps = config.get<f32>("rms_norm_eps", 1e-5f);
        post_norm_eps = config.get<f32>("post_norm_eps", 1e-8f);
        qk_scale_factor = config.get<f32>("qk_scale_factor", 1.0f);
        output_multiplier = config.get<f32>("output_multiplier", 1.0f);
        logit_softcap = config.get<f32>("final_logit_softcapping", 0.0f);

        const auto& types = config.sub("layer_types");
        const auto& thetas = config.sub("layer_rope_theta");
        if (types.size() != num_hidden_layers || thetas.size() != num_hidden_layers) {
            throw std::runtime_error("muse_glimmer_npu: layer_types / layer_rope_theta must name every layer");
        }
        layer_sliding.assign(num_hidden_layers, 0);
        layer_rope.assign(num_hidden_layers, 0);
        rope_theta = 0.0f;
        for (uint32_t l = 0; l < num_hidden_layers; l++) {
            const std::string t = types[l].get<std::string>();
            if (t == "sliding_attention") layer_sliding[l] = 1;
            else if (t != "full_attention") throw std::runtime_error("muse_glimmer_npu: unknown layer type " + t);
            const f32 theta = thetas[l].get<f32>();
            if (theta == 0.0f) continue;
            if (rope_theta != 0.0f && theta != rope_theta) {
                throw std::runtime_error("muse_glimmer_npu: one RoPE theta for every RoPE layer expected");
            }
            rope_theta = theta;
            layer_rope[l] = 1;
        }
        inv_freq.resize(RoPE_DIM / 2);
        for (uint32_t i = 0; i < RoPE_DIM / 2; i++) {
            // fp32, as transformers builds it: theta^(-2i / dim)
            inv_freq[i] = (f32)(1.0 / std::pow((double)rope_theta, (2.0 * i) / RoPE_DIM));
        }

        DEBUG_BLOCK(1,
        std::cout << "============= muse_glimmer_desc =============" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers" << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)"   << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)"     << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "heads / kv (ckpt)" << " = " << num_heads << " / " << num_kv_heads
                  << " (" << ckpt_kv_heads << ")" << std::endl;
        std::cout << std::left << std::setw(28) << "ffn_width"         << " = " << ffn_width << std::endl;
        std::cout << std::left << std::setw(28) << "sliding_window"    << " = " << sliding_window << std::endl;
        std::cout << std::left << std::setw(28) << "eps / post eps"    << " = " << rms_norm_eps << " / " << post_norm_eps << std::endl;
        std::cout << std::left << std::setw(28) << "rope_theta"        << " = " << rope_theta << std::endl;
        std::cout << std::left << std::setw(28) << "vocab (padded)"    << " = " << vocab_size << " (" << vocab_size_padded << ")" << std::endl;
        std::cout << "==============================================" << std::endl;
        )

        _check_against_kernels();
        _build_layer(layer);
    }

    /// @brief one layer's weights
    /// @param proj Q4_K projections in proj engine order (layer.proj_all())
    /// @param rms the four norms, bf16
    /// @param rope_rms out: q/k norms behind the cos/sin table (which the caller
    ///        fills; cos 1, sin 0 here, the NoPE table)
    void load_layer(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, buffer<bf16>& rope_rms);

    /// @brief lm_head.weight (Q4_K), rows padded to vocab_size_padded
    /// @param npu_layout false: the proj order (row blocks in pairs) the host
    ///        dequant_mm reads; true: lm_head.xclbin's order (lm_head_npu_layout)
    void load_lm_head(Q4NX& q4nx, buffer<u8>& dst, bool npu_layout = false);

    /// @brief model.norm.weight as bf16 (D values)
    void load_final_norm(Q4NX& q4nx, bf16* dst);

private:
    inline void _check_against_kernels() {
        struct { const char* name; uint32_t got, want; } checks[] = {
            {"hidden_size", D, KERNEL_D},
            {"head_dim", DH, KERNEL_DH},
            {"num_attention_heads", num_heads, KERNEL_HEADS},
            {"intermediate_size", ffn_width, KERNEL_FFN},
            {"vocab_size (padded)", vocab_size_padded, KERNEL_VOCAB},
        };
        for (auto& c : checks) {
            if (c.got != c.want) {
                throw std::runtime_error(std::string("muse_glimmer_npu: config ") + c.name + " = " + std::to_string(c.got) +
                                         ", but the xclbins are built for " + std::to_string(c.want));
            }
        }
        if (num_kv_heads % ckpt_kv_heads != 0 || (DH * ckpt_kv_heads) % (2 * QXNX_ROW_BLOCK_SIZE) != 0) {
            throw std::runtime_error("muse_glimmer_npu: KV heads must duplicate in whole row-block pairs");
        }
        if (ffn_width % UP_GATE_SLAB != 0) {
            throw std::runtime_error("muse_glimmer_npu: intermediate_size must be whole up/gate slabs");
        }
    }

    inline void _build_layer(muse_glimmer_layer_def& L) {
        // k / v at the kernels' head count: the loader writes each checkpoint head twice
        L.attn_k = weight_desc_t(flm_q4k, {D, DK}, "model.layer.%d.self_attn.k_proj.weight");
        L.attn_v = weight_desc_t(flm_q4k, {D, DV}, "model.layer.%d.self_attn.v_proj.weight");
        L.attn_q = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.q_proj.weight");
        L.attn_gate = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.gate_proj.weight");
        L.attn_output = weight_desc_t(flm_q4k, {DQ, D}, "model.layer.%d.self_attn.o_proj.weight");
        L.ffn_up = weight_desc_t(flm_q4k, {D, ffn_width}, "model.layer.%d.mlp.up_proj.weight");
        L.ffn_gate = weight_desc_t(flm_q4k, {D, ffn_width}, "model.layer.%d.mlp.gate_proj.weight");
        L.ffn_down = weight_desc_t(flm_q4k, {ffn_width, D}, "model.layer.%d.mlp.down_proj.weight");
        // fp32 in model.q4nx, bf16 in the rms buffer (the loader converts)
        L.input_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.input_layernorm.weight");
        L.post_attention_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.post_attention_layernorm.weight");
        L.pre_feedforward_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.pre_feedforward_layernorm.weight");
        L.post_feedforward_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.post_feedforward_layernorm.weight");
        L.attn_q_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.q_norm.weight");
        L.attn_k_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.k_norm.weight");

        weight_container proj_c, rms_c;
        for (weight_desc_t* w : L.proj_all()) proj_c.add_weight(*w);
        for (weight_desc_t* w : L.rms_all()) rms_c.add_weight(*w);
        L.attn_q_norm.indp();   // live in the rope buffer, placed by hand
        L.attn_k_norm.indp();
        L.proj_bytes = proj_c.get_size();
        L.rms_bytes = rms_c.get_size();
        // shim DMA offsets are 32-bit, and one buffer per layer keeps them small
        if (L.proj_bytes >= 1024ull * 1024 * 1024) {
            throw std::runtime_error("muse_glimmer_npu: one layer's weights do not fit 1 GB");
        }
    }
};

#endif
