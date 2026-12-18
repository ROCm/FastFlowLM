// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_model_def.hpp
/// \brief weight-shape definition for RecursiveSI Flint 1.1 (40B-A2.5B)
/// \author FastFlowLM Team
/// \date 2026-12-16
/// \note 49 layers on two decode overlays:
///         * layers 0, 1 (mlp_only_layers): GQA attention + a 6144-wide SwiGLU MLP,
///           FLM_Xclbin/Flint/dense_decoding (dense_layer.xclbin)
///         * layers 2..48: the same attention + 256 experts of 512, top 6, sigmoid
///           router (no bias), plus a 1024-wide shared expert,
///           FLM_Xclbin/Flint/moe_decoding (moe_layer.xclbin)
///       Attention: 32 q / 4 kv heads of 128, q/k RMS norms before RoPE, a learned
///       sink per q head, and per layer either full attention without RoPE (NoPE,
///       layer_types "full_attention") or a 513-token sliding window with RoPE
///       (NEOX, theta 1e4). The kernels see NoPE as cos = 1, sin = 0, and a window
///       as a shorter L over the newest rows (flint_npu_sequence.cpp).
///       Routed experts run as half experts ("slots", 256 wide): 6 experts do not
///       split over 4 proj columns, 12 halves do. Slot 2e + h is rows h*256.. of
///       expert e's up and gate and column block h of its down; SwiGLU is
///       elementwise, so the two halves' down outputs sum to the expert's.
///       Every projection is Q4_K (4736-byte 32x256 blocks), the lm_head is Q8_0.
#ifndef __FLINT_MODEL_DEF_HPP__
#define __FLINT_MODEL_DEF_HPP__
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include "lm_config.hpp"
#include "weight_desc.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"

/// @brief a dense MLP layer (dense_layer.xclbin) or a routed MoE layer (moe_layer.xclbin)
enum class flint_layer_kind { dense, moe };

/// @brief one layer's buffers, either kind (the other kind's fields stay unused)
/// @note  proj buffer order = device order.
///          dense: k, v, q (one matrix to the proj engine, RoPE takes K/V first), o,
///                 up|gate (interleaved per round), down
///          moe:   routed up, gate, down (one region, re-cut into slots, see
///                 load_layer), k, v, q, o, shared up|gate, shared down
///        rms buffer: [input_layernorm | post_attention_layernorm (| router weight)].
///        q/k norms and sinks live in the rope buffer, placed by hand.
struct flint_layer_def {
    flint_layer_kind kind = flint_layer_kind::moe;
    weight_desc_t attn_k, attn_v, attn_q, attn_output;
    weight_desc_t ffn_up, ffn_gate, ffn_down;                         // dense
    weight_desc_t ffn_up_exps, ffn_gate_exps, ffn_down_exps;          // moe, routed
    weight_desc_t ffn_up_shexp, ffn_gate_shexp, ffn_down_shexp;       // moe, shared
    weight_desc_t input_layer_norm, post_attntion_norm, ffn_gate_inp;
    weight_desc_t attn_q_norm, attn_k_norm, attn_sinks;
    size_t proj_bytes = 0, rms_bytes = 0;

    bool is_dense() const { return kind == flint_layer_kind::dense; }
    std::vector<weight_desc_t*> proj_all() {
        if (is_dense()) return {&attn_k, &attn_v, &attn_q, &attn_output, &ffn_up, &ffn_gate, &ffn_down};
        return {&ffn_up_exps, &ffn_gate_exps, &ffn_down_exps,
                &attn_k, &attn_v, &attn_q, &attn_output,
                &ffn_up_shexp, &ffn_gate_shexp, &ffn_down_shexp};
    }
    std::vector<weight_desc_t*> rms_all() {
        if (is_dense()) return {&input_layer_norm, &post_attntion_norm};
        return {&input_layer_norm, &post_attntion_norm, &ffn_gate_inp};
    }
    std::vector<weight_desc_t*> all() {
        std::vector<weight_desc_t*> v = proj_all();
        for (weight_desc_t* w : rms_all()) v.push_back(w);
        v.push_back(&attn_q_norm);
        v.push_back(&attn_k_norm);
        v.push_back(&attn_sinks);
        return v;
    }
};

struct flint_desc {
    // ---- values baked into the xclbins (FLM_Xclbin/Flint/*/models/*.h) ----
    // build() refuses a config.json that disagrees: the kernels would not notice.
    static constexpr uint32_t KERNEL_D = 2048;
    static constexpr uint32_t KERNEL_DH = 128;
    static constexpr uint32_t KERNEL_HEADS = 32;
    static constexpr uint32_t KERNEL_KV_HEADS = 4;
    static constexpr uint32_t KERNEL_DENSE_WIDTH = 6144;  // dense_decoding INTERMEDIATE_SIZE
    static constexpr uint32_t KERNEL_EXPERT_WIDTH = 512;
    static constexpr uint32_t KERNEL_SLOT_WIDTH = 256;    // moe_decoding INTERMEDIATE_SIZE: half an expert
    static constexpr uint32_t KERNEL_SHARED_WIDTH = 1024;
    static constexpr uint32_t KERNEL_EXPERTS = 256;
    static constexpr uint32_t KERNEL_TOP_K = 6;
    static constexpr uint32_t KERNEL_MAX_LAYERS = 49;     // the router's per-layer address table
    static constexpr uint32_t KERNEL_VOCAB = 150528;      // lm_head.xclbin
    static constexpr float KERNEL_ROUTER_SCALING = 1.0f;  // ROUTER_SCALING
    // the 4 attention CUs' sink lanes in the rope buffer (SINK_LANES): 8 sinks + 8 pad
    static constexpr uint32_t SINK_LANES = 16;

    // up/gate rows per proj round (one round = 16 cores x 32 rows = 512 values):
    // dense MLP and shared expert [up 256 | gate 256], routed slots [up 64 | gate 64]
    // per column
    static constexpr int DENSE_ROWS_PER_ROUND = 256;
    static constexpr int SHARED_ROWS_PER_ROUND = 256;
    static constexpr int EXPERT_ROWS_PER_ROUND = 64;
    // router weight blocks: 32 experts x 256 inputs (router_weight_row/col_block)
    static constexpr int ROUTER_ROW_BLOCK = 32;
    static constexpr int ROUTER_COL_BLOCK = 256;
    // the router memtile holds this many experts' weights; the rest go straight
    // to the router helper
    static constexpr uint32_t ROUTER_MT_EXPERTS = 128;
    // attention: 2 array columns, each holding 2 of the 4 KV heads
    static constexpr int ATTN_COLS = 2;
    // the attention reads K/V in 16-token chunks, so MAX_L must be whole chunks
    static constexpr int KV_CHUNK = 16;
    // largest KV cache the engine allocates (max_position_embeddings)
    static constexpr uint32_t MAX_CONTEXT = 262144;

    static constexpr size_t Q4K_BLOCK_BYTES = 4736;       // one 32 x 256 Q4_K block
    static constexpr size_t Q80_BLOCK_BYTES = 8704;       // one 32 x 256 Q8_0 block

    uint32_t num_hidden_layers;
    uint32_t D, DH, DQ, DK, DV, RoPE_DIM;
    uint32_t num_heads, num_kv_heads;
    uint32_t dense_width;          // intermediate_size (mlp_only_layers)
    uint32_t expert_width;         // moe_intermediate_size
    uint32_t slot_width;           // expert_width / 2
    uint32_t shared_width;         // shared_expert_intermediate_size
    uint32_t num_experts, top_k;
    uint32_t num_slots;            // 2 x num_experts
    uint32_t sliding_window;       // a key is kept iff q - k < sliding_window
    uint32_t vocab_size, vocab_size_padded;
    f32 rms_norm_eps;
    f32 rope_theta;
    f32 router_scaling;            // routed_scaling_factor: weights = score / sum * this
    std::vector<f32> inv_freq;     // RoPE_DIM / 2, fp32 like transformers
    std::vector<uint8_t> layer_dense;    // mlp_only_layers
    std::vector<uint8_t> layer_sliding;  // layer_types == "sliding_attention"
    std::vector<uint8_t> layer_rope;     // not in no_rope_layer_indices

    flint_layer_def dense;
    flint_layer_def moe;
    // bytes of one routed slot (half an expert: up|gate rows and down columns),
    // the router's expert stride
    size_t slot_bytes;

    inline flint_layer_kind layer_kind(int idx) const {
        return layer_dense[idx] ? flint_layer_kind::dense : flint_layer_kind::moe;
    }
    inline flint_layer_def& layer_def(int idx) { return layer_dense[idx] ? dense : moe; }
    inline const flint_layer_def& layer_def(int idx) const { return layer_dense[idx] ? dense : moe; }
    inline bool is_sliding(int idx) const { return layer_sliding[idx] != 0; }
    inline bool has_rope(int idx) const { return layer_rope[idx] != 0; }
    /// @brief keys a query at position `pos` attends to start here (inclusive)
    inline uint32_t window_begin(int idx, uint32_t pos) const {
        return is_sliding(idx) && pos + 1 > sliding_window ? pos + 1 - sliding_window : 0;
    }

    /// @brief one layer's KV cache in elements: [K col 0][K col 1][V col 0][V col 1],
    ///        each MAX_L x (2 KV heads x DH). Full length for every layer: a
    ///        sliding layer still writes row pos, and the decode reads its window
    ///        out of the same rows.
    inline size_t get_kv_cache_elems(uint32_t MAX_L) const { return (size_t)MAX_L * (DK + DV); }
    /// @brief zero rows after the last block (V col 1): the prefill attention reads
    ///        whole 128-row blocks up to ~380 rows past MAX_L for a chunk that ends
    ///        near it (the other blocks' overrun lands in the next block: finite,
    ///        and masked)
    static constexpr uint32_t KV_TAIL_ROWS = 512;
    /// @brief elements to allocate per layer: the cache plus its zero tail
    inline size_t get_kv_cache_alloc_elems(uint32_t MAX_L) const {
        return get_kv_cache_elems(MAX_L) + (size_t)KV_TAIL_ROWS * kv_col_row();
    }
    /// @brief elements per token of one column's K (or V) block
    inline size_t kv_col_row() const { return (size_t)(num_kv_heads / ATTN_COLS) * DH; }
    /// @brief element offset of a column's K (kv = 0) or V (kv = 1) block
    ///        (kv_cache_view::row in flint_prefill_ops.hpp has the same rule)
    inline size_t kv_block_offset(int col, int kv, uint32_t MAX_L) const {
        return (size_t)(2 * kv + col) * MAX_L * kv_col_row();
    }
    /// @brief rope buffer: [cos RoPE_DIM/2 | sin RoPE_DIM/2 | q_norm DH | k_norm DH |
    ///        num_kv_heads x SINK_LANES sinks]
    inline size_t get_rope_rms_elems() const { return RoPE_DIM + 2 * DH + num_kv_heads * SINK_LANES; }
    inline size_t rope_sinks_offset() const { return RoPE_DIM + 2 * DH; }
    /// @brief lm_head buffer bytes: Q8_0, vocab padded to 1024 rows
    inline size_t get_lm_head_w_size() const {
        return (size_t)vocab_size_padded / 32 * (D / 256) * Q80_BLOCK_BYTES;
    }

    inline void build(LM_Config& config) {
        num_hidden_layers = config.get("num_hidden_layers");
        D = config.get("hidden_size");
        num_heads = config.get("num_attention_heads");
        num_kv_heads = config.get("num_key_value_heads", num_heads);
        DH = config.get("head_dim", D / num_heads);
        DQ = DH * num_heads;
        DK = DH * num_kv_heads;
        DV = DH * num_kv_heads;
        RoPE_DIM = DH;                                   // full-head rotation (NEOX)
        dense_width = config.get("intermediate_size");
        expert_width = config.get("moe_intermediate_size");
        slot_width = expert_width / 2;
        shared_width = config.get("shared_expert_intermediate_size");
        num_experts = config.get("num_experts");
        num_slots = 2 * num_experts;
        top_k = config.get("num_experts_per_tok");
        sliding_window = config.get("sliding_window");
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

        layer_dense.assign(num_hidden_layers, 0);
        layer_sliding.assign(num_hidden_layers, 0);
        layer_rope.assign(num_hidden_layers, 1);
        for (const auto& v : config.sub("mlp_only_layers")) _layer_flag(layer_dense, v.get<int>(), "mlp_only_layers");
        for (const auto& v : config.sub("no_rope_layer_indices")) {
            const int l = v.get<int>();
            if (l < 0 || l >= (int)num_hidden_layers) throw std::runtime_error("flint_npu: no_rope_layer_indices out of range");
            layer_rope[l] = 0;
        }
        const auto& types = config.sub("layer_types");
        if (types.size() != num_hidden_layers) {
            throw std::runtime_error("flint_npu: layer_types must name every layer");
        }
        for (uint32_t l = 0; l < num_hidden_layers; l++) {
            const std::string t = types[l].get<std::string>();
            if (t == "sliding_attention") layer_sliding[l] = 1;
            else if (t != "full_attention") throw std::runtime_error("flint_npu: unknown layer type " + t);
        }

        DEBUG_BLOCK(1,
        std::cout << "================ flint_desc ================" << std::endl;
        std::cout << std::left << std::setw(28) << "num_hidden_layers" << " = " << num_hidden_layers << std::endl;
        std::cout << std::left << std::setw(28) << "D (hidden_size)"   << " = " << D << std::endl;
        std::cout << std::left << std::setw(28) << "DH (head_dim)"     << " = " << DH << std::endl;
        std::cout << std::left << std::setw(28) << "DQ / DK / DV"      << " = " << DQ << " / " << DK << " / " << DV << std::endl;
        std::cout << std::left << std::setw(28) << "heads / kv"        << " = " << num_heads << " / " << num_kv_heads << std::endl;
        std::cout << std::left << std::setw(28) << "dense_width"       << " = " << dense_width << std::endl;
        std::cout << std::left << std::setw(28) << "expert / shared"   << " = " << expert_width << " / " << shared_width << std::endl;
        std::cout << std::left << std::setw(28) << "experts / top_k"   << " = " << num_experts << " / " << top_k << std::endl;
        std::cout << std::left << std::setw(28) << "sliding_window"    << " = " << sliding_window << std::endl;
        std::cout << std::left << std::setw(28) << "rms_norm_eps"      << " = " << rms_norm_eps << std::endl;
        std::cout << std::left << std::setw(28) << "rope_theta"        << " = " << rope_theta << std::endl;
        std::cout << std::left << std::setw(28) << "router_scaling"    << " = " << router_scaling << std::endl;
        std::cout << std::left << std::setw(28) << "vocab (padded)"    << " = " << vocab_size << " (" << vocab_size_padded << ")" << std::endl;
        std::cout << "==============================================" << std::endl;
        )

        _check_against_kernels();
        _build_layer(dense, flint_layer_kind::dense);
        _build_layer(moe, flint_layer_kind::moe);
        slot_bytes = moe.ffn_up_exps.get_size() * 3 / num_slots;
    }

    /// @brief one layer's weights
    /// @param proj Q4_K projections in proj engine order (layer_def(idx).proj_all());
    ///        a MoE layer's are relaid for the int8-mmul kernel, a dense layer's are not
    ///        (see make_prefill_proj)
    /// @param rms [input_layernorm | post_attention_layernorm (| router weight in read order)]
    /// @param rope_rms out: q/k norms and sinks behind the cos/sin table (which the
    ///        caller fills; cos 1, sin 0 here, the NoPE table)
    /// @param sinks out: the fp32 sinks, one per q head, for the host attention
    void load_layer(int layer_idx, Q4NX& q4nx, buffer<u8>& proj, buffer<bf16>& rms, buffer<bf16>& rope_rms,
                    std::vector<float>& sinks);

    /// @brief a dense layer's projections relaid for the PREFILL overlay's dequant_mm
    /// @param dst dense.proj_bytes, filled from `proj`; sync_to_device() is the caller's
    /// @note The prefill overlay's Q4_K reader takes the int8-mmul block order, because
    ///       the 47 MoE layers are stored that way and it reads them in place. The
    ///       dense decode kernel needs the plain order, so its two layers (~33 MB
    ///       each) get a relaid copy rather than the overlay carrying a second decoder.
    void make_prefill_proj(buffer<u8>& dst, const buffer<u8>& proj);

    /// @brief lm_head.weight (Q8_0) in lm_head.xclbin's read order
    void load_lm_head(Q4NX& q4nx, buffer<u8>& dst);

private:
    inline void _layer_flag(std::vector<uint8_t>& flags, int l, const char* key) {
        if (l < 0 || l >= (int)num_hidden_layers) {
            throw std::runtime_error(std::string("flint_npu: ") + key + " out of range");
        }
        flags[l] = 1;
    }

    inline void _check_against_kernels() {
        struct { const char* name; uint32_t got, want; } checks[] = {
            {"hidden_size", D, KERNEL_D},
            {"head_dim", DH, KERNEL_DH},
            {"num_attention_heads", num_heads, KERNEL_HEADS},
            {"num_key_value_heads", num_kv_heads, KERNEL_KV_HEADS},
            {"intermediate_size", dense_width, KERNEL_DENSE_WIDTH},
            {"moe_intermediate_size", expert_width, KERNEL_EXPERT_WIDTH},
            {"shared_expert_intermediate_size", shared_width, KERNEL_SHARED_WIDTH},
            {"num_experts", num_experts, KERNEL_EXPERTS},
            {"num_experts_per_tok", top_k, KERNEL_TOP_K},
            {"vocab_size (padded)", vocab_size_padded, KERNEL_VOCAB},
        };
        for (auto& c : checks) {
            if (c.got != c.want) {
                throw std::runtime_error(std::string("flint_npu: config ") + c.name + " = " + std::to_string(c.got) +
                                         ", but the xclbins are built for " + std::to_string(c.want));
            }
        }
        if (num_hidden_layers > KERNEL_MAX_LAYERS) {
            throw std::runtime_error("flint_npu: the MoE router keeps addresses for " +
                                     std::to_string(KERNEL_MAX_LAYERS) + " layers only");
        }
        if (std::fabs(router_scaling - KERNEL_ROUTER_SCALING) > 1e-6f) {
            throw std::runtime_error("flint_npu: routed_scaling_factor " + std::to_string(router_scaling) +
                                     " differs from the router kernel's");
        }
        if (num_heads / num_kv_heads > SINK_LANES) {
            throw std::runtime_error("flint_npu: a KV group's sinks must fit its sink lanes");
        }
        // the dense overlay has one sequence for its layers: full attention, any RoPE
        for (uint32_t l = 0; l < num_hidden_layers; l++) {
            if (layer_dense[l] && layer_sliding[l]) {
                throw std::runtime_error("flint_npu: a dense layer with a sliding window is not supported");
            }
        }
    }

    inline void _build_layer(flint_layer_def& L, flint_layer_kind kind) {
        L.kind = kind;
        L.attn_k = weight_desc_t(flm_q4k, {D, DK}, "model.layer.%d.self_attn.k_proj.weight");
        L.attn_v = weight_desc_t(flm_q4k, {D, DV}, "model.layer.%d.self_attn.v_proj.weight");
        L.attn_q = weight_desc_t(flm_q4k, {D, DQ}, "model.layer.%d.self_attn.q_proj.weight");
        L.attn_output = weight_desc_t(flm_q4k, {DQ, D}, "model.layer.%d.self_attn.o_proj.weight");
        if (kind == flint_layer_kind::dense) {
            L.ffn_up = weight_desc_t(flm_q4k, {D, dense_width}, "model.layer.%d.mlp.up_proj.weight");
            L.ffn_gate = weight_desc_t(flm_q4k, {D, dense_width}, "model.layer.%d.mlp.gate_proj.weight");
            L.ffn_down = weight_desc_t(flm_q4k, {dense_width, D}, "model.layer.%d.mlp.down_proj.weight");
        }
        else {
            L.ffn_up_exps = weight_desc_t(flm_q4k, {D, expert_width, num_experts}, "model.layer.%d.mlp.up_exps_proj.weight");
            L.ffn_gate_exps = weight_desc_t(flm_q4k, {D, expert_width, num_experts}, "model.layer.%d.mlp.gate_exps_proj.weight");
            L.ffn_down_exps = weight_desc_t(flm_q4k, {expert_width, D, num_experts}, "model.layer.%d.mlp.down_exps_proj.weight");
            L.ffn_up_shexp = weight_desc_t(flm_q4k, {D, shared_width}, "model.layer.%d.mlp.share_up_exps_proj.weight");
            L.ffn_gate_shexp = weight_desc_t(flm_q4k, {D, shared_width}, "model.layer.%d.mlp.share_gate_exps_proj.weight");
            L.ffn_down_shexp = weight_desc_t(flm_q4k, {shared_width, D}, "model.layer.%d.mlp.share_down_exps_proj.weight");
            L.ffn_gate_inp = weight_desc_t(flm_bf16, {D, num_experts}, "model.layer.%d.moe_router.weight");
        }
        L.input_layer_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.input_layernorm.weight");
        L.post_attntion_norm = weight_desc_t(flm_bf16, {D}, "model.layer.%d.post_attention_layernorm.weight");
        L.attn_q_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.q_norm.weight");
        L.attn_k_norm = weight_desc_t(flm_bf16, {DH}, "model.layer.%d.self_attn.k_norm.weight");
        L.attn_sinks = weight_desc_t(flm_f32, {num_heads}, "model.layer.%d.self_attn.sinks");

        weight_container proj_c, rms_c;
        for (weight_desc_t* w : L.proj_all()) proj_c.add_weight(*w);
        for (weight_desc_t* w : L.rms_all()) rms_c.add_weight(*w);
        L.attn_q_norm.indp();   // live in the rope buffer, placed by hand
        L.attn_k_norm.indp();
        L.attn_sinks.indp();
        L.proj_bytes = proj_c.get_size();
        L.rms_bytes = rms_c.get_size();
        // shim DMA offsets are 32-bit, and one buffer per layer keeps them small
        if (L.proj_bytes >= 1024ull * 1024 * 1024) {
            throw std::runtime_error("flint_npu: one layer's weights do not fit 1 GB");
        }
    }
};

#endif
