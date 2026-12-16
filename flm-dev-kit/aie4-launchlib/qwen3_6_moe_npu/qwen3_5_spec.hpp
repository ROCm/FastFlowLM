// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
/// \file qwen3_5_spec.hpp
/// \brief Qwen3.6-35B-A3B (config.json model_type qwen3_5_moe): every model
///        parameter, named as config.json names it, and what follows from them.
///        Nothing here depends on the NPU or the engine; the kernels' images
///        were built for these values.
/// \note check_config holds the engine to config.json.
#pragma once

namespace qwen3_5_spec {

// -- the language model ------------------------------------------------------------
constexpr int hidden_size = 2048;
constexpr int num_hidden_layers = 40;
constexpr int vocab_size = 248320;
constexpr int full_attention_interval = 4;   // layer i is full attention when i % 4 == 3
constexpr float rms_norm_eps = 1e-6f;

// full attention (gated: q_proj's rows are [16 q heads | 16 gate heads])
constexpr int num_attention_heads = 16, num_key_value_heads = 2, head_dim = 256;
constexpr int rope_dim = 64;                 // partial_rotary_factor 0.25 of head_dim
constexpr float rope_theta = 1e7f;

// linear attention (gated DeltaNet)
constexpr int linear_num_key_heads = 16, linear_num_value_heads = 32;
constexpr int linear_key_head_dim = 128, linear_value_head_dim = 128;
constexpr int linear_conv_kernel_dim = 4;

// MoE
constexpr int num_experts = 256, num_experts_per_tok = 8, moe_intermediate_size = 512;

constexpr int image_token_id = 248056;

// -- what follows ------------------------------------------------------------------
constexpr int q_dim = num_attention_heads * head_dim;        // 4096: q, gate and o_proj's input
constexpr int kv_dim = num_key_value_heads * head_dim;       // 512: k, v
constexpr int q_per_kv = num_attention_heads / num_key_value_heads;
/// One row of the attention projection: q_proj (q | gate), k_proj, v_proj.
constexpr int attn_q_at = 0, attn_gate_at = q_dim, attn_k_at = 2 * q_dim, attn_v_at = 2 * q_dim + kv_dim;
constexpr int attn_qkv_dim = 2 * q_dim + 2 * kv_dim;         // 9216

constexpr int linear_k_dim = linear_num_key_heads * linear_key_head_dim;      // 2048, q as wide
constexpr int linear_v_dim = linear_num_value_heads * linear_value_head_dim;  // 4096: v, z, out_proj's input
constexpr int linear_qkv_dim = 2 * linear_k_dim + linear_v_dim;               // 8192: q | k | v
constexpr int linear_conv_state = linear_conv_kernel_dim - 1;                 // rows carried

constexpr bool is_full_attention(int layer) { return layer % full_attention_interval == full_attention_interval - 1; }

// -- the vision tower (vision_config) ----------------------------------------------
namespace vision {
constexpr int hidden_size = 1152, num_heads = 16, head_dim = 72;
constexpr int intermediate_size = 4304;
constexpr int depth = 27;
constexpr int spatial_merge_size = 2;        // a merged token is 2 x 2 patches
constexpr int merged_dim = hidden_size * spatial_merge_size * spatial_merge_size;   // 4608
constexpr int patch_size = 16, temporal_patch_size = 2;
constexpr int num_position_embeddings = 2304;   // 48 x 48 learned positions
constexpr float layer_norm_eps = 1e-6f;
} // namespace vision

} // namespace qwen3_5_spec

// -- shortcuts for the ones used everywhere ------------------------------------------
constexpr int D = qwen3_5_spec::hidden_size;
constexpr int DQ = qwen3_5_spec::q_dim;
constexpr int DK = qwen3_5_spec::kv_dim, DV = qwen3_5_spec::kv_dim;
constexpr int HEAD_DIM = qwen3_5_spec::head_dim;
constexpr int ATT_KV_HEADS = qwen3_5_spec::num_key_value_heads;
constexpr int ATT_QKV = qwen3_5_spec::attn_qkv_dim;
constexpr int LIN_V_HEADS = qwen3_5_spec::linear_num_value_heads;
constexpr int LIN_DK = qwen3_5_spec::linear_key_head_dim, LIN_DV = qwen3_5_spec::linear_value_head_dim;
constexpr int LIN_QKV = qwen3_5_spec::linear_qkv_dim;
constexpr int LIN_O = qwen3_5_spec::linear_v_dim;
constexpr int VOCAB = qwen3_5_spec::vocab_size;
constexpr int EXPERTS = qwen3_5_spec::num_experts, TOPK = qwen3_5_spec::num_experts_per_tok;
constexpr int MOE_I = qwen3_5_spec::moe_intermediate_size;
constexpr bool is_attn_layer(int layer) { return qwen3_5_spec::is_full_attention(layer); }
