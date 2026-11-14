/// \file qwen3_5vl_spec.hpp
/// \brief Qwen3.5-2B (config.json model_type qwen3_5_text, plus vision_config): every
///        model parameter, named as config.json names it, and what follows from them.
///        Nothing here depends on the NPU or the engine; the ops' packages are built
///        for these values (config/<op>.toml) and the engine static_asserts that they
///        agree. qwen3_5vl_npu.cpp's constructor checks the live config.json against them.
#pragma once

namespace qwen3_5vl_spec {

// -- the language model ------------------------------------------------------------
constexpr int hidden_size = 2048;
constexpr int num_hidden_layers = 24;
constexpr int vocab_size = 248320;
constexpr int intermediate_size = 6144; // SwiGLU MLP (gate | up -> down) of every layer
constexpr float rms_norm_eps = 1e-6f;
/// Layer l is full attention iff (l + 1) % full_attention_interval == 0, else linear (Gated DeltaNet).
constexpr int full_attention_interval = 4;
constexpr bool is_full(int layer) { return (layer + 1) % full_attention_interval == 0; }

// full attention: gated (q_proj rows [q heads | gate heads]), q / k RMSNorm (1 + w stored)
constexpr int num_attention_heads = 8, num_key_value_heads = 2, head_dim = 256;
constexpr float partial_rotary_factor = 0.25f;
constexpr int rope_dim = 64; // partial_rotary_factor * head_dim
static_assert(rope_dim == (int)(partial_rotary_factor * head_dim));
constexpr float rope_theta = 1e7f;
/// mrope_interleaved: frequency j uses position (t, h, w)[j % 3] (mrope_section [11, 11, 10] covers j < 32 so).
constexpr int mrope_section[3] = {11, 11, 10};

// linear attention (Gated DeltaNet)
constexpr int linear_num_key_heads = 16, linear_num_value_heads = 16;
constexpr int linear_key_head_dim = 128, linear_value_head_dim = 128;
constexpr int linear_conv_kernel_dim = 4;

// tokens
constexpr int image_token_id = 248056, vision_start_token_id = 248053, vision_end_token_id = 248054;

// -- the vision tower (vision_config) ----------------------------------------------
namespace vision {
constexpr int depth = 24;
constexpr int hidden_size = 1024;
constexpr int num_heads = 16;
constexpr int head_dim = hidden_size / num_heads; // 64
constexpr int intermediate_size = 4096;
constexpr int patch_size = 16, temporal_patch_size = 2, in_channels = 3;
constexpr int spatial_merge_size = 2;
constexpr int out_hidden_size = 2048;
constexpr int num_position_embeddings = 2304; // a 48 x 48 grid
constexpr int grid_side = 48;
constexpr float rope_theta = 10000.0f; // not in the file: transformers' default
constexpr float layer_norm_eps = 1e-6f;
constexpr int patch_dim = in_channels * temporal_patch_size * patch_size * patch_size; // 1536
constexpr int merge_rows = spatial_merge_size * spatial_merge_size;                  // patches a token
} // namespace vision

// -- what follows ------------------------------------------------------------------
constexpr int q_dim = num_attention_heads * head_dim;  // q, gate and o_proj's input
constexpr int kv_dim = num_key_value_heads * head_dim; // k, v
/// One row of the full layers' qkv projection: q | gate | k | v (the order the ops read).
constexpr int attn_q_at = 0, attn_gate_at = q_dim, attn_k_at = 2 * q_dim, attn_v_at = 2 * q_dim + kv_dim;
constexpr int attn_qkv_dim = 2 * q_dim + 2 * kv_dim; // 5120
/// The linear layers' projections: qkv [q | k | v] and z.
constexpr int lin_qk_dim = linear_num_key_heads * linear_key_head_dim;    // 2048
constexpr int lin_v_dim = linear_num_value_heads * linear_value_head_dim; // 2048
constexpr int lin_qkv_dim = 2 * lin_qk_dim + lin_v_dim;                   // 6144: conv1d channels
constexpr int lin_conv_state_rows = linear_conv_kernel_dim - 1;
/// The prefill alpha | beta gemm's output row: alpha [16] | beta [16] | zeros (gemm's Dout is a multiple of 64).
constexpr int lin_ab_row = 64;
constexpr int kLinearLayer = 0, kFullLayer = full_attention_interval - 1; // the first layer of each kind
static_assert(!is_full(kLinearLayer) && is_full(kFullLayer));
constexpr int full_layers = num_hidden_layers / full_attention_interval;  // 6
constexpr int linear_layers = num_hidden_layers - full_layers;            // 18

} // namespace qwen3_5vl_spec

// -- shortcuts for the ones used everywhere (the engine reads model dims only here) ---
constexpr int D = qwen3_5vl_spec::hidden_size;
constexpr int DQ = qwen3_5vl_spec::q_dim;
constexpr int DKV = qwen3_5vl_spec::kv_dim;
constexpr int HEAD_DIM = qwen3_5vl_spec::head_dim;
constexpr int KV_HEADS = qwen3_5vl_spec::num_key_value_heads;
constexpr int ATT_QKV = qwen3_5vl_spec::attn_qkv_dim;
constexpr int LIN_QKV = qwen3_5vl_spec::lin_qkv_dim;
constexpr int LIN_V = qwen3_5vl_spec::lin_v_dim;
constexpr int MLP_I = qwen3_5vl_spec::intermediate_size;
constexpr int VOCAB = qwen3_5vl_spec::vocab_size;
constexpr int LAYERS = qwen3_5vl_spec::num_hidden_layers;
