// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_image.hpp
/// \brief the Gemma-4-26B-A4B image encoder (Gemma4VisionModel + embed_vision) on
///        vision_mm.xclbin, vision_mm_high_precision.xclbin and vision_attn.xclbin
/// \note Adapted from gemma4e_npu/gemma4e_image.cpp: the matmuls and the attention run on the
///       NPU, the norms, RoPE, pooling and standardization on the host. Differences from gemma4e:
///       - a patch is 3 * ps * ps values, independent of the hidden size;
///       - the q / k / v head norms and the RoPE read rows at the padded hidden stride, in fp32;
///       - no clipped linears (the 26B has none): no host clamps, no output clamps;
///       - the pooled features are standardized ((x - std_bias) * std_scale, fp32);
///       - the position table is untiled on the host from the packed weight;
///       - one matmul command sequence per shape, shared by all layers.
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "typedef.hpp"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/safe_tensors.hpp"
#include "models/gemma4e/gemma4e_npu.hpp"  // gemma4e_image_payload_t: the frontend fills it

namespace gemma4_moe_vision {

/// \brief wall time of the parts of the last encode(), in ms
struct encode_times {
    double total = 0, prep = 0, patch = 0, layers = 0, pool_proj = 0;
    double npu_wait = 0;  // inside layers: time blocked on NPU runs
};

class Gemma4Moe_ImageEncoder {
public:
    /// \brief registers the three vision xclbins and creates the apps (no weights yet)
    /// \param config the package config; its vision_config holds the GEMMA4E_VISION_* keys
    Gemma4Moe_ImageEncoder(const LM_Config& config, npu_xclbin_manager* npu);
    ~Gemma4Moe_ImageEncoder();

    /// \brief load vision_weight.q4nx into BOs (synced once) and untile the position table
    void init_weights(SafeTensors& st);

    /// \brief encode every image of the payload
    /// \return sum(num_soft_tokens_per_image) rows of out_dim() bf16, image by image
    std::vector<bf16> encode(const gemma4e_image_payload_t& payload);

    int out_dim() const { return OUT_D; }
    const encode_times& last_times() const { return times_; }

private:
    void _alloc(int seq_pad);
    void _build_sequences(int seq_pad, const std::vector<int>& seq_len_per_image);
    void _layer(int layer, int seq_len, int seq_pad, const float* cos, const float* sin);

    LM_Config config;
    npu_xclbin_manager* npu;

    // dimensions (from config.json vision_config)
    int H, Hp, I, Ip, DH, NH, NL, PS, PATCH_DIM, PATCH_PAD, POOL, POS, OUT_D;
    float theta;
    bool standardize;
    float eps = 1e-6f;

    uint32_t tile_M, tile_K, tile_N;
    uint32_t MM_ROW_SIZE = 4, MM_COL_SIZE = 8;
    uint32_t seq_pad_mm;  // MM_ROW_SIZE * tile_M
    uint32_t rtp_address = 4096, rtp_sync_lock_id = 10;

    // vision attention kernel geometry (as gemma4e)
    uint32_t att_cols = 8, att_rows = 4, att_cu_mode = 2, att_LQ_per_CT = 32, att_LK_per_CT = 512;
    uint32_t att_LQ_internal = 32, att_LK_internal = 32;
    int att_L_pad = 512, att_S_pad = 512;

    npu_app_manager* fla = nullptr;
    npu_app_manager* proj = nullptr;
    npu_app_manager* proj_hp = nullptr;
    npu_app attn_app, patch_app, hh_app, gate_app, up_app, down_app, out_app;

    int seq_built_ = -1;
    std::vector<int> attn_built_;
    int out_built_ = -1;
    int alloc_pad_ = -1;
    int out_alloc_pad_ = -1;

    // weights
    buffer<bf16> patch_w, out_w;
    std::vector<buffer<bf16>> wq, wk, wv, wo, wgate, wup, wdown;
    std::vector<std::vector<bf16>> q_norm, k_norm, norm1, norm2, post_attn_norm, post_ffn_norm;
    std::vector<float> std_bias, std_scale;
    std::vector<bf16> pos_table;  // [2][POS][Hp], padding columns 0

    // work buffers, [seq_pad][Hp] unless noted
    buffer<bf16> patch_in;              // [seq_pad][PATCH_PAD]
    buffer<bf16> patch_out, xn, q, k, v, attn_o, o_out, down_out;
    buffer<bf16> gate_out, up_out;      // [seq_pad][Ip]
    buffer<bf16> out_in, out_out;       // [tok_pad][Hp], [tok_pad][OUT_D]
    std::vector<float> hidden;  // the residual stream, fp32
    /// host-only post-norm output. Never write the NPU output BOs (o_out, down_out) on the host without a
    /// sync_to_device: the dirty cache lines would be written back over the next layer's NPU output at its
    /// sync_from_device (x86 clflush writes back).
    std::vector<bf16> scratch;

    encode_times times_;
};

}  // namespace gemma4_moe_vision
