// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu_sequence.hpp
/// \brief XDNA2 NPU runtime DMA/RTP sequence generators for Qwen4-35B-A3B:
///        - lm_head.xclbin (dual-stream Q8_0 GEMV)
///        - mm.xclbin (512-token tiled Q4_K GEMM)
///        - dequant_mm.xclbin (256-token tiled Q4_K expert GEMM)
///        - attn.xclbin (FlashAttention prefill MHA)
///        - conv.xclbin (8192-channel depthwise causal conv1d + SiLU)
///        - GateDeltaNet_prefill.xclbin (chunked Gated DeltaNet recurrence)
#pragma once

#include <cstdint>
#include "lm_config.hpp"
#include "npu_utils/npu_instr_utils.hpp"
#include "qwen4_moe_model_def.hpp"

struct qwen4_moe_npu_sequence {
    // Decode layer.xclbin tile & argument indices (matching FLM_Xclbin/Qwen4/qwen4_moe_decoding)
    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles attn_tile = IT3;
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[2] = {CT03, CT23};
    static constexpr npu_tiles attn_kv_tiles[2] = {CT13, CT33};

    static constexpr int w_proj_arg_idx = 0;
    static constexpr int xy_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;

    // Decode layer.xclbin attention RTP addresses (verified in DESIGN_QWEN4.md)
    static constexpr uint32_t l_qk_address = 9216;
    static constexpr uint32_t l_kv_address = 36864;

    // Expert-MM / dense-MM RTP addresses (matching Qwen3.6-35B-A3B xclbins)
    static constexpr uint32_t CT_rtp_address_even_row = 54784;
    static constexpr uint32_t act_rtp_address_even_row = 54848;
    static constexpr uint32_t CT_rtp_address_odd_row = 61696;
    static constexpr uint32_t act_rtp_address_odd_row = 61760;

    // MHA engine RTP addresses (matching attn.xclbin)
    static constexpr uint32_t l_begin_mha_address = 61568;
    static constexpr uint32_t l_end_mha_address = 11904;
    static constexpr uint32_t window_size_address = 61600;

    static constexpr int L_CHUNK = 16;

    const qwen4_moe_desc* desc = nullptr;
    uint32_t MAX_L = 4096;
    size_t kv_cache_size = 0;
    size_t conv_w_size_bf16 = 0;
    size_t s_offset = 0;

    qwen4_moe_npu_sequence() = default;
    qwen4_moe_npu_sequence(const qwen4_moe_desc& model_desc, uint32_t max_l);
    ~qwen4_moe_npu_sequence();

    static inline size_t q8_0_size(size_t elems) { return elems + (elems / 32) * 2; }

    void set_max_length(uint32_t max_l);
    size_t get_V_offset() const { return kv_cache_size / 2; }

    /// Native Qwen4 decode layer.xclbin: write context length L into attention RTP tiles.
    void gen_set_context(npu_sequence* seq, uint32_t L);

    /// Native Qwen4 decode layer.xclbin Phase 1 (Gated DeltaNet linear layer, Option B host-passthrough).
    void gen_decode_linear_phase1(npu_sequence* seq);

    /// Native Qwen4 decode layer.xclbin Phase 1 (Full Attention layer, Option B host-passthrough).
    void gen_decode_attn_phase1(npu_sequence* seq, uint32_t L);

    /// Native Qwen4 decode layer.xclbin Phase 2 (Shared + top-8 routed MoE, shared by linear & attn layers).
    void gen_decode_moe_phase2(npu_sequence* seq);

    /// Generate dual-stream LM head sequence for `lm_head.xclbin` (flm_q80) or `lm_head_q4k.xclbin` (flm_q4k).
    void gen_lm_head_seq(npu_sequence* seq, int vocab_size_padded, int D, flm_dtype_t w_dtype = flm_q80);

    /// Generate 512-token tiled Q4_K GEMM sequence for `mm.xclbin` (dense projections & shared expert).
    void gen_dequant_mm_512(
        npu_sequence* seq,
        uint32_t L,
        uint32_t Din,
        uint32_t Dout,
        size_t weight_offset,
        size_t out_offset,
        int rtp_act,
        flm_dtype_t dtype
    );

    /// Generate 256-token tiled Q4_K GEMM sequence for `dequant_mm.xclbin` (batched routed experts).
    void gen_dequant_mm_256(
        npu_sequence* seq,
        uint32_t L,
        uint32_t Din,
        uint32_t Dout,
        size_t weight_offset,
        int rtp_act,
        flm_dtype_t dtype
    );

    /// Alias matching qwen3_6_moe_npu_sequence naming.
    inline void gen_dequant_mm(
        npu_sequence* seq,
        uint32_t L,
        uint32_t Din,
        uint32_t Dout,
        size_t weight_offset,
        int rtp_act,
        flm_dtype_t dtype
    ) {
        gen_dequant_mm_256(seq, L, Din, Dout, weight_offset, rtp_act, dtype);
    }

    /// Generate FlashAttention prefill sequence for `attn.xclbin`.
    void gen_attn_seq(npu_sequence* seq, uint32_t L_begin, uint32_t L);

    /// Generate 8192-channel depthwise causal conv1d + SiLU sequence for `conv.xclbin`.
    void gen_conv1d_seq(
        npu_sequence* seq,
        uint32_t L_padded,
        uint32_t D_conv,
        uint32_t L_out,
        uint32_t weight_offset
    );

    /// Generate chunked Gated DeltaNet prefill sequence for `GateDeltaNet_prefill.xclbin`.
    void gen_deltanet_prefill_seq(
        npu_sequence* seq,
        uint32_t L,
        uint32_t L_padded
    );

private:
    void _send_hidden_states(npu_sequence* seq);
    void _send_rms_weights(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq);
    void _receive_kv_cache(npu_sequence* seq, uint32_t L);
    void _move_kv_cache(npu_sequence* seq, size_t L);
    void _move_weights(npu_sequence* seq, uint32_t Dout, uint32_t Din, const weight_desc_t& weight, int arg_id = w_proj_arg_idx);
    void _send_linear_conv_weights(npu_sequence* seq);
    void _move_linear_kv_cache(npu_sequence* seq);
    void _receive_linear_kv_cache(npu_sequence* seq);
    void _move_s(npu_sequence* seq);
    void _move_alpha_beta_weights(npu_sequence* seq, uint32_t Dout, uint32_t Din, uint32_t w_offset);
    void _send_router_w(npu_sequence* seq, size_t num_experts, size_t D, size_t w_offset_bytes);
    void _setup_expert_up_gate_q4k(npu_sequence* seq, int col, int intermediate, int D, int bd_ch0, int bd_ch1, size_t w_offset_bytes);
    void _setup_expert_down_gate_q4k(npu_sequence* seq, int col, int intermediate, int D, int bd_ch0, int bd_ch1, size_t w_offset_bytes);
};
