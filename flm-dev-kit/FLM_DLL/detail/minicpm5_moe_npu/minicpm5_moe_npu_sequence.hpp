// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_npu_sequence.hpp
/// \brief instruction sequences for the MiniCPM5-15B-A2.5B decode overlays
/// \author FastFlowLM Team
/// \date 2026-12-03
/// \note Two bitstreams:
///         moe_layer.xclbin    gen_layer_seq         (every layer; one sequence per
///                                                    layer kind, since the two kinds'
///                                                    buffers differ in size)
///                             gen_router_rtp_seq    (one per layer, built once)
///         lm_head.xclbin      gen_lm_head_seq
///       The layer sequences depend on the context length and are rebuilt once per
///       token; the router one only carries the layer's number and expert bias,
///       which never change, so it runs as its own small run in front of every
///       layer (the router reads both long after the layer run has started).
///       Ported from FLM_Xclbin/MiniCPM5/moe_decoding/host/decoding_layer.cpp
///       and lm_head_npu_bin/host/host.cpp.
#pragma once
#include <string>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "minicpm5_moe_model_def.hpp"

class minicpm5_moe_npu_sequence {
public:
    // kernel argument order of the layer overlay: (x, proj, rms, rope_rms, kv_cache)
    static constexpr int xy_arg_idx = 0;
    static constexpr int w_proj_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;
    // lm_head overlay: (y, w, x)
    static constexpr int lm_y_arg_idx = 0;
    static constexpr int lm_w_arg_idx = 1;
    static constexpr int lm_x_arg_idx = 2;

    minicpm5_moe_npu_sequence(minicpm5_moe_desc& desc, uint32_t MAX_L);

    /// \brief the KV block offsets depend on MAX_L; call before regenerating
    void set_max_length(uint32_t MAX_L) { this->MAX_L = MAX_L; }

    /// \param L tokens in the cache after this call (the new token is row L - 1)
    /// \param W the layer kind's buffer layout (desc.dense or desc.moe)
    void gen_layer_seq(npu_sequence* seq, int L, const minicpm5_moe_layer_def& W,
                       int layer_idx = -1, const std::vector<float>* bias = nullptr);
    /// \brief the router's layer number and fp32 expert bias, for one layer
    void gen_router_rtp_seq(npu_sequence* seq, int layer_idx, const std::vector<float>& bias);
    void gen_lm_head_seq(npu_sequence* seq);

private:
    minicpm5_moe_desc& desc;
    uint32_t MAX_L;

    // ---- floorplan ----
    static constexpr npu_tiles xyr_tile = IT2;                       // x / y / rms / rope
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};  // proj weight shims
    static constexpr int attn_cus = 4;                               // CU i holds kernel KV head i
    static constexpr int attn_cols = minicpm5_moe_desc::ATTN_COLS;
    static constexpr int attn_qk_rc[attn_cus][2] = {{2, 3}, {4, 3}, {2, 4}, {4, 4}};
    static constexpr int attn_kv_rc[attn_cus][2] = {{3, 3}, {5, 3}, {3, 4}, {5, 4}};
    static constexpr npu_tiles attn_shims[attn_cols] = {IT3, IT4};
    // proj cores wait on lock 6 for their RTP every call
    static constexpr int proj_rc[16][2] = {{2, 0}, {3, 0}, {4, 0}, {5, 0},
                                           {2, 1}, {3, 1}, {4, 1}, {5, 1},
                                           {2, 6}, {3, 6}, {4, 6}, {5, 6},
                                           {2, 7}, {3, 7}, {4, 7}, {5, 7}};
    static constexpr int router_rc[2] = {4, 5};                      // router CT
    static constexpr size_t CT_lock_address_base = 0x000001F000;
    static constexpr int proj_rtp_lock_id = 6;
    static constexpr int router_bd_ready_lock_id = 10;               // expert BDs written
    static constexpr uint32_t proj_rtp_address = 17408;              // proj cores' RTP word

    // ---- RTP addresses of moe_layer.xclbin ----
    // The xclbin build writes these to its xclbins/rtp_addresses.txt; they are
    // copied here as constants, the way every other engine keeps them. Every core
    // of a kind holds its RTP at the same offset inside its own data memory, so
    // one value covers all of them -- the file lists it once per core, all identical.
    //
    // RE-CHECK THESE AFTER REBUILDING MiniCPM5/moe_decoding. If a rebuild moves an
    // RTP, the host writes to a stale address and the result is wrong output or a
    // hang, not an error. Diff the new rtp_addresses.txt against the values below.
    static constexpr uint32_t l_attn_qk_address = 5120;              // RTP_L_attn_qk_core_*
    static constexpr uint32_t l_attn_kv_address = 34816;             // RTP_L_attn_kv_core_*
    static constexpr uint32_t router_bias_address = 53248;           // RTP_router_expert_bias
    static constexpr uint32_t router_layer_address = 53888;          // RTP_router_layer

    void _send_hidden_states(npu_sequence* seq);
    void _send_rope_weights(npu_sequence* seq);
    void _send_router_weights(npu_sequence* seq, const minicpm5_moe_layer_def& W);
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset, bool wait_last_round = true);
    void _wait_proj_weights(npu_sequence* seq);
    void _setup_expert_q4k(npu_sequence* seq, int col, int bd_id, size_t const_w_byte_offset);
};
