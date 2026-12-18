// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_npu_sequence.hpp
/// \brief instruction sequences for the Flint 1.1 (40B-A2.5B) decode overlays
/// \author FastFlowLM Team
/// \date 2026-12-16
/// \note Three bitstreams:
///         dense_layer.xclbin  gen_dense_layer_seq   (layers 0, 1)
///         moe_layer.xclbin    gen_moe_layer_seq     (layers 2..48; one sequence for
///                                                    the full-attention layers, one
///                                                    for the sliding-window ones)
///                             gen_router_rtp_seq    (one per MoE layer, built once)
///         lm_head.xclbin      gen_lm_head_seq
///       The layer sequences depend on the context length and are rebuilt once per
///       token; the router one only carries the layer's number (and, in the first
///       MoE layer's, the expert bias: all zero for Flint), which never change, so
///       it runs as its own small run in front of every MoE layer.
///       A sliding-window layer is the same overlay with a shorter L: the
///       attention reads the newest min(L, window) K/V rows, starting at row
///       L - min(L, window), and the RTP L tells it how many are real.
///       Ported from FLM_Xclbin/Flint/{dense,moe}_decoding and lm_head_npu_bin.
#pragma once
#include <string>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "flint_model_def.hpp"

class flint_npu_sequence {
public:
    // kernel argument order of both layer overlays: (x, proj, rms, rope_rms, kv_cache)
    static constexpr int xy_arg_idx = 0;
    static constexpr int w_proj_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;
    // lm_head overlay: (y, w, x)
    static constexpr int lm_y_arg_idx = 0;
    static constexpr int lm_w_arg_idx = 1;
    static constexpr int lm_x_arg_idx = 2;

    flint_npu_sequence(flint_desc& desc, uint32_t MAX_L);

    /// \brief the KV block offsets depend on MAX_L; call before regenerating
    void set_max_length(uint32_t MAX_L) { this->MAX_L = MAX_L; }

    /// \param L tokens in the cache after this call (the new token is row L - 1)
    void gen_dense_layer_seq(npu_sequence* seq, int L);
    /// \param L tokens in the cache after this call (the new token is row L - 1)
    /// \param window keys the new token sees (sliding_window, or MAX_L for full attention)
    void gen_moe_layer_seq(npu_sequence* seq, int L, uint32_t window);
    /// \brief the router's layer number (and, with `with_bias`, its zero expert bias)
    void gen_router_rtp_seq(npu_sequence* seq, int layer_idx, bool with_bias);
    void gen_lm_head_seq(npu_sequence* seq);

private:
    flint_desc& desc;
    uint32_t MAX_L;

    // ---- floorplan ----
    static constexpr npu_tiles xyr_tile = IT2;                       // x / y / rms / rope
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};  // proj weight shims
    static constexpr int attn_cus = 4;                               // CU i holds KV head i
    static constexpr int attn_cols = flint_desc::ATTN_COLS;
    static constexpr int attn_qk_rc[attn_cus][2] = {{2, 3}, {4, 3}, {2, 4}, {4, 4}};
    static constexpr int attn_kv_rc[attn_cus][2] = {{3, 3}, {5, 3}, {3, 4}, {5, 4}};
    static constexpr npu_tiles attn_shims[attn_cols] = {IT3, IT4};
    // dense: RoPE writes the new K row through shim 3 and the new V row through shim 4
    static constexpr npu_tiles dense_kv_write_shim[2] = {IT3, IT4};
    // proj (and dense rms) cores wait on lock 6 for their RTP every call
    static constexpr int proj_rc[16][2] = {{2, 0}, {3, 0}, {4, 0}, {5, 0},
                                           {2, 1}, {3, 1}, {4, 1}, {5, 1},
                                           {2, 6}, {3, 6}, {4, 6}, {5, 6},
                                           {2, 7}, {3, 7}, {4, 7}, {5, 7}};
    static constexpr int dense_rms_rc[2] = {2, 2};
    static constexpr int router_rc[2] = {4, 5};                      // MoE router CT
    static constexpr size_t CT_lock_address_base = 0x000001F000;
    static constexpr int proj_rtp_lock_id = 6;
    static constexpr int router_bd_ready_lock_id = 10;               // expert BDs written
    static constexpr uint32_t moe_proj_rtp_address = 17408;          // moe proj cores' RTP word

    // ---- RTP addresses ----
    // The xclbin builds write these to their xclbins/rtp_addresses.txt; they are
    // copied here as constants, the way every other engine keeps them. Every core
    // of a kind holds its RTP at the same offset inside its own data memory, so
    // one value covers all of them -- the file lists it once per core, all identical.
    //
    // RE-CHECK THESE AFTER REBUILDING Flint/dense_decoding OR Flint/moe_decoding. If a
    // rebuild moves an RTP, the host writes to a stale address and the result is
    // wrong output or a hang, not an error. Diff the new rtp_addresses.txt files
    // against the values below.
    static constexpr uint32_t l_attn_qk_address = 5120;              // RTP_L_attn_qk_core_*, both overlays
    static constexpr uint32_t l_attn_kv_address = 34816;             // RTP_L_attn_kv_core_*, both overlays
    static constexpr uint32_t dense_proj_is_attn_address = 33280;    // RTP_PROJ_IS_ATTN_BUFFER_*, dense
    static constexpr uint32_t dense_rms_is_attn_address = 53248;     // RTP_RMS_IS_ATTN_BUFFER, dense
    static constexpr uint32_t router_bias_address = 53248;           // RTP_router_expert_bias, moe
    static constexpr uint32_t router_layer_address = 54272;          // RTP_router_layer, moe

    void _write_attn_rtps(npu_sequence* seq, uint32_t L_attn);
    /// \brief K and V reads of both columns: rows [first_row, first_row + L_attn) padded
    ///        to whole chunks, after the new row's writes (waited on `write_shim[kv]`)
    void _read_kv(npu_sequence* seq, const npu_tiles write_shim[2], const npu_bd_id read_bd[2][attn_cols],
                  uint32_t first_row, uint32_t L_attn);
    void _send_hidden_states(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq);
    void _send_router_weights(npu_sequence* seq, const flint_layer_def& W);
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset, bool wait_last_round = true);
    void _wait_proj_weights(npu_sequence* seq);
    void _setup_expert_q4k(npu_sequence* seq, int col, int bd_id, size_t const_w_byte_offset);
};
