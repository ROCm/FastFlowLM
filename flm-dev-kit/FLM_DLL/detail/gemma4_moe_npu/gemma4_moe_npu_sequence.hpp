// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_npu_sequence.hpp
/// \brief Control sequences of layer.xclbin and lm_head.xclbin for gemma4_moe_npu.
/// \note  The layer sequence is the one FLM_Xclbin/Gemma4_26B_A4B/moe_decoding/host
///        (decoding_layer::_gen_sequence) runs, split in two: one sequence per layer kind
///        (rebuilt for every context length) and one tiny sequence per layer with that
///        layer's RTPs (written once, after load_weights), run right before the layer.
#pragma once

#include <vector>
#include "npu_utils/npu_instr_utils.hpp"
#include "gemma4_moe_npu_def.hpp"

struct gemma4_moe_npu_sequence{
    /// \brief RTP slots of layer.xclbin (rtp_addresses.txt next to it, see
    ///        FLM_Xclbin/rtp_addresses.lock.txt). A kernel rebuild that moves one of them
    ///        must update this table.
    static constexpr uint32_t L_attn_kvbfp_south_address = 50048; //!< global kvbfp attention, south cores (2,2) (4,2)
    static constexpr uint32_t L_attn_kvbfp_north_address = 45440; //!< global kvbfp attention, north cores (3,2) (5,2)
    static constexpr uint32_t L_swa_attn_qk_address = 9216;  //!< sliding attention, qk cores (2,4) (4,4)
    static constexpr uint32_t L_swa_attn_kv_address = 40960; //!< sliding attention, kv cores (3,4) (5,4)
    static constexpr uint32_t proj_swa_address      = 25856; //!< every proj core
    static constexpr uint32_t rms_swa_address       = 38912; //!< rms core (2,3): [0] is_swa, [4] layer scalar bits
    static constexpr uint32_t router_scale_address  = 54784; //!< router (4,5): 128 fp32 expert scales
    static constexpr uint32_t router_layer_address  = 55296; //!< router (4,5): layer index
    /// lm_head.xclbin: the final logit softcap, on every core (rows 2-5, cols 0-7)
    static constexpr uint32_t lm_head_softcap_address = 49280;

    static constexpr size_t CT_lock_address_base = 0x1F000;
    static constexpr int proj_rtp_lock_id = 6;
    static constexpr int router_shimtile_configure_ready_lock = 10; //!< expert BDs written, safe to push expert tasks

    static constexpr npu_tiles xyr_tile = IT3;
    static constexpr npu_tiles kv_in_tile = IT2;            //!< RoPE / SWA RoPE K/V out
    //!< K/V out: CU0's half of the KV heads from the layer's own attention column shim, CU1's half
    //!< from the other attention column's (idle in this layer)
    static constexpr npu_tiles kv_out_tile_global = IT2;
    static constexpr npu_tiles kv_out_tile_swa = IT4;
    static constexpr npu_tiles router_w_tile = IT5;
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles proj_tiles[16] = {CT00, CT10, CT20, CT30,
                                                 CT01, CT11, CT21, CT31,
                                                 CT06, CT16, CT26, CT36,
                                                 CT07, CT17, CT27, CT37};
    //!< attention tiles, AIE (row, col): global column 2, sliding column 4
    static constexpr int attn_qk_rc[4][2] = {{2, 2}, {4, 2}, {2, 4}, {4, 4}};
    static constexpr int attn_kv_rc[4][2] = {{3, 2}, {5, 2}, {3, 4}, {5, 4}};
    static constexpr int rms_rc[2] = {2, 3};
    static constexpr int router_rc[2] = {4, 5};
    static constexpr int L_CHUNK = 16;

    static constexpr int x_arg_id = 0;
    static constexpr int proj_arg_id = 1;
    static constexpr int rms_arg_id = 2;
    static constexpr int rope_rms_arg_id = 3;
    static constexpr int kv_cache_arg_id = 4;

    const gemma4_moe_desc& desc;
    uint32_t MAX_L;

    gemma4_moe_npu_sequence(const gemma4_moe_desc& desc, uint32_t MAX_L) : desc(desc), MAX_L(MAX_L) {}
    void set_max_length(uint32_t MAX_L) { this->MAX_L = MAX_L; }

    /// \brief One call of a `type` layer with L tokens (the new one included); run arguments
    ///        x, proj, rms, rope_rms, kv cache. L past MAX_L is clamped on a global layer.
    void gen_layer_seq(npu_sequence* seq, uint32_t L, gemma4_moe_layer_type_t type);
    /// \brief The RTPs of layer `layer_idx`: the layer scalar, the router's layer index (it
    ///        keeps one expert weight base per layer) and the 128 expert scales.
    void gen_layer_rtp_seq(npu_sequence* seq, int layer_idx, bf16 layer_scalar, const std::vector<float>& expert_scale);
    /// \brief lm_head.xclbin: logits (arg 0) = softcap(lm_head (arg 1) x rms(x) * norm), where
    ///        arg 2 holds the hidden state at 0 and model.norm.weight at D_PAD.
    void gen_lm_head_seq(npu_sequence* seq);

private:
    uint32_t _kv_rows(gemma4_moe_layer_type_t type) const { return (uint32_t)desc.get_kv_rows(type, MAX_L); }
    void _send_hidden_states(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq, bool is_swa);
    void _send_rms_weights(npu_sequence* seq);
    void _send_router_weights(npu_sequence* seq);
    void _receive_kv_cache(npu_sequence* seq, uint32_t row, gemma4_moe_layer_type_t type);
    void _wait_kv_cache(npu_sequence* seq, bool is_swa);
    void _move_kv_cache(npu_sequence* seq, uint32_t L, gemma4_moe_layer_type_t type);
    void _setup_expert_q4k(npu_sequence* seq, int col, int bd_id, size_t w_exp_offset);
    /// wait_last_round = false: the last round's tasks are pushed but not waited for
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset, bool wait_last_round = true);
    void _wait_proj_weights(npu_sequence* seq);
};
