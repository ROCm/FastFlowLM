// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu_sequence.hpp
/// \brief instruction sequences for the Bonsai-8B decode overlay (layer.xclbin)
/// \note  layer.xclbin is built from FLM_Xclbin/Bonsai/decoding with MODEL_TYPE=BONSAI_8B (KV=bfp16,
///        Q1_XW=1). It runs the decode layer (is_attn RTP 1) and the final norm + lm_head (is_attn 0).
///        Floorplan and RTP addresses are read off that build's rtp_addresses.txt.
#ifndef __BONSAI_NPU_SEQUENCE_HPP__
#define __BONSAI_NPU_SEQUENCE_HPP__

#include "npu_utils/npu_instr_utils.hpp"
#include "bonsai_model_def.hpp"

struct bonsai_npu_sequence {
    static constexpr npu_tiles xyr_tile        = IT2;
    static constexpr npu_tiles logits_out_tile = IT3;
    /// @brief K (attn_tiles[0]) and V (attn_tiles[1]) of the new row come back on these shims
    static constexpr npu_tiles attn_tiles[2]   = {IT3, IT4};
    /// @brief the newest (bf16) K and V chunk of both attention columns
    static constexpr npu_tiles v_tail_tile     = IT5;
    static constexpr npu_tiles mvm_tiles[4]    = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[] = {CT03, CT23, CT04, CT24};
    static constexpr npu_tiles attn_kv_tiles[] = {CT13, CT33, CT14, CT34};
    static constexpr npu_tiles proj_tiles[]    = {CT00, CT10, CT20, CT30,
                                                  CT01, CT11, CT21, CT31,
                                                  CT06, CT16, CT26, CT36,
                                                  CT07, CT17, CT27, CT37};
    static constexpr npu_tiles rms_tile        = CT02;

    static constexpr int xy_arg_idx         = 0;
    static constexpr int w_proj_arg_idx     = 1;
    static constexpr int w_rms_arg_idx      = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx   = 4;

    static constexpr int L_CHUNK = 16;
    static constexpr int m = 32;
    static constexpr int k = 256;

    // RTP addresses of FLM_Xclbin/Bonsai/decoding build/BONSAI_8B/xclbins/rtp_addresses.txt
    static constexpr uint32_t rms_addr     = 12352;  // RTP_RMS_IS_ATTN_BUFFER
    static constexpr uint32_t proj_addr    = 33280;  // RTP_PROJ_IS_ATTN_BUFFER_*
    static constexpr uint32_t l_qk_address = 5632;   // RTP_L_attn_qk_core_*: [0] L, [1] bfp16 chunks
    static constexpr uint32_t l_kv_address = 39424;  // RTP_L_attn_kv_core_*: [0] L, [1] bfp16 chunks
    /// @brief lock 6 of the proj and rms cores is rtp_available, released by the host after the RTPs
    static constexpr size_t   CT_lock_address_base = 0x000001F000;
    static constexpr int      rtp_available_lock_id = 6;

    /// @brief the kv cache keeps whole grains of this many rows (and two spare grains)
    static constexpr uint32_t KV_ROW_GRAIN = 128;
    static uint32_t kv_cache_rows(uint32_t max_l) {
        return ((max_l + KV_ROW_GRAIN - 1) / KV_ROW_GRAIN + 2) * KV_ROW_GRAIN;
    }

    const bonsai::bonsai_desc* desc = nullptr;
    uint32_t MAX_L = 0;
    size_t kv_cache_size = 0;
    /// @brief four bf16 quadrants (bf16 elements): K of kv heads [0, n/2), K of [n/2, n), then V
    size_t K03_offset = 0;
    size_t K47_offset = 0;
    size_t V03_offset = 0;
    size_t V47_offset = 0;
    /// @brief bfp16 copy of the finished chunks after them: [chunk][kv head of the column][2304 B]
    size_t Kb03_offset = 0;
    size_t Kb47_offset = 0;
    size_t Vb03_offset = 0;
    size_t Vb47_offset = 0;
    size_t kv_buffer_size = 0;

    uint32_t heads_per_column() const { return desc->num_kv_heads / 2; }
    /// @brief elements of one cache row of one quadrant
    uint32_t quadrant_row() const { return heads_per_column() * desc->DH; }
    uint32_t v_bfp16_head_chunk_bytes() const { return L_CHUNK * desc->DH / 8 * 9; }
    static uint32_t v_bfp16_chunks(uint32_t L) { return (L - 1) / L_CHUNK; }

    bonsai_npu_sequence(const bonsai::bonsai_desc& d, uint32_t rows) : desc(&d) { set_max_length(rows); }

    void set_max_length(uint32_t rows);
    void gen_layer_seq(npu_sequence* seq, uint32_t L);
    void gen_layer_rtp_seq(npu_sequence* seq, uint32_t L);
    void gen_lm_head_seq(npu_sequence* seq);

    void _send_x(npu_sequence* seq);
    void _send_rms_weights(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq);
    void _receive_kv_cache(npu_sequence* seq, uint32_t L);
    void _move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t byte_offset);
    void _move_kv_cache(npu_sequence* seq, uint32_t L);
};

#endif  // __BONSAI_NPU_SEQUENCE_HPP__
