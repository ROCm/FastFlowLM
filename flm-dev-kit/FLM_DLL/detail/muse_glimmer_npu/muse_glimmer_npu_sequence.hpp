// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_npu_sequence.hpp
/// \brief instruction sequence of the Muse-Glimmer-1.5-30B decode overlay
/// \author FastFlowLM Team
/// \date 2026-12-18
/// \note One bitstream, layer.xclbin (FLM_Xclbin/MuseGlimmer/dense_decoding): one
///       decoder layer, one token per run. The sequence depends on the context
///       length and is rebuilt once per token, once for the sliding-window layers
///       and once for the full-attention ones: a sliding layer is the same overlay
///       reading only the newest min(L, window) K/V rows, starting at row
///       L - min(L, window), and the RTP L_attn tells it how many are real.
///       Ported from host/decoding_layer.cpp of that kernel (the sequence its host
///       test checked against the fp32 reference).
#pragma once
#include <string>
#include <vector>
#include "npu_utils/npu_utils.hpp"
#include "muse_glimmer_model_def.hpp"

class muse_glimmer_npu_sequence {
public:
    // kernel argument order: (x, proj, rms, rope_rms, kv_cache)
    static constexpr int xy_arg_idx = 0;
    static constexpr int w_proj_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;

    muse_glimmer_npu_sequence(muse_glimmer_desc& desc, uint32_t MAX_L);

    /// \brief the KV block offsets depend on MAX_L; call before regenerating
    void set_max_length(uint32_t MAX_L) { this->MAX_L = MAX_L; }

    /// \param L tokens in the cache after this call (the new token is row L - 1)
    /// \param window keys the new token sees (sliding_window, or MAX_L for full attention)
    void gen_layer_seq(npu_sequence* seq, int L, uint32_t window);

    /// \brief lm_head.xclbin (FLM_Xclbin/MuseGlimmer/lm_head_npu_bin): [x | final
    ///        norm] in, final norm + Q4_K GEMV on 8 columns x 4 cores, bf16 logits
    ///        (vocab_size_padded) out. Kernel arguments (logits, weights, x); the
    ///        weights in lm_head_npu_layout order. Independent of L: built once.
    void gen_lm_head_seq(npu_sequence* seq);

private:
    muse_glimmer_desc& desc;
    uint32_t MAX_L;

    // ---- floorplan ----
    static constexpr npu_tiles xyr_tile = IT2;                       // x / y / rms / rope
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};  // proj weight shims
    static constexpr int attn_cus = 4;                               // CU i holds KV head i
    static constexpr int attn_cols = muse_glimmer_desc::ATTN_COLS;
    static constexpr int attn_qk_rc[attn_cus][2] = {{2, 3}, {4, 3}, {2, 4}, {4, 4}};
    static constexpr int attn_kv_rc[attn_cus][2] = {{3, 3}, {5, 3}, {3, 4}, {5, 4}};
    static constexpr npu_tiles attn_shims[attn_cols] = {IT3, IT4};
    // RoPE writes the new K row through shim 3 and the new V row through shim 4
    static constexpr npu_tiles kv_write_shim[2] = {IT3, IT4};

    // ---- RTP addresses ----
    // The xclbin build writes these to its xclbins/rtp_addresses.txt; they are
    // copied here as constants, the way every other engine keeps them (and
    // FLM_Xclbin/rtp_addresses.lock.txt pins them in CI). Every attention core of
    // a kind holds its RTP at the same offset, so one value covers all four.
    //
    // RE-CHECK THESE AFTER REBUILDING MuseGlimmer/dense_decoding. If a rebuild
    // moves an RTP, the host writes to a stale address and the result is wrong
    // output or a hang, not an error.
    // (The overlay also has RTP_RMS_IS_ATTN_BUFFER and RTP_PROJ_IS_ATTN_BUFFER_*,
    // which no kernel of this build reads: the host leaves them alone.)
    static constexpr uint32_t l_attn_qk_address = 5120;              // RTP_L_attn_qk_core_*
    static constexpr uint32_t l_attn_kv_address = 34816;             // RTP_L_attn_kv_core_*

    void _write_attn_rtps(npu_sequence* seq, uint32_t L_attn);
    /// \brief the new K/V row from the RoPE tile into row L - 1 of each column's blocks
    void _receive_kv(npu_sequence* seq, int L);
    /// \brief K and V reads of both columns: rows [first_row, first_row + L_attn) padded
    ///        to whole chunks, after the new row's writes
    void _read_kv(npu_sequence* seq, uint32_t first_row, uint32_t L_attn);
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset);
    void _wait_proj_weights(npu_sequence* seq);
};
