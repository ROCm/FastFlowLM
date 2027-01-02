// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __DECODING_LAYER_HPP__
#define __DECODING_LAYER_HPP__

#include "models.h"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/utils.hpp"
#include "tensor_2d.hpp"
#include "weight_desc.hpp"
#include "kvbfp.hpp"

/// One Gemma 4 26B-A4B decoder layer for one token on layer.xclbin: sliding or
/// global attention, then the dense MLP and the routed MoE.
///
/// Proj weight buffer (Q4_K blocks, in proj read order):
///   [q | k | v]  sliding, or [q | k] global (k_eq_v: V is k_proj's output)
///   [o]          rows padded D -> D_PAD
///   [up | gate]  dense, 256 + 256 rows per round, each padded 2112 -> 2304
///   [down]       dense, rows padded D -> D_PAD
///   [experts]    expert e at e * expert_bytes: [channel 0 | channel 1], each
///                that channel's [up 64 | gate 64] rounds then its down rows
/// rms buffer (bf16): the 7 norm vectors in kernel order, then the router weight
/// halves (experts 0..63 for the router, 64..127 for the router helper).
/// KV cache: [K rows][V rows], a row = all KV heads; sliding layers keep a ring
/// of `window` rows (row = position % window), global layers MAX_L rows.
class decoding_layer {
public:
    model_list::model_t model_type;
    LM_Config& lm_config;
    npu_app_manager* layer_app_mgr;

    npu_app layer_app;

    int xy_arg_idx = 0;
    int w_proj_arg_idx = 1;
    int w_rms_arg_idx = 2;
    int w_rope_rms_arg_idx = 3;
    int kv_cache_arg_idx = 4;

    buffer<bf16> hidden_states_buffer;
    buffer<u8> all_proj_weight_buffer;
    buffer<bf16> rms_weights_buffer;
    buffer<bf16> rope_rms_buffer;
    buffer<bf16> kv_cache;

    int layer_idx = 0;
    bool is_swa = true;
    int current_context_length;
    bool last_call_completed = false;   // the last operator() call ended in COMPLETED

    // model config
    int D;
    int D_PAD;
    int DH;
    int DQ;
    int DK;             // K row: all KV heads
    int DV;             // sliding only (global V = K before k_norm / RoPE)
    int num_kv_heads;
    int RoPE_DIM;       // rotated dims (the table is DH long, cos 1 / sin 0 past RoPE_DIM)
    int dense_size;
    int intermediate_size;
    int num_experts;
    int MAX_L;
    int window;         // sliding window (sliding layers' KV rows)
    int kv_rows;        // rows in this layer's KV cache
    size_t kv_cache_size;

    bf16 layer_scalar;
    std::vector<float> rope_freqs;      // RoPE_DIM / 2 inverse frequencies
    buffer<float> expert_scale;         // per-expert output scale, RTP writes

    // proj weight byte offsets
    size_t w_qkv_offset, w_o_offset, w_up_offset, w_down_offset, w_exp_offset;
    size_t expert_bytes;
    // rms buffer bf16 offsets
    size_t router_w_offset[2];
    static constexpr int NUM_NORMS = 7;

    // npu configs
    static constexpr npu_tiles xyr_tile = IT3;
    static constexpr npu_tiles kv_in_tile = IT2;            // RoPE / SWA RoPE K/V out
    static constexpr npu_tiles kv_out_tile_global = IT2;
    static constexpr npu_tiles kv_out_tile_swa = IT4;
    static constexpr npu_tiles router_w_tile = IT5;
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles proj_tiles[] = {CT00, CT10, CT20, CT30,
                                               CT01, CT11, CT21, CT31,
                                               CT06, CT16, CT26, CT36,
                                               CT07, CT17, CT27, CT37};
    // attention tiles, AIE (row, col): global kvbfp column 2, sliding column 4
    static constexpr int attn_kvbfp_rc[4][2]  = {{2, 2}, {3, 2}, {4, 2}, {5, 2}};
    static constexpr int swa_attn_qk_rc[2][2] = {{2, 4}, {4, 4}};
    static constexpr int swa_attn_kv_rc[2][2] = {{3, 4}, {5, 4}};
    static constexpr int rms_rc[2] = {2, 3};
    static constexpr int router_rc[2] = {4, 5};
    int L_CHUNK = 16;

    // RTP addresses, from rtp_addresses.txt next to layer.xclbin
    uint32_t l_kvbfp_address[4];
    uint32_t swa_l_qk_address[2];
    uint32_t swa_l_kv_address[2];
    uint32_t proj_swa_address;
    uint32_t rms_swa_address;
    uint32_t router_scale_address;
    uint32_t router_layer_address;

    void _read_rtp_addresses(const std::string& xclbin_path);
    void _gen_sequence(npu_sequence* seq, int L);
    void _set_rope_weights(int pos);
    void _send_hidden_states(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq);
    void _send_rms_weights(npu_sequence* seq);
    void _send_router_weights(npu_sequence* seq);
    void _receive_kv_cache(npu_sequence* seq, int row);
    void _wait_kv_cache(npu_sequence* seq);
    void _move_kv_cache(npu_sequence* seq, int L);
    // wait_last_round = false: the last round's tasks are pushed but not waited for
    void _move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset, bool wait_last_round = true);
    void _wait_proj_weights(npu_sequence* seq);
    void setup_expert_q4k(npu_sequence* seq, int col, int bd_id);
    void _load_moe_weights(Q4NX&);

public:
    decoding_layer(model_list::model_t, LM_Config&, npu_app_manager*, int layer_idx, int context_length);

    void load_weights(Q4NX&);

    /// \brief one token: input [D] -> layer output [D] (hidden_states_buffer)
    buffer<bf16> operator()(buffer<bf16>&);

    void reorder_cpy(u8* dst, const u8* src, size_t src_bytes, int col, int vertical_blocks = 2);
    void q4k_relayout_for_mmul(u8* data, size_t bytes);
    float bench(buffer<bf16>&, int calls, int ctx = 8);

    void set_context_length(int length);

    /// \brief tokens the attention of the next call sees (sliding: at most window)
    int attn_length(int L) const { return is_swa ? std::min(L, window) : L; }
    int kv_row(int pos) const { return is_swa ? pos % window : pos; }

    buffer<bf16> get_k_cache(int pos);
    buffer<bf16> get_v_cache(int pos);
};


#endif
