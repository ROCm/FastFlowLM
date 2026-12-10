// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once

#include "npu_utils/npu_instr_utils.hpp"
#include "lm_config.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/minicpm_v_4_7_q80/minicpm_v_4_7_q80_npu.hpp"
#include "minicpm_v_q80_model_def.hpp"

struct minicpm_v_4_7_q80_npu_sequence{
    typedef enum: int{
        NORMAL_DEQUANT = 0,
        UP_MATRIX      = 1,
        GATE_MATRIX    = 2
    } dequant_output_mode_t;
    /// @brief constexprs
    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles logits_out_tile = IT3;
    static constexpr npu_tiles attn_tile = IT3;
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[] = {CT03, CT23};
    static constexpr npu_tiles attn_kv_tiles[] = {CT13, CT33};
    static constexpr npu_tiles proj_tiles[] = {CT00, CT10, CT20, CT30,
                                               CT01, CT11, CT21, CT31,
                                               CT06, CT16, CT26, CT36,
                                               CT07, CT17, CT27, CT37
                                            };
    static constexpr npu_tiles rms_tile = CT02;
    static constexpr npu_tiles gate_tile = CT22;
    /// the gate core (gate_tile above, hw row 4, column 2): in layer.xclbin (the _SL design) it reads what kind of layer a run is from an RTP (kernels/gate.cc, built
    /// with STATELESS_X) instead of counting the layers of a period itself
    static constexpr uint32_t gate_mode_addr = 36864;
    static constexpr int gate_mode_linear = 0;
    static constexpr int gate_mode_attn = 1;

    static constexpr int xy_arg_idx = 0;
    static constexpr int w_proj_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;
    // lm_head run inside the layer design (mode 2): x, lm_head weights, model.norm, (unused), logits
    static constexpr int logits_arg_idx = 4;
    static constexpr npu_tiles lm_head_logits_tile = IT1;

    static constexpr int L_CHUNK = 16;

    static constexpr uint32_t attn_qk_addr = 53248;
    static constexpr uint32_t attn_kv_addr = 53536;
    // Layer design with the lm_head phase (layer.xclbin = FLM_Xclbin/MiniCPM_V_Q80/decoding built for QWEN3_5_08B_Q80_SL; same RTP addresses as BF16_SL): every run starts by
    // reading a mode RTP that the host writes and releases with lock 6. The engine sets lm_in_layer and stateless for every decode on the array.
    static constexpr uint32_t proj_mode_addr = 33280;
    static constexpr uint32_t ct_lock_base = 0x1F000;
    static constexpr int proj_rtp_lock_id = 6;
    static constexpr int proj_mode_linear = 0;
    static constexpr int proj_mode_attn = 1;
    static constexpr int proj_mode_lm_head = 2;
    static constexpr uint32_t rms_mode_addr = 36864;
    static constexpr int rms_mode_first_linear = 0;
    static constexpr int rms_mode_linear = 1;
    static constexpr int rms_mode_attn = 2;
    static constexpr int rms_mode_lm_head = 3;
    bool lm_in_layer = false;
    /// layer.xclbin (the design built with STATELESS_X, FLM_Xclbin/MiniCPM_V_Q80/decoding MODEL_TYPE=QWEN3_5_08B_Q80_SL): nothing but DDR
    /// carries state from one run to the next. Every layer run sends x in and receives the new x, and the attention run writes its context-length RTPs
    /// itself, so a firmware design reload between two runs (another process's command) cannot change the result. Implies lm_in_layer.
    bool stateless = false;
    /// layer_batch.xclbin (FLM_Xclbin/MiniCPM_V_Q80/decoding_batch, QWEN3_5_08B_Q80_SL): every run also writes the rows it carries (word 1 of the
    /// projection and rms mode RTPs) and the rms core's raw flag (word 2, always 0 here). Off for layer.xclbin, whose sequences stay as they were.
    bool batch_rtp = false;
    int run_rows = 1;
    // expert-MM RTP addresses; the CT kernel differs between even and odd rows.
    static constexpr uint32_t CT_rtp_address_even_row = 54784;
    static constexpr uint32_t act_rtp_address_even_row = 54848;
    static constexpr uint32_t CT_rtp_address_odd_row = 61696;
    static constexpr uint32_t act_rtp_address_odd_row = 61760;

    /// @brief shared model-shape definition, owned by minicpm_v_4_7_q80_npu::Impl.
    ///        Dimensions such as D, DK, Linear_DQ, ... are read from here
    ///        instead of being duplicated in this class.
    const minicpm_v_q80_desc* desc = nullptr;

    uint32_t MAX_L;
    uint32_t kv_cache_size;

    size_t linear_kv_cache_size;
    size_t conv_w_size_bf16;

    size_t s_offset;

    static constexpr uint32_t l_begin_mha_address = 61568;
    static constexpr uint32_t l_end_mha_address = 11904;
    static constexpr uint32_t window_size_address = 61600;
    /// RTP addresses of the bfp16 attention kernel (FLM_Xclbin/Qwen3_5/gated_attention_prefill)
    static constexpr uint32_t mha_bfp16_l_begin = 64256;
    static constexpr uint32_t mha_bfp16_l_end = 64288;
    static constexpr uint32_t mha_bfp16_window_size = 64320;

    void _gen_sequence(npu_sequence* seq, int L);
    void _send_hidden_states(npu_sequence* seq, int rows = 1);
    void _send_rms_weights(npu_sequence* seq);
    void _send_rope_rms_weights(npu_sequence* seq);
    void _receive_kv_cache(npu_sequence* seq, const int L);
    void _move_kv_cache(npu_sequence* seq, const size_t L);
    void _move_weights(npu_sequence* seq, const size_t Dout, const size_t Din, const weight_desc_t& weight);
    /// @brief decode weight-stream mode (FLM_MCV_WSTREAM, read once): 0 = the original round-by-round BDs, 1 = one strided BD per
    ///        column/channel per matrix, 2 (default) = as 1 plus the next matrix's BDs queued before the previous one's tokens are
    ///        waited for. Same bytes in the same order in every mode, so results are bit-identical.
    static int wstream_mode();
    /// @brief wait for the tokens of the weight matrix still in flight (mode 2), before a sequence ends
    void _flush_mvm(npu_sequence* seq);
    int mvm_pending_ = 0;
    int mvm_set_ = 0;
    void _set_modes(npu_sequence* seq, int proj_mode, int rms_mode);
    /// @brief the lm_head as a run of the layer design: final RMS norm, then the Q8_0 head streamed through the projection cores (8 weight streams)
    /// rows > 1 (layer_batch.xclbin only): x holds `rows` vectors one after another, and the logits come back as [round][row][512]
    void gen_lm_head_in_layer_seq(npu_sequence* seq, int rows = 1);

    void _gen_linear_sequence(npu_sequence* seq, bool is_first = true);
    void _send_linear_conv_weights(npu_sequence* seq);
    void _receive_linear_kv_cache(npu_sequence* seq);
    void _move_linear_kv_cache(npu_sequence* seq);
    void _move_s(npu_sequence* seq);
    void _move_alpha_beta_weights(npu_sequence* seq, const size_t Dout, const size_t Din, const size_t w_offset);
    inline size_t q8_0_size(size_t elems) { return elems + elems / 32 * 2;}

    minicpm_v_4_7_q80_npu_sequence(){}
    minicpm_v_4_7_q80_npu_sequence(minicpm_v_q80_desc& desc, LM_Config config, uint32_t MAX_L);
    ~minicpm_v_4_7_q80_npu_sequence();

    void gen_set_context(npu_sequence* seq, const uint32_t L) {
        for (int i = 0; i < 2; i++){
            seq->rtp_write(attn_qk_tiles[i], attn_qk_addr, L);
            seq->rtp_write(attn_kv_tiles[i], attn_kv_addr, L);
        }
    }
    void gen_layer_seq(npu_sequence* seq, const uint32_t L, bool is_attn_layer, bool is_first = true);
    void gen_mha_engine_seq(npu_sequence* seq, const uint32_t L_begin, const uint32_t L_wanted);
    /// @brief the same attention for the bfp16 kernel: q, K and V^T arrive as bfp16 tiles (rows of 9/8 of DH bytes),
    ///        256 query rows per round (32 per core). q tiles are [head][L_wanted / 16][DH / 8][2][72 B]; K tiles then
    ///        V^T tiles are [kv head][kv_bfp16_rows / 16][DH / 8][2][72 B] in one buffer (K first).
    void gen_mha_engine_seq_bfp16(npu_sequence* seq, const uint32_t L_begin, const uint32_t L_wanted, const uint32_t kv_bfp16_rows);
    void gen_seq_conv1d(
        npu_sequence* seq,
        const uint32_t L_PADDED, // assume padded
        const uint32_t D,
        const uint32_t L_OUT,
        const uint32_t weight_offset
    );
    size_t get_V_offset() { return this->kv_cache_size / 2; }

    void set_max_length(const uint32_t MAX_L);

    /// b2 (layer_rows<B>.xclbin = FLM_Xclbin/MiniCPM_V_Q80/decoding_batch built with BATCH_B = B): one layer run carries B rows. Row b has
    /// context length row_L[b] (>= 1); in the layer's cache BO its K rows start at row_k[b], its V rows at row_v[b] and its linear cache
    /// (conv window, then S) at row_lin[b], all in bf16 elements. x holds the rows one after another (in and out), the rope BO one rope
    /// block per row.
    int rows_B = 1;
    std::vector<uint32_t> row_L, row_k, row_v, row_lin;
    static constexpr int dma_queue_depth = 4;
    uint32_t rope_block_size() const { return (uint32_t)(desc->RoPE_DIM + desc->DH * 2); }
    void gen_layer_rows_seq(npu_sequence* seq, bool is_attn_layer, bool is_first);
    void _gen_rows_attn_sequence(npu_sequence* seq);
    void _gen_rows_linear_sequence(npu_sequence* seq, bool is_first);
};
