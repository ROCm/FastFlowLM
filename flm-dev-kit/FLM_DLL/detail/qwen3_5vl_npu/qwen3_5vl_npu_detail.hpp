// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <array>
#include "utils/hybrid_state.hpp"
#include "models/qwen3_5vl/qwen3_5vl_npu.hpp"
#include "qwen3_5vl_npu_sequence.hpp"
#include "qwen3_5vl_image.hpp"
#include "modules/gemm.hpp"
#include "qwen3_5vl_model_def.hpp"
#include "qwen3_5vl_prefill.hpp"
#include "utils/avx512_util.hpp"
#include "embedding_q8_0.hpp"

struct FLM_ENGINE_LOCAL qwen3_5vl_npu::Impl{
    /// @brief constexprs
    static constexpr f32 inv_freq[32] = {
        1.000000000e+00, 6.042963862e-01, 3.651741445e-01, 2.206733972e-01, 1.333521456e-01, 8.058421314e-02, 4.869675264e-02, 2.942727320e-02,
        1.778279431e-02, 1.074607857e-02, 6.493816618e-03, 3.924189601e-03, 2.371373819e-03, 1.433012658e-03, 8.659643354e-04, 5.232990952e-04,
        3.162277862e-04, 1.910952997e-04, 1.154781930e-04, 6.978305464e-05, 4.216965317e-05, 2.548296652e-05, 1.539926416e-05, 9.305720596e-06,
        5.623413472e-06, 3.398208264e-06, 2.053524895e-06, 1.240937763e-06, 7.498942409e-07, 4.531583784e-07, 2.738419767e-07, 1.654817083e-07,
    };

    static constexpr int image_soft_token_id = 248056;
    static constexpr int full_attention_interval = 4;
    static constexpr int LC = 16;

    LM_Config config;
    npu_xclbin_manager *npu;
    bool is_vlm;
    qwen3_5vl_desc desc;
    std::unique_ptr<qwen3_5vl_prefill_context> pctx;
    uint32_t MAX_L;
    /// @brief the one copy checkpoint()/restore() keep; saved states of any other kind live with the caller
    std::unique_ptr<hybrid_engine_state> legacy_checkpoint;

    npu_app_manager* layer_app_manager;
    npu_app_manager* lm_head_app_manager;

    npu_app layer;
    npu_app first_linear_layer;
    npu_app linear_layer;
    npu_app set_layer_rtp;
    npu_app lm_head;

    int vocab_size;
    int vocab_size_padded;
    uint32_t V_offset;

    std::unique_ptr<qwen3_5vl_npu_sequence> sequence;
    std::unique_ptr<Qwen3_5VLImageEncoder> qwen3_5vl_image_encoder;

    qwen3_5vl_npu* parent_ptr;

    // size
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> kv_caches;
    std::vector<buffer<bf16>> alpha_proj_cpu;
    std::vector<buffer<bf16>> beta_proj_cpu;

    buffer<bf16> x;
    /// @brief grow-only host buffer for prefill hidden states (avoids per-request 8+ MB alloc/zero-fault)
    buffer<bf16> hidden_states_buf;
    /// @brief bf16 token embedding table, used when the checkpoint carries
    ///        model.embed_tokens.weight. Exactly one of these two is non-null.
    std::unique_ptr<Embedding> embedding;
    /// @brief fallback table dequantized out of the tied q8_0 lm_head.
    std::unique_ptr<embedding_q8_0> embedding_q8;

    /// @brief token embedding lookup against whichever table was loaded
    void embed_forward(int id, vdtype& y){
        if (this->embedding){
            this->embedding->forward(id, y);
        }
        else{
            this->embedding_q8->forward(id, y);
        }
    }

    /// @brief hint that these token rows are about to be looked up (batches the page-ins
    ///        when the mapped table was dropped from the page cache)
    void embed_prefetch(const std::vector<int>& ids){
        if (this->embedding_q8){
            this->embedding_q8->prefetch(ids.data(), ids.size());
        }
    }

    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;
    /// @brief lm_head_weights holds the tied q8_0 lm_head re-quantized to q4_k (lm_head_q4k.xclbin), see lm_head_q4k.hpp
    bool lm_head_q4k = false;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;
    npu_app prefill_lm_head;
#if !defined(FLM_USE_HRX)
    xrt::runlist prefill_lm_head_window;
    xrt::runlist prefill_mm_to_lm;
    xrt::run prefill_lm_run;
    xrt::runlist prefill_lm_restore;
    bool prefill_lm_pending = false;
#endif
    /// @brief decode control-packet switches (FLM_Xclbin/Qwen3_5/decode_switches): the q4_k lm_head runs as a guest
    ///        of the layer hardware context, one window cold_layer -> layer_then_lm -> lm_head -> lm_then_layer
    qwen3_5vl_launch dll{{"cold_layer", "layer_then_lm", "lm_then_layer"}, "QWEN35_DECODE"};
#if !defined(FLM_USE_HRX)
    xrt::runlist lm_head_window;
#endif
    /// @brief start lm_head on x (in its own context, or as a window in the layer context)
    void lm_head_start();
    /// @brief wait for lm_head_start's run
    void lm_head_wait();
    int current_context_length;
    int general_token_idx;

    /// @brief  initialize the qwen_npu
    /// @param config
    /// @param npu_instance
    Impl(LM_Config config, npu_xclbin_manager *npu_instance, qwen3_5vl_npu* parent_ptr, int MAX_L = 4096);
    ~Impl();

    /// @brief forward the qwen_npu
    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mv(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mm(std::vector<int>& ids, void* payload = nullptr);

    void set_context_length(int L, int new_general_token_idx);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    buffer<bf16> get_logits(buffer<bf16>& x);

    int get_current_context_length();

    std::vector<int> get_input_idx(std::vector<bool>& vision_mask, std::vector<int>& tokens, qwen3_5vl_image_payload_t* image_payload);
    void _set_rope_rms_weights(int idx);
    inline bool is_attn_layer(int layer_idx) {return (layer_idx % full_attention_interval) == (full_attention_interval - 1); }
    inline bool is_first_linear_layer(int layer_idx) {return (layer_idx % full_attention_interval) == 0; }

    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    std::unique_ptr<hybrid_engine_state> new_state();
    /// @brief host bytes one saved K/V row costs, summed over the attention layers (K and V, bf16)
    size_t state_row_bytes();
    /// @brief host bytes of the recurrent state, summed over the linear layers
    size_t state_fixed_bytes();

    // ---- qwen3.5-dflash2 (qwen3_5vl_speculate.cpp) ----
    std::unique_ptr<struct qwen35_spec> spec;
    void spec_load(buffer<u8>& lm_head_q80);
    bool spec_make_verify();
    void spec_taps(int layer_idx, const bf16* hs, int L_in, int pos0);
    void spec_taps_finish(int layer_idx, int L_in, int pos0);
    std::function<void(int, int, bool)> spec_tap_chunk_fn(int layer_idx, const bf16* hs, int L_in, int pos0, bool& tap_done);
    /// the drafter reads this layer's prefill output (spec_taps)
    bool spec_tapped(int layer_idx);
    void spec_prime(int L_in, int pos0, bool defer_sync = false);
    void spec_prime_sync();
    void spec_forget(int L, bool reset);
    /// waits for the commit job and brings the decode sequence up to the context length:
    /// call before anything reads or writes the cache BOs or runs the decode layers
    void spec_settle(bool sequence = true);
    /// forced: no draft, the block is these tokens (1 .. R), all committed
    void speculate_cycle(int last_token, int max_draft, std::vector<int>& out, const std::vector<int>* forced = nullptr);
    /// a prefill of n text tokens can run as one verify block (spec_force)
    bool spec_force_fits(int n) const;
    /// ids as one verify block, their last row's logits into logits_valid; false: the state is untouched, prefill them
    bool spec_force(std::vector<int>& ids);
    std::string spec_stats_line() const;
    std::string spec_timing_block() const;
};
