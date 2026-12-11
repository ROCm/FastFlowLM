// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "models/gemma4e/gemma4e_npu.hpp"
#include "gemma4e_npu_sequence.hpp"
#include "gemma4e_image.hpp"
#include "modules/gemm.hpp"
#include "reorder_cpy.hpp"
#include "avx512_util.hpp"
#include "gemma4e_audio.hpp"
#include "embedding_q8_0.hpp"
#include "gemma4e_lora_adapter.hpp"
#include "gemma4e_prefill.hpp"
#include "utils/kv_rows_state.hpp"
#include <unordered_map>

struct gemma4e_npu::Impl{
    /// @brief constexprs

    // some model specific template variables
    static constexpr int boi_token_id = 255999; // begin of image token id
    static constexpr int image_token_id = 258880; // image token id
    static constexpr int eoi_token_id = 258882; // end of image token id

    static constexpr int boa_token_id = 256000; // begin of audio token id
    static constexpr int audio_token_id = 258881; // audio token id
    static constexpr int eoa_token_id = 258883; // end of audio token id
    /// @brief constexprs
    //TODO: FIXME:

    static constexpr int LC = 16;

    size_t V_offset;

    int vocab_size;
    int vocab_size_padded;
    bool is_preload_launched;

    LM_Config config;
    npu_xclbin_manager *npu;

    npu_app_manager* layer_app_manager;
    npu_app_manager* lm_head_app_manager;

    npu_app global_layer;
    npu_app swa_layer;
    npu_app global_skip_layer;
    npu_app swa_skip_layer;
    npu_app layer_pre_load;
    flm_rt::run pre_load_run;

    // per layer input
    npu_app per_layer_input_down_proj;
    npu_app per_layer_input_up_proj;

    npu_app lm_head;

    std::unique_ptr<gemma4e_npu_sequence> sequence;
    std::unique_ptr<Gemma4e_ImageEncoder> gemma4e_image_encoder;
    std::unique_ptr<Gemma4e_AudioEncoder> gemma4e_audio_encoder;

    gemma4e_npu* parent_ptr;

    int D;
    int DH;
    int DQ;
    int DK;
    int DV;
    int SWA_DH;
    int SWA_DQ;
    int SWA_DK;
    int SWA_DV;

    int MAX_L;
    int HIDDEN_SIZE;
    int INTERMEDIATE_SIZE;
    int PLI_D;
    int SLIDING_LENGTH;

    int sliding_layer_interval;
    int num_hidden_layers;
    int num_kv_shared_layers;
    int non_skip_layers;
    int global_layer_period;
    int last_swa_kv_cache_layer_idx;
    int last_global_kv_cache_layer_idx;
    float final_logit_softcapping;

    bool enable_double_wide_mlp;

    /// \brief Config-derived dimensions and every weight descriptor of the model.
    /// \note Owns the buffer layout: the dequant sequences, the decode sequence
    ///       generator and load_weights all address weights through it, so the
    ///       quantization type is switchable from gemma4e_desc::PROJ_DTYPE alone.
    gemma4e_desc desc;
    std::vector<gemma4e_layer_type_t> layer_types;

    // size
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> kv_caches;
    std::vector<buffer<bf16>> pli_gate_up_weights;

    std::vector<buffer<bf16>> kv_checkpoint;

    buffer<bf16> pli_down_weights;
    buffer<float> layer_scale;
    /// Everything the prefill path needs: its own xclbins, sequences and buffers.
    std::unique_ptr<gemma4e_prefill_context> prefill_ctx;

    buffer<bf16> x;
    std::unique_ptr<embedding_q8_0> embedding;
    std::unique_ptr<embedding_q8_0> pli_embedding;

    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;
    flm_rt::runlist dequant_all;
    int current_context_length;

    int checkpoint_context_length;

    // Gemma4-E4B LoRA / resident multi-LoRA state (lazily initialized on first adapter load).
    // Keep lora_layers_run declared after lora_layer_apps and resident_lora_slots so runs are
    // destroyed before the kernels and device BOs they reference.
    npu_app_manager* lora_layer_app_manager = nullptr;
    npu_app lora_layer_pre_load;
    std::unordered_map<uint64_t, npu_app> lora_layer_apps;

    struct resident_lora_slot {
        std::string id;
        std::unique_ptr<gemma4e_lora_adapter> adapter;
    };
    std::vector<resident_lora_slot> resident_lora_slots;
    flm_rt::runlist lora_layers_run;
    std::string active_lora_id;
    gemma4e_lora_adapter* active_lora = nullptr;

    static uint64_t _lora_app_key(gemma4e_layer_type_t type, int rank_blocks, uint32_t enable_mask) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(type)) << 40) |
               (static_cast<uint64_t>(static_cast<uint32_t>(rank_blocks)) << 32) |
               static_cast<uint64_t>(enable_mask);
    }
    void _ensure_lora_xclbin();
    npu_app& _get_lora_app(gemma4e_layer_type_t type, int rank_blocks, uint32_t enable_mask);
    void load_lora_adapter(const std::string& path);
    void register_lora_adapter(const std::string& id, const std::string& path);
    bool select_lora_adapter(const std::string& id);
    std::string active_lora_adapter() const;
    std::vector<resident_lora_info> resident_lora_adapters() const;

    /// @brief  initialize the qwen_npu
    /// @param config
    /// @param npu_instance
    Impl(LM_Config config, npu_xclbin_manager *npu_instance, gemma4e_npu* parent_ptr, int MAX_L = 4096);
    ~Impl(); // waits for any in-flight preload run before tearing down

    /// @brief forward the qwen_npu
    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mv(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mm(std::vector<int>& ids, void* payload = nullptr);
    void _load_attn_layer_weights(Q4NX& q4nx, int layer_idx);
    void _load_linear_layer_weights(Q4NX& q4nx, int layer_idx);

    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    bool is_checkpoint_valid;
    bool is_vlm;
    bool is_audio;
    void _allocate_checkpoint_buffers();

    kv_row_layout kv_layout() const;
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    /// @brief one flag per kv cache (non-skip layer): global attention (keeps K/V rows) or sliding window (keeps a ring)
    std::vector<bool> attn_mask;
    /// @brief highest context length reached since the global rows past the length were last zero (see kv_rows_zero)
    size_t dirty_rows = 0;
    int checkpoint();
    int restore();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    buffer<bf16> get_logits(buffer<bf16>& x);

    int get_current_context_length();

    void _set_rope_rms_weights(int idx);

    /// @brief Runs the layers that share a kv cache for one token with the decode kernels, in place on `x`.
    /// @param token_id  the token whose hidden state `hidden` is (it also supplies the per-layer inputs)
    /// @param hidden    the token's hidden state after the last layer that owns a cache
    /// @param L_end     context length including this token; the token sits at position L_end - 1
    void _decode_shared_layers(int token_id, buffer<bf16>& hidden, int L_end);

    inline bool is_global_layer_idx(int layer_idx) {return (layer_idx % global_layer_period) == (global_layer_period - 1); }
    inline void _process_embedding(int idx){
        buffer<bf16> embedding_output = this->embedding->forward(idx);
        DEBUG_BLOCK(2,
            header_print("debug", "Embedding output for token idx " + std::to_string(idx));
            utils::print_matrix(embedding_output, D);
        )
        memcpy(this->x.data(), embedding_output.data(), D * sizeof(bf16));
        memcpy(this->x.data() + D * 2, embedding_output.data(), D * sizeof(bf16)); // copy to the second half for swa
        this->x.sync_to_device();
        buffer<bf16> pli_embedding_output = this->pli_embedding->forward(idx);

        DEBUG_BLOCK(2,
            header_print("debug", "PLI Embedding output for token idx " + std::to_string(idx));
            utils::print_matrix(pli_embedding_output, PLI_D);
        )

        bf16* p_pli = pli_embedding_output.data();
        for (int i = 0; i < num_hidden_layers; i++) {
            // only this layer's slice of the per-layer inputs changes from token to token: sync just those bytes
            const size_t pli_offset = desc.get_pli_embed_offset(layer_types[i]);
            memcpy(this->rope_rms_weights[i].data() + pli_offset, p_pli, PLI_D * sizeof(bf16));
            p_pli += PLI_D;
            this->rope_rms_weights[i].sync_range_to_device(pli_offset * sizeof(bf16), PLI_D * sizeof(bf16));
        }
    }

};
