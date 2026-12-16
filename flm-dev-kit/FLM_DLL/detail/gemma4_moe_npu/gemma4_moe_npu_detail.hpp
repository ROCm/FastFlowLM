// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <memory>
#include <vector>
#include "models/gemma4_moe/gemma4_moe_npu.hpp"
#include "gemma4_moe_npu_sequence.hpp"
#include "gemma4_moe_npu_def.hpp"
#include "gemma4_moe_embedding_bf16_mapped.hpp"
#include "gemma4_moe_prefill.hpp"
#include "gemma4_moe_launch.hpp"
#include "gemma4_moe_image.hpp"
#include "utils/kv_rows_state.hpp"

struct gemma4_moe_npu::Impl{
    // model specific token ids
    static constexpr int boi_token_id = 255999;   // begin of image
    static constexpr int image_token_id = 258880; // image soft token
    static constexpr int eoi_token_id = 258882;   // end of image
    static constexpr int video_token_id = 258884; // video soft token

    LM_Config config;
    npu_xclbin_manager *npu;
    gemma4_moe_npu* parent_ptr;

    /// @brief model description: dimensions + buffer layout, built from config.json
    gemma4_moe_desc desc;
    std::unique_ptr<gemma4_moe_npu_sequence> sequence;

    npu_app_manager* layer_app_manager;
    npu_app_manager* lm_head_app_manager;

    npu_app global_layer;
    npu_app swa_layer;
    npu_app layer_pre_load; //!< empty sequence, keeps the layer xclbin resident between tokens
    //!< one tiny app per layer: that layer's scalar, router layer index and expert scales
    std::vector<npu_app> layer_rtp_apps;
    flm_rt::run pre_load_run;
    bool is_preload_launched;

    npu_app lm_head;

    int D;
    int D_PAD;
    int vocab_size;
    int vocab_size_padded;
    int num_hidden_layers;
    int SLIDING_LENGTH;
    int MAX_L;
    float embed_scale; //!< sqrt(hidden_size): model.embed_tokens is stored unscaled

    std::vector<gemma4_moe_layer_type_t> layer_types;

    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<bf16>> kv_caches;
    std::vector<buffer<bf16>> kv_checkpoint; //!< host copy of the sliding kv caches
    std::vector<bf16> layer_scalar;          //!< layer_output_scale, one per layer
    std::vector<std::vector<float>> expert_scale; //!< moe_expert_scale, num_experts per layer

    //!< [hidden D | 0 up to D_PAD | model.norm.weight D]: the layer reads D_PAD, lm_head
    //!< reads the hidden state and the norm
    buffer<bf16> x;
    std::unique_ptr<gemma4_moe_embedding_bf16_mapped> embedding;

    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;
    /// @brief decode control-packet switches (FLM_Xclbin/Gemma4_26B_A4B/decode_switches): lm_head runs as a guest
    ///        of the layer hardware context, one window cold_layer -> layer_then_lm -> lm_head -> lm_then_layer
    gemma4_moe_launch dll;
#if !defined(FLM_USE_HRX)
    xrt::runlist lm_head_window;
#endif
    /// @brief start lm_head on x (in its own context, or as a window in the layer context)
    void _lm_head_start();
    /// @brief wait for _lm_head_start's run
    void _lm_head_wait();
    /// @brief keep the layer xclbin resident while the caller samples (lm_head in its own context only: a
    ///        window ends in the layer)
    void _keep_layer_resident();
    int current_context_length;
    int checkpoint_context_length;
    bool is_checkpoint_valid;

    Impl(LM_Config config, npu_xclbin_manager *npu_instance, gemma4_moe_npu* parent_ptr, int MAX_L = 4096);
    ~Impl(); // waits for any in-flight preload run before tearing down

    /// @brief Block until the keep-resident preload run of the previous token has retired,
    ///        so its run handle can be reassigned or destroyed.
    void _drain_preload();

    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mv(std::vector<int>& ids, void* payload = nullptr);
    /// @brief Prefill in chunks through all layers at once (gemma4_moe_prefill.hpp)
    buffer<bf16> _prefill_batched(std::vector<int>& ids, void* payload = nullptr);
    std::unique_ptr<gemma4_moe_prefill_context> prefill_ctx;
    /// @brief prefill_ctx, made on first use
    gemma4_moe_prefill_context& _prefill_context();
    /// @brief at load: sets up the batched prefill for a full chunk and runs a short one,
    ///        so the first prompt does not pay the first use of every layer's buffers on
    ///        the prefill xclbins (GEMMA4_MOE_PREWARM=0: skipped)
    void _prewarm();
    /// @brief the batched prefill's matmuls (prefill_overlay.xclbin)
    std::unique_ptr<gemma4_moe_prefill_overlay> prefill_overlay;
    /// @brief the batched prefill's attention (prefill_overlay.xclbin, both layer kinds)
    std::unique_ptr<gemma4_moe_prefill_attention> prefill_attention;

    /// @brief config is_vlm: the image encoder is built and vision_model_weight loaded
    bool is_vlm = false;
    std::unique_ptr<gemma4_moe_vision::Gemma4Moe_ImageEncoder> image_encoder;
    /// @brief encode the images of a prefill payload (gemma4e_multi_modal_payload_t, as the gemma4e frontend fills it)
    /// @return one D row per image soft token of ids, in order; empty without images
    /// @throws if the payload has images but ids do not hold exactly their soft tokens
    std::vector<bf16> _encode_images(const std::vector<int>& ids, void* payload);

    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    void _allocate_checkpoint_buffers();
    int checkpoint();
    int restore();

    kv_row_layout kv_layout() const;
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    /// @brief one flag per layer: global attention (keeps K/V rows) or sliding window (keeps a ring)
    std::vector<bool> attn_mask;
    /// @brief highest row reached since the global rows past the length were last zero
    size_t dirty_rows = 0;

    /// @brief Row of absolute position `idx` in `layer_idx`'s cache: the position itself on
    ///        a global layer, the ring slot on a sliding one.
    size_t _kv_cache_row(int layer_idx, int idx) const;
    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    int get_current_context_length();

    /// @brief RoPE cos/sin of position `idx` into every layer's rope/rms buffer
    void _set_rope_rms_weights(int idx);
    /// @brief all layers once, on the current x (runlist, or app by app under preemption)
    void _run_layers();
    inline bool is_global_layer_idx(int layer_idx) const { return gemma4_moe_is_global_layer(layer_types[layer_idx]); }

    /// @brief token embedding * sqrt(D) into x[0, D); x[D, D_PAD) stays zero
    inline void _process_embedding(int idx){
        vdtype e = this->embedding->forward(idx);
        bf16* dst = this->x.data();
        for (int i = 0; i < D; i++){
            dst[i] = bf16((float)e[i] * embed_scale);
        }
        this->x.sync_to_device();
    }
};
