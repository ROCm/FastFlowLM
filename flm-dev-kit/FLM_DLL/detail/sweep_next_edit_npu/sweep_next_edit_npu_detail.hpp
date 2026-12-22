// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SWEEP_NEXT_EDIT_NPU_DETAIL_HPP__
#define __SWEEP_NEXT_EDIT_NPU_DETAIL_HPP__
#include "models/sweep_next_edit/sweep_next_edit_npu.hpp"
#include "sweep_next_edit_model_def.hpp"
#include "sweep_next_edit_prefill.hpp"
#include "sweep_next_edit_check.hpp"
#include "utils/kv_rows_state.hpp"

struct sweep_next_edit_npu::Impl{

    static constexpr int LC = 16;
    /// @brief shorter prompts go through the decode layer one token at a time
    static constexpr int MM_PREFILL_MIN_TOKENS = 16;
    /// @brief  initialize the sweep_next_edit_npu
    /// @param config
    /// @param npu_instance
    Impl(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~Impl();

    /// @brief forward the sweep_next_edit_npu
    buffer<bf16> forward(int ids);
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr);
    buffer<bf16> _prefill_with_mv(std::vector<int>& ids);
    buffer<bf16> _prefill_with_mm(std::vector<int>& ids);

    /// @brief speculative decoding: the 9-row check pass (sweep_next_edit_check.hpp)
    bool supports_speculation() const;
    bool speculation_fits() const;
    float speculation_break_even() const;
    const bf16* check_rows(const std::vector<int>& ids, size_t& row_stride);

    void set_context_length(int L);
    /// @brief the decode runlist and RoPE weights for the current length (set_context_length() right after a check
    ///        pass leaves them stale: the next pass does not need them, the next forward() builds them)
    void _build_decode(int L);
    void _ensure_decode();
    bool after_check = false;
    bool decode_stale = false;
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);
    buffer<bf16> get_logits(buffer<bf16>& x);

    int get_current_context_length();
    int checkpoint();
    int restore();
    void _allocate_checkpoint_buffers();

    /// @brief saved states (see flm_state_api.h)
    kv_row_layout kv_layout() const;
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    bool is_checkpoint_valid;
    int checkpoint_context_length;
    std::vector<buffer<bf16>> kv_checkpoint;

    size_t K03_offset;
    size_t K47_offset;
    size_t V03_offset;
    size_t V47_offset;

    LM_Config config;
    npu_xclbin_manager *npu;

    /// @brief model dimensions, weight descriptors and weight loading
    sweep_next_edit_desc desc;
    /// @brief everything the batched prefill path needs
    std::unique_ptr<sweep_next_edit_prefill_context> pctx;
    /// @brief the check pass; not ready (plain decoding only) without its switches, with preemption, on HRX
    std::unique_ptr<sweep_next_edit_check> check;

    void _set_rope_rms_weights(int idx);

    /// @brief decoding path: one xclbin runs a whole layer
    npu_app_manager* layer_app_manager;
    npu_app layer;
    /// @brief writes the per-token RTPs once, ahead of the layer runs
    npu_app set_layer_rtp;
    npu_app lm_head;

    std::unique_ptr<sweep_next_edit_npu_sequence> sequence;
    uint32_t MAX_L;

    std::vector<buffer<bf16>> rms_weights;
    /// @brief per layer: cos/sin and k_shift (rewritten every token), then bq and bv
    std::vector<buffer<bf16>> rope_rms_weights;
    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> kv_caches;

    buffer<bf16> x;
    std::unique_ptr<Embedding> embedding;

    buffer<bf16> final_rms_weight;
    buffer<bf16> logits;
    buffer<bf16> logits_valid;
    buffer<u8> lm_head_weights;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;
    int current_context_length;
    /// @brief highest context length reached since the K/V rows past it were last zero (see kv_rows_zero)
    size_t dirty_rows = 0;
};

#endif
