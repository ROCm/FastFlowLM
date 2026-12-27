// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __EXAONE_NPU_DETAIL_HPP__
#define __EXAONE_NPU_DETAIL_HPP__
#include <memory>
#include <mutex>
#include <vector>
#include "models/exaone/exaone_npu.hpp"
#include "models/exaone/exaone_npu_sequence.hpp"
#include "exaone_npu_def.hpp"
#include "decoder/exaone_cpu_decoder.hpp"
#include "exaone_prefill.hpp"
#include "utils/kv_rows_state.hpp"

struct exaone_npu::Impl {
    Impl(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L);

    buffer<bf16> forward(int ids);
    /// @brief the prompt runs through the host decoder, its matrix products and attention on the NPU (npu_proj); the K/V rows
    ///        it produces are written into the NPU's striped KV cache, so decoding continues on the NPU
    buffer<bf16> prefill(std::vector<int>& ids);
    /// @brief make the host decoder's own K/V cache hold exactly the first `rows` rows of the NPU cache
    void _sync_cpu_kv_from_npu(int rows);
    /// @brief make the host's writes to K/V rows [from, to) of every layer visible to the NPU (to_device) or the NPU's to the
    ///        host; only those rows, not the whole layer buffer (XRT: byte-range sync of the four planes; HRX: whole buffer)
    void _kv_rows_sync(size_t from, size_t to, bool to_device);
    /// @brief zero K/V rows [from, to) of every layer
    void _kv_rows_zero(size_t from, size_t to);
    void _set_rope_weights(int pos);

    void set_context_length(int L);
    void load_weights(Q4NX& q4nx);
    void update_max_length(uint32_t MAX_L);
    void clear_context();
    void release_host_memory();

    buffer<bf16> get_k_cache(int layer_idx, int idx);
    buffer<bf16> get_v_cache(int layer_idx, int idx);

    int get_current_context_length() const { return current_context_length; }
    int checkpoint();
    int restore();

    /// @brief saved states (see flm_state_api.h)
    kv_row_layout kv_layout() const;
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

    LM_Config config;
    npu_xclbin_manager* npu;
    exaone_desc desc;
    uint32_t MAX_L = 0;

    /// @brief held by every call that runs the NPU
    std::mutex npu_mu;
    /// @brief the host decoder (created in load_weights, it maps the same model.q4nx); also serves the embedding rows
    std::unique_ptr<exaone_cpu::decoder> cpu_decoder;
    /// @brief logits of the last prompt token, in plain host memory. NOT the NPU's `logits` buffer: writing that one from the
    ///        host leaves dirty cache lines that are written back over the NPU's output at the next sync_from_device()
    buffer<bf16> prefill_logits;

    npu_app_manager* layer_app_manager = nullptr;
    npu_app layer;
    /// @brief writes the per-token RTPs once, ahead of the layer runs
    npu_app set_layer_rtp;
    npu_app lm_head;
    std::unique_ptr<exaone_npu_sequence> sequence;

    std::vector<buffer<u8>> proj_weights;
    std::vector<buffer<bf16>> rms_weights;
    std::vector<buffer<bf16>> rope_weights;
    std::vector<buffer<bf16>> kv_caches;
    /// @brief the prompt's matrix products and attention (null with EXAONE_CPU_PREFILL=1: all on the host)
    std::unique_ptr<exaone_prefill::npu_projections> npu_proj;
    buffer<bf16> x;
    buffer<u8> lm_head_weights;
    buffer<bf16> final_rms_weight;
    buffer<bf16> logits;
    buffer<bf16> logits_valid;

    flm_rt::runlist layers_run;
    flm_rt::run lm_head_run;

    int current_context_length = 0;
    /// @brief highest context length reached since the K/V rows past it were last zero (see kv_rows_zero)
    size_t dirty_rows = 0;
    /// @brief context length the host decoder's K/V cache is valid for (NPU decode steps do not update it)
    int cpu_kv_length = 0;
    bool is_checkpoint_valid = false;
    int checkpoint_context_length = 0;
};

#endif
