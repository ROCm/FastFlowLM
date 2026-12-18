// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file flint_npu.hpp
/// \brief flint_npu class
/// \author FastFlowLM Team
/// \date 2026-12-16
/// \note The engine for Flint 1.1 (40B-A2.5B): 49 layers, layers 0 and 1 dense
///       (6144 wide), the rest MoE (256 experts of 512, top 6, sigmoid router, +
///       a 1024-wide shared expert); attention with learned sinks, QK norms, a
///       513-token sliding window on most layers and no RoPE on the full ones.
///       Q4_K body, Q8_0 lm_head. Text only. Decode runs on three bitstreams
///       (dense_layer / moe_layer / lm_head .xclbin); prefill runs prompt chunks
///       batched on prefill_overlay.xclbin.
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "modules/embedding.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"


class flint_npu : public causal_lm{
public:
    /// \brief  initialize the flint_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    /// \param MAX_L KV cache length in tokens; rounded up to a power of two in
    ///        [4096, 131072]
    flint_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 16384);
    ~flint_npu();

    /// \brief decode one token
    /// \param ids the token
    /// \return the logits (vocab_size)
    buffer<bf16> forward(int ids) override;

    /// \brief run the prompt into the KV cache
    /// \return the logits of the last prompt token
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights
    /// \param q4nx the q4nx
    void load_weights(Q4NX& q4nx) override;

    /// \brief clear the context
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the layer index
    /// \param idx the token index
    /// \return K of that token, all KV heads in head order
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the layer index
    /// \param idx the token index
    /// \return V of that token, all KV heads in head order
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief grow the KV caches, keeping the conversation
    /// \param MAX_L the max length
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    /// \return the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    // ---- saved states (see flm_state_api.h) --------------------------------
    // The engine holds no copy of its own context: read_state() copies the live K/V
    // rows into a caller's state, write_state() puts one back. How many states exist
    // and which one is used is the caller's business (PrefixSlotCache).
    // checkpoint()/restore() keep the legacy single-checkpoint path, which is only a
    // remembered context length.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a flint_npu
extern "C" const flm_state_api* flint_npu_state_api(void* engine);
