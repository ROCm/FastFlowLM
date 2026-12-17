// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_npu.hpp
/// \brief gemma4_moe_npu class: the Gemma 4 mixture of experts text backbone
///        (Gemma-4-26B-A4B-it) on layer.xclbin + lm_head.xclbin
/// \author FastFlowLM Team
/// \date 2026-12-15
/// \note Every layer runs sliding window (or, every sixth, global) attention, a dense
///       GELU MLP and a routed MoE of 128 experts, top 8, all on the NPU: the router
///       core picks the experts and starts their weight streams itself.
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"

constexpr int GEMMA4_MOE_IS_GLOBAL_MASK = 0x00000001;

typedef enum :int {
    gemma4_moe_swa_layer = 0,
    gemma4_moe_global_layer = GEMMA4_MOE_IS_GLOBAL_MASK,
    gemma4_moe_total_layer_types = 2
} gemma4_moe_layer_type_t;

inline bool gemma4_moe_is_swa_layer(gemma4_moe_layer_type_t layer) {
    return (layer & GEMMA4_MOE_IS_GLOBAL_MASK) == 0;
}

inline bool gemma4_moe_is_global_layer(gemma4_moe_layer_type_t layer) {
    return (layer & GEMMA4_MOE_IS_GLOBAL_MASK) != 0;
}

class gemma4_moe_npu : public causal_lm{
public:
    /// \brief  initialize the gemma4_moe_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    gemma4_moe_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~gemma4_moe_npu();

    /// \brief decode one token
    /// \param ids the token id
    /// \return the logits
    buffer<bf16> forward(int ids) override;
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
    /// \param idx the position
    /// \return the k cache row
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the layer index
    /// \param idx the position
    /// \return the v cache row
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief update the max length
    /// \param MAX_L the max length
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    /// \return the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    // ---- saved states (see flm_state_api.h) --------------------------------
    // A state holds the sliding-window ring of every sliding layer (valid at exactly the length it was read at: a
    // ring cannot be rewound) and the K/V rows of the global layers, as gemma4_12b_npu's do.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a gemma4_moe_npu
extern "C" const flm_state_api* gemma4_moe_npu_state_api(void* engine);
