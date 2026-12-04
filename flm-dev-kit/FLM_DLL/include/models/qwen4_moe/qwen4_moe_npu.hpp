// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.hpp
/// \brief qwen4_moe_npu class
/// \author FastFlowLM Team
/// \date 2026-12-04
/// \note The engine for Qwen4-35B-A3B (qwen4exp), text: 40 layers (3 gated delta net : 1 gated attention), four
///       hyper-connection residual streams mixed around every sublayer, 256-expert top-8 MoE + gated shared expert,
///       an n-gram embedding table (memory-mapped from its own file) added in layer 1, sparse attention past 2051
///       tokens. Q4_K routed experts, Q8_0 for every other matrix.
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"

class qwen4_moe_npu : public causal_lm {
public:
    /// \brief  initialize the qwen4_moe_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    /// \param MAX_L context length in tokens
    qwen4_moe_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 131072);
    ~qwen4_moe_npu();
    qwen4_moe_npu(const qwen4_moe_npu&) = delete;
    qwen4_moe_npu& operator=(const qwen4_moe_npu&) = delete;

    /// \brief decode one token
    /// \param ids the token
    /// \return the logits (vocab_size)
    buffer<bf16> forward(int ids) override;

    /// \brief run the prompt into the caches
    /// \return the logits of the last prompt token
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights: model.q4nx is mapped in place, the n-gram table beside it (q4nx is not read)
    void load_weights(Q4NX& q4nx) override;

    /// \brief clear the context
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the full-attention layer slot (0-9: layers 3, 7, ..., 39)
    /// \param idx the token index
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief resize the caches, keeping the conversation
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    /// \brief the placeholder token of an image position
    static constexpr int image_token_id = 248056;

private:
    struct Impl;
    Impl* _impl;
};
