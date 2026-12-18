// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_rerank_npu.hpp
/// \brief qwen3_rerank_npu class
/// \author FastFlowLM Team
/// \date 2026-01-23
/// \version 0.9.28
/// \note This is a header file for the qwen3_rerank_npu class
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/qwen3_rerank/qwen3_rerank_npu_sequence.hpp"
#include "modules/embedding.hpp"
#include "modules/lm_head.hpp"
#include "modules/gemm.hpp"
#include "modules/dequant.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include <vector>
#include "utils/hybrid_state.hpp"
#if USEAVX2
#include <immintrin.h>  // For AVX intrinsics
#endif


class qwen3_rerank_npu : public causal_lm{
public:
    /// \brief  initialize the qwen3_rerank_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    qwen3_rerank_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~qwen3_rerank_npu();

    /// \brief forward the qwen3_rerank_npu
    /// \param ids the ids
    /// \return the output tensor
    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights
    /// \param q4nx the q4nx
    void load_weights(Q4NX& q4nx) override;

    /// \brief update the max length
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the layer index
    /// \param idx the index
    /// \return the k cache
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the layer index
    /// \param idx the index
    /// \return the v cache
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;

    /// \brief update the max length
    /// \param MAX_L the max length
    void update_max_length(uint32_t MAX_L) override;

    /// \brief get the current context length
    /// \return the current context length
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    /// \brief true when prefill_batch() can run (the K1 prefill is on; FLM_RERANK_NO_K1=1 turns it off)
    bool batch_ready() const;

    /// \brief K2: scores several prompts in one weight pass, each as if prefilled alone right after the context
    /// \param shared tokens appended to the context first, in the same pass (may be empty)
    /// \param prompts the prompts; each continues the context plus `shared`, none sees another
    /// \param pick the vocabulary ids to return
    /// \return per prompt, the logits of `pick` at its last token
    /// \note Each prompt gets the attention call a prefill of it alone would make, in the order given: keys of an earlier,
    ///       longer prompt stay in the cache rows after a later prompt's end, so give the prompts shortest first.
    ///       The context ends at its old length plus shared.size(), as restore() to a checkpoint there would leave it.
    std::vector<std::vector<float>> prefill_batch(const std::vector<int>& shared, const std::vector<std::vector<int>>& prompts,
                                                  const std::vector<int>& pick);

    // ---- saved states (see flm_state_api.h) --------------------------------
    // The engine keeps no copy of its own context: read_state() copies the live K/V rows into a caller's
    // state, write_state() puts one back (and sets the context length), write_state_kv() puts back only the rows.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a qwen3_rerank_npu
extern "C" const flm_state_api* qwen3_rerank_npu_state_api(void* engine);

