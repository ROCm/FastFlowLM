// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file sweep_next_edit_npu.hpp
/// \brief sweep_next_edit_npu class
/// \author FastFlowLM Team
/// \date 2026-01-23
/// \version 0.9.28
/// \note This is a header file for the sweep_next_edit_npu class
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "models/sweep_next_edit/sweep_next_edit_npu_sequence.hpp"
#include "modules/embedding.hpp"
#include "modules/lm_head.hpp"
#include "modules/gemm.hpp"
#include "modules/dequant.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"
#if USEAVX2
#include <immintrin.h>  // For AVX intrinsics
#endif


class sweep_next_edit_npu : public causal_lm{
public:
    /// \brief  initialize the sweep_next_edit_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    sweep_next_edit_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~sweep_next_edit_npu();

    /// \brief forward the sweep_next_edit_npu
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

    /// \brief speculative decoding (greedy, exact): a check pass runs speculation_rows() tokens (the last sampled one,
    ///        then guesses) at the current context length L0 in one window and gives each row's logits, byte for byte
    ///        the ones decode would give at that position. The pass writes the K/V rows of all its tokens and does not
    ///        move the context length: the caller keeps the rows up to the first guess the sampler would not have
    ///        picked and calls set_context_length(L0 + kept). Fewer ids than speculation_rows() repeat the last one.
    /// \return false without the check pass: its switches did not load (sne_check.switches, SNE_CHECK_NO_SWITCH=1),
    ///         preemption, HRX
    bool supports_speculation();
    /// \brief a check pass fits at the current length: its keys stay within MAX_L (it never grows the cache)
    bool speculation_fits();
    int speculation_rows();
    /// \brief the time of a check pass in decode steps at the current length: a pass pays when it keeps more tokens
    float speculation_break_even();
    /// \brief one check pass over ids; row t of the logits (vocab_size bf16) starts at the result + t * row_stride
    const bf16* check_rows(const std::vector<int>& ids, size_t& row_stride);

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

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a sweep_next_edit_npu
extern "C" const flm_state_api* sweep_next_edit_npu_state_api(void* engine);

