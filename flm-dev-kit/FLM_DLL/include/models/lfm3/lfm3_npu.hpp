// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file lfm3_npu.hpp
/// \brief lfm3_npu class
/// \author FastFlowLM Team
/// \date 2026-10-27
/// \note LFM3 (conv + sliding-window + full attention, sandwich norm, per-head attention gate).
///       Stages run on the host unless an NPU stage is enabled (see detail/lfm3_npu/README.md).
#pragma once
#include <functional>
#include <span>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "modules/embedding.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"
#if USEAVX2
#include <immintrin.h>  // For AVX intrinsics
#endif


class lfm3_npu : public causal_lm{
public:
    /// \brief  initialize the lfm3_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    lfm3_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~lfm3_npu();

    /// \brief forward the lfm3_npu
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

    /// \brief Load DSpark weights before prefill.
    void load_dspark(const std::string& package_dir);
    bool supports_speculation() const override;
    uint64_t last_speculation_prime_us() const override;
    using causal_lm::speculate;
    /// \brief Verify a draft block and commit the samples chosen from its target logits.
    /// \note An empty chooser selects argmax. The final returned token is still pending.
    std::vector<int> speculate(int anchor, int max_tokens, std::span<const int> stop_tokens,
                               const std::function<int(int, buffer<bf16>&)>& choose = {});
    /// \brief Run the target's final norm and projection on 8 hidden rows.
    buffer<bf16> run_lm_head_8(const buffer<bf16>& hidden, bool on_npu);
    /// \brief Force and commit up to eight input tokens for verify-layer diagnostics.
    buffer<bf16> verify8_forward(const int* ids, int rows);
    /// \brief Repeat representative verify layers from the same cache state.
    void verify8_hammer(const int* ids, int count);
    /// \brief Generate up to max_tokens after the pending anchor. The final output remains pending.
    std::vector<int> speculate_greedy(int anchor, int max_tokens, int eos_token_id);

    // ---- saved states (see flm_state_api.h) --------------------------------
    // A state holds the K-1 conv history rows of every convolution layer (not rewindable: valid at exactly the length it
    // was read at) and the K/V rows of the attention layers (sliding-window layers keep all rows too: the cache is linear).
    // read_state() copies them out of the live buffers, write_state() puts a state back (and sets the context length),
    // write_state_kv() puts back only the attention rows (an ancestor's head, before a state taken further on is written).
    // Needs the device buffers (an NPU stage on); without a device new_state() returns nullptr and the others -1.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a lfm3_npu
extern "C" const flm_state_api* lfm3_npu_state_api(void* engine);
