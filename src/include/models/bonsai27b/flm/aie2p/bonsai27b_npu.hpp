// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai27b_npu.hpp
/// \brief bonsai27b_npu class: Ternary Bonsai 2.5 27B (2-bit PQ2_0 / t2 hybrid DeltaNet + GQA) on AIE2P NPU.
#pragma once

#include <memory>
#include <vector>
#include "causal_lm.hpp"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/hybrid_state.hpp"

class bonsai27b_npu : public causal_lm {
public:
    bonsai27b_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~bonsai27b_npu() override;

    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;
    void set_context_length(int L) override;
    void load_weights(Q4NX& q4nx) override;
    void clear_context() override;
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;
    void update_max_length(uint32_t MAX_L) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

    // hybrid_state_api<bonsai27b_npu> interface for prefix-cache save/restore
    std::unique_ptr<hybrid_engine_state> new_state() const;
    int read_state(hybrid_engine_state& st, int kv_from);
    int write_state(const hybrid_engine_state& st);
    int write_state_kv(const hybrid_engine_state& st);

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a bonsai27b_npu
extern "C" const flm_state_api* bonsai27b_npu_state_api(void* engine);
