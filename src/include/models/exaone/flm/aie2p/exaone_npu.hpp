// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_npu.hpp
/// \brief EXAONE 3.5 engine: decode on the NPU, Q8_0 weights.
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"

class exaone_npu : public causal_lm {
public:
    /// \param config the configuration
    /// \param npu_instance the npu instance
    /// \param MAX_L context length, raised to the next power of two (at least 4096)
    exaone_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~exaone_npu();

    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;
    void set_context_length(int L) override;
    void load_weights(Q4NX& q4nx) override;
    void clear_context() override;

    /// \brief end of a request: drop the context; after a long one also give the host decoder's K/V and the freed heap back to
    ///        the system. The next request allocates again.
    void release_host_memory();

    buffer<bf16> get_k_cache(int layer_idx, int idx) override;
    buffer<bf16> get_v_cache(int layer_idx, int idx) override;
    void update_max_length(uint32_t MAX_L) override;
    int get_current_context_length() override;
    int checkpoint() override;
    int restore() override;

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

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not an exaone_npu
extern "C" const flm_state_api* exaone_npu_state_api(void* engine);
