// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu.hpp
/// \brief bonsai_npu class
/// \note The engine for Bonsai-8B: the Qwen3-8B shape with every linear weight, the embedding and
///       the lm_head in 1 bit (GGUF Q1_0), and YaRN rope. Decode runs on the NPU (layer.xclbin), and so
///       do the prefill matmuls and attention (prefill_overlay.xclbin; prefill_mm.xclbin and
///       prefill_attn.xclbin when the overlay is off). The rest of the prefill runs on the host.
#pragma once
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "causal_lm.hpp"

class bonsai_npu : public causal_lm {
public:
    bonsai_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~bonsai_npu();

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

    /// @brief true when decode and lm_head run on the NPU (BONSAI_HOST=1 runs all on the host)
    bool decode_on_npu() const;
    /// @brief host-side time of the decode tokens so far, in microseconds: before submit, waiting
    ///        on the array, after it; and the token count (for the engine vs bench gap)
    void decode_profile(double& before_us, double& wait_us, double& after_us, long& tokens) const;
    void reset_decode_profile();

private:
    struct Impl;
    Impl* _impl;
};
