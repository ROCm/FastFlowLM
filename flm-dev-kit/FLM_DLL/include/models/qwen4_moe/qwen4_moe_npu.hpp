// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_npu.hpp
/// \brief qwen4_moe_npu class (Qwen4-35B-A3B NPU engine interface)
#pragma once

#include <functional>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "modules/embedding.hpp"
#include "modules/lm_head.hpp"
#include "modules/gemm.hpp"
#include "modules/dequant.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"

typedef struct {
    int height;
    int width;
    int height_resized;
    int width_resized;
    int grid_h;
    int grid_w;
    bytes _data;
} qwen4_moe_image_t;

typedef struct {
    std::vector<qwen4_moe_image_t> images;
    std::vector<bf16> _data__processed;
    unsigned int num_images;
} qwen4_moe_image_payload_t;

class qwen4_moe_npu : public causal_lm {
public:
    qwen4_moe_npu(LM_Config config, npu_xclbin_manager* npu_instance, int MAX_L = 4096);
    ~qwen4_moe_npu();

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

    // Speculative decoding (MTP blk.40 + q4k_mm8 hybrid batch-K verify)
    bool supports_speculation() const override;
    std::vector<int> speculate(int last_token, int max_draft) override;
    uint64_t last_speculation_prime_us() const override;
    void set_stop_tokens(std::vector<int> ids);
    using speculation_chooser_t = std::function<int(int row_idx, const float* logits, int vocab)>;
    void set_speculation_chooser(speculation_chooser_t chooser);
    struct speculation_sampling_params {
        float temperature = 0.0f;
        int top_k = 1;
        float top_p = 1.0f;
        uint64_t seed = 0;
    };
    void set_speculation_sampling(speculation_sampling_params params);
    uint64_t speculation_cycles() const;
    std::string speculation_stats() const;

    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

private:
    struct Impl;
    Impl* _impl;
};

extern "C" const flm_state_api* qwen4_moe_state_api(void* engine);
