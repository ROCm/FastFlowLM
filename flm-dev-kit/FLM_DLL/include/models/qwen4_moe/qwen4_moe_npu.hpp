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
#include <functional>
#include <string>
#include <vector>
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "flm_state_api.h"

/// \brief one image: the frontend's load fills height/width/_data, preprocessing the rest (grid in patches)
typedef struct {
    int height;
    int width;
    int height_resized;
    int width_resized;
    int grid_h;
    int grid_w;
    bytes _data;
} qwen4_moe_image_t;

/// \brief the images of a prompt, in prompt order; _data__processed holds every image's patches back to back
typedef struct {
    std::vector<qwen4_moe_image_t> images;
    std::vector<bf16> _data__processed;
    unsigned int num_images;
} qwen4_moe_image_payload_t;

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
    /// \param payload null, or a qwen4_moe_image_payload_t of the prompt's images: each image_token_id run in ids
    ///        (grid_h * grid_w / 4 of them, in image order) takes the vision tower's rows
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

    // ---- native MTP (blk.40) speculative decoding ---------------------------
    bool supports_speculation() const override;
    std::vector<int> speculate(int last_token, int max_draft) override;
    uint64_t last_speculation_prime_us() const override;

    void set_speculation_stop_tokens(const std::vector<int>& stops);
    void set_speculation_chooser(std::function<int(int row_idx, const float* row_logits, int vocab_size)> fn);
    void set_speculation_sampling(float temperature, int top_k, float top_p, float min_p, uint64_t seed);
    void reset_speculation_stats();
    uint64_t speculation_cycles() const;
    std::string speculation_stats() const;

    // ---- saved states (see flm_state_api.h) --------------------------------
    // The engine holds no copy of its own context: read_state() copies the live one into a caller's state,
    // write_state() puts one back. checkpoint()/restore() keep one private copy, without K/V rows.
    flm_state* new_state();
    int read_state(flm_state* state, int kv_from);
    int write_state(const flm_state* state);
    int write_state_kv(const flm_state* state);

    /// \brief the placeholder token of an image position
    static constexpr int image_token_id = 248056;

    // image preprocessing (config.json vision_config); the frontend and the vision tower read them
    unsigned int QWEN4_MOE_PATCH_SIZE = 0;
    unsigned int QWEN4_MOE_IMAGE_MERGE_SIZE = 0;
    unsigned int QWEN4_MOE_SPATIAL_MERGE_SIZE = 0;
    unsigned int QWEN4_MOE_SHORTEST_EDGE = 0;
    unsigned int QWEN4_MOE_LONGEST_EDGE = 0;
    float QWEN4_MOE_VISION_RESCALE_FACTOR = 0.0f;
    float QWEN4_MOE_VISION_RESCALE_IMAGE_MEAN = 0.0f;
    float QWEN4_MOE_VISION_RESCALE_IMAGE_STD = 0.0f;
    unsigned int QWEN4_MOE_TEMPORAL_PATCH_SIZE = 0;
    unsigned int QWEN4_MOE_MERGE_SIZE = 0;

    inline void load_vision_preprocess_parameters(LM_Config& config) {
        const nlohmann::json& vc = config.sub("vision_config");
        QWEN4_MOE_PATCH_SIZE = vc.value("QWEN4_MOE_PATCH_SIZE", 0);
        QWEN4_MOE_IMAGE_MERGE_SIZE = vc.value("QWEN4_MOE_IMAGE_MERGE_SIZE", 0);
        QWEN4_MOE_SPATIAL_MERGE_SIZE = vc.value("QWEN4_MOE_SPATIAL_MERGE_SIZE", 0);
        QWEN4_MOE_SHORTEST_EDGE = vc.value("QWEN4_MOE_SHORTEST_EDGE", 0);
        QWEN4_MOE_LONGEST_EDGE = vc.value("QWEN4_MOE_LONGEST_EDGE", 0);
        QWEN4_MOE_VISION_RESCALE_FACTOR = vc.value("QWEN4_MOE_VISION_RESCALE_FACTOR", 0.0f);
        QWEN4_MOE_VISION_RESCALE_IMAGE_MEAN = vc.value("QWEN4_MOE_VISION_RESCALE_IMAGE_MEAN", 0.0f);
        QWEN4_MOE_VISION_RESCALE_IMAGE_STD = vc.value("QWEN4_MOE_VISION_RESCALE_IMAGE_STD", 0.0f);
        QWEN4_MOE_TEMPORAL_PATCH_SIZE = vc.value("QWEN4_MOE_TEMPORAL_PATCH_SIZE", 0);
        QWEN4_MOE_MERGE_SIZE = QWEN4_MOE_IMAGE_MERGE_SIZE;
    }

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a qwen4_moe_npu
extern "C" const flm_state_api* qwen4_moe_state_api(void* engine);
