// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file qwen3vl_npu.hpp
/// \brief qwen3vl_npu class
/// \author FastFlowLM Team
/// \date 2026-01-23
/// \version 0.9.28
/// \note This is a header file for the qwen3vl_npu class
#pragma once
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
#if USEAVX2
#include <immintrin.h>  // For AVX intrinsics
#endif

// #define QWEN3_5_VL_4B 1

// #ifdef QWEN3_5_VL_4B


    // constexpr unsigned int QWEN3_5_PATCH_SIZE = 16;
    // constexpr unsigned int QWEN3_5_IMAGE_MERGE_SIZE=2;
    // constexpr unsigned int QWEN3_5_SPATIAL_MERGE_SIZE=2;
    // constexpr unsigned int QWEN3_5_SHORTEST_EDGE = 65536;
    // constexpr unsigned int QWEN3_5_LONGEST_EDGE = 16777216;
    // constexpr float QWEN3_5_VISION_RESCALE_FACTOR = 0.00392156862745098;
    // constexpr float QWEN3_5_VISION_RESCALE_IMAGE_MEAN = 0.5f;
    // constexpr float QWEN3_5_VISION_RESCALE_IMAGE_STD = 0.5f;
    // constexpr unsigned int QWEN3_5_TEMPORAL_PATCH_SIZE = 2;
    // constexpr unsigned int QWEN3_5_MERGE_SIZE = QWEN3_5_IMAGE_MERGE_SIZE;


    

// #endif

typedef struct {
    int height;
    int width;
    int height_resized;  // assigned by image preprocessing
    int width_resized;
    int grid_h;
    int grid_w;

    bytes _data;

} qwen3_5vl_image_t;



typedef struct {
    std::vector<qwen3_5vl_image_t> images;
    std::vector<bf16> _data__processed;    
    unsigned int num_images;
}qwen3_5vl_image_payload_t;



class qwen3_5vl_npu : public causal_lm{
public:
    /// \brief  initialize the qwen3vl_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    qwen3_5vl_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~qwen3_5vl_npu();

    /// \brief forward the qwen3vl_npu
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

    // ---- saved states (see flm_state_api.h) --------------------------------
    // The engine holds no copy of its own context: read_state() copies the live one into a caller's
    // state, write_state() puts one back. checkpoint()/restore() keep one private copy for the legacy
    // single-checkpoint path.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);
    // parameters for vision process in qwen3.5 vl

    unsigned int QWEN3_5_PATCH_SIZE;
    unsigned int QWEN3_5_IMAGE_MERGE_SIZE;
    unsigned int QWEN3_5_SPATIAL_MERGE_SIZE;
    unsigned int QWEN3_5_SHORTEST_EDGE;
    unsigned int QWEN3_5_LONGEST_EDGE;
    float QWEN3_5_VISION_RESCALE_FACTOR;
    float QWEN3_5_VISION_RESCALE_IMAGE_MEAN;
    float QWEN3_5_VISION_RESCALE_IMAGE_STD;
    unsigned int QWEN3_5_TEMPORAL_PATCH_SIZE;
    unsigned int QWEN3_5_MERGE_SIZE;


    inline void load_vision_preprocess_parameters(LM_Config& config){
        // Note: this should be called by Impl:: constructor
        const nlohmann::json& vc = config.sub("vision_config");
        QWEN3_5_PATCH_SIZE  = vc.value("QWEN3_5_PATCH_SIZE", -1);
        QWEN3_5_IMAGE_MERGE_SIZE = vc.value("QWEN3_5_IMAGE_MERGE_SIZE", -1);
        QWEN3_5_SPATIAL_MERGE_SIZE = vc.value("QWEN3_5_SPATIAL_MERGE_SIZE", -1);
        QWEN3_5_SHORTEST_EDGE = vc.value("QWEN3_5_SHORTEST_EDGE", -1);
        QWEN3_5_LONGEST_EDGE = vc.value("QWEN3_5_LONGEST_EDGE", -1);
        QWEN3_5_VISION_RESCALE_FACTOR = vc.value("QWEN3_5_VISION_RESCALE_FACTOR", -1.0f);
        QWEN3_5_VISION_RESCALE_IMAGE_MEAN = vc.value("QWEN3_5_VISION_RESCALE_IMAGE_MEAN", -1.0f);
        QWEN3_5_VISION_RESCALE_IMAGE_STD = vc.value("QWEN3_5_VISION_RESCALE_IMAGE_STD", -1.0f);
        QWEN3_5_TEMPORAL_PATCH_SIZE = vc.value("QWEN3_5_TEMPORAL_PATCH_SIZE", -1);

        QWEN3_5_MERGE_SIZE = QWEN3_5_IMAGE_MERGE_SIZE;

    }

    // ---- speculative decoding (qwen3.5-dflash2): a DFlash2 drafter + an 8-row verify on the NPU ----
    bool supports_speculation() const override;
    /// @brief whether a verify pass can run at this context length; past it every speculate() declines
    bool speculation_fits(int context_length) const;
    std::vector<int> speculate(int last_token, int max_draft) override;
    uint64_t last_speculation_prime_us() const override;
    void set_stop_tokens(const std::vector<int>& ids);
    /// @brief row j's token from its logits (sampling); unset: the argmax
    void set_speculation_chooser(std::function<int(int, const float*, int)> chooser);
    double mean_accepted_length() const;
    double draft_hit_rate() const;
    uint64_t speculation_cycles() const;
    std::string speculation_stats() const;
    void report_speculation_stats() const;
    std::string speculation_timing() const;
    double speculation_phase_fraction() const;
    /// @brief the last cycle's verify logits, [rows][vocab]
    const float* last_speculation_logits(int& rows, int& vocab) const;
    void reset_speculation_stats();
private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a qwen3_5vl_npu
extern "C" const flm_state_api* qwen3_5vl_state_api(void* engine);
