// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_npu.hpp
/// \brief gemma4_moe_npu class: the Gemma 4 mixture of experts text backbone
///        (Gemma-4-26B-A4B-it) on layer.xclbin + lm_head.xclbin
/// \author FastFlowLM Team
/// \date 2026-12-15
/// \note Every layer runs sliding window (or, every sixth, global) attention, a dense
///       GELU MLP and a routed MoE of 128 experts, top 8, all on the NPU: the router
///       core picks the experts and starts their weight streams itself.
#pragma once
#include <utility>
#include <vector>
#include "typedef.hpp"
#include "lm_config.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include "tensor_2d.hpp"
#include "utils/utils.hpp"
#include "causal_lm.hpp"
#include "utils/hybrid_state.hpp"

constexpr int GEMMA4_MOE_IS_GLOBAL_MASK = 0x00000001;

typedef enum :int {
    gemma4_moe_swa_layer = 0,
    gemma4_moe_global_layer = GEMMA4_MOE_IS_GLOBAL_MASK,
    gemma4_moe_total_layer_types = 2
} gemma4_moe_layer_type_t;

inline bool gemma4_moe_is_swa_layer(gemma4_moe_layer_type_t layer) {
    return (layer & GEMMA4_MOE_IS_GLOBAL_MASK) == 0;
}

inline bool gemma4_moe_is_global_layer(gemma4_moe_layer_type_t layer) {
    return (layer & GEMMA4_MOE_IS_GLOBAL_MASK) != 0;
}

/// \brief the images of one prefill, laid out as gemma4e_image_payload_t (the gemma4e image
///        preprocessing fills it unchanged)
typedef struct {
    std::vector<std::pair<int, int>> image_patch__element_per_patch; // [num_images][num_patches, values per patch]
    std::vector<uint32_t> valid_patch_size_per_image;               // [num_images] unpadded patches per image
    std::vector<std::vector<bf16>> pixel_values;                    // [num_images][num_patches * ps * ps * 3] (channel innermost), rescaled to [0, 1]
    std::vector<std::vector<int>> image_grid_pairs_per_image;       // [num_images][num_patches][x, y], (-1, -1) = padding
    std::vector<unsigned int> num_soft_tokens_per_image;            // [num_images] image tokens in the prompt
    unsigned int num_images;
} gemma4_moe_image_payload_t;

/// \brief audio is not supported by this model: the layout of gemma4e_audio_payload_t, num_audios must be 0
struct gemma4_moe_audio_payload_t {
    std::vector<std::vector<bf16>> mel_spectrograms;
    std::vector<int> mel_spectrogram_frames_per_audio;
    std::vector<int> mel_spectrogram_bins_per_audio;
    unsigned int num_audios = 0;
    std::vector<unsigned int> num_soft_tokens_per_audio;
};

/// \brief prefill(ids, payload) takes a pointer to this; ids carry num_soft_tokens_per_image[i]
///        image tokens (258880) per image, in order, between <boi> and <eoi>
typedef struct {
    gemma4_moe_image_payload_t image_payload;
    gemma4_moe_audio_payload_t audio_payload;
} gemma4_moe_multi_modal_payload_t;

class gemma4_moe_npu : public causal_lm{
public:
    /// \brief  initialize the gemma4_moe_npu
    /// \param config the configuration
    /// \param npu_instance the npu instance
    gemma4_moe_npu(LM_Config config, npu_xclbin_manager *npu_instance, int MAX_L = 4096);
    ~gemma4_moe_npu();

    /// \brief decode one token
    /// \param ids the token id
    /// \return the logits
    buffer<bf16> forward(int ids) override;
    buffer<bf16> prefill(std::vector<int>& ids, void* payload = nullptr) override;

    /// \brief set the context length
    /// \param L the context length
    void set_context_length(int L) override;

    /// \brief load the weights
    /// \param q4nx the q4nx
    void load_weights(Q4NX& q4nx) override;

    /// \brief clear the context
    void clear_context() override;

    /// \brief get the k cache
    /// \param layer_idx the layer index
    /// \param idx the position
    /// \return the k cache row
    buffer<bf16> get_k_cache(int layer_idx, int idx) override;

    /// \brief get the v cache
    /// \param layer_idx the layer index
    /// \param idx the position
    /// \return the v cache row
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
    // A state holds the sliding-window ring of every sliding layer (valid at exactly the length it was read at: a
    // ring cannot be rewound) and the K/V rows of the global layers, as gemma4_12b_npu's do.
    std::unique_ptr<hybrid_engine_state> new_state();
    int read_state(hybrid_engine_state& state, int kv_from);
    int write_state(const hybrid_engine_state& state);
    int write_state_kv(const hybrid_engine_state& state);

    // ---- image preprocessing parameters (config.json vision_config), named as gemma4e_npu's so the
    // gemma4e frontend preprocessing reads them unchanged; set by the constructor when is_vlm
    unsigned int GEMMA4E_VISION_MAX_POSITION_EMBEDDINGS = 0;
    unsigned int GEMMA4E_VISION_NUM_HIDDEN_LAYERS = 0;
    unsigned int GEMMA4E_VISION_NUM_ATTENTION_HEADS = 0;
    unsigned int GEMMA4E_VISION_HIDDEN_SIZE = 0;
    unsigned int GEMMA4E_VISION_INTERMEDIATE_SIZE = 0;
    unsigned int GEMMA4E_VISION_HEAD_DIM = 0;
    unsigned int GEMMA4E_VISION_PATCH_SIZE = 0;
    float GEMMA4E_ROPE_THETA = 0.0f;
    unsigned int GEMMA4E_POOLING_KERNEL_SIZE = 0;
    unsigned int GEMMA4E_POSITION_EMBEDDING_SIZE = 0;
    unsigned int GEMMA4E_VISION_IMAGE_OUTPUT_SIZE = 0;
    float GEMMA4E_VISION_RESCALE_FACTOR = 0.0f;
    float GEMMA4E_VISION_IMAGE_MEAN = 0.0f;
    float GEMMA4E_VISION_IMAGE_STD = 0.0f;
    bool GEMMA4E_VISION_STANDARDIZE = false;     // std_bias / std_scale after the pooler
    bool GEMMA4E_VISION_CLIPPED_LINEARS = false; // input / output clamps around the linears

    // no audio tower: these stay 0 (they exist so the gemma4e config reader compiles for this engine)
    int Gemma4E_Audio_resample_rate = 0;
    unsigned int Gemma4E_Audio_conv2d_kernel_size = 0;
    unsigned int Gemma4E_Audio_conv2d_Stride = 0;
    unsigned int Gemma4e_Audio_conv2d_Padding = 0;

    /// \brief read the vision_config keys above from config
    inline void load_vision_preprocess_parameters(LM_Config& config){
        const nlohmann::json& vc = config.sub("vision_config");
        GEMMA4E_VISION_MAX_POSITION_EMBEDDINGS = vc.value("GEMMA4E_VISION_MAX_POSITION_EMBEDDINGS", 0u);
        GEMMA4E_VISION_NUM_HIDDEN_LAYERS   = vc.value("GEMMA4E_VISION_NUM_HIDDEN_LAYERS", 0u);
        GEMMA4E_VISION_NUM_ATTENTION_HEADS = vc.value("GEMMA4E_VISION_NUM_ATTENTION_HEADS", 0u);
        GEMMA4E_VISION_HIDDEN_SIZE         = vc.value("GEMMA4E_VISION_HIDDEN_SIZE", 0u);
        GEMMA4E_VISION_INTERMEDIATE_SIZE   = vc.value("GEMMA4E_VISION_INTERMEDIATE_SIZE", 0u);
        GEMMA4E_VISION_HEAD_DIM            = vc.value("GEMMA4E_VISION_HEAD_DIM", 0u);
        GEMMA4E_VISION_PATCH_SIZE          = vc.value("GEMMA4E_VISION_PATCH_SIZE", 0u);
        GEMMA4E_ROPE_THETA                 = vc.value("GEMMA4E_ROPE_THETA", 100.0f);
        GEMMA4E_POOLING_KERNEL_SIZE        = vc.value("GEMMA4E_POOLING_KERNEL_SIZE", 0u);
        GEMMA4E_POSITION_EMBEDDING_SIZE    = vc.value("GEMMA4E_POSITION_EMBEDDING_SIZE", 0u);
        GEMMA4E_VISION_IMAGE_OUTPUT_SIZE   = vc.value("GEMMA4E_VISION_IMAGE_OUTPUT_SIZE", 0u);
        GEMMA4E_VISION_RESCALE_FACTOR      = vc.value("GEMMA4E_VISION_RESCALE_FACTOR", 1.0f / 255.0f);
        GEMMA4E_VISION_IMAGE_MEAN          = vc.value("GEMMA4E_VISION_IMAGE_MEAN", 0.0f);
        GEMMA4E_VISION_IMAGE_STD           = vc.value("GEMMA4E_VISION_IMAGE_STD", 1.0f);
        GEMMA4E_VISION_STANDARDIZE         = vc.value("GEMMA4E_VISION_STANDARDIZE", true);
        GEMMA4E_VISION_CLIPPED_LINEARS     = vc.value("GEMMA4E_VISION_CLIPPED_LINEARS", false);
    }

private:
    struct Impl;
    Impl* _impl;
};

/// \brief the saved-state table of this engine (flm_state_api.h); nullptr if `engine` is not a gemma4_moe_npu
extern "C" const flm_state_api* gemma4_moe_npu_state_api(void* engine);
