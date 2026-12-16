// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_gemma4_moe.cpp
/// \brief Gemma4_Moe: the Gemma4e wrapper over the gemma4_moe_npu engine (Gemma-4-26B-A4B-it)
/// \author FastFlowLM Team
/// \date 2026-12-15
#include "AutoModel/modeling_gemma4_moe.hpp"
#include "models/gemma4_moe/flm/aie2p/gemma4_moe_npu.hpp"

#include <stdexcept>

gemma4e_engine_config_t Gemma4_Moe::engine_config() const {
    if (dynamic_cast<gemma4_moe_npu*>(this->lm_engine) == nullptr) {
        throw std::runtime_error(
            "engine_config() was called on a Gemma4_Moe wrapper whose engine is not gemma4_moe_npu -- "
            "the vision path is not available on this backend");
    }
    if (!this->lm_config) {
        throw std::runtime_error("engine_config(): Gemma4_Moe has no config.json loaded");
    }
    // The gemma4e engines read the same GEMMA4E_* keys out of vision_config (load_vision_preprocess_parameters);
    // the 26B package ships the HF names, so those are the fallback.
    const nlohmann::json& vc = this->lm_config->sub("vision_config");
    gemma4e_engine_config_t cfg{};
    cfg.GEMMA4E_VISION_PATCH_SIZE = vc.value("GEMMA4E_VISION_PATCH_SIZE", vc.value("patch_size", 0u));
    cfg.GEMMA4E_POOLING_KERNEL_SIZE = vc.value("GEMMA4E_POOLING_KERNEL_SIZE", vc.value("pooling_kernel_size", 0u));
    cfg.GEMMA4E_VISION_RESCALE_FACTOR = vc.value("GEMMA4E_VISION_RESCALE_FACTOR", 1.0f / 255.0f);
    cfg.GEMMA4E_VISION_IMAGE_MEAN = vc.value("GEMMA4E_VISION_IMAGE_MEAN", 0.0f);
    cfg.GEMMA4E_VISION_IMAGE_STD = vc.value("GEMMA4E_VISION_IMAGE_STD", 1.0f);
    // No audio tower: the catalog entry has asr false, so insert() refuses audio before these are read.
    cfg.Gemma4E_Audio_resample_rate = 0;
    cfg.Gemma4E_Audio_conv2d_kernel_size = 0;
    cfg.Gemma4E_Audio_conv2d_Stride = 0;
    cfg.Gemma4e_Audio_conv2d_Padding = 0;
    if (cfg.GEMMA4E_VISION_PATCH_SIZE == 0 || cfg.GEMMA4E_POOLING_KERNEL_SIZE == 0) {
        throw std::runtime_error(
            "engine_config(): config.json vision_config has no patch_size / pooling_kernel_size -- "
            "this Gemma4_Moe package cannot take images");
    }
    return cfg;
}

const flm_state_api* Gemma4_Moe::engine_state_api() const {
    return gemma4_moe_npu_state_api(this->lm_engine);
}
