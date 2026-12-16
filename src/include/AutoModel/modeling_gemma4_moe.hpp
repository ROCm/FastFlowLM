// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file modeling_gemma4_moe.hpp
/// \brief Gemma4_Moe: the Gemma4e wrapper backed by the gemma4_moe_npu engine (Gemma-4-26B-A4B-it)
/// \author FastFlowLM Team
/// \date 2026-12-15
/// \note Same tokenizer, chat template, tool and thinking handling, image token layout and payload as Gemma4e;
///       only the engine behind it differs. The image preprocessing constants are read from the package's
///       config.json (vision_config) rather than from the engine, and the saved-state table comes from
///       gemma4_moe_npu_state_api. The model has no audio tower: its catalog entry has asr false, so
///       Gemma4e::insert refuses audio with a 400 before the engine is reached.
#pragma once
#include "AutoModel/modeling_gemma4e.hpp"

/************              Gemma4_Moe            **************/
class Gemma4_Moe : public Gemma4e {
protected:
    /// \brief the image preprocessing constants from config.json vision_config
    /// \note  GEMMA4E_* keys win (the names gemma4e packages use); otherwise the HF keys patch_size and
    ///        pooling_kernel_size, with rescale 1/255, mean 0 and std 1 (the HF image_processor of this model).
    ///        Throws if the engine is not gemma4_moe_npu: it never reinterprets another engine.
    gemma4e_engine_config_t engine_config() const override;

    /// \brief gemma4_moe_npu's saved-state table (nullptr if the engine is another type: the cache stays off)
    const flm_state_api* engine_state_api() const override;

public:
    Gemma4_Moe(flm_rt::device* npu_device_inst) : Gemma4e(npu_device_inst) {}
};
