// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_host_parts.hpp
/// \brief Host versions of the talker and the code predictor (the reference / fallback path, fp32 math).
#pragma once
#include <memory>

#include "../mapped_safetensors.hpp"
#include "../qwen3_tts_parts.hpp"
#include "nlohmann/json.hpp"

namespace qwen3_tts::host {

/// talker: q/k/o/gate/up from q41 when it holds them (npu_q41.q4nx), everything else from model (model.q4nx)
std::unique_ptr<talker_part> make_talker(const mapped_safetensors& model, const mapped_safetensors* q41,
                                         const nlohmann::json& talker_config, int threads);
std::unique_ptr<code_predictor_part> make_code_predictor(const mapped_safetensors& model,
                                                         const nlohmann::json& talker_config, int threads);

}  // namespace qwen3_tts::host
