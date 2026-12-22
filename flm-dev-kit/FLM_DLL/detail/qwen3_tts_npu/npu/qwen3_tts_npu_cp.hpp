// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_npu_cp.hpp
/// \brief The code predictor on the NPU: 5 Q8_0 layers + 15 heads on cp.xclbin (qwen3_speech_decoding QWEN3_TTS_CP),
///        its own hw_context; the input projection of the talker's hidden row and the sampling stay on the host.
#pragma once
#include <memory>
#include <mutex>
#include <string>

#include "../mapped_safetensors.hpp"
#include "../qwen3_tts_parts.hpp"
#include "nlohmann/json.hpp"

class npu_xclbin_manager;

namespace qwen3_tts::npu {

struct cp_options {
    std::string xclbin_dir;          ///< holds cp.xclbin
    int threads = 1;                 ///< host threads of the input projection
    std::mutex* npu_mu = nullptr;    ///< held around every NPU run; shared with the talker (nullptr: its own)
};

/// nullptr and why when the code predictor cannot run on this NPU (no cp.xclbin, preemption on, another shape)
std::unique_ptr<code_predictor_part> make_code_predictor(npu_xclbin_manager* npu, const cp_options& options,
                                                         const mapped_safetensors& model, const nlohmann::json& talker_config,
                                                         std::string& why);

}  // namespace qwen3_tts::npu
