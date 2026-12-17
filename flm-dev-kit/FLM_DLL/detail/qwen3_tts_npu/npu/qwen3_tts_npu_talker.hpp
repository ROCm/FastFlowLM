// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_npu_talker.hpp
/// \brief The talker on the NPU: decode on layer.xclbin (qwen3_speech_decoding QWEN3_TTS_TALKER), the prompt's matrix
///        products (and long prompts' attention) on prefill.xclbin with r2t2.switches, the prefill's norms, RoPE and short
///        attention on the host.
#pragma once
#include <memory>
#include <mutex>
#include <string>

#include "../mapped_safetensors.hpp"
#include "../qwen3_tts_parts.hpp"
#include "nlohmann/json.hpp"

class npu_xclbin_manager;

namespace qwen3_tts::npu {

struct talker_options {
    std::string xclbin_dir;   ///< holds layer.xclbin, prefill.xclbin, r2t2.switches
    int max_length = 4096;    ///< KV cache rows (prompt + frames)
    int threads = 1;          ///< host threads of the prefill
    std::mutex* npu_mu = nullptr;   ///< held around every NPU run; shared with the code predictor (nullptr: its own)
};

/// nullptr and why when the talker cannot run on this NPU (no layer.xclbin, preemption on)
std::unique_ptr<talker_part> make_talker(npu_xclbin_manager* npu, const talker_options& options,
                                         const mapped_safetensors& model, const mapped_safetensors& q41,
                                         const nlohmann::json& talker_config, std::string& why);

}  // namespace qwen3_tts::npu
