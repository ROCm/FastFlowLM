// Copyright (c) 2026 Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.

/// \file qwen3_8mtp_npu_stubs.cpp
/// \brief no-op definitions of the qwen3_8mtp_npu members, raw_logprobs and the image pipeline that
///        modeling_qwen3_8mtp.cpp calls directly
/// \note test_qwen3_8mtp_frontend links the frontend without the NPU engine library, sampler.cpp (the test defines its
///       own Sampler) or modeling_qwen3_8mtp_image.cpp. Its fake engine is never a qwen3_8mtp_npu and its prompts have
///       no images, so nothing here is reached; the definitions exist for the linker.

#include "AutoModel/modeling_qwen3_8mtp.hpp"
#include "models/qwen3_8mtp/flm/aie2p/qwen3_8mtp_npu.hpp"
#include "modules/sampler.hpp"

#include <stdexcept>

void raw_logprobs(const float*, int, sample_logprobs_t&) {}

void qwen3_8mtp_npu::set_stop_tokens(const std::vector<int>&) {}
void qwen3_8mtp_npu::set_speculation_chooser(std::function<int(int, const float*, int)>) {}
uint64_t qwen3_8mtp_npu::speculation_cycles() const { return 0; }
std::string qwen3_8mtp_npu::speculation_stats() const { return {}; }
std::string qwen3_8mtp_npu::speculation_timing() const { return {}; }
const float* qwen3_8mtp_npu::last_speculation_logits(int& rows, int& vocab) const {
    rows = 0;
    vocab = 0;
    return nullptr;
}
void qwen3_8mtp_npu::reset_speculation_stats() {}
bool qwen3_8mtp_npu::has_vision_tower() const { return false; }

qwen3_8mtp_host_image_t Qwen3_8MTP::load_image(const std::string&) {
    throw std::logic_error("regression test unexpectedly loaded an image file");
}
qwen3_8mtp_host_image_t Qwen3_8MTP::load_image_base64(const std::string&) {
    throw std::logic_error("regression test unexpectedly loaded an image");
}
void Qwen3_8MTP::preprocess_image(qwen3_8mtp_host_image_t&, std::vector<float>&) {}

extern "C" const flm_state_api* qwen3_8mtp_state_api(void*) { return nullptr; }
