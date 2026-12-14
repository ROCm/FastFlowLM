// Copyright (c) 2026 Advanced Micro Devices, Inc.
// Portions of this file consist of AI-generated content.

/// \file qwen3_5vl_npu_stubs.cpp
/// \brief no-op definitions of the qwen3_5vl_npu members, and of raw_logprobs, that modeling_qwen3_5vl.cpp calls
///        directly
/// \note test_qwen_frontend links the frontend without the NPU engine library or sampler.cpp (the test defines its own
///       Sampler). Its fake backend is never a qwen3_5vl_npu, so these are reached only through a dynamic_cast that
///       fails; they exist for the linker.

#include "models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp"
#include "modules/sampler.hpp"

void raw_logprobs(const float*, int, sample_logprobs_t&) {}

bool qwen3_5vl_npu::speculation_fits(int) const { return false; }
void qwen3_5vl_npu::set_stop_tokens(const std::vector<int>&) {}
void qwen3_5vl_npu::set_speculation_chooser(std::function<int(int, const float*, int)>) {}
uint64_t qwen3_5vl_npu::speculation_cycles() const { return 0; }
std::string qwen3_5vl_npu::speculation_stats() const { return {}; }
std::string qwen3_5vl_npu::speculation_timing() const { return {}; }
const float* qwen3_5vl_npu::last_speculation_logits(int& rows, int& vocab) const {
    rows = 0;
    vocab = 0;
    return nullptr;
}
void qwen3_5vl_npu::reset_speculation_stats() {}
