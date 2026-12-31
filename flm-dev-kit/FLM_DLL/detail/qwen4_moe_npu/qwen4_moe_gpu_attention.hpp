// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4m {

/// \brief Suffix heads of Qwen4 MoE prefill attention, on a Radeon with the Windows HIP 7 runtime.
class gpu_attention {
public:
    static std::unique_ptr<gpu_attention> create(std::string& why);
    ~gpu_attention();
    gpu_attention(const gpu_attention&) = delete;
    gpu_attention& operator=(const gpu_attention&) = delete;

    /// \brief Stage qf[T][8192] (Q | gate), K/V[P0+T][512] in BF16, and the T selection rows, then launch.
    /// Empty selection rows are dense; the others contain increasing absolute key positions <= P0 + row.
    /// head_begin is 0, 4, 8 or 12. Caller buffers are no longer needed by the GPU when this returns.
    bool start(const float* qf, const uint16_t* kc, const uint16_t* vc, int P0, int T, int head_begin,
               const std::vector<std::vector<int>>& sel);

    /// \brief Collect the gated result into out[T][4096], only writing heads [head_begin,16).
    /// Gates are staged by start(); qf is not reread. On failure, out is unchanged.
    bool finish(float* out, const float* qf);

    /// \brief Discard any pending result and release staging buffers; reusable after a successful drain.
    void trim();
    const std::string& error() const { return error_; }
    const std::string& device() const { return device_; }
    double copy_us = 0.0, wait_us = 0.0;

private:
    gpu_attention() = default;
    struct hip_api;
    struct buffer {
        void* host = nullptr;
        void* gpu = nullptr;
        size_t bytes = 0;
    };
    bool ok(int status, const char* what);
    bool reserve(buffer& b, size_t bytes, bool copy_to_gpu);
    void release(buffer& b);
    bool upload(const buffer& b, size_t bytes);
    bool drain();

    const hip_api* hip = nullptr;
    void *stream = nullptr, *module = nullptr, *dense = nullptr, *sparse = nullptr;
    buffer query, gate, keys, values, metadata, result;
    bool in_flight = false, pending = false, poisoned = false;
    int rows = 0, first_head = 0;
    std::string error_, device_;
};

}  // namespace q4m
