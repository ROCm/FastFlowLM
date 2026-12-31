// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include "qwen4_moe_vnni.hpp"

namespace q4m {

/// \brief Hardware-adaptive dispatch policy derived from the GPU's physical CU count.
///        Works continuously for 8 / 12 / 16 / 32 / 40 and any arbitrary CU count >= 1.
struct gpu_moe_policy {
    int physical_cus = 0;        // physical CUs (on RDNA gfx10+ WGP mode: 2 * multiProcessorCount)
    int wgp_count = 0;           // raw hipDeviceAttributeMultiprocessorCount
    int arch_major = 0;
    int arch_minor = 0;
    bool integrated = false;
    int min_tokens = 64;         // minimum T where GPU streaming IQ-MoE beats CPU AVX-512 VNNI
    int max_wg_per_launch = 4096;// TDR-safe workgroups per HIP kernel dispatch
    bool allow_dual_overlap = true;

    static gpu_moe_policy for_cus(int physical_cus, int wgp_count = 0, int arch_major = 11, int arch_minor = 5,
                                  bool integrated = true);
};

/// \brief Streaming Radeon GPU routed-MoE engine for qwen4-lowmem (all 7 ggml IQ* formats).
///        Dynamically loads amdhip64_7.dll (no HIP SDK link dependency), uses ~330 MiB of
///        mapped pinned host memory for zero-copy per-layer weight streaming (no 11.8 GiB VRAM
///        duplication), and exposes async start()/finish() so NPU GDN/Attn/shared-expert can
///        overlap GPU routed experts across all 40 layers.
class gpu_moe {
public:
    static std::unique_ptr<gpu_moe> create(std::string& why);
    static bool supports(const vnni::LayerHostMoe& exps);

    ~gpu_moe();
    gpu_moe(const gpu_moe&) = delete;
    gpu_moe& operator=(const gpu_moe&) = delete;

    const std::string& device() const { return device_; }
    const std::string& error() const { return error_; }
    const gpu_moe_policy& policy() const { return policy_; }
    bool worthwhile(int T) const;

    /// \brief Begin async routed-MoE evaluation for one layer. Snapshots caller inputs before
    ///        returning so caller buffers may be reused or freed immediately; `exps` mmap pointers
    ///        must remain valid until finish().
    bool start(const float* X, const int* topk_ids, const float* topk_weights,
               const vnni::LayerHostMoe& exps, int T);

    /// \brief Wait for the in-flight layer started by start() and write `out[T * D]`.
    bool finish(float* out);

    /// \brief Synchronous convenience wrapper (start + finish).
    bool eval(float* out, const float* X, const int* topk_ids, const float* topk_weights,
              const vnni::LayerHostMoe& exps, int T);

    /// \brief Wait for any pending job, discard its output, and release transient buffers
    ///        if stream completion was confirmed.
    void trim();

    struct scratch_bytes {
        size_t pinned = 0;
        size_t device = 0;
        bool operator==(const scratch_bytes&) const = default;
    };
    // Live transient allocations only; excludes the persistent IQ tables.
    scratch_bytes scratch_usage() const;

    double pack_us = 0.0;
    double gpu_us = 0.0;
    double wait_us = 0.0;
    int64_t layers_run = 0;

private:
    struct hip_api;
    struct impl;

    gpu_moe();

    const hip_api* hip = nullptr;
    std::unique_ptr<impl> p_;
    std::string device_;
    std::string error_;
    gpu_moe_policy policy_;
    bool disabled_ = false;
};

}  // namespace q4m
