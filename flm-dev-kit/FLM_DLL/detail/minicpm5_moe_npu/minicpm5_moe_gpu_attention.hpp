// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file minicpm5_moe_gpu_attention.hpp
/// \brief Some heads of the prefill's attention on the Radeon GPU, while the NPU computes the others
/// \note The GPU keeps no state between calls: every call copies the rows it needs out of the layer's
///       KV cache, so nothing can be stale after a decode, a clear or a restored prefix.
///
///       The HIP runtime (amdhip64_7.dll, part of the Radeon driver) is loaded when the first object is
///       made and the kernel is compiled in, so the engine neither links HIP nor needs an SDK. Windows only.
///
///       A process has one HIP runtime, the first one loaded. If a GPU model (src/common/oga/oga_api.cpp)
///       came first, this uses the copy from its hip-ep package. If this comes first, a GPU model loaded
///       later in the same process gets the driver's copy instead of its package's, which may be another
///       version. That order is not tested.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include "minicpm5_moe_model_def.hpp"
#include "minicpm5_moe_prefill_ops.hpp"

class minicpm5_moe_gpu_attention {
public:
    /// \brief the GPU, ready for work, or nullptr with the reason in `why`
    static std::unique_ptr<minicpm5_moe_gpu_attention> create(const minicpm5_moe_desc& desc, std::string& why);
    ~minicpm5_moe_gpu_attention();
    minicpm5_moe_gpu_attention(const minicpm5_moe_gpu_attention&) = delete;
    minicpm5_moe_gpu_attention& operator=(const minicpm5_moe_gpu_attention&) = delete;

    /// \brief start heads head_begin .. num_heads - 1 and return while the GPU works
    /// \param q, q_stride, kv, L, pos0 as in minicpm5_moe_cpu::attention; read before this returns
    /// \return false: nothing was started, error() says why
    bool start(const bf16* q, int q_stride, const minicpm5_moe_cpu::kv_cache_view& kv, int L, int pos0, int head_begin);
    /// \brief wait for the started heads and write them to their columns of out[L][DQ]
    /// \return false: `out` is unchanged, error() says why
    bool finish(bf16* out);

    /// \brief free the arrays; the next start() makes them again, no larger than it needs
    void trim();

    const std::string& error() const { return _error; }
    const std::string& device() const { return _device; }

    /// \brief time, summed: copies on the host (q, K, V in, the result out), and the wait in finish()
    double copy_us = 0.0, wait_us = 0.0;

private:
    struct hip_api;
    /// \brief one array in host memory the GPU can use. K and V, which it reads many times, are copied to
    ///        its own. q and the result are used once and stay: a copy would only cost time, and with
    ///        GPU_ENABLE_PAL=0 one that follows a kernel can take the driver half a second.
    struct array {
        bf16* host = nullptr;
        bf16* gpu = nullptr;
        size_t elems = 0;
    };

    explicit minicpm5_moe_gpu_attention(const minicpm5_moe_desc& desc) : desc(desc) {}
    bool _ok(int status, const char* what);
    bool _reserve(array& a, size_t elems, bool on_gpu);
    void _release(array& a);
    /// \brief until the GPU has done everything it was given, WAIT_S at most
    bool _drain();

    /// Far above any real run (128K keys on 4 CUs: about 8 s), so only a GPU that is stuck gets here.
    static constexpr double WAIT_S = 60.0;
    /// The driver resets a GPU that is busy with one dispatch for 2 s, and a long one holds up the
    /// desktop; shorter ones waste more of the GPU at their ends.
    static constexpr double DISPATCH_S = 0.3;

    const minicpm5_moe_desc& desc;
    const hip_api* hip = nullptr;
    void *stream = nullptr, *module = nullptr, *kernel = nullptr;
    array q_buf, k_buf, v_buf, o_buf;
    bool in_flight = false, stuck = false;
    int cur_L = 0, cur_L_pad = 0, cur_head = 0;
    double cur_flop = 0.0, cur_start = 0.0;
    double flops = 1e12;   // the last run's, at least (it may have waited for the NPU); sizes the dispatches, never the result
    std::string _error, _device;
};
