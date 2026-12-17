// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_enc_npu.hpp
/// \brief The encoder's 24 Conformer blocks on the array (block_fused.xclbin, FLM_Xclbin/parakeet_tdt/block_fused).
///
/// Per block two runs: run A (LN ff1, ff1 up + SiLU + down, residual 0.5 + LN att, qkv; qkv read back as bf16), the
/// attention core on the host (the host encoder's fp32 rel_pos attention), run B (o, residual + LN conv, pw1, GLU +
/// depthwise conv + BatchNorm + SiLU, pw2, residual + LN ff2, ff2 up + SiLU + down, residual 0.5 + LN out). Weights are
/// bfp16 (converted at load), activations bfp16 into the products and bf16 between the glue passes. The block's input and
/// output stay in a DDR slab between the runs. Subsampling and the joint's encoder projection run on the host.
/// One array round: at most max_frames encoder frames (30 s of audio gives 375).
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "audio/parakeet_tdt_encoder.hpp"

class npu_xclbin_manager;
namespace parakeet_tdt_cpu {
struct safetensors_file;
}

class parakeet_tdt_enc_npu {
public:
    static constexpr int max_frames = 384;

    /// loads the xclbin and the weights (bfp16); throws if the shapes or the xclbin do not fit
    parakeet_tdt_enc_npu(npu_xclbin_manager* npu, const std::string& xclbin, const parakeet_tdt_cpu::safetensors_file& weights,
                         parakeet_tdt_encoder& host);
    ~parakeet_tdt_enc_npu();
    parakeet_tdt_enc_npu(const parakeet_tdt_enc_npu&) = delete;
    parakeet_tdt_enc_npu& operator=(const parakeet_tdt_enc_npu&) = delete;

    /// the encoder pass of one chunk (parakeet_tdt_frames(frames) <= max_frames); throws when an array run fails twice,
    /// or parakeet_tdt_npu_stuck at once when a run is still not done 2 s after its abort.
    /// keep_blocks: block outputs to keep in out.keep (-1: the subsampling output), read back after their run
    void encode(const float* mel, int frames, parakeet_tdt_encoder::output& out, const std::vector<int>& keep_blocks = {});

    /// seconds of the last encode()
    struct timing {
        double sub = 0;       ///< subsampling (host)
        double run_a = 0;     ///< array runs A (start to done)
        double run_b = 0;     ///< array runs B
        double attn = 0;      ///< attention core (host)
        double glue = 0;      ///< host copies around the runs: qkv out, attention out in, slab in / out, syncs
        double proj = 0;      ///< joint encoder projection (host)
        double setup = 0;     ///< instruction sequences made in this call (first use of a shape)
        int runs = 0, retries = 0;
    };
    const timing& last_timing() const;

    /// test hook: abort the array run `runs_from_now` runs ahead (0: the next one) `us` microseconds after its start
    void test_abort(int runs_from_now, int us);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
