// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_encoder.hpp
/// \brief Parakeet-TDT FastConformer encoder and the joint's encoder projection, host (AVX-512 + OpenMP).
///
/// mel [frames][128] -> subsampling (dw_striding: Conv2d 1->256 3x3/s2 + ReLU, 2 x (depthwise 3x3/s2, pointwise 1x1, ReLU),
/// Linear 4096->1024) -> 24 Conformer blocks (macaron FFN x0.5, rel_pos self-attention, conv module with BatchNorm, FFN x0.5,
/// each part behind its own LayerNorm, then norm_out) -> [frames][1024], one per 80 ms -> encoder_projector -> [frames][640].
///
/// Numerics: fp32 activations, bf16 weights widened exactly, fp32 sums (the reference is transformers' ParakeetForTDT in
/// fp32). Every output element is summed by one thread in a fixed order, so the result does not depend on the thread count.
/// The input is the valid mel frames only (zero padding in the convolutions is the reference's masking).
#pragma once
#include <string>
#include <vector>

namespace parakeet_tdt_cpu {
struct safetensors_file;
}

struct parakeet_tdt_encoder_config {
    int d_model = 1024;
    int heads = 8;
    int ffn_dim = 4096;
    int layers = 24;
    int num_mel_bins = 128;
    int sub_channels = 256;
    int conv_kernel = 9;
    int joint_dim = 640;
    float ln_eps = 1e-5f;
    float bn_eps = 1e-5f;
    float pos_base = 10000.f;
    int head_dim() const { return d_model / heads; }
    /// config.json's encoder_config (missing fields keep their defaults)
    static parakeet_tdt_encoder_config load(const std::string& config_json);
};

/// encoder frames out of `frames` valid mel frames: three times L -> (L - 1) / 2 + 1
int parakeet_tdt_frames(int frames);

class parakeet_tdt_encoder {
public:
    parakeet_tdt_encoder(const parakeet_tdt_cpu::safetensors_file& weights, const parakeet_tdt_encoder_config& cfg = {});
    ~parakeet_tdt_encoder();
    parakeet_tdt_encoder(const parakeet_tdt_encoder&) = delete;
    parakeet_tdt_encoder& operator=(const parakeet_tdt_encoder&) = delete;

    struct output {
        int frames = 0;
        std::vector<float> joint_enc;          ///< [frames][joint_dim], encoder_projector(last block)
        std::vector<std::vector<float>> keep;  ///< [frames][d_model] per keep_blocks entry (-1: the subsampling output)
    };
    /// \param mel [frames][num_mel_bins], valid frames only
    /// \param keep_blocks block outputs to keep (-1: the subsampling output, which is block 0's input)
    void encode(const float* mel, int frames, output& out, const std::vector<int>& keep_blocks = {});

    // stage seams, activations row-major fp32
    /// mel [frames][128] -> out [parakeet_tdt_frames(frames)][d_model]
    void subsample(const float* mel, int frames, float* out);
    /// the relative position table of n frames: [2n - 1][d_model], positions n - 1 down to -(n - 1), sin / cos interleaved
    void positions(int n, std::vector<float>& pe) const;
    /// one Conformer block in place on x [n][d_model]; pe from positions(n)
    void block(int layer, float* x, int n, const float* pe);
    /// joint encoder projection: x [n][d_model] -> out [n][joint_dim]
    void project(const float* x, int n, float* out);
    /// block `layer`'s position projection (linear_pos) of `rows` rows of a position table: R [rows][d_model]
    void position_projection(int layer, const float* pe, int rows, float* R);
    /// block `layer`'s attention core: qkv [n][3 d_model] (q, k, v), R [2n - 1][d_model] from position_projection -> ctx [n][d_model]
    void attention(int layer, const float* qkv, const float* R, int n, float* ctx);

    const parakeet_tdt_encoder_config& config() const { return cfg_; }

    /// seconds of the last encode(): subsampling, FFNs, attention products (q, k, v, positions, output), attention core,
    /// conv module, LayerNorms and residuals, projection
    struct timing {
        double sub = 0, ffn = 0, attn_mm = 0, attn = 0, conv = 0, norm = 0, proj = 0;
    };
    const timing& last_timing() const;

private:
    struct Impl;
    Impl* impl_;
    parakeet_tdt_encoder_config cfg_;
};
