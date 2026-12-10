// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_encoder.hpp
/// \brief Cohere Transcribe 2 Nano (cohere_asr_v2) FastConformer encoder, host (AVX-512 + OpenMP) implementation.
///
/// mel [frames][128] -> subsampler (Conv2d 1->256 3x3/s2 + SiLU, 2 x (depthwise 3x3/s2, pointwise 1x1, SiLU), Linear 4096->768)
/// -> 24 macaron Conformer blocks (pre-RMSNorm; FFN x0.5, self-attention with per-head QK RMSNorm and RoPE, conv module, FFN x0.5)
/// -> final RMSNorm -> [tokens][768]. tokens = cohere_asr_tokens(frames), one per 80 ms.
///
/// Source of truth: transformers main, models/cohere_asr_v2/modeling_cohere_asr_v2.py (CohereAsrV2Encoder), run in bfloat16.
/// Numerics follow that BF16 reference on the CPU: every op output is rounded to bf16 (nearest even); products accumulate in
/// fp32; norms, softmax, SiLU, GLU and BatchNorm compute in fp32. Activations are fp32 values that are exactly bf16-representable.
/// Attention follows PyTorch's CPU flash kernel for bf16: fp32 scores, the unnormalised exp(s - max) rounded to bf16 for the
/// product with V, the fp32 sum of the unrounded exps dividing the fp32 result.
///
/// The input is the valid mel frames only: the reference masks the padded frames to zero before and after every subsampling
/// conv, which is what zero padding gives, so the valid tokens come out the same.
///
/// The matrix products go to a cohere_asr_gemm when one is given (the NPU's: cohere_asr_gemm_npu, audio_gemm.xclbin);
/// everything else stays on the host. With a cohere_asr_blocks (the NPU's chain: cohere_asr_chain), the 24 blocks run
/// there whole and the encoder loads none of their weights; the subsampler and the final norm stay here. Weights come straight from the checkpoint's model.safetensors (BF16, NeMo names).
#pragma once
#include <string>
#include <vector>

#include "../npu/cohere_asr_gemm.hpp"     // the products' backend interface
#include "../npu/cohere_asr_blocks.hpp"   // the blocks' backend interface

struct cohere_asr_encoder_config {
    int d_model = 768;
    int heads = 8;
    int ffn_dim = 2304;
    int layers = 24;
    int num_mel_bins = 128;
    int sub_channels = 256;
    int conv_kernel = 9;
    float rms_eps = 2.44140625e-10f;
    float bn_eps = 1e-5f;
    float rope_theta = 10000.f;
    int head_dim() const { return d_model / heads; }
};

/// tokens out of `frames` valid mel frames: three times L -> (L - 1) / 2 + 1
int cohere_asr_tokens(int frames);

class cohere_asr_encoder {
public:
    using gemm_t = cohere_asr_gemm;
    /// \param safetensors the checkpoint's model.safetensors
    /// \param gemm runs the matrix products when given (host_copy: keep host copies too, so encode(..., host = true) can run there)
    /// \param blocks runs the blocks when given (then encode(..., host = true) is not available)
    cohere_asr_encoder(const std::string& safetensors, const cohere_asr_encoder_config& cfg = {}, gemm_t* gemm = nullptr,
                       bool host_copy = false, cohere_asr_blocks* blocks = nullptr);
    ~cohere_asr_encoder();
    cohere_asr_encoder(const cohere_asr_encoder&) = delete;
    cohere_asr_encoder& operator=(const cohere_asr_encoder&) = delete;

    struct output {
        int tokens = 0;
        std::vector<float> enc;                ///< [tokens][d_model] after the final norm (bf16 values)
        std::vector<std::vector<float>> keep;  ///< outputs of the blocks asked for in encode()'s keep_blocks (before the final norm)
    };
    /// \param mel [frames][num_mel_bins] fp32, the feature extractor output, valid frames only (cast to bf16 here, as the model does)
    /// \param keep_blocks block indices whose output to keep (8: the word timestamp head's input, 18: the word boundary head's)
    /// \param host every product on the host (needs host_copy when a gemm backend is given)
    void encode(const float* mel, int frames, output& out, const std::vector<int>& keep_blocks = {}, bool host = false);

    // stage seams, activations [rows][cols] row-major fp32 holding bf16 values
    /// subsampler: mel [frames][128] -> out [cohere_asr_tokens(frames)][d_model]
    void subsample(const float* mel, int frames, float* out);
    /// one Conformer block in place on x [n][d_model]
    void block(int layer, float* x, int n);
    /// final RMSNorm
    void final_norm(const float* x, int n, float* out);

    const cohere_asr_encoder_config& config() const { return cfg_; }

    /// per-stage time of the last encode(), seconds: subsample, ffn (both), attention projections, attention core, conv module, rest;
    /// with a blocks backend, the blocks' time is `blocks`
    struct timing { double sub = 0, ffn = 0, attn_mm = 0, attn = 0, conv = 0, other = 0, blocks = 0; };
    const timing& last_timing() const;

private:
    struct Impl;
    Impl* impl_;
    cohere_asr_encoder_config cfg_;
};
