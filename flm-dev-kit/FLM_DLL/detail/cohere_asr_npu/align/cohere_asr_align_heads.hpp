// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_align_heads.hpp
/// \brief The alignment heads of Cohere Transcribe 2 (transformers' CohereAsrV2AlignmentHead, checkpoint aux_ctc.*), bf16 op by op:
///        the word timestamp (CTC) head on encoder block 8's output, and the word boundary head on block 18's output and the
///        log-mel features. Their products (the CTC head's 768 -> 14965, the boundary head's projections and convolutions as
///        products over im2col rows) go to the gemm backend when there is one, else to the host's bf16 product.
#pragma once
#include <memory>
#include <string>
#include <vector>

class cohere_asr_gemm;

class cohere_asr_align_heads {
public:
    /// `gemm` may be null (all on the host). COHERE_ASR_CTC_MODE and COHERE_ASR_BOUNDARY_MODE = host | npu | npu_a | npu_w |
    /// npu_aw say where each head's products run (npu*: on `gemm`, with its exact_a / exact_w); default host.
    cohere_asr_align_heads(const std::string& safetensors, cohere_asr_gemm* gemm);
    ~cohere_asr_align_heads();

    static constexpr int timestamp_block = 8;   // the CTC head reads this block's output (hidden_states[9])
    static constexpr int boundary_block = 18;   // the boundary head this one's (hidden_states[19])

    int classes() const;   // 14965: the CTC classes, the blank last
    int stride() const;    // the CTC logits' row stride (classes padded)

    /// CTC logits [n][stride()] of block 8's output hs [n][768]
    void timestamp_logits(const float* hs, int n, std::vector<float>& out);
    /// word-start and word-end logits [frames][2] from block 18's output hs [n][768] and the normalised log-mel features
    /// mel [frames][128] (the valid frames)
    void boundary_logits(const float* hs, int n, const float* mel, int frames, std::vector<float>& out);
    /// the same from the head's input x [frames][256] (the projections and the frame embedding summed: cohere_asr_chain's
    /// encode() makes it on the NPU): its 4 blocks and the classifier
    void boundary_from_input(const float* x, int frames, std::vector<float>& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
