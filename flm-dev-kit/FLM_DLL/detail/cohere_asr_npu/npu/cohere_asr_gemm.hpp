// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_gemm.hpp
/// \brief The interface of the encoder's matrix-product backend (the NPU's: cohere_asr_gemm_npu.hpp). Copied from
///        qwen3_asr_npu's qwen3_asr_audio_gemm (engines share no headers with inline code: AGENTS.md), without run_conv.
#pragma once
#include <functional>

/// C[M][N] = bf16(A[M][K] W[N][K]^T + bias), then bf16(erf GELU) when asked. A and C hold bf16 values in fp32; C is row-major.
/// The device may round the operands further (the NPU: block float, 8 values share an exponent).
class cohere_asr_gemm {
public:
    /// row r of A (K values): a pointer into the caller's data, or `tmp` (K floats) after filling it. Called from several threads.
    using rows_fn = std::function<const float*(int r, float* tmp)>;
    virtual ~cohere_asr_gemm() = default;
    /// W row-major [N][K] (bf16 values), bias [N] or nullptr; `exact_a` / `exact_w`: the device keeps A / W at bf16 precision
    /// (the NPU then also runs the product on the rest of A rounded to its format / on the rest of W). Returns the id run()
    /// takes. Called while loading only.
    virtual int add_weight(const float* W, int N, int K, const float* bias, bool exact_a, bool exact_w) = 0;
    virtual void run(int weight, const rows_fn& A, int M, float* C, bool gelu) = 0;
};
