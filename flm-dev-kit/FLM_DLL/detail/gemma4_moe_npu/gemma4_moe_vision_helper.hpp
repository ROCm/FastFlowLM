// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_vision_helper.hpp
/// \brief host passes of the image encoder (gemma4_moe_image.cpp): copies of the gemma4e
///        vision helpers (gemma4e_vision_prefill_helper.cpp) in namespace gemma4_moe_vision,
///        plus the per-head q / k / v norm with RoPE at a padded row stride
/// \note Rows are [X valid | padding up to X_padded]; only the valid part is read or written.
///       FLM_VISION_THREADS (default 8) sets the thread count; it does not change results.
#pragma once
#include <cstddef>
#include "typedef.hpp"

namespace gemma4_moe_vision {

/// \brief output[i] = input1[i] + input2[i] (fp32 add, bf16 round to nearest even)
void simd_add(const bf16* input1, const bf16* input2, bf16* output, size_t size);

/// \brief output[i] = input1[i] * input2[i]
void simd_mul(const bf16* input1, const bf16* input2, bf16* output, size_t size);

/// \brief output[i] = gelu_tanh(gate[i]) * up[i], in fp32 (one bf16 rounding at the end)
void simd_gelu_mul(const bf16* gate, const bf16* up, bf16* output, size_t size);

/// \brief output[i] = clamp(input[i], min_val, max_val)
void simd_clamp(const bf16* input, bf16* output, bf16 min_val, bf16 max_val, size_t size);

/// \brief acc[i] += input[i] (fp32 residual stream)
void simd_accumulate(const bf16* input, float* acc, size_t size);

/// \brief RMSNorm with a weight [X] of an fp32 input (the residual stream), bf16 output, stride X_padded
void simd_rms_norm(const float* input, const bf16* norm_weight, bf16* output, size_t seq_len, size_t X,
                   size_t X_padded, float eps = 1e-6f);

/// \brief RMSNorm without a weight over the first X of each of seq_len rows (stride X_padded)
void simd_rms_norm(const bf16* input, bf16* output, size_t seq_len, size_t X, size_t X_padded, float eps = 1e-6f);

/// \brief RMSNorm with a weight [X] over the first X of each of seq_len rows (stride X_padded)
void simd_rms_norm(const bf16* input, const bf16* norm_weight, bf16* output, size_t seq_len, size_t X,
                   size_t X_padded, float eps = 1e-6f);

/// \brief per head RMSNorm of x in place, then (cos != nullptr) the 2-D RoPE, in fp32 with one
///        rounding to bf16
/// \param x rows of heads * DH valid values, row stride row_stride
/// \param w the [DH] norm weight, or nullptr (no weight: the v norm)
/// \param cos,sin [rows][DH] fp32 tables (gemma4_moe_vision_rope.hpp), or nullptr: no RoPE
/// \note RoPE: two spatial halves of DH / 2 channels (x, then y), each rotate_half'd
///       (Gemma4 apply_multidimensional_rope with ndim 2)
void head_norm_rope(bf16* x, const bf16* w, const float* cos, const float* sin, size_t rows, int heads, int DH,
                    size_t row_stride, float eps = 1e-6f);

}  // namespace gemma4_moe_vision
