// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_host_math.hpp
/// \brief Host (fp32) building blocks of the talker and code predictor: package weights as bf16 matrices
///        (Q4_1 / Q8_0 dequantized once at load), matrix products, RMSNorm, RoPE, SiLU.
#pragma once
#include <cstdint>
#include <vector>

#include "../mapped_safetensors.hpp"

namespace qwen3_tts::host {

/// [rows][cols] bf16, row-major
struct bf16_matrix {
    int rows = 0, cols = 0;
    std::vector<uint16_t> data;
    const uint16_t* row(int r) const { return data.data() + (size_t)r * cols; }
};

/// A package weight as bf16: BF16 tensors as they are; Q8_0 / Q4_1 blocks (32 rows x 256 columns, scales per
/// 32 columns) dequantized in fp32 and rounded to bf16 (round to nearest even), the values the Q-ref uses.
bf16_matrix load_matrix(const mapped_tensor& t, int threads);
/// a 1-D BF16 tensor as floats
std::vector<float> load_vector(const mapped_tensor& t);

float bf16_to_float(uint16_t b);

/// y[i][j] = sum_k x[i][k] w[j][k] for i < m, j < w.rows. Each element is summed in the same order whatever m and
/// the thread count are, so one row alone gives the same values as that row inside a larger batch.
void matmul(const float* x, int m, const bf16_matrix& w, float* y, int threads);

float dot(const float* a, const float* b, int n);
void rms_norm(const float* x, const float* weight, int n, float eps, float* out);
/// rotate-half RoPE of one head in place
void rope(float* x, int head_dim, const float* cos, const float* sin);
/// cos / sin tables of one position: angle_i = position * theta^(-2i / head_dim), both halves equal
void rope_table(int position, int head_dim, double theta, float* cos, float* sin);
/// out[i] = silu(gate[i]) * up[i]
void silu_mul(const float* gate, const float* up, int n, float* out);

}  // namespace qwen3_tts::host
