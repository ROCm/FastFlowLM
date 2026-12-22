// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_conv.hpp
/// \brief Host fp32 kernels of the codec decoder. Activations are [channel][time] rows (time contiguous); a causal
///        conv reads the columns before t = 0 of its input (the history the caller put there).
#pragma once
#include <cstddef>
#include <vector>

namespace qwen3_tts {

/// A conv (or linear, or one phase of a transposed conv) with its weights packed for conv_run:
/// [output block of 8][input channel][tap][8].
struct packed_conv {
    int co = 0, ci = 0, taps = 0;
    std::vector<int> offsets;   ///< per tap, <= 0: the input column t + offset feeds output column t
    std::vector<float> w;
    std::vector<float> bias;    ///< co rounded up to 8
    int history() const { return offsets.empty() ? 0 : -offsets.front(); }
};

/// w [co][ci][k] (Conv1d), causal with left padding (k - 1) * dilation; bias may be null
packed_conv pack_conv(const float* w, const float* bias, int co, int ci, int k, int dilation);
/// w [ci][co][k] (ConvTranspose1d, k == stride or 2 * stride, trimmed to t * stride outputs): the conv giving the
/// outputs at t * stride + phase
packed_conv pack_transposed_phase(const float* w, const float* bias, int ci, int co, int k, int stride, int phase);

/// out[o][t] = (accumulate ? out[o][t] : 0) + bias[o] + sum over i, taps of w * in[i][t + offset], t in [0, T)
void conv_run(const packed_conv& c, const float* in, size_t in_stride, int T, float* out, size_t out_stride,
              bool accumulate, int threads);

/// depthwise causal conv: out[c][t] = bias[c] + sum_k w[c][k] * in[c][t + k - (K - 1)]
void depthwise_run(const float* w, const float* bias, int C, int K, const float* in, size_t in_stride, int T,
                   float* out, size_t out_stride, int threads);

/// SnakeBeta: out = x + inv_beta[c] * sin(alpha[c] * x)^2 (alpha, inv_beta already exp'd)
void snake_run(const float* alpha, const float* inv_beta, int C, const float* in, size_t in_stride, int T,
               float* out, size_t out_stride, int threads);

/// over the channels of each column: LayerNorm (with bias) or RMSNorm (bias null, no mean)
void layer_norm_columns(float* x, size_t stride, int C, int T, const float* weight, const float* bias, float eps,
                        int threads);
void rms_norm_columns(const float* x, size_t x_stride, int C, int T, const float* weight, float eps, float* out,
                      size_t out_stride, int threads);

}  // namespace qwen3_tts
