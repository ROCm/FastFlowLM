// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_clone_ops.hpp
/// \brief Host fp32 helpers of the Base voice-clone encoders (speaker encoder, codec encoder): [channel][time] buffers
///        with room around each row, convs on top of conv_run, a strided conv, element-wise activations.
#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "../codec/qwen3_tts_conv.hpp"
#include "../mapped_safetensors.hpp"

namespace qwen3_tts {

/// C rows of T columns (time contiguous), with `left` free columns before t = 0 and `right` after t = T - 1
struct columns {
    int C = 0, T = 0, left = 0, right = 0;
    size_t stride = 0;
    std::vector<float> v;

    columns() = default;
    columns(int c, int t, int l = 0, int r = 0) { resize(c, t, l, r); }
    void resize(int c, int t, int l = 0, int r = 0);
    float* row(int c) { return v.data() + (size_t)c * stride + left; }
    const float* row(int c) const { return v.data() + (size_t)c * stride + left; }
};

/// a tensor of an F32 or BF16 safetensors entry as fp32
std::vector<float> tensor_f32(const mapped_tensor& t);

/// pack a Conv1d [co][ci][k] for conv_run (taps read t - (k - 1) * dilation .. t)
packed_conv conv_from(const mapped_safetensors& file, const std::string& prefix, int dilation = 1, bool bias = true);

/// a conv whose stride s equals half its kernel (k = 2s), as Mimi's downsampling convs: the input is split into s
/// phase rows per channel (row (i, p) holds x_i[t s + p]), so the conv becomes a stride-1 conv over ci x s rows with
/// two taps (t - 1 and t)
struct strided_conv {
    int co = 0, ci = 0, stride = 0;
    packed_conv phases;
};
strided_conv strided_conv_from(const mapped_safetensors& file, const std::string& prefix, bool bias);

/// out = conv(in) with "same" reflect padding (stride 1): fills in's left / right room with the mirror image first
void conv_same_reflect(const packed_conv& c, int dilation, int kernel, columns& in, columns& out, int threads);

/// out[o][t], t < ceil(T / s): the causal strided conv of in (zero or edge padding before t = 0 and after the end)
void conv_strided(const strided_conv& c, const columns& in, bool replicate, columns& out, int threads);

void relu_inplace(columns& x, int threads);
void elu(const columns& in, columns& out, int threads);
void gelu_inplace(float* x, size_t n, int threads);

}  // namespace qwen3_tts
