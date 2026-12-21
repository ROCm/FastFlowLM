// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_clone_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qwen3_tts {

void columns::resize(int c, int t, int l, int r) {
    C = c;
    T = t;
    left = l;
    right = r;
    stride = (size_t)(l + t + r);
    v.assign((size_t)C * stride, 0.0f);
}

std::vector<float> tensor_f32(const mapped_tensor& t) {
    if (t.dtype == "F32") {
        std::vector<float> out(t.bytes / sizeof(float));
        std::memcpy(out.data(), t.data, t.bytes);
        return out;
    }
    if (t.dtype == "BF16") {
        std::vector<float> out(t.bytes / 2);
        const uint16_t* src = (const uint16_t*)t.data;
        for (size_t i = 0; i < out.size(); ++i) {
            const uint32_t bits = (uint32_t)src[i] << 16;
            std::memcpy(&out[i], &bits, 4);
        }
        return out;
    }
    throw std::runtime_error("qwen3_tts: clone encoders read F32 or BF16 tensors, not " + t.dtype);
}

packed_conv conv_from(const mapped_safetensors& file, const std::string& prefix, int dilation, bool bias) {
    const mapped_tensor& w = file.get(prefix + "weight");
    if (w.shape.size() != 3) throw std::runtime_error("qwen3_tts: " + prefix + "weight is not a Conv1d weight");
    const std::vector<float> weight = tensor_f32(w);
    const std::vector<float> b = bias ? tensor_f32(file.get(prefix + "bias")) : std::vector<float>();
    return pack_conv(weight.data(), bias ? b.data() : nullptr, (int)w.shape[0], (int)w.shape[1], (int)w.shape[2],
                     dilation);
}

strided_conv strided_conv_from(const mapped_safetensors& file, const std::string& prefix, bool bias) {
    const mapped_tensor& t = file.get(prefix + "weight");
    const int co = (int)t.shape[0], ci = (int)t.shape[1], k = (int)t.shape[2];
    if (k % 2 != 0) throw std::runtime_error("qwen3_tts: " + prefix + " kernel is not twice the stride");
    const int s = k / 2;
    const std::vector<float> w = tensor_f32(t);
    std::vector<float> split((size_t)co * ci * s * 2);
    for (int o = 0; o < co; ++o)
        for (int i = 0; i < ci; ++i)
            for (int p = 0; p < s; ++p) {
                const float* src = &w[((size_t)o * ci + i) * k];
                float* dst = &split[(((size_t)o * ci + i) * s + p) * 2];
                dst[0] = src[p];
                dst[1] = src[s + p];
            }
    const std::vector<float> b = bias ? tensor_f32(file.get(prefix + "bias")) : std::vector<float>();
    strided_conv c;
    c.co = co;
    c.ci = ci;
    c.stride = s;
    c.phases = pack_conv(split.data(), bias ? b.data() : nullptr, co, ci * s, 2, 1);
    return c;
}

void conv_same_reflect(const packed_conv& c, int dilation, int kernel, columns& in, columns& out, int threads) {
    const int pad = (kernel - 1) * dilation / 2;
    if (in.left < pad || in.right < pad) throw std::runtime_error("qwen3_tts: conv input has too little room");
    if (in.T <= pad) throw std::runtime_error("qwen3_tts: clip too short for the speaker encoder");
    for (int i = 0; i < in.C; ++i) {
        float* x = in.row(i);
        for (int j = 1; j <= pad; ++j) {
            x[-j] = x[j];
            x[in.T - 1 + j] = x[in.T - 1 - j];
        }
    }
    conv_run(c, in.row(0) + pad, in.stride, in.T, out.row(0), out.stride, false, threads);
}

void conv_strided(const strided_conv& c, const columns& in, bool replicate, columns& out, int threads) {
    const int s = c.stride;
    const int T = in.T;
    const int Tout = (T + s - 1) / s;
    columns split(c.ci * s, Tout, 1, 0);
#pragma omp parallel for num_threads(threads)
    for (int i = 0; i < c.ci; ++i) {
        const float* x = in.row(i);
        const float edge_left = replicate ? x[0] : 0.0f;
        const float edge_right = replicate ? x[T - 1] : 0.0f;
        for (int p = 0; p < s; ++p) {
            float* dst = split.row(i * s + p);
            dst[-1] = edge_left;
            for (int t = 0; t < Tout; ++t) {
                const int m = t * s + p;
                dst[t] = m < T ? x[m] : edge_right;
            }
        }
    }
    out.resize(c.co, Tout, out.left, out.right);
    conv_run(c.phases, split.row(0), split.stride, Tout, out.row(0), out.stride, false, threads);
}

void relu_inplace(columns& x, int threads) {
#pragma omp parallel for num_threads(threads)
    for (int c = 0; c < x.C; ++c) {
        float* r = x.row(c);
        for (int t = 0; t < x.T; ++t) r[t] = r[t] > 0.0f ? r[t] : 0.0f;
    }
}

void elu(const columns& in, columns& out, int threads) {
#pragma omp parallel for num_threads(threads)
    for (int c = 0; c < in.C; ++c) {
        const float* x = in.row(c);
        float* y = out.row(c);
        for (int t = 0; t < in.T; ++t) y[t] = x[t] > 0.0f ? x[t] : std::expm1(x[t]);
    }
}

void gelu_inplace(float* x, size_t n, int threads) {
    const long long count = (long long)n;
#pragma omp parallel for num_threads(threads)
    for (long long i = 0; i < count; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678118654752440f));
}

}  // namespace qwen3_tts
