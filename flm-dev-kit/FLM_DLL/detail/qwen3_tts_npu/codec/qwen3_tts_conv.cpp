// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_conv.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen3_tts {

namespace {

constexpr int rows_per_block = 8;

__mmask16 lane_mask(int left) {
    if (left >= 16) return (__mmask16)0xFFFF;
    if (left <= 0) return (__mmask16)0;
    return (__mmask16)((1u << left) - 1u);
}

std::vector<float> padded_bias(const float* bias, int co) {
    const int blocks = (co + rows_per_block - 1) / rows_per_block;
    std::vector<float> out((size_t)blocks * rows_per_block, 0.0f);
    if (bias) std::copy(bias, bias + co, out.begin());
    return out;
}

template <int NV>
void conv_tile(const packed_conv& c, int block, const float* in, size_t in_stride, int t0, int width, float* out,
               size_t out_stride, bool accumulate) {
    __mmask16 mask[NV];
    for (int v = 0; v < NV; ++v) mask[v] = lane_mask(width - 16 * v);
    const int first_row = block * rows_per_block;
    const int rows = std::min(rows_per_block, c.co - first_row);

    __m512 acc[rows_per_block][NV];
    for (int r = 0; r < rows_per_block; ++r) {
        const __m512 bias = _mm512_set1_ps(c.bias[(size_t)(first_row + r)]);
        for (int v = 0; v < NV; ++v) {
            if (accumulate && r < rows) {
                const float* dst = out + (size_t)(first_row + r) * out_stride + t0 + 16 * v;
                acc[r][v] = _mm512_add_ps(_mm512_maskz_loadu_ps(mask[v], dst), bias);
            } else {
                acc[r][v] = bias;
            }
        }
    }

    const float* wp = c.w.data() + (size_t)block * c.ci * c.taps * rows_per_block;
    for (int i = 0; i < c.ci; ++i) {
        const float* row = in + (size_t)i * in_stride + t0;
        for (int k = 0; k < c.taps; ++k, wp += rows_per_block) {
            const float* src = row + c.offsets[(size_t)k];
            __m512 x[NV];
            for (int v = 0; v < NV; ++v) x[v] = _mm512_maskz_loadu_ps(mask[v], src + 16 * v);
            for (int r = 0; r < rows_per_block; ++r) {
                const __m512 w = _mm512_set1_ps(wp[r]);
                for (int v = 0; v < NV; ++v) acc[r][v] = _mm512_fmadd_ps(w, x[v], acc[r][v]);
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        float* dst = out + (size_t)(first_row + r) * out_stride + t0;
        for (int v = 0; v < NV; ++v) _mm512_mask_storeu_ps(dst + 16 * v, mask[v], acc[r][v]);
    }
}

/// sin(x)^2 for fp32 lanes: x - n * pi in four parts, then the odd polynomial of sin on [-pi/2, pi/2]
/// (the sign of sin drops out of the square)
inline __m512 sin_squared(__m512 x) {
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.318309886183790671538f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(3.140625f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.0009670257568359375f), r);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(6.2771141529083251953e-07f), r);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.2154201256553420762e-10f), r);
    const __m512 s = _mm512_mul_ps(r, r);
    __m512 u = _mm512_set1_ps(2.6083159809786593541503e-06f);
    u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(-0.0001981069071916863322258f));
    u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.00833307858556509017944336f));
    u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(-0.166666597127914428710938f));
    const __m512 sine = _mm512_fmadd_ps(s, _mm512_mul_ps(u, r), r);
    return _mm512_mul_ps(sine, sine);
}

}  // namespace

packed_conv pack_conv(const float* w, const float* bias, int co, int ci, int k, int dilation) {
    packed_conv c;
    c.co = co;
    c.ci = ci;
    c.taps = k;
    for (int tap = 0; tap < k; ++tap) c.offsets.push_back((tap - (k - 1)) * dilation);
    const int blocks = (co + rows_per_block - 1) / rows_per_block;
    c.w.assign((size_t)blocks * ci * k * rows_per_block, 0.0f);
    for (int o = 0; o < co; ++o) {
        const int block = o / rows_per_block, r = o % rows_per_block;
        for (int i = 0; i < ci; ++i)
            for (int tap = 0; tap < k; ++tap)
                c.w[(((size_t)block * ci + i) * k + tap) * rows_per_block + r] = w[((size_t)o * ci + i) * k + tap];
    }
    c.bias = padded_bias(bias, co);
    return c;
}

packed_conv pack_transposed_phase(const float* w, const float* bias, int ci, int co, int k, int stride, int phase) {
    if (k != stride && k != 2 * stride) throw std::invalid_argument("transposed conv: kernel must be stride or 2 x stride");
    std::vector<int> kernel_index;
    packed_conv c;
    if (k == 2 * stride) {
        c.offsets.push_back(-1);
        kernel_index.push_back(phase + stride);
    }
    c.offsets.push_back(0);
    kernel_index.push_back(phase);
    c.co = co;
    c.ci = ci;
    c.taps = (int)c.offsets.size();
    const int blocks = (co + rows_per_block - 1) / rows_per_block;
    c.w.assign((size_t)blocks * ci * c.taps * rows_per_block, 0.0f);
    for (int o = 0; o < co; ++o) {
        const int block = o / rows_per_block, r = o % rows_per_block;
        for (int i = 0; i < ci; ++i)
            for (int tap = 0; tap < c.taps; ++tap)
                c.w[(((size_t)block * ci + i) * c.taps + tap) * rows_per_block + r] =
                    w[((size_t)i * co + o) * k + kernel_index[(size_t)tap]];
    }
    c.bias = padded_bias(bias, co);
    return c;
}

void conv_run(const packed_conv& c, const float* in, size_t in_stride, int T, float* out, size_t out_stride,
              bool accumulate, int threads) {
    if (T <= 0) return;
    const int blocks = (c.co + rows_per_block - 1) / rows_per_block;
    const int tile = T >= 32 ? 32 : 16;
    const int tiles = (T + tile - 1) / tile;
    const int total = blocks * tiles;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int index = 0; index < total; ++index) {
        const int block = index % blocks;
        const int t0 = (index / blocks) * tile;
        const int width = std::min(tile, T - t0);
        if (tile == 32)
            conv_tile<2>(c, block, in, in_stride, t0, width, out, out_stride, accumulate);
        else
            conv_tile<1>(c, block, in, in_stride, t0, width, out, out_stride, accumulate);
    }
}

void depthwise_run(const float* w, const float* bias, int C, int K, const float* in, size_t in_stride, int T,
                   float* out, size_t out_stride, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int ch = 0; ch < C; ++ch) {
        const float* src = in + (size_t)ch * in_stride - (K - 1);
        float* dst = out + (size_t)ch * out_stride;
        for (int t = 0; t < T; t += 16) {
            const __mmask16 mask = lane_mask(T - t);
            __m512 acc = _mm512_set1_ps(bias[ch]);
            for (int k = 0; k < K; ++k)
                acc = _mm512_fmadd_ps(_mm512_set1_ps(w[(size_t)ch * K + k]), _mm512_maskz_loadu_ps(mask, src + t + k), acc);
            _mm512_mask_storeu_ps(dst + t, mask, acc);
        }
    }
}

void snake_run(const float* alpha, const float* inv_beta, int C, const float* in, size_t in_stride, int T,
               float* out, size_t out_stride, int threads) {
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int ch = 0; ch < C; ++ch) {
        const float* src = in + (size_t)ch * in_stride;
        float* dst = out + (size_t)ch * out_stride;
        const __m512 a = _mm512_set1_ps(alpha[ch]);
        const __m512 b = _mm512_set1_ps(inv_beta[ch]);
        for (int t = 0; t < T; t += 16) {
            const __mmask16 mask = lane_mask(T - t);
            const __m512 x = _mm512_maskz_loadu_ps(mask, src + t);
            const __m512 y = _mm512_add_ps(x, _mm512_mul_ps(b, sin_squared(_mm512_mul_ps(x, a))));
            _mm512_mask_storeu_ps(dst + t, mask, y);
        }
    }
}

void layer_norm_columns(float* x, size_t stride, int C, int T, const float* weight, const float* bias, float eps,
                        int threads) {
    const int groups = (T + 15) / 16;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int g = 0; g < groups; ++g) {
        const int t = g * 16;
        const __mmask16 mask = lane_mask(T - t);
        __m512 sum = _mm512_setzero_ps();
        for (int ch = 0; ch < C; ++ch) sum = _mm512_add_ps(sum, _mm512_maskz_loadu_ps(mask, x + (size_t)ch * stride + t));
        const __m512 mean = _mm512_div_ps(sum, _mm512_set1_ps((float)C));
        __m512 square = _mm512_setzero_ps();
        for (int ch = 0; ch < C; ++ch) {
            const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(mask, x + (size_t)ch * stride + t), mean);
            square = _mm512_fmadd_ps(d, d, square);
        }
        const __m512 variance = _mm512_div_ps(square, _mm512_set1_ps((float)C));
        const __m512 inv = _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_sqrt_ps(_mm512_add_ps(variance, _mm512_set1_ps(eps))));
        for (int ch = 0; ch < C; ++ch) {
            float* p = x + (size_t)ch * stride + t;
            const __m512 d = _mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask, p), mean), inv);
            _mm512_mask_storeu_ps(p, mask, _mm512_fmadd_ps(d, _mm512_set1_ps(weight[ch]), _mm512_set1_ps(bias[ch])));
        }
    }
}

void rms_norm_columns(const float* x, size_t x_stride, int C, int T, const float* weight, float eps, float* out,
                      size_t out_stride, int threads) {
    const int groups = (T + 15) / 16;
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int g = 0; g < groups; ++g) {
        const int t = g * 16;
        const __mmask16 mask = lane_mask(T - t);
        __m512 square = _mm512_setzero_ps();
        for (int ch = 0; ch < C; ++ch) {
            const __m512 v = _mm512_maskz_loadu_ps(mask, x + (size_t)ch * x_stride + t);
            square = _mm512_fmadd_ps(v, v, square);
        }
        const __m512 variance = _mm512_div_ps(square, _mm512_set1_ps((float)C));
        const __m512 inv = _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_sqrt_ps(_mm512_add_ps(variance, _mm512_set1_ps(eps))));
        for (int ch = 0; ch < C; ++ch) {
            const __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, x + (size_t)ch * x_stride + t), inv);
            _mm512_mask_storeu_ps(out + (size_t)ch * out_stride + t, mask, _mm512_mul_ps(_mm512_set1_ps(weight[ch]), v));
        }
    }
}

}  // namespace qwen3_tts
