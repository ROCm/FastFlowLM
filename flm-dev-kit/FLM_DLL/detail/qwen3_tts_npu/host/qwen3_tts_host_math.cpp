// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "qwen3_tts_host_math.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qwen3_tts::host {

namespace {

constexpr int block_rows = 32;
constexpr int block_cols = 256;
constexpr int group_cols = 32;
constexpr int groups_per_block = block_cols / group_cols;
constexpr size_t q41_block_bytes = 5120;
constexpr size_t q80_block_bytes = 8704;
constexpr size_t scale_bytes = groups_per_block * block_rows * 2;

uint16_t float_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

/// one 32 x 256 block -> out[row][col] (row stride = cols)
void dequant_block(const uint8_t* block, bool q41, uint16_t* out, int cols) {
    const uint8_t* scales = block;
    const uint8_t* mins = block + scale_bytes;
    const uint8_t* codes = block + (q41 ? 2 * scale_bytes : scale_bytes);
    for (int c = 0; c < block_cols; ++c) {
        const int g = c / group_cols;
        for (int r = 0; r < block_rows; ++r) {
            const float d = bf16_to_float(read_u16(scales + (size_t)(g * block_rows + r) * 2));
            float w;
            if (q41) {
                const uint8_t pair = codes[(size_t)c * (block_rows / 2) + r / 2];
                const int q = (r % 2 == 0) ? (pair & 0x0F) : (pair >> 4);
                const float m = bf16_to_float(read_u16(mins + (size_t)(g * block_rows + r) * 2));
                const float scaled = (float)q * d;
                w = scaled + m;
            } else {
                const int q = (int8_t)codes[(size_t)c * block_rows + r];
                w = (float)q * d;
            }
            out[(size_t)r * cols + c] = float_to_bf16(w);
        }
    }
}

__m512 load_bf16x16(const uint16_t* p) {
    const __m256i half = _mm256_loadu_si256((const __m256i*)p);
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(half), 16));
}

/// R rows of x (stride k) against one weight row: two accumulators per x row (32 columns per step), then
/// acc0 + acc1 and a lane sum. The same order for every R.
template <int R>
void dot_rows(const float* x, int k, const uint16_t* w, float* y, int y_stride) {
    __m512 acc0[R], acc1[R];
    for (int r = 0; r < R; ++r) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
    }
    for (int c = 0; c < k; c += 32) {
        const __m512 w0 = load_bf16x16(w + c);
        const __m512 w1 = load_bf16x16(w + c + 16);
        for (int r = 0; r < R; ++r) {
            const float* xr = x + (size_t)r * k + c;
            acc0[r] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xr), acc0[r]);
            acc1[r] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xr + 16), acc1[r]);
        }
    }
    for (int r = 0; r < R; ++r) y[(size_t)r * y_stride] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[r], acc1[r]));
}

}  // namespace

float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bf16_matrix load_matrix(const mapped_tensor& t, int threads) {
    bf16_matrix m;
    if (t.dtype == "BF16" && t.shape.size() == 2) {
        m.rows = (int)t.shape[0];
        m.cols = (int)t.shape[1];
        m.data.resize((size_t)m.rows * m.cols);
        std::memcpy(m.data.data(), t.data, m.data.size() * 2);
        return m;
    }
    const bool q41 = t.shape.size() == 3 && t.shape[2] == q41_block_bytes;
    const bool q80 = t.shape.size() == 3 && t.shape[2] == q80_block_bytes;
    if (t.dtype != "I8" || !(q41 || q80)) throw std::runtime_error("qwen3_tts: unsupported weight layout (" + t.dtype + ")");
    const int row_blocks = (int)t.shape[0], col_blocks = (int)t.shape[1];
    m.rows = row_blocks * block_rows;
    m.cols = col_blocks * block_cols;
    m.data.resize((size_t)m.rows * m.cols);
    const size_t block_bytes = q41 ? q41_block_bytes : q80_block_bytes;
    const int blocks = row_blocks * col_blocks;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int b = 0; b < blocks; ++b) {
        const int p = b / col_blocks, q = b % col_blocks;
        uint16_t* out = m.data.data() + (size_t)p * block_rows * m.cols + (size_t)q * block_cols;
        dequant_block(t.data + (size_t)b * block_bytes, q41, out, m.cols);
    }
    return m;
}

std::vector<float> load_vector(const mapped_tensor& t) {
    if (t.dtype != "BF16") throw std::runtime_error("qwen3_tts: expected a BF16 vector");
    std::vector<float> v(t.bytes / 2);
    for (size_t i = 0; i < v.size(); ++i) v[i] = bf16_to_float(read_u16(t.data + 2 * i));
    return v;
}

void matmul(const float* x, int m, const bf16_matrix& w, float* y, int threads) {
    const int n = w.rows, k = w.cols;
    if (k % 32 != 0) throw std::runtime_error("qwen3_tts: matmul needs a multiple of 32 columns");
    constexpr int chunk = 16;
    const int chunks = (n + chunk - 1) / chunk;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int c = 0; c < chunks; ++c) {
        const int first = c * chunk;
        const int last = first + chunk < n ? first + chunk : n;
        int i = 0;
        for (; i + 4 <= m; i += 4)
            for (int j = first; j < last; ++j) dot_rows<4>(x + (size_t)i * k, k, w.row(j), y + (size_t)i * n + j, n);
        for (; i < m; ++i)
            for (int j = first; j < last; ++j) dot_rows<1>(x + (size_t)i * k, k, w.row(j), y + (size_t)i * n + j, n);
    }
}

float dot(const float* a, const float* b, int n) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void rms_norm(const float* x, const float* weight, int n, float eps, float* out) {
    double squares = 0;
    for (int i = 0; i < n; ++i) squares += (double)x[i] * x[i];
    const float scale = (float)(1.0 / std::sqrt(squares / n + eps));
    for (int i = 0; i < n; ++i) out[i] = weight[i] * (x[i] * scale);
}

void rope(float* x, int head_dim, const float* cos, const float* sin) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float a = x[i], b = x[i + half];
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = b * cos[i + half] + a * sin[i + half];
    }
}

void rope_table(int position, int head_dim, double theta, float* cos, float* sin) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float exponent = (float)(2 * i) / (float)head_dim;
        const float inv_freq = 1.0f / (float)std::pow(theta, (double)exponent);
        const float angle = (float)position * inv_freq;
        cos[i] = cos[i + half] = (float)std::cos((double)angle);
        sin[i] = sin[i + half] = (float)std::sin((double)angle);
    }
}

void silu_mul(const float* gate, const float* up, int n, float* out) {
    for (int i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

}  // namespace qwen3_tts::host
