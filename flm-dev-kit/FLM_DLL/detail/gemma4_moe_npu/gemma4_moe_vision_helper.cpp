// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma4_moe_vision_helper.hpp"

#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <vector>
#include "utils/avx512_util.hpp"

namespace gemma4_moe_vision {

namespace {
// threads for the host passes (the loops are independent per row / chunk: the count does not change results)
const int kVisionThreads = [] {
    const char* e = std::getenv("FLM_VISION_THREADS");
    const int v = e ? std::atoi(e) : 0;
    return v > 0 ? v : 8;
}();

constexpr size_t SIMD = 16;
constexpr size_t CHUNK = 64;                      // 4 x 16 per iteration
constexpr size_t PAR_MIN = CHUNK * 8 * 2;         // below this, one thread

/// \brief out[i] = op(a[i], b[i]) over 64-element chunks in parallel, then the tail
template <typename Op>
void binary_op(const bf16* a, const bf16* b, bf16* out, size_t size, Op op) {
    const int chunks = (int)(size / CHUNK);
    #pragma omp parallel for num_threads(kVisionThreads) if(size >= PAR_MIN) schedule(static)
    for (int c = 0; c < chunks; c++) {
        const size_t i = (size_t)c * CHUNK;
        for (size_t j = 0; j < CHUNK; j += SIMD) {
            store_m512_to_bfloat16_rne(out + i + j, op(load_bfloat16_to_m512(a + i + j), load_bfloat16_to_m512(b + i + j)));
        }
    }
    size_t i = (size_t)chunks * CHUNK;
    for (; i + SIMD <= size; i += SIMD) {
        store_m512_to_bfloat16_rne(out + i, op(load_bfloat16_to_m512(a + i), load_bfloat16_to_m512(b + i)));
    }
    for (; i < size; i++) {
        alignas(64) float fa[16] = {}, fb[16] = {}, fo[16];
        fa[0] = (float)a[i]; fb[0] = (float)b[i];
        _mm512_store_ps(fo, op(_mm512_load_ps(fa), _mm512_load_ps(fb)));
        out[i] = (bf16)fo[0];
    }
}

/// \brief sum of squares of x[0, X)
inline float sum_sq(const bf16* x, size_t X) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 2 * SIMD <= X; i += 2 * SIMD) {
        const __m512 v0 = load_bfloat16_to_m512(x + i);
        const __m512 v1 = load_bfloat16_to_m512(x + i + SIMD);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    for (; i + SIMD <= X; i += SIMD) {
        const __m512 v = load_bfloat16_to_m512(x + i);
        a0 = _mm512_fmadd_ps(v, v, a0);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; i < X; i++) s += (float)x[i] * (float)x[i];
    return s;
}
}  // namespace

void simd_add(const bf16* input1, const bf16* input2, bf16* output, size_t size) {
    binary_op(input1, input2, output, size, [](__m512 a, __m512 b) { return _mm512_add_ps(a, b); });
}

void simd_mul(const bf16* input1, const bf16* input2, bf16* output, size_t size) {
    binary_op(input1, input2, output, size, [](__m512 a, __m512 b) { return _mm512_mul_ps(a, b); });
}

void simd_gelu_mul(const bf16* gate, const bf16* up, bf16* output, size_t size) {
    binary_op(gate, up, output, size, [](__m512 g, __m512 u) {
        // 0.5 g (1 + tanh(s)), s = sqrt(2/pi) (g + 0.044715 g^3); tanh(s) = 1 - 2 / (exp(2s) + 1), s clamped to
        // +-9 (tanh is 1 to fp32 precision there) so exp stays finite
        const __m512 s = _mm512_mul_ps(_mm512_set1_ps(0.7978845608f),
                                       _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), _mm512_mul_ps(_mm512_mul_ps(g, g), g), g));
        const __m512 sc = _mm512_min_ps(_mm512_max_ps(s, _mm512_set1_ps(-9.0f)), _mm512_set1_ps(9.0f));
        const __m512 e = _mm512_exp_ps_corrected(_mm512_add_ps(sc, sc));
        const __m512 th = _mm512_sub_ps(_mm512_set1_ps(1.0f),
                                        _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(e, _mm512_set1_ps(1.0f))));
        const __m512 act = _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), g), _mm512_add_ps(_mm512_set1_ps(1.0f), th));
        return _mm512_mul_ps(act, u);
    });
}

void simd_clamp(const bf16* input, bf16* output, bf16 min_val, bf16 max_val, size_t size) {
    const __m512 vmin = _mm512_set1_ps((float)min_val);
    const __m512 vmax = _mm512_set1_ps((float)max_val);
    binary_op(input, input, output, size, [=](__m512 a, __m512) { return _mm512_min_ps(_mm512_max_ps(a, vmin), vmax); });
}

void simd_rms_norm(const bf16* input, bf16* output, size_t seq_len, size_t X, size_t X_padded, float eps) {
    const float inv_X = 1.0f / (float)X;
    #pragma omp parallel for num_threads(kVisionThreads) schedule(static) if(seq_len >= 8)
    for (int row = 0; row < (int)seq_len; row++) {
        const bf16* in = input + (size_t)row * X_padded;
        bf16* out = output + (size_t)row * X_padded;
        const float scale = 1.0f / std::sqrt(sum_sq(in, X) * inv_X + eps);
        const __m512 s = _mm512_set1_ps(scale);
        size_t i = 0;
        for (; i + SIMD <= X; i += SIMD) store_m512_to_bfloat16_rne(out + i, _mm512_mul_ps(load_bfloat16_to_m512(in + i), s));
        for (; i < X; i++) out[i] = (bf16)((float)in[i] * scale);
    }
}

void simd_rms_norm(const bf16* input, const bf16* norm_weight, bf16* output, size_t seq_len, size_t X,
                   size_t X_padded, float eps) {
    const float inv_X = 1.0f / (float)X;
    #pragma omp parallel for num_threads(kVisionThreads) schedule(static) if(seq_len >= 8)
    for (int row = 0; row < (int)seq_len; row++) {
        const bf16* in = input + (size_t)row * X_padded;
        bf16* out = output + (size_t)row * X_padded;
        const float scale = 1.0f / std::sqrt(sum_sq(in, X) * inv_X + eps);
        const __m512 s = _mm512_set1_ps(scale);
        size_t i = 0;
        for (; i + SIMD <= X; i += SIMD) {
            store_m512_to_bfloat16_rne(out + i, _mm512_mul_ps(_mm512_mul_ps(load_bfloat16_to_m512(in + i), s),
                                                             load_bfloat16_to_m512(norm_weight + i)));
        }
        for (; i < X; i++) out[i] = (bf16)((float)in[i] * scale * (float)norm_weight[i]);
    }
}

void simd_rms_norm(const float* input, const bf16* norm_weight, bf16* output, size_t seq_len, size_t X,
                   size_t X_padded, float eps) {
    const float inv_X = 1.0f / (float)X;
    #pragma omp parallel for num_threads(kVisionThreads) schedule(static) if(seq_len >= 8)
    for (int row = 0; row < (int)seq_len; row++) {
        const float* in = input + (size_t)row * X_padded;
        bf16* out = output + (size_t)row * X_padded;
        __m512 acc = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + SIMD <= X; i += SIMD) {
            const __m512 v = _mm512_loadu_ps(in + i);
            acc = _mm512_fmadd_ps(v, v, acc);
        }
        float ss = _mm512_reduce_add_ps(acc);
        for (; i < X; i++) ss += in[i] * in[i];
        const float scale = 1.0f / std::sqrt(ss * inv_X + eps);
        const __m512 s = _mm512_set1_ps(scale);
        for (i = 0; i + SIMD <= X; i += SIMD) {
            store_m512_to_bfloat16_rne(out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(in + i), s),
                                                             load_bfloat16_to_m512(norm_weight + i)));
        }
        for (; i < X; i++) out[i] = (bf16)(in[i] * scale * (float)norm_weight[i]);
    }
}

void simd_accumulate(const bf16* input, float* acc, size_t size) {
    const int chunks = (int)(size / CHUNK);
    #pragma omp parallel for num_threads(kVisionThreads) if(size >= PAR_MIN) schedule(static)
    for (int c = 0; c < chunks; c++) {
        const size_t i = (size_t)c * CHUNK;
        for (size_t j = 0; j < CHUNK; j += SIMD) {
            _mm512_storeu_ps(acc + i + j, _mm512_add_ps(_mm512_loadu_ps(acc + i + j), load_bfloat16_to_m512(input + i + j)));
        }
    }
    for (size_t i = (size_t)chunks * CHUNK; i < size; i++) acc[i] += (float)input[i];
}

void head_norm_rope(bf16* x,const bf16* w, const float* cos, const float* sin, size_t rows, int heads, int DH,
                    size_t row_stride, float eps) {
    const int half = DH / 2;      // channels per spatial dim
    const int quarter = half / 2; // rotate_half midpoint
    const float inv_DH = 1.0f / (float)DH;
    std::vector<float> wf(DH, 1.0f);
    if (w) for (int d = 0; d < DH; d++) wf[d] = (float)w[d];
    #pragma omp parallel for num_threads(kVisionThreads) schedule(static) if(rows >= 8)
    for (int r = 0; r < (int)rows; r++) {
        float v[256];
        float o[256];
        const float* c = cos ? cos + (size_t)r * DH : nullptr;
        const float* s = sin ? sin + (size_t)r * DH : nullptr;
        for (int h = 0; h < heads; h++) {
            bf16* p = x + (size_t)r * row_stride + (size_t)h * DH;
            float ss = 0.0f;
            for (int d = 0; d < DH; d++) {
                v[d] = (float)p[d];
                ss += v[d] * v[d];
            }
            const float scale = 1.0f / std::sqrt(ss * inv_DH + eps);
            for (int d = 0; d < DH; d++) v[d] = v[d] * scale * wf[d];
            if (c) {
                for (int b = 0; b < DH; b += half) {
                    for (int j = 0; j < quarter; j++) {
                        const float lo = v[b + j], hi = v[b + j + quarter];
                        o[b + j] = lo * c[b + j] - hi * s[b + j];
                        o[b + j + quarter] = hi * c[b + j + quarter] + lo * s[b + j + quarter];
                    }
                }
                for (int d = 0; d < DH; d++) p[d] = (bf16)o[d];
            } else {
                for (int d = 0; d < DH; d++) p[d] = (bf16)v[d];
            }
        }
    }
}

}  // namespace gemma4_moe_vision
