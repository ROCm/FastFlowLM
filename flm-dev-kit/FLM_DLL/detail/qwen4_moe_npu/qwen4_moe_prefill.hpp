// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen4_moe_prefill.hpp
/// \brief XDNA2 NPU-accelerated prefill pipeline for Qwen4-35B-A3B.
///        Reuses all 5 prefill xclbins (mm.xclbin, dequant_mm.xclbin, conv.xclbin,
///        GateDeltaNet_prefill.xclbin, attn.xclbin) from xclbins/<model_name>/
///        with automatic fallback to xclbins/Qwen3.6-35B-A3B-NPU2/.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "npu_utils/npu_utils.hpp"
#include "utils/avx512_util.hpp"
#include "utils/utils.hpp"
#include "qwen4_moe_model_def.hpp"
#include "qwen4_moe_npu_sequence.hpp"
#include "qwen4_moe_ops.hpp"

namespace qwen4_prefill_cpu {

static constexpr int max_prefill_thread = 4;

inline std::string resolve_xclbin_path(
    const LM_Config& config,
    const std::string& filename,
    bool allow_qwen36_fallback = true
) {
    if (config.exec_path.empty()) return "";
    if (!config.model_name.empty()) {
        std::string primary = utils::path_join(config.exec_path, "xclbins", config.model_name, filename);
        if (std::filesystem::exists(primary)) return primary;
        if (config.model_name.rfind("Qwen4-35B-A3B-NPU2", 0) == 0) {
            std::string base = utils::path_join(config.exec_path, "xclbins", "Qwen4-35B-A3B-NPU2", filename);
            if (std::filesystem::exists(base)) return base;
        }
    }
    if (allow_qwen36_fallback) {
        std::string fallback = utils::path_join(config.exec_path, "xclbins", "Qwen3.6-35B-A3B-NPU2", filename);
        if (std::filesystem::exists(fallback)) return fallback;
    }
    return "";
}

inline void f32_to_bf16(bf16* dst, const float* src, size_t length) {
    constexpr size_t simd_width = 16;
    constexpr size_t unroll = simd_width * 4;
    size_t i = 0;
    for (; i + unroll <= length; i += unroll) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + simd_width);
        __m512 v2 = _mm512_loadu_ps(src + i + simd_width * 2);
        __m512 v3 = _mm512_loadu_ps(src + i + simd_width * 3);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32o_bf16_512(v0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width), f32o_bf16_512(v1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width * 2), f32o_bf16_512(v2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width * 3), f32o_bf16_512(v3));
    }
    for (; i + simd_width <= length; i += simd_width) {
        __m512 v = _mm512_loadu_ps(src + i);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32o_bf16_512(v));
    }
    for (; i < length; ++i) {
        dst[i] = static_cast<bf16>(src[i]);
    }
}

inline void bf16_to_f32(float* dst, const bf16* src, size_t length) {
    constexpr size_t simd_width = 16;
    size_t i = 0;
    for (; i + simd_width <= length; i += simd_width) {
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm512_storeu_ps(dst + i, bf16o_fp32_512(b));
    }
    for (; i < length; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
}

inline void gated_residual_inject_bf16(
    float* hyper_inout,
    const bf16* block_out,
    const float* inject_weights,
    int seq_len,
    int hidden_size,
    int hc_count
) {
    const int hc_hidden = hc_count * hidden_size;
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (seq_len >= 4)
    for (int t = 0; t < seq_len; ++t) {
        float* ht = hyper_inout + static_cast<size_t>(t) * hc_hidden;
        const bf16* bt = block_out + static_cast<size_t>(t) * hidden_size;
        const float* wt = inject_weights + static_cast<size_t>(t) * hc_count;
        for (int c = 0; c < hc_count; ++c) {
            const float scale = wt[c];
            const __m512 vscale = _mm512_set1_ps(scale);
            float* hc = ht + static_cast<size_t>(c) * hidden_size;
            int d = 0;
            for (; d + 16 <= hidden_size; d += 16) {
                __m512 bv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(bt + d)));
                __m512 hv = _mm512_loadu_ps(hc + d);
                _mm512_storeu_ps(hc + d, _mm512_fmadd_ps(bv, vscale, hv));
            }
            for (; d < hidden_size; ++d) {
                hc[d] += static_cast<float>(bt[d]) * scale;
            }
        }
    }
}

template <typename WT>
inline __m512 load_w16(const WT* wp) {
    if constexpr (std::is_same_v<WT, float>) {
        return _mm512_loadu_ps(wp);
    } else {
        return bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
    }
}

// Row-major weight: w_ptr is [N, K], x is [M, K] bf16, y is [M, N] f32.
template <typename WT>
inline void cpu_mm_row(float* y, const WT* w_ptr, const bf16* x, int M, int K, int N) {
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (M >= 4)
    for (int m = 0; m < M; ++m) {
        const bf16* x_row = x + static_cast<size_t>(m) * K;
        float* y_row = y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) {
            const WT* w_row = w_ptr + static_cast<size_t>(n) * K;
            __m512 acc = _mm512_setzero_ps();
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_row + k)));
                acc = _mm512_fmadd_ps(xv, load_w16(w_row + k), acc);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (; k < K; ++k) s += static_cast<float>(x_row[k]) * static_cast<float>(w_row[k]);
            y_row[n] = s;
        }
    }
}

// Column-major weight: w_ptr is [K, N], x is [M, K] bf16, y is [M, N] f32.
template <typename WT>
inline void cpu_mm_col(float* y, const WT* w_ptr, const bf16* x, int M, int K, int N) {
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (M >= 4)
    for (int m = 0; m < M; ++m) {
        const bf16* x_row = x + static_cast<size_t>(m) * K;
        float* y_row = y + static_cast<size_t>(m) * N;
        std::fill(y_row, y_row + N, 0.0f);

        int k = 0;
        for (; k + 16 <= K; k += 16) {
            __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_row + k)));
            float xbuf[16];
            _mm512_storeu_ps(xbuf, xv);
            for (int ki = 0; ki < 16; ++ki) {
                const WT* w_row_k = w_ptr + static_cast<size_t>(k + ki) * N;
                const __m512 vxk = _mm512_set1_ps(xbuf[ki]);
                int n = 0;
                for (; n + 16 <= N; n += 16) {
                    __m512 wy = _mm512_loadu_ps(y_row + n);
                    wy = _mm512_fmadd_ps(vxk, load_w16(w_row_k + n), wy);
                    _mm512_storeu_ps(y_row + n, wy);
                }
                for (; n < N; ++n) {
                    y_row[n] += xbuf[ki] * static_cast<float>(w_row_k[n]);
                }
            }
        }
        for (; k < K; ++k) {
            const float xk = static_cast<float>(x_row[k]);
            const WT* w_row_k = w_ptr + static_cast<size_t>(k) * N;
            for (int n = 0; n < N; ++n) {
                y_row[n] += xk * static_cast<float>(w_row_k[n]);
            }
        }
    }
}

inline void activate_a(float* y, const float* A_neg_exp, const float* dt_bias, int L, int D) {
    const __m512 one_vec = _mm512_set1_ps(1.0f);
    const __m512 thresh_hi = _mm512_set1_ps(20.0f);
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (L >= 16)
    for (int l = 0; l < L; ++l) {
        float* y_row = y + static_cast<size_t>(l) * D;
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            __m512 y_vec = _mm512_loadu_ps(y_row + i);
            __m512 dt_vec = _mm512_loadu_ps(dt_bias + i);
            __m512 A_vec = _mm512_loadu_ps(A_neg_exp + i);
            __m512 sum_vec = _mm512_add_ps(y_vec, dt_vec);
            __mmask16 hi_mask = _mm512_cmp_ps_mask(sum_vec, thresh_hi, _CMP_GT_OQ);
            __m512 softplus_small = _mm512_log_ps_approx(_mm512_add_ps(one_vec, _mm512_exp_ps_corrected(sum_vec)));
            __m512 softplus_vec = _mm512_mask_blend_ps(hi_mask, softplus_small, sum_vec);
            __m512 res_vec = _mm512_exp_ps_corrected(_mm512_mul_ps(A_vec, softplus_vec));
            _mm512_storeu_ps(y_row + i, res_vec);
        }
        for (; i < D; ++i) {
            float sum = y_row[i] + dt_bias[i];
            float sp = (sum > 20.0f) ? sum : std::log1p(std::exp(sum));
            y_row[i] = std::exp(A_neg_exp[i] * sp);
        }
    }
}

inline void activate_b(float* y, int L, int D) {
    const __m512 one_vec = _mm512_set1_ps(1.0f);
    const __m512 zero_vec = _mm512_setzero_ps();
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (L >= 16)
    for (int l = 0; l < L; ++l) {
        float* y_row = y + static_cast<size_t>(l) * D;
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            __m512 y_vec = _mm512_loadu_ps(y_row + i);
            __m512 exp_neg = _mm512_exp_ps_corrected(_mm512_sub_ps(zero_vec, y_vec));
            _mm512_storeu_ps(y_row + i, _mm512_div_ps(one_vec, _mm512_add_ps(one_vec, exp_neg)));
        }
        for (; i < D; ++i) {
            y_row[i] = 1.0f / (1.0f + std::exp(-y_row[i]));
        }
    }
}

inline void sigmoid_bf16(bf16* y, const bf16* x, size_t length) {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= length; i += 16) {
        __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i)));
        __m512 res = _mm512_div_ps(v_one, _mm512_add_ps(v_one, _mm512_exp_ps_corrected(_mm512_sub_ps(v_zero, xv))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), f32o_bf16_512(res));
    }
    for (; i < length; ++i) {
        float val = static_cast<float>(x[i]);
        y[i] = static_cast<bf16>(1.0f / (1.0f + std::exp(-val)));
    }
}

inline void sigmoid_f32_inplace(float* y, size_t length) {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= length; i += 16) {
        __m512 xv = _mm512_loadu_ps(y + i);
        __m512 res = _mm512_div_ps(v_one, _mm512_add_ps(v_one, _mm512_exp_ps_corrected(_mm512_sub_ps(v_zero, xv))));
        _mm512_storeu_ps(y + i, res);
    }
    for (; i < length; ++i) {
        y[i] = 1.0f / (1.0f + std::exp(-y[i]));
    }
}

/// Qwen4 GatedDeltaNet RMSNormGated:
///   x[r, i] = (x[r, i] / sqrt(mean(x[r]^2) + eps)) * w[i] * act(raw_gate[r, i])
/// where act = sigmoid (Qwen4 default) or silu.
inline void qwen4_gated_rms_norm_bf16(
    bf16* x_inout,
    const bf16* raw_gate,
    const bf16* w_ptr,
    int num_rows,
    int head_dim,
    float eps,
    bool use_sigmoid_gate
) {
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (num_rows >= 32)
    for (int r = 0; r < num_rows; ++r) {
        bf16* x_row = x_inout + static_cast<size_t>(r) * head_dim;
        const bf16* g_row = raw_gate + static_cast<size_t>(r) * head_dim;

        __m512 sum_xx_vec = _mm512_setzero_ps();
        int i = 0;
        for (; i + 16 <= head_dim; i += 16) {
            __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_row + i)));
            sum_xx_vec = _mm512_fmadd_ps(xv, xv, sum_xx_vec);
        }
        float sum_xx = _mm512_reduce_add_ps(sum_xx_vec);
        for (; i < head_dim; ++i) {
            float v = static_cast<float>(x_row[i]);
            sum_xx += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(sum_xx / static_cast<float>(head_dim) + eps);
        const __m512 inv_rms_vec = _mm512_set1_ps(inv_rms);

        i = 0;
        for (; i + 16 <= head_dim; i += 16) {
            __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_row + i)));
            __m512 wv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_ptr + i)));
            __m512 gv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(g_row + i)));
            __m512 yv = _mm512_mul_ps(_mm512_mul_ps(xv, wv), inv_rms_vec);
            __m512 sig = _mm512_div_ps(v_one, _mm512_add_ps(v_one, _mm512_exp_ps_corrected(_mm512_sub_ps(v_zero, gv))));
            __m512 gate_act = use_sigmoid_gate ? sig : _mm512_mul_ps(gv, sig);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_row + i), f32o_bf16_512(_mm512_mul_ps(yv, gate_act)));
        }
        for (; i < head_dim; ++i) {
            float y = static_cast<float>(x_row[i]) * static_cast<float>(w_ptr[i]) * inv_rms;
            float g = static_cast<float>(g_row[i]);
            float sig = 1.0f / (1.0f + std::exp(-g));
            float ga = use_sigmoid_gate ? sig : (g * sig);
            x_row[i] = static_cast<bf16>(y * ga);
        }
    }
}

inline void elementwise_mul_bf16(bf16* dst, const bf16* src_0, const bf16* src_1, size_t length) {
    constexpr size_t simd_width = 16;
    constexpr size_t unroll = simd_width * 4;
    size_t i = 0;
    for (; i + unroll <= length; i += unroll) {
        __m512 r0 = _mm512_mul_ps(
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_0 + i))),
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_1 + i))));
        __m512 r1 = _mm512_mul_ps(
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_0 + i + simd_width))),
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_1 + i + simd_width))));
        __m512 r2 = _mm512_mul_ps(
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_0 + i + simd_width * 2))),
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_1 + i + simd_width * 2))));
        __m512 r3 = _mm512_mul_ps(
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_0 + i + simd_width * 3))),
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_1 + i + simd_width * 3))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32o_bf16_512(r0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width), f32o_bf16_512(r1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width * 2), f32o_bf16_512(r2));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + simd_width * 3), f32o_bf16_512(r3));
    }
    for (; i + simd_width <= length; i += simd_width) {
        __m512 r = _mm512_mul_ps(
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_0 + i))),
            bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_1 + i))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), f32o_bf16_512(r));
    }
    for (; i < length; ++i) {
        dst[i] = static_cast<bf16>(static_cast<float>(src_0[i]) * static_cast<float>(src_1[i]));
    }
}

inline void elementwise_mul_scale_f32(float* dst, const bf16* src, float scale, size_t length) {
    const __m512 sv = _mm512_set1_ps(scale);
    size_t i = 0;
    for (; i + 16 <= length; i += 16) {
        __m512 av = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        _mm512_storeu_ps(dst + i, _mm512_mul_ps(av, sv));
    }
    for (; i < length; ++i) {
        dst[i] = static_cast<float>(src[i]) * scale;
    }
}

inline void elementwise_mac_scale_f32(float* dst, const bf16* src, float scale, size_t length) {
    const __m512 sv = _mm512_set1_ps(scale);
    size_t i = 0;
    for (; i + 16 <= length; i += 16) {
        __m512 av = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
        __m512 dv = _mm512_loadu_ps(dst + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(av, sv, dv));
    }
    for (; i < length; ++i) {
        dst[i] += static_cast<float>(src[i]) * scale;
    }
}

// Fused SwiGLU on interleaved (up, gate) slices of width `slice_size`.
inline void exp_glu_bf16(bf16* dst, const bf16* up_gate, int L, int intermediate_size, int slice_size) {
    const int num_slices = intermediate_size / slice_size;
    const int slice_stride = 2 * slice_size;
    const __m512 v_one = _mm512_set1_ps(1.0f);
    const __m512 v_zero = _mm512_setzero_ps();

    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (L >= 8)
    for (int l = 0; l < L; ++l) {
        const bf16* ug_row = up_gate + static_cast<size_t>(l) * intermediate_size * 2;
        bf16* dst_row = dst + static_cast<size_t>(l) * intermediate_size;
        for (int s = 0; s < num_slices; ++s) {
            const bf16* up_slice = ug_row + static_cast<size_t>(s) * slice_stride;
            const bf16* gate_slice = up_slice + slice_size;
            bf16* out_slice = dst_row + static_cast<size_t>(s) * slice_size;
            int i = 0;
            for (; i + 16 <= slice_size; i += 16) {
                __m512 up_v = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(up_slice + i)));
                __m512 gate_v = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate_slice + i)));
                __m512 denom = _mm512_add_ps(v_one, _mm512_exp_ps_corrected(_mm512_sub_ps(v_zero, gate_v)));
                __m512 silu = _mm512_div_ps(gate_v, denom);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_slice + i), f32o_bf16_512(_mm512_mul_ps(up_v, silu)));
            }
            for (; i < slice_size; ++i) {
                float u = static_cast<float>(up_slice[i]);
                float g = static_cast<float>(gate_slice[i]);
                out_slice[i] = static_cast<bf16>(u * (g / (1.0f + std::exp(-g))));
            }
        }
    }
}

/// Per-head RMSNorm (with pre-baked `1 + w` weights) + partial RoPE in-place on [L, row_dim] bf16.
inline void rope_rms_batch_bf16(
    bf16* tensor,
    int row_dim,
    int L,
    int past_len,
    int num_heads,
    const bf16* rms_w_plus1,
    int rope_dim,
    int head_dim,
    float eps,
    const float* inv_freq
) {
    const int half_rope = rope_dim / 2;
    #pragma omp parallel for num_threads(max_prefill_thread) schedule(static) if (L >= 4)
    for (int ll = 0; ll < L; ++ll) {
        std::vector<float> local_cos(half_rope);
        std::vector<float> local_sin(half_rope);
        const float pos = static_cast<float>(past_len + ll);
        for (int j = 0; j < half_rope; ++j) {
            float angle = inv_freq[j] * pos;
            local_cos[j] = std::cos(angle);
            local_sin[j] = std::sin(angle);
        }

        bf16* x_token = tensor + static_cast<size_t>(ll) * row_dim;
        for (int h = 0; h < num_heads; ++h) {
            bf16* x_head = x_token + static_cast<size_t>(h) * head_dim;

            __m512 sum_xx_vec = _mm512_setzero_ps();
            int i = 0;
            for (; i + 16 <= head_dim; i += 16) {
                __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_head + i)));
                sum_xx_vec = _mm512_fmadd_ps(xv, xv, sum_xx_vec);
            }
            float sum_xx = _mm512_reduce_add_ps(sum_xx_vec);
            for (; i < head_dim; ++i) {
                float v = static_cast<float>(x_head[i]);
                sum_xx += v * v;
            }
            const float inv_rms = 1.0f / std::sqrt(sum_xx / static_cast<float>(head_dim) + eps);
            const __m512 inv_rms_vec = _mm512_set1_ps(inv_rms);

            i = 0;
            for (; i + 16 <= head_dim; i += 16) {
                __m512 xv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_head + i)));
                __m512 wv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rms_w_plus1 + i)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_head + i), f32o_bf16_512(_mm512_mul_ps(_mm512_mul_ps(xv, wv), inv_rms_vec)));
            }
            for (; i < head_dim; ++i) {
                x_head[i] = static_cast<bf16>(static_cast<float>(rms_w_plus1[i]) * static_cast<float>(x_head[i]) * inv_rms);
            }

            bf16* x_left = x_head;
            bf16* x_right = x_head + half_rope;
            i = 0;
            for (; i + 16 <= half_rope; i += 16) {
                __m512 Lv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_left + i)));
                __m512 Rv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_right + i)));
                __m512 C = _mm512_loadu_ps(local_cos.data() + i);
                __m512 S = _mm512_loadu_ps(local_sin.data() + i);
                __m512 newL = _mm512_sub_ps(_mm512_mul_ps(Lv, C), _mm512_mul_ps(Rv, S));
                __m512 newR = _mm512_add_ps(_mm512_mul_ps(Lv, S), _mm512_mul_ps(Rv, C));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_left + i), f32o_bf16_512(newL));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(x_right + i), f32o_bf16_512(newR));
            }
            for (; i < half_rope; ++i) {
                float Lf = static_cast<float>(x_left[i]);
                float Rf = static_cast<float>(x_right[i]);
                float c = local_cos[i];
                float s = local_sin[i];
                x_left[i] = static_cast<bf16>(Lf * c - Rf * s);
                x_right[i] = static_cast<bf16>(Lf * s + Rf * c);
            }
        }
    }
}

/// Host AVX-512 QSA sparse GQA attention + sigmoid(gate) multiply for L_total > indexer_budget.
/// Writes BF16 [L, num_heads * head_dim] directly ready for NPU o_proj.
inline void qsa_sparse_attention_bf16(
    bf16* out_bf16,
    const bf16* q_bf16,
    const bf16* g_sigmoid_bf16,
    const bf16* k_cache,
    const bf16* v_cache,
    const std::vector<std::vector<int>>& selected_indices,
    int L,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_len
) {
    const int DQ = num_heads * head_dim;
    const int DK = num_kv_heads * head_dim;
    const int DV = num_kv_heads * head_dim;
    const int num_kv_groups = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    #pragma omp parallel for num_threads(max_prefill_thread) schedule(dynamic) collapse(2) if (L * num_heads >= 8)
    for (int t = 0; t < L; ++t) {
        for (int h = 0; h < num_heads; ++h) {
            const auto& kv_idx = selected_indices[t];
            const int n_kv = static_cast<int>(kv_idx.size());
            const int kv_h = h / num_kv_groups;
            const bf16* qh_b = q_bf16 + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;
            const bf16* gh_b = g_sigmoid_bf16 + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;
            bf16* oh_b = out_bf16 + static_cast<size_t>(t) * DQ + static_cast<size_t>(h) * head_dim;

            std::vector<float> qh(head_dim);
            bf16_to_f32(qh.data(), qh_b, head_dim);

            std::vector<float> logits(n_kv);
            float max_score = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < n_kv; ++i) {
                const int pos = kv_idx[i];
                if (pos < 0 || pos >= max_len) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                const bf16* kh_b = k_cache + static_cast<size_t>(pos) * DK + static_cast<size_t>(kv_h) * head_dim;
                __m512 acc = _mm512_setzero_ps();
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    __m512 qv = _mm512_loadu_ps(qh.data() + d);
                    __m512 kv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kh_b + d)));
                    acc = _mm512_fmadd_ps(qv, kv, acc);
                }
                float dot = _mm512_reduce_add_ps(acc);
                for (; d < head_dim; ++d) dot += qh[d] * static_cast<float>(kh_b[d]);
                float sc = dot * scale;
                logits[i] = sc;
                if (sc > max_score) max_score = sc;
            }

            float denom = 0.0f;
            for (int i = 0; i < n_kv; ++i) {
                float p = std::exp(logits[i] - max_score);
                logits[i] = p;
                denom += p;
            }
            const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;

            std::vector<float> oh(head_dim, 0.0f);
            for (int i = 0; i < n_kv; ++i) {
                const int pos = kv_idx[i];
                if (pos < 0 || pos >= max_len) continue;
                const float prob = logits[i] * inv_denom;
                const __m512 pv = _mm512_set1_ps(prob);
                const bf16* vh_b = v_cache + static_cast<size_t>(pos) * DV + static_cast<size_t>(kv_h) * head_dim;
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    __m512 ov = _mm512_loadu_ps(oh.data() + d);
                    __m512 vv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vh_b + d)));
                    _mm512_storeu_ps(oh.data() + d, _mm512_fmadd_ps(pv, vv, ov));
                }
                for (; d < head_dim; ++d) oh[d] += prob * static_cast<float>(vh_b[d]);
            }

            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m512 ov = _mm512_loadu_ps(oh.data() + d);
                __m512 gv = bf16o_fp32_512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(gh_b + d)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(oh_b + d), f32o_bf16_512(_mm512_mul_ps(ov, gv)));
            }
            for (; d < head_dim; ++d) {
                oh_b[d] = static_cast<bf16>(oh[d] * static_cast<float>(gh_b[d]));
            }
        }
    }
}

struct moe_routing {
    int L = 0;
    int num_activate_experts = 0;
    std::vector<int> topk_ids;
    std::vector<float> topk_weights;
    std::vector<std::vector<int>> expert_tokens;

    int count(int expert) const { return static_cast<int>(expert_tokens[expert].size()); }
};

struct moe_task {
    int expert_id = 0;
    std::vector<int> token_ids;
    std::vector<float> weights;
};

inline moe_routing moe_gate(
    const float* experts_score,
    int L,
    int num_experts,
    int num_activate_experts,
    bool norm_topk_prob
) {
    moe_routing out;
    out.L = L;
    out.num_activate_experts = num_activate_experts;
    out.topk_ids.assign(static_cast<size_t>(L) * num_activate_experts, 0);
    out.topk_weights.assign(static_cast<size_t>(L) * num_activate_experts, 0.0f);
    out.expert_tokens.assign(num_experts, {});

    std::vector<std::vector<std::vector<int>>> local_tokens(max_prefill_thread);

    #pragma omp parallel num_threads(max_prefill_thread)
    {
        const int tid = omp_get_thread_num();
        local_tokens[tid].assign(num_experts, {});
        std::vector<int> idx(num_experts);
        std::vector<float> sel_w(num_activate_experts);

        #pragma omp for schedule(static)
        for (int l = 0; l < L; ++l) {
            const float* row = experts_score + static_cast<size_t>(l) * num_experts;
            float max_v = row[0];
            for (int e = 1; e < num_experts; ++e) max_v = std::max(max_v, row[e]);
            float denom = 0.0f;
            for (int e = 0; e < num_experts; ++e) denom += std::exp(row[e] - max_v);
            const float inv_denom = 1.0f / denom;

            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(
                idx.begin(), idx.begin() + num_activate_experts, idx.end(),
                [&](int a, int b) {
                    if (row[a] != row[b]) return row[a] > row[b];
                    return a < b;
                }
            );

            float sel_sum = 0.0f;
            int* ids_row = out.topk_ids.data() + static_cast<size_t>(l) * num_activate_experts;
            float* w_row = out.topk_weights.data() + static_cast<size_t>(l) * num_activate_experts;
            for (int k = 0; k < num_activate_experts; ++k) {
                int e = idx[k];
                float p = std::exp(row[e] - max_v) * inv_denom;
                ids_row[k] = e;
                sel_w[k] = p;
                sel_sum += p;
                local_tokens[tid][e].push_back(l);
            }

            const float scale = (norm_topk_prob && sel_sum > 0.0f) ? (1.0f / sel_sum) : 1.0f;
            for (int k = 0; k < num_activate_experts; ++k) {
                w_row[k] = sel_w[k] * scale;
            }
        }
    }

    for (int t = 0; t < max_prefill_thread; ++t) {
        if (local_tokens[t].empty()) continue;
        for (int e = 0; e < num_experts; ++e) {
            auto& dst = out.expert_tokens[e];
            const auto& src = local_tokens[t][e];
            dst.insert(dst.end(), src.begin(), src.end());
        }
    }
    return out;
}

inline std::vector<moe_task> pack_moe_tasks(const moe_routing& r, int num_experts) {
    std::vector<moe_task> tasks;
    auto weight_for = [&](int token, int expert) -> float {
        const int* ids = r.topk_ids.data() + static_cast<size_t>(token) * r.num_activate_experts;
        for (int k = 0; k < r.num_activate_experts; ++k) {
            if (ids[k] == expert) {
                return r.topk_weights[static_cast<size_t>(token) * r.num_activate_experts + k];
            }
        }
        return 0.0f;
    };
    for (int e = 0; e < num_experts; ++e) {
        const auto& tokens = r.expert_tokens[e];
        if (tokens.empty()) continue;
        moe_task task;
        task.expert_id = e;
        task.token_ids = tokens;
        task.weights.reserve(tokens.size());
        for (int tok : tokens) task.weights.push_back(weight_for(tok, e));
        tasks.push_back(std::move(task));
    }
    return tasks;
}

}  // namespace qwen4_prefill_cpu

// ============================================================================
// NPU Prefill Sub-Contexts
// ============================================================================

struct qwen4_moe_common_buffers {
    buffer<bf16> x;
    buffer<bf16> gate;
    buffer<bf16> after_mix;
};

struct qwen4_moe_linear_block_prefill_context {
    int L_padded_old = -1;
    int L_old = -1;
    const qwen4_moe_desc* desc = nullptr;
    qwen4_moe_npu_sequence* seq_gen = nullptr;
    qwen4_moe_common_buffers* common_bufs = nullptr;

    npu_app linear_qkv_proj;
    npu_app linear_g_proj;
    npu_app linear_o_proj;
    npu_app conv1d;
    npu_app deltanet;

    buffer<bf16> qkv;
    buffer<bf16> conv_qkv;
    buffer<float> alpha_beta;

    qwen4_moe_linear_block_prefill_context(
        const qwen4_moe_desc* desc_in,
        qwen4_moe_npu_sequence* seq_gen_in,
        qwen4_moe_common_buffers* common_bufs_in,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* conv1d_app_manager,
        npu_app_manager* gate_delta_net_manager
    ) : desc(desc_in), seq_gen(seq_gen_in), common_bufs(common_bufs_in) {
        linear_qkv_proj = gemm_app_manager->create_app();
        linear_g_proj = gemm_app_manager->create_app();
        linear_o_proj = gemm_app_manager->create_app();
        conv1d = conv1d_app_manager->create_app();
        deltanet = gate_delta_net_manager->create_app();
    }

    buffer<bf16> forward(
        int L,
        buffer<u8>& proj_weights,
        buffer<bf16>& ssm_weights,
        buffer<bf16>& linear_cache,
        bool use_sigmoid_gate
    ) {
        const int L_padded = ((L + 511) / 512) * 512;
        if (L_padded_old != L_padded) {
            seq_gen->gen_dequant_mm_512(
                linear_qkv_proj.seq(), L_padded, desc->D, desc->Linear_DQKV,
                desc->get_linear_qkv_offset(),
                static_cast<size_t>(desc->conv_kernel_size - 1) * desc->Linear_DQKV,
                /*rtp_act=*/0, flm_q4k
            );
            // CRITICAL: Qwen4 uses sigmoid (not silu) for GatedDeltaNet output gate, so rtp_act MUST be 0!
            seq_gen->gen_dequant_mm_512(
                linear_g_proj.seq(), L_padded, desc->D, desc->Linear_DV,
                desc->get_linear_g_offset(), 0,
                /*rtp_act=*/0, flm_q4k
            );
            seq_gen->gen_dequant_mm_512(
                linear_o_proj.seq(), L_padded, desc->Linear_DV, desc->D,
                desc->get_linear_o_offset(), 0,
                /*rtp_act=*/0, flm_q4k
            );
            seq_gen->gen_conv1d_seq(
                conv1d.seq(),
                static_cast<uint32_t>(L_padded + (desc->conv_kernel_size - 1)),
                desc->Linear_DQKV,
                static_cast<uint32_t>(L_padded),
                0
            );
            qkv = linear_qkv_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded + desc->conv_kernel_size - 1) * desc->Linear_DQKV);
            conv_qkv = linear_qkv_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->Linear_DQKV);
            alpha_beta = linear_qkv_proj.create_bo_buffer<float>(static_cast<size_t>(L_padded) * desc->linear_num_v_heads * 2);
            std::memset(alpha_beta.data(), 0, alpha_beta.size() * sizeof(float));
        }
        if (L_old != L || L_padded_old != L_padded) {
            seq_gen->gen_deltanet_prefill_seq(deltanet.seq(), static_cast<uint32_t>(L), static_cast<uint32_t>(L_padded));
        }
        L_padded_old = L_padded;
        L_old = L;

        // 1. NPU qkv_proj + g_proj (linear, rtp_act=0)
        linear_qkv_proj(qkv, common_bufs->x, proj_weights);
        auto g_run = linear_g_proj.create_run(common_bufs->gate, common_bufs->x, proj_weights);
        g_run.start();

        // While g_proj runs on NPU, prepare conv1d history state in qkv[0..3*Linear_DQKV)
        qkv.sync_from_device();
        linear_cache.sync_from_device();
        const size_t hist_elems = static_cast<size_t>(desc->conv_kernel_size - 1) * desc->Linear_DQKV;
        std::memcpy(qkv.data(), linear_cache.data(), hist_elems * sizeof(bf16));
        std::memcpy(linear_cache.data(), qkv.data() + static_cast<size_t>(L) * desc->Linear_DQKV, hist_elems * sizeof(bf16));
        linear_cache.sync_to_device();
        qkv.sync_to_device();

        flm::npu::wait_for_completion(g_run, "qwen4_linear_g_proj");
        common_bufs->gate.sync_from_device();

        // 2. NPU conv.xclbin overlapped with host alpha/beta projection + activation
        auto conv_run = conv1d.create_run(conv_qkv, qkv, ssm_weights);
        conv_run.start();

        float* alpha_ptr = alpha_beta.data();
        float* beta_ptr = alpha_ptr + alpha_beta.size() / 2;
        const int L_ssm_padded = ((L + 127) / 128) * 128;
        qwen4_prefill_cpu::cpu_mm_col<bf16>(
            alpha_ptr,
            ssm_weights.data() + desc->get_linear_alpha_offset() / sizeof(bf16),
            common_bufs->x.data(),
            L, static_cast<int>(desc->D), static_cast<int>(desc->linear_num_v_heads)
        );
        qwen4_prefill_cpu::cpu_mm_col<bf16>(
            beta_ptr,
            ssm_weights.data() + desc->get_linear_beta_offset() / sizeof(bf16),
            common_bufs->x.data(),
            L, static_cast<int>(desc->D), static_cast<int>(desc->linear_num_v_heads)
        );
        if (L_ssm_padded > L) {
            const size_t tail = static_cast<size_t>(L_ssm_padded - L) * desc->linear_num_v_heads;
            std::memset(alpha_ptr + static_cast<size_t>(L) * desc->linear_num_v_heads, 0, tail * sizeof(float));
            std::memset(beta_ptr + static_cast<size_t>(L) * desc->linear_num_v_heads, 0, tail * sizeof(float));
        }
        qwen4_prefill_cpu::activate_a(
            alpha_ptr,
            reinterpret_cast<const float*>(ssm_weights.data() + desc->get_linear_A_offset() / sizeof(bf16)),
            reinterpret_cast<const float*>(ssm_weights.data() + desc->get_linear_dt_offset() / sizeof(bf16)),
            L_ssm_padded, static_cast<int>(desc->linear_num_v_heads)
        );
        qwen4_prefill_cpu::activate_b(beta_ptr, L_ssm_padded, static_cast<int>(desc->linear_num_v_heads));
        alpha_beta.sync_to_device();

        flm::npu::wait_for_completion(conv_run, "qwen4_linear_conv1d");

        // 3. NPU GateDeltaNet_prefill.xclbin (updates recurrent state S in linear_cache in-place)
        deltanet(linear_cache, conv_qkv, alpha_beta, common_bufs->after_mix);
        common_bufs->after_mix.sync_from_device();

        // 4. Host Qwen4 Gated RMSNorm (sigmoid gate) -> NPU o_proj
        const bf16* ssm_norm_ptr = ssm_weights.data() + desc->get_linear_ssm_norm_offset() / sizeof(bf16);
        qwen4_prefill_cpu::qwen4_gated_rms_norm_bf16(
            common_bufs->after_mix.data(),
            common_bufs->gate.data(),
            ssm_norm_ptr,
            L * static_cast<int>(desc->linear_num_v_heads),
            static_cast<int>(desc->linear_v_head_dim),
            desc->rms_norm_eps,
            use_sigmoid_gate
        );
        if (L_padded > L) {
            std::memset(
                common_bufs->after_mix.data() + static_cast<size_t>(L) * desc->Linear_DV,
                0,
                static_cast<size_t>(L_padded - L) * desc->Linear_DV * sizeof(bf16)
            );
        }
        common_bufs->after_mix.sync_to_device();

        linear_o_proj(common_bufs->x, common_bufs->after_mix, ssm_weights);
        common_bufs->x.sync_from_device();

        return buffer<bf16>(common_bufs->x.data(), static_cast<size_t>(L) * desc->D);
    }
};

struct qwen4_moe_attn_block_prefill_context {
    const qwen4_moe_desc* desc = nullptr;
    qwen4_moe_npu_sequence* seq_gen = nullptr;
    qwen4_moe_common_buffers* common_bufs = nullptr;

    int L_padded_old = -1;
    int L_begin_old = -1;
    uint32_t max_l_old = 0;

    npu_app q_proj;
    npu_app k_proj;
    npu_app v_proj;
    npu_app g_proj;
    npu_app o_proj;
    npu_app mha;

    buffer<bf16> q;
    buffer<bf16> k;
    buffer<bf16> v;
    buffer<bf16> g;
    buffer<bf16> g_sigmoid;

    qwen4_moe_attn_block_prefill_context(
        const qwen4_moe_desc* desc_in,
        qwen4_moe_npu_sequence* seq_gen_in,
        qwen4_moe_common_buffers* common_bufs_in,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* mha_app_manager
    ) : desc(desc_in), seq_gen(seq_gen_in), common_bufs(common_bufs_in) {
        q_proj = gemm_app_manager->create_app();
        k_proj = gemm_app_manager->create_app();
        v_proj = gemm_app_manager->create_app();
        g_proj = gemm_app_manager->create_app();
        o_proj = gemm_app_manager->create_app();
        mha = mha_app_manager->create_app();
    }

    buffer<bf16> forward(
        int L,
        int past_len,
        const float* mixed_f32,
        buffer<u8>& proj_weights,
        const bf16* q_norm_plus1,
        const bf16* k_norm_plus1,
        buffer<bf16>& npu_kv_cache,
        buffer<bf16>& host_k_cache,
        buffer<bf16>& host_v_cache,
        qwen4_cpu::QSAIndexerState& qsa_state,
        const float* idx_q_proj,
        const float* idx_k_proj,
        const float* idx_q_norm,
        const float* idx_k_norm
    ) {
        const int L_padded = ((L + 511) / 512) * 512;
        const int L_total = past_len + L;
        const bool use_npu_mha = (L_total <= static_cast<int>(desc->indexer_budget));

        if (L_padded_old != L_padded) {
            seq_gen->gen_dequant_mm_512(q_proj.seq(), L_padded, desc->D, desc->DQ, desc->get_attn_q_offset(), 0, 0, flm_q4k);
            seq_gen->gen_dequant_mm_512(k_proj.seq(), L_padded, desc->D, desc->DK, desc->get_attn_k_offset(), 0, 0, flm_q4k);
            seq_gen->gen_dequant_mm_512(v_proj.seq(), L_padded, desc->D, desc->DV, desc->get_attn_v_offset(), 0, 0, flm_q4k);
            seq_gen->gen_dequant_mm_512(g_proj.seq(), L_padded, desc->D, desc->DQ, desc->get_attn_g_offset(), 0, 0, flm_q4k);
            seq_gen->gen_dequant_mm_512(o_proj.seq(), L_padded, desc->DQ, desc->D, desc->get_attn_o_offset(), 0, 0, flm_q4k);
            q = q_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->DQ);
            k = q_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->DK);
            v = q_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->DV);
            g = q_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->DQ);
            g_sigmoid = buffer<bf16>(static_cast<size_t>(L_padded) * desc->DQ);
        }
        if (use_npu_mha && (L_begin_old != past_len || L_padded_old != L_padded || max_l_old != seq_gen->MAX_L)) {
            seq_gen->gen_attn_seq(mha.seq(), static_cast<uint32_t>(past_len), static_cast<uint32_t>(L_padded));
            L_begin_old = past_len;
            max_l_old = seq_gen->MAX_L;
        }
        L_padded_old = L_padded;

        // 1. NPU Q/Gate/K/V projections overlapped with host Q/K RMSNorm + partial RoPE + sigmoid(gate)
        q_proj(q, common_bufs->x, proj_weights);
        q.sync_from_device();

        auto g_run = g_proj.create_run(g, common_bufs->x, proj_weights);
        g_run.start();
        qwen4_prefill_cpu::rope_rms_batch_bf16(
            q.data(), static_cast<int>(desc->DQ), L, past_len,
            static_cast<int>(desc->num_heads), q_norm_plus1,
            static_cast<int>(desc->RoPE_DIM), static_cast<int>(desc->DH),
            desc->rms_norm_eps, desc->inv_freq.data()
        );
        if (use_npu_mha) {
            if (L_padded > L) {
                std::memset(q.data() + static_cast<size_t>(L) * desc->DQ, 0, static_cast<size_t>(L_padded - L) * desc->DQ * sizeof(bf16));
            }
            q.sync_to_device();
        }
        flm::npu::wait_for_completion(g_run, "qwen4_attn_g_proj");
        g.sync_from_device();

        auto k_run = k_proj.create_run(k, common_bufs->x, proj_weights);
        k_run.start();
        qwen4_prefill_cpu::sigmoid_bf16(g_sigmoid.data(), g.data(), static_cast<size_t>(L) * desc->DQ);
        flm::npu::wait_for_completion(k_run, "qwen4_attn_k_proj");
        k.sync_from_device();

        auto v_run = v_proj.create_run(v, common_bufs->x, proj_weights);
        v_run.start();
        qwen4_prefill_cpu::rope_rms_batch_bf16(
            k.data(), static_cast<int>(desc->DK), L, past_len,
            static_cast<int>(desc->num_kv_heads), k_norm_plus1,
            static_cast<int>(desc->RoPE_DIM), static_cast<int>(desc->DH),
            desc->rms_norm_eps, desc->inv_freq.data()
        );
        flm::npu::wait_for_completion(v_run, "qwen4_attn_v_proj");
        v.sync_from_device();

        // 2. Write K/V into host caches (authoritative for state API & decode) and sync to NPU KV BO
        std::memcpy(host_k_cache.data() + static_cast<size_t>(past_len) * desc->DK, k.data(), static_cast<size_t>(L) * desc->DK * sizeof(bf16));
        std::memcpy(host_v_cache.data() + static_cast<size_t>(past_len) * desc->DV, v.data(), static_cast<size_t>(L) * desc->DV * sizeof(bf16));

        const bool has_indexer = (idx_q_proj != nullptr && idx_k_proj != nullptr && idx_q_norm != nullptr && idx_k_norm != nullptr);

        // 3. Attention: NPU FlashAttention (attn.xclbin) when L_total <= indexer_budget,
        //               else host QSA sparse attention over top-k selected indices.
        if (use_npu_mha) {
            const size_t half = npu_kv_cache.size() / 2;
            // Sync full [0..L_total) from host caches so any prior decode steps are coherent in the NPU BO
            std::memcpy(npu_kv_cache.data(), host_k_cache.data(), static_cast<size_t>(L_total) * desc->DK * sizeof(bf16));
            std::memcpy(npu_kv_cache.data() + half, host_v_cache.data(), static_cast<size_t>(L_total) * desc->DV * sizeof(bf16));
            const size_t k_end_pad = std::min<size_t>(seq_gen->MAX_L, static_cast<size_t>(((L_total + 511) / 512) * 512 + 128));
            if (k_end_pad > static_cast<size_t>(L_total)) {
                const size_t z_rows = k_end_pad - static_cast<size_t>(L_total);
                std::memset(npu_kv_cache.data() + static_cast<size_t>(L_total) * desc->DK, 0, z_rows * desc->DK * sizeof(bf16));
                std::memset(npu_kv_cache.data() + half + static_cast<size_t>(L_total) * desc->DV, 0, z_rows * desc->DV * sizeof(bf16));
            }
            npu_kv_cache.sync_to_device();

            // Overlap QSA indexer key compression with NPU FlashAttention!
            auto mha_run = mha.create_run(common_bufs->after_mix, q, npu_kv_cache);
            mha_run.start();
            if (has_indexer) {
                std::vector<std::vector<int>> dummy_sel;
                qwen4_cpu::qsa_indexer_forward(
                    dummy_sel, qsa_state, mixed_f32,
                    idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm,
                    desc->inv_freq.data(), L, past_len, static_cast<int>(desc->D),
                    static_cast<int>(desc->indexer_n_heads), static_cast<int>(desc->indexer_head_dim),
                    static_cast<int>(desc->RoPE_DIM), static_cast<int>(desc->indexer_budget),
                    static_cast<int>(desc->indexer_compress_ratio), desc->rms_norm_eps
                );
            }
            flm::npu::wait_for_completion(mha_run, "qwen4_attn_mha");
            common_bufs->after_mix.sync_from_device();

            qwen4_prefill_cpu::elementwise_mul_bf16(
                g.data(), g_sigmoid.data(), common_bufs->after_mix.data(),
                static_cast<size_t>(L) * desc->DQ
            );
        } else {
            std::vector<std::vector<int>> selected_indices;
            if (has_indexer) {
                qwen4_cpu::qsa_indexer_forward(
                    selected_indices, qsa_state, mixed_f32,
                    idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm,
                    desc->inv_freq.data(), L, past_len, static_cast<int>(desc->D),
                    static_cast<int>(desc->indexer_n_heads), static_cast<int>(desc->indexer_head_dim),
                    static_cast<int>(desc->RoPE_DIM), static_cast<int>(desc->indexer_budget),
                    static_cast<int>(desc->indexer_compress_ratio), desc->rms_norm_eps
                );
            } else {
                selected_indices.resize(L);
                for (int t = 0; t < L; ++t) {
                    int n = std::min(past_len + t + 1, static_cast<int>(seq_gen->MAX_L));
                    selected_indices[t].resize(n);
                    std::iota(selected_indices[t].begin(), selected_indices[t].end(), 0);
                }
            }
            qwen4_prefill_cpu::qsa_sparse_attention_bf16(
                g.data(), q.data(), g_sigmoid.data(),
                host_k_cache.data(), host_v_cache.data(),
                selected_indices, L,
                static_cast<int>(desc->num_heads), static_cast<int>(desc->num_kv_heads),
                static_cast<int>(desc->DH), static_cast<int>(seq_gen->MAX_L)
            );
        }

        // 4. NPU o_proj
        if (L_padded > L) {
            std::memset(g.data() + static_cast<size_t>(L) * desc->DQ, 0, static_cast<size_t>(L_padded - L) * desc->DQ * sizeof(bf16));
        }
        g.sync_to_device();
        o_proj(common_bufs->x, g, proj_weights);
        common_bufs->x.sync_from_device();

        return buffer<bf16>(common_bufs->x.data(), static_cast<size_t>(L) * desc->D);
    }
};

struct qwen4_moe_expert_prefill_context {
    const qwen4_moe_desc* desc = nullptr;
    qwen4_moe_npu_sequence* seq_gen = nullptr;
    qwen4_moe_common_buffers* common_bufs = nullptr;

    int L_old = -1;
    int _last_lp_up[2] = {-1, -1};
    int _last_lp_dn[2] = {-1, -1};
    int cached_exp_tokens = 0;

    npu_app shexp_up_proj;
    npu_app shexp_gate_proj;
    npu_app shexp_down_proj;

    npu_app exp_upgate;
    npu_app exp_down;
    npu_app exp_upgate2;
    npu_app exp_down2;

    flm_rt::runlist shexp_upgate;

    buffer<float> experts_score;
    buffer<float> shared_expert_score;
    buffer<float> expert_output;
    buffer<bf16> up;
    buffer<bf16> gate;
    buffer<bf16> down;
    buffer<bf16> cpu_x_buf;

    buffer<bf16> exp_x_temp[2];
    buffer<bf16> exp_upgate_buf[2];
    buffer<bf16> exp_hid_buf[2];
    buffer<bf16> exp_down_buf[2];

    qwen4_moe_expert_prefill_context(
        const qwen4_moe_desc* desc_in,
        qwen4_moe_npu_sequence* seq_gen_in,
        qwen4_moe_common_buffers* common_bufs_in,
        npu_app_manager* gemm_app_manager,
        npu_app_manager* dequant_mm_app_manager
    ) : desc(desc_in), seq_gen(seq_gen_in), common_bufs(common_bufs_in) {
        shexp_up_proj = gemm_app_manager->create_app();
        shexp_gate_proj = gemm_app_manager->create_app();
        shexp_down_proj = gemm_app_manager->create_app();

        exp_upgate = dequant_mm_app_manager->create_app();
        exp_down = dequant_mm_app_manager->create_app();
        exp_upgate2 = dequant_mm_app_manager->create_app();
        exp_down2 = dequant_mm_app_manager->create_app();

        shexp_upgate = gemm_app_manager->create_runlist();
    }

    inline void gen_expert_mm_if_needed(npu_app& app, int& last_lp, int l_pad, uint32_t Din, uint32_t Dout) {
        if (last_lp == l_pad) return;
        seq_gen->gen_dequant_mm_256(app.seq(), static_cast<uint32_t>(l_pad), Din, Dout, /*weight_offset=*/0, /*rtp_act=*/0, flm_q4k);
        last_lp = l_pad;
    }

    buffer<bf16> forward(int layer_idx, int L, buffer<u8>& proj_weights, buffer<bf16>& rms_weights) {
        const int L_padded = ((L + 511) / 512) * 512;
        if (L_old != L_padded) {
            seq_gen->gen_dequant_mm_512(shexp_up_proj.seq(), L_padded, desc->D, desc->shared_intermediate_size, desc->get_shexp_upgate_offset(), 0, 0, flm_q4k);
            seq_gen->gen_dequant_mm_512(shexp_gate_proj.seq(), L_padded, desc->D, desc->shared_intermediate_size, desc->get_shexp_gate_offset(), 0, 1, flm_q4k);
            seq_gen->gen_dequant_mm_512(shexp_down_proj.seq(), L_padded, desc->shared_intermediate_size, desc->D, desc->get_shexp_down_offset(), 0, 0, flm_q4k);
            L_old = L_padded;
            experts_score = buffer<float>(static_cast<size_t>(L_padded) * desc->num_experts);
            shared_expert_score = buffer<float>(L_padded);
            expert_output = buffer<float>(static_cast<size_t>(L_padded) * desc->D);
            up = shexp_up_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->shared_intermediate_size);
            gate = shexp_up_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->shared_intermediate_size);
            down = shexp_up_proj.create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->D);
            cpu_x_buf = buffer<bf16>(static_cast<size_t>(L_padded) * desc->D);
            std::memset(cpu_x_buf.data(), 0, cpu_x_buf.size() * sizeof(bf16));
            std::memset(expert_output.data(), 0, expert_output.size() * sizeof(float));
        }

        // 1. NPU shared expert up+gate overlapped with host router + shared expert gate score
        auto up_run = shexp_up_proj.create_run(up, common_bufs->x, proj_weights);
        auto gate_run = shexp_gate_proj.create_run(gate, common_bufs->x, proj_weights);
        std::memcpy(cpu_x_buf.data(), common_bufs->x.data(), static_cast<size_t>(L) * desc->D * sizeof(bf16));

        shexp_upgate.reset();
        shexp_upgate.add(up_run);
        shexp_upgate.add(gate_run);
        shexp_upgate.execute();

        qwen4_prefill_cpu::cpu_mm_col<bf16>(
            experts_score.data(),
            rms_weights.data() + desc->get_exp_score_offset() / sizeof(bf16),
            cpu_x_buf.data(), L, static_cast<int>(desc->D), desc->num_experts
        );
        qwen4_prefill_cpu::cpu_mm_row<bf16>(
            shared_expert_score.data(),
            rms_weights.data() + desc->get_shexp_score_offset() / sizeof(bf16),
            cpu_x_buf.data(), L, static_cast<int>(desc->D), 1
        );
        qwen4_prefill_cpu::sigmoid_f32_inplace(shared_expert_score.data(), static_cast<size_t>(L));

        flm::npu::wait_for_completion(shexp_upgate, "qwen4_shexp_upgate");
        up.sync_from_device();
        gate.sync_from_device();

        qwen4_prefill_cpu::elementwise_mul_bf16(up.data(), up.data(), gate.data(), static_cast<size_t>(L) * desc->shared_intermediate_size);
        if (L_padded > L) {
            std::memset(
                up.data() + static_cast<size_t>(L) * desc->shared_intermediate_size,
                0,
                static_cast<size_t>(L_padded - L) * desc->shared_intermediate_size * sizeof(bf16)
            );
        }
        up.sync_to_device();

        // 2. NPU shared expert down overlapped with host top-k routing + expert task packing
        auto sh_down_run = shexp_down_proj.create_run(down, up, proj_weights);
        sh_down_run.start();
        auto routing_info = qwen4_prefill_cpu::moe_gate(
            experts_score.data(), L, desc->num_experts, desc->num_activate_experts, desc->norm_topk_prob
        );
        auto moe_tasks = qwen4_prefill_cpu::pack_moe_tasks(routing_info, desc->num_experts);
        flm::npu::wait_for_completion(sh_down_run, "qwen4_shexp_down");
        down.sync_from_device();

        #pragma omp parallel for num_threads(qwen4_prefill_cpu::max_prefill_thread) schedule(static) if (L >= 8)
        for (int i = 0; i < L; ++i) {
            qwen4_prefill_cpu::elementwise_mul_scale_f32(
                expert_output.data() + static_cast<size_t>(i) * desc->D,
                down.data() + static_cast<size_t>(i) * desc->D,
                shared_expert_score[i],
                desc->D
            );
        }

        // 3. Double-buffered NPU routed experts on dequant_mm.xclbin
        int max_num_tokens = 0;
        for (int e = 0; e < desc->num_experts; ++e) {
            max_num_tokens = std::max(max_num_tokens, routing_info.count(e));
        }
        max_num_tokens = ((max_num_tokens + 255) / 256) * 256;
        if (max_num_tokens > cached_exp_tokens) {
            for (int s = 0; s < 2; ++s) {
                exp_x_temp[s] = exp_upgate.create_bo_buffer<bf16>(static_cast<size_t>(max_num_tokens) * desc->D);
                exp_upgate_buf[s] = exp_upgate.create_bo_buffer<bf16>(static_cast<size_t>(max_num_tokens) * desc->intermediate_size * 2);
                exp_hid_buf[s] = exp_upgate.create_bo_buffer<bf16>(static_cast<size_t>(max_num_tokens) * desc->intermediate_size);
                exp_down_buf[s] = exp_upgate.create_bo_buffer<bf16>(static_cast<size_t>(max_num_tokens) * desc->D);
                std::memset(exp_x_temp[s].data(), 0, exp_x_temp[s].size() * sizeof(bf16));
                std::memset(exp_hid_buf[s].data(), 0, exp_hid_buf[s].size() * sizeof(bf16));
            }
            cached_exp_tokens = max_num_tokens;
        }

        const int n_tasks = static_cast<int>(moe_tasks.size());
        auto prep_expert = [&](int ec, int slot) {
            const qwen4_prefill_cpu::moe_task& t = moe_tasks[ec];
            const int l_tok = static_cast<int>(t.token_ids.size());
            const int l_pad = ((l_tok + 255) / 256) * 256;
            npu_app& up_app = slot ? exp_upgate2 : exp_upgate;
            npu_app& dn_app = slot ? exp_down2 : exp_down;
            #pragma omp parallel sections num_threads(3)
            {
                #pragma omp section
                gen_expert_mm_if_needed(up_app, _last_lp_up[slot], l_pad, desc->D, 2 * desc->intermediate_size);
                #pragma omp section
                gen_expert_mm_if_needed(dn_app, _last_lp_dn[slot], l_pad, desc->intermediate_size, desc->D);
                #pragma omp section
                {
                    bf16* xb = exp_x_temp[slot].data();
                    for (int tk = 0; tk < l_tok; ++tk) {
                        std::memcpy(xb + static_cast<size_t>(tk) * desc->D,
                                    cpu_x_buf.data() + static_cast<size_t>(t.token_ids[tk]) * desc->D,
                                    desc->D * sizeof(bf16));
                    }
                    if (l_pad > l_tok) {
                        std::memset(xb + static_cast<size_t>(l_tok) * desc->D, 0,
                                    static_cast<size_t>(l_pad - l_tok) * desc->D * sizeof(bf16));
                    }
                }
            }
        };

        auto scatter_expert = [&](int ec, int slot) {
            const qwen4_prefill_cpu::moe_task& t = moe_tasks[ec];
            #pragma omp parallel for num_threads(qwen4_prefill_cpu::max_prefill_thread) schedule(dynamic) if (t.token_ids.size() >= 8)
            for (int tk = 0; tk < static_cast<int>(t.token_ids.size()); ++tk) {
                const int token_id = t.token_ids[tk];
                qwen4_prefill_cpu::elementwise_mac_scale_f32(
                    expert_output.data() + static_cast<size_t>(token_id) * desc->D,
                    exp_down_buf[slot].data() + static_cast<size_t>(tk) * desc->D,
                    t.weights[tk],
                    desc->D
                );
            }
        };

        if (n_tasks > 0) prep_expert(0, 0);
        for (int exp_count = 0; exp_count < n_tasks; ++exp_count) {
            const int s = exp_count & 1;
            const qwen4_prefill_cpu::moe_task& task = moe_tasks[exp_count];
            const int l_this_expert = static_cast<int>(task.token_ids.size());
            const int l_pad = ((l_this_expert + 255) / 256) * 256;
            npu_app& up_app = s ? exp_upgate2 : exp_upgate;
            npu_app& dn_app = s ? exp_down2 : exp_down;

            exp_x_temp[s].sync_to_device();
            auto up_run_exp = up_app.create_run(
                exp_upgate_buf[s], exp_x_temp[s],
                bound_arg{&proj_weights, desc->get_upgate_exp_offset(task.expert_id)}
            );
            up_run_exp.start();

            if (exp_count > 0) scatter_expert(exp_count - 1, (exp_count - 1) & 1);

            flm::npu::wait_for_completion(
                up_run_exp,
                "qwen4-moe layer " + std::to_string(layer_idx) +
                " expert " + std::to_string(task.expert_id) + " up"
            );
            exp_upgate_buf[s].sync_range_from_device_exact(
                0, static_cast<size_t>(l_this_expert) * desc->intermediate_size * 2 * sizeof(bf16)
            );

            qwen4_prefill_cpu::exp_glu_bf16(
                exp_hid_buf[s].data(), exp_upgate_buf[s].data(),
                l_this_expert, static_cast<int>(desc->intermediate_size), 128
            );
            if (l_pad > l_this_expert) {
                std::memset(
                    exp_hid_buf[s].data() + static_cast<size_t>(l_this_expert) * desc->intermediate_size,
                    0,
                    static_cast<size_t>(l_pad - l_this_expert) * desc->intermediate_size * sizeof(bf16)
                );
            }
            exp_hid_buf[s].sync_to_device();

            auto dn_run_exp = dn_app.create_run(
                exp_down_buf[s], exp_hid_buf[s],
                bound_arg{&proj_weights, desc->get_down_exp_offset(task.expert_id)}
            );
            dn_run_exp.start();

            if (exp_count + 1 < n_tasks) prep_expert(exp_count + 1, (exp_count + 1) & 1);

            flm::npu::wait_for_completion(
                dn_run_exp,
                "qwen4-moe layer " + std::to_string(layer_idx) +
                " expert " + std::to_string(task.expert_id) + " down"
            );
            exp_down_buf[s].sync_range_from_device_exact(
                0, static_cast<size_t>(l_this_expert) * desc->D * sizeof(bf16)
            );
        }
        if (n_tasks > 0) scatter_expert(n_tasks - 1, (n_tasks - 1) & 1);

        qwen4_prefill_cpu::f32_to_bf16(common_bufs->x.data(), expert_output.data(), static_cast<size_t>(L) * desc->D);
        return buffer<bf16>(common_bufs->x.data(), static_cast<size_t>(L) * desc->D);
    }
};

struct qwen4_moe_prefill_context {
    const qwen4_moe_desc* desc = nullptr;
    qwen4_moe_npu_sequence* seq_gen = nullptr;
    qwen4_moe_common_buffers common_bufs;

    std::unique_ptr<qwen4_moe_attn_block_prefill_context> attn_block;
    std::unique_ptr<qwen4_moe_linear_block_prefill_context> linear_block;
    std::unique_ptr<qwen4_moe_expert_prefill_context> moe_mlp;

    npu_app_manager* gemm_app_manager = nullptr;
    npu_app_manager* mha_app_manager = nullptr;
    npu_app_manager* conv1d_app_manager = nullptr;
    npu_app_manager* gate_delta_net_manager = nullptr;
    npu_app_manager* dequant_mm_app_manager = nullptr;

    bool ready = false;

    qwen4_moe_prefill_context() = default;

    /// Lazily initializes all 5 shared prefill xclbins. Returns true if all 5 loaded cleanly.
    bool init(
        npu_xclbin_manager* npu,
        const qwen4_moe_desc* model_desc,
        qwen4_moe_npu_sequence* seq_gen_in,
        const LM_Config& config
    ) {
        if (ready) return true;
        if (npu == nullptr || model_desc == nullptr || seq_gen_in == nullptr || !model_desc->npu_layout_ready) {
            return false;
        }
        desc = model_desc;
        seq_gen = seq_gen_in;

        const std::string mm_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "mm.xclbin", true);
        const std::string deq_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "dequant_mm.xclbin", true);
        const std::string conv_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "conv.xclbin", true);
        const std::string gdn_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "GateDeltaNet_prefill.xclbin", true);
        const std::string attn_path = qwen4_prefill_cpu::resolve_xclbin_path(config, "attn.xclbin", true);

        if (mm_path.empty() || deq_path.empty() || conv_path.empty() || gdn_path.empty() || attn_path.empty()) {
            return false;
        }

        try {
            gemm_app_manager = npu->register_xclbin(mm_path);
            dequant_mm_app_manager = npu->register_xclbin(deq_path);
            conv1d_app_manager = npu->register_xclbin(conv_path);
            gate_delta_net_manager = npu->register_xclbin(gdn_path);
            mha_app_manager = npu->register_xclbin(attn_path);

            if (!gemm_app_manager || !dequant_mm_app_manager || !conv1d_app_manager ||
                !gate_delta_net_manager || !mha_app_manager) {
                return false;
            }

            assert(desc->Linear_DV == desc->DQ);

            linear_block = std::make_unique<qwen4_moe_linear_block_prefill_context>(
                desc, seq_gen, &common_bufs,
                gemm_app_manager, conv1d_app_manager, gate_delta_net_manager
            );
            attn_block = std::make_unique<qwen4_moe_attn_block_prefill_context>(
                desc, seq_gen, &common_bufs,
                gemm_app_manager, mha_app_manager
            );
            moe_mlp = std::make_unique<qwen4_moe_expert_prefill_context>(
                desc, seq_gen, &common_bufs,
                gemm_app_manager, dequant_mm_app_manager
            );
            ready = true;
            return true;
        } catch (const std::exception& e) {
            header_print("warning", std::string("qwen4_moe_prefill_context: NPU prefill init failed, falling back to CPU: ") + e.what());
            ready = false;
            return false;
        }
    }

    void ensure_common_buffers(int L) {
        const int L_padded = ((L + 511) / 512) * 512;
        const size_t x_size = static_cast<size_t>(L_padded) * desc->D;
        if (x_size != common_bufs.x.size()) {
            common_bufs.x = gemm_app_manager->create_bo_buffer<bf16>(x_size);
            common_bufs.after_mix = gemm_app_manager->create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->Linear_DV);
            common_bufs.gate = gemm_app_manager->create_bo_buffer<bf16>(static_cast<size_t>(L_padded) * desc->Linear_DV);
        }
    }

    /// Stage host FP32 mixed hidden states [L, D] into common_bufs.x BO (with zero padding) and sync H2D.
    void stage_input_f32(const float* mixed_f32, int L) {
        ensure_common_buffers(L);
        const int L_padded = ((L + 511) / 512) * 512;
        qwen4_prefill_cpu::f32_to_bf16(common_bufs.x.data(), mixed_f32, static_cast<size_t>(L) * desc->D);
        if (L_padded > L) {
            std::memset(
                common_bufs.x.data() + static_cast<size_t>(L) * desc->D,
                0,
                static_cast<size_t>(L_padded - L) * desc->D * sizeof(bf16)
            );
        }
        common_bufs.x.sync_to_device();
    }
};
