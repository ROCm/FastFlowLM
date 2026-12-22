// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef __CPU_FUNCTIONS_HPP__
#define __CPU_FUNCTIONS_HPP__

#include <type_traits>
#include <vector>
#include <algorithm>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr int max_prefill_thread = 4;

namespace cpu_func {

    void _residual_add(buffer<bf16>& dest, buffer<bf16>& src, buffer<bf16>& residual, size_t length){
        bf16*       dest_base = dest.data()    ;
        const bf16* src_base  = src.data()     ;
        const bf16* res_base  = residual.data();

        const size_t simd_width = 16;
        const size_t simd_end = length - (length % simd_width);

        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int i = 0; i < simd_end; i += simd_width) {
            __m256i bf16_src = _mm256_loadu_si256((const __m256i*)(src_base + i));
            __m256i bf16_res = _mm256_loadu_si256((const __m256i*)(res_base + i));
            __m512 result    = _mm512_add_ps(bf16o_fp32_512(bf16_src), bf16o_fp32_512(bf16_res));
            _mm256_storeu_si256((__m256i*)(dest_base + i), f32o_bf16_512(result));
        }

        for (size_t i = simd_end; i < length; i++) {
            dest_base[i] = static_cast<bf16>(static_cast<float>(src_base[i]) + static_cast<float>(res_base[i]));
        }
    }

    // x[0, D) += a, as _residual_add does
    inline void _add_row(bf16* x, const bf16* a, int D){
        int i = 0;
        for (; i + 16 <= D; i += 16) {
            __m512 s = _mm512_add_ps(bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a + i))),
                                     bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x + i))));
            _mm256_storeu_si256((__m256i*)(x + i), f32o_bf16_512(s));
        }
        for (; i < D; i++) x[i] = static_cast<bf16>(static_cast<float>(a[i]) + static_cast<float>(x[i]));
    }

    // one row of _rms_norm
    inline void _rms_norm_row(bf16* y_row, const bf16* x_row, const bf16* w_ptr, int D){
        const int simd_width = 16;
        {
            // Step 1: sum of squares over D elements
            __m512 sum_xx_vec = _mm512_setzero_ps();
            int i = 0;
            for (; i + simd_width <= D; i += simd_width) {
                __m256i bf16_vals = _mm256_loadu_si256((const __m256i*)(x_row + i));
                __m512 fp32_vals  = bf16o_fp32_512(bf16_vals);
                sum_xx_vec = _mm512_fmadd_ps(fp32_vals, fp32_vals, sum_xx_vec);
            }
            f32 sum_xx = _mm512_reduce_add_ps(sum_xx_vec);
            for (; i < D; i++) { f32 v = static_cast<f32>(x_row[i]); sum_xx += v * v; }

            f32 inv_rms_x = 1.0f / sqrtf(sum_xx / (f32)D + 1e-6f);

            // Step 2: y[d] = w[d] * x[d] * inv_rms_x
            __m512 inv_rms_vec = _mm512_set1_ps(inv_rms_x);
            i = 0;
            for (; i + simd_width <= D; i += simd_width) {
                __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_row + i));
                __m256i bf16_w = _mm256_loadu_si256((const __m256i*)(w_ptr + i));
                __m512 fp32_x  = bf16o_fp32_512(bf16_x);
                __m512 fp32_w  = bf16o_fp32_512(bf16_w);
                __m512 y_vec   = _mm512_mul_ps(_mm512_mul_ps(fp32_w, fp32_x), inv_rms_vec);
                _mm256_storeu_si256((__m256i*)(y_row + i), f32o_bf16_512(y_vec));
            }
            for (; i < D; i++) {
                y_row[i] = static_cast<bf16>(static_cast<f32>(w_ptr[i]) * static_cast<f32>(x_row[i]) * inv_rms_x);
            }
        }
    }
    void _rms_norm(bf16* y, bf16*  x, const bf16*w_ptr, int D, int L, int L_offset_dest, int L_offset_input){

        const bf16* x_base = x         + (size_t)L_offset_input * D;
        bf16*       y_base = y         + (size_t)L_offset_dest  * D;

        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int l = 0; l < L; l++) _rms_norm_row(y_base + (size_t)l * D, x_base + (size_t)l * D, w_ptr, D);
    }
    void _rms_norm(buffer<bf16>& y, buffer<bf16>& x, const bf16*w_ptr, int D, int L, int L_offset_dest, int L_offset_input){
        assert((size_t)(L_offset_input + L) * D <= x.size()         && "x buffer overflow in _rms_norm");
        assert((size_t)(L_offset_dest  + L) * D <= y.size()         && "y buffer overflow in _rms_norm");
        // assert((size_t)D                        <= rms_weight.size() && "rms_weight buffer too small in _rms_norm");

        _rms_norm( y.data(), x.data(), w_ptr, D, L, L_offset_dest, L_offset_input);
    }

    // Load 16 weights starting at wp into a __m512, converting from bf16 if needed.
    template <typename WT>
    static inline __m512 _load_w16(const WT* wp) {
        if constexpr (std::is_same_v<WT, float>) {
            return _mm512_loadu_ps(wp);
        } else {
            return bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)wp));
        }
    }

    template <typename WT>
    void _cpu_mm(float* y, WT* w_ptr, bf16* x, int M, int K, int N){
        // y[m][n] = dot(x[m,:], weight[n,:])
        // x      : M x K, row-major, bf16
        // weight : N x K, row-major, WT (bf16 or float)
        // y      : M x N, row-major, float

        // Fast path: N == 32
        // Process 4 weight rows at a time → 8 groups cover all 32 outputs.
        if (N == 32) {
            #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
            for (int m = 0; m < M; m++) {
                const bf16* x_row = x + (size_t)m * K;
                float*       y_row = y + (size_t)m * 32;

                for (int ng = 0; ng < 8; ng++) {
                    const int    n  = ng * 4;
                    const WT* w0 = w_ptr + (size_t)(n + 0) * K;
                    const WT* w1 = w_ptr + (size_t)(n + 1) * K;
                    const WT* w2 = w_ptr + (size_t)(n + 2) * K;
                    const WT* w3 = w_ptr + (size_t)(n + 3) * K;

                    __m512 acc0 = _mm512_setzero_ps();
                    __m512 acc1 = _mm512_setzero_ps();
                    __m512 acc2 = _mm512_setzero_ps();
                    __m512 acc3 = _mm512_setzero_ps();

                    int k = 0;
                    for (; k <= K - 16; k += 16) {
                        __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_row + k));
                        __m512 xv = bf16o_fp32_512(bf16_x);
                        acc0 = _mm512_fmadd_ps(xv, _load_w16(w0 + k), acc0);
                        acc1 = _mm512_fmadd_ps(xv, _load_w16(w1 + k), acc1);
                        acc2 = _mm512_fmadd_ps(xv, _load_w16(w2 + k), acc2);
                        acc3 = _mm512_fmadd_ps(xv, _load_w16(w3 + k), acc3);
                    }
                    float s0 = _mm512_reduce_add_ps(acc0);
                    float s1 = _mm512_reduce_add_ps(acc1);
                    float s2 = _mm512_reduce_add_ps(acc2);
                    float s3 = _mm512_reduce_add_ps(acc3);
                    for (; k < K; k++) {
                        float xk = static_cast<float>(x_row[k]);
                        s0 += xk * static_cast<float>(w0[k]);
                        s1 += xk * static_cast<float>(w1[k]);
                        s2 += xk * static_cast<float>(w2[k]);
                        s3 += xk * static_cast<float>(w3[k]);
                    }
                    y_row[n + 0] = s0;
                    y_row[n + 1] = s1;
                    y_row[n + 2] = s2;
                    y_row[n + 3] = s3;
                }
            }
        } else {
            // General fallback: one dot product per (m, n), vectorised over K
            #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
            for (int m = 0; m < M; m++) {
                const bf16* x_row = x + (size_t)m * K;
                float*       y_row = y + (size_t)m * N;

                for (int n = 0; n < N; n++) {
                    const WT* w_row = w_ptr + (size_t)n * K;
                    __m512 acc = _mm512_setzero_ps();
                    int k = 0;
                    for (; k <= K - 16; k += 16) {
                        __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_row + k));
                        __m512 xv = bf16o_fp32_512(bf16_x);
                        __m512 wv = _load_w16(w_row + k);
                        acc = _mm512_fmadd_ps(xv, wv, acc);
                    }
                    float s = _mm512_reduce_add_ps(acc);
                    for (; k < K; k++)
                        s += static_cast<float>(x_row[k]) * static_cast<float>(w_row[k]);
                    y_row[n] = s;
                }
            }
        }
    }

    // Column-major weight variant: w_ptr is K x N (column-major), i.e. w[k][n] = w_ptr[k*N + n]
    // y[m][n] = dot(x[m,:], w_ptr[:,n])
    template <typename WT>
    void _cpu_mm_col(float* y, WT* w_ptr, bf16* x, int M, int K, int N) {
        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int m = 0; m < M; m++) {
            const bf16* x_row = x + (size_t)m * K;
            float*       y_row = y + (size_t)m * N;

            // Zero output row
            for (int n = 0; n < N; n++) y_row[n] = 0.0f;

            // Accumulate: for each k, scatter x[m][k] * w[k][:] into y_row[:]
            // Process 16 k-values at a time; for each, walk all N outputs.
            // For small N (e.g. 32) the inner loop is cheap and stays in cache.
            int k = 0;
            for (; k <= K - 16; k += 16) {
                __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_row + k));
                __m512  xv     = bf16o_fp32_512(bf16_x);
                // Extract 16 scalar x values so we can scatter into y_row
                float xbuf[16];
                _mm512_storeu_ps(xbuf, xv);

                for (int ki = 0; ki < 16; ki++) {
                    const WT* w_row_k = w_ptr + (size_t)(k + ki) * N;
                    float xk = xbuf[ki];
                    int n = 0;
                    __m512 vxk = _mm512_set1_ps(xk);
                    for (; n <= N - 16; n += 16) {
                        __m512 wy = _mm512_loadu_ps(y_row + n);
                        __m512 ww = _load_w16(w_row_k + n);
                        wy = _mm512_fmadd_ps(vxk, ww, wy);
                        _mm512_storeu_ps(y_row + n, wy);
                    }
                    for (; n < N; n++)
                        y_row[n] += xk * static_cast<float>(w_row_k[n]);
                }
            }
            for (; k < K; k++) {
                float xk = static_cast<float>(x_row[k]);
                const WT* w_row_k = w_ptr + (size_t)k * N;
                for (int n = 0; n < N; n++)
                    y_row[n] += xk * static_cast<float>(w_row_k[n]);
            }
        }
    }

    void _activate_a(float* y, float* A, float* dt_bias, int L, int D){
        const int simd_width = 16;
        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int l = 0; l < L; l++) {
            float* y_row = y + (size_t)l * D;
            int i = 0;
            for (; i + simd_width <= D; i += simd_width) {
                __m512 y_vec = _mm512_loadu_ps(y_row + i);
                __m512 dt_bias_vec = _mm512_loadu_ps(dt_bias + i);
                __m512 A_vec = _mm512_loadu_ps(A + i);

                __m512 sum_vec = _mm512_add_ps(y_vec, dt_bias_vec);
                __m512 exp_sum = _mm512_exp_ps_corrected(sum_vec);

                // softplus = log(1 + exp(x))
                __m512 one_vec = _mm512_set1_ps(1.0f);
                __m512 softplus_arg = _mm512_add_ps(one_vec, exp_sum);
                __m512 softplus_vec = _mm512_log_ps_approx(softplus_arg);

                __m512 mul_vec = _mm512_mul_ps(A_vec, softplus_vec);
                __m512 res_vec = _mm512_exp_ps_corrected(mul_vec);
                _mm512_storeu_ps(y_row + i, res_vec);
            }
            for (; i < D; i++) {
                float sum = y_row[i] + dt_bias[i];
                float softplus = logf(1.0f + expf(sum));
                y_row[i] = expf(A[i] * softplus);
            }
        }
    }

    void _activate_b(float* y, int L, int D){
        const int simd_width = 16;
        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int l = 0; l < L; l++) {
            float* y_row = y + (size_t)l * D;
            int i = 0;
            __m512 one_vec = _mm512_set1_ps(1.0f);
            __m512 zero_vec = _mm512_set1_ps(0.0f);
            for (; i + simd_width <= D; i += simd_width) {
                __m512 y_vec = _mm512_loadu_ps(y_row + i);
                __m512 neg_y = _mm512_sub_ps(zero_vec, y_vec);
                __m512 exp_neg_y = _mm512_exp_ps_corrected(neg_y);
                __m512 den_vec = _mm512_add_ps(one_vec, exp_neg_y);
                __m512 res_vec = _mm512_div_ps(one_vec, den_vec);
                _mm512_storeu_ps(y_row + i, res_vec);
            }
            for (; i < D; i++) {
                y_row[i] = 1.0f / (1.0f + expf(-y_row[i]));
            }
        }
    }

    void _gated_norm(bf16* x, bf16* gate, const bf16* w_ptr, int D, int L) {
        const size_t n = (size_t)L * D;
        bf16* dest_ptr = x;
        bf16* x_base = x;
        bf16* gate_base = gate;
        const int simd_width = 16;

        // Iterate over L (rows)
        for (int l = 0; l < L; l++) {
            bf16* x_row = x_base + (size_t)l * D;
            bf16* dest_row = dest_ptr + (size_t)l * D;
            bf16* gate_row = gate_base + (size_t)l * D;

            // Step 1: RMS Norm calculation (sum of squares)
            __m512 sum_xx_vec = _mm512_setzero_ps();
            int i = 0;
            for (; i + simd_width <= D; i += simd_width) {
                __m256i bf16_vals = _mm256_loadu_si256((const __m256i*)(x_row + i));
                __m512 fp32_vals  = bf16o_fp32_512(bf16_vals);
                sum_xx_vec = _mm512_fmadd_ps(fp32_vals, fp32_vals, sum_xx_vec);
            }
            f32 sum_xx = _mm512_reduce_add_ps(sum_xx_vec);
            for (; i < D; i++) { f32 v = static_cast<f32>(x_row[i]); sum_xx += v * v; }

            f32 rms_x = sqrtf(sum_xx / (f32)D + 1e-6f);
            __m512 rms_x_vec = _mm512_set1_ps(rms_x);

            // Step 2: Normalize and gate
            i = 0;
            for (; i + simd_width <= D; i += simd_width) {
                // Load x
                __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_row + i));
                __m512 fp32_x  = bf16o_fp32_512(bf16_x);

                // Load w
                __m256i bf16_w = _mm256_loadu_si256((const __m256i*)(w_ptr + i));
                __m512 fp32_w  = bf16o_fp32_512(bf16_w);

                // RMS Norm: y = x * w / rms
                __m512 y_vec = _mm512_div_ps(_mm512_mul_ps(fp32_w, fp32_x), rms_x_vec);

                // Store y back to x
                _mm256_storeu_si256((__m256i*)(x_row + i), f32o_bf16_512(y_vec));

                // Load gate
                __m256i bf16_gate = _mm256_loadu_si256((const __m256i*)(gate_row + i));
                __m512 fp32_gate = bf16o_fp32_512(bf16_gate);

                // Multiply: dest = y * gate
                __m512 dest_vec = _mm512_mul_ps(y_vec, fp32_gate);

                // Store dest
                _mm256_storeu_si256((__m256i*)(dest_row + i), f32o_bf16_512(dest_vec));
            }

            // Scalar fallback
            for (; i < D; i++) {
                float x_val = static_cast<float>(x_row[i]);
                float w_val = static_cast<float>(w_ptr[i]);
                float y_val = x_val * w_val / rms_x;
                x_row[i] = static_cast<bf16>(y_val);

                float gate_val = static_cast<float>(gate_row[i]);
                dest_row[i] = static_cast<bf16>(y_val * gate_val);
            }
        }
    }

    void _elementwise_mul(bf16* dst, bf16* src_0, bf16* src_1, int length){
        const int simd_width = 16;
        const int unroll = simd_width * 4;

        int i = 0;
        for (; i + unroll <= length; i += unroll){
            __m256i a_vals_0 = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m256i a_vals_1 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width));
            __m256i a_vals_2 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 2));
            __m256i a_vals_3 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 3));

            __m256i b_vals_0 = _mm256_loadu_si256((const __m256i*)(src_1 + i));
            __m256i b_vals_1 = _mm256_loadu_si256((const __m256i*)(src_1 + i + simd_width));
            __m256i b_vals_2 = _mm256_loadu_si256((const __m256i*)(src_1 + i + simd_width * 2));
            __m256i b_vals_3 = _mm256_loadu_si256((const __m256i*)(src_1 + i + simd_width * 3));

            __m512 result_vec0 = _mm512_mul_ps(bf16o_fp32_512(a_vals_0), bf16o_fp32_512(b_vals_0));
            __m512 result_vec1 = _mm512_mul_ps(bf16o_fp32_512(a_vals_1), bf16o_fp32_512(b_vals_1));
            __m512 result_vec2 = _mm512_mul_ps(bf16o_fp32_512(a_vals_2), bf16o_fp32_512(b_vals_2));
            __m512 result_vec3 = _mm512_mul_ps(bf16o_fp32_512(a_vals_3), bf16o_fp32_512(b_vals_3));

            _mm256_storeu_si256((__m256i*)(dst + i), f32o_bf16_512(result_vec0));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width), f32o_bf16_512(result_vec1));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width * 2), f32o_bf16_512(result_vec2));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width * 3), f32o_bf16_512(result_vec3));
        }

        for (; i + simd_width <= length; i += simd_width){
            __m256i a_vals = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m256i b_vals = _mm256_loadu_si256((const __m256i*)(src_1 + i));
            __m512 result_vec = _mm512_mul_ps(bf16o_fp32_512(a_vals), bf16o_fp32_512(b_vals));
            _mm256_storeu_si256((__m256i*)(dst + i), f32o_bf16_512(result_vec));
        }

        for (; i < length; i++){
            dst[i] = static_cast<bf16>(static_cast<float>(src_0[i]) * static_cast<float>(src_1[i]));
        }
    }

    // Fused SwiGLU where up and gate are interleaved along an inner axis.
    // up_gate layout: (L, intermediate_size / slice_size, 2, slice_size), the
    // "2" axis is 0 = up, 1 = gate. dst layout: (L, intermediate_size).
    // dst = up * silu(gate) = up * gate * sigmoid(gate).
    void _exp_glu(bf16* dst, bf16* up_gate, int L, int intermediate_size, int slice_size) {
        const int simd_width = 16;
        const int num_slices = intermediate_size / slice_size;
        const int slice_stride = 2 * slice_size; // one (up, gate) pair per slice

        const __m512 v_one = _mm512_set1_ps(1.0f);

        #pragma omp parallel for num_threads(max_prefill_thread) schedule(static)
        for (int l = 0; l < L; l++) {
            const bf16* ug_row = up_gate + (size_t)l * intermediate_size * 2;
            bf16*       dst_row = dst    + (size_t)l * intermediate_size;

            for (int s = 0; s < num_slices; s++) {
                const bf16* up_slice   = ug_row + (size_t)s * slice_stride;
                const bf16* gate_slice = up_slice + slice_size;
                bf16*       out_slice  = dst_row + (size_t)s * slice_size;

                int i = 0;
                for (; i + simd_width <= slice_size; i += simd_width) {
                    __m512 up_v   = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(up_slice   + i)));
                    __m512 gate_v = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(gate_slice + i)));

                    // silu(gate) = gate / (1 + exp(-gate))
                    __m512 neg_gate = _mm512_sub_ps(_mm512_setzero_ps(), gate_v);
                    __m512 denom    = _mm512_add_ps(v_one, _mm512_exp_ps_corrected(neg_gate));
                    __m512 silu     = _mm512_div_ps(gate_v, denom);

                    __m512 result = _mm512_mul_ps(up_v, silu);
                    _mm256_storeu_si256((__m256i*)(out_slice + i), f32o_bf16_512(result));
                }
                for (; i < slice_size; i++) {
                    float up_val   = static_cast<float>(up_slice[i]);
                    float gate_val = static_cast<float>(gate_slice[i]);
                    float silu     = gate_val / (1.0f + expf(-gate_val));
                    out_slice[i]   = static_cast<bf16>(up_val * silu);
                }
            }
        }
    }

    void _elementwise_mul(float* dst, bf16* src_0, float src_1, int length){
        const int simd_width = 16;
        const int unroll = simd_width * 4;
        const __m512 b_vals = _mm512_set1_ps(src_1);

        int i = 0;
        for (; i + unroll <= length; i += unroll){
            __m256i a_vals_0 = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m256i a_vals_1 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width));
            __m256i a_vals_2 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 2));
            __m256i a_vals_3 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 3));

            __m512 result_vec0 = _mm512_mul_ps(bf16o_fp32_512(a_vals_0), b_vals);
            __m512 result_vec1 = _mm512_mul_ps(bf16o_fp32_512(a_vals_1), b_vals);
            __m512 result_vec2 = _mm512_mul_ps(bf16o_fp32_512(a_vals_2), b_vals);
            __m512 result_vec3 = _mm512_mul_ps(bf16o_fp32_512(a_vals_3), b_vals);

            _mm512_storeu_ps(dst + i, result_vec0);
            _mm512_storeu_ps(dst + i + simd_width, result_vec1);
            _mm512_storeu_ps(dst + i + simd_width * 2, result_vec2);
            _mm512_storeu_ps(dst + i + simd_width * 3, result_vec3);
        }

        for (; i + simd_width <= length; i += simd_width){
            __m256i a_vals = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m512 result_vec = _mm512_mul_ps(bf16o_fp32_512(a_vals), b_vals);
            _mm512_storeu_ps(dst + i, result_vec);
        }

        for (; i < length; i++){
            dst[i] = static_cast<float>(src_0[i]) * src_1;
        }
    }

    void _f32_to_bf16(bf16* dst, float* src, int length){
        const int simd_width = 16;
        const int unroll = simd_width * 4;

        int i = 0;
        for (; i + unroll <= length; i += unroll){
            __m512 a_vals_0 = _mm512_loadu_ps(src + i);
            __m512 a_vals_1 = _mm512_loadu_ps(src + i + simd_width);
            __m512 a_vals_2 = _mm512_loadu_ps(src + i + simd_width * 2);
            __m512 a_vals_3 = _mm512_loadu_ps(src + i + simd_width * 3);

            _mm256_storeu_si256((__m256i*)(dst + i), f32o_bf16_512(a_vals_0));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width), f32o_bf16_512(a_vals_1));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width * 2), f32o_bf16_512(a_vals_2));
            _mm256_storeu_si256((__m256i*)(dst + i + simd_width * 3), f32o_bf16_512(a_vals_3));
        }

        for (; i + simd_width <= length; i += simd_width){
            __m512 a_vals = _mm512_loadu_ps(src + i);
            _mm256_storeu_si256((__m256i*)(dst + i), f32o_bf16_512(a_vals));
        }

        for (; i < length; i++){
            dst[i] = static_cast<bf16>(src[i]);
        }
    }

    void _elementwise_mac(float* dst, bf16* src_0, float src_1, int length){
        const int simd_width = 16;
        const int unroll = simd_width * 4;
        const __m512 b_vals = _mm512_set1_ps(src_1);

        int i = 0;
        for (; i + unroll <= length; i += unroll){
            __m256i a_vals_0 = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m256i a_vals_1 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width));
            __m256i a_vals_2 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 2));
            __m256i a_vals_3 = _mm256_loadu_si256((const __m256i*)(src_0 + i + simd_width * 3));

            __m512 d_vals_0 = _mm512_loadu_ps(dst + i);
            __m512 d_vals_1 = _mm512_loadu_ps(dst + i + simd_width);
            __m512 d_vals_2 = _mm512_loadu_ps(dst + i + simd_width * 2);
            __m512 d_vals_3 = _mm512_loadu_ps(dst + i + simd_width * 3);

            __m512 result_vec0 = _mm512_fmadd_ps(bf16o_fp32_512(a_vals_0), b_vals, d_vals_0);
            __m512 result_vec1 = _mm512_fmadd_ps(bf16o_fp32_512(a_vals_1), b_vals, d_vals_1);
            __m512 result_vec2 = _mm512_fmadd_ps(bf16o_fp32_512(a_vals_2), b_vals, d_vals_2);
            __m512 result_vec3 = _mm512_fmadd_ps(bf16o_fp32_512(a_vals_3), b_vals, d_vals_3);

            _mm512_storeu_ps(dst + i, result_vec0);
            _mm512_storeu_ps(dst + i + simd_width, result_vec1);
            _mm512_storeu_ps(dst + i + simd_width * 2, result_vec2);
            _mm512_storeu_ps(dst + i + simd_width * 3, result_vec3);
        }

        for (; i + simd_width <= length; i += simd_width){
            __m256i a_vals = _mm256_loadu_si256((const __m256i*)(src_0 + i));
            __m512 d_vals = _mm512_loadu_ps(dst + i);
            __m512 result_vec = _mm512_fmadd_ps(bf16o_fp32_512(a_vals), b_vals, d_vals);
            _mm512_storeu_ps(dst + i, result_vec);
        }

        for (; i < length; i++){
            dst[i] += static_cast<float>(src_0[i]) * src_1;
        }
    }

    void _sigmoid(bf16* y, const bf16* x, int length) {
        const int simd_width = 16;
        const __m512 v_one     = _mm512_set1_ps(1.0f);
        const __m512 v_neg_one = _mm512_set1_ps(-1.0f);

        int i = 0;
        for (; i + simd_width <= length; i += simd_width) {
            __m256i bf16_vals = _mm256_loadu_si256((const __m256i*)(x + i));
            __m512  fp32_x    = bf16o_fp32_512(bf16_vals);

            __m512 neg_x      = _mm512_mul_ps(fp32_x, v_neg_one);
            __m512 exp_neg_x  = _mm512_exp_ps_corrected(neg_x);
            __m512 denom      = _mm512_add_ps(v_one, exp_neg_x);
            __m512 result     = _mm512_div_ps(v_one, denom);

            _mm256_storeu_si256((__m256i*)(y + i), f32o_bf16_512(result));
        }
        for (; i < length; i++) {
            float val = static_cast<float>(x[i]);
            y[i]  = static_cast<bf16>(1.0f / (1.0f + expf(-val)));
        }
    }

    void _sigmoid(float* y, const bf16* x, int length) {
        const int simd_width = 16;
        const __m512 v_one     = _mm512_set1_ps(1.0f);
        const __m512 v_neg_one = _mm512_set1_ps(-1.0f);

        int i = 0;
        for (; i + simd_width <= length; i += simd_width) {
            __m256i bf16_vals = _mm256_loadu_si256((const __m256i*)(x + i));
            __m512  fp32_x    = bf16o_fp32_512(bf16_vals);

            __m512 neg_x      = _mm512_mul_ps(fp32_x, v_neg_one);
            __m512 exp_neg_x  = _mm512_exp_ps_corrected(neg_x);
            __m512 denom      = _mm512_add_ps(v_one, exp_neg_x);
            __m512 result     = _mm512_div_ps(v_one, denom);

            _mm512_storeu_ps(y + i, result);
        }
        for (; i < length; i++) {
            float val = static_cast<float>(x[i]);
            y[i] = 1.0f / (1.0f + expf(-val));
        }
    }

    void _sigmoid(float* y, const float* x, int length) {
        const int simd_width = 16;
        const __m512 v_one     = _mm512_set1_ps(1.0f);
        const __m512 v_neg_one = _mm512_set1_ps(-1.0f);

        int i = 0;
        for (; i + simd_width <= length; i += simd_width) {
            __m512 fp32_x    = _mm512_loadu_ps(x + i);

            __m512 neg_x     = _mm512_mul_ps(fp32_x, v_neg_one);
            __m512 exp_neg_x = _mm512_exp_ps_corrected(neg_x);
            __m512 denom     = _mm512_add_ps(v_one, exp_neg_x);
            __m512 result    = _mm512_div_ps(v_one, denom);

            _mm512_storeu_ps(y + i, result);
        }
        for (; i < length; i++)
            y[i] = 1.0f / (1.0f + expf(-x[i]));
    }

    void _rope_rms_batch(buffer<bf16>& tensor, int D, std::vector<int>& input_idx, int L_effective, int num_heads, bf16* rms_weights, int RoPE_DIM, int DH, const f32* inv_freq, int threads = max_prefill_thread){
        const int heads = num_heads;
        const int half_rope = RoPE_DIM / 2;
        const bool fuse_head = (DH <= 256 && (DH % 16) == 0 && (half_rope % 16) == 0);

        #pragma omp parallel for num_threads(threads) schedule(static)
        for (int ll = 0; ll < L_effective; ll++){
            // Thread-local sin/cos on the stack (heap fallback only for unusually large RoPE_DIM)
            alignas(64) float cos_stack[128];
            alignas(64) float sin_stack[128];
            std::vector<float> cos_heap, sin_heap;
            float* local_cos = cos_stack;
            float* local_sin = sin_stack;
            if (half_rope > 128) {
                cos_heap.resize(half_rope);
                sin_heap.resize(half_rope);
                local_cos = cos_heap.data();
                local_sin = sin_heap.data();
            }
            const int i0 = input_idx[ll * 3 + 0];
            const int i1 = input_idx[ll * 3 + 1];
            const int i2 = input_idx[ll * 3 + 2];
            if (i0 == i1 && i1 == i2) {
                const float pos = static_cast<float>(i0);
                for (int j = 0; j < half_rope; j++) {
                    const float angle = inv_freq[j] * pos;
                    local_cos[j] = cosf(angle);
                    local_sin[j] = sinf(angle);
                }
            } else {
                const int idxs[3] = { i0, i1, i2 };
                int idx_round_3 = 0;
                for (int j = 0; j < half_rope; j++) {
                    const float angle = inv_freq[j] * idxs[idx_round_3];
                    local_cos[j] = cosf(angle);
                    local_sin[j] = sinf(angle);
                    if (++idx_round_3 == 3) idx_round_3 = 0;
                }
            }

            bf16* x_token = tensor.data() + (size_t)ll * D;
            if (fuse_head) {
                const int nvec = DH / 16;
                const int rvec = half_rope / 16;
                const __m512i hi = _mm512_set1_epi32((int)0xFFFF0000);
                __m512 xv[16];
                for (int h = 0; h < heads; h++) {
                    bf16* x_head = x_token + h * DH;
                    __m512 sum_xx_vec = _mm512_setzero_ps();
                    for (int v = 0; v < nvec; v++) {
                        xv[v] = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x_head + v * 16)));
                        sum_xx_vec = _mm512_fmadd_ps(xv[v], xv[v], sum_xx_vec);
                    }
                    const __m512 inv_rms_vec = _mm512_set1_ps(1.0f / sqrtf(_mm512_reduce_add_ps(sum_xx_vec) / (f32)DH + 1e-6f));
                    for (int v = 0; v < rvec; v++) {
                        const int li = v * 16;
                        const int ri = (v + rvec) * 16;
                        __m512 wL = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(rms_weights + li)));
                        __m512 wR = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(rms_weights + ri)));
                        __m512 yL = _mm512_mul_ps(_mm512_mul_ps(xv[v], wL), inv_rms_vec);
                        __m512 yR = _mm512_mul_ps(_mm512_mul_ps(xv[v + rvec], wR), inv_rms_vec);
                        // Truncate to bf16 bit-exact with separate rms_norm + rope passes
                        __m512 Lv = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(yL), hi));
                        __m512 Rv = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(yR), hi));
                        __m512 C = _mm512_loadu_ps(local_cos + li);
                        __m512 S = _mm512_loadu_ps(local_sin + li);
                        __m512 newL = _mm512_sub_ps(_mm512_mul_ps(Lv, C), _mm512_mul_ps(Rv, S));
                        __m512 newR = _mm512_add_ps(_mm512_mul_ps(Lv, S), _mm512_mul_ps(Rv, C));
                        _mm256_storeu_si256((__m256i*)(x_head + li), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(newL), 16)));
                        _mm256_storeu_si256((__m256i*)(x_head + ri), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(newR), 16)));
                    }
                    for (int v = 2 * rvec; v < nvec; v++) {
                        const int i = v * 16;
                        __m512 w = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(rms_weights + i)));
                        __m512 y = _mm512_mul_ps(_mm512_mul_ps(xv[v], w), inv_rms_vec);
                        _mm256_storeu_si256((__m256i*)(x_head + i), _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(y), 16)));
                    }
                }
                continue;
            }
            for (int h = 0; h < heads; h++){
                bf16* x_head = x_token + h * DH;
                // inline rms_norm on single head
                {
                    const int simd_width = 16;
                    __m512 sum_xx_vec = _mm512_setzero_ps();
                    int i = 0;
                    for (; i + simd_width <= (int)DH; i += simd_width) {
                        __m256i bf16_vals = _mm256_loadu_si256((const __m256i*)(x_head + i));
                        __m512 fp32_vals  = bf16o_fp32_512(bf16_vals);
                        sum_xx_vec = _mm512_fmadd_ps(fp32_vals, fp32_vals, sum_xx_vec);
                    }
                    f32 sum_xx = _mm512_reduce_add_ps(sum_xx_vec);
                    for (; i < (int)DH; i++) { f32 v = static_cast<f32>(x_head[i]); sum_xx += v * v; }
                    f32 inv_rms = 1.0f / sqrtf(sum_xx / (f32)DH + 1e-6f);
                    __m512 inv_rms_vec = _mm512_set1_ps(inv_rms);
                    i = 0;
                    for (; i + simd_width <= (int)DH; i += simd_width) {
                        __m256i bf16_x = _mm256_loadu_si256((const __m256i*)(x_head + i));
                        __m256i bf16_w = _mm256_loadu_si256((const __m256i*)(rms_weights + i));
                        __m512 y_vec = _mm512_mul_ps(_mm512_mul_ps(bf16o_fp32_512(bf16_x), bf16o_fp32_512(bf16_w)), inv_rms_vec);
                        _mm256_storeu_si256((__m256i*)(x_head + i), f32o_bf16_512(y_vec));
                    }
                    for (; i < (int)DH; i++) {
                        x_head[i] = static_cast<bf16>(static_cast<f32>(rms_weights[i]) * static_cast<f32>(x_head[i]) * inv_rms);
                    }
                }
                // apply rope rotation
                bf16* x_left  = x_head;
                bf16* x_right = x_head + half_rope;
                int i = 0, simd = 16;
                for (; i + simd <= half_rope; i += simd) {
                    __m256i left_bf16  = _mm256_loadu_si256((__m256i*)(x_left  + i));
                    __m256i right_bf16 = _mm256_loadu_si256((__m256i*)(x_right + i));
                    __m512  Lv = bf16o_fp32_512(left_bf16);
                    __m512  Rv = bf16o_fp32_512(right_bf16);
                    __m512 C = _mm512_loadu_ps(local_cos + i);
                    __m512 S = _mm512_loadu_ps(local_sin + i);
                    __m512 newL = _mm512_sub_ps(_mm512_mul_ps(Lv, C), _mm512_mul_ps(Rv, S));
                    __m512 newR = _mm512_add_ps(_mm512_mul_ps(Lv, S), _mm512_mul_ps(Rv, C));
                    _mm256_storeu_si256((__m256i*)(x_left  + i), f32o_bf16_512(newL));
                    _mm256_storeu_si256((__m256i*)(x_right + i), f32o_bf16_512(newR));
                }
            }
        }
    }
}

#endif
