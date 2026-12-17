// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file gemma4e_lora_prefill_cpu.hpp
/// \brief Host AVX-512 LoRA prefill kernels overlapped with NPU base projections.
#pragma once

#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

#include "avx512_util.hpp"
#include "gemma4e_cpu_functions.hpp"
#include "gemma4e_lora_adapter.hpp"
#include "typedef.hpp"

struct gemma4e_lora_prefill_scratch {
    static constexpr int kThreads = gemma4e_cpu_func::MAX_PREFILL_THREAD;
    static constexpr int kMaxRank = 64;

    std::vector<float> delta_buf;  ///< reused for Q, K, V, O, Up, Down
    std::vector<float> delta_gate; ///< held alongside delta_buf(Up) for fused GLU+GELU

    /// \brief Compute FP32 delta[L, N] = (X[L_offset..L_offset+L, K] @ A^T) @ B_scaled^T.
    void compute_proj(
        const gemma4e_lora_proj_host& p,
        int rank,
        const bf16* x_buf,
        int L_offset,
        int L_effective,
        std::vector<float>& delta_out
    ) {
        const int K = p.in_features;
        const int N = p.out_features;
        const int n_blocks = N / 32;
        const bf16* x_base = x_buf + (size_t)L_offset * K;
        const bf16* a_rm = p.a_rm.data();
        const bf16* b_packed = p.b_packed.data();

        delta_out.resize((size_t)L_effective * N);
        const int l_tiles = (L_effective + 3) / 4;

        // Fuse Stage 1 (X @ A^T) and Stage 2 (latent @ B^T) per 4-token tile in one OpenMP
        // region: keeps the <=1 KB latent tile in L1 and avoids a second parallel barrier.
        #pragma omp parallel for num_threads(kThreads) schedule(static)
        for (int lt = 0; lt < l_tiles; ++lt) {
            const int l0 = lt * 4;
            const int rem = L_effective - l0;
            if (rem >= 4) {
                float lr[4][kMaxRank];
                const bf16* x0 = x_base + (size_t)(l0 + 0) * K;
                const bf16* x1 = x_base + (size_t)(l0 + 1) * K;
                const bf16* x2 = x_base + (size_t)(l0 + 2) * K;
                const bf16* x3 = x_base + (size_t)(l0 + 3) * K;
                for (int r = 0; r < rank; r += 4) {
                    const bf16* a0 = a_rm + (size_t)(r + 0) * K;
                    const bf16* a1 = a_rm + (size_t)(r + 1) * K;
                    const bf16* a2 = a_rm + (size_t)(r + 2) * K;
                    const bf16* a3 = a_rm + (size_t)(r + 3) * K;
                    __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps(), c02 = _mm512_setzero_ps(), c03 = _mm512_setzero_ps();
                    __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps(), c12 = _mm512_setzero_ps(), c13 = _mm512_setzero_ps();
                    __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps(), c22 = _mm512_setzero_ps(), c23 = _mm512_setzero_ps();
                    __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps(), c32 = _mm512_setzero_ps(), c33 = _mm512_setzero_ps();
                    for (int k = 0; k < K; k += 16) {
                        __m512 av0 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a0 + k)));
                        __m512 av1 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a1 + k)));
                        __m512 av2 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a2 + k)));
                        __m512 av3 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a3 + k)));
                        __m512 xv0 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x0 + k)));
                        c00 = _mm512_fmadd_ps(xv0, av0, c00); c01 = _mm512_fmadd_ps(xv0, av1, c01);
                        c02 = _mm512_fmadd_ps(xv0, av2, c02); c03 = _mm512_fmadd_ps(xv0, av3, c03);
                        __m512 xv1 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x1 + k)));
                        c10 = _mm512_fmadd_ps(xv1, av0, c10); c11 = _mm512_fmadd_ps(xv1, av1, c11);
                        c12 = _mm512_fmadd_ps(xv1, av2, c12); c13 = _mm512_fmadd_ps(xv1, av3, c13);
                        __m512 xv2 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x2 + k)));
                        c20 = _mm512_fmadd_ps(xv2, av0, c20); c21 = _mm512_fmadd_ps(xv2, av1, c21);
                        c22 = _mm512_fmadd_ps(xv2, av2, c22); c23 = _mm512_fmadd_ps(xv2, av3, c23);
                        __m512 xv3 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(x3 + k)));
                        c30 = _mm512_fmadd_ps(xv3, av0, c30); c31 = _mm512_fmadd_ps(xv3, av1, c31);
                        c32 = _mm512_fmadd_ps(xv3, av2, c32); c33 = _mm512_fmadd_ps(xv3, av3, c33);
                    }
                    lr[0][r + 0] = _mm512_reduce_add_ps(c00); lr[0][r + 1] = _mm512_reduce_add_ps(c01);
                    lr[0][r + 2] = _mm512_reduce_add_ps(c02); lr[0][r + 3] = _mm512_reduce_add_ps(c03);
                    lr[1][r + 0] = _mm512_reduce_add_ps(c10); lr[1][r + 1] = _mm512_reduce_add_ps(c11);
                    lr[1][r + 2] = _mm512_reduce_add_ps(c12); lr[1][r + 3] = _mm512_reduce_add_ps(c13);
                    lr[2][r + 0] = _mm512_reduce_add_ps(c20); lr[2][r + 1] = _mm512_reduce_add_ps(c21);
                    lr[2][r + 2] = _mm512_reduce_add_ps(c22); lr[2][r + 3] = _mm512_reduce_add_ps(c23);
                    lr[3][r + 0] = _mm512_reduce_add_ps(c30); lr[3][r + 1] = _mm512_reduce_add_ps(c31);
                    lr[3][r + 2] = _mm512_reduce_add_ps(c32); lr[3][r + 3] = _mm512_reduce_add_ps(c33);
                }

                float* dr0 = delta_out.data() + (size_t)(l0 + 0) * N;
                float* dr1 = delta_out.data() + (size_t)(l0 + 1) * N;
                float* dr2 = delta_out.data() + (size_t)(l0 + 2) * N;
                float* dr3 = delta_out.data() + (size_t)(l0 + 3) * N;
                for (int nb = 0; nb < n_blocks; ++nb) {
                    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
                    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
                    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
                    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
                    const bf16* bt = b_packed + (size_t)nb * rank * 32;
                    for (int r = 0; r < rank; ++r) {
                        __m512 bv0 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(bt + r * 32)));
                        __m512 bv1 = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(bt + r * 32 + 16)));
                        __m512 v0 = _mm512_set1_ps(lr[0][r]);
                        a00 = _mm512_fmadd_ps(bv0, v0, a00); a01 = _mm512_fmadd_ps(bv1, v0, a01);
                        __m512 v1 = _mm512_set1_ps(lr[1][r]);
                        a10 = _mm512_fmadd_ps(bv0, v1, a10); a11 = _mm512_fmadd_ps(bv1, v1, a11);
                        __m512 v2 = _mm512_set1_ps(lr[2][r]);
                        a20 = _mm512_fmadd_ps(bv0, v2, a20); a21 = _mm512_fmadd_ps(bv1, v2, a21);
                        __m512 v3 = _mm512_set1_ps(lr[3][r]);
                        a30 = _mm512_fmadd_ps(bv0, v3, a30); a31 = _mm512_fmadd_ps(bv1, v3, a31);
                    }
                    const int col = nb * 32;
                    _mm512_storeu_ps(dr0 + col, a00); _mm512_storeu_ps(dr0 + col + 16, a01);
                    _mm512_storeu_ps(dr1 + col, a10); _mm512_storeu_ps(dr1 + col + 16, a11);
                    _mm512_storeu_ps(dr2 + col, a20); _mm512_storeu_ps(dr2 + col + 16, a21);
                    _mm512_storeu_ps(dr3 + col, a30); _mm512_storeu_ps(dr3 + col + 16, a31);
                }
            } else {
                for (int l = l0; l < L_effective; ++l) {
                    float lr[kMaxRank];
                    const bf16* xr = x_base + (size_t)l * K;
                    for (int r = 0; r < rank; r += 4) {
                        const bf16* a0 = a_rm + (size_t)(r + 0) * K;
                        const bf16* a1 = a_rm + (size_t)(r + 1) * K;
                        const bf16* a2 = a_rm + (size_t)(r + 2) * K;
                        const bf16* a3 = a_rm + (size_t)(r + 3) * K;
                        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
                        for (int k = 0; k < K; k += 16) {
                            __m512 xv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(xr + k)));
                            s0 = _mm512_fmadd_ps(xv, bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a0 + k))), s0);
                            s1 = _mm512_fmadd_ps(xv, bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a1 + k))), s1);
                            s2 = _mm512_fmadd_ps(xv, bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a2 + k))), s2);
                            s3 = _mm512_fmadd_ps(xv, bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(a3 + k))), s3);
                        }
                        lr[r + 0] = _mm512_reduce_add_ps(s0);
                        lr[r + 1] = _mm512_reduce_add_ps(s1);
                        lr[r + 2] = _mm512_reduce_add_ps(s2);
                        lr[r + 3] = _mm512_reduce_add_ps(s3);
                    }
                    float* dr = delta_out.data() + (size_t)l * N;
                    for (int nb = 0; nb < n_blocks; ++nb) {
                        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                        const bf16* bt = b_packed + (size_t)nb * rank * 32;
                        for (int r = 0; r < rank; ++r) {
                            __m512 lv = _mm512_set1_ps(lr[r]);
                            acc0 = _mm512_fmadd_ps(bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(bt + r * 32))), lv, acc0);
                            acc1 = _mm512_fmadd_ps(bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(bt + r * 32 + 16))), lv, acc1);
                        }
                        _mm512_storeu_ps(dr + nb * 32, acc0);
                        _mm512_storeu_ps(dr + nb * 32 + 16, acc1);
                    }
                }
            }
        }
    }

    static void add_delta_inplace(
        bf16* y_buf,
        const std::vector<float>& delta,
        int N,
        int L_offset,
        int L_effective
    ) {
        bf16* y_base = y_buf + (size_t)L_offset * N;
        #pragma omp parallel for num_threads(kThreads) schedule(static)
        for (int l = 0; l < L_effective; ++l) {
            bf16* yr = y_base + (size_t)l * N;
            const float* dr = delta.data() + (size_t)l * N;
            for (int i = 0; i < N; i += 16) {
                __m512 yv = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(yr + i)));
                __m512 dv = _mm512_loadu_ps(dr + i);
                _mm256_storeu_si256((__m256i*)(yr + i), f32o_bf16_512(_mm512_add_ps(yv, dv)));
            }
        }
    }

    static inline __m512 gelu_tanh_ps(__m512 x) {
        // Gemma4 gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
        const __m512 c_half = _mm512_set1_ps(0.5f);
        const __m512 c_one = _mm512_set1_ps(1.0f);
        const __m512 c_two = _mm512_set1_ps(2.0f);
        const __m512 c_k = _mm512_set1_ps(0.7978845608028654f);
        const __m512 c_a = _mm512_set1_ps(0.044715f);
        __m512 x2 = _mm512_mul_ps(x, x);
        __m512 u = _mm512_mul_ps(c_k, _mm512_fmadd_ps(c_a, _mm512_mul_ps(x2, x), x));
        // 1 + tanh(u) = 2 / (1 + exp(-2u))
        __m512 e = _mm512_exp_ps_corrected(_mm512_mul_ps(_mm512_set1_ps(-2.0f), u));
        __m512 sig = _mm512_div_ps(c_two, _mm512_add_ps(c_one, e));
        return _mm512_mul_ps(_mm512_mul_ps(c_half, x), sig);
    }

    /// \brief Fused LoRA add + optional CPU GELU + GLU multiply over interleaved up/gate slabs.
    void glu_mul_with_lora(
        bf16* dst,
        const bf16* up_gate,
        int L_padded,
        int L_offset,
        int L_effective,
        int intermediate_size,
        int slice_size,
        bool up_en,
        bool gate_en
    ) const {
        const int num_slices = intermediate_size / slice_size;
        const int slice_stride = 2 * slice_size;

        #pragma omp parallel for num_threads(kThreads) schedule(static)
        for (int l = 0; l < L_padded; ++l) {
            const bf16* ug_row = up_gate + (size_t)l * intermediate_size * 2;
            bf16* dst_row = dst + (size_t)l * intermediate_size;
            const bool is_live = (l >= L_offset) && (l < L_offset + L_effective);
            if (!is_live) {
                std::memset(dst_row, 0, (size_t)intermediate_size * sizeof(bf16));
                continue;
            }
            const int live_l = l - L_offset;
            const float* dup_row = up_en ? (delta_buf.data() + (size_t)live_l * intermediate_size) : nullptr;
            const float* dgate_row = gate_en ? (delta_gate.data() + (size_t)live_l * intermediate_size) : nullptr;

            for (int s = 0; s < num_slices; ++s) {
                const bf16* up_slice = ug_row + (size_t)s * slice_stride;
                const bf16* gate_slice = up_slice + slice_size;
                bf16* out_slice = dst_row + (size_t)s * slice_size;
                const float* dup_slice = dup_row ? (dup_row + (size_t)s * slice_size) : nullptr;
                const float* dgate_slice = dgate_row ? (dgate_row + (size_t)s * slice_size) : nullptr;

                for (int i = 0; i < slice_size; i += 16) {
                    __m512 up_v = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(up_slice + i)));
                    __m512 gate_v = bf16o_fp32_512(_mm256_loadu_si256((const __m256i*)(gate_slice + i)));
                    if (dup_slice) {
                        up_v = _mm512_add_ps(up_v, _mm512_loadu_ps(dup_slice + i));
                    }
                    if (dgate_slice) {
                        // Gate slab came from linear NPU matmul (rtp_act=0); add delta_gate then apply GELU.
                        gate_v = gelu_tanh_ps(_mm512_add_ps(gate_v, _mm512_loadu_ps(dgate_slice + i)));
                    }
                    _mm256_storeu_si256((__m256i*)(out_slice + i), f32o_bf16_512(_mm512_mul_ps(up_v, gate_v)));
                }
            }
        }
    }

    void compute(
        const gemma4e_lora_adapter& adapter,
        int layer_idx,
        gemma4e_lora_proj_t proj,
        const bf16* x_buf,
        int L_offset,
        int L_effective
    ) {
        auto& dst = (proj == LORA_PROJ_GATE) ? delta_gate : delta_buf;
        compute_proj(adapter.layer(layer_idx).projs[proj], adapter.rank(), x_buf, L_offset, L_effective, dst);
    }
};
