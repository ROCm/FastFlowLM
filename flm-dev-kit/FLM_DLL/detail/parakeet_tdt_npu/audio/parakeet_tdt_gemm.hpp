// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file parakeet_tdt_gemm.hpp
/// \brief Host matrix products of the Parakeet-TDT engine: fp32 activations times bf16 weights (widened exactly), fp32 sums.
///        Every output element is summed by one thread in k order, so the result does not depend on the thread count.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace parakeet_tdt_cpu {

/// output columns per panel: 4 vectors of 16
constexpr int PANEL = 64;

/// B[N][K] packed in strips of 16 output columns, [Np / 16][K][16], zero past N; Np = N rounded up to PANEL
template <class T>
struct packed {
    std::vector<T> d;
    int N = 0, Np = 0, K = 0;
};
using packed_bf16 = packed<uint16_t>;

inline int round_up(int n, int m) { return (n + m - 1) / m * m; }

/// B row-major bf16 bit patterns [N][K], row stride ldb
packed_bf16 pack_bf16(const uint16_t* B, size_t ldb, int N, int K);

/// C[M][N] (row stride ldc) = A[M][K] (row stride lda) . B^T (+ bias[N]); OpenMP over panels x row blocks
void gemm(const float* A, size_t lda, int M, const packed_bf16& B, const float* bias, float* C, size_t ldc);

/// y[N] = B x (+ bias); OpenMP over panels when B is large
void gemv(const float* x, const packed_bf16& B, const float* bias, float* y);

/// fp32 B[N][K] (row stride ldb) packed into out [Np / 16][K][16] (out holds Np * K floats)
void pack_f32(const float* B, size_t ldb, int N, int K, float* out);
/// the same for B = V^T, V[K][N] row-major with row stride ldv (a strip is 16 consecutive values of a V row)
void pack_f32_t(const float* V, size_t ldv, int N, int K, float* out);

/// serial C[M][(p1 - p0) * PANEL] (row stride ldc, column 0 = panel p0's first) = A[M][K] . B^T over panels [p0, p1) of a
/// pack_f32 / pack_f32_t layout with K columns
void gemm_f32_serial(const float* A, size_t lda, int M, const float* Bp, int K, int p0, int p1, float* C, size_t ldc);

}  // namespace parakeet_tdt_cpu
