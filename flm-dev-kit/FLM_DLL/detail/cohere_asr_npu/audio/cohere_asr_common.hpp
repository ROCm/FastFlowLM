// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_common.hpp
/// \brief Host helpers shared by the Cohere Transcribe encoder and decoder: bf16 rounding, the safetensors reader, the thread count and
///        the bf16 AVX-512 matrix product (vdpbf16ps) with its packed weight layout. Adapted from qwen3_asr_npu/audio.
#pragma once
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nlohmann/json.hpp"
#include "cohere_asr_file_map.hpp"
#include "cohere_asr_simd.hpp"

namespace cohere_asr_cpu {

/// Threads of the host kernels: COHERE_ASR_THREADS, else half the logical CPUs (one per core: the vector loops saturate a core's
/// ports, the SMT sibling only contends), all of them below 8.
inline int threads() {
    static const int n = [] {
        if (const char* e = std::getenv("COHERE_ASR_THREADS")) { const int v = std::atoi(e); if (v > 0) return v; }
        const int procs = omp_get_num_procs();
        return procs >= 8 ? procs / 2 : procs;
    }();
    return n;
}

/// round to the nearest even bf16, kept as fp32
inline float rbf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}
inline float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline uint16_t f2bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

struct st_tensor {
    std::vector<int64_t> shape;
    const uint16_t* data = nullptr;
    size_t numel() const {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        return n;
    }
};

/// The BF16 tensors of a .safetensors file, mapped in place (other dtypes, such as BatchNorm's num_batches_tracked, are skipped).
struct safetensors_file {
    cohere_asr_cpu::file_map file;
    std::unordered_map<std::string, st_tensor> tensors;

    explicit safetensors_file(const std::string& path) : file(path) {
        const char* map = (const char*)file.data();
        uint64_t n;
        std::memcpy(&n, map, 8);
        auto hdr = nlohmann::json::parse(std::string(map + 8, n));
        const char* base = map + 8 + n;
        for (auto it = hdr.begin(); it != hdr.end(); ++it) {
            if (it.key() == "__metadata__" || it.value()["dtype"] != "BF16") continue;
            st_tensor t;
            t.shape = it.value()["shape"].get<std::vector<int64_t>>();
            auto off = it.value()["data_offsets"].get<std::vector<size_t>>();
            t.data = (const uint16_t*)(base + off[0]);
            tensors[it.key()] = t;
        }
    }
    const st_tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
};

inline std::vector<float> to_f32(const st_tensor& t) {
    std::vector<float> v(t.numel());
    for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(t.data[i]);
    return v;
}

/// W[N][K] (bf16 values) packed for vdpbf16ps: [N/16][K/2][16 outputs][2 k]
struct packed_w {
    std::vector<uint16_t> d;
    int N = 0, K = 0;
};

inline packed_w pack_bf16(const std::vector<float>& W, int N, int K) {
    if (N % 32 || K % 2) throw std::runtime_error("pack_bf16: N must be a multiple of 32 and K even");
    packed_w p;
    p.N = N;
    p.K = K;
    p.d.resize((size_t)N * K);
#pragma omp parallel for num_threads(threads())
    for (int nb = 0; nb < N / 16; nb++)
        for (int kk = 0; kk < K / 2; kk++)
            for (int lane = 0; lane < 16; lane++)
                for (int j = 0; j < 2; j++)
                    p.d[(((size_t)nb * (K / 2) + kk) * 16 + lane) * 2 + j] = f2bf(W[(size_t)(nb * 16 + lane) * K + 2 * kk + j]);
    return p;
}

/// C[M][N] = rbf(A[M][K] . W[N][K]^T + bias[N]), then rbf(erf GELU) when asked. A holds bf16 values, so its conversion is exact;
/// products are exact in fp32 and accumulate in fp32.
inline void gemm_bias(const float* A, int M, int K, const packed_w& W, const float* bias, int N, float* C, bool gelu) {
    namespace simd = cohere_asr_simd;
    assert(K == W.K && N == W.N);
    thread_local std::vector<uint16_t> Ab;
    Ab.resize((size_t)M * K);
    uint16_t* ab = Ab.data();
#pragma omp parallel for num_threads(threads()) if ((int64_t)M * K > (1 << 18))   // a few rows (the decoder's): no fork
    for (int64_t i = 0; i < (int64_t)M * K; i++) ab[i] = f2bf(A[i]);

    constexpr int MT = 6;   // 6 rows x 2 vectors of 16 outputs = 12 accumulators
    const int tiles = N / 32;
#pragma omp parallel for num_threads(threads()) schedule(dynamic)
    for (int tile = 0; tile < tiles; tile++) {
        const int n0 = tile * 32;
        const uint16_t* w0 = W.d.data() + (size_t)(n0 / 16) * K * 16;
        const uint16_t* w1 = w0 + (size_t)K * 16;
        for (int m = 0; m < M; m += MT) {
            const int T = std::min(MT, M - m);
            const uint16_t* a[MT];
            for (int i = 0; i < MT; i++) a[i] = ab + (size_t)std::min(m + i, M - 1) * K;
            __m512 acc0[MT], acc1[MT];
            for (int i = 0; i < MT; i++) acc0[i] = acc1[i] = _mm512_setzero_ps();
            for (int kk = 0; kk < K / 2; kk++) {
                const __m512bh wv0 = (__m512bh)_mm512_loadu_si512(w0 + (size_t)kk * 32);
                const __m512bh wv1 = (__m512bh)_mm512_loadu_si512(w1 + (size_t)kk * 32);
                for (int i = 0; i < MT; i++) {
                    int32_t pair;
                    std::memcpy(&pair, a[i] + 2 * kk, 4);
                    const __m512bh av = (__m512bh)_mm512_set1_epi32(pair);
                    acc0[i] = _mm512_dpbf16_ps(acc0[i], av, wv0);
                    acc1[i] = _mm512_dpbf16_ps(acc1[i], av, wv1);
                }
            }
            for (int i = 0; i < T; i++) {
                float* c = C + (size_t)(m + i) * N + n0;
                for (int h = 0; h < 2; h++) {
                    __m512 v = h ? acc1[i] : acc0[i];
                    if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + n0 + 16 * h));
                    v = simd::round_bf16(v);
                    if (gelu) v = simd::round_bf16(simd::gelu_erf(v));
                    _mm512_storeu_ps(c + 16 * h, v);
                }
            }
        }
    }
}

/// Pack B[N][K] (bf16 bit patterns, row stride ldb) into the vdpbf16ps layout of pack_bf16, zero past N rows up to Np (a multiple
/// of 32). K even.
inline void pack_bf16_bits(const uint16_t* B, size_t ldb, int N, int Np, int K, uint16_t* out) {
    for (int nb = 0; nb < Np / 16; nb++)
        for (int kk = 0; kk < K / 2; kk++) {
            uint16_t* o = out + (((size_t)nb * (K / 2) + kk) * 16) * 2;
            for (int lane = 0; lane < 16; lane++) {
                const int n = nb * 16 + lane;
                o[lane * 2] = n < N ? B[(size_t)n * ldb + 2 * kk] : 0;
                o[lane * 2 + 1] = n < N ? B[(size_t)n * ldb + 2 * kk + 1] : 0;
            }
        }
}

/// Serial C[M][Np] (row stride ldc) = A[M][K] . W^T in fp32, no rounding; A bf16 bits (row stride lda), W packed [Np/16][K/2][16][2].
inline void dot_bf16_f32(const uint16_t* A, size_t lda, int M, int K, const uint16_t* W, int Np, float* C, size_t ldc) {
    constexpr int MT = 6;
    for (int n0 = 0; n0 < Np; n0 += 32) {
        const uint16_t* w0 = W + (size_t)(n0 / 16) * K * 16;
        const uint16_t* w1 = w0 + (size_t)K * 16;
        for (int m = 0; m < M; m += MT) {
            const int T = std::min(MT, M - m);
            const uint16_t* a[MT];
            for (int i = 0; i < MT; i++) a[i] = A + (size_t)std::min(m + i, M - 1) * lda;
            __m512 acc0[MT], acc1[MT];
            for (int i = 0; i < MT; i++) acc0[i] = acc1[i] = _mm512_setzero_ps();
            for (int kk = 0; kk < K / 2; kk++) {
                const __m512bh wv0 = (__m512bh)_mm512_loadu_si512(w0 + (size_t)kk * 32);
                const __m512bh wv1 = (__m512bh)_mm512_loadu_si512(w1 + (size_t)kk * 32);
                for (int i = 0; i < MT; i++) {
                    int32_t pair;
                    std::memcpy(&pair, a[i] + 2 * kk, 4);
                    const __m512bh av = (__m512bh)_mm512_set1_epi32(pair);
                    acc0[i] = _mm512_dpbf16_ps(acc0[i], av, wv0);
                    acc1[i] = _mm512_dpbf16_ps(acc1[i], av, wv1);
                }
            }
            for (int i = 0; i < T; i++) {
                _mm512_storeu_ps(C + (size_t)(m + i) * ldc + n0, acc0[i]);
                _mm512_storeu_ps(C + (size_t)(m + i) * ldc + n0 + 16, acc1[i]);
            }
        }
    }
}

/// x [D] -> y = rbf(w * rbf(x * rsqrt(mean(x^2) + eps))) (CohereAsrV2RMSNorm in bf16). D a multiple of 16. y may be x.
inline void rms_row(const float* x, int D, const float* w, float eps, float* y) {
    namespace simd = cohere_asr_simd;
    __m512 s = _mm512_setzero_ps();
    for (int i = 0; i < D; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + i);
        s = _mm512_fmadd_ps(v, v, s);
    }
    const __m512 r = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(s) / (float)D + eps));
    for (int i = 0; i < D; i += 16) {
        const __m512 n = simd::round_bf16(_mm512_mul_ps(_mm512_loadu_ps(x + i), r));
        _mm512_storeu_ps(y + i, simd::round_bf16(_mm512_mul_ps(n, _mm512_loadu_ps(w + i))));
    }
}

inline __m512 sigmoid(__m512 x) {
    namespace simd = cohere_asr_simd;
    return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(_mm512_set1_ps(1.f), simd::exp(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}
/// rbf(x * sigmoid(x))
inline __m512 silu(__m512 x) { return cohere_asr_simd::round_bf16(_mm512_mul_ps(x, sigmoid(x))); }

/// y[N] = rbf(W[N][K] x[K]) (x bf16 values), W packed by pack_bf16; parallel over 64-column tiles (N a multiple of 32)
inline void gemv_bf16(const float* x, const packed_w& W, float* y) {
    namespace simd = cohere_asr_simd;
    const int K = W.K, N = W.N;
    thread_local std::vector<uint16_t> xb;
    xb.resize(K);
    for (int k = 0; k < K; k++) xb[k] = f2bf(x[k]);
    const uint16_t* xp = xb.data();
    const int tiles = (N + 63) / 64;
#pragma omp parallel for num_threads(threads()) schedule(static)
    for (int t = 0; t < tiles; t++) {
        const int n0 = t * 64, nv = std::min(4, (N - n0) / 16);
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        const uint16_t* w[4];
        for (int v = 0; v < nv; v++) w[v] = W.d.data() + (size_t)(n0 / 16 + v) * K * 16;
        for (int kk = 0; kk < K / 2; kk++) {
            int32_t pair;
            std::memcpy(&pair, xp + 2 * kk, 4);
            const __m512bh av = (__m512bh)_mm512_set1_epi32(pair);
            for (int v = 0; v < nv; v++) acc[v] = _mm512_dpbf16_ps(acc[v], av, (__m512bh)_mm512_loadu_si512(w[v] + (size_t)kk * 32));
        }
        for (int v = 0; v < nv; v++) _mm512_storeu_ps(y + n0 + 16 * v, simd::round_bf16(acc[v]));
    }
}

/// one matrix product's weights: host-packed, or the copy a gemm backend holds (or both). The backend's copy may be cut into
/// parts of consecutive output columns (parts[i] = {id, first column, columns}) when one call cannot take all N.
struct linear {
    struct part {
        int id, n0, n;
    };
    packed_w w;
    std::vector<float> b;
    std::vector<part> parts;
    int N = 0, K = 0;
    bool on_device() const { return !parts.empty(); }
};

/// set while encode(..., host = true) runs: this thread's products use the host copies
inline thread_local bool tl_host = false;

}  // namespace cohere_asr_cpu
