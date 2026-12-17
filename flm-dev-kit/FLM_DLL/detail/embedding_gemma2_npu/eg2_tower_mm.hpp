// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file eg2_tower_mm.hpp
/// \brief embedding_gemma2_npu: what the vision and audio towers share to run their linears on the text engine's
///        matmul (eg2_acc16.hpp): the package's tiled bf16 weights repacked as w16, and the bf16 row ops of the host
///        passes between the products, rounding as the tower ops round (store_m512_to_bfloat16_rne: + 0x7FFF).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <immintrin.h>
#include "typedef.hpp"
#include "buffer.hpp"
#include "eg2_acc16.hpp"
#include "eg2_host.hpp"

namespace eg2_tower {

// row n of a package linear of Din (the converter's [N / tile_N][Din / tile_K][tile_N x tile_K] blocks) -> Din bf16
inline void tiled_row(uint16_t* dst, const bf16* w, uint32_t Din, uint32_t n, uint32_t tile_K, uint32_t tile_N) {
    for (uint32_t kb = 0; kb < Din / tile_K; kb++)
        memcpy(dst + (size_t)tile_K * kb, w + (((size_t)n / tile_N * (Din / tile_K) + kb) * tile_N + n % tile_N) * tile_K,
               tile_K * sizeof(uint16_t));
}

// a w16 weight of Din x Dout: row r from src(r, dst) (false: a zero row)
template <typename App, typename S>
inline buffer<uint8_t> pack_w16(App& bo, uint32_t Din, uint32_t Dout, S&& src) {
    buffer<uint8_t> w = bo.template create_bo_buffer<uint8_t>(eg2_acc16::w16_bytes(Din, Dout));
    memset(w.data(), 0, w.size());
    #pragma omp parallel num_threads(8)
    {
        std::vector<uint16_t> t(Din);
        #pragma omp for schedule(static)
        for (int r = 0; r < (int)Dout; r++)
            if (src((uint32_t)r, t.data())) eg2_acc16::pack_w16_row(w.data(), Din, (uint32_t)r, t.data());
    }
    w.sync_to_device();
    return w;
}

// 16 floats -> bf16 as the tower ops store them (store_m512_to_bfloat16_rne: + 0x7FFF, ties away from zero)
inline void st_hu(uint16_t* p, __m512 v) {
    const __m512i u = _mm512_add_epi32(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFF));
    _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(_mm512_srli_epi32(u, 16)));
}

// 1 / sqrt(mean(x^2) + 1e-6) of n bf16 (n % 32 == 0), summed as simd_rms_norm sums (two accumulators)
inline float rms_scale(const uint16_t* x, uint32_t n) {
    using namespace eg2_host;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    for (uint32_t i = 0; i < n; i += 32) {
        const __m512 v0 = ld_bf(x + i), v1 = ld_bf(x + i + 16);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    return 1.0f / std::sqrt(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) * (1.0f / (float)n) + 1e-6f);
}

// y = bf16(x rms_scale(x) w) (y may be x)
inline void rms_bf(uint16_t* y, const uint16_t* x, const uint16_t* w, uint32_t n) {
    using namespace eg2_host;
    const __m512 r = _mm512_set1_ps(rms_scale(x, n));
    for (uint32_t i = 0; i < n; i += 16) st_hu(y + i, _mm512_mul_ps(_mm512_mul_ps(ld_bf(x + i), r), ld_bf(w + i)));
}

// x = bf16(x + y)
inline void add_bf(uint16_t* x, const uint16_t* y, uint32_t n) {
    using namespace eg2_host;
    for (uint32_t i = 0; i < n; i += 16) st_hu(x + i, _mm512_add_ps(ld_bf(x + i), ld_bf(y + i)));
}

} // namespace eg2_tower
