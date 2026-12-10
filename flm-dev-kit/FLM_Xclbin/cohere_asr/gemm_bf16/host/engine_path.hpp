// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file engine_path.hpp
/// \brief The current path the test compares against: how the cohere_asr_npu engine (FLM_DLL/detail/cohere_asr_npu/npu/
///        cohere_asr_gemm_npu.cpp, port branch at 76383f2d) packs X to bfp16 for audio_gemm.xclbin and unpacks its y,
///        exact_a included. Copied, with rows taken from a plain [M][K] fp32 array (bf16 values) instead of a callback.
#pragma once
#include <immintrin.h>
#include <omp.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "../../../bfp16_gemm/host/pack_bfp16.hpp"
#include "../../../bfp16_gemm/host/seq_gen.hpp"

namespace engine_path {

constexpr float LO_SCALE = 256.f;   // the rest of A is scaled up so the bias the cores add to it costs no precision

/// encode_block as the cores' bf16 -> bfp16 conversion does it (conv_even): when the block's largest value rounds up to a
/// mantissa of 128 (a value with mantissa bits 0x7F at the block's exponent), the block takes the next exponent and every
/// value is rounded again at that coarser step. encode_block keeps the exponent and saturates that value to 127.
inline void encode_block_hw(uint8_t* out, const uint16_t* v) {
    int ex[8], mx = 0;
    for (int i = 0; i < 8; i++) { ex[i] = (v[i] >> 7) & 0xFF; if (ex[i] > mx) mx = ex[i]; }
    for (int bump = 0; bump < 2; bump++) {
        bool over = false;
        for (int i = 0; i < 8; i++) {
            int32_t mag = (int32_t)(((uint32_t)v[i] & 0x7Fu) << 16);
            if (ex[i]) mag |= 0x800000;
            const int32_t s = (v[i] & 0x8000u) ? -mag : mag;
            int sh = 17 + mx + bump - ex[i]; if (sh > 31) sh = 31;
            int32_t q = s >> sh;
            const int32_t rem = s - (int32_t)((uint32_t)q << sh), half = 1 << (sh - 1);
            if (rem > half || (rem == half && (q & 1))) q++;
            if (q > 127) { over = true; q = 127; }
            out[1 + i] = (uint8_t)(int8_t)q;
        }
        out[0] = (uint8_t)(mx + bump);
        if (!over) return;
    }
}

inline __m512 round_bf16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1))));
    return _mm512_castsi512_ps(_mm512_and_si512(u, _mm512_set1_epi32((int)0xFFFF0000u)));
}
inline __m512 load_bf16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/// two bfp16 blocks from 16 floats (rounded to bf16 first), the same integer steps as encode_block, one block per 8 lanes.
/// rest (optional): (bf16(a) - its bfp16 value) * LO_SCALE
inline void encode2(uint8_t* o0, uint8_t* o1, const float* a, float* rest) {
    const __m512i one = _mm512_set1_epi32(1);
    __m512i u = _mm512_castps_si512(_mm512_loadu_ps(a));
    u = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), _mm512_and_si512(_mm512_srli_epi32(u, 16), one))), 16);
    const __m512i ex = _mm512_and_si512(_mm512_srli_epi32(u, 7), _mm512_set1_epi32(0xFF));
    const __m512i x1 = _mm512_set_epi32(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    const __m512i x2 = _mm512_set_epi32(13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2);
    const __m512i x4 = _mm512_set_epi32(11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4);
    __m512i mx = _mm512_max_epi32(ex, _mm512_permutexvar_epi32(x1, ex));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x2, mx));
    mx = _mm512_max_epi32(mx, _mm512_permutexvar_epi32(x4, mx));
    __m512i mag = _mm512_slli_epi32(_mm512_and_si512(u, _mm512_set1_epi32(0x7F)), 16);
    mag = _mm512_mask_or_epi32(mag, _mm512_test_epi32_mask(ex, ex), mag, _mm512_set1_epi32(0x800000));
    const __m512i s = _mm512_mask_sub_epi32(mag, _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x8000)), _mm512_setzero_si512(), mag);
    const __m512i sh = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(mx, _mm512_set1_epi32(17)), ex), _mm512_set1_epi32(31));
    __m512i q = _mm512_srav_epi32(s, sh);
    const __m512i rem = _mm512_sub_epi32(s, _mm512_sllv_epi32(q, sh));
    const __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(sh, one));
    const __mmask16 up = _mm512_cmpgt_epi32_mask(rem, half) | (_mm512_cmpeq_epi32_mask(rem, half) & _mm512_test_epi32_mask(q, one));
    q = _mm512_min_epi32(_mm512_mask_add_epi32(q, up, q, one), _mm512_set1_epi32(127));
    alignas(16) uint8_t qb[16], eb[16];
    _mm_store_si128((__m128i*)qb, _mm512_cvtepi32_epi8(q));
    _mm_store_si128((__m128i*)eb, _mm512_cvtepi32_epi8(mx));
    o0[0] = eb[0];
    std::memcpy(o0 + 1, qb, 8);
    o1[0] = eb[8];
    std::memcpy(o1 + 1, qb + 8, 8);
    if (rest) {   // block value = q * 2^(mx - 133); blocks under 2^-120 decode to 0 (their rest is then the whole value)
        const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_max_epi32(_mm512_sub_epi32(mx, _mm512_set1_epi32(6)), _mm512_setzero_si512()), 23));
        const __m512 val = _mm512_mul_ps(_mm512_cvtepi32_ps(q), scale);
        const __m512 a_bf = _mm512_castsi512_ps(_mm512_slli_epi32(u, 16));
        _mm512_storeu_ps(rest, _mm512_mul_ps(_mm512_sub_ps(a_bf, val), _mm512_set1_ps(LO_SCALE)));
    }
}

/// rows [r0, r0 + rows) of A [.][K] -> x blocks (K % 16 == 0 here); lo (optional): the rest of A, scaled by LO_SCALE
inline void pack_x(uint8_t* hi, uint8_t* lo, const float* A, int K, int r0, int rows, int KC, int threads) {
    constexpr size_t BLOCK = bfp16_gemm::X_BLOCK_WORDS * 4;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int rb = 0; rb < (rows + 15) / 16; rb++) {
        const float* a[16];
        const bool full = rb * 16 + 16 <= rows;
        for (int i = 0; i < 16; i++) a[i] = rb * 16 + i < rows ? A + (size_t)(r0 + rb * 16 + i) * K : nullptr;
        alignas(64) uint8_t bh[BLOCK], bl[BLOCK];
        for (int kc = 0; kc < KC; kc++) {
            if (!full) {
                std::memset(bh, 0, BLOCK);
                std::memset(bl, 0, BLOCK);
            }
            for (int i = 0; i < 16; i++) {
                if (!a[i]) continue;
                uint8_t* h = bh + (i / 8) * 72 + (i % 8) * 9;
                uint8_t* l = bl + (i / 8) * 72 + (i % 8) * 9;
                for (int kt = 0; kt < 16; kt += 2) {
                    const int k8 = kc * 16 + kt;
                    float rest[16] = {};
                    encode2(h + kt * 144, h + (kt + 1) * 144, a[i] + 8 * k8, lo ? rest : nullptr);
                    if (lo) encode2(l + kt * 144, l + (kt + 1) * 144, rest, nullptr);
                }
            }
            std::memcpy(hi + ((size_t)rb * KC + kc) * BLOCK, bh, BLOCK);
            if (lo) std::memcpy(lo + ((size_t)rb * KC + kc) * BLOCK, bl, BLOCK);
        }
    }
}

/// pack_x without the rest, with encode_block_hw: the x blocks exactly as the cores of gemm_bf16 make them (a check, not fast)
inline void pack_x_hw(uint8_t* hi, const float* A, int K, int r0, int rows, int KC, int threads) {
    constexpr size_t BLOCK = bfp16_gemm::X_BLOCK_WORDS * 4;
#pragma omp parallel for num_threads(threads)
    for (int rb = 0; rb < (rows + 15) / 16; rb++)
        for (int kc = 0; kc < KC; kc++) {
            uint8_t* blk = hi + ((size_t)rb * KC + kc) * BLOCK;
            std::memset(blk, 0, BLOCK);
            for (int i = 0; i < 16 && rb * 16 + i < rows; i++)
                for (int kt = 0; kt < 16; kt++) {
                    uint16_t v[8];
                    for (int e = 0; e < 8; e++) v[e] = pack_bfp16::f32_to_bf16(A[(size_t)(r0 + rb * 16 + i) * K + kc * 128 + kt * 8 + e]);
                    encode_block_hw(blk + kt * 144 + (i / 8) * 72 + (i % 8) * 9, v);
                }
        }
}

/// W [N][K] -> chunk (nb, column, kc, half) = [4 jp][16 k tiles][2][8 columns][9 B], then the half's 64 bf16 biases
inline void pack_w(uint8_t* dst, const float* W, const float* bias, int N, int K, int n_pad, int k_pad) {
    const int KC = k_pad / 128;
    const size_t half_bytes = bfp16_gemm::W_HALF_WORDS * 4;
#pragma omp parallel for
    for (int n = 0; n < n_pad; n++) {
        const int nb = n / 1024, col = (n / 128) % 8, h = (n / 64) % 2, jp = (n / 16) % 4, j = (n / 8) % 2, c8 = n % 8;
        const uint16_t b = (n < N && bias) ? pack_bfp16::f32_to_bf16(bias[n]) : 0;
        for (int kc = 0; kc < KC; kc++) {
            uint8_t* chunk = dst + ((((size_t)nb * 8 + col) * KC + kc) * 2 + h) * half_bytes;
            for (int kt = 0; kt < 16; kt++) {
                uint16_t v[8] = {};
                if (n < N)
                    for (int i = 0; i < 8; i++) {
                        const int k = kc * 128 + kt * 8 + i;
                        if (k < K) v[i] = pack_bfp16::f32_to_bf16(W[(size_t)n * K + k]);
                    }
                pack_bfp16::encode_block(chunk + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9, v);
            }
            std::memcpy(chunk + 9216 + 2 * (n % 64), &b, 2);
        }
    }
}

/// y rows [0, rows) (pitch n_pad; with split, the rest's rows from ye on) -> C rows (pitch N), as the engine's run_packed
inline void unpack(const uint16_t* y, size_t ye, int n_pad, bool split, const float* bias, int rows, int N, float* C, int threads) {
#pragma omp parallel for num_threads(threads)
    for (int r = 0; r < rows; r++) {
        const uint16_t* yh = y + (size_t)r * n_pad;
        const uint16_t* yl = yh + ye;
        float* out = C + (size_t)r * N;
        for (int n = 0; n < N; n += 16) {
            __m512 v = load_bf16(yh + n);
            if (split) {
                const __m512 rest = _mm512_sub_ps(load_bf16(yl + n), _mm512_loadu_ps(bias + n));
                v = round_bf16(_mm512_fmadd_ps(rest, _mm512_set1_ps(1.f / LO_SCALE), v));
            }
            _mm512_storeu_ps(out + n, v);
        }
    }
}

}  // namespace engine_path
