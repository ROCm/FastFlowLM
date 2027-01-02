// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __LLAMA_ACC16_HPP__
#define __LLAMA_ACC16_HPP__
/// \file llama_acc16.hpp
/// \brief Host side of dequant_mm_bfp16_acc16_512x1024 (MODEL_TYPE=SHARE_Q4_1) for Llama prefill.
///
/// Reads llama_npu's existing flm_q41 weight buffers (5120 B per 32x256 block, pair-interleaved
/// vertical_blocks=2, K|V|Q packed contiguously, and 512-col [up | gate] interleaved slabs)
/// with zero extra weight RAM and zero weight repacking.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "npu_utils/npu_instr_utils.hpp"
#include "typedef.hpp"

namespace llama_acc16 {

// RTP addresses (lockstep with dequant_mm_bfp16_acc16_512x1024 SHARE_Q4_1)
static constexpr uint32_t K_DIV_K_ADDR   = 5376;  // Din / 256
static constexpr uint32_t ACT_ADDR       = 5440;  // 0 = linear, 1 = silu

static constexpr uint32_t ROUND_M        = 512;
static constexpr uint32_t ROUND_N        = 1024;
static constexpr uint32_t K_SLICE        = 256;
static constexpr uint32_t TILE_BYTES     = 72;
static constexpr uint32_t QW_BLOCK_BYTES = 5120;
static constexpr uint32_t QW_BLOCK_WORDS = QW_BLOCK_BYTES / 4;  // 1280

inline size_t x_bytes(size_t rows, uint32_t Din) {
    return rows * (size_t)(Din / 8) * 9;
}

/// Convert 16 bf16 values to fp32 (__m512).
inline __m512 bf16_to_f32_16(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

/// Pack 16 fp32 values into two bfp16ebs8 blocks (9 B each: 1 shared exponent + 8 signed int8 mantissas).
inline void pack16_f32(__m512 vf, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min  = _mm512_set1_epi32(6);
    const __m512i e_mask = _mm512_set1_epi32(0xFF);
    const __m512i bias   = _mm512_set1_epi32(260);
    const __m512i u = _mm512_castps_si512(vf);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(vf, scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mv = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i em = _mm512_maskz_mov_epi32(live, e);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(em));
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mv);
    std::memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(em, 2));
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mv, 1);
    std::memcpy(d1 + 1, &m1, 8);
}

inline void zero_x_group(uint8_t* dst, uint32_t Din) {
    std::memset(dst, 0, (size_t)(Din / 8) * TILE_BYTES);
}

/// Pack `L_padded` rows of bf16 into bfp16 x tiles; rows outside `[r0, r0 + n)` are zeroed.
inline void pack_x_bf16(uint8_t* dst, const bf16* src_full, int L_padded, int r0, int n, uint32_t Din) {
    const uint32_t kt_n = Din / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int ng = L_padded / 8;
    const uint16_t* src_u16 = reinterpret_cast<const uint16_t*>(src_full);

    #pragma omp parallel for schedule(static) if(ng >= 8)
    for (int g = 0; g < ng; g++) {
        uint8_t* gdst = dst + (size_t)g * grp_bytes;
        const int row_base = g * 8;
        if (row_base + 8 <= r0 || row_base >= r0 + n) {
            zero_x_group(gdst, Din);
            continue;
        }
        for (int r = 0; r < 8; r++) {
            const int row = row_base + r;
            uint8_t* d = gdst + (size_t)r * 9;
            if (row < r0 || row >= r0 + n) {
                for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES)
                    std::memset(d, 0, 9);
            } else {
                const uint16_t* s = src_u16 + (size_t)row * Din;
                for (uint32_t kt = 0; kt < kt_n; kt += 2, s += 16, d += 2 * TILE_BYTES)
                    pack16_f32(bf16_to_f32_16(s), d, d + TILE_BYTES);
            }
        }
    }
}

/// Fused RMSNorm(residual, rms_w) -> bfp16 x tiles; rows outside `[r0, r0 + n)` are zeroed.
inline void rms_norm_and_pack_x_bf16(
    uint8_t* dst, const bf16* residual, const bf16* rms_w,
    int L_padded, int r0, int n, uint32_t D
) {
    const uint32_t kt_n = D / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int ng = L_padded / 8;
    const uint16_t* res_u16 = reinterpret_cast<const uint16_t*>(residual);
    const uint16_t* w_u16   = reinterpret_cast<const uint16_t*>(rms_w);

    #pragma omp parallel for schedule(static) if(ng >= 8)
    for (int g = 0; g < ng; g++) {
        uint8_t* gdst = dst + (size_t)g * grp_bytes;
        const int row_base = g * 8;
        if (row_base + 8 <= r0 || row_base >= r0 + n) {
            zero_x_group(gdst, D);
            continue;
        }
        for (int r = 0; r < 8; r++) {
            const int row = row_base + r;
            uint8_t* d = gdst + (size_t)r * 9;
            if (row < r0 || row >= r0 + n) {
                for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES)
                    std::memset(d, 0, 9);
                continue;
            }
            const uint16_t* s = res_u16 + (size_t)row * D;
            __m512 sum_xx = _mm512_setzero_ps();
            for (uint32_t i = 0; i < D; i += 16) {
                __m512 v = bf16_to_f32_16(s + i);
                sum_xx = _mm512_fmadd_ps(v, v, sum_xx);
            }
            const float inv_rms = 1.0f / std::sqrt(_mm512_reduce_add_ps(sum_xx) / (float)D + 1e-5f);
            const __m512 vinv = _mm512_set1_ps(inv_rms);
            for (uint32_t kt = 0; kt < kt_n; kt += 2, d += 2 * TILE_BYTES) {
                const uint32_t i = kt * 8;
                __m512 y = _mm512_mul_ps(_mm512_mul_ps(bf16_to_f32_16(w_u16 + i), bf16_to_f32_16(s + i)), vinv);
                pack16_f32(y, d, d + TILE_BYTES);
            }
        }
    }
}

/// Fast AVX-512 expf approximation (max rel err < 1e-6 on [-88, 88]) for SwiGLU.
inline __m512 fast_exp_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    x = _mm512_max_ps(lo, _mm512_min_ps(hi, x));
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, ln2_hi, x);
    r = _mm512_fnmadd_ps(fx, ln2_lo, r);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i pow2n = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n));
}

/// Fused SwiGLU(up_gate_interleaved_512) -> bfp16 x tiles [L_padded, I].
/// `up_gate` has shape [L_padded, 2*I] with 512-col interleaved slabs: [up_0..511 | gate_0..511 | ...].
inline void swiglu_interleaved_and_pack_x_bf16(
    uint8_t* dst, const bf16* up_gate, int L_padded, int r0, int n, uint32_t I
) {
    const uint32_t kt_n = I / 8;
    const size_t grp_bytes = (size_t)kt_n * TILE_BYTES;
    const int ng = L_padded / 8;
    const uint32_t slabs = I / 512;
    const uint16_t* ug_u16 = reinterpret_cast<const uint16_t*>(up_gate);
    const __m512 vone = _mm512_set1_ps(1.0f);
    const __m512 vzero = _mm512_setzero_ps();

    #pragma omp parallel for schedule(static) if(ng >= 4)
    for (int g = 0; g < ng; g++) {
        uint8_t* gdst = dst + (size_t)g * grp_bytes;
        const int row_base = g * 8;
        if (row_base + 8 <= r0 || row_base >= r0 + n) {
            zero_x_group(gdst, I);
            continue;
        }
        for (int r = 0; r < 8; r++) {
            const int row = row_base + r;
            uint8_t* d = gdst + (size_t)r * 9;
            if (row < r0 || row >= r0 + n) {
                for (uint32_t kt = 0; kt < kt_n; kt++, d += TILE_BYTES)
                    std::memset(d, 0, 9);
                continue;
            }
            const uint16_t* row_ptr = ug_u16 + (size_t)row * (2 * I);
            for (uint32_t s = 0; s < slabs; s++) {
                const uint16_t* up_p   = row_ptr + (size_t)s * 1024;
                const uint16_t* gate_p = up_p + 512;
                for (uint32_t j = 0; j < 512; j += 16, d += 2 * TILE_BYTES) {
                    __m512 u = bf16_to_f32_16(up_p + j);
                    __m512 gv = bf16_to_f32_16(gate_p + j);
                    __m512 neg_g = _mm512_sub_ps(vzero, gv);
                    __m512 silu_g = _mm512_div_ps(gv, _mm512_add_ps(vone, fast_exp_ps(neg_g)));
                    pack16_f32(_mm512_mul_ps(u, silu_g), d, d + TILE_BYTES);
                }
            }
        }
    }
}

/// Generate NPU instruction sequence for SHARE_Q4_1 (rows % 512 == 0, Din % 256 == 0, Dout % 1024 == 0, act == 0).
inline void gen_seq(
    npu_sequence* seq, uint32_t rows, uint32_t Din, uint32_t Dout,
    size_t w_offset, size_t y_offset = 0, int act = 0, size_t x_offset = 0,
    uint32_t y_pitch = 0, bool rn_outer = false
) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && Dout % ROUND_N == 0);
    assert(act == 0 || act == 1);
    if (y_pitch == 0) y_pitch = Dout;
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);

    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;  // 2560 words (8 x 320 for shim BD dim <= 1023)
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }
    }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, uint32_t rn) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset),
                        x_bd = npu_bd_id(1 + bd_offset),
                        w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t pair_c = 16 * rn + 2 * c;
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair_c * pair_all_k;
            seq->npu_dma_memcpy_nd(
                4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 8, pair_words / 8}, {pair_words, pair_all_k, pair_words / 8, 1},
                -1, 0, false, aggressive_cache
            );
            const uint32_t a = c / 2;
            const uint32_t ycol = ROUND_N * rn + 512 * ((2 * a) / 4) + 256 * (a % 2);
            const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 256 * (c % 2)) * y_pitch + ycol;
            seq->npu_dma_memcpy_nd(
                2, 0, S2MM, IT[c], y_bd, it_channel_0,
                {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, y_pitch, 1},
                -1, 0, true
            );
        }
        for (uint32_t i = 0; i < 4; i++) {
            const uint32_t x_word = (uint32_t)(x_offset / 4)
                                  + (64 * rm + 32 * (i / 2)) * x_row8_words
                                  + (i % 2) * (16 * TILE_BYTES / 4);
            seq->npu_dma_memcpy_nd(
                4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1},
                -1, 0, false
            );
        }
        if (round > 0) {
            for (uint32_t c = 0; c < 8; c++)
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        }
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    if (rn_outer) {
        for (uint32_t rn = 0; rn < rounds_n; rn++)
            for (uint32_t rm = 0; rm < rounds_m; rm++)
                emit(rm, rn);
    } else {
        for (uint32_t rm = 0; rm < rounds_m; rm++)
            for (uint32_t rn = 0; rn < rounds_n; rn++)
                emit(rm, rn);
    }
    for (uint32_t c = 0; c < 8; c++)
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace llama_acc16

#endif
