// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file exaone_acc16.hpp
/// \brief The prefill matmuls on dequant_mm.xclbin (FLM_Xclbin/EXAONE3_5/prefill_mm for Q8_0 weights,
///        FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024 SHARE for Q4_K): weights read in place from the decode buffers
///        (the `pairs` order, no second copy), the x operand in bfp16 packed by the host, bf16 y.
///          arg 0: y  bf16 [rows][Dout] (act 5: the GLU's hidden channels as the next matmul's x, hid_bytes)
///          arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8),
///                    or an act 5 output (x_hid)
///          arg 2: w  a layer's projection buffer
///        A round is 512 rows x 1024 output columns; the 4 cores of a column split n, memtile c returns rows
///        256 (c % 2) .. x columns 256 (c / 2) .. of the round.
/// \note The host sequence follows muse_glimmer_acc16.hpp (share mode), copied under this engine's namespace
///       (engines share no inline code, see -Wl,-Bsymbolic-functions).
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"

namespace exaone_acc16 {

// RTP addresses (build/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // k slices of the run
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 5 GLU -> bfp16 x

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t MAX_ITER = 63;               // a shim BD's iteration count

// act 5 output: 72 KB per (256 rows, 256-channel k slice), 8 compact 9 KB quarters (first 72 of 256 S2MM rows),
// plus a 92 KB scratch tail (the 184 unused S2MM rows) shared across rounds
static constexpr uint32_t HID_REGION_BYTES  = 72 * 1024;
static constexpr uint32_t HID_SCRATCH_WORDS = 184 * 4 * 32;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

inline size_t hid_bytes(size_t rows, uint32_t channels) {
    return rows / 256 * (channels / K_SLICE) * HID_REGION_BYTES + HID_SCRATCH_WORDS * 4;
}

/// 16 fp32 bit patterns with zero low halves (bf16 << 16) -> two bfp16 blocks (9 B each) at d0 and d1. Per 8 values
/// the largest biased exponent e, mantissas round(v x 2^(133 - e)) saturated to int8 (round to nearest even); a block
/// with e < 6 is zero.
inline void pack16u(__m512i u, uint8_t* d0, uint8_t* d1) {
    const __m512i e_min = _mm512_set1_epi32(6), e_mask = _mm512_set1_epi32(0xFF), bias = _mm512_set1_epi32(260);
    __m512i e = _mm512_and_si512(_mm512_srli_epi32(u, 23), e_mask);
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_CDAB));
    e = _mm512_max_epu32(e, _mm512_shuffle_epi32(e, _MM_PERM_BADC));
    e = _mm512_max_epu32(e, _mm512_shuffle_i32x4(e, e, _MM_SHUFFLE(2, 3, 0, 1)));
    const __mmask16 live = _mm512_cmpge_epu32_mask(e, e_min);
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(bias, e), 23));
    const __m512i q = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(u), scale),
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i mv = _mm512_maskz_cvtsepi32_epi8(live, q);
    const __m512i ez = _mm512_maskz_mov_epi32(live, e);
    const uint64_t m0 = (uint64_t)_mm_cvtsi128_si64(mv);
    const uint64_t m1 = (uint64_t)_mm_extract_epi64(mv, 1);
    d0[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(ez));
    memcpy(d0 + 1, &m0, 8);
    d1[0] = (uint8_t)_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(ez, 2));
    memcpy(d1 + 1, &m1, 8);
}

/// \brief where row l's first 9 bytes are in an x operand of Din columns; its next 16 values go 2 tiles further
inline uint8_t* row_dst(uint8_t* x, size_t l, uint32_t Din) {
    return x + (l / 8) * x_bytes(8, Din) + (l % 8) * 9;
}

/// \brief one run: rows (a multiple of 512) x Din -> Dout (= the weight rows)
/// \param y_base act 0: y element offset (rows of Dout bf16); act 5: element offset of the hid_bytes(rows, Dout / 2)
///        output
/// \param w_offset bytes into the weight buffer of the matrix
/// \param block_words 32-bit words of one 32 x 256 weight block (8704 B Q8_0, 4736 B Q4_K; the unit is built for one)
/// \param glu_piece act 5: rows per [up | gate] piece of the weights
/// \param x_hid x is an act 5 output of Din channels
/// act 5: core column c of round n gets the up pair and the gate pair of hidden channels 512 n + 64 c.
/// Dout % 1024 == 512: per 512 rows a first round computes columns 0-511 (core columns 0-3, memtiles 0-3); core
/// columns 4-7 repeat that work and memtiles 4-7 write it to columns 1024-1535, which the same shim channel
/// overwrites in the next round. The full rounds then cover columns 512 ..
inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout, const size_t y_base,
                   const size_t w_offset, const uint32_t block_words, const int act,const uint32_t glu_piece = 0, const bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const uint32_t slices = Din / K_SLICE;
    const bool glu = act == 5, half = Dout % ROUND_N == 512;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && slices >= 1 && slices <= MAX_ITER);
    assert(act == 0 || (act == 5 && glu_piece == 512));
    assert(Dout % ROUND_N == 0 || (half && act == 0 && Dout >= 3 * 512));
    assert(w_offset % 4 == 0 && y_base % 2 == 0);
    const uint32_t pair_words = 2 * block_words;          // two vertically interleaved blocks of one k slice
    const uint32_t pair_all_k = slices * pair_words;      // one pair of row blocks (64 weight rows), all k slices
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    // one round: per column c the weights of core column c (pairs `pair(c)` and + `pair_step`) and the y of memtile c
    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        const npu_bd_id y2_bd = npu_bd_id(5 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 16, pair_words / 16}, {pair_words, pair_step * pair_all_k, pair_words / 16, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t a = c / 2, ycol = col(2 * a) + 256 * (a % 2);
            if (glu) {
                const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                const uint32_t y_word = (uint32_t)(y_base / 2) + region * (HID_REGION_BYTES / 4)
                                      + (a % 2) * (HID_REGION_BYTES / 8);
                const uint32_t s_word = (uint32_t)(y_base / 2) + (rows / 256) * (Dout / 512) * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 72, 4, 32}, {0, 32, HID_REGION_BYTES / 32, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y2_bd, it_channel_0,
                    {0, 0, 0, s_word}, {1, 1, 1, HID_SCRATCH_WORDS}, {0, 0, 0, 1}, -1, 0, true);
            } else {
                const uint32_t row = ROUND_M * rm + 256 * (c % 2);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_base + (size_t)row * Dout + ycol)}, {1, 1, 256, 256}, {0, 0, Dout, 1},
                    -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            if (x_hid) {
                const uint32_t x_word = ((2 * rm + i / 2) * slices) * (HID_REGION_BYTES / 4) + (i % 2) * (HID_REGION_BYTES / 8);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 32, 4, 4 * TILE_BYTES / 4},
                    {HID_REGION_BYTES / 4, 4 * TILE_BYTES / 4, HID_REGION_BYTES / 32, 1});
            } else {
                const uint32_t x_word = (64 * rm + 32 * (i / 2)) * x_row8_words + (i % 2) * (16 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 32, 16 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                if (glu) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    const uint32_t P = glu_piece / 64;   // pairs per piece
    // n rounds outermost: consecutive rounds reread the same weights (cached shim reads)
    if (half)
        for (uint32_t rm = 0; rm < rounds_m; rm++)
            emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
    for (uint32_t rn = 0; rn < rounds_n; rn++)
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            if (glu)   // hidden channels 512 rn + 64 c = up pair h of piece h / P
                emit(rm, [&](uint32_t c) { const uint32_t h = 8 * rn + c; return 2 * P * (h / P) + h % P; },
                     P, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            else
                emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
        }
    for (uint32_t c = 0; c < 8; c++) {
        seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        if (glu) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace exaone_acc16
