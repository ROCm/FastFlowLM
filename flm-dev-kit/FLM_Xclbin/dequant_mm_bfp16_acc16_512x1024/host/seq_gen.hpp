// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SEQ_GEN_HPP__
#define __SEQ_GEN_HPP__
#pragma once
#include <cmath>
#include <cstring>
#include "npu_utils/npu_utils.hpp"
#include "weights_desc.hpp"

// Host side of dequant_mm.xclbin (dequant_mm_bfp16_acc16_512x1024). Keep in sync with the engine's copy.
//   arg 0: y  bf16 [rows][Dout]
//   arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8), see acc16_pack_x
//   arg 2: w  Q4_K in the device layout (reorder_cpy, vertical_blocks = 2)
// A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
// columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
namespace acc16 {

// RTP addresses (build/xclbins/rtp_addresses.txt; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 2 gelu

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t QW_BLOCK_WORDS = 4736 / 4;

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

// 8 values -> one bfp16 block (exponent byte, 8 int8 mantissas, value q x 2^(e - 133)); round to nearest even,
// saturating; a block whose largest biased exponent is below 6 is zero
inline void pack_block(const float* v, uint8_t* b) {
    uint32_t e = 0;
    for (int i = 0; i < 8; i++) { uint32_t u; memcpy(&u, &v[i], 4); e = std::max(e, (u >> 23) & 0xFF); }
    if (e < 6) { memset(b, 0, 9); return; }
    const float scale = std::ldexp(1.0f, 133 - (int)e);
    b[0] = (uint8_t)e;
    for (int i = 0; i < 8; i++) {
        const float q = std::nearbyint(v[i] * scale);
        b[1 + i] = (uint8_t)(int8_t)std::clamp(q, -128.0f, 127.0f);
    }
}
inline float unpack_value(const uint8_t* b, int i) { return b[0] ? std::ldexp((float)(int8_t)b[1 + i], (int)b[0] - 133) : 0.0f; }

// rows x Din bf16 (row major) -> the x operand; rows a multiple of 8
template <typename T>
inline void acc16_pack_x(uint8_t* dst, const T* x, uint32_t rows, uint32_t Din) {
    assert(rows % 8 == 0 && Din % 8 == 0);
    const uint32_t kt_n = Din / 8;
#pragma omp parallel for schedule(static)
    for (uint32_t g = 0; g < rows / 8; g++)
        for (uint32_t r = 0; r < 8; r++)
            for (uint32_t kt = 0; kt < kt_n; kt++) {
                float v[8];
                for (int i = 0; i < 8; i++) v[i] = (float)x[(size_t)(8 * g + r) * Din + 8 * kt + i];
                pack_block(v, dst + ((size_t)g * kt_n + kt) * TILE_BYTES + r * 9);
            }
}

// rows a multiple of 512, Dout of 1024, Din of 256; offsets in bytes (w, x) / elements (y)
inline void gen_dequant_mm_acc16(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                                 const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(rows % ROUND_M == 0 && Dout % ROUND_N == 0 && Din % K_SLICE == 0);
    assert(act == 0 || act == 1 || act == 2);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;            // = Q4_K blocks per weight row block
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // two vertically interleaved blocks of one k slice
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            const uint32_t round = rm * rounds_n + rn;
            const uint32_t bd_offset = (round % 2) * 8;
            const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
            for (uint32_t c = 0; c < 8; c++) {
                // weights of column c: row blocks 32 rn + 4 c .. + 3, i.e. pair rows 16 rn + 2 c, + 1; per k slice
                // the 4 blocks in order (pair 0: blocks 0, 1; pair 1: blocks 2, 3)
                const uint32_t w_word = (uint32_t)(w_offset / 4) + (16 * rn + 2 * c) * slices * pair_words;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, slices * pair_words, pair_words / 4, 1},
                    -1, 0, false, aggressive_cache);
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * Dout + ROUND_N * rn + 512 * (c / 4);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, Dout, 1}, -1, 0, true);
            }
            for (uint32_t i = 0; i < 4; i++) {
                // core row i: 16 row groups of 8 x [k slice][group][32 tiles]
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * i) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        }
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace acc16
#endif
