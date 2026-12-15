// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file d1_acc16q.hpp
/// \brief host side of the d1 Q4_K prompt matmul (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE TEXT; the
///        engine's copy of its host/seq_gen.hpp, keep in sync): Q4_K weights dequantized on the cores, the x operand
///        in bfp16 from DDR, bf16 partial sums between 256-k slices. x, y and the act 5 hidden channels are those of
///        d1_acc16 (TEXT_W16), so a Q4_K GLU feeds a bfp16-tile down projection and back.
///          arg 0: y  bf16 [rows][pitch] (or, act 5, the hidden channels as the next mm's x: d1_acc16::hid_bytes)
///          arg 1: x  d1_acc16's x operand, or an act 5 output (x_hid)
///          arg 2: w  Q4_K blocks in reorder's layout
///        A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
///        columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
#include <cassert>
#include <cstdint>
#include <cstring>
#include "npu_utils/npu_instr_utils.hpp"
#include "d1_acc16.hpp"

namespace d1_acc16q {

// RTP addresses (build/TEXT/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 5 GLU -> bfp16 x

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = d1_acc16::TILE_BYTES;
/// one FLM Q4_K block: 32 weight rows x 256 k
static constexpr uint32_t QW_BLOCK_BYTES = 4736, QW_BLOCK_WORDS = QW_BLOCK_BYTES / 4;

inline size_t q4k_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 32 * (Din / K_SLICE) * QW_BLOCK_BYTES; }

/// the package's blocks [Dout / 32][Din / 256][4736] (rows [r0, r0 + rows) of the tensor at src) -> the kernel's
/// layout at dst: per pair of 32-row blocks, per k slice, the two blocks one after the other
inline void reorder(uint8_t* dst, const uint8_t* src, uint32_t Din, uint32_t rows) {
    assert(rows % 64 == 0 && Din % K_SLICE == 0);
    const uint32_t slices = Din / K_SLICE;
    const int pairs = (int)(rows / 64);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < pairs; p++)
        for (uint32_t k = 0; k < slices; k++)
            for (uint32_t v = 0; v < 2; v++)
                std::memcpy(dst + (((size_t)p * slices + k) * 2 + v) * QW_BLOCK_BYTES,
                            src + (((size_t)(2 * p + v)) * slices + k) * QW_BLOCK_BYTES, QW_BLOCK_BYTES);
}

/// can the unit compute rows x Din -> Dout with act (Dout = the weight rows)
inline bool supports(uint32_t rows, uint32_t Din, uint32_t Dout, int act) {
    const bool glu = act == 5;
    if (rows % ROUND_M || Din % K_SLICE || !(act == 0 || act == 1 || act == 5)) return false;
    return Dout % ROUND_N == 0 || (Dout % ROUND_N == 512 && !glu && Dout >= 3 * 512);
}

/// rows a multiple of 512, Din of 256, Dout (weight rows) of 1024, or of 512 and >= 1536 when not GLU; offsets in
/// bytes (w, x) / elements (y); y_pitch = y row pitch in elements (0: Dout)
///   act 0 none, 1 silu: y[:, n] = act(x . w[n])
///   act 5 GLU, weights in slabs [up 512 | gate 512], y = the Dout / 2 hidden channels silu(gate) * up as bfp16 x
///         in d1_acc16::hid_bytes(rows, Dout / 2)
///   x_hid: x is such an act 5 output with Din channels (at x_offset)
/// Every round has the same DMAs as a plain one (only addresses and strides change):
///   GLU: core column c of slab s gets the up pair 16 s + c and the gate pair 16 s + 8 + c (64 channels each)
///   Dout % 1024 == 512: per 512 rows a first round computes columns 0-511 (core columns 0-3, memtiles 0-3);
///   core columns 4-7 repeat that work and memtiles 4-7 write it to columns 1024-1535, which the same shim
///   channel overwrites in the next round. The full rounds then cover columns 512 ..
inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                   const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                   uint32_t y_pitch = 0, const bool x_hid = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 5, half = Dout % ROUND_N == 512;
    assert(supports(rows, Din, Dout, act));
    assert(!x_hid || Din / K_SLICE <= 64);   // the slices are the x BD's repeat count
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;            // = Q4_K blocks per weight row block
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // two vertically interleaved blocks of one k slice
    const uint32_t pair_all_k = slices * pair_words;  // one pair of row blocks (64 weight rows), all k slices
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;
    static constexpr uint32_t HID = d1_acc16::HID_REGION_BYTES;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    // one round: per column c the weights of core column c (pairs `pair(c)` and + `pair_step`) and the y of
    // memtile c (rows 128 (c % 4) .., 512 columns from `col(c)`)
    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto pair, uint32_t pair_step, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            // per k slice the 4 blocks in order (first pair: blocks 0, 1; second pair: blocks 2, 3)
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, pair_step * pair_all_k, pair_words / 4, 1},
                -1, 0, false, aggressive_cache);
            if (act == 5) {
                // the region of rows 128 (4 rm + c % 4) .., channel slice col(c) / 512: per row the 4 cores'
                // 256 B to their 32 KB quarters
                const uint32_t region = (4 * rm + c % 4) * (Dout / 512) + col(c) / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 128, 4, 64}, {0, 64, 8192, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: 16 row groups of 8 x [k slice][group][32 tiles]
            if (x_hid) {
                // per k slice the region of the core row's 128 rows: per group the 4 quarters' 8 tiles
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (4 * rm + i) * slices * (HID / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 16, 4, 8 * TILE_BYTES / 4}, {HID / 4, 512, 8192, 1});
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * i) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half)
            emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu)
                emit(rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            else
                emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
        }
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace d1_acc16q
