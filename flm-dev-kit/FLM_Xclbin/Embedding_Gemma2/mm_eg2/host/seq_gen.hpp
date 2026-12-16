// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SEQ_GEN_HPP__
#define __SEQ_GEN_HPP__
#pragma once
#include <cmath>
#include <cstring>
#include "npu_utils/npu_utils.hpp"
#include "weights_desc.hpp"

// Host side of dequant_mm.xclbin (Embedding_Gemma2/mm_eg2, the embedding_gemma2 fork of
// dequant_mm_bfp16_acc16_512x1024). Keep in sync with the engine's copy.
//   arg 0: y  bf16 [rows][y_pitch] (GLU: see glu_col)
//   arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8), see acc16_pack_x
//   arg 2: w  Q4_K in the device layout (reorder_cpy, vertical_blocks = 2)
// A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
// columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
namespace acc16 {

// RTP addresses (build/xclbins/rtp_addresses.txt; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // Din / 256
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 1 silu, 2 gelu, 3 GLU, 4 x sigmoid(1.702 x), 5 GLU -> bfp16 x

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

// rows x Din (row major) -> the x operand; rows a multiple of 8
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

// GLU (act 3) output: hidden channel ch of y (L x Dout) is at this column; the other 64 of every 128 columns
// hold the gate projection, unused
inline uint32_t glu_col(uint32_t ch) { return 128 * (ch / 64) + ch % 64; }

// GLU into bfp16 x (act 5): the hidden channels leave as the x operand of the next mm (x_hid), in regions of
// 128 KB, one per 128 rows (row block rb) and 256 channel k slice s: [core q 4][row 128][256 B], where the
// 128 x 64 channels of q are the 8 tiles (8 rows x 8 k, 72 B) of each 8 rows at the start of their 2 KB.
static constexpr uint32_t HID_REGION_BYTES = 128 * 1024;
inline size_t hid_bytes(size_t rows, uint32_t channels) { return rows / 128 * (channels / K_SLICE) * HID_REGION_BYTES; }
// byte offset of the tile of rows 8 g8 .. and channels 8 kt ..
inline size_t hid_tile_offset(uint32_t g8, uint32_t kt, uint32_t channels) {
    const size_t region = (size_t)(g8 / 16) * (channels / K_SLICE) + kt / 32;
    return region * HID_REGION_BYTES + (kt % 32 / 8) * 32768 + (g8 % 16) * 2048 + (kt % 8) * TILE_BYTES;
}

// SHARE build (dequant_mm.xclbin of MODEL_TYPE=SHARE): the 4 cores of a column split the n of its 128 (256 m x
// 64 n each); memtile c returns rows 256 (c % 2) .. of the round x the 256 columns of core columns 2 (c / 2) ..
// GLU: core (row pair, column c, h) holds 32 up + 32 gate channels, so 32 hidden channels of every 64 columns
inline uint32_t glu_col_share(uint32_t ch) { return 64 * (ch / 32) + ch % 32; }
// act 5: the same bytes as hid_bytes in regions of 256 KB, one per 256 rows and 256 channel k slice:
// [channel block 8 (32 each)][m8 group 32][1 KB], the group's 4 tiles at the start of its 1 KB
static constexpr uint32_t HID_REGION_BYTES_S = 256 * 1024;
inline size_t hid_tile_offset_share(uint32_t g8, uint32_t kt, uint32_t channels) {
    const size_t region = (size_t)(g8 / 32) * (channels / K_SLICE) + kt / 32;
    return region * HID_REGION_BYTES_S + (kt % 32 / 4) * 32768 + (g8 % 32) * 1024 + (kt % 4) * TILE_BYTES;
}

// rows a multiple of 512, Din of 256, Dout (weight rows) of 1024, or of 512 and >= 1536 when act != 3 / 5;
// one k half of the pre-packed bf16 weights of 128 columns (VISION / TEXT_W16 builds, see acc16_pack_w16)
static constexpr uint32_t W16_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES + 128 * 2;   // 18688

// TEXT_W16 rounds of one 512-row block in one set of BDs (repeat count = the n rounds), fewer shim commands for
// short k; off: one BD set per round (the A/B baseline)
inline bool group_rounds = true;

// offsets in bytes (w, x) / elements (y); y_pitch = y row pitch in elements (0: Dout)
//   act 0 none, 1 silu, 2 gelu: y[:, n] = act(x . w[n])
//   act 3 GLU: weights in slabs [up 512 | gate 512]; y[:, glu_col(512 s + i)] = silu(x . gate_i) * (x . up_i) of slab s
//   act 5 GLU as act 3, y = the Dout / 2 hidden channels as bfp16 x in hid_bytes(rows, Dout / 2) (y_pitch unused)
//   x_hid: x is such an act 5 output with Din channels (at x_offset)
// Every round has the same DMAs as a plain one (only addresses and strides change):
//   GLU: core column c of slab s gets the up pair 16 s + c and the gate pair 16 s + 8 + c (64 channels each)
//   Dout % 1024 == 512: per 512 rows a first round computes columns 0-511 (core columns 0-3, memtiles 0-3);
//   core columns 4-7 repeat that work and memtiles 4-7 write it to columns 1024-1535, which the same shim
//   channel overwrites in the next round. The full rounds then cover columns 512 ..
//   w16: the TEXT_W16 build, weights of acc16_pack_w16 (act 3 / 5: of acc16_pack_w16_glu) instead of Q4_K
// share: for the SHARE build (same weights and rounds; x, y and act 5 / x_hid patterns as above, GLU columns of
// glu_col_share); Q4_K weights only (not with w16)
inline void gen_dequant_mm_acc16(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                                 const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                                 uint32_t y_pitch = 0, const bool x_hid = false, const bool w16 = false,
                                 const bool share = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool glu = act == 3 || act == 5, half = Dout % ROUND_N == 512;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && act >= 0 && act <= 5 && act != 4);
    assert(w16 && !share);   // the TEXT_W16 build (x of core columns 4-7 from the odd memtiles)
    assert(Dout % ROUND_N == 0 || (half && !glu));
    assert(!x_hid || Din / K_SLICE <= 64);   // the slices are the x BD's repeat count
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;            // = Q4_K blocks per weight row block
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;   // two vertically interleaved blocks of one k slice
    const uint32_t pair_all_k = slices * pair_words;  // one pair of row blocks (64 weight rows), all k slices
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    // one round: per column c the weights of core column c (pairs `pair(c)` and + `pair_step`) and the y of
    // memtile c (rows 128 (c % 4) .., 512 columns from `col(c)`)
    uint32_t round = 0;
    // reps > 1 (grouped): the n rounds rn 0 .. reps - 1 of row block rm in one BD set (x repeats; weights and y
    // step one round per repeat). Core columns 0-3 take the rows of row block rm_lo, columns 4-7 those of rm_hi.
    auto emit = [&](uint32_t rm_lo, uint32_t rm_hi, auto pair, uint32_t pair_step, auto col, uint32_t reps = 1) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t rm = c < 4 ? rm_lo : rm_hi;
            if (w16) {
                // the 128-row group of the column's pairs (GLU: acc16_pack_w16_glu put up pair p and gate pair p + 8
                // of a slab into group 8 (p / 16) + p % 16)
                const uint32_t p = pair(c), group = glu ? 8 * (p / 16) + p % 16 : p / 2;
                const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;
                const uint32_t w_word = (uint32_t)(w_offset / 4) + group * slices * slice_words;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {reps, slices, 16, slice_words / 16}, {8 * slices * slice_words, slice_words, slice_words / 16, 1},
                    -1, 0, false, aggressive_cache);
            } else {
                // per k slice the 4 blocks in order (first pair: blocks 0, 1; second pair: blocks 2, 3)
                const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, pair_step * pair_all_k, pair_words / 4, 1},
                    -1, 0, false, aggressive_cache);
            }
            if (share) {
                // memtile c: rows 256 (c % 2) .., the columns of core columns 2 a, 2 a + 1 (a = c / 2)
                const uint32_t a = c / 2, ycol = col(2 * a) + 256 * (a % 2);
                if (act == 5) {
                    // region of rows 256 (2 rm + c % 2) .., channel slice ycol / 512, half a % 2: per row the 4
                    // cores' 128 B to their 32 KB channel blocks
                    const uint32_t region = (2 * rm + c % 2) * (Dout / 512) + ycol / 512;
                    const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES_S / 4) + (a % 2) * (HID_REGION_BYTES_S / 8);
                    seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                        {0, 0, 0, y_word}, {1, 256, 4, 32}, {0, 32, 8192, 1}, -1, 0, true);
                } else {
                    const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 256 * (c % 2)) * y_pitch + ycol;
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                        {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, y_pitch, 1}, -1, 0, true);
                }
            } else if (act == 5) {
                // the region of rows 128 (4 rm + c % 4) .., channel slice col(c) / 512: per row the 4 cores'
                // 256 B to their 32 KB quarters
                const uint32_t region = (4 * rm + c % 4) * (Dout / 512) + col(c) / 512;
                const uint32_t y_word = (uint32_t)(y_offset / 2) + region * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {reps, 128, 4, 64}, {ROUND_N / 512 * (HID_REGION_BYTES / 4), 64, 8192, 1}, -1, 0, true);
            } else {
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {reps, 1, 128, 512}, {ROUND_N, 0, y_pitch, 1}, -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 8; i++) {
            // core row i / 2 (shim 2 (i / 2) + i % 2: its columns 0-3 or 4-7): 16 row groups of 8 x [k slice][group][32 tiles]
            const uint32_t rm = i % 2 ? rm_hi : rm_lo;
            const npu_tiles it = IT[2 * (i / 2) + i % 2];
            // (share: the groups 2 j + i % 2 of the row pair i / 2's 32)
            if (share && x_hid) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (2 * rm + i / 2) * slices * (HID_REGION_BYTES_S / 4) + (i % 2) * 256;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, it, x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 16, 8, 4 * TILE_BYTES / 4}, {HID_REGION_BYTES_S / 4, 512, 8192, 1});
            } else if (share) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2) + i % 2) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, it, x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, 2 * x_row8_words, 1});
            } else if (x_hid) {
                // per k slice the region of the core row's 128 rows: per group the 4 quarters' 8 tiles
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (4 * rm + i / 2) * slices * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, it, x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {slices, 16, 4, 8 * TILE_BYTES / 4}, {HID_REGION_BYTES / 4, 512, 8192, 1});
            } else {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 16 * (i / 2)) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, it, x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {reps, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    const bool grouped = group_rounds && !x_hid && rounds_n > 1;
    // Dout % 1024 == 512: the first 512 columns in tall rounds of two row blocks (core columns c and c + 4 take the
    // same 128 weight rows); an odd last row block runs on both halves (the same values written twice)
    if (half)
        for (uint32_t rm = 0; rm < rounds_m; rm += 2)
            emit(rm, std::min(rm + 1, rounds_m - 1), [](uint32_t c) { return 2 * (c % 4); }, 1,
                 [](uint32_t) { return 0u; });
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (grouped) {
            if (glu)
                emit(rm, rm, [](uint32_t c) { return c; }, 8, [](uint32_t c) { return 512 * (c / 4); }, rounds_n);
            else
                emit(rm, rm, [&](uint32_t c) { return pair0 + 2 * c; }, 1, [&](uint32_t c) { return col0 + 512 * (c / 4); }, rounds_n);
            continue;
        }
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu)
                emit(rm, rm, [&](uint32_t c) { return 16 * rn + c; }, 8, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            else
                emit(rm, rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
        }
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

// ---- act 6, SHARE build: projection + causal conv1d (4 taps) + silu (+ per-128-channel l2 norm) ----
//   y[l, n] = silu(sum_j tap[j][n] p[l - 3 + j, n]), p = x . w (rows -3 .. -1: the history of the payload); for
//   n < 1024 l2_rounds every 128 channels then times 1 / sqrt(sum of squares + 1e-6)
//   arg 3: per round n and core column c (channels 1024 rn + 128 c ..) a cell of CONV_TAP_CELL bytes: 4 rows of
//   CONV_TAP_ROW, row r for core row r (channels + 64 (r % 2) .., 64): taps [t 8][tap 4][n 8] bf16 times 0.5 (512 B),
//   then rows 0 / 1 only: the history rows -3 .. -1 [t 8][row 3][n 8] bf16 (384 B); conv_tap_offset
// rows: a multiple of 512; valid (1 .. 509): the rows of the last 512; output rows valid .. valid + 2 of the last
// round keep p raw (for the conv state: x rows there should repeat the last 3 valid rows). Din of 256, Dout of 1024.
static constexpr uint32_t CONV_TAP_ROW = 1184, CONV_TAP_CELL = 4 * CONV_TAP_ROW + 12;
inline size_t conv_tap_bytes(uint32_t Dout) { return (size_t)Dout / 128 * CONV_TAP_CELL; }
inline size_t conv_tap_offset(uint32_t rn, uint32_t c, uint32_t r) { return ((size_t)rn * 8 + c) * CONV_TAP_CELL + (size_t)r * CONV_TAP_ROW; }

inline void gen_dequant_mm_conv(npu_sequence* seq, const uint32_t rows, const uint32_t valid, const uint32_t Din,
                                const uint32_t Dout, const uint32_t l2_rounds, const size_t w_offset, const size_t y_offset,
                                const size_t tap_offset, const size_t x_offset = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(rows % ROUND_M == 0 && rows > 0 && valid >= 1 && valid <= ROUND_M - 3);
    assert(Din % K_SLICE == 0 && Dout % ROUND_N == 0 && l2_rounds <= Dout / ROUND_N);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0 && tap_offset % 4 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;
    const uint32_t pair_all_k = slices * pair_words;
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;
    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t row_words = CONV_TAP_ROW / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR + 4, 0);   // the call counter
            seq->rtp_write(get_tile(row, col), ACT_ADDR, 6);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 4, rounds_m);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 8, valid);
            seq->rtp_write(get_tile(row, col), ACT_ADDR + 12, l2_rounds);
        }

    // n outer, m inner: the conv runs down the rows of the same channels
    uint32_t round = 0;
    for (uint32_t rn = 0; rn < rounds_n; rn++)
        for (uint32_t rm = 0; rm < rounds_m; rm++) {
            const uint32_t bd_offset = (round % 2) * 8;
            const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
            const npu_bd_id t_bd = npu_bd_id(3 + bd_offset);
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t w_word = (uint32_t)(w_offset / 4) + (16 * rn + 2 * c) * pair_all_k;
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                    {0, 0, 0, w_word}, {slices, 2, 4, pair_words / 4}, {pair_words, pair_all_k, pair_words / 4, 1},
                    -1, 0, false, aggressive_cache);
                const uint32_t a = c / 2, ycol = ROUND_N * rn + 256 * a;
                const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 256 * (c % 2)) * Dout + ycol;
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_elem}, {1, 1, 256, 256}, {0, 0, Dout, 1}, -1, 0, true);
            }
            for (uint32_t i = 0; i < 4; i++) {
                const uint32_t x_word = (uint32_t)(x_offset / 4) + (64 * rm + 32 * (i / 2) + i % 2) * x_row8_words;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, 2 * x_row8_words, 1});
            }
            // the taps after the weights on the same channel, one slice of 4 blocks (block r = 4 shifted copies of
            // row r: no zero strides); at most one round's taps queued behind its weights
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
            for (uint32_t c = 0; c < 8; c++) {
                const uint32_t t_word = (uint32_t)((tap_offset + conv_tap_offset(rn, c, 0)) / 4);
                seq->npu_dma_memcpy_nd(4, 3, MM2S, IT[c], t_bd, it_channel_1,
                    {0, 0, 0, t_word}, {1, 4, 4, row_words}, {0, row_words, 1, 1}, -1, 0, true);
            }
            if (round > 0)
                for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            round++;
        }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
    seq->cmds2seq();
}

// ---- VISION build (dequant_mm.xclbin of MODEL_TYPE=VISION): bf16 weights + bias, packed once by the host ----
// Per 128 output columns p and 256 k slice s, two k halves kh of W16_HALF_BYTES: the 4 half regions of the
// cores' w (block b = columns 128 p + 32 b ..: [kt 16][n8 4] tiles of 8 weight rows x 8 k, one bfp16 block per
// row) followed by the 128 bf16 biases of the columns.
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }

// w bf16 [Dout][Din] (row major), bias bf16 [Dout] (nullptr: zero) -> dst of w16_bytes(Din, Dout)
template <typename T>
inline void acc16_pack_w16(uint8_t* dst, const T* w, const T* bias, uint32_t Din, uint32_t Dout) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
#pragma omp parallel for collapse(2) schedule(static)
    for (uint32_t p = 0; p < Dout / 128; p++)
        for (uint32_t s = 0; s < slices; s++)
            for (uint32_t kh = 0; kh < 2; kh++) {
                uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
                for (uint32_t b = 0; b < 4; b++)
                    for (uint32_t kt = 0; kt < 16; kt++)
                        for (uint32_t j = 0; j < 4; j++)
                            for (uint32_t r = 0; r < 8; r++) {
                                const size_t row = 128 * p + 32 * b + 8 * j + r;
                                const size_t k = K_SLICE * s + 128 * kh + 8 * kt;
                                float v[8];
                                for (int i = 0; i < 8; i++) v[i] = (float)w[row * Din + k + i];
                                pack_block(v, h + (((size_t)b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9);
                            }
                T* bh = (T*)(h + 4 * 16 * 4 * TILE_BYTES);
                for (uint32_t n = 0; n < 128; n++) bh[n] = bias ? bias[128 * p + n] : T(0.0f);
            }
}

// GLU weights (slabs [up 512 | gate 512], act 3 / 5 of the TEXT_W16 build): packed as acc16_pack_w16 with the rows
// reordered so that 128-row group 8 s + c holds up rows 1024 s + 64 c .. and gate rows 1024 s + 512 + 64 c ..
// (the 64 channels of core column c, as the Q4_K pairs c and c + 8 of the text build)
template <typename T>
inline void acc16_pack_w16_glu(uint8_t* dst, const T* w, uint32_t Din, uint32_t Dout) {
    assert(Dout % 1024 == 0);
    std::vector<T> p((size_t)Dout * Din);
#pragma omp parallel for
    for (uint32_t r = 0; r < Dout; r++) {
        const uint32_t g = r / 128, s = g / 8, c = g % 8, i = r % 128;
        const uint32_t src = 1024 * s + (i < 64 ? 0 : 512) + 64 * c + i % 64;
        memcpy(&p[(size_t)r * Din], &w[(size_t)src * Din], Din * sizeof(T));
    }
    acc16_pack_w16(dst, p.data(), (const T*)nullptr, Din, Dout);
}

// weight (row, k) as the cores see it (for references)
inline float w16_value(const uint8_t* packed, uint32_t Din, uint32_t row, uint32_t k) {
    const uint32_t p = row / 128, b = row % 128 / 32, j = row % 32 / 8, r = row % 8;
    const uint32_t s = k / K_SLICE, kh = k % K_SLICE / 128, kt = k % 128 / 8;
    const uint8_t* h = packed + (((size_t)p * (Din / K_SLICE) + s) * 2 + kh) * W16_HALF_BYTES;
    return unpack_value(h + ((b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9, k % 8);
}

// rows a multiple of 512, Din of 256, Dout of 1024 or of 512 and >= 1536; act 0 none, 2 tanh GELU, 4 x sigmoid(1.702 x)
//   y[:, n] = act(x . w[n] + bias[n]); x bf16 [rows][Din] row major (the cores convert it to bfp16), y bf16
//   [rows][y_pitch]; w_offset = byte offset of the acc16_pack_w16 weights; rounds as in gen_dequant_mm_acc16
//   (Dout % 1024 == 512: a leading half round)
inline void gen_mm_acc16_w16(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                             const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                             uint32_t y_pitch = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool half = Dout % ROUND_N == 512;
    assert(rows % ROUND_M == 0 && Din % K_SLICE == 0 && (act == 0 || act == 2 || act == 4));
    assert(Dout % ROUND_N == 0 || (half && Dout >= 3 * 512));
    if (y_pitch == 0) y_pitch = Dout;
    assert(y_pitch >= Dout && y_pitch % 2 == 0);
    assert(w_offset % 4 == 0 && x_offset % 4 == 0 && y_offset % 2 == 0);
    const uint32_t slices = Din / K_SLICE;
    const uint32_t slice_words = 2 * W16_HALF_BYTES / 4;   // 9344 = 16 x 584
    const uint32_t x_row_words = Din / 2;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, slices);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, act);
        }

    uint32_t round = 0;
    auto emit = [&](uint32_t rm, auto group, auto col) {
        const uint32_t bd_offset = (round % 2) * 8;
        const npu_bd_id y_bd = npu_bd_id(0 + bd_offset), x_bd = npu_bd_id(1 + bd_offset), w_bd = npu_bd_id(2 + bd_offset);
        for (uint32_t c = 0; c < 8; c++) {
            const uint32_t w_word = (uint32_t)(w_offset / 4) + group(c) * slices * slice_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {1, slices, 16, slice_words / 16}, {0, slice_words, slice_words / 16, 1},
                -1, 0, false, aggressive_cache);
            const uint32_t y_elem = (uint32_t)y_offset + (ROUND_M * rm + 128 * (c % 4)) * y_pitch + col(c);
            seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                {0, 0, 0, y_elem}, {1, 1, 128, 512}, {0, 0, y_pitch, 1}, -1, 0, true);
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: per k slice its 128 rows x 256 k
            const uint32_t x_word = (uint32_t)(x_offset / 4) + (ROUND_M * rm + 128 * i) * x_row_words;
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                {0, 0, 0, x_word}, {1, slices, 128, K_SLICE / 2}, {0, K_SLICE / 2, x_row_words, 1});
        }
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, group0 = half ? 4 : 0;
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half) emit(rm, [](uint32_t c) { return c % 4; }, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++)
            emit(rm, [&](uint32_t c) { return group0 + 8 * rn + c; }, [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace acc16
#endif
