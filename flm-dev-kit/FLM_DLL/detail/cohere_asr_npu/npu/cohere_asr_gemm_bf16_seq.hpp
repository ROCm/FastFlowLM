// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_gemm_bf16_seq.hpp
/// \brief Run-time sequence of the bf16-in GEMM (FLM_Xclbin/cohere_asr/gemm_bf16, gemm_bf16.xclbin): Y = act(X W^T + b),
///        X and Y bf16.
///
/// Copy of FLM_Xclbin/cohere_asr/gemm_bf16/host/seq_gen.hpp (engines do not share headers with inline functions); keep the
/// two in sync with the kernel. It is cohere_asr_gemm_seq.hpp (bfp16_gemm) with three changes:
///   x  bf16, row-major, row pitch ldx elements (was: packed bfp16 blocks). The cores convert it to bfp16; with exact_a
///      they also multiply its rest (x - bfp16(x), in bfp16), so a product keeps x's bf16 precision at no extra traffic.
///   n  the valid output columns (a multiple of 128): in the last N block, the columns of the array past n are idle.
///      Their cores only take their x strips; the host sends them no weights and takes no y from them, so y can be
///      dense (ldy = n) and the padding of N to 1024 costs neither weight reads nor y writes.
///   RTP [3] exact_a, [4] idle rounds (per core).
/// Weights (layout, panel / hybrid / stream modes, memtile path) are bfp16_gemm's, unchanged:
///   w  [NB][8 columns][KC][lo | hi][4 jp][16 k tiles][2][8 columns][9 B] + 64 bf16 bias  (9344 B per half)
/// x is read as R rounds of 256 rows: the buffer must hold 256 R rows from x_elems (rows past M: any values; a row of
/// y depends only on its own row of x). y gets 256 R rows of n columns from y_elems.
#ifndef __COHERE_ASR_GEMM_BF16_SEQ_HPP__
#define __COHERE_ASR_GEMM_BF16_SEQ_HPP__
#pragma once
#include <algorithm>
#include <cassert>
#include "npu_utils/npu_utils.hpp"

namespace gemm_bf16 {

// core RTP (iron/gemm_tile.py RTP_ADDR): [0] KC, [1] rounds of 256 rows (all N blocks), [2] act, [3] exact_a, [4] idle rounds
static constexpr uint32_t CT_RTP_ADDR = 64000;

static constexpr uint32_t W_HALF_WORDS = 2336;    // 64 columns x 128 k + 64 bf16 bias
static constexpr uint32_t W_CHUNK_WORDS = 2 * W_HALF_WORDS;
static constexpr uint32_t ROUND_ROWS = 256, BLOCK_COLS = 1024, COLUMNS = 8, CORE_ROWS = 4, COL_WIDTH = 128;
static constexpr uint32_t MAX_ROUNDS = 31;        // panel locks count 2 credits per round, 7-bit lock values
static constexpr uint32_t KC_DOUBLE = 12, KC_SINGLE = 24;   // panel fits twice / once in the memtile

// memtile (row 1); keep in sync with iron/gemm_tile.py and check_memtile_bds.py
static constexpr uint32_t MT_BD_BASE = 0xA0000, MT_BD_STRIDE = 0x20, MT_LOCK_BASE = 0xC0000, MT_LOCK_STRIDE = 0x10;
static constexpr uint32_t MT_OWN_WORDS = 0x80000 / 4, MT_OWN_LOCK = 64;
static constexpr uint32_t MT_PANEL_ADDR[2] = {65536, 294912};
static constexpr uint32_t MT_S2MM0_BD[2] = {20, 21}, MT_LO_BD[2] = {22, 23}, MT_HI_BD[2] = {44, 45};
static constexpr uint32_t MT_PANEL_PROD[2] = {8, 9}, MT_PANEL_CONS[2] = {10, 11};
static constexpr uint32_t MT_S2MM0_QUEUE = 0xA0604, MT_MM2S0_QUEUE = 0xA0634, MT_MM2S1_QUEUE = 0xA063C;
// stream mode: ring at panel 0's address; locks: free slots, lo half ready, hi half ready
static constexpr uint32_t MT_RING_FREE = 8, MT_RING_LO = 10, MT_RING_HI = 11;
// hybrid mode: per panel "chunk lo ready" / "chunk hi ready" locks; rounds 2..R send the panel with these BDs
static constexpr uint32_t MT_CHUNK_LO[2] = {8, 9}, MT_CHUNK_HI[2] = {10, 11};
static constexpr uint32_t MT_LO_PANEL_BD[2] = {18, 19}, MT_HI_PANEL_BD[2] = {46, 47};
static constexpr uint32_t MAX_QUEUE_REPEAT = 256;   // start queue repeat field: 8 bits

inline uint32_t mt_lock_word(uint32_t acq_id, int acq_ge, uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16) | (1u << 15) |
           ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_release_word(uint32_t rel_id, int rel_val) {
    return (1u << 31) | ((uint32_t)(rel_val & 0x7F) << 24) | ((MT_OWN_LOCK + rel_id) << 16);
}
inline uint32_t mt_acquire_word(uint32_t acq_id, int acq_ge) {
    return (1u << 31) | (1u << 15) | ((uint32_t)(-acq_ge & 0x7F) << 8) | (MT_OWN_LOCK + acq_id);
}
inline uint32_t mt_dim(uint32_t wrap, uint32_t stride) { return (wrap << 17) | (stride - 1); }
inline uint32_t mt_iter(uint32_t wrap, uint32_t stride) { return ((wrap - 1) << 17) | (stride - 1); }

/// One call's shape. x_elems / y_elems / w_words: offsets into the three buffers.
struct call_t {
    uint32_t rounds;      //!< R: 256-row rounds, <= MAX_ROUNDS
    uint32_t kc;          //!< K / 128
    uint32_t nb;          //!< N blocks of 1024 columns
    uint32_t n;           //!< valid output columns: a multiple of 128, 1024 (nb - 1) < n <= 1024 nb
    uint32_t ldx;         //!< row pitch of x in elements (even, >= 128 kc unless x_overlap)
    uint32_t ldy;         //!< row pitch of y in elements (even, >= n; >= 128 with y_group)
    uint32_t act = 0;     //!< 0 none, 1 GELU (tanh form)
    bool exact_a = false; //!< also multiply x's rest: x keeps its bf16 precision (twice the MACs, same traffic)
    size_t x_elems = 0;   //!< x[0][0] of this call
    size_t w_words = 0;   //!< first N block of w
    size_t y_elems = 0;   //!< y[0][0] of this call
    cache_flag_t x_cache = normal_cache;   //!< x is read once per N block
    bool stream = false;  //!< stream mode even if the panel fits (KC > KC_SINGLE always streams)
    bool hybrid = true;   //!< KC <= KC_DOUBLE: round 1 sends each chunk as it lands (false: after the whole panel)
    /// elements between the y of two consecutive 128-column groups; 0: 128 (y rows of n columns). Else group g
    /// (columns 128 g ..) is its own [256 R][ldy] block at y_elems + g y_group: heads written apart, [head][rows][128]
    size_t y_group = 0;
    /// x rows may overlap (ldx < 128 kc): a convolution's im2col read straight from its contiguous input rows
    bool x_overlap = false;
};

inline bool streams(const call_t& c) { return c.stream || c.kc > KC_SINGLE; }
inline bool hybrids(const call_t& c) { return c.hybrid && !streams(c) && c.kc <= KC_DOUBLE; }
/// array column `col` computes valid columns in the last N block
inline bool col_active(const call_t& c, uint32_t col) { return BLOCK_COLS * (c.nb - 1) + COL_WIDTH * col < c.n; }

inline size_t w_bytes(uint32_t n_pad, uint32_t K) { return (size_t)n_pad / 128 * (K / 128) * W_CHUNK_WORDS * 4; }
/// most rounds one call can take: MAX_ROUNDS, and KC R <= MAX_QUEUE_REPEAT when the weights stream
inline uint32_t max_rounds(const call_t& c) { return streams(c) ? std::min(MAX_ROUNDS, MAX_QUEUE_REPEAT / c.kc) : MAX_ROUNDS; }

/// Arguments: 0 = y (bf16), 1 = x (bf16), 2 = w (bfp16 + bias).
inline void gen_gemm(npu_sequence* seq, const call_t& c) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(c.rounds >= 1 && c.rounds <= MAX_ROUNDS);
    const bool stream = streams(c);
    assert(c.kc >= 1 && c.nb >= 1);
    assert(!stream || (c.kc % 4 == 0 && c.kc * c.rounds <= MAX_QUEUE_REPEAT));
    assert(c.n % COL_WIDTH == 0 && c.n > BLOCK_COLS * (c.nb - 1) && c.n <= BLOCK_COLS * c.nb);
    assert(c.ldx % 2 == 0 && (c.x_overlap || c.ldx >= 128 * c.kc) && (uint64_t)128 * c.ldx <= (1u << 20));   // x round stride, in words
    assert(c.x_elems % 2 == 0 && c.y_elems % 2 == 0 && c.y_group % 2 == 0);
    assert(c.ldy % 2 == 0 && c.ldy >= (c.y_group ? COL_WIDTH : c.n));
    assert((uint64_t)128 * c.ldy <= (1u << 20));   // y round stride, in words
    const uint32_t R = c.rounds, KC = c.kc, last = c.nb - 1;
    const bool two_panels = !stream && KC <= KC_DOUBLE, hybrid = hybrids(c);
    const uint32_t panel_words = KC * W_CHUNK_WORDS;
    // ring slots divide the chunks of one N block, so a slot sequence restarted per task lands on
    // the same addresses as one carried over
    const uint32_t slots = (KC * R) % 8 == 0 ? 8 : 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < COLUMNS; col++) {
            const npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, CT_RTP_ADDR, KC);
            seq->rtp_write(t, CT_RTP_ADDR + 4, R * c.nb);
            seq->rtp_write(t, CT_RTP_ADDR + 8, c.act);
            seq->rtp_write(t, CT_RTP_ADDR + 12, c.exact_a ? 1 : 0);
            seq->rtp_write(t, CT_RTP_ADDR + 16, col_active(c, col) ? 0 : R);
        }

    // memtile weight path: bfp16_gemm's (see its seq_gen.hpp); an idle column of the last block gets no task
    auto bd_word = [](uint32_t bd, uint32_t w) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4 * w; };
    for (uint32_t col = 0; col < COLUMNS; col++) {
        const npu_tiles mt = get_tile(1, col);
        if (stream) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_FREE, slots);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_LO, 0);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_RING_HI, 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[0] / 4, it = mt_iter(slots, W_CHUNK_WORDS);
            const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_FREE, 1, MT_RING_LO, 1)};
            const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_RING_LO, 1, MT_RING_HI, 1)};
            const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_lock_word(MT_RING_HI, 1, MT_RING_FREE, 1)};
            for (uint32_t w = 0; w < 8; w++) {
                seq->rtp_write(mt, bd_word(MT_S2MM0_BD[0], w), fill[w]);
                seq->rtp_write(mt, bd_word(MT_LO_BD[0], w), lo[w]);
                seq->rtp_write(mt, bd_word(MT_HI_BD[0], w), hi[w]);
            }
            continue;
        }
        if (hybrid) {
            for (uint32_t b = 0; b < 2; b++) {
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_LO[b], 0);
                seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_CHUNK_HI[b], 0);
                const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4, it = mt_iter(KC, W_CHUNK_WORDS);
                const uint32_t fill[8] = {W_CHUNK_WORDS, base, 0, 0, 0, 0, it, mt_release_word(MT_CHUNK_LO[b], 1)};
                const uint32_t lo[8] = {W_HALF_WORDS, base, 0, 0, 0, 0, it, mt_lock_word(MT_CHUNK_LO[b], 1, MT_CHUNK_HI[b], 1)};
                const uint32_t hi[8] = {W_HALF_WORDS, base + W_HALF_WORDS, 0, 0, 0, 0, it, mt_acquire_word(MT_CHUNK_HI[b], 1)};
                for (uint32_t w = 0; w < 8; w++) {
                    seq->rtp_write(mt, bd_word(MT_S2MM0_BD[b], w), fill[w]);
                    seq->rtp_write(mt, bd_word(MT_LO_BD[b], w), lo[w]);
                    seq->rtp_write(mt, bd_word(MT_HI_BD[b], w), hi[w]);
                }
                for (uint32_t h = 0; h < 2 && R > 1; h++) {
                    const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                              mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0, 1u << 31};
                    const uint32_t bd = h ? MT_HI_PANEL_BD[b] : MT_LO_PANEL_BD[b];
                    for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(bd, w), send[w]);
                }
            }
            continue;
        }
        for (uint32_t b = 0; b < (two_panels ? 2u : 1u); b++) {
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_PROD[b], 2 * R);
            seq->rtp_write(mt, MT_LOCK_BASE + MT_LOCK_STRIDE * MT_PANEL_CONS[b], 0);
            const uint32_t base = MT_OWN_WORDS + MT_PANEL_ADDR[b] / 4;
            const uint32_t fill[8] = {panel_words, base, 0, 0, 0, 0, 0,
                                      mt_lock_word(MT_PANEL_PROD[b], 2 * (int)R, MT_PANEL_CONS[b], 2 * (int)R)};
            for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(MT_S2MM0_BD[b], w), fill[w]);
            for (uint32_t h = 0; h < 2; h++) {
                // [kc][lo | hi] -> one half of every chunk: 584 x 4 contiguous words, then the next chunk
                const uint32_t send[8] = {KC * W_HALF_WORDS, base + h * W_HALF_WORDS,
                                          mt_dim(584, 1), mt_dim(4, 584), mt_dim(KC, W_CHUNK_WORDS), 0, 0,
                                          mt_lock_word(MT_PANEL_CONS[b], 1, MT_PANEL_PROD[b], 1)};
                const uint32_t bd = h ? MT_HI_BD[b] : MT_LO_BD[b];
                for (uint32_t w = 0; w < 8; w++) seq->rtp_write(mt, bd_word(bd, w), send[w]);
            }
        }
    }

    for (uint32_t j = 0; j < c.nb; j++) {
        const uint32_t b = two_panels ? (j & 1) : 0;
        const uint32_t o = (j & 1) * 4;
        const uint32_t fills = stream ? KC * R : hybrid ? KC : 1, sends = stream ? KC * R : hybrid ? KC : R;
        auto active = [&](uint32_t col) { return j < last || col_active(c, col); };
        for (uint32_t col = 0; col < COLUMNS; col++) {
            if (!active(col)) continue;
            const npu_tiles mt = get_tile(1, col);
            seq->rtp_write(mt, MT_S2MM0_QUEUE, ((fills - 1) << 16) | MT_S2MM0_BD[b]);
            seq->rtp_write(mt, MT_MM2S0_QUEUE, ((sends - 1) << 16) | MT_LO_BD[b]);
            seq->rtp_write(mt, MT_MM2S1_QUEUE, ((sends - 1) << 16) | MT_HI_BD[b]);
            if (hybrid && R > 1) {
                seq->rtp_write(mt, MT_MM2S0_QUEUE, ((R - 2) << 16) | MT_LO_PANEL_BD[b]);
                seq->rtp_write(mt, MT_MM2S1_QUEUE, ((R - 2) << 16) | MT_HI_PANEL_BD[b]);
            }
        }
        for (uint32_t col = 0; col < COLUMNS; col++) {
            if (!active(col)) continue;
            // weights: the column's whole panel of this N block (stream mode: once per round)
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[col], npu_bd_id(0 + o), it_channel_0,
                {0, 0, 0, (uint32_t)(c.w_words + ((size_t)j * COLUMNS + col) * panel_words)},
                {stream ? R : 1, 1, 1, panel_words}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            // y: R rounds of 256 rows x the column's 128 columns
            seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], npu_bd_id(2 + o), it_channel_0,
                {0, 0, 0, (uint32_t)((c.y_elems + ((size_t)j * COLUMNS + col) * (c.y_group ? c.y_group : COL_WIDTH)) / 2)},
                {R, 1, ROUND_ROWS, 64}, {128 * c.ldy, 0, c.ldy / 2, 1}, -1, 0, true);
        }
        for (uint32_t r = 0; r < CORE_ROWS; r++) {
            // x of core row r: per round, per kc, its 64 rows (4 strips of 16) x 128 k, 256 B per row
            seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[r], npu_bd_id(1 + o), it_channel_1,
                {0, 0, 0, (uint32_t)((c.x_elems + (size_t)64 * r * c.ldx) / 2)},
                {R, KC, 64, 64}, {128 * c.ldx, 64, c.ldx / 2, 1}, -1, 0, false, c.x_cache);
        }
        if (j > 0)   // y of block j - 1 (every column has one: only the last block has idle columns)
            for (uint32_t col = 0; col < COLUMNS; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    }
    for (uint32_t col = 0; col < COLUMNS; col++)
        if (col_active(c, col)) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace gemm_bf16

#endif
