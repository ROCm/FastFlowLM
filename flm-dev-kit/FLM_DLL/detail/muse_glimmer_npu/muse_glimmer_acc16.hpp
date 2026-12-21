// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_acc16.hpp
/// \brief The prefill matmuls on mm_acc16.xclbin (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE TEXT):
///        Q4_K weights read in place from the decode buffers (the `pairs` order, no second copy), the x operand in
///        bfp16 packed by the host, bf16 partial sums between 256-k slices (the accumulators stay fp32).
///          arg 0: y  bf16 [rows][Dout] (act 5: the GLU's hidden channels as the next matmul's x, hid_bytes)
///          arg 1: x  bfp16 [rows / 8][Din / 8] tiles of 72 B (8 rows x 8 k: per row one exponent byte + 8 int8),
///                    see norm_pack_row, or an act 5 output (x_hid)
///          arg 2: w  a layer's projection buffer
///        A round is 512 rows x 1024 output columns: core (row r, column c) computes rows 128 r .. of the round x
///        columns 128 c .., memtile j returns rows 128 (j % 4) .. x columns 512 (j / 4) ..
/// \note The packing and gen_mm follow qwen3_5vl_acc16.hpp (the unit's host/seq_gen.hpp), copied here under this
///       engine's namespace (engines share no inline code, see -Wl,-Bsymbolic-functions). What differs:
///         - the GLU reads the decode layout's [up 256 | gate 256] pieces (UP_GATE_SLAB) instead of 512-row slabs:
///           core column c of round n takes the up pair 16 n + 8 (c / 4) + c % 4 and the gate pair 4 further, the
///           same hidden channels 512 n + 64 c as the 512-row slabs give, so the act 5 output is unchanged;
///         - a run may take a range of the k slices (k0, k_slices) of a wider matrix: down (19968 = 78 slices) runs
///           as two halves of 39, the most a BD's iteration count takes, into two y buffers the host adds.
///       muse_glimmer_prefill.cpp runs a layer as kvqg -> (attention on the overlay) -> o -> GLU -> down, the
///       norms, the attention gate and the residuals on the host, fused with the packs.
#pragma once
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <immintrin.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "muse_glimmer_model_def.hpp"

namespace muse_acc16 {

// RTP addresses (build/xclbins/rtp_addresses.txt of the unit; the same on every core row)
static constexpr uint32_t K_DIV_K_ADDR = 5376;   // k slices of the run
static constexpr uint32_t ACT_ADDR     = 5440;   // 0 none, 5 GLU -> bfp16 x (the others are not used here)

static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;
static constexpr uint32_t QW_BLOCK_WORDS = 4736 / 4;
static constexpr uint32_t MAX_ITER = 63;          // a shim BD's iteration count (npu_dma_memcpy_nd: < 64)

inline size_t x_bytes(size_t rows, uint32_t Din) { return rows * Din / 8 * 9; }

// GLU into bfp16 x (act 5): regions of 128 KB, one per 128 rows and 256-channel k slice: [core q 4][row 128][256 B],
// the 128 x 64 channels of q the 8 tiles (8 rows x 8 k, 72 B) of each 8 rows at the start of their 2 KB.
static constexpr uint32_t HID_REGION_BYTES = 128 * 1024;
inline size_t hid_bytes(size_t rows, uint32_t channels) { return rows / 128 * (channels / K_SLICE) * HID_REGION_BYTES; }

/// 16 fp32 bit patterns with zero low halves (bf16 << 16) -> two bfp16 blocks (9 B each) at d0 and d1. Per 8 values
/// the largest biased exponent e, mantissas round(v x 2^(133 - e)) saturated to int8 (round to nearest even); a block
/// with e < 6 is zero. Bit-exact with the unit's acc16::pack_block (qwen3_5vl_acc16::pack16u).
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
    alignas(16) uint8_t m[16];
    _mm_store_si128((__m128i*)m, _mm512_maskz_cvtsepi32_epi8(live, q));
    alignas(64) uint32_t ev[16];
    _mm512_store_si512(ev, _mm512_maskz_mov_epi32(live, e));
    d0[0] = (uint8_t)ev[0];
    memcpy(d0 + 1, m, 8);
    d1[0] = (uint8_t)ev[8];
    memcpy(d1 + 1, m + 8, 8);
}

/// \brief where row l's first 9 bytes are in an x operand of Din columns; its next 16 values go 2 tiles further
inline uint8_t* row_dst(uint8_t* x, size_t l, uint32_t Din) {
    return x + (l / 8) * x_bytes(8, Din) + (l % 8) * 9;
}

/// can the unit compute rows x Din -> Dout (Dout = the weight rows) with act 0 or 5
inline bool supports(uint32_t rows, uint32_t Din, uint32_t Dout, int act) {
    if (rows % ROUND_M || Din % K_SLICE || !(act == 0 || act == 5)) return false;
    if (Dout % ROUND_N && !(Dout % ROUND_N == 512 && act == 0 && Dout >= 3 * 512)) return false;
    return true;
}

/// \brief one run: rows (a multiple of 512) x the k slices [k0, k0 + k_slices) of Din (k_slices 0: all) -> Dout
/// \param y_base, y_pitch act 0: y element offset and row pitch (elements); act 5: y_base is the element offset (bf16
///        units) of the hid_bytes(rows, Dout / 2) output
/// \param w_offset bytes into the weight buffer of the matrix (all of its k slices)
/// \param glu_piece act 5: rows per [up | gate] piece of the weights (256 or 512)
/// \param x_hid x is an act 5 output of Din channels (k slices of hid_bytes regions)
/// Every round has the same DMAs as a plain one (only addresses and strides change):
///   act 5: core column c of round n gets the up pair and the gate pair of hidden channels 512 n + 64 c
///   Dout % 1024 == 512: per 512 rows a first round computes columns 0-511 (core columns 0-3, memtiles 0-3);
///   core columns 4-7 repeat that work and memtiles 4-7 write it to columns 1024-1535, which the same shim
///   channel overwrites in the next round. The full rounds then cover columns 512 ..
inline void gen_mm(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout, const size_t y_base,
                   uint32_t y_pitch, const size_t w_offset, const int act, const uint32_t glu_piece = 0,
                   const bool x_hid = false, const uint32_t k0 = 0, uint32_t k_slices = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const uint32_t slices_all = Din / K_SLICE;
    if (k_slices == 0) k_slices = slices_all - k0;
    if (y_pitch == 0) y_pitch = Dout;
    const bool glu = act == 5, half = Dout % ROUND_N == 512;
    assert(supports(rows, Din, Dout, act));
    assert(!glu || glu_piece == 256 || glu_piece == 512);
    assert(k0 + k_slices <= slices_all && k_slices >= 1 && k_slices <= MAX_ITER);
    assert(w_offset % 4 == 0 && y_base % 2 == 0 && y_pitch >= Dout && y_pitch % 2 == 0);
    const uint32_t pair_words = 2 * QW_BLOCK_WORDS;     // two vertically interleaved blocks of one k slice
    const uint32_t pair_all_k = slices_all * pair_words;  // one pair of row blocks (64 weight rows), all k slices
    const uint32_t x_row8_words = Din / 8 * TILE_BYTES / 4;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, k_slices);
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
            const uint32_t w_word = (uint32_t)(w_offset / 4) + pair(c) * pair_all_k + k0 * pair_words;
            seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], w_bd, it_channel_1,
                {0, 0, 0, w_word}, {k_slices, 2, 4, pair_words / 4}, {pair_words, pair_step * pair_all_k, pair_words / 4, 1},
                -1, 0, false, aggressive_cache);
            if (glu) {
                // the region of rows 128 (4 rm + c % 4) .., channel slice col(c) / 512: per row the 4 cores'
                // 256 B to their 32 KB quarters
                const uint32_t region = (4 * rm + c % 4) * (Dout / 512) + col(c) / 512;
                const uint32_t y_word = (uint32_t)(y_base / 2) + region * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, y_word}, {1, 128, 4, 64}, {0, 64, 8192, 1}, -1, 0, true);
            } else {
                const uint32_t row = ROUND_M * rm + 128 * (c % 4), cc = col(c);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_base + (size_t)row * y_pitch + cc)}, {1, 1, 128, 512}, {0, 0, y_pitch, 1},
                    -1, 0, true);
            }
        }
        for (uint32_t i = 0; i < 4; i++) {
            // core row i: 16 row groups of 8 x [k slice][group][32 tiles]
            if (x_hid) {
                // per k slice the region of the core row's 128 rows: per group the 4 quarters' 8 tiles
                const uint32_t x_word = (4 * rm + i) * slices_all * (HID_REGION_BYTES / 4) + k0 * (HID_REGION_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {k_slices, 16, 4, 8 * TILE_BYTES / 4}, {HID_REGION_BYTES / 4, 512, 8192, 1});
            } else {
                const uint32_t x_word = (64 * rm + 16 * i) * x_row8_words + k0 * (32 * TILE_BYTES / 4);
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2 * i], x_bd, it_channel_0,
                    {0, 0, 0, x_word}, {1, k_slices, 16, 32 * TILE_BYTES / 4}, {0, 32 * TILE_BYTES / 4, x_row8_words, 1});
            }
        }
        // the previous round's output is complete before its BD ids come round again
        if (round > 0)
            for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
        round++;
    };

    const uint32_t rounds_m = rows / ROUND_M, rounds_n = Dout / ROUND_N;
    const uint32_t col0 = half ? 512 : 0, pair0 = half ? 8 : 0;
    const uint32_t P = glu_piece / 64;   // pairs per piece: up pairs P g .. of piece pair 2 P g ..
    for (uint32_t rm = 0; rm < rounds_m; rm++) {
        if (half)
            emit(rm, [](uint32_t c) { return 2 * (c % 4); }, 1, [](uint32_t c) { return c < 4 ? 0u : 1024u; });
        for (uint32_t rn = 0; rn < rounds_n; rn++) {
            if (glu) {
                // hidden channels 512 rn + 64 c = up pair h / 64 of piece h / glu_piece
                emit(rm, [&](uint32_t c) {
                         const uint32_t h = 8 * rn + c;   // in pairs (64 channels)
                         return 2 * P * (h / P) + h % P;
                     },
                     P, [&](uint32_t c) { return ROUND_N * rn + 512 * (c / 4); });
            } else {
                emit(rm, [&](uint32_t c) { return pair0 + 16 * rn + 2 * c; }, 1,
                     [&](uint32_t c) { return col0 + ROUND_N * rn + 512 * (c / 4); });
            }
        }
    }
    for (uint32_t c = 0; c < 8; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace muse_acc16

/// \brief The four prefill matmuls of a layer on mm_acc16.xclbin (its own hw context), with their x / y / hidden
///        buffers. One set of runs per padded chunk length (rows, a multiple of 512); the layers share them (the
///        weight buffer is a call argument, every layer has the same offsets).
class muse_glimmer_acc16 {
public:
    muse_glimmer_acc16(npu_xclbin_manager* npu, const std::string& xclbin, const muse_glimmer_desc& desc);

    /// \brief rows a run of L rows computes
    static int rows(int L) { return (L + (int)muse_acc16::ROUND_M - 1) / (int)muse_acc16::ROUND_M * (int)muse_acc16::ROUND_M; }

    /// \brief the buffers and runs of a chunk of L tokens at position pos0. Token pos0 + l is row row_off() + l of
    ///        the runs, row_off() = pos0 % 512: a token always has the same row within its 512-row round, so a chunk
    ///        gives the bits of the one-shot prompt (the unit's results can depend on a row's place in the round).
    ///        Rows outside [row_off(), row_off() + L) of the x operands only have to be finite.
    void prepare(int L, int pos0);
    int row_off() const { return off; }

    /// \brief the x operands: D columns (k|v|q|gate, up|gate) and DQ columns (o)
    uint8_t* x_d() { return xd.data(); }
    uint8_t* x_q() { return xq.data(); }

    /// \brief the outputs of the chunk's L tokens: k|v|q|gate [L][kvqg_stride]; o and down [L][D] (down: the sum of
    ///        y_out(0) and y_out(1))
    const bf16* y_kvqg() const { return ykvqg.data() + (size_t)off * desc.kvqg_stride(); }
    const bf16* y_out(int i) const { return (i == 0 ? yd0.data() : yd1.data()) + (size_t)off * desc.D; }

    /// \brief x_d -> y_kvqg, x_q -> y_out(0), x_d -> GLU -> down -> y_out(0) + y_out(1): the x synced to the
    ///        device first, the y synced back after
    void run_kvqg(buffer<u8>& proj);
    void run_o(buffer<u8>& proj);
    void run_mlp(buffer<u8>& proj);

    /// \brief time in the runs and in the BO syncs, and the number of runs
    double run_us = 0.0, sync_us = 0.0;
    long calls = 0;
    void reset_timers() { run_us = sync_us = 0.0; calls = 0; }

private:
    const muse_glimmer_desc& desc;
    npu_app_manager* mgr;
    npu_app buf_owner;
    int L = 0, off = 0, R = 0, capacity = 0;   // this chunk: tokens, first row, rows; rows the buffers hold

    struct runs {
        npu_app kvqg, o, glu, down0, down1;
    };
    std::map<int, std::unique_ptr<runs>> by_rows;
    runs* cur = nullptr;

    buffer<u8> xd, xq, hid;
    buffer<bf16> ykvqg, yd0, yd1;

    void _run(const char* what, npu_app& app, buffer<bf16>* y, buffer<u8>* yh, buffer<u8>& x, buffer<u8>& w);
};
