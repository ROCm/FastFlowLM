// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_vision_acc16.hpp
/// \brief host side of vision_mm_acc16.xclbin (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE VISION): the
///        vision tower's linears with bf16 weights packed once into bfp16, bf16 partial sums between 256-k slices
///        (the accumulators stay fp32), the x operand in bf16 (the cores convert it, round to nearest even).
///          arg 0: y  bf16 [rows][y_pitch] = act(x . w[n] + bias[n])
///          arg 1: x  bf16 [rows][Din] row major
///          arg 2: w  pack_w16's layout
/// \note Copied from qwen3_5vl_acc16.hpp (pack_w16, supports_w16, gen_mm_w16; the unit's host/seq_gen.hpp, keep in
///       sync) under this engine's namespace (engines share no inline code, see -Wl,-Bsymbolic-functions).
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "muse_glimmer_acc16.hpp"

namespace muse_vision_acc16 {

static constexpr uint32_t K_DIV_K_ADDR = muse_acc16::K_DIV_K_ADDR;   // Din / 256
static constexpr uint32_t ACT_ADDR = muse_acc16::ACT_ADDR;           // 0 none, 2 tanh GELU, 4 x sigmoid(1.702 x)
static constexpr uint32_t ROUND_M = 512, ROUND_N = 1024, K_SLICE = 256;
static constexpr uint32_t TILE_BYTES = 72;

/// Per 128 output columns p and 256 k slice s, two k halves of W16_HALF_BYTES: the 4 half regions of the cores' w
/// (block b = columns 128 p + 32 b ..: [kt 16][n8 4] tiles of 8 weight rows x 8 k, one bfp16 block per row) followed
/// by the 128 bf16 biases of the columns.
static constexpr uint32_t W16_HALF_BYTES = 4 * 16 * 4 * TILE_BYTES + 128 * 2;   // 18688
inline size_t w16_bytes(uint32_t Din, uint32_t Dout) { return (size_t)Dout / 128 * (Din / K_SLICE) * 2 * W16_HALF_BYTES; }

inline void pack16(const uint16_t* src, uint8_t* d0, uint8_t* d1) {
    muse_acc16::pack16u(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)src)), 16), d0, d1);
}

/// w(row, k): pointer to the 16 consecutive bf16 weights (row, k ..) (k a multiple of 16); bias bf16 [Dout] -> dst of
/// w16_bytes(Din, Dout). Bit-exact with the unit's acc16_pack_w16.
template <typename W>
inline void pack_w16(uint8_t* dst, W&& w, const uint16_t* bias, uint32_t Din, uint32_t Dout) {
    assert(Din % K_SLICE == 0 && Dout % 128 == 0);
    const uint32_t slices = Din / K_SLICE;
    const int ps_count = (int)(Dout / 128 * slices);
    #pragma omp parallel for schedule(static)
    for (int ps = 0; ps < ps_count; ps++) {
        const uint32_t p = (uint32_t)ps / slices, s = (uint32_t)ps % slices;
        for (uint32_t kh = 0; kh < 2; kh++) {
            uint8_t* h = dst + (((size_t)p * slices + s) * 2 + kh) * W16_HALF_BYTES;
            for (uint32_t b = 0; b < 4; b++)
                for (uint32_t kt = 0; kt < 16; kt += 2)
                    for (uint32_t j = 0; j < 4; j++)
                        for (uint32_t r = 0; r < 8; r++) {
                            uint8_t* d = h + ((b * 16 + kt) * 4 + j) * TILE_BYTES + r * 9;
                            pack16(w(128 * p + 32 * b + 8 * j + r, K_SLICE * s + 128 * kh + 8 * kt), d, d + 4 * TILE_BYTES);
                        }
            memcpy(h + 4 * 16 * 4 * TILE_BYTES, bias + 128 * p, 128 * sizeof(uint16_t));
        }
    }
}

/// can the VISION build compute rows x Din -> Dout with act (0 none, 2 tanh GELU, 4 x sigmoid(1.702 x))
inline bool supports_w16(uint32_t rows, uint32_t Din, uint32_t Dout, int act) {
    if (rows % ROUND_M || Din % K_SLICE || !(act == 0 || act == 2 || act == 4)) return false;
    if (Din / K_SLICE > muse_acc16::MAX_ITER) return false;
    return Dout % ROUND_N == 0 || (Dout % ROUND_N == 512 && Dout >= 3 * 512);
}

/// rows a multiple of 512, Din of 256, Dout of 1024 or of 512 and >= 1536; offsets in bytes (w, x) / elements (y),
/// y_pitch = y row pitch in elements (0: Dout). Rounds as in gen_mm (Dout % 1024 == 512: a leading half round whose
/// upper half the first full round overwrites).
inline void gen_mm_w16(npu_sequence* seq, const uint32_t rows, const uint32_t Din, const uint32_t Dout,
                       const size_t w_offset, const size_t y_offset, const int act, const size_t x_offset = 0,
                       uint32_t y_pitch = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const bool half = Dout % ROUND_N == 512;
    assert(supports_w16(rows, Din, Dout, act));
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

}  // namespace muse_vision_acc16
