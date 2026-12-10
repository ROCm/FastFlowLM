// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_subsample_seq.hpp
/// \brief Run-time sequences of the Cohere Transcribe 2 Nano subsampler convolutions (FLM_Xclbin/cohere_asr/subsample).
///
/// A copy of FLM_Xclbin/cohere_asr/subsample/host/seq_gen.hpp (engines include no dev-kit test headers); keep the two in step.
///
/// STEM  mel [H][128] -> SiLU(conv 3x3 stride 2, 1 -> 256) -> depthwise 3x3 stride 2 + bias -> [out_rows][32][256]
/// DW    x [H][32][256] (the first pointwise product's output) -> SiLU -> depthwise 3x3 stride 2 + bias -> [out_rows][16][256]
/// bf16 in and out, rows contiguous. Run arguments: (out, in, w). The pointwise products between and after are GEMMs; the
/// SiLU after the second one is rowops' (its [T][16][256] is T x 16 / 3 rows of 768).
/// STEM reads 192 values per mel row, 128 apart: keep 64 readable values after the last row.
#pragma once
#include <algorithm>
#include <cstring>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_subsample {

constexpr int C = 256, MEL = 128, BLOCK = 192;
constexpr int STEM_BLOCKS = 27, DW_BLOCKS = 14;   ///< parameter blocks of BLOCK bf16 slots: 2 x (9 taps + bias) x 256, and one such set
constexpr int STEM_PX = 32, DW_IN_PX = 32, DW_PX = 16;

enum mode_t : uint32_t { STEM = 0, DW = 1 };

struct call_t {
    mode_t mode = STEM;
    uint32_t H = 0;           ///< input rows: mel frames (STEM), rows of [32][256] (DW)
    int rtp_address = 0;      ///< rtp_subsample_* in the build's rtp_addresses.txt
    uint32_t in_offset = 0, out_offset = 0;   ///< bf16 elements before row 0
    uint32_t w_offset = 0;    ///< bf16 slots before the parameter blocks in w
};

inline uint32_t half(uint32_t n) { return (n + 1) / 2; }
/// rows the call writes: [out_rows][32][256] (STEM) or [out_rows][16][256] (DW)
inline uint32_t out_rows(const call_t& c) { return c.mode == STEM ? half(half(c.H)) : half(c.H); }

/// taps[k][c] and bias[c] of one 3x3 convolution with one input channel per output channel, from the checkpoint's
/// weight [c][1][3][3] (k = 3 kh + kw) and bias [c], as bf16 bits; (9 + 1) x 256 slots
inline void pack_conv(uint16_t* w, const uint16_t* weight_c9, const uint16_t* bias) {
    for (int k = 0; k < 9; k++)
        for (int c = 0; c < C; c++) w[k * C + c] = weight_c9[c * 9 + k];
    std::memcpy(w + 9 * C, bias, 2 * C);
}
/// STEM: STEM_BLOCKS x BLOCK slots: the stem conv (pre_encode.conv.0), then the first depthwise conv (conv.2)
inline void pack_stem(uint16_t* w, const uint16_t* conv0_w, const uint16_t* conv0_b, const uint16_t* dw_w, const uint16_t* dw_b) {
    std::memset(w, 0, 2 * STEM_BLOCKS * BLOCK);
    pack_conv(w, conv0_w, conv0_b);
    pack_conv(w + 10 * C, dw_w, dw_b);
}
/// DW: DW_BLOCKS x BLOCK slots: the second depthwise conv (conv.5)
inline void pack_dw(uint16_t* w, const uint16_t* dw_w, const uint16_t* dw_b) {
    std::memset(w, 0, 2 * DW_BLOCKS * BLOCK);
    pack_conv(w, dw_w, dw_b);
}

/// Column c takes output rows [c seg, c seg + seg), seg = ceil(out_rows / 8); each of its four cores 64 of the 256 channels.
inline void gen_seq(npu_sequence* seq, const call_t& c) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int CT_lock_address_base = 0x1F000;
    constexpr int CT_rtp_sync_lock_id = 6;
    const uint32_t H = c.H, H1 = half(H), R = out_rows(c), seg = (R + 7) / 8, cols = (R + seg - 1) / seg;
    const uint32_t blocks = c.mode == STEM ? STEM_BLOCKS : DW_BLOCKS;
    const uint32_t in_row = DW_IN_PX * C, out_row = (c.mode == STEM ? STEM_PX : DW_PX) * C;

    seq->clear_cmds();
    for (uint32_t col = 0; col < cols; col++) {
        const uint32_t t0 = col * seg, L = std::min(seg, R - t0);
        for (int row = 2; row < 6; row++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, c.rtp_address, c.mode);
            seq->rtp_write(tile, c.rtp_address + 4, L);
            seq->rtp_write(tile, c.rtp_address + 8, t0);
            seq->rtp_write(tile, c.rtp_address + 12, H);
            seq->rtp_write(tile, c.rtp_address + 16, H1);
            seq->rtp_write(tile, c.rtp_address + 20, blocks);
            seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
        }
        seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[col], (npu_bd_id)1, it_channel_1, {0, 0, 0, c.w_offset}, {1, 1, 1, blocks * BLOCK}, {0, 0, 0, 1},
                               -1, 0, false);
        if (c.mode == STEM) {
            // the stem rows 2 t0 - 1 ... 2 t0 + 2 L - 1 that exist, and the mel rows around each: 2 h1 - 1 ... 2 h1 + 1
            const uint32_t h1_last = std::min(2 * t0 + 2 * L - 1, H1 - 1);
            const uint32_t first = 4 * t0 >= 3 ? 4 * t0 - 3 : 0, last = std::min(H - 1, 2 * h1_last + 1);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[col], (npu_bd_id)3, it_channel_1, {0, 0, 0, c.in_offset + first * MEL},
                                   {1, 1, last - first + 1, (uint32_t)BLOCK}, {0, 0, (uint32_t)MEL, 1}, -1, 0, false);
        } else {
            const uint32_t first = 2 * t0 >= 1 ? 2 * t0 - 1 : 0, last = std::min(H - 1, 2 * (t0 + L - 1) + 1);
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[col], (npu_bd_id)2, it_channel_0, {0, 0, 0, c.in_offset + first * in_row},
                                   {1, 1, 1, (last - first + 1) * in_row}, {0, 0, 0, 1}, -1, 0, false);
        }
        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], (npu_bd_id)0, it_channel_0, {0, 0, 0, c.out_offset + t0 * out_row}, {1, 1, 1, L * out_row},
                               {0, 0, 0, 1}, -1, 0, true);
    }
    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace cohere_asr_subsample
