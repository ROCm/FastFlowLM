// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_bnorm_seq.hpp
/// \brief Run-time sequence of the boundary head's norm (FLM_Xclbin/cohere_asr/bnorm): x' = rbf(a + b) over F frames of
///        256 channels, xn = GroupNorm(x') with one group over all of them (bf16 statistics, as the engine's host code).
///
/// A copy of FLM_Xclbin/cohere_asr/bnorm/host/seq_gen.hpp (engines include no dev-kit test headers); keep the two in step.
///
/// Run arguments: (out, a, b, w). a, b: frame rows at their offsets with their own pitches; x' and xn go to `out`;
/// w: the parameter block [norm weight 256 | norm bias 256 | zeros] (BLK x 256 slots).
/// x' rows have their pitch. xn is written for a dilated Conv1d: in `phases` d (1, 2, 4 or 8) phases, frame t at row
/// (t % d) phase_pitch + t / d from n_offset, 256 per row, so that the frames t - 2d, t - d, ..., t + 2d of an im2col
/// row are 5 contiguous rows of a phase. After the frames' blocks it writes zero_blocks blocks of zero frames (the product's
/// padding past the last frame).
/// The frames are read in blocks of BLK: keep BLK readable rows past F in a and b. x' and xn are written for whole
/// blocks, the rows past F as zeros. x' must not overlap a or b: other columns still read them while one writes.
#pragma once
#include <algorithm>
#include <cassert>
#include <cstring>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_bnorm {

constexpr uint32_t C = 256, BLK = 8;
constexpr uint32_t W_SLOTS = BLK * C;   ///< bf16 slots of a parameter block

struct call_t {
    uint32_t F = 0;                          ///< frames
    int rtp_address = 0;                     ///< rtp_bnorm_* in the build's rtp_addresses.txt
    uint32_t a_offset = 0, a_pitch = C;      ///< bf16 elements
    uint32_t b_offset = 0, b_pitch = C;
    uint32_t x_offset = 0, x_pitch = C;      ///< x' rows in out
    uint32_t n_offset = 0;                   ///< xn's frame 0 in out
    uint32_t phases = 1, phase_pitch = 0;    ///< xn's phases, rows from one phase to the next (>= frames / phases)
    uint32_t zero_blocks = 0;                ///< zero blocks written to xn after the frames' blocks
    uint32_t w_offset = 0;                   ///< the parameter block in w
    float eps = 1e-5f;
};

/// the parameter block: weight, bias as bf16 bits
inline void pack(uint16_t* w, const uint16_t* weight, const uint16_t* bias) {
    std::memset(w, 0, 2 * W_SLOTS);
    std::memcpy(w, weight, 2 * C);
    std::memcpy(w + C, bias, 2 * C);
}

inline uint32_t blocks(uint32_t F) { return (F + BLK - 1) / BLK; }

inline void gen_seq(npu_sequence* seq, const call_t& c) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int CT_lock_address_base = 0x1F000;
    constexpr int CT_rtp_sync_lock_id = 8;
    const uint32_t FB = blocks(c.F), SEG = (FB + 7) / 8, cols = (FB + SEG - 1) / SEG;
    const float inv_count = 1.0f / ((float)c.F * C);
    uint32_t eps_bits, inv_bits;
    std::memcpy(&eps_bits, &c.eps, 4);
    std::memcpy(&inv_bits, &inv_count, 4);
    // frame rows [first, first + n blocks) of a buffer: n x BLK rows of C bf16 (C / 2 words), `pitch` apart
    auto rows = [&](int arg, dma_direction dir, npu_tiles tile, int bd, npu_it_channel ch, uint32_t offset, uint32_t pitch,
                    uint32_t first, uint32_t n, bool token) {
        seq->npu_dma_memcpy_nd(4, arg, dir, tile, (npu_bd_id)bd, ch, {0, 0, 0, (offset + first * pitch) / 2}, {1, n, BLK, C / 2},
                               {0, BLK * pitch / 2, pitch / 2, 1}, -1, 0, token);
    };

    assert(c.phases >= 1 && c.phases <= BLK && BLK % c.phases == 0 && (c.phases == 1 || c.phase_pitch > 0));

    seq->clear_cmds();
    for (uint32_t col = 0; col < cols; col++) {
        const uint32_t sb0 = col * SEG, SB = std::min(SEG, FB - sb0), t0 = sb0 * BLK;
        const uint32_t Z = col == cols - 1 ? c.zero_blocks : 0, d = c.phases;
        const npu_tiles tile = get_tile(2, col);
        seq->rtp_write(tile, c.rtp_address, c.F);
        seq->rtp_write(tile, c.rtp_address + 4, t0);
        seq->rtp_write(tile, c.rtp_address + 8, SB);
        seq->rtp_write(tile, c.rtp_address + 12, FB);
        seq->rtp_write(tile, c.rtp_address + 16, eps_bits);
        seq->rtp_write(tile, c.rtp_address + 20, inv_bits);
        seq->rtp_write(tile, c.rtp_address + 24, Z);
        seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
        // b: the parameter block, all frames twice, the segment; a: all frames twice, the segment
        seq->npu_dma_memcpy_nd(4, 3, MM2S, IT[col], (npu_bd_id)0, it_channel_1, {0, 0, 0, c.w_offset / 2}, {1, 1, 1, W_SLOTS / 2},
                               {0, 0, 0, 1}, -1, 0, false);
        rows(2, MM2S, IT[col], 1, it_channel_1, c.b_offset, c.b_pitch, 0, FB, false);
        rows(2, MM2S, IT[col], 2, it_channel_1, c.b_offset, c.b_pitch, 0, FB, false);
        rows(2, MM2S, IT[col], 3, it_channel_1, c.b_offset, c.b_pitch, t0, SB, false);
        rows(1, MM2S, IT[col], 4, it_channel_0, c.a_offset, c.a_pitch, 0, FB, false);
        rows(1, MM2S, IT[col], 5, it_channel_0, c.a_offset, c.a_pitch, 0, FB, false);
        rows(1, MM2S, IT[col], 6, it_channel_0, c.a_offset, c.a_pitch, t0, SB, false);
        rows(0, S2MM, IT[col], 7, it_channel_0, c.x_offset, c.x_pitch, t0, SB, true);
        // xn: frame t0 + d i + r of the stream to phase r's row t0 / d + i
        seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[col], (npu_bd_id)8, it_channel_1, {0, 0, 0, (c.n_offset + t0 / d * C) / 2},
                               {1, (SB + Z) * BLK / d, d, C / 2}, {0, C / 2, std::max(c.phase_pitch, 1u) * C / 2, 1}, -1, 0, true);
    }
    for (uint32_t col = 0; col < cols; col++) {
        seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[col], S2MM, it_channel_1);
    }
    seq->cmds2seq();
}

}  // namespace cohere_asr_bnorm
