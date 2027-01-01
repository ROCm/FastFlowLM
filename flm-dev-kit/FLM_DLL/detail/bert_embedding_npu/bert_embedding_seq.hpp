// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bert_embedding_seq.hpp
/// \brief NPU DMA control sequences for all 4 fused BERT encoder xclbins:
///        bert_384_256, bert_384_512, bert_768_128, bert_768_512.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "npu_utils/npu_utils.hpp"

namespace flm::bert_embed {

constexpr uint32_t kEsz = 8192;
constexpr uint32_t kHsz = 4096;
constexpr uint32_t kNc  = 8;
constexpr uint32_t kNr  = 4;
constexpr uint32_t kRows = 8;

// Pinned RTP_depth_core_<row>_<col> addresses (locked in FLM_Xclbin/rtp_addresses.lock.txt).
constexpr uint32_t kRtpBert384Direct  = 58560;
constexpr uint32_t kRtpBert384Slotted = 57024;
constexpr uint32_t kRtpBert768Direct  = 46912;
constexpr uint32_t kRtpBert768Slotted = 44864;

// Narrow (384d, 32 cores) geometry constants.
constexpr uint32_t kNarrowD          = 384;
constexpr uint32_t kNarrowHeads      = 12;
constexpr uint32_t kNarrowCores      = 32;
constexpr uint32_t kNarrowTokens     = 256;
constexpr uint32_t kNarrowHeadBytes  = 576;
constexpr uint32_t kNarrowOsz        = kNarrowHeads * kNarrowHeadBytes;  // 6912
constexpr uint32_t kNarrowCoreSlot   = 2 * kNarrowOsz;                   // 13824
constexpr uint32_t kNarrowProj       = 24;
constexpr uint32_t kNarrowQkv        = 3 * kNarrowProj;                  // 72
constexpr uint32_t kNarrowElems      = 12 * kNarrowProj + 2;             // 290
constexpr uint32_t kNarrowAttn       = kNarrowHeads * 4;                 // 48
constexpr uint32_t kNarrowSlots      = 2;

// Wide (768d, 16 active cores + 16 north lender tiles) geometry constants.
constexpr uint32_t kWideD            = 768;
constexpr uint32_t kWideHeads        = 12;
constexpr uint32_t kWideCores        = 16;
constexpr uint32_t kWideTokens       = 128;
constexpr uint32_t kWideHeadBytes    = 1152;
constexpr uint32_t kWideOsz          = kWideHeads * kWideHeadBytes;      // 13824
constexpr uint32_t kWideCoreSlot     = 2 * kWideOsz;                     // 27648
constexpr uint32_t kWideProj         = 96;
constexpr uint32_t kWideQkv          = 3 * kWideProj;                    // 288
constexpr uint32_t kWideElems        = 12 * kWideProj + 2;               // 1154
constexpr uint32_t kWideAttn         = kWideHeads * 4;                   // 48
constexpr uint32_t kWideSlots        = 4;
constexpr uint32_t kWideKvFill       = 256;

/// Throttled MM2S issue across the 4 broadcast shim channels (IT0, IT1, IT4, IT5; ch 0).
/// Keeps at most kMaxInflight=3 BDs outstanding per shim channel (hardware queue depth is 4)
/// and cycles BD IDs 0..3 so no BD register is overwritten while in flight.
class ShimPipe {
public:
    static constexpr int kMaxInflight = 3;
    static constexpr npu_tiles kTiles[4] = {IT0, IT1, IT4, IT5};

    explicit ShimPipe(npu_sequence& seq) : seq_(seq) {}

    /// Issue one MM2S transfer on broadcast channel idx (0=IT0/a0, 1=IT1/b0, 2=IT4/a1, 3=IT5/b1).
    void fill(int ch_idx, int arg_idx, uint32_t byte_offset,
              const std::vector<uint32_t>& size,
              const std::vector<uint32_t>& stride) {
        if (inflight_[ch_idx] >= kMaxInflight) {
            seq_.npu_dma_wait(kTiles[ch_idx], MM2S, it_channel_0);
            --inflight_[ch_idx];
        }
        const auto bd = static_cast<npu_bd_id>(bd_next_[ch_idx]);
        bd_next_[ch_idx] = (bd_next_[ch_idx] + 1) & 3;  // BD 0..3 exclusively for MM2S
        seq_.npu_dma_memcpy_nd(
            1, arg_idx, MM2S, kTiles[ch_idx], bd, it_channel_0,
            {0, 0, 0, byte_offset}, size, stride,
            -1, 0, /*issue_token=*/true);
        ++inflight_[ch_idx];
    }

    /// Issue n 4096-byte halves of consecutive 8192-byte pairs (half 0 = stream A, half 1 = stream B).
    /// For n > 1 uses [1, n, 2, 2048] / [0, 8192, 2048, 1] so dim0_size = 512 u32 (< 1024).
    void fill_halves(int ch_idx, int arg_idx, uint32_t base_byte_offset, uint32_t n, uint32_t half) {
        const uint32_t off = base_byte_offset + half * kHsz;
        if (n == 1) {
            fill(ch_idx, arg_idx, off, {1, 1, 1, kHsz}, {0, 0, 0, 1});
        } else {
            fill(ch_idx, arg_idx, off, {1, n, 2, kHsz / 2}, {0, kEsz, kHsz / 2, 1});
        }
    }

    /// Issue a single 4096-byte linear element.
    void fill_one(int ch_idx, int arg_idx, uint32_t byte_offset) {
        fill(ch_idx, arg_idx, byte_offset, {1, 1, 1, kHsz}, {0, 0, 0, 1});
    }

    /// Wait for all remaining outstanding MM2S transfers across all 4 broadcast channels.
    void finish() {
        for (int ch = 0; ch < 4; ++ch) {
            while (inflight_[ch] > 0) {
                seq_.npu_dma_wait(kTiles[ch], MM2S, it_channel_0);
                --inflight_[ch];
            }
        }
    }

private:
    npu_sequence& seq_;
    int inflight_[4] = {0, 0, 0, 0};
    int bd_next_[4]  = {0, 0, 0, 0};
};

// S2MM BD IDs (distinct from MM2S 0..3): ch 0 uses bd_8/bd_9, ch 1 uses bd_12/bd_13.
inline npu_bd_id s2mm_bd(int part, int phase) {
    return static_cast<npu_bd_id>((part == 0 ? 8 : 12) + (phase & 1));
}

/// Generate control sequence for bert_384_256.xclbin (width 384, 32 cores, 256 tokens).
/// BO args: 0=wts, 1=mask, 2=xs, 3=kv_scratch, 4=out.
inline void gen_bert_384_256_seq(npu_sequence* seq, uint32_t depth) {
    constexpr npu_tiles kIT[kNc] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr uint32_t kXb = kNarrowTokens * kNarrowD * sizeof(float);  // 393216
    constexpr uint32_t kHalfXbPairs = (kXb / 2) / kEsz;                 // 24

    seq->clear_cmds();
    seq->npu_preemption(0);

    // Program layer depth RTP on all 32 compute cores (rows 2..5, cols 0..7).
    for (uint32_t row = 2; row < 6; ++row) {
        for (uint32_t col = 0; col < kNc; ++col) {
            seq->rtp_write(get_tile(row, col), kRtpBert384Direct, depth);
        }
    }

    ShimPipe pipe(*seq);

    // Preamble: mask (1 pair), half input states (24 pairs), input LayerNorm (1 pair).
    for (int s = 0; s < 2; ++s) {
        for (uint32_t h = 0; h < 2; ++h) {
            const int ch = s * 2 + static_cast<int>(h);
            pipe.fill_halves(ch, /*mask=*/1, 0, 1, h);
            pipe.fill_halves(ch, /*xs=*/2, s * (kXb / 2), kHalfXbPairs, h);
            pipe.fill_halves(ch, /*wts=*/0, 0, 1, h);
        }
    }

    int s2mm_phase = 0;
    for (uint32_t layer = 0; layer < depth; ++layer) {
        const uint32_t base = (1 + layer * kNarrowElems) * kEsz;
        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                pipe.fill_halves(s * 2 + static_cast<int>(h), /*wts=*/0, base, kNarrowQkv, h);
            }
        }
        // Drain K/V from all 8 columns x 2 shim S2MM channels into kv_scratch (arg 3).
        for (uint32_t c = 0; c < kNc; ++c) {
            for (int part = 0; part < 2; ++part) {
                const uint32_t off = c * 4096 + static_cast<uint32_t>(part) * 2048;
                seq->npu_dma_memcpy_nd(
                    1, /*kv=*/3, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                    part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, off},
                    {1, kNr / 2, kNarrowHeads, kNarrowHeadBytes},
                    {0, 1024, 8 * 4096, 1},
                    -1, 0, /*issue_token=*/true);
            }
        }
        for (uint32_t c = 0; c < kNc; ++c) {
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
        }
        ++s2mm_phase;

        // Broadcast K/V (48 pairs) and remaining layer weights (290 - 72 = 218 pairs).
        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                const int ch = s * 2 + static_cast<int>(h);
                pipe.fill_halves(ch, /*kv=*/3, 0, kNarrowAttn, h);
                pipe.fill_halves(ch, /*wts=*/0, base + kNarrowQkv * kEsz, kNarrowElems - kNarrowQkv, h);
            }
        }
    }

    // Drain final states in two halves into out (arg 4).
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t c = 0; c < kNc; ++c) {
            for (int part = 0; part < 2; ++part) {
                const uint32_t off = (half * kNc + c) * kNr * kNarrowOsz +
                                     static_cast<uint32_t>(part) * (kNr / 2) * kNarrowOsz;
                seq->npu_dma_memcpy_nd(
                    1, /*out=*/4, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                    part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, off},
                    {1, 1, 1, (kNr / 2) * kNarrowOsz},
                    {0, 0, 0, 1},
                    -1, 0, /*issue_token=*/true);
            }
        }
        for (uint32_t c = 0; c < kNc; ++c) {
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
        }
        ++s2mm_phase;
    }

    pipe.finish();
    seq->cmds2seq();
}

/// Generate control sequence for bert_384_512.xclbin (width 384, 32 cores, 2x256=512 slotted).
/// BO args: 0=wts, 1=ctl, 2=xs_inout, 3=kv_scratch.
inline void gen_bert_384_512_seq(npu_sequence* seq, uint32_t depth) {
    constexpr npu_tiles kIT[kNc] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr uint32_t kSteps0 = 2 * kNarrowProj;  // 48

    seq->clear_cmds();
    seq->npu_preemption(0);

    for (uint32_t row = 2; row < 6; ++row) {
        for (uint32_t col = 0; col < kNc; ++col) {
            seq->rtp_write(get_tile(row, col), kRtpBert384Slotted, depth);
        }
    }

    ShimPipe pipe(*seq);
    auto load_states = [&](uint32_t slot, uint32_t first) {
        for (int s = 0; s < 2; ++s) {
            const int ch_a = s * 2;  // IT0 or IT4
            pipe.fill_one(ch_a, /*ctl=*/1, (2 * first + slot) * kHsz);
            pipe.fill(ch_a, /*xs=*/2,
                      (slot * kNarrowCores + 16 * static_cast<uint32_t>(s)) * kNarrowCoreSlot,
                      {1, 16, 4, 3072}, {0, kNarrowCoreSlot, 3072, 1});
            pipe.fill_one(ch_a, /*wts=*/0, 0);
        }
    };
    auto fill_weights = [&](uint32_t offset, uint32_t n) {
        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                pipe.fill_halves(s * 2 + static_cast<int>(h), /*wts=*/0, offset, n, h);
            }
        }
    };

    int s2mm_phase = 0;
    for (uint32_t layer = 0; layer < depth; ++layer) {
        const uint32_t base = (1 + layer * kNarrowElems) * kEsz;
        const uint32_t first = (layer == 0) ? 1 : 0;

        // Phase 0: compute K and V for each slot, draining to kv_scratch.
        for (uint32_t slot = 0; slot < kNarrowSlots; ++slot) {
            load_states(slot, first);
            fill_weights(base, kSteps0);
            for (uint32_t c = 0; c < kNc; ++c) {
                for (int part = 0; part < 2; ++part) {
                    const uint32_t off = (slot * 8 + c) * 4096 + static_cast<uint32_t>(part) * 2048;
                    seq->npu_dma_memcpy_nd(
                        1, /*kv=*/3, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                        part == 0 ? it_channel_0 : it_channel_1,
                        {0, 0, 0, off},
                        {1, kNr / 2, kNarrowHeads, kNarrowHeadBytes},
                        {0, 1024, kNarrowSlots * 8 * 4096, 1},
                        -1, 0, /*issue_token=*/true);
                }
            }
            for (uint32_t c = 0; c < kNc; ++c) {
                seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
                seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
            }
            ++s2mm_phase;
        }

        // Phase 1: Q, cross-slot attention, O, FFN, draining updated states back to xs_inout.
        for (uint32_t slot = 0; slot < kNarrowSlots; ++slot) {
            load_states(slot, first);
            fill_weights(base + kSteps0 * kEsz, kNarrowProj);
            for (int s = 0; s < 2; ++s) {
                for (uint32_t h = 0; h < 2; ++h) {
                    pipe.fill_halves(s * 2 + static_cast<int>(h), /*kv=*/3, 0, kNarrowAttn * kNarrowSlots, h);
                }
            }
            fill_weights(base + (kSteps0 + kNarrowProj) * kEsz, kNarrowElems - kSteps0 - kNarrowProj);

            for (uint32_t half = 0; half < 2; ++half) {
                for (uint32_t c = 0; c < kNc; ++c) {
                    for (int part = 0; part < 2; ++part) {
                        const uint32_t off = (slot * kNarrowCores + 4 * c + 2 * static_cast<uint32_t>(part)) *
                                                 kNarrowCoreSlot + half * kNarrowOsz;
                        seq->npu_dma_memcpy_nd(
                            1, /*xs=*/2, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                            part == 0 ? it_channel_0 : it_channel_1,
                            {0, 0, 0, off},
                            {1, kNr / 2, 3, kNarrowOsz / 3},
                            {0, kNarrowCoreSlot, kNarrowOsz / 3, 1},
                            -1, 0, /*issue_token=*/true);
                    }
                }
                for (uint32_t c = 0; c < kNc; ++c) {
                    seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
                    seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
                }
                ++s2mm_phase;
            }
        }
    }

    pipe.finish();
    seq->cmds2seq();
}

/// Generate control sequence for bert_768_128.xclbin (width 768, 16 active cores, 128 tokens).
/// BO args: 0=wts, 1=mask, 2=xs, 3=kv_scratch, 4=out.
inline void gen_bert_768_128_seq(npu_sequence* seq, uint32_t depth) {
    constexpr npu_tiles kIT[kNc] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr uint32_t kXb = kWideTokens * kWideD * sizeof(float);  // 393216
    constexpr uint32_t kHalfXbPairs = (kXb / 2) / kEsz;             // 24

    seq->clear_cmds();
    seq->npu_preemption(0);

    // Program layer depth RTP on the 16 active compute cores (rows 2 and 4, cols 0..7).
    for (uint32_t col = 0; col < kNc; ++col) {
        seq->rtp_write(get_tile(2, col), kRtpBert768Direct, depth);
        seq->rtp_write(get_tile(4, col), kRtpBert768Direct, depth);
    }

    ShimPipe pipe(*seq);

    for (int s = 0; s < 2; ++s) {
        for (uint32_t h = 0; h < 2; ++h) {
            const int ch = s * 2 + static_cast<int>(h);
            pipe.fill_halves(ch, /*mask=*/1, 0, 1, h);
            pipe.fill_halves(ch, /*xs=*/2, s * (kXb / 2), kHalfXbPairs, h);
            pipe.fill_halves(ch, /*wts=*/0, 0, 1, h);
        }
    }

    int s2mm_phase = 0;
    for (uint32_t layer = 0; layer < depth; ++layer) {
        const uint32_t base = (1 + layer * kWideElems) * kEsz;
        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                pipe.fill_halves(s * 2 + static_cast<int>(h), /*wts=*/0, base, kWideQkv, h);
            }
        }
        // Drain K/V from all 16 active cores (core n = 2*c + part -> IT[c] S2MM ch part).
        for (uint32_t c = 0; c < kNc; ++c) {
            for (int part = 0; part < 2; ++part) {
                const uint32_t n = 2 * c + static_cast<uint32_t>(part);
                seq->npu_dma_memcpy_nd(
                    1, /*kv=*/3, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                    part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, n * 2048},
                    {1, 1, kWideHeads, kWideHeadBytes},
                    {0, 0, 8 * 4096, 1},
                    -1, 0, /*issue_token=*/true);
            }
        }
        for (uint32_t c = 0; c < kNc; ++c) {
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
        }
        ++s2mm_phase;

        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                const int ch = s * 2 + static_cast<int>(h);
                pipe.fill_halves(ch, /*kv=*/3, 0, kWideAttn, h);
                pipe.fill_halves(ch, /*wts=*/0, base + kWideQkv * kEsz, kWideElems - kWideQkv, h);
            }
        }
    }

    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t c = 0; c < kNc; ++c) {
            for (int part = 0; part < 2; ++part) {
                const uint32_t n = 2 * c + static_cast<uint32_t>(part);
                const uint32_t off = (half * kWideCores + n) * kWideOsz;
                seq->npu_dma_memcpy_nd(
                    1, /*out=*/4, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                    part == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, off},
                    {1, 1, 1, kWideOsz},
                    {0, 0, 0, 1},
                    -1, 0, /*issue_token=*/true);
            }
        }
        for (uint32_t c = 0; c < kNc; ++c) {
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
            seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
        }
        ++s2mm_phase;
    }

    pipe.finish();
    seq->cmds2seq();
}

/// Generate control sequence for bert_768_512.xclbin (width 768, 16 active cores, 4x128=512 slotted).
/// BO args: 0=wts, 1=ctl, 2=xs_inout, 3=kv_scratch.
inline void gen_bert_768_512_seq(npu_sequence* seq, uint32_t depth) {
    constexpr npu_tiles kIT[kNc] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr uint32_t kAttnAll = kWideHeads * 4 * kWideSlots;  // 192

    seq->clear_cmds();
    seq->npu_preemption(0);

    for (uint32_t col = 0; col < kNc; ++col) {
        seq->rtp_write(get_tile(2, col), kRtpBert768Slotted, depth);
        seq->rtp_write(get_tile(4, col), kRtpBert768Slotted, depth);
    }

    ShimPipe pipe(*seq);
    auto load_states = [&](uint32_t slot, uint32_t first) {
        for (int s = 0; s < 2; ++s) {
            const int ch_a = s * 2;
            const uint32_t ctl_off = (kWideSlots * first + slot) * kHsz;
            pipe.fill_one(ch_a, /*ctl=*/1, ctl_off);
            pipe.fill(ch_a, /*xs=*/2,
                      (slot * kWideCores + 8 * static_cast<uint32_t>(s)) * kWideCoreSlot,
                      {1, 8, kWideD / 64, 2048}, {0, kWideCoreSlot, 2048, 1});
            pipe.fill_one(ch_a, /*ctl=*/1, ctl_off);
        }
    };
    auto fill_weights = [&](uint32_t offset, uint32_t n) {
        for (int s = 0; s < 2; ++s) {
            for (uint32_t h = 0; h < 2; ++h) {
                pipe.fill_halves(s * 2 + static_cast<int>(h), /*wts=*/0, offset, n, h);
            }
        }
    };

    int s2mm_phase = 0;
    for (uint32_t layer = 0; layer < depth; ++layer) {
        const uint32_t base = (1 + layer * kWideElems) * kEsz;
        const uint32_t first = (layer == 0) ? 1 : 0;

        for (uint32_t slot = 0; slot < kWideSlots; ++slot) {
            load_states(slot, first);
            fill_weights(0, 1);
            fill_weights(base, 2 * kWideProj);

            for (uint32_t c = 0; c < kNc; ++c) {
                for (int part = 0; part < 2; ++part) {
                    const uint32_t n = 2 * c + static_cast<uint32_t>(part);
                    const uint32_t off = slot * 8 * 4096 + n * 2048;
                    seq->npu_dma_memcpy_nd(
                        1, /*kv=*/3, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                        part == 0 ? it_channel_0 : it_channel_1,
                        {0, 0, 0, off},
                        {1, 1, kWideHeads, kWideHeadBytes},
                        {0, 0, kWideSlots * 8 * 4096, 1},
                        -1, 0, /*issue_token=*/true);
                }
            }
            for (uint32_t c = 0; c < kNc; ++c) {
                seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
                seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
            }
            ++s2mm_phase;
        }

        for (uint32_t slot = 0; slot < kWideSlots; ++slot) {
            load_states(slot, first);
            fill_weights(0, 1);
            fill_weights(base + 2 * kWideProj * kEsz, kWideProj);
            for (int s = 0; s < 2; ++s) {
                for (uint32_t h = 0; h < 2; ++h) {
                    for (uint32_t start = 0; start < kAttnAll; start += kWideKvFill) {
                        const uint32_t cnt = std::min(kWideKvFill, kAttnAll - start);
                        pipe.fill_halves(s * 2 + static_cast<int>(h), /*kv=*/3, start * kEsz, cnt, h);
                    }
                }
            }
            fill_weights(base + 3 * kWideProj * kEsz, kWideElems - 3 * kWideProj);

            for (uint32_t half = 0; half < 2; ++half) {
                for (uint32_t c = 0; c < kNc; ++c) {
                    for (int part = 0; part < 2; ++part) {
                        const uint32_t n = 2 * c + static_cast<uint32_t>(part);
                        const uint32_t off = (slot * kWideCores + n) * kWideCoreSlot + half * kWideOsz;
                        seq->npu_dma_memcpy_nd(
                            1, /*xs=*/2, S2MM, kIT[c], s2mm_bd(part, s2mm_phase),
                            part == 0 ? it_channel_0 : it_channel_1,
                            {0, 0, 0, off},
                            {1, 1, 1, kWideOsz},
                            {0, 0, 0, 1},
                            -1, 0, /*issue_token=*/true);
                    }
                }
                for (uint32_t c = 0; c < kNc; ++c) {
                    seq->npu_dma_wait(kIT[c], S2MM, it_channel_0);
                    seq->npu_dma_wait(kIT[c], S2MM, it_channel_1);
                }
                ++s2mm_phase;
            }
        }
    }

    pipe.finish();
    seq->cmds2seq();
}

}  // namespace flm::bert_embed
