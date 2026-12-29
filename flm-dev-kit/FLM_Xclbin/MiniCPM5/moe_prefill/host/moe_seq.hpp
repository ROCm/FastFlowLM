// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Host sequence builder and data-layout helpers for Qwen4/moe_prefill (q4m_moe).
//
// Buffer arguments for xrt::run:
//   arg 0: Y    (bf16 output, two pair halves per job: Y0 [D 0..1023], Y1 [D 1024..2047])
//   arg 1: X    (bfp16ebs8 activations, per job: [X_e (4608*M16 w), X_o (4608*M16 w)])
//   arg 2: PROJ (MiniCPM5 layer proj_weights BO, zero-copy relaid Q4_K expert channels)
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "moe_layout.h"
#include "npu_utils/npu_utils.hpp"

namespace q4m_moe {

constexpr uint32_t UNIT_BYTES = 4736u;
constexpr uint32_t UNIT_WORDS = UNIT_BYTES / 4u;  // 1184 words
constexpr uint32_t GU_HALF_UNITS = 128u;          // 8 q x 8 ks x 2 (b0, b1)
constexpr uint32_t DN_HALF_UNITS = 64u;           // 16 g x 2 ks x 2 (b0, b1)
constexpr uint32_t GU_HALF_WORDS = GU_HALF_UNITS * UNIT_WORDS;  // 151,552 words
constexpr uint32_t DN_HALF_WORDS = DN_HALF_UNITS * UNIT_WORDS;  //  75,776 words
constexpr uint32_t CHANNEL_WORDS = GU_HALF_WORDS + DN_HALF_WORDS; // 227,328 words (ch0->ch1 stride)
constexpr uint32_t EXPERT_WORDS = 2u * CHANNEL_WORDS;             // 454,656 words per expert
constexpr uint32_t X_HALF_WORDS_PER_M16 = 4608u;                // 8 ks x 32 k8 x 18 w
constexpr uint32_t X_WORDS_PER_M16 = 9216u;                     // X_e + X_o
constexpr uint32_t Y_PAIR_WORDS_PER_M16 = 8192u;                // 16 g x 512 w (1024 bf16)

constexpr uint32_t MT_BD_BASE = 0xA0000u;
constexpr uint32_t MT_BD_STRIDE = 0x20u;
constexpr uint32_t MT_LOCK_BASE = 0xC0000u;
constexpr uint32_t MT_LOCK_STRIDE = 0x10u;
constexpr uint32_t DMA_CTRL_RESET = 0x2u;

struct mt_ch_desc {
    uint32_t ctrl;
    uint32_t start_bd;
};

// Silicon-verified from build/xclbin_work/moe.mlir.prj/aie_cdo_init.bin
static constexpr mt_ch_desc MT_CHANNELS[7] = {
    {0xA0600u, 2u},   // S2MM 0: H from CT[0] -> BD 2
    {0xA0610u, 3u},   // S2MM 2: H from CT[2] -> BD 3
    {0xA0620u, 0u},   // S2MM 4: X from IT MM2S 0 -> BD 0 (X_e), BD 1 (X_o)
    {0xA0640u, 4u},   // MM2S 2: X_e -> CT[0, 2] (BD 4)
    {0xA0648u, 24u},  // MM2S 3: X_o -> CT[1, 3] (BD 24)
    {0xA0650u, 5u},   // MM2S 4: H_e -> CT[0, 2] (BD 5..21)
    {0xA0658u, 25u},  // MM2S 5: H_o -> CT[1, 3] (BD 25..40)
};

struct mt_lock_init {
    uint32_t id;
    uint32_t val;
};

static constexpr mt_lock_init MT_LOCKS[7] = {
    {MT_L_XE_PROD, 1u},
    {MT_L_XE_CONS, 0u},
    {MT_L_HE_READY, 0u},
    {MT_L_XO_PROD, 1u},
    {MT_L_XO_CONS, 0u},
    {MT_L_HO_READY, 0u},
    {MT_L_ZERO, 0u},
};

inline uint32_t mt_bd_word(uint32_t bd, uint32_t w) {
    return MT_BD_BASE + MT_BD_STRIDE * bd + 4u * w;
}

inline uint32_t mt_lock_addr(uint32_t id) {
    return MT_LOCK_BASE + MT_LOCK_STRIDE * id;
}

// Re-arm all 8 MemTiles for a given even M16 in {2, 4, 6, 8}.
// CoreTile DMAs are ping-pong with even transfer counts for every even M16, so they never need re-arming.
inline void emit_rearm_m16(npu_sequence* seq, uint32_t m16) {
    if (m16 < 2u || m16 > (uint32_t)M16_MAX || (m16 & 1u) != 0u) {
        throw std::runtime_error("q4m_moe: M16 must be even in {2, 4, 6, 8}");
    }
    const uint32_t x_len = X_HALF_WORDS_PER_M16 * m16;
    const uint32_t h_half = 576u * m16;
    const uint32_t h_full = 1152u * m16;
    const uint32_t h_d2 = (m16 << 17) | 0x23fu;  // d2_wrap=M16, d2_step=576-1

    for (uint32_t col = 0; col < (uint32_t)COLS; col++) {
        const npu_tiles mt = get_tile(1, col);
        for (const auto& ch : MT_CHANNELS) {
            seq->rtp_write(mt, ch.ctrl, DMA_CTRL_RESET);
        }
        for (const auto& lk : MT_LOCKS) {
            seq->rtp_write(mt, mt_lock_addr(lk.id), 63u);
            seq->rtp_write(mt, mt_lock_addr(lk.id), lk.val);
        }

        // S2MM 4: X_e (BD 0), X_o (BD 1)
        seq->rtp_write(mt, mt_bd_word(0u, 0u), x_len);
        seq->rtp_write(mt, mt_bd_word(1u, 0u), x_len);

        // S2MM 0 (BD 2, 22) & S2MM 2 (BD 3, 23): 4D H scatter (even/odd 32-col slots, ks=0 then ks=1)
        seq->rtp_write(mt, mt_bd_word(2u, 0u), h_half);
        seq->rtp_write(mt, mt_bd_word(2u, 4u), h_d2);

        seq->rtp_write(mt, mt_bd_word(22u, 0u), h_half);
        seq->rtp_write(mt, mt_bd_word(22u, 1u), (0x002a0000u + MT_H_E_OFF) + h_half);
        seq->rtp_write(mt, mt_bd_word(22u, 4u), h_d2);

        seq->rtp_write(mt, mt_bd_word(3u, 0u), h_half);
        seq->rtp_write(mt, mt_bd_word(3u, 4u), h_d2);

        seq->rtp_write(mt, mt_bd_word(23u, 0u), h_half);
        seq->rtp_write(mt, mt_bd_word(23u, 1u), (0x003a0000u + MT_H_E_OFF) + h_half + 72u);
        seq->rtp_write(mt, mt_bd_word(23u, 4u), h_d2);

        // MM2S 2 (BD 4): X_e -> CT[0, 2], pkt=2 (bits [31:20] = 0x810)
        seq->rtp_write(mt, mt_bd_word(4u, 0u), 0x81000000u | x_len);

        // MM2S 4 (BD 5..21): H_e -> CT[0, 2], pkt=3 (bits [31:20] = 0x818)
        // BD 5 is always 1152 words (0x81800480u)
        seq->rtp_write(mt, mt_bd_word(6u, 0u), 0x81800000u | (h_full - 1152u));
        for (uint32_t bd = 7u; bd <= 21u; bd++) {
            seq->rtp_write(mt, mt_bd_word(bd, 0u), 0x81800000u | h_full);
        }

        // MM2S 3 (BD 24): X_o -> CT[1, 3], pkt=4 (bits [31:20] = 0x820)
        seq->rtp_write(mt, mt_bd_word(24u, 0u), 0x82000000u | x_len);

        // MM2S 5 (BD 25..40): H_o -> CT[1, 3], pkt=5 (bits [31:20] = 0x828)
        for (uint32_t bd = 25u; bd <= 40u; bd++) {
            seq->rtp_write(mt, mt_bd_word(bd, 0u), 0x82800000u | h_full);
        }

        // Re-enable all 7 channels with their start BDs
        for (const auto& ch : MT_CHANNELS) {
            seq->rtp_write(mt, ch.ctrl, 0u);
            seq->rtp_write(mt, ch.ctrl + 4u, ch.start_bd);
        }
    }
}

struct moe_job {
    uint32_t expert_id = 0;      // expert index into PROJ (arg 2)
    uint32_t m16 = 2;            // even in {2, 4, 6, 8, 10} (computes 16 * m16 rows)
    uint32_t x_word_off = 0;     // 32-bit word offset into X (arg 1)
    uint32_t y0_word_off = 0;    // 32-bit word offset into Y (arg 0) for D 0..1023
    uint32_t y1_word_off = 0;    // 32-bit word offset into Y (arg 0) for D 1024..2047
    uint32_t w_base_word = 0;    // 32-bit word offset of expert 0 in PROJ (arg 2)
};

// Emit an entire sequence of MoE jobs grouped by even M16 (descending 8, 6, 4, 2).
// `cur_m16` tracks the MemTiles' current M16 (M16_MAX = 8 after fresh xclbin load / switch-in)
// and is updated on return. If `restore_max` is true, restores MemTiles to M16_MAX at the end.
inline void gen_moe_seq(
    npu_sequence* seq,
    const std::vector<moe_job>& jobs,
    uint32_t& cur_m16,
    bool restore_max = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    seq->clear_cmds();
    if (jobs.empty()) {
        seq->cmds2seq();
        return;
    }

    // Bucket jobs by even m16 ({2, 4, 6, 8})
    std::array<std::vector<const moe_job*>, M16_MAX + 1> buckets;
    for (const auto& j : jobs) {
        if (j.m16 < 2u || j.m16 > (uint32_t)M16_MAX || (j.m16 & 1u) != 0u) {
            throw std::runtime_error("q4m_moe: job m16 must be even in {2, 4, 6, 8}");
        }
        buckets[j.m16].push_back(&j);
    }

    for (uint32_t m16 = (uint32_t)M16_MAX; m16 >= 2u; m16 -= 2u) {
        const auto& b = buckets[m16];
        if (b.empty()) continue;

        if (m16 != cur_m16) {
            emit_rearm_m16(seq, m16);
            cur_m16 = m16;
        }

        const uint32_t n_total = (uint32_t)b.size();
        const uint32_t n_waves = (n_total + (uint32_t)COLS - 1u) / (uint32_t)COLS;

        // Assign column c -> jobs c, c+8, c+16, ...
        std::array<uint32_t, COLS> col_n{};
        for (uint32_t c = 0; c < (uint32_t)COLS; c++) {
            if (c < n_total) {
                col_n[c] = (n_total - 1u - c) / (uint32_t)COLS + 1u;
            }
        }

        // Dispatch RTP + GO lock once per bucket for every active column
        for (uint32_t c = 0; c < (uint32_t)COLS; c++) {
            if (col_n[c] == 0u) continue;
            for (uint32_t r = 0; r < (uint32_t)ROWS; r++) {
                const npu_tiles ct = get_tile(r + 2u, c);
                seq->rtp_write(ct, RTP_ADDR + 4u * RTP_N_EXP, col_n[c]);
                seq->rtp_write(ct, RTP_ADDR + 4u * RTP_M16, m16);
            }
        }
        for (uint32_t c = 0; c < (uint32_t)COLS; c++) {
            if (col_n[c] == 0u) continue;
            for (uint32_t r = 0; r < (uint32_t)ROWS; r++) {
                seq->rtp_write(get_tile(r + 2u, c), GO_LOCK_REG, 1u);
            }
        }

        const uint32_t x_words = X_WORDS_PER_M16 * m16;
        const uint32_t y_words = Y_PAIR_WORDS_PER_M16 * m16;

        // Emit wave-by-wave Shim DMAs.
        // X (bd 0) and GU (bd 1,2 on ch0; bd 3,4 on ch1) are waited on before wave w+1 writes them,
        // so they use fixed BDs 0..4; DN and Y are double-buffered across waves (bd 6..9 and 10..13).
        auto wait_gu = [&](uint32_t wave) {
            const uint32_t base = wave * (uint32_t)COLS;
            const uint32_t n_act = std::min<uint32_t>((uint32_t)COLS, n_total - base);
            for (uint32_t c = 0; c < n_act; c++) {
                seq->npu_dma_wait(IT[c], MM2S, it_channel_0);
                seq->npu_dma_wait(IT[c], MM2S, it_channel_1);
            }
        };
        auto wait_s2mm = [&](uint32_t wave) {
            const uint32_t base = wave * (uint32_t)COLS;
            const uint32_t n_act = std::min<uint32_t>((uint32_t)COLS, n_total - base);
            for (uint32_t c = 0; c < n_act; c++) {
                seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
                seq->npu_dma_wait(IT[c], S2MM, it_channel_1);
            }
        };

        for (uint32_t w = 0; w < n_waves; w++) {
            if (w >= 2u) wait_s2mm(w - 2u);
            if (w >= 1u) wait_gu(w - 1u);

            const uint32_t base = w * (uint32_t)COLS;
            const uint32_t n_act = std::min<uint32_t>((uint32_t)COLS, n_total - base);
            const int db = (w & 1u) ? 10 : 6;  // double-buffered BDs: +0 DN0, +1 DN1, +2 Y0, +3 Y1

            for (uint32_t c = 0; c < n_act; c++) {
                const moe_job& job = *b[base + c];
                const uint32_t exp_base = job.w_base_word + job.expert_id * EXPERT_WORDS;
                const uint32_t gu0_lo = exp_base;                                    // q=0..3, b=0
                const uint32_t gu0_hi = exp_base + 64u * UNIT_WORDS;                 // q=4..7, b=0
                const uint32_t gu1_lo = exp_base + UNIT_WORDS;                       // q=0..3, b=1
                const uint32_t gu1_hi = exp_base + 64u * UNIT_WORDS + UNIT_WORDS;    // q=4..7, b=1
                const uint32_t dn0_off = exp_base + GU_HALF_WORDS;                   // ch0 down (64 linear blocks)
                const uint32_t dn1_off = exp_base + CHANNEL_WORDS + GU_HALF_WORDS;   // ch1 down (64 linear blocks)

                // IT MM2S 0 (4 BDs <= 4 queue depth): X, GU0_lo (32 iters), GU0_hi (32 iters, token), DN0
                seq->npu_dma_memcpy_nd(
                    4, 1, MM2S, IT[c], bd_0, it_channel_0,
                    {0, 0, 0, job.x_word_off}, {1, 1, 1, x_words}, {0, 0, 0, 1},
                    (int)PKT_IT_XE, 0, false, normal_cache);
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], bd_1, it_channel_0,
                    {0, 0, 0, gu0_lo}, {32u, 2u, 32u, 37u}, {2u * UNIT_WORDS, CHANNEL_WORDS, 37u, 1u},
                    (int)PKT_IT_QW0, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], bd_2, it_channel_0,
                    {0, 0, 0, gu0_hi}, {32u, 2u, 32u, 37u}, {2u * UNIT_WORDS, CHANNEL_WORDS, 37u, 1u},
                    (int)PKT_IT_QW0, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], npu_bd_id(db + 0), it_channel_0,
                    {0, 0, 0, dn0_off}, {1, 1, 1, DN_HALF_WORDS}, {0, 0, 0, 1},
                    (int)PKT_IT_QW0, 0, false, aggressive_cache);

                // IT MM2S 1 (3 BDs <= 4 queue depth): GU1_lo (32 iters), GU1_hi (32 iters, token), DN1
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], bd_3, it_channel_1,
                    {0, 0, 0, gu1_lo}, {32u, 2u, 32u, 37u}, {2u * UNIT_WORDS, CHANNEL_WORDS, 37u, 1u},
                    -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], bd_4, it_channel_1,
                    {0, 0, 0, gu1_hi}, {32u, 2u, 32u, 37u}, {2u * UNIT_WORDS, CHANNEL_WORDS, 37u, 1u},
                    -1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(
                    4, 2, MM2S, IT[c], npu_bd_id(db + 1), it_channel_1,
                    {0, 0, 0, dn1_off}, {1, 1, 1, DN_HALF_WORDS}, {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);

                // IT S2MM 0 & 1: Y0 (D 0..1023) and Y1 (D 1024..2047) linear [g 16][16*m16 rows][64 bf16]
                seq->npu_dma_memcpy_nd(
                    4, 0, S2MM, IT[c], npu_bd_id(db + 2), it_channel_0,
                    {0, 0, 0, job.y0_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1},
                    -1, 0, true);
                seq->npu_dma_memcpy_nd(
                    4, 0, S2MM, IT[c], npu_bd_id(db + 3), it_channel_1,
                    {0, 0, 0, job.y1_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1},
                    -1, 0, true);
            }
        }
        // Drain final waves' tokens before bucket exit / MemTile re-arm
        if (n_waves >= 2u) wait_s2mm(n_waves - 2u);
        if (n_waves >= 1u) {
            wait_gu(n_waves - 1u);
            wait_s2mm(n_waves - 1u);
        }
    }

    if (restore_max && cur_m16 != (uint32_t)M16_MAX) {
        emit_rearm_m16(seq, (uint32_t)M16_MAX);
        cur_m16 = (uint32_t)M16_MAX;
    }

    seq->cmds2seq();
}

// ---- bfp16ebs8 host packing (exact RNE, matches prefill_overlay/host/xbfp.hpp) ----

inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline void xbfp_block8_bf16(const uint16_t* src8, uint8_t* dst9) {
    uint32_t mx = 0;
    for (int i = 0; i < 8; i++) {
        const uint32_t e = (src8[i] >> 7) & 0xFFu;
        if (e > mx) mx = e;
    }
    auto mag = [&](int i, uint32_t m) -> uint32_t {
        const uint32_t e = (src8[i] >> 7) & 0xFFu;
        if (e == 0u) return 0u;
        const uint32_t a = 128u | (src8[i] & 0x7Fu);
        const uint32_t d = m - e + 1u;
        if (d > 9u) return 0u;
        const uint32_t q = a >> d;
        const uint32_t rem = a & ((1u << d) - 1u);
        const uint32_t half = 1u << (d - 1u);
        return q + (rem > half || (rem == half && (q & 1u)));
    };
    uint32_t q[8];
    bool over = false;
    for (int i = 0; i < 8; i++) {
        q[i] = mag(i, mx);
        over |= (q[i] == 128u && !(src8[i] & 0x8000u));
    }
    if (over) {
        mx++;
        for (int i = 0; i < 8; i++) q[i] = mag(i, mx);
    }
    dst9[0] = (uint8_t)mx;
    for (int i = 0; i < 8; i++) {
        dst9[1 + i] = (uint8_t)((src8[i] & 0x8000u) ? (0u - q[i]) : q[i]);
    }
}

// Pack `n_rows` bf16 rows (stride `D = 2048`) into one expert's X buffer (`9216 * m16` words = `36864 * m16` B).
// Rows >= n_rows (padding up to 16 * m16) are zero-filled.
// Layout: [X_e (4608*m16 w), X_o (4608*m16 w)]
//   X_e: [ks 0..7][m 0..m16-1][k8 0..31][r 0..7][9 B]
//   X_o: [ks 0..7][m 0..m16-1][k8 0..31][r 8..15][9 B]
inline void xbfp_pack_expert(
    const uint16_t* const* row_ptrs,
    uint32_t n_rows,
    uint32_t m16,
    uint8_t* dst) {
    static const uint16_t zero8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t half_bytes = (size_t)X_HALF_WORDS_PER_M16 * m16 * 4u;
    uint8_t* dst_e = dst;
    uint8_t* dst_o = dst + half_bytes;

    for (uint32_t ks = 0; ks < 8u; ks++) {
        for (uint32_t m = 0; m < m16; m++) {
            uint8_t* pe = dst_e + ((size_t)(ks * m16 + m) * 2304u);
            uint8_t* po = dst_o + ((size_t)(ks * m16 + m) * 2304u);
            for (uint32_t k8 = 0; k8 < 32u; k8++) {
                const uint32_t col = ks * 256u + k8 * 8u;
                for (uint32_t r = 0; r < 8u; r++) {
                    const uint32_t row_e = 16u * m + r;
                    const uint32_t row_o = 16u * m + 8u + r;
                    const uint16_t* se = (row_e < n_rows) ? (row_ptrs[row_e] + col) : zero8;
                    const uint16_t* so = (row_o < n_rows) ? (row_ptrs[row_o] + col) : zero8;
                    xbfp_block8_bf16(se, pe + (k8 * 8u + r) * 9u);
                    xbfp_block8_bf16(so, po + (k8 * 8u + r) * 9u);
                }
            }
        }
    }
}

// Unpack linear [g 16][16*m16 rows][64 bf16] Y0 and Y1 into out[row * 2048 + col].
inline void unpack_y_expert(
    const uint16_t* y0,
    const uint16_t* y1,
    uint32_t n_rows,
    uint32_t m16,
    uint16_t* out_row_major) {
    const size_t g_stride = (size_t)m16 * 1024u;
    for (uint32_t g = 0; g < 16u; g++) {
        const uint16_t* b0 = y0 + (size_t)g * g_stride;
        const uint16_t* b1 = y1 + (size_t)g * g_stride;
        for (uint32_t r = 0; r < n_rows; r++) {
            std::memcpy(out_row_major + (size_t)r * 2048u + g * 128u, b0 + (size_t)r * 64u, 64u * sizeof(uint16_t));
            std::memcpy(out_row_major + (size_t)r * 2048u + g * 128u + 64u, b1 + (size_t)r * 64u, 64u * sizeof(uint16_t));
        }
    }
}

}  // namespace q4m_moe
