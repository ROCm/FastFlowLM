// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// qwen4_moe_moe16.hpp : Host sequence builder for Qwen4/moe_prefill (16-channel dedicated Q4_K routed MoE).
//
// Buffer arguments for xrt::run:
//   arg 0: Y  (bf16 output, two pair halves per job: Y0 [D 0..1023], Y1 [D 1024..2047])
//   arg 1: X  (bfp16ebs8 activations, per job: [X_e (4608*M16 w), X_o (4608*M16 w)])
//   arg 2: GU (Q4_K gate/up weights, zero-copy P.gu layout)
//   arg 3: DN (Q4_K down weights, zero-copy P.dn layout)
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "npu_utils/npu_utils.hpp"

namespace q4m_moe16 {

constexpr int COLS = 8;
constexpr int ROWS = 4;
constexpr uint32_t RTP_ADDR = 54656u;
constexpr int RTP_N_EXP = 0;
constexpr int RTP_M16 = 1;
constexpr uint32_t GO_LOCK_REG = 0x1F000u + 16u * 11u;
constexpr int M16_MAX = 10;
constexpr uint32_t MT_H_E_OFF = 92160u;

constexpr int MT_L_XE_PROD = 0;
constexpr int MT_L_XE_CONS = 1;
constexpr int MT_L_HE_READY = 2;
constexpr int MT_L_XO_PROD = 3;
constexpr int MT_L_XO_CONS = 4;
constexpr int MT_L_HO_READY = 5;
constexpr int MT_L_ZERO = 6;
constexpr uint32_t PKT_IT_XE = 0u;
constexpr uint32_t PKT_IT_QW0 = 1u;

constexpr uint32_t UNIT_BYTES = 4736u;
constexpr uint32_t UNIT_WORDS = UNIT_BYTES / 4u;               // 1184 words
constexpr uint32_t GU_HALF_UNITS = 128u;                       // 8 q x 8 ks x 2 (gate, up)
constexpr uint32_t DN_HALF_UNITS = 64u;                        // 16 g x 2 ks x 2 (b0, b1)
constexpr uint32_t GU_HALF_WORDS = GU_HALF_UNITS * UNIT_WORDS; // 151,552 words
constexpr uint32_t DN_HALF_WORDS = DN_HALF_UNITS * UNIT_WORDS; //  75,776 words
constexpr uint32_t X_HALF_WORDS_PER_M16 = 4608u;               // 8 ks x 32 k8 x 18 w
constexpr uint32_t X_WORDS_PER_M16 = 9216u;                    // X_e + X_o
constexpr uint32_t Y_PAIR_WORDS_PER_M16 = 8192u;               // 16 g x 512 w (1024 bf16)

constexpr uint32_t MT_BD_BASE = 0xA0000u;
constexpr uint32_t MT_BD_STRIDE = 0x20u;
constexpr uint32_t MT_LOCK_BASE = 0xC0000u;
constexpr uint32_t MT_LOCK_STRIDE = 0x10u;
constexpr uint32_t DMA_CTRL_RESET = 0x2u;

struct mt_ch_desc {
    uint32_t ctrl;
    uint32_t start_bd;
};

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

inline uint32_t mt_bd_word(uint32_t bd, uint32_t w) { return MT_BD_BASE + MT_BD_STRIDE * bd + 4u * w; }
inline uint32_t mt_lock_addr(uint32_t id) { return MT_LOCK_BASE + MT_LOCK_STRIDE * id; }

inline void emit_rearm_m16(npu_sequence* seq, uint32_t m16) {
    if (m16 < 2u || m16 > (uint32_t)M16_MAX || (m16 & 1u) != 0u) {
        throw std::runtime_error("q4m_moe16: M16 must be even in {2, 4, 6, 8}");
    }
    const uint32_t x_len = X_HALF_WORDS_PER_M16 * m16;
    const uint32_t h_half = 576u * m16;
    const uint32_t h_full = 1152u * m16;
    const uint32_t h_d2 = (m16 << 17) | 0x23fu;

    for (uint32_t col = 0; col < (uint32_t)COLS; col++) {
        const npu_tiles mt = get_tile(1, col);
        for (const auto& ch : MT_CHANNELS) seq->rtp_write(mt, ch.ctrl, DMA_CTRL_RESET);
        for (const auto& lk : MT_LOCKS) {
            seq->rtp_write(mt, mt_lock_addr(lk.id), 63u);
            seq->rtp_write(mt, mt_lock_addr(lk.id), lk.val);
        }
        seq->rtp_write(mt, mt_bd_word(0u, 0u), x_len);
        seq->rtp_write(mt, mt_bd_word(1u, 0u), x_len);
        seq->rtp_write(mt, mt_bd_word(2u, 0u), h_full);
        seq->rtp_write(mt, mt_bd_word(2u, 4u), h_d2);
        seq->rtp_write(mt, mt_bd_word(3u, 0u), h_full);
        seq->rtp_write(mt, mt_bd_word(3u, 1u), (0x003a0000u + MT_H_E_OFF) + h_half);
        seq->rtp_write(mt, mt_bd_word(3u, 4u), h_d2);
        seq->rtp_write(mt, mt_bd_word(4u, 0u), 0x81000000u | x_len);
        seq->rtp_write(mt, mt_bd_word(6u, 0u), 0x81800000u | (h_full - 1152u));
        for (uint32_t bd = 7u; bd <= 21u; bd++) seq->rtp_write(mt, mt_bd_word(bd, 0u), 0x81800000u | h_full);
        seq->rtp_write(mt, mt_bd_word(24u, 0u), 0x82000000u | x_len);
        for (uint32_t bd = 25u; bd <= 40u; bd++) seq->rtp_write(mt, mt_bd_word(bd, 0u), 0x82800000u | h_full);
        for (const auto& ch : MT_CHANNELS) {
            seq->rtp_write(mt, ch.ctrl, 0u);
            seq->rtp_write(mt, ch.ctrl + 4u, ch.start_bd);
        }
    }
}

struct moe_job {
    uint32_t expert_id = 0;
    uint32_t m16 = 2;
    uint32_t x_word_off = 0;
    uint32_t y0_word_off = 0;
    uint32_t y1_word_off = 0;
};

inline void gen_moe_seq(npu_sequence* seq, const std::vector<moe_job>& jobs, uint32_t& cur_m16, bool restore_max = false) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    seq->clear_cmds();
    if (jobs.empty()) {
        seq->cmds2seq();
        return;
    }

    std::array<std::vector<const moe_job*>, M16_MAX + 1> buckets;
    for (const auto& j : jobs) {
        if (j.m16 < 2u || j.m16 > (uint32_t)M16_MAX || (j.m16 & 1u) != 0u) {
            throw std::runtime_error("q4m_moe16: job m16 must be even in {2, 4, 6, 8}");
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

        std::array<uint32_t, COLS> col_n{};
        for (uint32_t c = 0; c < (uint32_t)COLS; c++) {
            if (c < n_total) col_n[c] = (n_total - 1u - c) / (uint32_t)COLS + 1u;
        }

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
            for (uint32_t r = 0; r < (uint32_t)ROWS; r++) seq->rtp_write(get_tile(r + 2u, c), GO_LOCK_REG, 1u);
        }

        const uint32_t x_words = X_WORDS_PER_M16 * m16;
        const uint32_t y_words = Y_PAIR_WORDS_PER_M16 * m16;

        auto wait_gu0 = [&](uint32_t wave) {
            const uint32_t base = wave * (uint32_t)COLS;
            const uint32_t n_act = std::min<uint32_t>((uint32_t)COLS, n_total - base);
            for (uint32_t c = 0; c < n_act; c++) seq->npu_dma_wait(IT[c], MM2S, it_channel_0);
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
            if (w >= 1u) wait_gu0(w - 1u);

            const uint32_t base = w * (uint32_t)COLS;
            const uint32_t n_act = std::min<uint32_t>((uint32_t)COLS, n_total - base);
            const int bd_off = (w & 1u) ? 8 : 0;

            for (uint32_t c = 0; c < n_act; c++) {
                const moe_job& job = *b[base + c];
                const uint32_t gu0_off = (2u * job.expert_id + 0u) * GU_HALF_WORDS;
                const uint32_t gu1_off = (2u * job.expert_id + 1u) * GU_HALF_WORDS;
                const uint32_t dn0_off = (2u * job.expert_id + 0u) * DN_HALF_WORDS;
                const uint32_t dn1_off = (2u * job.expert_id + 1u) * DN_HALF_WORDS;

                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[c], npu_bd_id(bd_off + 0), it_channel_0,
                                       {0, 0, 0, job.x_word_off}, {1, 1, 1, x_words}, {0, 0, 0, 1},
                                       (int)PKT_IT_XE, 0, false, normal_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], npu_bd_id(bd_off + 1), it_channel_0,
                                       {0, 0, 0, gu0_off}, {1, 1, 1, GU_HALF_WORDS}, {0, 0, 0, 1},
                                       (int)PKT_IT_QW0, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 3, MM2S, IT[c], npu_bd_id(bd_off + 2), it_channel_0,
                                       {0, 0, 0, dn0_off}, {1, 1, 1, DN_HALF_WORDS}, {0, 0, 0, 1},
                                       (int)PKT_IT_QW0, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 2, MM2S, IT[c], npu_bd_id(bd_off + 3), it_channel_1,
                                       {0, 0, 0, gu1_off}, {1, 1, 1, GU_HALF_WORDS}, {0, 0, 0, 1},
                                       -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 3, MM2S, IT[c], npu_bd_id(bd_off + 4), it_channel_1,
                                       {0, 0, 0, dn1_off}, {1, 1, 1, DN_HALF_WORDS}, {0, 0, 0, 1},
                                       -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], npu_bd_id(bd_off + 5), it_channel_0,
                                       {0, 0, 0, job.y0_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1},
                                       -1, 0, true);
                seq->npu_dma_memcpy_nd(4, 0, S2MM, IT[c], npu_bd_id(bd_off + 6), it_channel_1,
                                       {0, 0, 0, job.y1_word_off}, {1, 1, 1, y_words}, {0, 0, 0, 1},
                                       -1, 0, true);
            }
        }
        if (n_waves >= 2u) wait_s2mm(n_waves - 2u);
        if (n_waves >= 1u) {
            wait_gu0(n_waves - 1u);
            wait_s2mm(n_waves - 1u);
        }
    }

    if (restore_max && cur_m16 != (uint32_t)M16_MAX) {
        emit_rearm_m16(seq, (uint32_t)M16_MAX);
        cur_m16 = (uint32_t)M16_MAX;
    }

    seq->cmds2seq();
}

}  // namespace q4m_moe16
