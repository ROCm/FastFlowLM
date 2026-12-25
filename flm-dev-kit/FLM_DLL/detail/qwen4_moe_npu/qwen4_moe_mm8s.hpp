// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// qwen4_moe_mm8s.hpp : Host sequence builder for SHARE_Q8_0 (dequant_mm_bfp16_acc16_512x1024, MODEL_TYPE=SHARE_Q8_0)
//                      reading Qwen4's decode Q8_0 weight buffers zero-copy and sx-packed bfp16 activations.
//
// Buffer arguments for xrt::run:
//   arg 0: Y (bf16 [rows][y_pitch], rows a multiple of 512)
//   arg 1: X (bfp16ebs8 in pack_sx layout: [ks][G8][kt 32][r 8][9 B], G8 = x_groups = rows / 8)
//   arg 2: W (Qwen4 decode Q8_0 round buffer, streamed via ov::sx_w_dma)
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "npu_utils/npu_utils.hpp"
#include "qwen4_moe_overlay.hpp"

namespace q4m_mm8s {

static constexpr uint32_t K_DIV_K_ADDR = 5376u;
static constexpr uint32_t ACT_ADDR     = 5440u;
static constexpr uint32_t ROUND_M      = 512u;
static constexpr uint32_t ROUND_N      = 1024u;
static constexpr uint32_t K_SLICE      = 256u;
static constexpr uint32_t TILE_BYTES   = 72u;
static constexpr uint32_t SX_CHUNK_W   = 32u * TILE_BYTES / 4u;  // 576 words (2304 B)
static constexpr uint32_t KH_WORDS     = 16u * TILE_BYTES / 4u;  // 288 words (1152 B)

inline void gen_mm8s_seq(
    npu_sequence* seq,
    const q4m_overlay::sx_job& job,
    uint32_t K,
    int act = 0) {
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const q4m_overlay::dq_weights& w = job.w;
    if (w.fmt != q4m_overlay::DQ_FMT_Q8 || (w.S != 1 && w.S != 2) || (8u % w.nb != 0u) ||
        (K % (K_SLICE * w.S) != 0u) || w.nc != K / w.S / K_SLICE || job.rows == 0u || (job.rows % ROUND_M != 0u)) {
        throw std::runtime_error("q4m_mm8s: invalid shape for SHARE_Q8_0");
    }
    const uint32_t units   = 16u / w.S * w.G * w.nb;
    const uint32_t passes  = (w.U + 63u) / 64u;
    const uint32_t ks      = K / w.S / K_SLICE;
    const uint32_t vpasses = w.S * passes;
    const uint32_t rounds_m = job.rows / ROUND_M;
    const uint32_t G8      = job.x_groups;

    if (job.y_pitch < vpasses * ROUND_N) throw std::runtime_error("q4m_mm8s: y_pitch too small");
    if ((size_t)G8 * SX_CHUNK_W >= (1u << 20)) throw std::runtime_error("q4m_mm8s: x slice stride out of range");

    seq->clear_cmds();
    for (int row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), K_DIV_K_ADDR, ks);
            seq->rtp_write(get_tile(row, col), ACT_ADDR, (uint32_t)act);
        }
    }

    uint32_t round = 0;
    for (uint32_t jj = 0; jj < vpasses; jj++) {
        const uint32_t s = jj / passes;
        const uint32_t j = jj % passes;
        q4m_overlay::dq_weights ws = w;
        ws.base = w.base + (size_t)s * (16u / w.S) * w.w_ch;
        const size_t x_off_w = (job.x_off + (size_t)s * ks * G8 * q4m_overlay::SX_CHUNK) / 4u;

        for (uint32_t rm = 0; rm < rounds_m; rm++, round++) {
            const uint32_t bd_off = (round & 1u) * 8u;
            const npu_bd_id y_bd = npu_bd_id(0u + bd_off);
            const npu_bd_id x_bd = npu_bd_id(1u + bd_off);
            const npu_bd_id w_bd = npu_bd_id(2u + bd_off);

            for (uint32_t c = 0; c < 8u; c++) {
                const uint32_t u0 = 64u * j + 8u * c;
                const q4m_overlay::w_dma d = q4m_overlay::sx_w_dma(ws, u0 + 8u <= units ? u0 : 0u);
                seq->npu_dma_memcpy_nd(sizeof(char), 2, MM2S, IT[c], w_bd, it_channel_1,
                                       {0, 0, 0, (uint32_t)d.off},
                                       {d.size[0], d.size[1], d.size[2], d.size[3]},
                                       {d.stride[0], d.stride[1], d.stride[2], d.stride[3]},
                                       -1, 0, false, aggressive_cache);

                const uint32_t row  = job.row + ROUND_M * rm + 256u * (c & 1u);
                const uint32_t ycol = ROUND_N * jj + 256u * (c >> 1);
                seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[c], y_bd, it_channel_0,
                                       {0, 0, 0, (uint32_t)(job.y_off + (size_t)row * job.y_pitch + ycol)},
                                       {1, 1, 256, 256}, {0, 0, job.y_pitch, 1}, -1, 0, true);
            }

            for (uint32_t i = 0; i < 4u; i++) {
                const uint32_t x_word = (uint32_t)x_off_w + (job.row / 8u + 64u * rm + 32u * (i >> 1)) * SX_CHUNK_W +
                                        (i & 1u) * KH_WORDS;
                seq->npu_dma_memcpy_nd(4, 1, MM2S, IT[2u * i], x_bd, it_channel_0,
                                       {0, 0, 0, x_word},
                                       {1, ks, 32, KH_WORDS},
                                       {0, G8 * SX_CHUNK_W, SX_CHUNK_W, 1});
            }

            if (round > 0u) {
                for (uint32_t c = 0; c < 8u; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
            }
        }
    }

    if (round > 0u) {
        for (uint32_t c = 0; c < 8u; c++) seq->npu_dma_wait(IT[c], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace q4m_mm8s
