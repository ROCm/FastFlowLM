// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_attn_seq.hpp
/// \brief Run-time sequence of the Cohere Transcribe 2 Nano encoder attention (attn.xclbin of this folder). An engine includes it.
///
/// A copy of FLM_Xclbin/cohere_asr/attention/host/seq_gen.hpp (engines include no dev-kit test headers); keep the two in step.
///
/// o[t][h] = softmax_j(q[t][h] . k[j][h] / sqrt(96)) . v[j][h] over the n valid keys, 8 heads x 96, bf16 in and out.
/// Run arguments: (o, q, k, v), each a bf16 buffer of rows; head h of a row sits at column offset + 96 h. The four may be
/// the same buffer object at different column offsets (the engine's [q | k | v] rows: pitch 2304, offsets 0, 768, 1536).
///   q, o: ceil512(n) rows are read / written (q rows at or past n: any finite values; their o rows are meaningless)
///   k, v: ceil128(n) rows are read; rows at or past n must be finite and small (zero): they get no weight, but the cores
///         multiply block float, where a huge padding v costs the valid rows of its 8-row block their mantissa bits
#pragma once
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_attn {

constexpr int DH = 96;
constexpr int HEADS = 8;
constexpr int D = DH * HEADS;
constexpr int ROUND_ROWS = 512;   ///< query rows of one round: 8 cores x 64 rows per head

struct operand_t {
    uint32_t pitch = D;   ///< bf16 elements between rows
    uint32_t offset = 0;  ///< bf16 elements before head 0 of row 0
};

struct call_t {
    uint32_t n = 0;       ///< valid tokens (queries and keys)
    int rtp_address = 0;  ///< L_attn_core_* in the build's rtp_addresses.txt
    operand_t q, k, v, o;
};

inline uint32_t padded_rows(uint32_t n) { return (n + ROUND_ROWS - 1) / ROUND_ROWS * ROUND_ROWS; }

/// A pass runs 4 heads, one per pair of columns; a round of a pass takes 512 query rows against every key chunk.
inline void gen_attn_seq(npu_sequence* seq, const call_t& c) {
    const npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    constexpr uint32_t lq = 64;
    const uint32_t L = padded_rows(c.n);

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, c.rtp_address, L);
            seq->rtp_write(tile, c.rtp_address + 4, c.n);
        }

    const uint32_t rounds = L / ROUND_ROWS;
    const uint32_t kv_chunks = (c.n + 127) / 128;   // the kernel consumes exactly these per round

    for (int pass = 0; pass < HEADS / 4; pass++) {
        for (uint32_t round = 0; round < rounds; round++) {
            const int bd = (round % 2) * 8;
            for (int cu = 0; cu < 4; cu++) {
                const uint32_t head = (uint32_t)(pass * 4 + cu) * DH;
                const uint32_t row0 = round * ROUND_ROWS;
                for (uint32_t col = 0; col < 2; col++)   // o: each column of the pair returns 256 rows
                    seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0,
                                           {0, 0, 0, c.o.offset + head + (row0 + col * 4 * lq) * c.o.pitch},
                                           {1, 1, 4 * lq, (uint32_t)DH}, {0, 0, c.o.pitch, 1}, -1, 0, true);
                for (uint32_t half = 0; half < 2; half++)   // q: two 256-row halves on the two channels of the even shim
                    seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[cu][0], (npu_bd_id)(bd + 1 + half), half ? it_channel_1 : it_channel_0,
                                           {0, 0, 0, c.q.offset + head + (row0 + half * 4 * lq) * c.q.pitch},
                                           {1, 1, 4 * lq, (uint32_t)DH}, {0, 0, c.q.pitch, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[cu][1], (npu_bd_id)(bd + 3), it_channel_0,
                                       {0, 0, 0, c.k.offset + head},
                                       {1, kv_chunks, 128, (uint32_t)DH}, {0, 128 * c.k.pitch, c.k.pitch, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(2, 3, MM2S, IT[cu][1], (npu_bd_id)(bd + 4), it_channel_1,
                                       {0, 0, 0, c.v.offset + head},
                                       {1, kv_chunks, 128, (uint32_t)DH}, {0, 128 * c.v.pitch, c.v.pitch, 1}, -1, 0, false);
            }
            if (round > 0)
                for (int cu = 0; cu < 4; cu++)
                    for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
        for (int cu = 0; cu < 4; cu++)
            for (int col = 0; col < 2; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace cohere_asr_attn
