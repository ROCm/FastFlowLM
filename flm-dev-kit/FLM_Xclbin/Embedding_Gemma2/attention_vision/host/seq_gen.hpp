// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include <algorithm>
#include <cassert>
#include "npu_utils/npu_utils.hpp"

// embedding_gemma2 vision tower: bidirectional attention over all L_valid keys, heads of 64, each head its own K / V.
// A core takes lq query rows of one head per round; the 16 cores of group g (columns 4 g .. 4 g + 3) take one item, 16 lq
// rows (a chunk) of one head, and stream from shim 4 g + 3: channel 0 carries the item's q for members 0-7 and then the
// head's K, channel 1 the q of members 8-15 and then its V^T. Item i (head i / chunks, chunk i % chunks) goes to group
// i % 2 in round i / 2. Memtile 4 g + j returns the rows of members 4 j .. 4 j + 3.
// The engine keeps a copy of this (FLM_DLL/detail/embedding_gemma2_npu/eg2_vattn.hpp); keep the two in sync.
// RTP address: after a rebuild, re-read it from build/<MODEL_TYPE>/xclbins/rtp_addresses.txt
namespace eg2_vattn {

static constexpr uint32_t rtp_address = 59392;

static constexpr int DH = 64;
static constexpr int KBLK = 64;                                   // keys per K / V^T piece
static constexpr uint32_t row_bytes = DH * 9 / 8;                 // one row of 64 as bfp16
static constexpr uint32_t piece_bytes = KBLK * row_bytes;

struct shape {
    int L_valid, heads, lq;
    int Lk;          // keys streamed: L_valid padded to 64
    int chunk;       // rows of an item: 16 lq
    int chunks;      // items per head
    int rows;        // rows of a head in o: chunks x chunk
    int items;
    uint32_t q_item_bytes, kv_head_bytes;
};

// where an image's operands start: o in bf16 elements, q and kv in bytes
struct bases {
    size_t o = 0, q = 0, kv = 0;
};

inline shape make_shape(int L_valid, int heads, int lq) {
    assert(L_valid > 0 && (lq == 16 || lq == 32 || lq == 64));
    shape s;
    s.L_valid = L_valid;
    s.heads = heads;
    s.lq = lq;
    s.Lk = (L_valid + KBLK - 1) / KBLK * KBLK;
    s.chunk = 16 * lq;
    s.chunks = (L_valid + s.chunk - 1) / s.chunk;
    s.rows = s.chunks * s.chunk;
    s.items = heads * s.chunks;
    s.q_item_bytes = (uint32_t)16 * lq * row_bytes;
    s.kv_head_bytes = (uint32_t)s.Lk * row_bytes;
    return s;
}

// buffer sizes: o bf16 elements, q bytes, kv bytes
inline size_t o_elems(const shape& s) { return (size_t)s.heads * s.rows * DH; }
inline size_t q_size(const shape& s) { return (size_t)s.items * s.q_item_bytes; }
inline size_t kv_size(const shape& s) { return (size_t)2 * s.heads * s.kv_head_bytes; }

// arg 0: o bf16 [head][rows][64]
// arg 1: q x log2(e), bfp16 [item][member 16][row tile lq / 8][dh block 8][72]: member j of item (h, c) holds rows
//        c chunk + j lq .. + lq - 1 of head h; a tile row is 8 dh of one query row
// arg 2: K bfp16 [head][Lk / 64][key quad 2][dh block 8][4][72] (a tile row: 8 dh of one key), then
//        V^T [head][Lk / 64][dh tile pair 4][key tile 8][2][72] (a tile row: 8 keys of one dh column)
// Rows from L_valid of q, K and V are zero.
inline void gen_vattn_seq(npu_sequence* seq, const shape& s, const bases& b = bases()) {
    npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    const int rounds = (s.items + 1) / 2;
    const uint32_t blocks = s.Lk / KBLK;
    seq->clear_cmds();

    for (int row = 2; row < 6; row++){
        for (int col = 0; col < 8; col++){
            const npu_tiles tile = get_tile(row, col);
            const int g = col / 4;
            seq->rtp_write(tile, rtp_address, s.L_valid);
            seq->rtp_write(tile, rtp_address + 4, blocks);
            seq->rtp_write(tile, rtp_address + 8, (s.items - g + 1) / 2);
        }
    }

    auto has = [&](int round, int g) { return round >= 0 && round * 2 + g < s.items; };
    for (int round = 0; round < rounds; round++){
        const int bd_offset = (round % 2) * 8;
        for (int g = 0; g < 2; g++){
            if (!has(round, g)) continue;
            const int item = round * 2 + g, h = item / s.chunks, c = item % s.chunks;
            for (int j = 0; j < 4; j++){
                const size_t o_offset = b.o + ((size_t)h * s.rows + (size_t)c * s.chunk + (size_t)j * 4 * s.lq) * DH;
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[4 * g + j],
                    (npu_bd_id)(bd_offset + 0), it_channel_0,
                    {0, 0, 0, (uint32_t)o_offset},
                    {1, 1, (uint32_t)(4 * s.lq), (uint32_t)DH},
                    {0, 0, (uint32_t)DH, 1},
                    -1, 0, true
                );
            }
            for (int port = 0; port < 2; port++){
                const uint32_t q_offset = (uint32_t)(b.q + (size_t)item * s.q_item_bytes + port * s.q_item_bytes / 2);
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[4 * g + 3],
                    (npu_bd_id)(bd_offset + 1 + 2 * port), port == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, q_offset},
                    {1, 1, s.q_item_bytes / 2 / 512, 512},
                    {0, 0, 512, 1},
                    -1, 0, false
                );
                // port 0: the head's K, port 1: its V^T, a 64-key piece at a time
                seq->npu_dma_memcpy_nd(
                    1, 2,
                    MM2S, IT[4 * g + 3],
                    (npu_bd_id)(bd_offset + 2 + 2 * port), port == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)(b.kv + (size_t)(port * s.heads + h) * s.kv_head_bytes)},
                    {1, blocks, piece_bytes / 512, 512},
                    {0, piece_bytes, 512, 1},
                    -1, 0, false
                );
            }
        }
        for (int g = 0; g < 2; g++){
            if (!has(round - 1, g)) continue;
            for (int j = 0; j < 4; j++) seq->npu_dma_wait(IT[4 * g + j], S2MM, it_channel_0);
        }
    }
    for (int g = 0; g < 2; g++){
        if (!has(rounds - 1, g)) continue;
        for (int j = 0; j < 4; j++) seq->npu_dma_wait(IT[4 * g + j], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

}  // namespace eg2_vattn
