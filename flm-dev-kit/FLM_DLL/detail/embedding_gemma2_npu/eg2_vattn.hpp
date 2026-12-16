// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
/// \file eg2_vattn.hpp
/// \brief host side of the embedding_gemma2 vision attention (FLM_Xclbin/Embedding_Gemma2/attention_vision: the
///        engine's copy of its host/seq_gen.hpp, keep in sync, plus the encoders): bidirectional attention over all
///        L_valid keys of one image, heads of 64, each head its own K / V, attention scale 1. One call per image; an
///        image's q, kv and o start at its bases in the shared buffers.
///          arg 0: o  bf16 [head][rows][64]
///          arg 1: q  q x log2(e), bfp16 [item][member 16][row tile lq / 8][dh tile 8][72]
///          arg 2: kv K bfp16 [head][Lk / 64][key quad 2][dh tile 8][4][72], then V^T
///                    [head][Lk / 64][dh tile pair 4][key tile 8][2][72]
///        Rows L_valid .. of q, K and V must be zero: the buffers start zeroed and the encoders write only real rows.
#include <immintrin.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include "typedef.hpp"
#include "npu_utils/npu_instr_utils.hpp"
#include "eg2_swa.hpp"

namespace eg2_vattn {

// RTP address (build/final/xclbins/rtp_addresses.txt of the unit; the same on every core): L_valid, blocks, rounds
static constexpr uint32_t rtp_address = 59392;

static constexpr int DH = 64;
static constexpr int KBLK = 64;                                   // keys per K / V^T piece
static constexpr int LQ = 64;                                     // query rows per core of the package's build
static constexpr uint32_t row_bytes = DH * 9 / 8;                 // one row of 64 as bfp16
static constexpr uint32_t piece_bytes = KBLK * row_bytes;
static constexpr float log2e = 1.44269504088896341f;              // q's scale: the kernel's softmax is exp2

struct shape {
    int L_valid, heads, lq;
    int Lk;          // keys streamed: L_valid padded to 64
    int chunk;       // rows of an item: 16 lq
    int chunks;      // items per head
    int rows;        // rows of a head in o: chunks x chunk
    int items;
    uint32_t q_item_bytes, kv_head_bytes;
};

/// where an image's operands start: o in bf16 elements, q and kv in bytes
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

/// 16 floats -> bfp16 blocks 0 .. 7 at b0, 8 .. 15 at b1
inline void enc16_bf(uint8_t* b0, uint8_t* b1, const uint16_t* x, float scale) {
    const __m512 v = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)x)), 16));
    eg2_swa::enc16(b0, b1, _mm512_mul_ps(v, _mm512_set1_ps(scale)));
}

/// q row t of head h (64 bf16 at x)
inline void encode_q(uint8_t* q, const shape& s, int t, int h, const uint16_t* x) {
    const int c = t / s.chunk, member = (t % s.chunk) / s.lq, i = t % s.lq;
    uint8_t* p = q + (size_t)(h * s.chunks + c) * s.q_item_bytes + (size_t)member * (s.q_item_bytes / 16) + (size_t)(i / 8) * 8 * 72 + (i % 8) * 9;
    for (int kb = 0; kb < DH / 8; kb += 2) enc16_bf(p + kb * 72, p + (kb + 1) * 72, x + kb * 8, log2e);
}

/// K row t of head h (64 bf16 at x): dh tile kb in tile ((t % 64) / 32 x 8 + kb) x 4 + ((t % 64) / 8) % 4
inline void encode_k(uint8_t* kv, const shape& s, int t, int h, const uint16_t* x) {
    const int tt = t % KBLK;
    uint8_t* p = kv + (size_t)h * s.kv_head_bytes + (size_t)(t / KBLK) * piece_bytes + (size_t)((tt / 32) * 32 + (tt / 8) % 4) * 72 + (t % 8) * 9;
    for (int kb = 0; kb < DH / 8; kb += 2) enc16_bf(p + kb * 4 * 72, p + (kb + 1) * 4 * 72, x + kb * 8, 1.0f);
}

/// V^T of keys t0 .. t0 + 7 (t0 % 8 == 0) of head h: rows[j] the 64 floats of key t0 + j (nullptr: zero); dh column d
/// of the key tile in tile ((d / 16) x 8 + (t0 % 64) / 8) x 2 + (d / 8) % 2, row d % 8
inline void encode_vt(uint8_t* kv, const shape& s, int t0, int h, const float* const rows[8]) {
    __m512 c[8];   // dh columns d0 + 2 k, d0 + 2 k + 1 x 8 keys
    uint8_t* base = kv + (size_t)(s.heads + h) * s.kv_head_bytes + (size_t)(t0 / KBLK) * piece_bytes + (size_t)((t0 % KBLK) / 8) * 2 * 72;
    for (int d0 = 0; d0 < DH; d0 += 16) {
        eg2_swa::transpose8x16(rows, d0, c);
        uint8_t* p = base + (size_t)(d0 / 16) * 16 * 72;
        for (int i = 0; i < 16; i += 2) {
            const int d = d0 + i;
            uint8_t* b = p + (size_t)((d / 8) % 2) * 72 + (d % 8) * 9;
            eg2_swa::enc16(b, b + 9, c[i / 2]);
        }
    }
}

// The sequence of one image (one call): its rows c chunk + j lq .. of head h are member j of item (h, c); item i goes to
// group i % 2 in round i / 2 and memtile 4 g + j returns the rows of members 4 j .. 4 j + 3.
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
