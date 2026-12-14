// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_dec_rows_seq.hpp
/// \brief Run-time sequences of the Cohere Transcribe 2 Nano decoder row operations (FLM_Xclbin/cohere_asr/dec_rows, whose host/seq_gen.hpp this is a copy of):
///        what a batched decoding step does between its matrix products, one row per decoding slot, d = 1024, bf16.
///
///   swiglu    y = rbf(rbf(a sigmoid(a)) b)                    a: gate, b: up, 3 chunks of 1024 per row
///   qknorm    y = RoPE(RMSNorm_128(q) q_w) (8 heads), y2 = [RoPE(RMSNorm_128(k_i) k_w) | v_i] (4 kv heads)
///             input row [q 1024 | k0 v0 k1 v1 k2 v2 k3 v3]: stack the q | k | v product's weight rows in that order
///   resnorm   y = rbf(a + s b), y2 = RMSNorm_1024(y) w        (has_branch = false: the norm alone)
///   attn      per slot, one query against that slot's keys / values: y = softmax(q K^T / sqrt(128)) V per head
///   argmax    per slot the first index of the largest of 16384 logits, as an int32 in the first two slots of its row
/// Run arguments: (out, in, p0, p1). p0, p1 feed the parameter block (3 rows of 1024): see each operation.
/// B <= 64 rows (attn: 2 slots per column and call; more slots are more calls, their offsets moved); column c of the
/// `columns` the design has takes rows [c seg, c seg + seg), seg = ceil(B / columns).
#pragma once
#include <algorithm>
#include <cstring>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_dec_rows {

constexpr int D = 1024, HD = 128, FF = 3072, VOCAB = 16384;
constexpr int W_SLOTS = 3 * D;
constexpr uint32_t MAX_B = 64, MAX_ATTN_B = 16, MAX_KEYS = 512;   // attn: 2 slots per column and call

enum mode_t : uint32_t { GATE = 1, QKNORM = 2, RESNORM = 3, ATTN = 4, ARGMAX = 5 };

struct call_t {
    mode_t mode = RESNORM;
    uint32_t B = 0;            ///< rows (decoding slots)
    int arg_out = 0, arg_in = 1, arg_p0 = 2, arg_p1 = 3;   ///< the run arguments (out, in, p0, p1) are (a sequence of several calls may order them otherwise)
    uint32_t columns = 8, first_column = 0;   ///< the array columns the design has dec_rows on (../dec_one: 4 from column 4)
    /// The design's columns share one parameter stream (dec_rows_memtile(shared = ...)): the blocks of all `columns` columns
    /// are read in one go, so they must be readable for every column, with or without rows: the QK norm's weights as
    /// `columns` rows from p0_offset (the same row again), the norm's weight at p0_offset + 2048 c, 2 `columns` query rows.
    bool shared_params = false;
    int rtp_address = 0;       ///< rtp_dec_rows_* in the build's rtp_addresses.txt
    // input rows (bf16 elements): part a of row r at a_offset + r in_pitch (+ 1024 j for chunk j), part b at b_offset likewise
    uint32_t in_pitch = 2 * D, a_offset = 0, b_offset = D;
    // output rows: y of row r at y_offset + r out_pitch, y2 at y2_offset > y_offset
    uint32_t out_pitch = D, y_offset = 0, y2_offset = D;
    uint32_t p0_offset = 0, p1_offset = 0;   ///< first element read from p0 / p1
    // GATE: SwiGLU over 3 chunks (in: [gate 3072 | up 3072] at a / b, out 3072)
    // QKNORM: p0: [q_w 128 | k_w 128] (1024 read; the block's row 2); p1: [cos 64 | sin 64] per row, row r at p1_offset + 128 r (2048 read from the
    // column's first row)
    bool rope = true, q_only = false;
    // RESNORM: p0: the norm weight [1024] (3072 read)
    float s = 1.0f;
    bool has_branch = true, emit_x = true;
    float eps = 2.44140625e-10f;
    // ATTN: p0: the query rows, row r at p0_offset + r q_pitch; p1: per row two int32 [first, count], the rows of its window
    // that count, row r at p1_offset + 4 r. in: row j of slot r at k_offset + r slot_pitch + j kv_pitch for the keys and at
    // v_offset + ... for the values; rows[r] rows are read (even, <= 512; rows past the window's count must be readable).
    // self-attention rows are [k0 v0 k1 v1 k2 v2 k3 v3] (k_offset = v_offset), cross-attention rows 8 heads of K, then of V
    bool cross = false;
    uint32_t q_pitch = D, k_offset = 0, v_offset = 0, slot_pitch = 0, kv_pitch = 0;
    uint32_t rows[MAX_ATTN_B] = {};
    // by_slot: row r's keys / values are those of slot slot[r] (at k_offset + slot[r] slot_pitch ...), not of slot r: the
    // cross-attention's rows in a ring of encoded chunks
    bool by_slot = false;
    uint32_t slot[MAX_ATTN_B] = {};
    // ARGMAX: in: the logits' columns 0-8191 of row r at a_offset + 8192 r, columns 8192-16383 at b_offset + 8192 r
};

inline uint32_t seg_rows(uint32_t B, uint32_t columns = 8) { return (B + columns - 1) / columns; }

/// first / last: several calls can make one sequence (one run): first clears it, last closes it. Their arguments are
/// then the same buffers: see call_t::arg_out / arg_in / arg_p0 / arg_p1.
inline void gen_seq(npu_sequence* seq, const call_t& c, bool first = true, bool last = true) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int CT_lock_address_base = 0x1F000;
    constexpr int CT_rtp_sync_lock_id = 6;
    const uint32_t B = c.B, seg = seg_rows(B, c.columns), cols = (B + seg - 1) / seg;
    uint32_t flags = 0;
    if (c.mode == GATE) flags = 1;
    else if (c.mode == QKNORM) flags = (c.rope ? 0 : 1) | (c.q_only ? 2 : 0);
    else if (c.mode == RESNORM) flags = (c.has_branch ? 1 : 0) | (c.emit_x ? 2 : 0);
    else if (c.mode == ATTN) flags = c.cross ? 1 : 0;
    uint32_t s_bits, eps_bits;
    std::memcpy(&s_bits, &c.s, 4);
    std::memcpy(&eps_bits, &c.eps, 4);
    const uint32_t part = c.b_offset - c.a_offset;

    if (first) seq->clear_cmds();
    for (uint32_t col = 0; col < cols; col++) {
        const uint32_t t0 = col * seg, L = std::min(seg, B - t0);
        const uint32_t chunks = c.mode == GATE ? 3 : 1;
        for (int row = 2; row < 6; row++) {
            const npu_tiles tile = get_tile(row, c.first_column + col);
            seq->rtp_write(tile, c.rtp_address, c.mode);
            seq->rtp_write(tile, c.rtp_address + 4, L * chunks);
            seq->rtp_write(tile, c.rtp_address + 8, flags);
            seq->rtp_write(tile, c.rtp_address + 12, s_bits);
            seq->rtp_write(tile, c.rtp_address + 16, eps_bits);
            for (uint32_t s = 0; s < L && c.mode == ATTN; s++) seq->rtp_write(tile, c.rtp_address + 20 + 4 * s, c.rows[t0 + s]);
            seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
        }
        auto param = [&](int bd, int arg, uint32_t offset, uint32_t rows, uint32_t pitch) {
            if (c.shared_params) return;   // sent once for all columns, below
            seq->npu_dma_memcpy_nd(2, arg, MM2S, IT[c.first_column + col], (npu_bd_id)bd, it_channel_1, {0, 0, 0, offset}, {1, 1, rows, (uint32_t)D},
                                   {0, 0, pitch, 1}, -1, 0, false);
        };
        uint32_t n_out = 1, out_inner_stride = 1;
        if (c.mode == GATE) {
            seq->npu_dma_memcpy_nd(2, c.arg_in, MM2S, IT[c.first_column + col], (npu_bd_id)2, it_channel_0, {0, 0, 0, c.a_offset + t0 * c.in_pitch},
                                   {L, chunks, 2, (uint32_t)D}, {c.in_pitch, (uint32_t)D, part, 1}, -1, 0, false);
            n_out = chunks, out_inner_stride = D;
        } else if (c.mode == QKNORM || c.mode == RESNORM) {
            if (c.mode == QKNORM) {
                param(1, c.arg_p1, c.p1_offset + t0 * HD, 2, D);
                param(6, c.arg_p0, c.p0_offset, 1, D);
            } else {
                param(1, c.arg_p0, c.p0_offset, 3, D);
            }
            seq->npu_dma_memcpy_nd(2, c.arg_in, MM2S, IT[c.first_column + col], (npu_bd_id)2, it_channel_0, {0, 0, 0, c.a_offset + t0 * c.in_pitch},
                                   {1, L, 2, (uint32_t)D}, {0, c.in_pitch, part, 1}, -1, 0, false);
            n_out = c.mode == QKNORM ? (c.q_only ? 1 : 2) : (c.emit_x ? 2 : 1);
            if (n_out > 1) out_inner_stride = c.y2_offset - c.y_offset;   // one output: no second row (y2 may lie before y)
        } else if (c.mode == ATTN) {
            param(1, c.arg_p0, c.p0_offset + t0 * c.q_pitch, 2, c.q_pitch);
            param(6, c.arg_p1, c.p1_offset + t0 * 4, 1, D);
            for (uint32_t s = 0; s < L; s++) {
                const uint32_t r = t0 + s, pairs = c.rows[r] / 2, at = c.by_slot ? c.slot[r] : r;
                for (uint32_t kv = 0; kv < 2; kv++)   // the keys' rows, then the values', two rows per transfer
                    seq->npu_dma_memcpy_nd(2, c.arg_in, MM2S, IT[c.first_column + col], (npu_bd_id)(2 + 2 * s + kv), it_channel_0,
                                           {0, 0, 0, (kv ? c.v_offset : c.k_offset) + at * c.slot_pitch}, {1, pairs, 2, (uint32_t)D},
                                           {0, 2 * c.kv_pitch, c.kv_pitch, 1}, -1, 0, false);
            }
        } else {   // ARGMAX: per row (a descriptor repeat) its two halves, 8 chunks of 1024 each
            seq->npu_dma_memcpy_nd(2, c.arg_in, MM2S, IT[c.first_column + col], (npu_bd_id)2, it_channel_0, {0, 0, 0, c.a_offset + t0 * 8192},
                                   {L, 2, 8, (uint32_t)D}, {8192, part, (uint32_t)D, 1}, -1, 0, false);
        }
        seq->npu_dma_memcpy_nd(2, c.arg_out, S2MM, IT[c.first_column + col], (npu_bd_id)0, it_channel_0, {0, 0, 0, c.y_offset + t0 * c.out_pitch},
                               {1, L, n_out, (uint32_t)D}, {0, c.out_pitch, out_inner_stride, 1}, -1, 0, true);
    }
    if (c.shared_params && (c.mode == QKNORM || c.mode == RESNORM || c.mode == ATTN)) {
        // the columns without rows take the block too: a call of 0 rows
        for (uint32_t col = cols; col < c.columns; col++)
            for (int row = 2; row < 6; row++) {
                const npu_tiles tile = get_tile(row, c.first_column + col);
                seq->rtp_write(tile, c.rtp_address, c.mode);
                seq->rtp_write(tile, c.rtp_address + 4, 0);
                seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
            }
        // [columns x rows 0, 1], then [columns x row 2], on the first column's shim; column c's rows: its first row's
        const uint32_t C = c.columns;
        auto block = [&](int bd, int arg, uint32_t offset, uint32_t rows, uint32_t col_stride, uint32_t row_stride) {
            seq->npu_dma_memcpy_nd(2, arg, MM2S, IT[c.first_column], (npu_bd_id)bd, it_channel_1, {0, 0, 0, offset}, {1, C, rows, (uint32_t)D},
                                   {0, col_stride, row_stride, 1}, -1, 0, false);
        };
        if (c.mode == QKNORM) {
            block(1, c.arg_p1, c.p1_offset, 2, seg * HD, D);
            block(6, c.arg_p0, c.p0_offset, 1, D, D);
        } else if (c.mode == RESNORM) {
            block(1, c.arg_p0, c.p0_offset, 2, 2 * D, D);
            block(6, c.arg_p0, c.p0_offset, 1, D, D);
        } else {
            block(1, c.arg_p0, c.p0_offset, 2, seg * c.q_pitch, c.q_pitch);
            block(6, c.arg_p1, c.p1_offset, 1, seg * 4, D);
        }
    }
    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[c.first_column + col], S2MM, it_channel_0);
    if (last) seq->cmds2seq();
}

}  // namespace cohere_asr_dec_rows
