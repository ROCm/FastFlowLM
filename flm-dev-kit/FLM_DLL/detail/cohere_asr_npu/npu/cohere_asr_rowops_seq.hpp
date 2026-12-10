// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file cohere_asr_rowops_seq.hpp
/// \brief Run-time sequences of the Cohere Transcribe 2 Nano row operations (rowops.xclbin of this folder). An engine includes it.
///
/// A copy of FLM_Xclbin/cohere_asr/rowops/host/seq_gen.hpp (engines include no dev-kit test headers); keep the two in step.
///
/// Every operation reads rows of two 768-wide parts [a | b] and writes one or two 768-wide rows, bf16 in and out:
///   conv     y[t] = SiLU(BatchNorm(depthwise_conv9(GLU(a, b)[t - 4 .. t + 4])))          a | b: pointwise_conv1's output
///   swiglu   y = rbf(rbf(a sigmoid(a)) b)                                               a: gate, b: up (3 chunks of 768 per token)
///   glu      y = rbf(a sigmoid(b))
///   silu     y = rbf(a sigmoid(a))
///   qknorm   y = RoPE(RMSNorm_96(a) q_w), y2 = RoPE(RMSNorm_96(b) k_w)                  a: q, b: k, 8 heads x 96
///   resnorm  y = rbf(a + s b), y2 = RMSNorm_768(y) w                                     a: residual stream, b: branch output
/// Run arguments: (out, in, w). a, b live in `in`, y, y2 in `out`, at their own element offsets and one row pitch per
/// buffer; `in` and `out` may be the same buffer object. w: the parameter block of the call (none for the gates).
/// Only the n rows and the 768 columns named are read / written: buffers need no guard rows and row padding is not touched.
#pragma once
#include <cmath>
#include <cstring>
#include <vector>
#include "npu_utils/npu_utils.hpp"

namespace cohere_asr_rowops {

constexpr int D = 768;
constexpr int HD = 96;                 ///< head_dim of the qknorm
constexpr int TAPS = 9;
constexpr int HALO = (TAPS - 1) / 2;
constexpr int W_ROWS = TAPS + 1 + 2 + 2;
constexpr int W_SLOTS = W_ROWS * D;    ///< bf16 slots of a parameter block
constexpr int MAX_SEG = (W_ROWS - 1) * D / HD;   ///< rows per column a qknorm block has tables for (104)
constexpr uint32_t MAX_ITER = 63;                ///< a descriptor repeats at most 63 times
constexpr uint32_t MAX_CHUNKED_SEG = 4 * MAX_ITER;   ///< tokens per column with chunks > 1: 4 queued descriptors (6 do not complete)

enum mode_t : uint32_t { CONV = 0, GATE = 1, QKNORM = 2, RESNORM = 3 };
enum gate_t : uint32_t { SWIGLU = 1, GLU = 2, SILU = 3 };

struct call_t {
    mode_t mode = GATE;
    uint32_t n = 0;            ///< rows (tokens)
    int rtp_address = 0;       ///< rtp_rowops_* in the build's rtp_addresses.txt
    // input: part a of row r, chunk j at a_offset + r in_pitch + 768 j, part b at b_offset likewise (bf16 elements).
    // b_offset > a_offset; when the operation has no b (silu, resnorm without a branch) it is read and ignored.
    uint32_t in_pitch = 2 * D, a_offset = 0, b_offset = D;
    // output: y of row r, chunk j at y_offset + r out_pitch + 768 j; y2 (qknorm: k, resnorm: the normed row) at y2_offset > y_offset
    uint32_t out_pitch = D, y_offset = 0, y2_offset = D;
    uint32_t chunks = 1;       ///< 768-wide chunks per token (gates only; the FFN's 2304 is 3). n <= 8 MAX_CHUNKED_SEG then.
    size_t w_offset = 0;       ///< bf16 slots before the parameter block in w
    bool w_per_column = false; ///< qknorm: column c's block is at w_offset + c W_SLOTS (its RoPE rows differ per column)
    gate_t gate = SWIGLU;      ///< GATE
    bool rope = true;          ///< QKNORM: false leaves RoPE out (the decoder's cross-attention)
    float s = 1.0f;            ///< RESNORM: x' = a + s b; any bf16 value
    bool has_branch = true;    ///< RESNORM: false: x' = a (a norm alone)
    bool emit_x = true;        ///< RESNORM: write x' to y and the normed row to y2; false: the normed row to y
    float eps = 2.44140625e-10f;   ///< RMSNorm epsilon (QKNORM, RESNORM)
    uint32_t skip = 0;         ///< CONV, test only: 1 no GLU gate, 2 no BatchNorm, 4 no SiLU
};

/// rows per column and columns in use
inline uint32_t seg_rows(uint32_t n) { return (n + 7) / 8; }
inline uint32_t columns(uint32_t n) { return (n + seg_rows(n) - 1) / seg_rows(n); }

/// CONV block: taps[k][c] (k = 0: the oldest token, t - 4), bias[c] as bf16 bits; bn_a[c], bn_b[c] as fp32 (BatchNorm at
/// inference: y = x * bn_a + bn_b). taps_ck: depthwise_conv.weight as stored, [c][k].
inline void pack_conv(uint16_t* w, const uint16_t* taps_ck, const uint16_t* bias, const float* bn_a, const float* bn_b) {
    for (int k = 0; k < TAPS; k++)
        for (int c = 0; c < D; c++) w[k * D + c] = taps_ck[c * TAPS + k];
    std::memcpy(w + TAPS * D, bias, 2 * D);
    std::memcpy(w + (TAPS + 1) * D, bn_a, 4 * D);
    std::memcpy(w + (TAPS + 3) * D, bn_b, 4 * D);
}

/// RESNORM block: the norm weight [768] (bf16 bits) in row 0
inline void pack_resnorm(uint16_t* w, const uint16_t* weight) { std::memcpy(w, weight, 2 * D); }

/// QKNORM blocks for a call of n rows: 8 blocks of W_SLOTS (w_per_column). Row 0: [q_w 96 | k_w 96] (bf16 bits); from row 1:
/// [cos 48 | sin 48] per row of the column's segment, of position first_pos + row: cos / sin(pos theta^(-2 i / 96)) rounded
/// to bf16, as the reference's rotary embedding in the model dtype. to_bf16: float -> bf16 bits, round to nearest even.
template <typename ToBf16>
inline void pack_qknorm(uint16_t* w, uint32_t n, const uint16_t* q_w, const uint16_t* k_w, ToBf16&& to_bf16, float theta = 10000.f,
                        uint32_t first_pos = 0) {
    const uint32_t seg = seg_rows(n);
    float inv[HD / 2];
    for (int i = 0; i < HD / 2; i++) inv[i] = 1.0f / std::pow(theta, (float)(2 * i) / (float)HD);   // as the reference, in fp32
    for (uint32_t col = 0; col < 8; col++) {
        uint16_t* b = w + (size_t)col * W_SLOTS;
        std::memcpy(b, q_w, 2 * HD);
        std::memcpy(b + HD, k_w, 2 * HD);
        for (uint32_t j = 0; j < seg && j < (uint32_t)MAX_SEG; j++)
            for (int i = 0; i < HD / 2; i++) {
                const float a = (float)(first_pos + col * seg + j) * inv[i];
                b[D + j * HD + i] = to_bf16(std::cos(a));
                b[D + j * HD + HD / 2 + i] = to_bf16(std::sin(a));
            }
    }
}

/// Column c takes rows [c seg, c seg + seg), seg = ceil(n / 8); each of its four cores 192 of the 768 channels.
inline void gen_seq(npu_sequence* seq, const call_t& c) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    constexpr int CT_lock_address_base = 0x1F000;
    constexpr int CT_rtp_sync_lock_id = 6;
    const uint32_t n = c.n, seg = seg_rows(n), cols = columns(n);
    const uint32_t chunks = c.mode == GATE ? c.chunks : 1;
    const uint32_t n_out = c.mode == QKNORM || (c.mode == RESNORM && c.emit_x) ? 2 : 1;
    const uint32_t part = c.b_offset - c.a_offset;
    uint32_t flags = 0;
    if (c.mode == CONV) flags = c.skip;
    else if (c.mode == GATE) flags = c.gate;
    else if (c.mode == QKNORM) flags = c.rope ? 0 : 1;
    else flags = (c.has_branch ? 1 : 0) | (c.emit_x ? 2 : 0);
    uint32_t s_bits, eps_bits;
    std::memcpy(&s_bits, &c.s, 4);
    std::memcpy(&eps_bits, &c.eps, 4);

    seq->clear_cmds();
    for (uint32_t col = 0; col < cols; col++) {
        const uint32_t t0 = col * seg, L = std::min(seg, n - t0);
        uint32_t first = t0, n_in = L, lead = 0;   // input rows [first, first + n_in)
        if (c.mode == CONV) {
            first = t0 >= HALO ? t0 - HALO : 0;
            n_in = std::min(t0 + L + HALO, n) - first;
            lead = HALO - (t0 - first);
        }
        for (int row = 2; row < 6; row++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, c.rtp_address, c.mode);
            seq->rtp_write(tile, c.rtp_address + 4, L * chunks);
            seq->rtp_write(tile, c.rtp_address + 8, lead);
            seq->rtp_write(tile, c.rtp_address + 12, n_in);
            seq->rtp_write(tile, c.rtp_address + 16, flags);
            seq->rtp_write(tile, c.rtp_address + 20, s_bits);
            seq->rtp_write(tile, c.rtp_address + 24, eps_bits);
            seq->rtp_write(tile, CT_lock_address_base + 16 * CT_rtp_sync_lock_id, 1);
        }
        if (c.mode != GATE) {
            const uint32_t w_off = (uint32_t)(c.w_offset + (c.w_per_column ? (size_t)col * W_SLOTS : 0));
            seq->npu_dma_memcpy_nd(2, 2, MM2S, IT[col], (npu_bd_id)1, it_channel_1, {0, 0, 0, w_off}, {1, 1, 1, (uint32_t)W_SLOTS},
                                   {0, 0, 0, 1}, -1, 0, false);
        }
        if (chunks == 1) {   // rows of [a | b]
            seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[col], (npu_bd_id)2, it_channel_0, {0, 0, 0, c.a_offset + first * c.in_pitch},
                                   {1, n_in, 2, (uint32_t)D}, {0, c.in_pitch, part, 1}, -1, 0, false);
        } else {             // per token (a descriptor repeat), per chunk: [a | b]
            int bd = 2;
            for (uint32_t done = 0; done < L; done += MAX_ITER, bd++)
                seq->npu_dma_memcpy_nd(2, 1, MM2S, IT[col], (npu_bd_id)bd, it_channel_0,
                                       {0, 0, 0, c.a_offset + (t0 + done) * c.in_pitch},
                                       {std::min(MAX_ITER, L - done), chunks, 2, (uint32_t)D}, {c.in_pitch, (uint32_t)D, part, 1}, -1, 0, false);
        }
        // rows of n_out outputs, or of the token's chunks
        const uint32_t inner = chunks > 1 ? chunks : n_out, inner_stride = chunks > 1 ? (uint32_t)D : c.y2_offset - c.y_offset;
        seq->npu_dma_memcpy_nd(2, 0, S2MM, IT[col], (npu_bd_id)0, it_channel_0, {0, 0, 0, c.y_offset + t0 * c.out_pitch},
                               {1, L, inner, (uint32_t)D}, {0, c.out_pitch, inner_stride, 1}, -1, 0, true);
    }
    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[col], S2MM, it_channel_0);
    seq->cmds2seq();
}

}  // namespace cohere_asr_rowops
