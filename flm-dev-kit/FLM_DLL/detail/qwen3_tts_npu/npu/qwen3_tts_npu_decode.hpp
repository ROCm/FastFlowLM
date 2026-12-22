// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file qwen3_tts_npu_decode.hpp
/// \brief What the talker and the code predictor share on the NPU: the qwen3_speech_decoding layer's weight layout,
///        the block packing and the decode instruction streams (the generic_decoding_layer protocol, as the Qwen3-ASR
///        engine's detail/qwen3_asr_npu/qwen3_asr_npu_sequence.cpp).
#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

#include "buffer.hpp"
#include "npu_utils/npu_instr_utils.hpp"
#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"
#include "../mapped_safetensors.hpp"

namespace qwen3_tts::npu {

constexpr size_t MIX_UNIT = 10240, Q80_BLOCK = 8704, Q41_BLOCK = 5120;
constexpr uint32_t ROW_BLOCK = 32, COL_BLOCK = 256;

inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

inline float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct dims {
    uint32_t layers = 0, D = 0, DH = 0, H = 0, KVH = 0, DQ = 0, DK = 0, I = 0, vocab = 0, vocab_padded = 0;
    float eps = 1e-6f;
    double theta = 1e6;
};

/// A quantized weight as the decode layer streams it, in units of `unit` bytes: a Q4_1 unit holds two 32x256 blocks,
/// a Q8_0 unit one block (the mixed layout pads both to MIX_UNIT; the plain Q8_0 layout's unit is one block).
struct quant_weight {
    bool q41 = false;
    uint32_t rows = 0, cols = 0;
    size_t unit = MIX_UNIT;
    size_t offset = 0;
    size_t row_bytes() const { return (size_t)cols / (q41 ? 2 * COL_BLOCK : COL_BLOCK) * unit; }
    size_t bytes() const { return (rows + ROW_BLOCK - 1) / ROW_BLOCK * row_bytes(); }
};

/// one layer's buffer: K|V|Q, o, up|gate (512 rows of each in turn), down
struct layer_layout {
    quant_weight k, v, q, o, up, gate, down;
    bool mixed = true;   ///< false: every weight plain Q8_0, so K|V|Q is one band of equal rows
    size_t total = 0;
};

/// mixed: q/k/o/up/gate Q4_1, v/down Q8_0, all in MIX_UNIT units (QWEN3_TTS_TALKER); else all plain Q8_0 (QWEN3_TTS_CP)
inline layer_layout make_layout(const dims& d, bool mixed) {
    layer_layout l;
    l.mixed = mixed;
    const size_t u = mixed ? MIX_UNIT : Q80_BLOCK;
    l.k = {mixed, d.DK, d.D, u};
    l.v = {false, d.DK, d.D, u};
    l.q = {mixed, d.DQ, d.D, u};
    l.o = {mixed, d.D, d.DQ, u};
    l.up = {mixed, d.I, d.D, u};
    l.gate = {mixed, d.I, d.D, u};
    l.down = {false, d.D, d.I, u};
    size_t off = 0;
    for (quant_weight* w : {&l.k, &l.v, &l.q, &l.o, &l.up, &l.gate, &l.down}) {
        w->offset = off;
        off += w->bytes();
    }
    l.total = off;
    return l;
}

/// The units in the 2-row-block interleave the decode layer reads: per pair of 32-row blocks and per unit, the unit of
/// the first row block, then that of the second. Row blocks past the source's are zero.
inline void pack_units(uint8_t* dst, const mapped_tensor& t, bool q41, size_t unit, int dst_row_blocks) {
    const size_t block = t.shape.size() == 3 ? t.shape[2] : 0;
    if (t.dtype != "I8" || t.shape.size() != 3 || block != (q41 ? Q41_BLOCK : Q80_BLOCK))
        throw std::runtime_error("qwen3_tts: a weight is not in the expected Q4_1 / Q8_0 block layout");
    const int src_rows = (int)t.shape[0], blocks_per_row = (int)t.shape[1];
    const int per_unit = q41 ? 2 : 1, units_per_row = blocks_per_row / per_unit;
    uint8_t* d = dst;
    for (int r = 0; r < dst_row_blocks; r += 2)
        for (int u = 0; u < units_per_row; ++u)
            for (int i = 0; i < 2; ++i, d += unit) {
                if (r + i >= src_rows) {
                    std::memset(d, 0, unit);
                    continue;
                }
                const uint8_t* s = t.data + ((size_t)(r + i) * blocks_per_row + (size_t)u * per_unit) * block;
                std::memcpy(d, s, per_unit * block);
                std::memset(d + per_unit * block, 0, unit - per_unit * block);
            }
}

/// a slice of rows [r0, r0 + rows) of a [row_blocks, col_blocks, block] tensor, as a tensor of its own
inline mapped_tensor row_slice(const mapped_tensor& t, size_t r0, size_t rows) {
    mapped_tensor s = t;
    const size_t row_block_bytes = t.shape[1] * t.shape[2];
    s.shape[0] = rows / ROW_BLOCK;
    s.data = t.data + r0 / ROW_BLOCK * row_block_bytes;
    s.bytes = s.shape[0] * row_block_bytes;
    return s;
}

/// Packs one layer into w (lay.total bytes); weight(name, q41) gives the package tensor "<prefix>self_attn.k_proj.weight" ...
inline void pack_layer(uint8_t* w, const layer_layout& lay, const std::string& prefix,
                       const std::function<const mapped_tensor&(const std::string&, bool)>& weight) {
    auto put = [&](const quant_weight& qw, const std::string& name) {
        pack_units(w + qw.offset, weight(prefix + name, qw.q41), qw.q41, qw.unit, (int)(qw.rows / ROW_BLOCK));
    };
    put(lay.k, "self_attn.k_proj.weight");
    put(lay.v, "self_attn.v_proj.weight");
    put(lay.q, "self_attn.q_proj.weight");
    put(lay.o, "self_attn.o_proj.weight");
    put(lay.down, "mlp.down_proj.weight");
    const mapped_tensor& up = weight(prefix + "mlp.up_proj.weight", lay.up.q41);
    const mapped_tensor& gate = weight(prefix + "mlp.gate_proj.weight", lay.gate.q41);
    const uint32_t slice = 512, slices = lay.up.rows / slice;
    const size_t slice_bytes = lay.up.bytes() / slices;
    uint8_t* dst = w + lay.up.offset;
    for (uint32_t s = 0; s < slices; ++s) {
        pack_units(dst, row_slice(up, (size_t)s * slice, slice), lay.up.q41, lay.up.unit, (int)(slice / ROW_BLOCK));
        dst += slice_bytes;
        pack_units(dst, row_slice(gate, (size_t)s * slice, slice), lay.gate.q41, lay.gate.unit, (int)(slice / ROW_BLOCK));
        dst += slice_bytes;
    }
}

/// the RTP addresses of a build (its rtp_addresses.txt)
struct rtp_addresses {
    uint32_t l_qk = 9216, l_kv = 33792, proj = 49664, rms = 53248;
};

/// The decode instruction streams of one build: the RTP run, one layer, the head.
struct sequences {
    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles attn_tiles[2] = {IT3, IT4};
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[4] = {CT03, CT23, CT04, CT24};
    static constexpr npu_tiles attn_kv_tiles[4] = {CT13, CT33, CT14, CT34};
    static constexpr npu_tiles proj_tiles[16] = {CT00, CT10, CT20, CT30, CT01, CT11, CT21, CT31,
                                                 CT06, CT16, CT26, CT36, CT07, CT17, CT27, CT37};
    static constexpr npu_tiles rms_tile = CT02;
    static constexpr int xy_arg = 0, w_proj_arg = 1, w_rms_arg = 2, w_rope_rms_arg = 3, kv_cache_arg = 4;
    static constexpr int m = 32, L_CHUNK = 16;

    dims d;
    layer_layout lay;
    quant_weight head;
    rtp_addresses rtp_at;
    uint32_t MAX_L = 0;
    uint32_t K03 = 0, K47 = 0, V03 = 0, V47 = 0;

    sequences(const dims& dd, const layer_layout& l, uint32_t max_l, const rtp_addresses& at)
        : d(dd), lay(l), rtp_at(at), MAX_L(max_l) {
        head = {false, d.vocab_padded, d.D, l.mixed ? MIX_UNIT : Q80_BLOCK};
        const uint32_t size = MAX_L * 2 * d.DK;
        K03 = 0;
        K47 = size / 4;
        V03 = size / 2;
        V47 = 3 * size / 4;
    }

    size_t kv_elems() const { return (size_t)MAX_L * 2 * d.DK; }

    void move_weights(npu_sequence* seq, const quant_weight& w, uint32_t rows) const {
        const uint32_t w_offset = (uint32_t)(w.offset / sizeof(bf16));
        const uint32_t row_elems = (uint32_t)(w.row_bytes() / sizeof(bf16));
        const uint32_t columns = 4, cores = columns * 4;
        for (uint32_t round = 0; round < rows / m / cores; round++) {
            const uint32_t bd_offset = (round % 2) * 8;
            for (uint32_t col = 0; col < columns; col++) {
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg, MM2S, mvm_tiles[col], npu_bd_id(bd_1 + bd_offset), it_channel_0,
                                       {0, 0, 0, (round * cores + col * 4) * row_elems + w_offset}, {1, 1, 1, 2 * row_elems},
                                       {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg, MM2S, mvm_tiles[col], npu_bd_id(bd_2 + bd_offset), it_channel_1,
                                       {0, 0, 0, (round * cores + col * 4 + 2) * row_elems + w_offset}, {1, 1, 1, 2 * row_elems},
                                       {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
            }
            if (round > 0)
                for (uint32_t col = 0; col < columns; col++) {
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
                }
        }
        for (uint32_t col = 0; col < columns; col++) {
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
        }
    }

    /// L = the context length including the row being decoded
    void rtp(npu_sequence* seq, uint32_t L) const {
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 4; i++) {
            seq->rtp_write(attn_qk_tiles[i], rtp_at.l_qk, L);
            seq->rtp_write(attn_kv_tiles[i], rtp_at.l_kv, L);
        }
        for (int i = 0; i < 16; i++) seq->rtp_write(proj_tiles[i], rtp_at.proj, 1);
        seq->rtp_write(rms_tile, rtp_at.rms, 1);
        seq->cmds2seq();
    }

    void layer(npu_sequence* seq, uint32_t L) const {
        const uint32_t D = d.D, DH = d.DH;
        seq->clear_cmds();
        seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg, MM2S, xyr_tile, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, 0, 0,
                               false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg, MM2S, xyr_tile, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, D * 2}, {0, 0, 0, 1},
                               0, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_rms_arg, MM2S, xyr_tile, bd_2, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, DH * 3},
                               {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg, S2MM, xyr_tile, bd_10, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, -1,
                               0, true);
        // the new K and V rows (kv heads 0-3 on one tile, 4-7 on the other), both halves armed before the weights flow
        const uint32_t row = (L - 1) * 4 * DH;
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[0], bd_0, it_channel_0, {0, 0, 0, row + K03},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[1], bd_0, it_channel_0, {0, 0, 0, row + V03},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[0], bd_1, it_channel_0, {0, 0, 0, row + K47},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, S2MM, attn_tiles[1], bd_1, it_channel_0, {0, 0, 0, row + V47},
                               {1, 1, 1, 4 * DH}, {0, 0, 0, 1}, -1, 0, true);
        if (lay.mixed) {
            move_weights(seq, lay.k, d.DK);
            move_weights(seq, lay.v, d.DK);
            move_weights(seq, lay.q, d.DQ);
        } else {
            move_weights(seq, lay.k, 2 * d.DK + d.DQ);
        }
        for (int i = 0; i < 2; i++) {
            seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
            seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
        }
        // the cache rows the attention reads, rounded up to whole chunks
        const uint32_t moved = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK * DH * 4;
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[0], bd_0, it_channel_0, {0, 0, 0, K03}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[1], bd_0, it_channel_0, {0, 0, 0, K47}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[0], bd_1, it_channel_1, {0, 0, 0, V03}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg, MM2S, attn_tiles[1], bd_1, it_channel_1, {0, 0, 0, V47}, {1, 1, 1, moved},
                               {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        move_weights(seq, lay.o, d.D);
        move_weights(seq, lay.up, 2 * d.I);
        move_weights(seq, lay.down, d.D);
        seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
        seq->cmds2seq();
    }

    void lm_head(npu_sequence* seq) const {
        constexpr int y_arg = 0, x_arg = 2, rms_arg = 3;
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 16; i++) seq->rtp_write(proj_tiles[i], rtp_at.proj, 0);
        seq->rtp_write(rms_tile, rtp_at.rms, 0);
        seq->npu_dma_memcpy_nd(sizeof(bf16), y_arg, S2MM, IT3, bd_15, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, d.vocab_padded},
                               {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg, MM2S, xyr_tile, bd_0, it_channel_0, {0, 0, 0, 0}, {1, 1, 1, d.D}, {0, 0, 0, 1}, 0, 0,
                               false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), rms_arg, MM2S, xyr_tile, bd_1, it_channel_1, {0, 0, 0, 0}, {1, 1, 1, d.D}, {0, 0, 0, 1}, 0,
                               0, false, aggressive_cache);
        move_weights(seq, head, d.vocab_padded);
        seq->npu_dma_wait(IT3, S2MM, it_channel_1);
        seq->cmds2seq();
    }
};

}  // namespace qwen3_tts::npu
