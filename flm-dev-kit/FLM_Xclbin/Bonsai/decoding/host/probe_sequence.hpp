// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file probe_sequence.hpp
/// \brief Decode sequences for this folder's layer.xclbin at the Bonsai-8B shape.
/// \note  Trimmed copy of FLM_DLL/detail/hunyuan_npu/hunyuan_npu_sequence.cpp (same floorplan,
///        same bfp16 KV path) with the weight block size as a parameter, so the bench can run
///        the 1-bit (1152 B) and the Q4_K (4736 B) builds without an engine. Test code only.
#pragma once

#include "npu_utils/npu_instr_utils.hpp"
#include <cassert>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

struct probe_shape {
    uint32_t D = 4096;
    uint32_t DH = 128;
    uint32_t num_heads = 32;
    uint32_t num_kv_heads = 8;
    uint32_t intermediate = 12288;
    uint32_t vocab = 151669;
    uint32_t vocab_padded = 155648;
    uint32_t DQ() const { return num_heads * DH; }
    uint32_t DK() const { return num_kv_heads * DH; }
};

/// RTP addresses of one build, read from rtp_addresses.txt next to its layer.xclbin
struct probe_rtp {
    uint32_t rms = 0, proj = 0, l_qk = 0, l_kv = 0;

    void load(const std::string& path) {
        std::ifstream f(path);
        assert(f.good());
        std::string name;
        uint32_t addr;
        while (f >> name >> addr) {
            if (name == "RTP_RMS_IS_ATTN_BUFFER") rms = addr;
            else if (name.rfind("RTP_PROJ_IS_ATTN_BUFFER", 0) == 0) proj = addr;
            else if (name.rfind("RTP_L_attn_qk_core", 0) == 0) l_qk = addr;
            else if (name.rfind("RTP_L_attn_kv_core", 0) == 0) l_kv = addr;
        }
        assert(rms && proj && l_qk && l_kv);
    }
};

struct probe_sequence {
    static constexpr npu_tiles xyr_tile        = IT2;
    static constexpr npu_tiles logits_out_tile = IT3;
    static constexpr npu_tiles attn_tiles[2]   = {IT3, IT4};
    static constexpr npu_tiles v_tail_tile     = IT5;
    static constexpr npu_tiles mvm_tiles[4]    = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[] = {CT03, CT23, CT04, CT24};
    static constexpr npu_tiles attn_kv_tiles[] = {CT13, CT33, CT14, CT34};
    static constexpr npu_tiles proj_tiles[]    = {CT00, CT10, CT20, CT30,
                                                  CT01, CT11, CT21, CT31,
                                                  CT06, CT16, CT26, CT36,
                                                  CT07, CT17, CT27, CT37};
    static constexpr npu_tiles rms_tile        = CT02;

    static constexpr int xy_arg_idx         = 0;
    static constexpr int w_proj_arg_idx     = 1;
    static constexpr int w_rms_arg_idx      = 2;
    static constexpr int w_rope_rms_arg_idx = 3;
    static constexpr int kv_cache_arg_idx   = 4;

    static constexpr int L_CHUNK = 16;
    static constexpr int m = 32;
    static constexpr int k = 256;
    static constexpr size_t CT_lock_address_base = 0x000001F000;
    static constexpr int rtp_available_lock_id = 6;

    probe_shape s;
    probe_rtp rtp;
    size_t block_bytes = 0;     // one weight buffer of the layers: 32 rows x wk columns
    size_t lm_block_bytes = 0;  // one buffer of the lm_head stream, 32 rows x wk columns
    uint32_t wk = 256;          // columns per weight buffer (256 x Q1_XW for the 1-bit build)
    bool kv_bf16 = false;       // KV=bf16 build: every chunk read as bf16 rows, no bfp16 copy

    // byte offsets inside one layer's weight BO: up/gate slab, down, k, v, q, o
    size_t off_upgate = 0, off_down = 0, off_k = 0, off_v = 0, off_q = 0, off_o = 0, proj_bytes = 0;

    uint32_t MAX_L = 0;
    size_t kv_cache_size = 0;
    size_t K03_offset = 0, K47_offset = 0, V03_offset = 0, V47_offset = 0;
    size_t Kb03_offset = 0, Kb47_offset = 0, Vb03_offset = 0, Vb47_offset = 0;
    size_t kv_buffer_size = 0;

    size_t mat_bytes(size_t rows, size_t cols) const { return rows * cols / (m * wk) * block_bytes; }
    size_t lm_head_bytes() const { return (size_t)s.vocab_padded * s.D / (m * wk) * lm_block_bytes; }

    uint32_t v_bfp16_head_chunk_bytes() const { return L_CHUNK * s.DH / 8 * 9; }
    static uint32_t v_bfp16_chunks(uint32_t L) { return (L - 1) / L_CHUNK; }

    void init(const probe_shape& shape, const probe_rtp& r, size_t blk, size_t lm_blk, uint32_t cols_per_buffer,
              uint32_t max_l) {
        s = shape;
        rtp = r;
        wk = cols_per_buffer;
        block_bytes = blk;
        lm_block_bytes = lm_blk;
        off_upgate = 0;
        off_down = off_upgate + mat_bytes(2 * (size_t)s.intermediate, s.D);
        off_k = off_down + mat_bytes(s.D, s.intermediate);
        off_v = off_k + mat_bytes(s.DK(), s.D);
        off_q = off_v + mat_bytes(s.DK(), s.D);
        off_o = off_q + mat_bytes(s.DQ(), s.D);
        proj_bytes = off_o + mat_bytes(s.D, s.DQ());

        MAX_L = max_l;
        assert(MAX_L % L_CHUNK == 0);
        kv_cache_size = (size_t)MAX_L * 2 * s.DK();
        K03_offset = 0;
        K47_offset = kv_cache_size / 4;
        V03_offset = kv_cache_size / 2;
        V47_offset = 3 * kv_cache_size / 4;
        const size_t vb_block = (size_t)(MAX_L / L_CHUNK) * (s.num_kv_heads / 2) * v_bfp16_head_chunk_bytes() / 2;
        Kb03_offset = kv_cache_size;
        Kb47_offset = kv_cache_size + vb_block;
        Vb03_offset = kv_cache_size + 2 * vb_block;
        Vb47_offset = kv_cache_size + 3 * vb_block;
        kv_buffer_size = kv_cache_size + 4 * vb_block;
    }

    void send_x(npu_sequence* seq) {
        seq->npu_dma_memcpy_nd(2, xy_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
            {0, 0, 0, 0}, {1, 1, 1, s.D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    }

    void send_rms_weights(npu_sequence* seq) {
        seq->npu_dma_memcpy_nd(2, w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
            {0, 0, 0, 0}, {1, 1, 1, s.D * 2}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    }

    void send_rope_rms_weights(npu_sequence* seq) {
        seq->npu_dma_memcpy_nd(2, w_rope_rms_arg_idx, MM2S, xyr_tile, bd_2, it_channel_0,
            {0, 0, 0, 0}, {1, 1, 1, s.DH * 3}, {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
    }

    /// stream a Dout x Din matrix to the 16 projection cores, 512 rows per round
    void move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t byte_offset, size_t chunk_bytes) {
        const uint32_t w_offset = (uint32_t)(byte_offset / 2);
        constexpr uint32_t columns = 4;
        constexpr uint32_t cores = columns * 4;
        const uint32_t a_block_size = (uint32_t)(chunk_bytes / 2);
        const uint32_t blocks_per_row = (uint32_t)Din / wk;
        assert(Din % wk == 0);
        assert(Dout % (m * cores) == 0);
        for (size_t round = 0; round < Dout / m / cores; round++) {
            uint32_t bd_offset = (round % 2) * 8;
            for (uint32_t col = 0; col < columns; col++) {
                seq->npu_dma_memcpy_nd(2, w_proj_arg_idx, MM2S, mvm_tiles[col],
                    npu_bd_id(bd_1 + bd_offset), it_channel_0,
                    {0, 0, 0, (uint32_t)((round * cores + col * 4) * a_block_size * blocks_per_row + w_offset)},
                    {1, 1, 1, 2 * blocks_per_row * a_block_size}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, w_proj_arg_idx, MM2S, mvm_tiles[col],
                    npu_bd_id(bd_2 + bd_offset), it_channel_1,
                    {0, 0, 0, (uint32_t)((round * cores + col * 4 + 2) * a_block_size * blocks_per_row + w_offset)},
                    {1, 1, 1, 2 * blocks_per_row * a_block_size}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
            }
            if (round > 0) {
                for (uint32_t col = 0; col < columns; col++) {
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
                    seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
                }
            }
        }
        for (uint32_t col = 0; col < columns; col++) {
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
            seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
        }
    }

    void receive_kv_cache(npu_sequence* seq, uint32_t L) {
        const uint32_t row = s.num_kv_heads / 2 * s.DH;
        const uint32_t off = (L - 1) * row;
        seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, S2MM, attn_tiles[0], bd_0, it_channel_0,
            {0, 0, 0, off + (uint32_t)K03_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, S2MM, attn_tiles[1], bd_0, it_channel_0,
            {0, 0, 0, off + (uint32_t)V03_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, S2MM, attn_tiles[0], bd_1, it_channel_0,
            {0, 0, 0, off + (uint32_t)K47_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, S2MM, attn_tiles[1], bd_1, it_channel_0,
            {0, 0, 0, off + (uint32_t)V47_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);

        move_weights(seq, s.DQ() + 2 * s.DK(), s.D, off_k, block_bytes);

        seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
        seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
        seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
        seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
    }

    void move_kv_cache(npu_sequence* seq, uint32_t L) {
        const uint32_t row = s.DH * (s.num_kv_heads / 2);
        if (kv_bf16) {
            const uint32_t rows = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK;
            const size_t k_src[2] = {K03_offset, K47_offset};
            const size_t v_src[2] = {V03_offset, V47_offset};
            for (int col = 0; col < 2; col++) {
                seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, attn_tiles[col], bd_0, it_channel_0,
                    {0, 0, 0, (uint32_t)k_src[col]}, {1, 1, 1, rows * row}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, attn_tiles[col], bd_1, it_channel_1,
                    {0, 0, 0, (uint32_t)v_src[col]}, {1, 1, 1, rows * row}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            }
            return;
        }
        const uint32_t n_bfp16 = v_bfp16_chunks(L);
        const size_t kb_src[2] = {Kb03_offset, Kb47_offset};
        const size_t vb_src[2] = {Vb03_offset, Vb47_offset};
        const size_t k_src[2] = {K03_offset, K47_offset};
        const size_t v_src[2] = {V03_offset, V47_offset};
        const npu_bd_id k_tail_bds[2] = {bd_0, bd_2};
        const npu_bd_id v_tail_bds[2] = {bd_1, bd_3};
        const npu_it_channel tail_chans[2] = {it_channel_0, it_channel_1};
        if (n_bfp16 > 0) {
            const uint32_t b_elems = (uint32_t)((size_t)n_bfp16 * (s.num_kv_heads / 2) * v_bfp16_head_chunk_bytes() / 2);
            for (int col = 0; col < 2; col++) {
                seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, attn_tiles[col], bd_0, it_channel_0,
                    {0, 0, 0, (uint32_t)kb_src[col]}, {1, 1, 1, b_elems}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, attn_tiles[col], bd_1, it_channel_1,
                    {0, 0, 0, (uint32_t)vb_src[col]}, {1, 1, 1, b_elems}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            }
        }
        const size_t tail_row = (size_t)n_bfp16 * L_CHUNK * row;
        for (int col = 0; col < 2; col++) {
            seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, v_tail_tile, k_tail_bds[col], tail_chans[col],
                {0, 0, 0, (uint32_t)(k_src[col] + tail_row)}, {1, 1, 1, (uint32_t)L_CHUNK * row}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(2, kv_cache_arg_idx, MM2S, v_tail_tile, v_tail_bds[col], tail_chans[col],
                {0, 0, 0, (uint32_t)(v_src[col] + tail_row)}, {1, 1, 1, (uint32_t)L_CHUNK * row}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);
        }
    }

    void gen_layer_seq(npu_sequence* seq, uint32_t L) {
        assert(L > 0 && L <= MAX_L + 1);
        seq->clear_cmds();
        send_x(seq);
        send_rms_weights(seq);
        send_rope_rms_weights(seq);
        seq->npu_dma_memcpy_nd(2, xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
            {0, 0, 0, 0}, {1, 1, 1, s.D}, {0, 0, 0, 1}, -1, 0, true);
        receive_kv_cache(seq, L);
        move_kv_cache(seq, L);
        move_weights(seq, s.D, s.DQ(), off_o, block_bytes);
        move_weights(seq, 2 * (size_t)s.intermediate, s.D, off_upgate, block_bytes);
        move_weights(seq, s.D, s.intermediate, off_down, block_bytes);
        seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
        seq->cmds2seq();
    }

    void gen_layer_rtp_seq(npu_sequence* seq, uint32_t L) {
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 4; i++) {
            seq->rtp_write(attn_qk_tiles[i], rtp.l_qk, L);
            seq->rtp_write(attn_qk_tiles[i], rtp.l_qk + 4, v_bfp16_chunks(L));
            seq->rtp_write(attn_kv_tiles[i], rtp.l_kv, L);
            seq->rtp_write(attn_kv_tiles[i], rtp.l_kv + 4, v_bfp16_chunks(L));
        }
        for (int i = 0; i < 16; i++) {
            seq->rtp_write(proj_tiles[i], rtp.proj, 1);
            seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * rtp_available_lock_id, 1);
        }
        seq->rtp_write(rms_tile, rtp.rms, 1);
        seq->rtp_write(rms_tile, CT_lock_address_base + 16 * rtp_available_lock_id, 1);
        seq->cmds2seq();
    }

    /// final norm (or the raw x, PROBE=rawx builds) + lm_head matvec; arg0 logits, 1 weights, 2 x, 3 norm
    void gen_lm_head_seq(npu_sequence* seq) {
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 16; i++) {
            seq->rtp_write(proj_tiles[i], rtp.proj, 0);
            seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * rtp_available_lock_id, 1);
        }
        seq->rtp_write(rms_tile, rtp.rms, 0);
        seq->rtp_write(rms_tile, CT_lock_address_base + 16 * rtp_available_lock_id, 1);
        seq->npu_dma_memcpy_nd(2, 0, S2MM, logits_out_tile, bd_15, it_channel_1,
            {0, 0, 0, 0}, {1, 1, 1, s.vocab_padded}, {0, 0, 0, 1}, -1, 0, true);
        seq->npu_dma_memcpy_nd(2, 2, MM2S, xyr_tile, bd_0, it_channel_0,
            {0, 0, 0, 0}, {1, 1, 1, s.D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(2, 3, MM2S, xyr_tile, bd_1, it_channel_1,
            {0, 0, 0, 0}, {1, 1, 1, s.D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
        move_weights(seq, s.vocab_padded, s.D, 0, lm_block_bytes);
        seq->npu_dma_wait(logits_out_tile, S2MM, it_channel_1);
        seq->cmds2seq();
    }
};
