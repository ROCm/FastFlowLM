// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file bonsai_npu_sequence.cpp
/// \brief decode layer and lm_head sequences for FLM_Xclbin/Bonsai/decoding (BONSAI_8B)
/// \note  Same floorplan and DMA pattern as hunyuan_npu_sequence.cpp; what differs: 1-bit weight
///        blocks (1152 B per 32 x 256), 8 kv heads (four per attention column, ATTN_IMPL_2x4x1),
///        the lm_head streams 1-bit blocks like a projection, and the RTP addresses.
#include "bonsai_npu_sequence.hpp"
#include <cassert>

void bonsai_npu_sequence::set_max_length(uint32_t rows) {
    assert(rows % L_CHUNK == 0);
    MAX_L = rows;
    kv_cache_size = (size_t)rows * (desc->DK + desc->DV);
    K03_offset = 0;
    K47_offset = kv_cache_size / 4;
    V03_offset = kv_cache_size / 2;
    V47_offset = 3 * kv_cache_size / 4;
    const size_t vb_block = (size_t)(rows / L_CHUNK) * heads_per_column() * v_bfp16_head_chunk_bytes() / sizeof(bf16);
    Kb03_offset = kv_cache_size;
    Kb47_offset = kv_cache_size + vb_block;
    Vb03_offset = kv_cache_size + 2 * vb_block;
    Vb47_offset = kv_cache_size + 3 * vb_block;
    kv_buffer_size = kv_cache_size + 4 * vb_block;
    // every DMA address below is a 32-bit count of bf16 elements
    assert(kv_buffer_size < (size_t)UINT32_MAX);
}

void bonsai_npu_sequence::_send_x(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, desc->D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
}

/// @brief input_layernorm at 0, post_attention_layernorm at D
void bonsai_npu_sequence::_send_rms_weights(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, desc->D * 2}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
}

/// @brief cos[DH/2] | sin[DH/2] | q_norm[DH] | k_norm[DH]
void bonsai_npu_sequence::_send_rope_rms_weights(npu_sequence* seq) {
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_rms_arg_idx, MM2S, xyr_tile, bd_2, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, desc->DH * 3}, {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
}

/// @brief the new K and V rows into row L - 1 of the four quadrants; the q|k|v weights move in between
void bonsai_npu_sequence::_receive_kv_cache(npu_sequence* seq, uint32_t L) {
    const uint32_t row = quadrant_row();
    const uint32_t off = (L - 1) * row;
    seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tiles[0], bd_0, it_channel_0,
        {0, 0, 0, off + (uint32_t)K03_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
    seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tiles[1], bd_0, it_channel_0,
        {0, 0, 0, off + (uint32_t)V03_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
    seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tiles[0], bd_1, it_channel_0,
        {0, 0, 0, off + (uint32_t)K47_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);
    seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, attn_tiles[1], bd_1, it_channel_0,
        {0, 0, 0, off + (uint32_t)V47_offset}, {1, 1, 1, row}, {0, 0, 0, 1}, -1, 0, true);

    // k, v and q are back to back in the BO (rows K | V | Q): one move
    _move_weights(seq, desc->DK + desc->DV + desc->DQ, desc->D, desc->off_k);

    seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
    seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
    seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
    seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
}

/// @brief a Dout x Din 1-bit matrix to the 16 projection cores, 512 rows per round, double buffered
void bonsai_npu_sequence::_move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t byte_offset) {
    const uint32_t w_offset = (uint32_t)(byte_offset / sizeof(bf16));
    constexpr uint32_t columns = 4;
    constexpr uint32_t cores = columns * 4;
    const uint32_t a_block_size = (uint32_t)(bonsai::Q1_BLOCK_BYTES / sizeof(bf16));
    const uint32_t blocks_per_row = (uint32_t)Din / k;
    assert(Din % k == 0);
    assert(Dout % (m * cores) == 0);
    for (size_t round = 0; round < Dout / m / cores; round++) {
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++) {
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg_idx, MM2S, mvm_tiles[col],
                npu_bd_id(bd_1 + bd_offset), it_channel_0,
                {0, 0, 0, (uint32_t)((round * cores + col * 4) * a_block_size * blocks_per_row + w_offset)},
                {1, 1, 1, 2 * blocks_per_row * a_block_size}, {0, 0, 0, 1}, -1, 0, true, aggressive_cache);
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg_idx, MM2S, mvm_tiles[col],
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

/// @brief the finished chunks of K and V as bfp16, then the chunk holding row L - 1 as bf16 (shim 5)
void bonsai_npu_sequence::_move_kv_cache(npu_sequence* seq, uint32_t L) {
    const uint32_t row = quadrant_row();
    const uint32_t n_bfp16 = v_bfp16_chunks(L);
    const size_t kb_src[2] = {Kb03_offset, Kb47_offset};
    const size_t vb_src[2] = {Vb03_offset, Vb47_offset};
    const size_t k_src[2] = {K03_offset, K47_offset};
    const size_t v_src[2] = {V03_offset, V47_offset};
    const npu_bd_id k_tail_bds[2] = {bd_0, bd_2};
    const npu_bd_id v_tail_bds[2] = {bd_1, bd_3};
    const npu_it_channel tail_chans[2] = {it_channel_0, it_channel_1};
    if (n_bfp16 > 0) {
        const uint32_t b_elems = (uint32_t)((size_t)n_bfp16 * heads_per_column() * v_bfp16_head_chunk_bytes() / sizeof(bf16));
        for (int col = 0; col < 2; col++) {
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_tiles[col], bd_0, it_channel_0,
                {0, 0, 0, (uint32_t)kb_src[col]}, {1, 1, 1, b_elems}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_tiles[col], bd_1, it_channel_1,
                {0, 0, 0, (uint32_t)vb_src[col]}, {1, 1, 1, b_elems}, {0, 0, 0, 1}, -1, 0, false, aggressive_cache);
        }
    }
    const size_t tail_row = (size_t)n_bfp16 * L_CHUNK * row;
    for (int col = 0; col < 2; col++) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, v_tail_tile, k_tail_bds[col], tail_chans[col],
            {0, 0, 0, (uint32_t)(k_src[col] + tail_row)}, {1, 1, 1, (uint32_t)L_CHUNK * row}, {0, 0, 0, 1},
            -1, 0, false, aggressive_cache);
        seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, v_tail_tile, v_tail_bds[col], tail_chans[col],
            {0, 0, 0, (uint32_t)(v_src[col] + tail_row)}, {1, 1, 1, (uint32_t)L_CHUNK * row}, {0, 0, 0, 1},
            -1, 0, false, aggressive_cache);
    }
}

/// @param L the context length including the token being decoded
void bonsai_npu_sequence::gen_layer_seq(npu_sequence* seq, uint32_t L) {
    assert(L > 0 && L + L_CHUNK <= MAX_L);
    seq->clear_cmds();
    _send_x(seq);
    _send_rms_weights(seq);
    _send_rope_rms_weights(seq);
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, desc->D}, {0, 0, 0, 1}, -1, 0, true);
    _receive_kv_cache(seq, L);
    _move_kv_cache(seq, L);
    _move_weights(seq, desc->D, desc->DQ, desc->off_o);
    // up and gate interleaved in 512-row slabs: one 2 x intermediate_size move
    _move_weights(seq, 2 * (size_t)desc->intermediate_size, desc->D, desc->off_upgate);
    _move_weights(seq, desc->D, desc->intermediate_size, desc->off_down);
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}

void bonsai_npu_sequence::gen_layer_rtp_seq(npu_sequence* seq, uint32_t L) {
    assert(L > 0 && L + L_CHUNK <= MAX_L);
    seq->clear_cmds();
    seq->npu_preemption(0);
    for (int i = 0; i < 4; i++) {
        seq->rtp_write(attn_qk_tiles[i], l_qk_address, L);
        seq->rtp_write(attn_qk_tiles[i], l_qk_address + 4, v_bfp16_chunks(L));
        seq->rtp_write(attn_kv_tiles[i], l_kv_address, L);
        seq->rtp_write(attn_kv_tiles[i], l_kv_address + 4, v_bfp16_chunks(L));
    }
    for (int i = 0; i < 16; i++) {
        seq->rtp_write(proj_tiles[i], proj_addr, 1);
        seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * rtp_available_lock_id, 1);
    }
    seq->rtp_write(rms_tile, rms_addr, 1);
    seq->rtp_write(rms_tile, CT_lock_address_base + 16 * rtp_available_lock_id, 1);
    seq->cmds2seq();
}

/// @brief final norm + lm_head on the same overlay: arg0 logits, arg1 lm_head, arg2 x, arg3 model.norm
void bonsai_npu_sequence::gen_lm_head_seq(npu_sequence* seq) {
    const uint32_t vocab = desc->vocab_size_padded;
    seq->clear_cmds();
    seq->npu_preemption(0);
    for (int i = 0; i < 16; i++) {
        seq->rtp_write(proj_tiles[i], proj_addr, 0);
        seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * rtp_available_lock_id, 1);
    }
    seq->rtp_write(rms_tile, rms_addr, 0);
    seq->rtp_write(rms_tile, CT_lock_address_base + 16 * rtp_available_lock_id, 1);
    seq->npu_dma_memcpy_nd(sizeof(bf16), 0, S2MM, logits_out_tile, bd_15, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, vocab}, {0, 0, 0, 1}, -1, 0, true);
    seq->npu_dma_memcpy_nd(sizeof(bf16), 2, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, desc->D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    seq->npu_dma_memcpy_nd(sizeof(bf16), 3, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, desc->D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    _move_weights(seq, vocab, desc->D, 0);
    seq->npu_dma_wait(logits_out_tile, S2MM, it_channel_1);
    seq->cmds2seq();
}
