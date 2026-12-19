// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file muse_glimmer_npu_sequence.cpp
/// \brief instruction sequence of the Muse-Glimmer-1.5-30B decode overlay
/// \note See muse_glimmer_npu_sequence.hpp. The DMA order is the one the kernel's
///       host test was checked with; do not reorder it casually.
#include <algorithm>
#include <iterator>
#include "muse_glimmer_npu_sequence.hpp"

muse_glimmer_npu_sequence::muse_glimmer_npu_sequence(muse_glimmer_desc& desc, uint32_t MAX_L)
    : desc(desc), MAX_L(MAX_L) {}

void muse_glimmer_npu_sequence::_write_attn_rtps(npu_sequence* seq, uint32_t L_attn) {
    for (int i = 0; i < attn_cus; i++) {
        seq->rtp_write(get_tile(attn_qk_rc[i][0], attn_qk_rc[i][1]), l_attn_qk_address, L_attn);
        seq->rtp_write(get_tile(attn_kv_rc[i][0], attn_kv_rc[i][1]), l_attn_kv_address, L_attn);
    }
}

/// x -> rms -> k|v|q|gate -> RoPE + attention -> gate -> o -> sandwich norm -> up|gate
/// -> GLU -> down -> sandwich norm -> y, all inside the overlay; the host streams
/// the weights in that order and takes y back into x.
void muse_glimmer_npu_sequence::gen_layer_seq(npu_sequence* seq, int L, uint32_t window) {
    assert(L > 0 && L <= (int)MAX_L);
    const muse_glimmer_layer_def& W = desc.layer;
    const uint32_t L_attn = std::min((uint32_t)L, window);
    const uint32_t D = desc.D;
    seq->clear_cmds();

    _write_attn_rtps(seq, L_attn);

    // x (packet 0: rms tile)
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, MM2S, xyr_tile, bd_0, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, 0, 0, false, aggressive_cache);
    // [input | post_attention | pre_feedforward | post_feedforward] norms; the rms
    // tile takes one D at a time, the last one after the MLP: not waited on here
    // (packet 1, it1_pkt_id.w_to_rms in FLM_Xclbin/MuseGlimmer/dense_decoding/iron/constants.py)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rms_arg_idx, MM2S, xyr_tile, bd_1, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, 4 * D}, {0, 0, 0, 1}, 1, 0, false, aggressive_cache);
    // cos | sin | q_norm | k_norm (packet 1: RoPE tile)
    seq->npu_dma_memcpy_nd(sizeof(bf16), w_rope_rms_arg_idx, MM2S, xyr_tile, bd_2, it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, (uint32_t)desc.get_rope_rms_elems()}, {0, 0, 0, 1}, 1, 0, true, no_cache);
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);

    // the layer output, back into x
    seq->npu_dma_memcpy_nd(sizeof(bf16), xy_arg_idx, S2MM, xyr_tile, bd_10, it_channel_1,
        {0, 0, 0, 0}, {1, 1, 1, D}, {0, 0, 0, 1}, -1, 0, true);

    _receive_kv(seq, L);
    // k (4 heads) | v (4 heads) | q | gate: one matrix
    _move_weights_q4k(seq, desc.kvqg_stride(), D, W.attn_k.offset);
    _read_kv(seq, (uint32_t)L - L_attn, L_attn);
    _move_weights_q4k(seq, D, desc.DQ, W.attn_output.offset);
    // MLP: [up 256 | gate 256] rounds into the GLU, then down
    _move_weights_q4k(seq, 2 * (size_t)desc.ffn_width, D, W.ffn_up.offset);
    _move_weights_q4k(seq, D, desc.ffn_width, W.ffn_down.offset);

    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);   // y
    seq->cmds2seq();
}

void muse_glimmer_npu_sequence::_receive_kv(npu_sequence* seq, int L) {
    // RoPE sends the new K through shim 3 and V through shim 4, as two halves
    // (column 0's heads, then column 1's): BD 0 = column 0, BD 1 = column 1
    const size_t kv_col_row = desc.kv_col_row();
    const uint32_t row_offset = (uint32_t)((L - 1) * kv_col_row);
    for (int kv = 0; kv < 2; kv++) {
        for (int col = 0; col < attn_cols; col++) {
            const uint32_t block_offset = (uint32_t)desc.kv_block_offset(col, kv, MAX_L);
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, S2MM, kv_write_shim[kv], npu_bd_id(col), it_channel_0,
                {0, 0, 0, block_offset + row_offset}, {1, 1, 1, (uint32_t)kv_col_row}, {0, 0, 0, 1}, -1, 0, true);
        }
    }
}

void muse_glimmer_npu_sequence::_read_kv(npu_sequence* seq, uint32_t first_row, uint32_t L_attn) {
    // 16-token chunks: the rows past the last real one are masked by the kernel.
    // They are at most 15 rows past row L - 1, so past MAX_L they land in the next
    // block or the zero tail (finite either way).
    const size_t kv_col_row = desc.kv_col_row();
    const uint32_t L_padded = (L_attn + muse_glimmer_desc::KV_CHUNK - 1) / muse_glimmer_desc::KV_CHUNK * muse_glimmer_desc::KV_CHUNK;
    assert(first_row + L_padded <= MAX_L + muse_glimmer_desc::KV_TAIL_ROWS);
    const uint32_t data2move = (uint32_t)(L_padded * kv_col_row);
    const uint32_t row_offset = (uint32_t)(first_row * kv_col_row);
    static constexpr npu_bd_id read_bd[2] = {bd_4, bd_5};
    for (int kv = 0; kv < 2; kv++) {
        // K reads start once both K writes of the new row are done, V reads once both V writes are
        for (int col = 0; col < attn_cols; col++) {
            seq->npu_dma_wait(kv_write_shim[kv], S2MM, it_channel_0);
        }
        for (int col = 0; col < attn_cols; col++) {
            seq->npu_dma_memcpy_nd(sizeof(bf16), kv_cache_arg_idx, MM2S, attn_shims[col], read_bd[kv],
                kv == 0 ? it_channel_0 : it_channel_1,
                {0, 0, 0, (uint32_t)desc.kv_block_offset(col, kv, MAX_L) + row_offset}, {1, 1, 1, data2move}, {0, 0, 0, 1},
                -1, 0, false, aggressive_cache);
        }
    }
}

/// One matrix through the 16 proj cores, 32 rows each per round: channel 0 of a
/// column's shim feeds its cores 0, 1 and channel 1 cores 2, 3 (reorder_cpy put
/// those blocks next to each other). Two BD sets ping-pong, so round r + 1 is
/// queued before round r is waited for.
void muse_glimmer_npu_sequence::_move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset) {
    const uint32_t m = QXNX_ROW_BLOCK_SIZE;
    const uint32_t a_block_size = muse_glimmer_desc::Q4K_BLOCK_BYTES / sizeof(bf16);   // in bf16 elements
    const uint32_t blocks_per_row = (uint32_t)(Din / QXNX_COL_BLOCK_SIZE);
    const uint32_t cores = 16;
    assert(Dout % (m * cores) == 0);
    assert(Din % QXNX_COL_BLOCK_SIZE == 0);
    for (size_t round = 0; round < Dout / m / cores; round++) {
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < 4; col++) {
            for (uint32_t ch = 0; ch < 2; ch++) {
                const size_t off = (round * cores + col * 4 + 2 * ch) * (size_t)a_block_size * blocks_per_row + w_offset / sizeof(bf16);
                assert(off < (1ull << 32));
                seq->npu_dma_memcpy_nd(sizeof(bf16), w_proj_arg_idx, MM2S, mvm_tiles[col],
                    npu_bd_id((ch == 0 ? bd_1 : bd_2) + bd_offset), ch == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)off}, {1, 1, 1, 2 * blocks_per_row * a_block_size}, {0, 0, 0, 1},
                    -1, 0, true, aggressive_cache);
            }
        }
        if (round > 0) _wait_proj_weights(seq);
    }
    _wait_proj_weights(seq);
}

/// Wait for one weight task on both channels of each proj shim (0, 1, 6, 7).
void muse_glimmer_npu_sequence::_wait_proj_weights(npu_sequence* seq) {
    for (uint32_t col = 0; col < 4; col++) {
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

/// lm_head.xclbin, ported from qwen3_5vl_npu_sequence::gen_lm_head_seq (Q4_K):
/// x (with the final norm weight behind it) once, then per round of 1024 vocab rows
/// and per column the column's 128 logits out and its weights in two halves, one
/// per shim MM2S channel. Packet ids X_PKT_ID / W_PKT_ID must match
/// FLM_Xclbin/MuseGlimmer/lm_head_npu_bin/iron/q4k_mm.py.
void muse_glimmer_npu_sequence::gen_lm_head_seq(npu_sequence* seq) {
    static constexpr int y_arg_id = 0;
    static constexpr int w_arg_id = 1;
    static constexpr int x_arg_id = 2;
    static constexpr int M_PER_ROUND = 32 * 32;
    static constexpr int M_PER_COL = 32 * 4;
    static constexpr npu_tiles ITs[] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    // rounds of shim BD sets in flight ahead of the y waits
    static constexpr int LOOKAHEAD = 3;
    const uint32_t D = desc.D;
    assert(desc.vocab_size_padded % M_PER_ROUND == 0);
    const int rounds = (int)(desc.vocab_size_padded / M_PER_ROUND);
    // one column's four 32-row block rows, in bf16 units
    const size_t W_PER_COL = (size_t)(M_PER_COL / 32) * (D / 256) * muse_glimmer_desc::Q4K_BLOCK_BYTES / sizeof(bf16);
    const size_t W_PER_ROUND = W_PER_COL * std::size(ITs);
    const size_t W_PER_STREAM = W_PER_COL / 2;   // lm_head_npu_layout put the two halves back to back
    assert(W_PER_ROUND * rounds < (1ull << 32));

    seq->clear_cmds();
    seq->npu_dma_memcpy_nd(sizeof(bf16), x_arg_id, MM2S, ITs[0], npu_bd_id(bd_0), it_channel_0,
        {0, 0, 0, 0}, {1, 1, 1, 2 * D}, {0, 0, 0, 1}, X_PKT_ID, 0, false, aggressive_cache);

    for (int r = 0; r < rounds; r++) {
        const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y = npu_bd_id(bd_1 + bd_offset);
        const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        for (size_t col = 0; col < std::size(ITs); col++) {
            const size_t w_col_offset = r * W_PER_ROUND + col * W_PER_COL;
            const uint32_t y_offset = r * M_PER_ROUND + col * M_PER_COL;
            seq->npu_dma_memcpy_nd(sizeof(bf16), y_arg_id, S2MM, ITs[col], bd_y, it_channel_0,
                {0, 0, 0, y_offset}, {1, 1, 1, (uint32_t)M_PER_COL}, {0, 0, 0, 1},
                NO_PKT, 0, true, aggressive_cache);
            // cores 0 and 1
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_arg_id, MM2S, ITs[col], bd_wa, it_channel_1,
                {0, 0, 0, (uint32_t)w_col_offset}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache);
            // cores 2 and 3; on column 0 this port also carries x, so both flows are packet switched
            seq->npu_dma_memcpy_nd(sizeof(bf16), w_arg_id, MM2S, ITs[col], bd_wb, it_channel_0,
                {0, 0, 0, (uint32_t)(w_col_offset + W_PER_STREAM)}, {1, 1, 1, (uint32_t)W_PER_STREAM}, {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache);
            if (r > LOOKAHEAD - 1) seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
        }
    }
    for (size_t col = 0; col < std::size(ITs); col++) {
        for (int i = 0; i < LOOKAHEAD; i++) seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}
