// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "gemma4_moe_npu_sequence.hpp"

#include <algorithm>
#include <bit>
#include <cassert>

void gemma4_moe_npu_sequence::gen_layer_rtp_seq(npu_sequence* seq, int layer_idx, bf16 layer_scalar, const std::vector<float>& expert_scale){
    seq->clear_cmds();
    // rms: [4] the layer scalar's bf16 bits ([0] is_swa is the kind sequence's)
    const uint32_t scalar_bits = (uint32_t)std::bit_cast<uint16_t>(layer_scalar);
    seq->rtp_write(get_tile(rms_rc[0], rms_rc[1]), rms_swa_address + 4, scalar_bits);
    // router: which layer this is and the per-expert scales, one fp32 RTP write each.
    // The router reads them only after its logits; the previous layer is done with them.
    const npu_tiles router_CT = get_tile(router_rc[0], router_rc[1]);
    seq->rtp_write(router_CT, router_layer_address, (uint32_t)layer_idx);
    for (size_t e = 0; e < expert_scale.size(); e++) {
        seq->rtp_write(router_CT, router_scale_address + 4 * (uint32_t)e, std::bit_cast<uint32_t>(expert_scale[e]));
    }
    seq->cmds2seq();
}

void gemma4_moe_npu_sequence::gen_layer_seq(npu_sequence* seq, uint32_t L, gemma4_moe_layer_type_t type){
    const bool is_swa = gemma4_moe_is_swa_layer(type);
    const auto& pl = desc.proj_layout[type];
    assert(L > 0);
    // The global kv cache is MAX_L rows and not a ring: once it is full, keep overwriting
    // the newest row (wrong but bounded) rather than DMA past the cache.
    if (!is_swa && L > MAX_L) L = MAX_L;
    const uint32_t window = desc.sliding_window;
    seq->clear_cmds();

    for (int i = 0; i < 16; i++){
        seq->rtp_write(proj_tiles[i], proj_swa_address, is_swa ? 1 : 0);
        seq->rtp_write(proj_tiles[i], CT_lock_address_base + 16 * proj_rtp_lock_id, 1); // set lock to 1
    }
    // attention length: global kvbfp tiles receive per-slice (tail << 24) | nblk,
    // sliding tiles receive the last window length
    const uint32_t L_global = std::min(L, MAX_L);
    const uint32_t L_swa = std::min(L, window);
    const auto kvbfp_plan = gemma4_moe_kvbfp::slice_plan(L_global, desc.num_kv_heads, MAX_L);
    seq->rtp_write(get_tile(attn_qk_rc[0][0], attn_qk_rc[0][1]), L_attn_kvbfp_south_address, kvbfp_plan[0].ctl);
    seq->rtp_write(get_tile(attn_kv_rc[0][0], attn_kv_rc[0][1]), L_attn_kvbfp_north_address, kvbfp_plan[1].ctl);
    seq->rtp_write(get_tile(attn_qk_rc[1][0], attn_qk_rc[1][1]), L_attn_kvbfp_south_address, kvbfp_plan[2].ctl);
    seq->rtp_write(get_tile(attn_kv_rc[1][0], attn_kv_rc[1][1]), L_attn_kvbfp_north_address, kvbfp_plan[3].ctl);
    for (int i = 2; i < 4; i++) {
        seq->rtp_write(get_tile(attn_qk_rc[i][0], attn_qk_rc[i][1]), L_swa_attn_qk_address, L_swa);
        seq->rtp_write(get_tile(attn_kv_rc[i][0], attn_kv_rc[i][1]), L_swa_attn_kv_address, L_swa);
    }
    seq->rtp_write(get_tile(rms_rc[0], rms_rc[1]), rms_swa_address, is_swa ? 1 : 0);

    _send_hidden_states(seq);
    _send_rope_rms_weights(seq, is_swa);
    _send_rms_weights(seq);
    // router weights early: IT5 streams them while attention runs
    _send_router_weights(seq);

    // receive y
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        S2MM,
        xyr_tile,
        bd_10,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, desc.D},
        {0, 0, 0, 1},
        -1, 0, true
    );

    // attention: the new K/V row's receive BDs first, then q/k(/v)
    const uint32_t kv_row_new = is_swa ? (L - 1) % window : L - 1;
    _receive_kv_cache(seq, kv_row_new, type);
    _move_weights_q4k(seq, desc.q_dim(type) + desc.k_dim(type) + desc.v_proj_dim(type), desc.D, pl.qkv);
    _wait_kv_cache(seq, is_swa);
    _move_kv_cache(seq, is_swa ? L_swa : L_global, type);
    _move_weights_q4k(seq, desc.D_PAD, desc.q_dim(type), pl.o);

    // Routed expert weight BDs on shim 0, 1, 6, 7: one linear BD per channel, 4 / 5 for
    // round 0 and 12 / 13 for round 1. Written here but not started; the router core
    // patches in the chosen expert's address and starts them with control packets.
    for (int i = 0; i < 4; i++) {
        _setup_expert_q4k(seq, i, 4, pl.experts);
        _setup_expert_q4k(seq, i, 12, pl.experts);
    }

    // dense MLP up/gate, then down (down's last round pushed but not yet waited for)
    _move_weights_q4k(seq, 2 * desc.dense_size, desc.D, pl.up);
    _move_weights_q4k(seq, desc.D_PAD, desc.dense_size, pl.down, false);

    // Tell the router the expert BDs are ready. Only now: the router pushes the
    // routed-expert weight tasks onto the same shim queues as the dense MLP's, behind them.
    const npu_tiles router_CT = get_tile(router_rc[0], router_rc[1]);
    seq->npu_maskwrite(router_CT, 0x32038, 0x1, 0x1);
    seq->rtp_write(router_CT, CT_lock_address_base + 16 * router_shimtile_configure_ready_lock, 1); // set lock to 1
    _wait_proj_weights(seq);

    // wait for y
    seq->npu_dma_wait(xyr_tile, S2MM, it_channel_0);
    seq->cmds2seq();
}

void gemma4_moe_npu_sequence::_send_hidden_states(npu_sequence* seq){
    // x, D_PAD long (rms takes D_PAD per fill; the tail is 0)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        x_arg_id,
        MM2S,
        xyr_tile,
        bd_0,
        it_channel_0,
        {0, 0, 0, 0},
        {1, 1, 1, desc.D_PAD},
        {0, 0, 0, 1},
        20, 0, true, aggressive_cache   // it1_pkt_id.to_rms
    );
    seq->npu_dma_wait(xyr_tile, MM2S, it_channel_0);
}

void gemma4_moe_npu_sequence::_send_rope_rms_weights(npu_sequence* seq, bool is_swa){
    // sliding RoPE on IT3 MM2S 1, global RoPE on MM2S 0 (both it1_pkt_id.to_rope)
    const npu_it_channel ch = is_swa ? it_channel_1 : it_channel_0;
    const uint32_t DH = is_swa ? desc.SWA_DH : desc.DH;
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        rope_rms_arg_id,
        MM2S,
        xyr_tile,
        bd_4,
        ch,
        {0, 0, 0, 0},
        {1, 1, 1, 3 * DH},
        {0, 0, 0, 1},
        21, 0, true, no_cache
    );
    seq->npu_dma_wait(xyr_tile, MM2S, ch);
}

void gemma4_moe_npu_sequence::_send_rms_weights(npu_sequence* seq){
    // the 7 norm vectors, one rms fill each
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        rms_arg_id,
        MM2S,
        xyr_tile,
        bd_1,
        it_channel_1,
        {0, 0, 0, 0},
        {1, 1, 1, (uint32_t)(gemma4_moe_desc::NUM_NORMS * desc.D)},
        {0, 0, 0, 1},
        20, 0, false, aggressive_cache  // it1_pkt_id.to_rms
    );
}

void gemma4_moe_npu_sequence::_send_router_weights(npu_sequence* seq){
    // stored in read order (gemma4_moe_desc::load_layer_weights): one straight read per
    // half, circuit flows IT5 MM2S 0 -> router, MM2S 1 -> router helper
    const uint32_t half = (desc.num_experts / 2) * desc.D;
    for (int h = 0; h < 2; h++) {
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            rms_arg_id,
            MM2S,
            router_w_tile,
            h == 0 ? bd_12 : bd_13,
            h == 0 ? it_channel_0 : it_channel_1,
            {0, 0, 0, (uint32_t)desc.router_w_offset[h]},
            {1, 1, 1, half},
            {0, 0, 0, 1},
            -1, 0, false, aggressive_cache
        );
    }
}

void gemma4_moe_npu_sequence::_receive_kv_cache(npu_sequence* seq, uint32_t row, gemma4_moe_layer_type_t type){
    // RoPE (global: IT2 S2MM 0) sends NUM_KV_HEADS 1040-byte (520 bf16) kvbfp records;
    // SWA RoPE (IT2 S2MM 1) sends the new token's BF16 K row then V row.
    const bool is_swa = gemma4_moe_is_swa_layer(type);
    if (!is_swa) {
        const uint32_t blk = row / gemma4_moe_kvbfp::BLOCK_TOKENS;
        const uint32_t slot = row % gemma4_moe_kvbfp::BLOCK_TOKENS;
        const uint32_t hstride = static_cast<uint32_t>(gemma4_moe_kvbfp::head_stride_bf16(MAX_L));
        for (uint32_t h = 0; h < desc.num_kv_heads; h++) {
            const uint32_t dst_off = h * hstride + blk * gemma4_moe_kvbfp::BLOCK_BF16 + slot * 4;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                kv_cache_arg_id,
                S2MM,
                kv_in_tile,
                h == 0 ? bd_0 : bd_1,
                it_channel_0,
                {0, 0, 0, dst_off},
                {1, 1, gemma4_moe_kvbfp::CHUNKS_PER_RECORD, 4},
                {0, 0, 32, 1},
                -1, 0, true
            );
        }
        return;
    }
    const npu_it_channel ch = it_channel_1;
    const uint32_t DK = desc.k_dim(type);
    const uint32_t row_offset = row * DK;
    const uint32_t v_offset = _kv_rows(type) * DK;
    for (int kv = 0; kv < 2; kv++) {
        seq->npu_dma_memcpy_nd(
            sizeof(bf16),
            kv_cache_arg_id,
            S2MM,
            kv_in_tile,
            kv == 0 ? bd_0 : bd_1,
            ch,
            {0, 0, 0, row_offset + (kv == 0 ? 0 : v_offset)},
            {1, 1, 1, DK},
            {0, 0, 0, 1},
            -1, 0, true
        );
    }
}

void gemma4_moe_npu_sequence::_wait_kv_cache(npu_sequence* seq, bool is_swa){
    const npu_it_channel ch = is_swa ? it_channel_1 : it_channel_0;
    seq->npu_dma_wait(kv_in_tile, S2MM, ch);
    seq->npu_dma_wait(kv_in_tile, S2MM, ch);
}

void gemma4_moe_npu_sequence::_move_kv_cache(npu_sequence* seq, uint32_t L, gemma4_moe_layer_type_t type){
    const bool is_swa = gemma4_moe_is_swa_layer(type);
    if (!is_swa) {
        // Four linear kvbfp block streams: head 0 halves on IT2 MM2S 0/1 (pkt 12),
        // head 1 halves on IT4 MM2S 0/1 (pkt 16).
        const auto plan = gemma4_moe_kvbfp::slice_plan(L, desc.num_kv_heads, MAX_L);
        const npu_tiles tiles[4] = {kv_out_tile_global, kv_out_tile_global, kv_out_tile_swa, kv_out_tile_swa};
        const npu_bd_id bds[4] = {bd_8, bd_9, bd_8, bd_9};
        const npu_it_channel chs[4] = {it_channel_0, it_channel_1, it_channel_0, it_channel_1};
        const int pkts[4] = {12, 12, 16, 16};
        for (int s = 0; s < 4; s++) {
            if (plan[s].len_bf16 == 0) continue;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                kv_cache_arg_id,
                MM2S,
                tiles[s],
                bds[s],
                chs[s],
                {0, 0, 0, plan[s].offset_bf16},
                {1, 1, 1, plan[s].len_bf16},
                {0, 0, 0, 1},
                pkts[s], 0, true, aggressive_cache
            );
        }
        for (int s = 0; s < 4; s++) {
            if (plan[s].len_bf16 == 0) continue;
            seq->npu_dma_wait(tiles[s], MM2S, chs[s]);
        }
        return;
    }
    // Sliding window: four BF16 streams, whole 16-row chunks from row 0.
    const uint32_t DK = desc.k_dim(type);
    const uint32_t half = DK / 2;
    const uint32_t L_padded = std::min((L + L_CHUNK - 1) / L_CHUNK * L_CHUNK, _kv_rows(type));
    const uint32_t v_offset = _kv_rows(type) * DK;
    const npu_tiles tiles[2] = {is_swa ? kv_out_tile_swa : kv_out_tile_global, is_swa ? kv_out_tile_global : kv_out_tile_swa};
    const int pkt_ids[2] = {is_swa ? 13 : 12, is_swa ? 14 : 16};
    // rows per BD dimension: a BD's middle dimension wraps at 1023, its outer one is inferred
    // from the length. Past 16K rows the rows go as a 256-row-block BD plus the rest.
    constexpr uint32_t BIG = 256;
    const bool split = L_padded / L_CHUNK > 1023;
    const uint32_t parts = split ? 2 : 1;
    const uint32_t part_rows[2] = {split ? L_padded / BIG * BIG : L_padded, split ? L_padded % BIG : 0};
    const uint32_t part_block[2] = {split ? BIG : (uint32_t)L_CHUNK, (uint32_t)L_CHUNK};
    for (int cu = 0; cu < 2; cu++) {
        for (uint32_t p = 0; p < parts; p++) {
            const uint32_t rows = part_rows[p];
            if (rows == 0) continue;
            const uint32_t row0 = p == 0 ? 0 : part_rows[0];
            const uint32_t blk = part_block[p];
            for (int kv = 0; kv < 2; kv++) {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16),
                    kv_cache_arg_id,
                    MM2S,
                    tiles[cu],
                    npu_bd_id((kv == 0 ? bd_8 : bd_9) + 2 * (int)p),
                    kv == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (kv == 0 ? 0u : v_offset) + row0 * DK + (uint32_t)cu * half},
                    {1, rows / blk, blk, half},
                    {0, blk * DK, DK, 1},
                    pkt_ids[cu], 0, false, aggressive_cache
                );
            }
        }
    }
}

/// One routed expert's weight BDs on proj shim `col` (0-3): channel 0 gets BD bd_id,
/// channel 1 BD bd_id + 1, each one linear read of half an expert. Points at expert 0;
/// the router patches in the chosen expert's address and pushes the BDs onto the queues.
void gemma4_moe_npu_sequence::_setup_expert_q4k(npu_sequence* seq, int col, int bd_id, size_t w_exp_offset){
    const uint32_t channel_bytes = (uint32_t)(desc.expert_bytes / 2);
    // SHIM_6_CONTROL_RES_PKT in the router kernel
    constexpr int SHIM_6_CONTROL_RES_PKT = 30;
    for (int ch = 0; ch < 2; ch++) {
        seq->npu_dma_memcpy_nd(
            sizeof(uint8_t),
            proj_arg_id,
            MM2S,
            mvm_tiles[col],
            npu_bd_id(bd_id + ch),
            ch == 0 ? it_channel_0 : it_channel_1,
            {0, 0, 0, (uint32_t)(w_exp_offset + (size_t)ch * channel_bytes)},
            {1, 1, 1, channel_bytes},
            {0, 0, 0, 1},
            -1, 0, false,
            aggressive_cache,
            SHIM_6_CONTROL_RES_PKT, false
        );
    }
}

void gemma4_moe_npu_sequence::_move_weights_q4k(npu_sequence* seq, size_t Dout, size_t Din, size_t w_offset, bool wait_last_round){
    const int m = 32;
    const int k = 256;
    const uint32_t columns = 4;
    const uint32_t elems = m * k;
    const uint32_t a_block_size = elems * 37 / 64 / sizeof(bf16);   // one Q4_K block in bf16 units
    const uint32_t blocks_per_row = (uint32_t)(Din / k);
    const uint32_t cores = columns * 4;
    assert(Dout % (m * cores) == 0 && Dout / m / cores > 0);
    for (size_t round = 0; round < Dout / m / cores; round++){
        const uint32_t bd_offset = (round % 2) * 8;
        for (uint32_t col = 0; col < columns; col++){
            for (int half = 0; half < 2; half++) {
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16),
                    proj_arg_id,
                    MM2S,
                    mvm_tiles[col],
                    npu_bd_id((half == 0 ? bd_1 : bd_2) + bd_offset),
                    half == 0 ? it_channel_0 : it_channel_1,
                    {0, 0, 0, (uint32_t)((round * cores + col * 4 + 2 * half) * a_block_size * blocks_per_row + w_offset / sizeof(bf16))},
                    {1, 1, 1, 2 * blocks_per_row * a_block_size},
                    {0, 0, 0, 1},
                    -1, 0, true, aggressive_cache
                );
            }
        }
        if (round > 0){
            _wait_proj_weights(seq);
        }
    }
    if (wait_last_round) {
        _wait_proj_weights(seq);
    }
}

/// Wait for one weight task on both channels of each proj shim (0, 1, 6, 7).
void gemma4_moe_npu_sequence::_wait_proj_weights(npu_sequence* seq){
    for (uint32_t col = 0; col < 4; col++){
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_0);
        seq->npu_dma_wait(mvm_tiles[col], MM2S, it_channel_1);
    }
}

void gemma4_moe_npu_sequence::gen_lm_head_seq(npu_sequence* seq){
    static constexpr int y_arg_id = 0;
    static constexpr int w_arg_id = 1;
    static constexpr int lm_x_arg_id = 2;
    static constexpr int M_PER_ROUND = 16 * 32;
    static constexpr int M = 16;
    static constexpr int M_PER_COL = M * 4;
    static constexpr int COLS = 8;
    static constexpr npu_tiles ITs[COLS] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    // the two flows that share IT0's MM2S 0 (X_PKT_ID / W_PKT_ID in lm_head_npu_bin/iron)
    static constexpr int X_PKT_ID = 0;
    static constexpr int W_PKT_ID = 1;
    static constexpr int NO_PKT = -1;
    // rounds of shim BD ping-pong; also how far the y waits lag the y issues
    static constexpr int LOOKAHEAD = 3;
    const uint32_t D = desc.D;
    const uint32_t VOCAB = desc.vocab_size_padded;
    assert(VOCAB % M_PER_ROUND == 0 && D % 256 == 0);
    const int rounds = VOCAB / M_PER_ROUND;
    // lm_head.weight is 16 x 256 q8 blocks: 17/16 byte per weight; / 2 for bf16 units
    const size_t W_PER_COL = (size_t)M_PER_COL * D * 17 / 16 / 2;
    const size_t W_PER_ROUND = W_PER_COL * COLS;
    const size_t W_PER_STREAM = W_PER_COL / 2;

    seq->clear_cmds();
    const uint32_t softcap_bits = std::bit_cast<uint32_t>(desc.final_logit_softcapping);
    for (int row = 0; row < 4; row++){
        for (int col = 0; col < COLS; col++){
            seq->rtp_write(get_tile(row + 2, col), lm_head_softcap_address, softcap_bits);
        }
    }
    // x = [hidden D | model.norm.weight D]: the hidden state at 0, the norm at D_PAD
    // (the layer reads D_PAD of x, so the norm cannot follow the hidden state directly)
    seq->npu_dma_memcpy_nd(
        sizeof(bf16),
        lm_x_arg_id,
        MM2S,
        ITs[0],
        npu_bd_id(bd_0),
        it_channel_0,
        {0, 0, 0, 0},
        {1, 2, D / 256, 256},
        {0, desc.D_PAD, 256, 1},
        X_PKT_ID, 0, false, aggressive_cache
    );

    for (int r = 0; r < rounds; r++) {
        const int bd_offset = (r % (LOOKAHEAD + 1)) * 3;
        const npu_bd_id bd_y  = npu_bd_id(bd_1 + bd_offset);
        const npu_bd_id bd_wa = npu_bd_id(bd_2 + bd_offset);
        const npu_bd_id bd_wb = npu_bd_id(bd_3 + bd_offset);
        for (int col = 0; col < COLS; col++){
            const size_t w_col_offset = r * W_PER_ROUND + col * W_PER_COL;
            const uint32_t y_offset = r * M_PER_ROUND + col * M_PER_COL;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                y_arg_id,
                S2MM,
                ITs[col],
                bd_y,
                it_channel_0,
                {0, 0, 0, y_offset},
                {1, 1, 1, (uint32_t)M_PER_COL},
                {0, 0, 0, 1},
                -1, 0, true, aggressive_cache
            );
            // cores 0/1 on channel 1, cores 2/3 on channel 0 (shared with x on IT0)
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wa,
                it_channel_1,
                {0, 0, 0, (uint32_t)w_col_offset},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                NO_PKT, 0, false, aggressive_cache
            );
            seq->npu_dma_memcpy_nd(
                sizeof(bf16),
                w_arg_id,
                MM2S,
                ITs[col],
                bd_wb,
                it_channel_0,
                {0, 0, 0, (uint32_t)(w_col_offset + W_PER_STREAM)},
                {1, 1, 1, (uint32_t)W_PER_STREAM},
                {0, 0, 0, 1},
                col == 0 ? W_PKT_ID : NO_PKT, 0, false, aggressive_cache
            );
            if (r > LOOKAHEAD - 1){
                seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
            }
        }
    }
    for (int col = 0; col < COLS; col++){
        for (int i = 0; i < std::min(LOOKAHEAD, rounds); i++){
            seq->npu_dma_wait(ITs[col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}
