// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <cassert>
#include "models/exaone/exaone_npu_sequence.hpp"
#include "exaone_npu_def.hpp"

struct exaone_npu_sequence::Impl {
    static constexpr npu_tiles xyr_tile = IT2;
    static constexpr npu_tiles attn_tiles[2] = {IT3, IT4};
    static constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};
    static constexpr npu_tiles attn_qk_tiles[4] = {CT03, CT23, CT04, CT24};
    static constexpr npu_tiles attn_kv_tiles[4] = {CT13, CT33, CT14, CT34};
    static constexpr npu_tiles proj_tiles[16] = {CT00, CT10, CT20, CT30,
                                                 CT01, CT11, CT21, CT31,
                                                 CT06, CT16, CT26, CT36,
                                                 CT07, CT17, CT27, CT37};
    static constexpr npu_tiles rms_tile = CT02;

    // buffer arguments of the layer kernel
    static constexpr int xy_arg_idx = 0;
    static constexpr int w_proj_arg_idx = 1;
    static constexpr int w_rms_arg_idx = 2;
    static constexpr int w_rope_arg_idx = 3;
    static constexpr int kv_cache_arg_idx = 4;

    static constexpr int m = 32;        // rows of one weight block
    static constexpr int L_CHUNK = 16;  // KV rows the attention tiles take at a time

    // runtime parameter addresses (build/EXAONE_2_4B{,_Q4K}/xclbins/rtp_addresses.txt)
    static constexpr uint32_t l_qk_address = 6144;
    static constexpr uint32_t l_kv_address = 34048;
    static constexpr uint32_t rms_addr = 54272;

    const exaone_desc& desc;
    const uint32_t D, DH, DQ;
    /// the projection tiles' buffers follow the weight block size, and the runtime parameter with them
    const uint32_t proj_addr = desc.body == flm_q4k ? 33280 : 49664;
    uint32_t MAX_L = 0;
    size_t K03_offset = 0, K47_offset = 0, V03_offset = 0, V47_offset = 0;

    Impl(const exaone_desc& d, uint32_t max_l) : desc(d), D(d.D), DH(d.DH), DQ(d.DQ) { set_max_length(max_l); }

    void set_max_length(uint32_t max_l) {
        MAX_L = max_l;
        const size_t kv_elems = (size_t)max_l * (desc.DK + desc.DV);
        K03_offset = 0;
        K47_offset = kv_elems / 4;
        V03_offset = kv_elems / 2;
        V47_offset = 3 * kv_elems / 4;
    }

    /// `token` must be set for every transfer that a later npu_dma_wait waits on
    void send(npu_sequence* seq, int arg, npu_tiles tile, npu_bd_id bd, npu_it_channel ch, size_t offset, uint32_t len, int pkt,
              bool token = false) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), arg, MM2S, tile, bd, ch, {0, 0, 0, (uint32_t)offset}, {1, 1, 1, len}, {0, 0, 0, 1},
                               pkt, 0, token, aggressive_cache);
    }

    void receive(npu_sequence* seq, int arg, npu_tiles tile, npu_bd_id bd, npu_it_channel ch, size_t offset, uint32_t len) {
        seq->npu_dma_memcpy_nd(sizeof(bf16), arg, S2MM, tile, bd, ch, {0, 0, 0, (uint32_t)offset}, {1, 1, 1, len}, {0, 0, 0, 1},
                               -1, 0, true);
    }

    /// stream a [Din -> Dout] matrix of `block_bytes` per 32 x 256 block to the 16 matrix-vector cores, 512 output rows
    /// per round
    void move_weights(npu_sequence* seq, size_t Dout, size_t Din, size_t byte_offset, size_t block_bytes) {
        const size_t w_offset = byte_offset / sizeof(bf16);
        constexpr uint32_t columns = 4;
        constexpr uint32_t cores = columns * 4;
        // one 32-row block row, in bf16 elements
        const size_t row_elems = Din / QXNX_COL_BLOCK_SIZE * block_bytes / sizeof(bf16);
        assert(Dout % (m * cores) == 0);
        const size_t rounds = Dout / m / cores;
        for (size_t round = 0; round < rounds; round++) {
            const uint32_t bd_offset = (round % 2) * 8;
            for (uint32_t col = 0; col < columns; col++) {
                send(seq, w_proj_arg_idx, mvm_tiles[col], npu_bd_id(bd_1 + bd_offset), it_channel_0,
                     (round * cores + col * 4) * row_elems + w_offset, 2 * row_elems, -1, true);
                send(seq, w_proj_arg_idx, mvm_tiles[col], npu_bd_id(bd_2 + bd_offset), it_channel_1,
                     (round * cores + col * 4 + 2) * row_elems + w_offset, 2 * row_elems, -1, true);
            }
            // a round's two BD sets are reused two rounds later
            if (round > 0)
                wait_weights(seq);
        }
        wait_weights(seq);
    }

    void wait_weights(npu_sequence* seq) {
        for (npu_tiles tile : mvm_tiles) {
            seq->npu_dma_wait(tile, MM2S, it_channel_0);
            seq->npu_dma_wait(tile, MM2S, it_channel_1);
        }
    }

    void gen_layer_rtp_seq(npu_sequence* seq, uint32_t L) {
        assert(L > 0 && L <= MAX_L + 1);
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (int i = 0; i < 4; i++) {
            seq->rtp_write(attn_qk_tiles[i], l_qk_address, L);
            seq->rtp_write(attn_kv_tiles[i], l_kv_address, L);
        }
        for (npu_tiles tile : proj_tiles)
            seq->rtp_write(tile, proj_addr, 1);
        seq->rtp_write(rms_tile, rms_addr, 1);
        seq->cmds2seq();
    }

    void gen_layer_seq(npu_sequence* seq, uint32_t L) {
        assert(L > 0 && L <= MAX_L + 1);
        seq->clear_cmds();

        send(seq, xy_arg_idx, xyr_tile, bd_0, it_channel_0, 0, D, 0);
        send(seq, w_rms_arg_idx, xyr_tile, bd_1, it_channel_1, 0, 2 * D, 0);
        send(seq, w_rope_arg_idx, xyr_tile, bd_2, it_channel_0, 0, DH, 1);
        receive(seq, xy_arg_idx, xyr_tile, bd_10, it_channel_1, 0, D);

        // the new K and V rows (heads 0-3 and 4-7 on the two attention tiles)
        const size_t row = (size_t)(L - 1) * 4 * DH;
        receive(seq, kv_cache_arg_idx, attn_tiles[0], bd_0, it_channel_0, row + K03_offset, 4 * DH);
        receive(seq, kv_cache_arg_idx, attn_tiles[1], bd_0, it_channel_0, row + V03_offset, 4 * DH);
        receive(seq, kv_cache_arg_idx, attn_tiles[0], bd_1, it_channel_0, row + K47_offset, 4 * DH);
        receive(seq, kv_cache_arg_idx, attn_tiles[1], bd_1, it_channel_0, row + V47_offset, 4 * DH);
        // the K|V|pad|Q projection
        const size_t block = get_quantization_byte_size(QXNX_ROW_BLOCK_SIZE * QXNX_COL_BLOCK_SIZE, desc.body);
        move_weights(seq, desc.get_qkv_out_dim(), D, desc.get_qkv_offset(), block);
        for (int i = 0; i < 2; i++) {
            seq->npu_dma_wait(attn_tiles[0], S2MM, it_channel_0);
            seq->npu_dma_wait(attn_tiles[1], S2MM, it_channel_0);
        }

        // the cached keys and values, padded to whole chunks
        const uint32_t kv_len = (L + L_CHUNK - 1) / L_CHUNK * L_CHUNK * 4 * DH;
        send(seq, kv_cache_arg_idx, attn_tiles[0], bd_0, it_channel_0, K03_offset, kv_len, -1);
        send(seq, kv_cache_arg_idx, attn_tiles[1], bd_0, it_channel_0, K47_offset, kv_len, -1);
        send(seq, kv_cache_arg_idx, attn_tiles[0], bd_1, it_channel_1, V03_offset, kv_len, -1);
        send(seq, kv_cache_arg_idx, attn_tiles[1], bd_1, it_channel_1, V47_offset, kv_len, -1);

        move_weights(seq, D, DQ, desc.layer.attn_output.offset, block);
        // up and gate are interleaved into one band based at ffn_up
        move_weights(seq, 2 * desc.intermediate_size, D, desc.layer.ffn_up.offset, block);
        move_weights(seq, D, desc.intermediate_size, desc.layer.ffn_down.offset, block);

        seq->npu_dma_wait(xyr_tile, S2MM, it_channel_1);
        seq->cmds2seq();
    }

    void gen_lm_head_seq(npu_sequence* seq) {
        // the lm_head kernel's own argument order
        constexpr int y_arg = 0, x_arg = 2, rms_arg = 3;
        seq->clear_cmds();
        seq->npu_preemption(0);
        for (npu_tiles tile : proj_tiles)
            seq->rtp_write(tile, proj_addr, 0);
        seq->rtp_write(rms_tile, rms_addr, 0);

        receive(seq, y_arg, IT3, bd_15, it_channel_1, 0, desc.vocab_size_padded);
        send(seq, x_arg, xyr_tile, bd_0, it_channel_0, 0, D, 0);
        send(seq, rms_arg, xyr_tile, bd_1, it_channel_1, 0, D, 0);
        // the weights are argument 1, as in the layer kernel
        move_weights(seq, desc.vocab_size_padded, D, 0, desc.lm_head_chunk_bytes());
        seq->npu_dma_wait(IT3, S2MM, it_channel_1);
        seq->cmds2seq();
    }
};

exaone_npu_sequence::exaone_npu_sequence(const exaone_desc& desc, uint32_t MAX_L) : _impl(new Impl(desc, MAX_L)) {}
exaone_npu_sequence::~exaone_npu_sequence() { delete _impl; }

void exaone_npu_sequence::gen_layer_rtp_seq(npu_sequence* seq, uint32_t L) { _impl->gen_layer_rtp_seq(seq, L); }
void exaone_npu_sequence::gen_layer_seq(npu_sequence* seq, uint32_t L) { _impl->gen_layer_seq(seq, L); }
void exaone_npu_sequence::gen_lm_head_seq(npu_sequence* seq) { _impl->gen_lm_head_seq(seq); }
void exaone_npu_sequence::set_max_length(uint32_t MAX_L) { _impl->set_max_length(MAX_L); }

size_t exaone_npu_sequence::get_k03_offset() const { return _impl->K03_offset; }
size_t exaone_npu_sequence::get_k47_offset() const { return _impl->K47_offset; }
size_t exaone_npu_sequence::get_v03_offset() const { return _impl->V03_offset; }
size_t exaone_npu_sequence::get_v47_offset() const { return _impl->V47_offset; }
