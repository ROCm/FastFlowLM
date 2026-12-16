// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file gemma4_moe_prefill_attention.cpp
/// \brief Prefill attention on the NPU, see gemma4_moe_prefill_attention.hpp
/// \note The sequences are gemma4_12b_npu_sequence::gen_attn_prefill_global / _swa
///       (FLM_DLL/detail/gemma4_12b_npu) with the 12B's fixed shapes made parameters:
///       q and o row pitches of their own (q sits inside the q|k|v projection's rows
///       here), the kv row pitch, and the kv head of each q head.
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include "gemma4_moe_prefill_attention.hpp"

namespace {
/// RTP slots of the two xclbins (FLM_Xclbin/rtp_addresses.lock.txt), written to every
/// core: absolute position of query row 0, query rounds of 128 rows, the window
struct attn_rtp_t {
    uint32_t l_begin, l_chunks, window;
};
constexpr attn_rtp_t GLOBAL_RTP = {59520, 11520, 59552};   // attention_DH_512_prefill
constexpr attn_rtp_t SLIDING_RTP = {61568, 11904, 61600};  // attention_DH_256_prefill

constexpr uint32_t KV_BLOCK = 128;      // kv rows per BD iteration step
constexpr uint32_t MAX_KV_ITERS = 1024; // BD iteration count limit, in KV_BLOCK steps
constexpr int O_ARG = 0, Q_ARG = 1, KV_ARG = 2;

void write_rtps(npu_sequence* seq, const attn_rtp_t& rtp, uint32_t L_begin, uint32_t chunks, uint32_t window) {
    for (uint32_t row = 2; row < 6; row++) {
        for (uint32_t col = 0; col < 8; col++) {
            const npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, rtp.l_begin, L_begin);
            seq->rtp_write(tile, rtp.l_chunks, chunks);
            seq->rtp_write(tile, rtp.window, window);
        }
    }
}

/// \brief global layer: two units of four shim columns; q in quarters over the outer
///        shims' two channels, one kv head broadcast from IT2 (K on channel 0, V on 1)
void gen_global(npu_sequence* seq, uint32_t L_begin, uint32_t q_rows, uint32_t kv_rows, uint32_t q_stride,
                uint32_t o_stride, uint32_t kv_row, size_t v_base, uint32_t heads, uint32_t kv_heads, uint32_t dh) {
    static constexpr npu_tiles IT[2][4] = {{IT0, IT1, IT2, IT3}, {IT4, IT5, IT6, IT7}};
    static constexpr uint32_t lc = 8, num_cu = 2, cols = 4;
    static constexpr uint32_t rows_per_round = lc * 16;
    const uint32_t group = heads / kv_heads;   // q heads per kv head
    if (heads % num_cu != 0 || group % num_cu != 0 || q_rows % rows_per_round != 0) {
        throw std::runtime_error("gemma4_moe global prefill attention: unsupported shape");
    }
    const uint32_t chunks = q_rows / rows_per_round;
    const uint32_t window = kv_rows;   // as tall as the cache: plain causal

    seq->clear_cmds();
    write_rtps(seq, GLOBAL_RTP, L_begin, chunks, window);

    for (uint32_t head = 0; head < heads / num_cu; head++) {
        // both units' q heads share one kv head (group % num_cu == 0)
        const uint32_t kv_head = head * num_cu / group;
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? Lq - window : 0;
            const uint32_t kv_end = (Lq + 2 * rows_per_round - 1) / rows_per_round * rows_per_round;
            const uint32_t kv_len = kv_end - kv_begin;
            assert(kv_end <= kv_rows && kv_len <= KV_BLOCK * MAX_KV_ITERS);
            const uint32_t bd = (round % 2) * 8;   // double-buffered descriptors

            for (uint32_t cu = 0; cu < num_cu; cu++) {
                const uint32_t h = head * num_cu + cu;
                for (uint32_t col = 0; col < cols; col++) {
                    const uint32_t o_off = h * dh + (round * rows_per_round + col * lc * 4) * o_stride;
                    seq->npu_dma_memcpy_nd(sizeof(bf16), O_ARG, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0,
                                           {0, 0, 0, o_off}, {1, 1, 4 * lc, dh}, {0, 0, o_stride, 1}, -1, 0, true);
                }
                const uint32_t q_off = h * dh + round * rows_per_round * q_stride;
                const npu_tiles q_tile[4] = {IT[cu][0], IT[cu][0], IT[cu][3], IT[cu][3]};
                const npu_it_channel q_chan[4] = {it_channel_0, it_channel_1, it_channel_0, it_channel_1};
                for (uint32_t part = 0; part < 4; part++) {
                    seq->npu_dma_memcpy_nd(sizeof(bf16), Q_ARG, MM2S, q_tile[part], (npu_bd_id)(bd + 1 + part),
                                           q_chan[part], {0, 0, 0, q_off + part * lc * 4 * q_stride},
                                           {1, 1, 4 * lc, dh}, {0, 0, q_stride, 1}, -1, 0, false);
                }
            }

            const uint32_t k_off = kv_head * dh + kv_begin * kv_row;
            seq->npu_dma_memcpy_nd(sizeof(bf16), KV_ARG, MM2S, IT[0][2], (npu_bd_id)(bd + 5), it_channel_0,
                                   {0, 0, 0, k_off}, {1, kv_len / KV_BLOCK, KV_BLOCK, dh},
                                   {0, KV_BLOCK * kv_row, kv_row, 1}, -1, 0, false);
            seq->npu_dma_memcpy_nd(sizeof(bf16), KV_ARG, MM2S, IT[0][2], (npu_bd_id)(bd + 6), it_channel_1,
                                   {0, 0, 0, (uint32_t)(k_off + v_base)}, {1, kv_len / KV_BLOCK, KV_BLOCK, dh},
                                   {0, KV_BLOCK * kv_row, kv_row, 1}, -1, 0, false);

            // drain the previous round while this one is in flight
            if (round > 0) {
                for (uint32_t cu = 0; cu < num_cu; cu++) {
                    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                }
            }
        }
        for (uint32_t cu = 0; cu < num_cu; cu++) {
            for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}

/// \brief sliding layer: four units of two shim columns, two q heads per kv head; q in
///        halves over the first shim's two channels, each pair of units' kv head from
///        the pair's last shim
void gen_sliding(npu_sequence* seq, uint32_t L_begin, uint32_t q_rows, uint32_t kv_rows, uint32_t window,
                 uint32_t q_stride, uint32_t o_stride, uint32_t kv_row, size_t v_base, uint32_t heads,
                 uint32_t kv_heads, uint32_t dh) {
    static constexpr npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    static constexpr uint32_t lc = 16, num_cu = 4, cols = 2, gqa = 2;
    static constexpr uint32_t rows_per_round = lc * 8;
    if (heads % num_cu != 0 || kv_heads * gqa != heads || window % KV_BLOCK != 0 || q_rows % rows_per_round != 0) {
        throw std::runtime_error("gemma4_moe sliding prefill attention: unsupported shape");
    }
    const uint32_t chunks = q_rows / rows_per_round;

    seq->clear_cmds();
    write_rtps(seq, SLIDING_RTP, L_begin, chunks, window);

    for (uint32_t head = 0; head < heads / num_cu; head++) {
        for (uint32_t round = 0; round < chunks; round++) {
            const uint32_t Lq = L_begin + round * rows_per_round;
            const uint32_t kv_begin = Lq > window ? Lq - window : 0;
            // the kernel's own block count: from kv_begin past the round's last query row
            const uint32_t kv_iters = (Lq + 2 * rows_per_round - 1 - kv_begin) / KV_BLOCK;
            assert(kv_begin + kv_iters * KV_BLOCK <= kv_rows && kv_iters <= MAX_KV_ITERS);
            (void)kv_rows;
            const uint32_t bd = (round % 2) * 8;

            for (uint32_t cu = 0; cu < num_cu; cu++) {
                const uint32_t h = head * num_cu + cu;
                for (uint32_t col = 0; col < cols; col++) {
                    const uint32_t o_off = h * dh + (round * rows_per_round + col * lc * 4) * o_stride;
                    seq->npu_dma_memcpy_nd(sizeof(bf16), O_ARG, S2MM, IT[cu][col], (npu_bd_id)(bd + 0), it_channel_0,
                                           {0, 0, 0, o_off}, {1, 1, 4 * lc, dh}, {0, 0, o_stride, 1}, -1, 0, true);
                }
                const uint32_t q_off = h * dh + round * rows_per_round * q_stride;
                const npu_it_channel q_chan[2] = {it_channel_0, it_channel_1};
                for (uint32_t part = 0; part < 2; part++) {
                    seq->npu_dma_memcpy_nd(sizeof(bf16), Q_ARG, MM2S, IT[cu][0], (npu_bd_id)(bd + 1 + part),
                                           q_chan[part], {0, 0, 0, q_off + part * lc * 4 * q_stride},
                                           {1, 1, 4 * lc, dh}, {0, 0, q_stride, 1}, -1, 0, false);
                }
            }

            // units 2i and 2i + 1 carry q heads head * 4 + 2i, + 2i + 1: kv head head * 2 + i
            for (uint32_t i = 0; i < num_cu / gqa; i++) {
                const uint32_t kv_head = head * (num_cu / gqa) + i;
                const uint32_t k_off = kv_head * dh + kv_begin * kv_row;
                seq->npu_dma_memcpy_nd(sizeof(bf16), KV_ARG, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 3), it_channel_0,
                                       {0, 0, 0, k_off}, {1, kv_iters, KV_BLOCK, dh},
                                       {0, KV_BLOCK * kv_row, kv_row, 1}, -1, 0, false);
                seq->npu_dma_memcpy_nd(sizeof(bf16), KV_ARG, MM2S, IT[i * 2 + 1][1], (npu_bd_id)(bd + 4), it_channel_1,
                                       {0, 0, 0, (uint32_t)(k_off + v_base)}, {1, kv_iters, KV_BLOCK, dh},
                                       {0, KV_BLOCK * kv_row, kv_row, 1}, -1, 0, false);
            }

            if (round > 0) {
                for (uint32_t cu = 0; cu < num_cu; cu++) {
                    for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
                }
            }
        }
        for (uint32_t cu = 0; cu < num_cu; cu++) {
            for (uint32_t col = 0; col < cols; col++) seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
        }
    }
    seq->cmds2seq();
}
}  // namespace

gemma4_moe_prefill_attention::gemma4_moe_prefill_attention(npu_xclbin_manager* npu, const std::string& sliding_xclbin,
                                                           const std::string& global_xclbin) {
    sliding_app = npu->register_xclbin(sliding_xclbin)->create_app();
    global_app = npu->register_xclbin(global_xclbin)->create_app();
}

void gemma4_moe_prefill_attention::run_global(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                              buffer<bf16>& cache, int cache_rows, int pos0, int L, int heads,
                                              int kv_heads, int DH) {
    if (!global_fits(pos0, L, cache_rows)) throw std::runtime_error("gemma4_moe global prefill attention: cache too short");
    seq_key k;
    k.L_begin = pos0;
    k.q_rows = attn_rows(L);
    k.kv_rows = cache_rows;
    k.window = cache_rows;
    k.q_stride = q_stride;
    k.o_stride = o_stride;
    k.kv_row = kv_heads * DH;
    k.heads = heads;
    k.kv_heads = kv_heads;
    k.DH = DH;
    k.v_base = (size_t)cache_rows * k.kv_row;
    if (!(k == global_seq)) {
        gen_global(global_app.seq(), k.L_begin, k.q_rows, k.kv_rows, k.q_stride, k.o_stride, k.kv_row, k.v_base,
                   k.heads, k.kv_heads, k.DH);
        global_seq = k;
    }
    flm_rt::run run = global_app.create_run(o, q, cache);
    run.start();
    flm::npu::wait_for_completion(run, "gemma4_moe global prefill attention");
}

void gemma4_moe_prefill_attention::reserve_window(int sliding_window, int L, int kv_row) {
    const int rows = sliding_window + attn_rows(L) + ROUND;
    if (rows <= swa_rows && kv_row == swa_row) return;
    swa_rows = std::max(rows, kv_row == swa_row ? swa_rows : 0);
    swa_row = kv_row;
    swa_kv = sliding_app.create_bo_buffer<bf16>((size_t)2 * swa_rows * swa_row);
    swa_kv.sync_to_device();
}

flm_rt::run gemma4_moe_prefill_attention::start_sliding(buffer<bf16>& o, int o_stride, buffer<bf16>& q, int q_stride,
                                                        int L_begin, int L, int heads, int kv_heads, int DH,
                                                        int window) {
    if (window_read_end(L_begin, L) > swa_rows || kv_heads * DH != swa_row) {
        throw std::runtime_error("gemma4_moe sliding prefill attention: window buffer too small");
    }
    seq_key k;
    k.L_begin = L_begin;
    k.q_rows = attn_rows(L);
    k.kv_rows = swa_rows;
    k.window = window;
    k.q_stride = q_stride;
    k.o_stride = o_stride;
    k.kv_row = swa_row;
    k.heads = heads;
    k.kv_heads = kv_heads;
    k.DH = DH;
    k.v_base = (size_t)swa_rows * swa_row;
    if (!(k == sliding_seq)) {
        gen_sliding(sliding_app.seq(), k.L_begin, k.q_rows, k.kv_rows, k.window, k.q_stride, k.o_stride, k.kv_row,
                    k.v_base, k.heads, k.kv_heads, k.DH);
        sliding_seq = k;
    }
    flm_rt::run run = sliding_app.create_run(o, q, swa_kv);
    run.start();
    return run;
}

void gemma4_moe_prefill_attention::wait(flm_rt::run& run) {
    flm::npu::wait_for_completion(run, "gemma4_moe sliding prefill attention");
}
