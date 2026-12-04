// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __SEQ_GEN_HPP__
#define __SEQ_GEN_HPP__
#pragma once
#include "npu_utils/npu_utils.hpp"
#include "weights_desc.hpp"

// Mirror of qwen3_5vl_npu_sequence::gen_dequant_mm_512 in
// FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.cpp. Keep the two in sync:
// argument order is (L, Din, Dout, ...), and the quantization type used for every
// byte offset must be the one this xclbin's kernel decodes (q4_1 here).
// These are core-local buffer addresses assigned by aie-assign-buffer-addresses,
// so they move whenever the kernel's data layout changes -- the q4_1 dequant core
// is not the same size as the q4_k one, and its even row lands 768 B higher than
// the 54784/54848 the qwen3_5vl runtime uses. After any bitstream rebuild, re-read
// them from
//   build/bitstream/from_iron/dequant_mm.mlir.prj/input_with_addresses.mlir
// (grep for K_div_k_2_7 / rtp_act_2_7 and K_div_k_3_0 / rtp_act_3_0).
// RTP addresses of this folder's builds (build/<MODEL_TYPE>/xclbins/rtp_addresses.txt): the glu_a buffers moved them away from
// the plain Gemma3/dequant_mm_bfp16 builds' addresses. There is no 128-row build (README "GLU pair").
static constexpr uint32_t CT_rtp_address_even_row_m64  = 56576;
static constexpr uint32_t act_rtp_address_even_row_m64 = 9216;
static constexpr uint32_t CT_rtp_address_odd_row_m64   = 49664;
static constexpr uint32_t act_rtp_address_odd_row_m64  = 49728;
static constexpr uint32_t CT_rtp_address_even_row_m32  = 14592;
static constexpr uint32_t act_rtp_address_even_row_m32 = 23552;
static constexpr uint32_t CT_rtp_address_odd_row_m32   = 39424;
static constexpr uint32_t act_rtp_address_odd_row_m32  = 39488;

struct rtp_addresses_t {
    uint32_t ct_even, act_even, ct_odd, act_odd;
};

/// KT_RTP="ct_even,act_even,ct_odd,act_odd" overrides the table, e.g. to run another build of the kernel (the plain
/// Gemma3/dequant_mm_bfp16 xclbins) through the same sequences
inline rtp_addresses_t rtp_addresses_for(uint32_t desired_m) {
    if (const char* env = getenv("KT_RTP")) {
        rtp_addresses_t r{};
        if (sscanf(env, "%u,%u,%u,%u", &r.ct_even, &r.act_even, &r.ct_odd, &r.act_odd) == 4) return r;
        fprintf(stderr, "KT_RTP needs four numbers\n");
        exit(1);
    }
    if (desired_m == 64) {
        return {CT_rtp_address_even_row_m64, act_rtp_address_even_row_m64, CT_rtp_address_odd_row_m64, act_rtp_address_odd_row_m64};
    }
    assert(desired_m == 32);
    return {CT_rtp_address_even_row_m32, act_rtp_address_even_row_m32, CT_rtp_address_odd_row_m32, act_rtp_address_odd_row_m32};
}

enum { ACT_NONE = 0, ACT_SILU = 1, ACT_GELU = 2, ACT_GLU_PAIR = 3 };

/// bytes of 512 output rows of a Q4_1 matrix with `din` inputs
inline size_t band_bytes(size_t din) { return (size_t)512 * din * 5 / 8; }

/// the runtime parameters of all 16 cores
inline void write_rtps(npu_sequence* seq, uint32_t k_slabs, int activation, const rtp_addresses_t& rtp) {
    for (int row = 2; row < 6; row += 2) {
        for (int col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), rtp.ct_even, k_slabs);
            seq->rtp_write(get_tile(row, col), rtp.act_even, activation);
        }
    }
    for (int row = 3; row < 6; row += 2) {
        for (int col = 0; col < 8; col++) {
            seq->rtp_write(get_tile(row, col), rtp.ct_odd, k_slabs);
            seq->rtp_write(get_tile(row, col), rtp.act_odd, activation);
        }
    }
}

/// \brief Y[L, Dout] = act(X W^T) with the weights in 512-row bands `band_stride` bytes apart (band_bytes(Din) for a plain
///        matrix, twice that for the engine's interleaved up / gate). Y is kernel argument `y_arg`, X 1, the weights 2. The same
///        commands as the gemma3 engine's generate_sequence (FLM_DLL/detail/gemma_npu/gemma_bfp_gemm.hpp).
inline void gen_bands_512(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t Dout, size_t weight_offset, size_t band_stride,
                          int act, int y_arg, uint32_t m) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(L % (4 * m) == 0 && Din % 512 == 0 && Dout % 512 == 0);
    const uint32_t row_passes = L / (4 * m);
    const uint32_t bands = Dout / 512;
    const uint32_t x_block_bytes = (Din / 512) * m * 512 * 9 / 8;
    const uint32_t w_group_bytes = 64 * Din * 5 / 8;
    seq->clear_cmds();
    write_rtps(seq, Din / 512, act, rtp_addresses_for(m));
    for (uint32_t i = 0; i < row_passes; i++) {
        for (uint32_t j = 0; j < bands; j++) {
            const uint32_t round = i * bands + j;
            const uint32_t bd_set = (round % 2) * 8;
            const size_t y_offset = (size_t)i * 4 * m * Dout + (size_t)j * 512;
            const size_t w_band = weight_offset + (size_t)j * band_stride;
            for (uint32_t c = 0; c < 4; c++) {
                seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[c], npu_bd_id(2 + bd_set), it_channel_1,
                    {0, 0, 0, (uint32_t)(w_band + (size_t)c * w_group_bytes)}, {1, 1, 1, w_group_bytes}, {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[c + 4], npu_bd_id(4 + bd_set), it_channel_1,
                    {0, 0, 0, (uint32_t)(w_band + (size_t)(c + 4) * w_group_bytes)}, {1, 1, 1, w_group_bytes}, {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache);
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c], npu_bd_id(0 + bd_set), it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * Dout)}, {1, 1, m, 256}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c + 4], npu_bd_id(3 + bd_set), it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * Dout + 256)}, {1, 1, m, 256}, {0, 0, Dout, 1}, -1, 0, true);
                seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[2 * c], npu_bd_id(1 + bd_set), it_channel_0,
                    {0, 0, 0, (uint32_t)((size_t)(i * 4 + c) * x_block_bytes)}, {1, 1, 1, x_block_bytes}, {0, 0, 0, 1}, -1, 0, false);
            }
            if (round > 0) {
                for (int r = 0; r < 4; r++) {
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }
    }
    for (int r = 0; r < 4; r++) {
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

/// \brief P[L, I] = gelu(X Wg^T) * (X Wu^T) on the engine's interleaved up / gate layout: up band j at up_offset + j band_stride,
///        gate band j `gate_delta` bytes after it. One GLU pair (rtp_act 3) per row pass and 512-channel band: pass A sends
///        column c the up and gate blocks of channels 512 j + 64 c + [0, 32), pass B those of [32, 64); the core multiplies
///        and sends [A | B] as a plain pass's Y. README "GLU pair" has the order of the commands and why.
inline void gen_glu_512(npu_sequence* seq, uint32_t L, uint32_t Din, uint32_t I, size_t up_offset, size_t gate_delta,
                        size_t band_stride, int y_arg, uint32_t m) {
    const npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};
    assert(L % (4 * m) == 0 && Din % 512 == 0 && I % 512 == 0);
    const uint32_t row_passes = L / (4 * m);
    const uint32_t bands = I / 512;
    const uint32_t x_block_bytes = (Din / 512) * m * 512 * 9 / 8;
    const uint32_t w_group_bytes = 64 * Din * 5 / 8;
    const uint32_t block_bytes = 32 * 256 * 5 / 8;
    seq->clear_cmds();
    write_rtps(seq, Din / 512, ACT_GLU_PAIR, rtp_addresses_for(m));

    auto wait_y = [&]() {
        for (int r = 0; r < 4; r++) {
            seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
            seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
        }
    };
    // one pass of the pair: the W and X reads, and for pass B also the Y writes. BD set = pass number % 4: a set is written
    // again only two passes later, after the Y of its pair was waited
    auto pass = [&](uint32_t i, uint32_t j, uint32_t half, uint32_t pass_number) {
        const uint32_t base = (pass_number % 4) * 4;
        const size_t w_band = up_offset + (size_t)j * band_stride + (size_t)half * block_bytes;
        for (uint32_t c = 0; c < 8; c++) {
            // [k block, 2 blocks apart][up, gate][5120 B as 4 x 1280 B: a dimension holds at most 1023 words]
            seq->npu_dma_memcpy_nd(1, 2, MM2S, IT[c], npu_bd_id(base + 2), it_channel_1,
                {0, 0, 0, (uint32_t)(w_band + (size_t)c * w_group_bytes)},
                {Din / 256, 2, 4, block_bytes / 4}, {2 * block_bytes, (uint32_t)gate_delta, block_bytes / 4, 1},
                -1, 0, false, aggressive_cache);
        }
        for (uint32_t c = 0; c < 4; c++) {
            seq->npu_dma_memcpy_nd(1, 1, MM2S, IT[2 * c], npu_bd_id(base + 1), it_channel_0,
                {0, 0, 0, (uint32_t)((size_t)(i * 4 + c) * x_block_bytes)}, {1, 1, 1, x_block_bytes}, {0, 0, 0, 1}, -1, 0, false);
        }
        if (half == 0) return;
        const size_t y_offset = (size_t)i * 4 * m * I + (size_t)j * 512;
        for (uint32_t c = 0; c < 4; c++) {
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c], npu_bd_id(base + 0), it_channel_0,
                {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * I)}, {1, 1, m, 256}, {0, 0, I, 1}, -1, 0, true);
            seq->npu_dma_memcpy_nd(2, y_arg, S2MM, IT[c + 4], npu_bd_id(base + 0), it_channel_0,
                {0, 0, 0, (uint32_t)(y_offset + (size_t)c * m * I + 256)}, {1, 1, m, 256}, {0, 0, I, 1}, -1, 0, true);
        }
    };
    for (uint32_t i = 0; i < row_passes; i++) {
        for (uint32_t j = 0; j < bands; j++) {
            const uint32_t pair = i * bands + j;
            pass(i, j, 0, 2 * pair);
            if (pair > 0) wait_y();
            pass(i, j, 1, 2 * pair + 1);
        }
    }
    wait_y();
    seq->cmds2seq();
}

void gen_dequant_mm_512(npu_sequence* seq, const uint32_t L, const uint32_t Din, const uint32_t Dout, const size_t weight_offset, const size_t out_offset, const int rtp_act, const uint32_t desired_m = 64){
    static constexpr npu_tiles IT[8] = {IT0, IT1, IT2, IT3, IT4, IT5, IT6, IT7};

    static constexpr int m = QXNX_ROW_BLOCK_SIZE;
    static constexpr int k = QXNX_COL_BLOCK_SIZE;
    static constexpr uint32_t elems = m * k;
    static constexpr uint32_t desired_k = 512;
    static constexpr uint32_t desired_n = 64;
    //  %K_div_k_2_7 = aie.buffer(%tile_7_2) {address = 54784 : i32, sym_name = "K_div_k_2_7"} : memref<16xi32>
    // %rtp_act_2_7 = aie.buffer(%tile_7_2) {address = 54848 : i32, sym_name = "rtp_act_2_7"} : memref<16xi32>
    // %K_div_k_3_0 = aie.buffer(%tile_0_3) {address = 61696 : i32, sym_name = "K_div_k_3_0"} : memref<16xi32>
    // %rtp_act_3_0 = aie.buffer(%tile_0_3) {address = 61760 : i32, sym_name = "rtp_act_3_0"} : memref<16xi32>

    uint32_t a_block_size = get_quantization_byte_size(m * k, flm_q41);

    const uint32_t blocks_per_row = Din / k;
    int K_div_k = Din / desired_k;

    const uint32_t columns = 8;
    assert(Dout / m / columns > 0);
    assert(Dout % (m * columns) == 0);

    seq->clear_cmds();

    int M_div_m = L / (desired_m * 4); // 4 row-blocks processed per i iteration (IT[col], col=0..3)
    int N_div_n = Dout / desired_n / columns;
    assert(L % (desired_m * 4) == 0);

    const rtp_addresses_t rtp = rtp_addresses_for(desired_m);
    for (int row = 2; row < 6; row+=2){
        for (int col = 0; col < columns; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, rtp.ct_even, K_div_k);
            seq->rtp_write(tile, rtp.act_even, rtp_act);
        }
    }
    for (int row = 3; row < 6; row+=2){
        for (int col = 0; col < columns; col++){
            npu_tiles tile = get_tile(row, col);
            seq->rtp_write(tile, rtp.ct_odd, K_div_k);
            seq->rtp_write(tile, rtp.act_odd, rtp_act);
        }
    }

    // one 128-row x 512-k slab of X is 1024 tiles of 72 B; a block holds K_div_k slabs
    const uint32_t x_slab_bytes = desired_m * desired_k * 9 / 8;
    const uint32_t x_block_bytes = K_div_k * x_slab_bytes;

    for (int i = 0; i < M_div_m; i++){
        for (int j = 0; j < N_div_n; j++){
            int round = i * N_div_n + j;
            int is_pong = round % 2;
            int bd_offset = is_pong * 8;
            uint32_t y_offset = i * desired_m * 4 * Dout + j * desired_n * columns;
            uint32_t x_offset = i * desired_m * 4 * Din;
            int w_offset = get_quantization_byte_size((size_t)j * desired_n * Din * columns, flm_q41) + weight_offset;

            npu_bd_id y_bd_0 = npu_bd_id(0 + bd_offset);
            npu_bd_id y_bd_1 = npu_bd_id(3 + bd_offset);
            npu_bd_id x_bd = npu_bd_id(1 + bd_offset);
            npu_bd_id w_bd_0 = npu_bd_id(2 + bd_offset);
            npu_bd_id w_bd_1 = npu_bd_id(4 + bd_offset);
            for (uint32_t col = 0; col < 4; col++){
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col],
                    w_bd_0,
                    it_channel_1,
                    {0, 0, 0, (uint32_t)(w_offset + get_quantization_byte_size((size_t)col * desired_n * Din, flm_q41))},
                    {1, 1, 1, (uint32_t)get_quantization_byte_size(desired_n * Din, flm_q41)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                seq->npu_dma_memcpy_nd(
                    sizeof(char),
                    2,
                    MM2S,
                    IT[col + 4],
                    w_bd_1,
                    it_channel_1,
                    {0, 0, 0, (uint32_t)(w_offset + get_quantization_byte_size((size_t)col * desired_n * Din, flm_q41) + get_quantization_byte_size(4 * desired_n * Din, flm_q41))},
                    {1, 1, 1, (uint32_t)get_quantization_byte_size(desired_n * Din, flm_q41)},
                    {0, 0, 0, 1},
                    -1, 0, false, aggressive_cache
                );
                // receive y
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col],
                    y_bd_0, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + col * desired_m * Dout + out_offset)},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                seq->npu_dma_memcpy_nd(
                    2, 0,
                    S2MM, IT[col + 4],
                    y_bd_1, it_channel_0,
                    {0, 0, 0, (uint32_t)(y_offset + col * desired_m * Dout + 4 * desired_n + out_offset)},
                    {1, 1, desired_m, desired_n * 4},
                    {0, 0, Dout, 1},
                    -1, 0, true
                );
                // send x: the host stores every 128-row block as bfp16ebs8 tiles in exactly the order the core eats them
                // (see pack_x_bfp in host.cpp), so all of a block's k slabs are one linear copy
                seq->npu_dma_memcpy_nd(
                    1, 1,
                    MM2S, IT[2 * col],
                    x_bd, it_channel_0,
                    {0, 0, 0, (uint32_t)(((size_t)(i * 4 + col)) * x_block_bytes)},
                    {1, 1, 1, x_block_bytes},
                    {0, 0, 0, 1},
                    -1, 0, false
                );
            }
            if (round > 0){
                for (int r = 0; r < 4; r++){
                    seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
                    seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
                }
            }
        }// end j
    } // end i
    for (int r = 0; r < 4; r++){
        seq->npu_dma_wait(IT[r], S2MM, it_channel_0);
        seq->npu_dma_wait(IT[r + 4], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

#endif
