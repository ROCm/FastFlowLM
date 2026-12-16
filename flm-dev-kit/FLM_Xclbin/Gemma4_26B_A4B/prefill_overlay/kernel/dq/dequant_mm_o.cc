// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "dequant_mm_bfp16.h"

extern "C" {

    void dequant_mm_o(
        bf16 * y_ping,
        bf16 * y_pong,
        bf16 * x_ping,
        bf16 * x_pong,
        uint8 * qw_ping,
        uint8 * qw_pong,
        uint8 * w_s0,
        uint8 * w_s1,
        uint8 * xc,
        float * y_acc,
        int * K_div_k,
        int * rtp_activate
    ) {
        // Both cores of a row pair dequantise their n pair of BOTH n slices of the
        // k slice into bfp16 tiles (slice 0 in the even tile, slice 1 in the odd
        // tile), rendezvous, then each multiplies its own 128 x rows against the 64 n
        // of both slices: every x chunk is streamed once per k slice, not once per
        // n slice.
        // Rows per core row of this dispatch, in m_slice (16-row) groups: RTP word 1. The host sequence
        // writes it (and rewrites the memtile BD lengths to match) while this core is already in its next
        // call, parked on the first weight tile, so it is read only once the weights of the dispatch have
        // arrived (below). Unwritten / out of range = the full block.
        // every conversion of this call (Q4_K scale/min and weight narrowing, the weight and x bfp16 conversion, the
        // y narrowing) rounds to nearest even: the design's default mode, floor, biases each of them downwards.
        // The mode is put back before the call returns, as the GLU epilogue below already did for itself.
        const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
        int m_div_m_slice = NPU_M_TILE / m_slice;
        // ping/pong parity: every call toggles each flag an even number of times, so it is `false` at every call
        // start; local flags stay in registers (the global byte flags cost ~30 cycles per toggle)
        bool is_qw_ping = false, is_x_ping = false, is_y_ping = false;
        int k_div_k_slice = NPU_K_TILE / k_slice;

        // XB (act bit 8): x arrives as bfp16 A tiles already, one m16 group (both 128 k chunks, the
        // layout convert_x_chunk writes) per DMA buffer, read in place; the second buffer overlaps
        // the first XB_Y_SHIFT floats of y_acc, which moves up by as much (m <= 112)
        bool xb = false;
        float *yb = y_acc;
        int k = 0;
        do {
            for (int j = 0; j < k_div_k_slice; j++){
                for (int p = 0; p < 2; p++){
                    _down_lock_acquire(qw_cons_lock, 1);
                    is_qw_ping = !is_qw_ping;
                    uint8* qw_using = is_qw_ping ? qw_ping : qw_pong;
                    uint8* w_slice = p == 0 ? w_s0 : w_s1;
                    static_assert(Q4_META_BYTES <= XC2_BYTES);
                    _Q4_K_bfp16_relaid((bfp16ebs8*)(w_slice + 1 * W_REGION_BYTES), qw_using, 16, (bf16*)xc);
                    _down_lock_release(qw_prod_lock, 1);
                }

                // Barrier A: both halves of both w slices are written.
                _down_lock_release(sync_lock, 1);
                _lock_acquire(sync_lock, 1);

                {
                    int mr = ((volatile int *)K_div_k)[1];
                    m_div_m_slice = ((unsigned)(mr - 1) < (unsigned)(NPU_M_TILE / m_slice)) ? mr : NPU_M_TILE / m_slice;
                    xb = (((volatile int *)rtp_activate)[0] & DQ_ACT_XB) != 0;
                    yb = xb ? y_acc + XB_Y_SHIFT : y_acc;
                    // XB: a call takes K_div_k * m / 16 buffers, odd for odd m / 16: the parity
                    // goes on from the dispatch's previous call (RTP, zeroed with every dispatch)
                    if (xb && k == 0 && j == 0) is_x_ping = (((volatile int *)K_div_k)[DQ_RTP_XB_PAR] & 1) != 0;
                }
                for (int i = 0; i < m_div_m_slice; i++){
                    const uint8 *xa = xc;
                    if (xb) {
                        _lock_acquire(x_cons_lock);
                        is_x_ping = !is_x_ping;
                        xa = (const uint8 *)x_ping + (is_x_ping ? 0 : XC2_BYTES);
                    } else {
                        for (int v = 0; v < 2; v++){
                            _lock_acquire(x_cons_lock);
                            is_x_ping = !is_x_ping;
                            const bf16 *x = is_x_ping ? x_ping : x_pong;
                            convert_x_chunk(x, xc + v * XC_BYTES);
                            _lock_release(x_prod_lock);
                        }
                    }
                    if (k == 0 && j == 0) mm_aie_bfp16<true>(yb + i * m_slice * NPU_N_TILE, xa, w_s0, w_s1);
                    else mm_aie_bfp16<false>(yb + i * m_slice * NPU_N_TILE, xa, w_s0, w_s1);
                    if (xb) _lock_release(x_prod_lock);
                }
                // Barrier B: neither core reads the w slices any more.
                _down_lock_release(sync_lock, 1);
                _lock_acquire(sync_lock, 1);
            }
            k += 1;
        } while (k < K_div_k[0]);
        if (xb) ((volatile int *)K_div_k)[DQ_RTP_XB_PAR] = is_x_ping ? 1 : 0;
        int use_activation = rtp_activate[0] & 0xFF;
        if (use_activation == 3 || use_activation == 4){
            // one chunk per m8 row group: [up | gate] n8 tiles in, 4 fused n8 tiles out
            const int glu_rt = m_div_m_slice * 2;
            // every narrowing below rounds to nearest even (the design's default, floor, biases a chain of six
            // roundings by about -1%); the mode is put back for the next dispatch's x conversion / y narrowing
            const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
            for (int i = 0; i < glu_rt; i++){
                _lock_acquire(y_prod_lock);
                is_y_ping = !is_y_ping;
                bf16 *y = is_y_ping ? y_ping : y_pong;
                if (use_activation == 4) {
                    if (rtp_activate[0] & DQ_ACT_YB) glu_chunk_aie<true, true>(yb + i * (8 * 64), y);
                    else glu_chunk_aie<true>(yb + i * (8 * 64), y);
                }
                else glu_chunk_aie<false>(yb + i * (8 * 64), y);
                _lock_release(y_cons_lock);
            }
            aie::set_rounding(old_rnd);
            aie::set_rounding(kernel_rnd);
            return;
        }
        const int y_num_rt = m_div_m_slice * (m_slice * NPU_N_TILE / y_slice);
        for (int i = 0; i < y_num_rt; i++){
            _lock_acquire(y_prod_lock);
            is_y_ping = !is_y_ping;
            bf16 *y = is_y_ping ? y_ping : y_pong;
            
            passThrough_aie<float, bf16>(yb + i * y_slice, y);
            if (use_activation == 1){
                silu_aie(y, y, y_slice);
            }
            else if (use_activation == 2){
                gelu_aie(y, y, y_slice);
            }
            _lock_release(y_cons_lock);
        }
        aie::set_rounding(kernel_rnd);
    }
}