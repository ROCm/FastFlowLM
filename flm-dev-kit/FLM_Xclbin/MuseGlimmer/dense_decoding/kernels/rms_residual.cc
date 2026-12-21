// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "typedef.hpp"



///@brief residual add: y = x + x_buf, and x_buf = y
///@param y: output
///@param x: input
///@param x_buf: copy of x
void residual_add(
    bf16 *restrict y,
    const bf16 *restrict x_buf,
    const bf16 *restrict x
){
    constexpr int vector_size = _fit_lanes<MODEL_DIM / 2, AIE_BF16_LANES>();
    static_assert(MODEL_DIM % (2 * vector_size) == 0);
    bf16 *it_x_0 = const_cast<bf16*>(x);
    bf16 *it_x_1 = const_cast<bf16*>(x) + vector_size;
    bf16 *it_y_0 = const_cast<bf16*>(y);
    bf16 *it_y_1 = const_cast<bf16*>(y) + vector_size;
    bf16 *it_x_buf_0 = const_cast<bf16*>(x_buf);
    bf16 *it_x_buf_1 = const_cast<bf16*>(x_buf) + vector_size;

    for (int i = 0; i < MODEL_DIM / (2 * vector_size); i++) {
        aie::vector<bf16, vector_size> x_vec_0 = aie::load_v<vector_size>(it_x_0);
        aie::vector<bf16, vector_size> x_vec_1 = aie::load_v<vector_size>(it_x_1);
        aie::vector<bf16, vector_size> x_buf_vec_0 = aie::load_v<vector_size>(it_x_buf_0);
        aie::vector<bf16, vector_size> x_buf_vec_1 = aie::load_v<vector_size>(it_x_buf_1);
        auto out_vec_0 = aie::add(x_vec_0, x_buf_vec_0);
        auto out_vec_1 = aie::add(x_vec_1, x_buf_vec_1);
        aie::store_v(it_y_0, out_vec_0);
        aie::store_v(it_y_1, out_vec_1);
        aie::store_v(it_x_buf_0, out_vec_0);
        aie::store_v(it_x_buf_1, out_vec_1);
        it_x_0 += 2 * vector_size;
        it_x_1 += 2 * vector_size;
        it_y_0 += 2 * vector_size;
        it_y_1 += 2 * vector_size;
        it_x_buf_0 += 2 * vector_size;
        it_x_buf_1 += 2 * vector_size;
    }
}
///@brief


// Lock ids, shared with iron/rms_residual.py's lock allocation.
constexpr int w_prod_lock           = 0;
constexpr int w_cons_lock           = 1;
constexpr int y_prod_lock           = 2;
constexpr int y_cons_lock           = 3;
constexpr int x_prod_lock           = 4;
constexpr int x_cons_lock           = 5;
constexpr int rtp_available_lock    = 6;

///@brief Let the y MM2S send the same buffer `sends` times and wait until it
/// has.  Lock values are 6 bits, so more than MAX_LOCK_VALUE sends (the up /
/// gate phase, 2 I / 512 = 78 here) go out in batches.
template<int sends>
inline void _send_y_and_wait(){
    constexpr int batch = 32;
    static_assert(batch <= MAX_LOCK_VALUE);
    for (int sent = 0; sent < sends; sent += batch) {
        const int n = (sends - sent < batch) ? (sends - sent) : batch;
        _lock_release(y_cons_lock, n);
        _lock_acquire(y_prod_lock, n);
    }
}

#ifndef POST_NORM_EPS
#define POST_NORM_EPS RMS_EPS
#endif

///@brief One decoder layer with sandwich norms.
///
/// The norm weights arrive on W_in, one D-long buffer at a time, in the order
/// [input | post_attn | pre_ffn | post_ffn] (all stored as 1 + w).  x is a
/// single buffer: the next producer (o proj, down proj, the next layer's
/// input) only lands after this core released the previous x.
///
///   x_buf = x;            y = rms(x_buf) * w_in                    -> proj x PHASE1_REPEATS times
///   x = rms(o, 1e-8) * w_post_attn;  x_buf += x;  y = rms(x_buf) * w_pre_ffn  -> UP_GATE_REPEATS (batched)
///   x = rms(d, 1e-8) * w_post_ffn;   y = x_buf + x                -> host
static void rms_decoder_layer(
    bf16 *restrict y,
    bf16 *restrict x,
    bf16 *restrict w,
    bf16 *restrict x_buf
){
    // volatile: y is restrict and Peano otherwise drops these header stores
    volatile uint32_t* pkt_id_ptr = reinterpret_cast<volatile uint32_t*>(y + PKT_ID_OFFSET);

    // input norm
    _lock_acquire(x_cons_lock);
    _lock_acquire(w_cons_lock);
    *pkt_id_ptr = pkt_id_rms_to_proj;
    _copy_bf16<MODEL_DIM>(x_buf, x);
    _rms_norm<MODEL_DIM>(y + PKT_PAYLOAD_OFFSET, x_buf, w, RMS_EPS);
    _lock_release(x_prod_lock);
    _lock_release(w_prod_lock);
    _lock_release(y_cons_lock, PHASE1_REPEATS);

    // o proj arrived: post-attention norm, residual, pre-FFN norm
    _lock_acquire(x_cons_lock);
    _lock_acquire(y_prod_lock, PHASE1_REPEATS);
    *pkt_id_ptr = pkt_id_rms_to_proj;
    _lock_acquire(w_cons_lock);
    _rms_norm_inplace<MODEL_DIM>(x, w, POST_NORM_EPS);
    _lock_release(w_prod_lock);
    residual_add(x_buf, x_buf, x);
    _lock_acquire(w_cons_lock);
    _rms_norm<MODEL_DIM>(y + PKT_PAYLOAD_OFFSET, x_buf, w, RMS_EPS);
    _lock_release(w_prod_lock);
    _lock_release(x_prod_lock);
    // nothing else to do until the down projection lands, so block here
    _send_y_and_wait<UP_GATE_REPEATS>();

    // down proj arrived: post-FFN norm, residual, out to the host
    _lock_acquire(x_cons_lock);
    *pkt_id_ptr = pkt_id_rms_to_it;
    _lock_acquire(w_cons_lock);
    _rms_norm_inplace<MODEL_DIM>(x, w, POST_NORM_EPS);
    _lock_release(w_prod_lock);
    residual_add(y + PKT_PAYLOAD_OFFSET, x_buf, x);
    _lock_release(x_prod_lock);
    _lock_release(y_cons_lock, 1);
    _lock_acquire(y_prod_lock, 1);
}


extern "C" {

///@brief One decoder layer on the RMS/residual tile.
///
/// This build has no LM-head mode, so IS_ATTN is not read; the parameter stays
/// so the RTP buffer keeps its address (see iron/rms_residual.py).
void rms_residual(
    bf16 *restrict y,
    bf16 *restrict x,
    bf16 *restrict w,
    bf16 *restrict x_buf,
    int* IS_ATTN
){
    // round to nearest even on fp32 -> bf16 (the core default truncates)
    aie::set_rounding(aie::rounding_mode::conv_even);
    (void)IS_ATTN;
    rms_decoder_layer(y, x, w, x_buf);
}

}
