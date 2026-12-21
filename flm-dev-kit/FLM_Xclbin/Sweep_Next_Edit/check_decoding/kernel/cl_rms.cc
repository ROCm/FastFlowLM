// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "typedef.hpp"

#ifndef CL_ROWS
#define CL_ROWS 9
#endif

// rms_norm and residual_add: the decode's rms_residual.cc bodies, unchanged.
inline void rms_norm(
    bf16 *restrict y,
    const bf16 *restrict x,
    const bf16 *restrict w
){
    _rms_norm<MODEL_DIM>(y, x, w, RMS_NORM_EPS);
}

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

constexpr int w_prod_lock = 0;
constexpr int w_cons_lock = 1;
constexpr int r_prod_lock = 2;
constexpr int r_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

// res_out has no weight buffer, so its locks start at 0
constexpr int ro_r_prod_lock = 0;
constexpr int ro_r_cons_lock = 1;
constexpr int ro_o_prod_lock = 2;
constexpr int ro_o_cons_lock = 3;

AIE_PERSIST_ZERO bool is_o_ping = false;
AIE_PERSIST_ZERO bool is_r_ping = false;

static bf16* next_out(bf16* o0, bf16* o1) {
    is_o_ping = !is_o_ping;
    return is_o_ping ? o0 : o1;
}

extern "C" {

/// One dispatch: w, then CL_ROWS rows x -> rms_norm(x) * w (the decode's input norm).
void cl_rms_in(bf16* w, bf16* r0, bf16* r1, bf16* o0, bf16* o1) {
    _lock_acquire(w_cons_lock);
    for (int t = 0; t < CL_ROWS; t++) {
        bf16* x = (t % 2 == 0) ? r0 : r1;
        _lock_acquire(r_cons_lock);
        _lock_acquire(o_prod_lock);
        bf16* y = next_out(o0, o1);
        rms_norm(y, x, w);
        _lock_release(o_cons_lock);
        _lock_release(r_prod_lock);
    }
    _lock_release(w_prod_lock);
}

/// One dispatch: w, then CL_ROWS rows [o | resid] -> [rms_norm(h1) * w | h1], h1 = o + resid (the decode's
/// residual_add(x_buf, x_buf, x) then rms_norm(y, x_buf, w)).
void cl_rms_mid(bf16* w, bf16* r0, bf16* r1, bf16* o0, bf16* o1) {
    _lock_acquire(w_cons_lock);
    for (int t = 0; t < CL_ROWS; t++) {
        bf16* row = (t % 2 == 0) ? r0 : r1;
        _lock_acquire(r_cons_lock);
        _lock_acquire(o_prod_lock);
        bf16* y = next_out(o0, o1);
        residual_add(y + MODEL_DIM, row + MODEL_DIM, row);
        rms_norm(y, y + MODEL_DIM, w);
        _lock_release(o_cons_lock);
        _lock_release(r_prod_lock);
    }
    _lock_release(w_prod_lock);
}

/// One row [down | h1] -> down + h1 (the decode's last residual_add(y, x_buf, x)).
void cl_res_out(bf16* r0, bf16* r1, bf16* o0, bf16* o1) {
    _lock_acquire(ro_r_cons_lock);
    is_r_ping = !is_r_ping;
    bf16* row = is_r_ping ? r0 : r1;
    _lock_acquire(ro_o_prod_lock);
    bf16* y = next_out(o0, o1);
    residual_add(y, row + MODEL_DIM, row);
    _lock_release(ro_o_cons_lock);
    _lock_release(ro_r_prod_lock);
}

}
