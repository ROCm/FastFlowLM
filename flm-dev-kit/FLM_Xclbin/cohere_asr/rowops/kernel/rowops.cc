// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano row operations on one core's 192 channels of a column's rows. rbf: round to nearest even
// bf16; every op output is rounded, sums are fp32, as the engine's host code. RTP: [0] mode, [1] rows, then per mode.
//
// MODE_CONV     the conv module between its pointwise products, input row [a | b]:
//                 g[t] = rbf(a[t] * sigmoid(b[t])),  c[t] = rbf(sum_k w[k] * g[t - 4 + k] + bias),
//                 y[t] = rbf(v * sigmoid(v)) with v = rbf(c[t] * bn_a + bn_b)
// MODE_GATE     one output row per input row [a | b]: 1 rbf(rbf(a * sigmoid(a)) * b) (SwiGLU), 2 rbf(a * sigmoid(b)) (GLU),
//               3 rbf(a * sigmoid(a)) (SiLU)
// MODE_QKNORM   input row [q | k], this core's two heads of each: per head RMSNorm over 96 with the q / k weight, then
//               RoPE at the row's position; output rows q', k'
// MODE_RESNORM  input row [x | t]: x' = rbf(x + s * t), xn = rbf(rbf(x' * r) * w) with r = rsqrt(mean(x'^2) + eps) over
//               all 768 channels; output rows x' (optional), xn. The four cores of a column add their sums of squares
//               through the exchange buffers: up the column, and the total back down.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>
#include "rowops_kernel.h"

// lock ids, as iron/rowops_tile.py
constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;
constexpr int rtp_sync_lock = 6;   // set by the host once this call's RTPs are written
constexpr int xs_up_lock = 7;      // this core's running sum is in xs[0]
constexpr int xs_down_lock = 8;    // the column's sum is in xs[1]

constexpr int MODE_CONV = 0, MODE_GATE = 1, MODE_QKNORM = 2, MODE_RESNORM = 3;
constexpr int CORE_ROWS = 4;

/// The sum of the four cores' p for this row. Core r adds its p to the sum of the cores below (in the south core's
/// buffer), hands it up, and takes the total back from the core above. The buffers are read and written around lock
/// operations, which are no memory barrier for the compiler: volatile.
static inline float column_sum(float p, volatile float* xs_own, volatile float* xs_south, int row) {
    float u = p;
    if (row > 0) {
        _down_lock_acquire(xs_up_lock);
        u = xs_south[0] + p;
    }
    float total = u;
    if (row < CORE_ROWS - 1) {
        xs_own[0] = u;
        _lock_release(xs_up_lock);
        _lock_acquire(xs_down_lock);
        total = xs_own[1];
    }
    if (row > 0) {
        xs_south[1] = total;
        _down_lock_release(xs_down_lock);
    }
    return total;
}

extern "C" {
    void rowops(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict x_ping,
        bf16 *__restrict x_pong,
        bf16 *__restrict work,
        bf16 *__restrict w,
        int * rtp,
        float * xs_own,
        float * xs_south,
        int row
    ){
        // Peano's loader does not zero .bss: the ping / pong selectors live in .data
        AIE_PERSIST_ZERO static bool is_x_ping = false;
        AIE_PERSIST_ZERO static bool is_o_ping = false;

        aie::set_rounding(aie::rounding_mode::conv_even);

        _lock_acquire(rtp_sync_lock);
        const int mode = rtp[0];
        const int L = rtp[1];      // output rows of this column's segment (QKNORM, RESNORM: input rows)

        auto x_take = [&]() -> const bf16* {
            _lock_acquire(x_cons_lock);
            is_x_ping = !is_x_ping;
            return is_x_ping ? x_ping : x_pong;
        };
        auto o_take = [&]() -> bf16* {
            _lock_acquire(o_prod_lock);
            is_o_ping = !is_o_ping;
            return is_o_ping ? o_ping : o_pong;
        };

        if (mode == MODE_CONV) {
            const int lead = rtp[2];   // zero rows before the first input row (4 at the start of the sequence, else 0)
            const int n_in = rtp[3];   // input rows that arrive; zero rows after them
            const int skip = rtp[4];   // test only: 1 no GLU gate (g = a), 2 no BatchNorm, 4 no SiLU
            _lock_acquire(w_cons_lock);
            const bf16* taps = w + row * CH;                                    // tap k at taps + k * 4 * CH
            const bf16* bias = w + TAPS * 4 * CH + row * CH;
            const float* bn_a = (const float*)(w + (TAPS + 1) * 4 * CH) + row * CH;
            const float* bn_b = (const float*)(w + (TAPS + 3) * 4 * CH) + row * CH;
            const int feeds = L + TAPS - 1;
            int p = 0;
            for (int f = 0; f < feeds; f++) {
                bf16* slot = work + p * CH;   // the newest row of the ring
                if (f >= lead && f < lead + n_in) {
                    const bf16* x_in = x_take();
                    glu_row(slot, x_in, x_in + CH, skip);
                    _lock_release(x_prod_lock);
                } else {
                    zero_row(slot);
                }
                if (f >= TAPS - 1) {
                    bf16* o_out = o_take();
                    conv_row(o_out, work, p, taps, bias, bn_a, bn_b, skip);
                    _lock_release(o_cons_lock);
                }
                p = p == TAPS - 1 ? 0 : p + 1;
            }
            _lock_release(w_prod_lock);
        } else if (mode == MODE_GATE) {
            const int op = rtp[4];
            for (int j = 0; j < L; j++) {
                const bf16* x_in = x_take();
                bf16* o_out = o_take();
                if (op == 1) swiglu_row(o_out, x_in, x_in + CH);
                else if (op == 2) glu_row(o_out, x_in, x_in + CH, 0);
                else silu_row(o_out, x_in);
                _lock_release(x_prod_lock);
                _lock_release(o_cons_lock);
            }
        } else if (mode == MODE_QKNORM) {
            const bool rope = (rtp[4] & 1) == 0;
            const float eps = *(const float*)(rtp + 6);
            _lock_acquire(w_cons_lock);
            alignas(64) bf16 tmp[HD];
            for (int j = 0; j < L; j++) {
                const bf16* x_in = x_take();
                const bf16* tab = w + 4 * CH + j * HD;   // parameter row 1 on: [cos 48 | sin 48] per row of the segment
                for (int part = 0; part < 2; part++) {   // q, then k
                    bf16* o_out = o_take();
                    for (int h = 0; h < CH / HD; h++) {
                        const bf16* xh = x_in + part * CH + h * HD;
                        const float r = rsqrt_f32(sum_squares<HD>(xh) * (1.0f / HD) + eps);
                        if (rope) {
                            norm_scale<HD>(tmp, xh, w + part * HD, r);
                            rope_head(o_out + h * HD, tmp, tab);
                        } else {
                            norm_scale<HD>(o_out + h * HD, xh, w + part * HD, r);
                        }
                    }
                    _lock_release(o_cons_lock);
                }
                _lock_release(x_prod_lock);
            }
            _lock_release(w_prod_lock);
        } else {   // MODE_RESNORM
            const bool has_t = rtp[4] & 1, emit_x = rtp[4] & 2;
            const bf16 s = (bf16)(*(const float*)(rtp + 5));
            const float eps = *(const float*)(rtp + 6);
            _lock_acquire(w_cons_lock);
            for (int j = 0; j < L; j++) {
                const bf16* x_in = x_take();
                for (int i = 0; i < CH / VEC; i++) {
                    aie::accum<accfloat, VEC> acc;
                    acc.from_vector(aie::load_v<VEC>(x_in + i * VEC));
                    if (has_t) acc = aie::mac(acc, aie::load_v<VEC>(x_in + CH + i * VEC), s);
                    aie::store_v(work + i * VEC, acc.template to_vector<bf16>());
                }
                _lock_release(x_prod_lock);
                const float total = column_sum(sum_squares<CH>(work), xs_own, xs_south, row);
                const float r = rsqrt_f32(total * (1.0f / (4 * CH)) + eps);
                if (emit_x) {
                    bf16* o_out = o_take();
                    copy_row(o_out, work);
                    _lock_release(o_cons_lock);
                }
                bf16* o_out = o_take();
                norm_scale<CH>(o_out, work, w + row * CH, r);
                _lock_release(o_cons_lock);
            }
            _lock_release(w_prod_lock);
        }
    }
}
