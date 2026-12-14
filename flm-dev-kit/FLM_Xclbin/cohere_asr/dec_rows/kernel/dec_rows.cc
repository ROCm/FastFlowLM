// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Cohere Transcribe 2 Nano decoder row operations on one core's 256 of the 1024 channels, for the rows (one per decoding
// slot) of a column. rbf: round to nearest even bf16; every op output is rounded, sums are fp32, as the engine's host
// decoder. RTP: [0] mode, [1] rows / slots, [2] flags, then per mode. w: the parameter block, 3 rows of 1024.
//
// MODE_GATE     one output row per input row [a | b]: rbf(rbf(a * sigmoid(a)) * b) (SwiGLU)
// MODE_QKNORM   input row [q | k0 v0 k1 v1 k2 v2 k3 v3] (8 q heads, 4 kv heads of 128; the core has q heads 2 i, 2 i + 1 and
//               k_i, v_i): per head RMSNorm with the q / k weight, RoPE with the row's table; output rows q', [k' | v]
//               (flags 1: no RoPE, 2: q' only). w: rows 0, 1 [cos 64 | sin 64] per row, row 2 [q_w 128 | k_w 128].
// MODE_RESNORM  input row [x | t]: x' = rbf(x + s * t), xn = rbf(rbf(x' * r) * w), r = rsqrt(mean(x'^2) + eps) over all
//               1024 channels (the column's four cores add their sums of squares); output rows x' (optional), xn
// MODE_ATTN     per slot one query row (w rows 0, 1) against the slot's keys, then its values, two rows per input row
//               [row j | row j + 1]: o = sum_j rbf(e_j) v_j / sum_j e_j, e_j = exp(s_j - max s), s_j = q . k_j / sqrt(128),
//               over the rows [first, first + count) (w row 2, per slot). Self-attention rows are [k0 v0 ... k3 v3] and
//               the core's two q heads share k_i, v_i; cross-attention (flags 1) rows are 8 heads of K, then of V.
// MODE_ARGMAX   per slot the first index of the largest of 16384 logits, 2 x 1024 per input row; the column's cores
//               agree on it; output row: the index as an int32 in its first two slots.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>
#include "dec_rows_kernel.h"

// lock ids, as iron/dec_rows_tile.py
constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;
constexpr int rtp_sync_lock = 6;   // set by the host once this call's RTPs are written
constexpr int xs_up_lock = 7;      // this core's running value is in xs[0] (and xs[2])
constexpr int xs_down_lock = 8;    // the column's value is in xs[1] (and xs[3])

constexpr int MODE_GATE = 1, MODE_QKNORM = 2, MODE_RESNORM = 3, MODE_ATTN = 4, MODE_ARGMAX = 5;
constexpr int CORE_ROWS = 4;
constexpr int D = 4 * CH;
constexpr int MAX_KEYS = 512;

// the attention's scores and weights of a slot, per head
alignas(64) static float att_s[2][MAX_KEYS];
alignas(64) static bf16 att_p[2][MAX_KEYS];
alignas(64) static float att_y[2][HD];

/// The sum of the four cores' p for this row: up the column through the exchange buffers, the total back down.
/// The buffers are read and written around lock operations, which are no memory barrier for the compiler: volatile.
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

/// The column's largest value and, among equals, smallest index: the same walk with a pair.
static inline int column_best(float v, int idx, volatile float* xs_own, volatile float* xs_south, int row) {
    if (row > 0) {
        _down_lock_acquire(xs_up_lock);
        const float sv = xs_south[0];
        const int si = ((volatile int*)xs_south)[2];
        if (sv > v || (sv == v && si < idx)) v = sv, idx = si;
    }
    if (row < CORE_ROWS - 1) {
        xs_own[0] = v;
        ((volatile int*)xs_own)[2] = idx;
        _lock_release(xs_up_lock);
        _lock_acquire(xs_down_lock);
        idx = ((volatile int*)xs_own)[3];
    }
    if (row > 0) {
        ((volatile int*)xs_south)[3] = idx;
        _down_lock_release(xs_down_lock);
    }
    return idx;
}

extern "C" {
    void dec_rows(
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
        const int L = rtp[1];
        const int flags = rtp[2];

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

        if (mode == MODE_GATE) {
            for (int j = 0; j < L; j++) {
                const bf16* x_in = x_take();
                bf16* o_out = o_take();
                swiglu_row(o_out, x_in, x_in + CH);
                _lock_release(x_prod_lock);
                _lock_release(o_cons_lock);
            }
        } else if (mode == MODE_QKNORM) {
            const bool rope = (flags & 1) == 0, q_only = (flags & 2) != 0;
            const float eps = *(const float*)(rtp + 4);
            _lock_acquire(w_cons_lock);
            const bf16* qk_w = w + 2 * D;   // the weights: the block's last row
            alignas(64) bf16 tmp[HD];
            for (int j = 0; j < L; j++) {
                const bf16* x_in = x_take();
                const bf16* tab = w + j * HD;
                bf16* o_out = o_take();
                for (int h = 0; h < 2; h++) {
                    const bf16* xh = x_in + h * HD;
                    const float r = rsqrt_f32(sum_squares<HD>(xh) * (1.0f / HD) + eps);
                    if (rope) {
                        norm_scale<HD>(tmp, xh, qk_w, r);
                        rope_head(o_out + h * HD, tmp, tab);
                    } else {
                        norm_scale<HD>(o_out + h * HD, xh, qk_w, r);
                    }
                }
                _lock_release(o_cons_lock);
                if (!q_only) {
                    o_out = o_take();
                    const bf16* k = x_in + CH;
                    const float r = rsqrt_f32(sum_squares<HD>(k) * (1.0f / HD) + eps);
                    if (rope) {
                        norm_scale<HD>(tmp, k, qk_w + HD, r);
                        rope_head(o_out, tmp, tab);
                    } else {
                        norm_scale<HD>(o_out, k, qk_w + HD, r);
                    }
                    copy_n<HD>(o_out + HD, k + HD);
                    _lock_release(o_cons_lock);
                }
                _lock_release(x_prod_lock);
            }
            _lock_release(w_prod_lock);
        } else if (mode == MODE_RESNORM) {
            const bool has_t = flags & 1, emit_x = flags & 2;
            const bf16 s = (bf16)(*(const float*)(rtp + 3));
            const float eps = *(const float*)(rtp + 4);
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
                const float r = rsqrt_f32(total * (1.0f / D) + eps);
                if (emit_x) {
                    bf16* o_out = o_take();
                    copy_n<CH>(o_out, work);
                    _lock_release(o_cons_lock);
                }
                bf16* o_out = o_take();
                norm_scale<CH>(o_out, work, w + row * CH, r);
                _lock_release(o_cons_lock);
            }
            _lock_release(w_prod_lock);
        } else if (mode == MODE_ATTN) {
            const bool cross = flags & 1;
            const float scale = 0.08838834764831845f;   // 1 / sqrt(128)
            _lock_acquire(w_cons_lock);
            const int* info = (const int*)(w + 2 * D);
            for (int s = 0; s < L; s++) {
                const int rows = rtp[5 + s];        // rows that arrive, twice: the keys, then the values (even)
                const int first = info[2 * s], count = info[2 * s + 1];
                const bf16* q = w + s * D + row * CH;
                for (int j = 0; j < rows; j += 2) {
                    const bf16* x_in = x_take();
                    for (int part = 0; part < 2; part++) {
                        const bf16* k = x_in + part * CH;
                        att_s[0][j + part] = dot_head(q, k) * scale;
                        att_s[1][j + part] = dot_head(q + HD, cross ? k + HD : k) * scale;
                    }
                    _lock_release(x_prod_lock);
                }
                const int padded = (rows + VEC - 1) / VEC * VEC;
                float sum[2];
                for (int h = 0; h < 2; h++) {
                    float mx = -3.0e38f;
                    for (int j = first; j < first + count; j++)
                        if (att_s[h][j] > mx) mx = att_s[h][j];
                    // s - max, at least -80 (e^-80 is nothing against the largest weight, 1); rows outside the range: -80
                    for (int j = 0; j < padded; j++) {
                        float d = (j >= first && j < first + count) ? att_s[h][j] - mx : -80.0f;
                        att_s[h][j] = d < -80.0f ? -80.0f : d;
                    }
                    aie::accum<accfloat, VEC> l = aie::zeros<accfloat, VEC>();
                    for (int j = 0; j < padded; j += VEC) {
                        aie::accum<accfloat, VEC> z;
                        z.from_vector(mul16(aie::load_v<VEC>(att_s[h] + j), aie::broadcast<float, VEC>(1.4426950408889634f)));
                        const aie::vector<float, VEC> e = exp2_f32(z);
                        aie::accum<accfloat, VEC> ea;
                        ea.from_vector(e);
                        l = aie::add(l, ea);
                        aie::store_v(att_p[h] + j, ea.template to_vector<bf16>());
                    }
                    // the rows outside the range weigh e^-80 each: not counted
                    float lsum = aie::reduce_add(l.template to_vector<float>());
                    sum[h] = lsum;
                    for (int i = 0; i < HD / VEC; i++) aie::store_v(att_y[h] + i * VEC, aie::zeros<float, VEC>());
                }
                for (int j = 0; j < rows; j += 2) {
                    const bf16* x_in = x_take();
                    for (int part = 0; part < 2; part++) {
                        const int jj = j + part;
                        if (jj < first || jj >= first + count) continue;
                        const bf16* v = x_in + part * CH;
                        axpy_head(att_y[0], cross ? v : v + HD, att_p[0][jj]);
                        axpy_head(att_y[1], v + HD, att_p[1][jj]);
                    }
                    _lock_release(x_prod_lock);
                }
                bf16* o_out = o_take();
                for (int h = 0; h < 2; h++) {
                    const aie::vector<float, VEC> r = aie::broadcast<float, VEC>(1.0f / sum[h]);
                    for (int i = 0; i < HD / VEC; i++) {
                        const aie::accum<accfloat, VEC> o = aie::mul(aie::load_v<VEC>(att_y[h] + i * VEC), r);
                        aie::store_v(o_out + h * HD + i * VEC, o.template to_vector<bf16>());
                    }
                }
                _lock_release(o_cons_lock);
            }
            _lock_release(w_prod_lock);
        } else {   // MODE_ARGMAX
            for (int s = 0; s < L; s++) {
                float best = -3.0e38f;
                int idx = 0;
                for (int m = 0; m < 8; m++) {
                    const bf16* x_in = x_take();
                    for (int part = 0; part < 2; part++) {
                        const bf16* x = x_in + part * CH;
                        const int base = (2 * m + part) * D + row * CH;
                        for (int i = 0; i < CH / VEC; i++) {
                            const bf16 vm = aie::reduce_max(aie::load_v<VEC>(x + i * VEC));
                            const float f = (float)vm;
                            if (f > best) {
                                best = f;
                                for (int e = 0; e < VEC; e++)
                                    if ((float)x[i * VEC + e] == f) {
                                        idx = base + i * VEC + e;
                                        break;
                                    }
                            }
                        }
                    }
                    _lock_release(x_prod_lock);
                }
                idx = column_best(best, idx, xs_own, xs_south, row);
                bf16* o_out = o_take();
                ((int*)o_out)[0] = idx;
                _lock_release(o_cons_lock);
            }
        }
    }
}
