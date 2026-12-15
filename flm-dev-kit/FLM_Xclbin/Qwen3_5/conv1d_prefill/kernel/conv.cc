// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>
#include "conv_kernel.h"

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;
constexpr int l_prod_lock = 6;

// CONV_T > 1: CONV_T tokens per x / o buffer ([CONV_T][256] each) instead of one; w is [7][1024], the 4 tap rows and
// then the 3 conv state rows (the rows before the first token), so the x stream carries exactly L rows (the iron/
// design and the host sequence change with it: iron/conv_aie.py, gen_seq_conv1d's conv_block)
#ifndef CONV_T
#define CONV_T 1
#endif

#if CONV_T > 1
// silu in the block path: 1 = the reciprocal of 1 + exp(-y) in bf16 (exp(-y) is a bf16 exp2 already), 0 = the fp32
// reciprocal of the T = 1 path (emulated lane by lane)
#ifndef CONV_BLK_SILU
#define CONV_BLK_SILU 1
#endif

// One block of CONV_T tokens of this core's 256 channels, 32 channels at a time: the 4 taps stay in registers, and so
// do the 3 rows before the current token, so each output vector loads one x vector. x_hist: the 3 rows before the block.
static inline void _conv_block(bf16* w, bf16* x_hist, bf16* x_in, bf16* o) {
    constexpr int V = 32;
    for (int c = 0; c < 256 / V; c++) {
        const aie::vector<bf16, V> w_0 = aie::load_v<V>(w + c * V);
        const aie::vector<bf16, V> w_1 = aie::load_v<V>(w + 1024 + c * V);
        const aie::vector<bf16, V> w_2 = aie::load_v<V>(w + 1024 * 2 + c * V);
        const aie::vector<bf16, V> w_3 = aie::load_v<V>(w + 1024 * 3 + c * V);
        aie::vector<bf16, V> x_m3 = aie::load_v<V>(x_hist + c * V);
        aie::vector<bf16, V> x_m2 = aie::load_v<V>(x_hist + 256 + c * V);
        aie::vector<bf16, V> x_m1 = aie::load_v<V>(x_hist + 512 + c * V);
        bf16* x_p = x_in + c * V;
        bf16* o_p = o + c * V;
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < CONV_T; t++) {
            aie::vector<bf16, V> x_t = aie::load_v<V>(x_p + t * 256);
            aie::accum<accfloat, V> acc = aie::mul(x_m3, w_0);
            acc = aie::mac(acc, x_m2, w_1);
            acc = aie::mac(acc, x_m1, w_2);
            acc = aie::mac(acc, x_t, w_3);
            aie::vector<bf16, V> y = acc.template to_vector<bf16>();
            aie::vector<float, V> y_scaled = aie::negmul(y, exp_scale);
            aie::vector<bf16, V> y_exp = aie::exp2(y_scaled);
            aie::accum<accfloat, V> y_exp_acc;
            y_exp_acc.from_vector(y_exp);
            y_exp_acc = aie::add(y_exp_acc, (bf16)1.0f);
#if CONV_BLK_SILU == 1
            aie::vector<bf16, V> inv_y = aie::inv(y_exp_acc.template to_vector<bf16>());
            aie::accum<accfloat, V> silu = aie::mul(inv_y, y);
#else
            aie::vector<float, V> inv_y = aie::inv(y_exp_acc.template to_vector<float>());
            aie::accum<accfloat, V> silu = aie::mul(inv_y, acc.template to_vector<float>());
#endif
            aie::store_v(o_p + t * 256, silu.template to_vector<bf16>());
            x_m3 = x_m2;
            x_m2 = x_m1;
            x_m1 = x_t;
        }
    }
}

// q / k l2 norm of a block: the 2 CONV_T heads of 128 channels share one vector 1 / sqrt, and each head takes its
// scale as a bf16 hi + lo pair (two bf16 MACs per vector, ~16 mantissa bits of scale); CONV_BLK_L2=0 = l2_norm per head
#ifndef CONV_BLK_L2
#define CONV_BLK_L2 1
#endif
static_assert(CONV_BLK_L2 == 0 || 2 * CONV_T == 32, "the block l2 norm takes 32 heads per block");

static inline void _l2_norm_block(bf16* o) {
    constexpr int V = 32;
    constexpr int H = 2 * CONV_T;
    alignas(64) float sums[H];
    alignas(64) bf16 s_hi[H];
    alignas(64) bf16 s_lo[H];
    for (int h = 0; h < H; h++) {
        aie::accum<accfloat, V> sq = aie::zeros<accfloat, V>();
        AIE_LOOP_UNROLL_FULL
        for (int i = 0; i < 128 / V; i++) sq = aie::mac_square(sq, aie::load_v<V>(o + h * 128 + i * V));
        sums[h] = aie::reduce_add(sq.template to_vector<float>());
    }
    aie::vector<float, H> v_sum = aie::add(aie::load_v<H>(sums), aie::broadcast<float, H>(1e-6f));
    aie::vector<float, H> v_s = aie::inv(aie::sqrt(v_sum));
    aie::accum<accfloat, H> a_s;
    a_s.from_vector(v_s);
    aie::vector<bf16, H> v_hi = a_s.template to_vector<bf16>();
    aie::accum<accfloat, H> a_lo = aie::sub(a_s, v_hi);
    aie::store_v(s_hi, v_hi);
    aie::store_v(s_lo, a_lo.template to_vector<bf16>());
    for (int h = 0; h < H; h++) {
        const aie::vector<bf16, V> b_hi = aie::broadcast<bf16, V>(s_hi[h]);
        const aie::vector<bf16, V> b_lo = aie::broadcast<bf16, V>(s_lo[h]);
        AIE_LOOP_UNROLL_FULL
        for (int i = 0; i < 128 / V; i++) {
            bf16* p = o + h * 128 + i * V;
            aie::vector<bf16, V> x = aie::load_v<V>(p);
            aie::accum<accfloat, V> a = aie::mul(x, b_hi);
            a = aie::mac(a, x, b_lo);
            aie::store_v(p, a.template to_vector<bf16>());
        }
    }
}
#endif

extern "C" {
#if CONV_T > 1
    void conv(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict x_ping,
        bf16 *__restrict x_pong,
        bf16 *__restrict x,
        bf16 *__restrict w,
        int * L_buffer,
        int row,
        int col
    ){
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_x_ping = false;
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_o_ping = false;

        _lock_acquire(w_cons_lock);
        bf16* w_row = w + row * 256;
        // x: the 3 rows before the block
        for (int j = 0; j < 3; j++) passThrough_aie<bf16, bf16, 256>(x + j * 256, w + 1024 * (4 + j) + row * 256);
        int i = 0;
        int L;
        do {
            _lock_acquire(x_cons_lock);
            _lock_acquire(o_prod_lock);
            is_x_ping = !is_x_ping;
            bf16* x_in = is_x_ping ? x_ping : x_pong;
            is_o_ping = !is_o_ping;
            bf16* o_out = is_o_ping ? o_ping : o_pong;
            _conv_block(w_row, x, x_in, o_out);
            if (col == 0) {
#if CONV_BLK_L2 == 1
                _l2_norm_block(o_out);
#else
                for (int t = 0; t < CONV_T; t++) {
                    l2_norm(o_out + t * 256);
                    l2_norm(o_out + t * 256 + 128);
                }
#endif
            }
            passThrough_aie<bf16, bf16, 768>(x, x_in + (CONV_T - 3) * 256);
            _lock_release(x_prod_lock);
            _lock_release(o_cons_lock);
            i += CONV_T;
            L = L_buffer[0];
        } while (i < L);
        _lock_release(w_prod_lock);
    }
#else
    void conv(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict x_ping,
        bf16 *__restrict x_pong,
        bf16 *__restrict x,
        bf16 *__restrict w,
        int * L_buffer,
        int row,
        int col
    ){
        // Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_x_ping = false;
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_o_ping = false;

        AIE_LOCK_LOOP_CTR i = 0;
        int L;
        for (int j = 0; j < 3; j++){
            _lock_acquire(x_cons_lock);
            is_x_ping = !is_x_ping;
            bf16* x_in = is_x_ping ? x_ping : x_pong;
            bf16* x_write = x + j * 256 + 256;
            passThrough_aie<bf16, bf16, 256>(x_write, x_in);
            _lock_release(x_prod_lock);
        }
        zero_vectorized<bf16, 256>(x);
        _lock_acquire(w_cons_lock);
        bf16* w_0 = w + row * 256;
        bf16* w_1 = w + row * 256 + 1024;
        bf16* w_2 = w + row * 256 + 1024 * 2;
        bf16* w_3 = w + row * 256 + 1024 * 3;
        do {
            int p = i & 0x3;
            _lock_acquire(x_cons_lock);
            _lock_acquire(o_prod_lock);
            is_x_ping = !is_x_ping;
            bf16* x_in = is_x_ping ? x_ping : x_pong;
            bf16* x_write = x + p * 256;
            passThrough_aie<bf16, bf16, 256>(x_write, x_in);
            bf16* x_0 = x + ((p + 1) & 0x3) * 256;
            bf16* x_1 = x + ((p + 2) & 0x3) * 256;
            bf16* x_2 = x + ((p + 3) & 0x3) * 256;
            bf16* x_3 = x + ((p + 0) & 0x3) * 256;

            is_o_ping = !is_o_ping;
            bf16* o_out = is_o_ping ? o_ping : o_pong;
            _conv_kernel(w_0, w_1, w_2, w_3, x_0, x_1, x_2, x_3, o_out);
            _lock_release(x_prod_lock);
            if(col == 0){
                l2_norm(o_out);
                l2_norm(o_out + 128);
            }
            _lock_release(o_cons_lock);
            i++;
            L = L_buffer[0];
        } while(i < L);
        _lock_release(w_prod_lock);
    }
#endif
}