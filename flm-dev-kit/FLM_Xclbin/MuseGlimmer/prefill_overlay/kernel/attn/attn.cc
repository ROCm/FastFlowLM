// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>
#include "attn_kernel.h"    

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int in_prod_lock = 2;
constexpr int in_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

// Which of ping / pong comes next. File scope (not function statics) so the
// overlay's dispatcher can put them back to ping when the op's DMA chains restart.
static bool is_q_ping = false;
static bool is_in_ping = false;
static bool is_o_ping = false;
// the softmax sum, fp32 (as in decode): a bf16 one stops growing once a 128-key
// block adds less than half its ulp, after ~1000 blocks of diffuse attention
// (~0.5x at 128K keys, ~0.25x at 256K), so the output came out up to 4x too big.
// A static, not a local: the core's stack has no room left. Zeroed every q round
alignas(aie::vector_decl_align) static float l[4][lq];

extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 * q_ping,
        bf16 * q_pong,
        uint8 *__restrict qb,
        bf16 *__restrict in_ping,
        bf16 *__restrict in_pong,
        bf16 * s0,
        bf16 * s1,
        bf16 * s2,
        bf16 * s3,
        bf16 * m0,
        bf16 * m1,
        bf16 * m2,
        bf16 * m3,
        float * y0,
        float * y1,
        float * y2,
        float * y3,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        float * sink_buffer,
        const int row,
        const int col
    ){
        // round to nearest even on every fp32 <-> bf16/bfp16 conversion (default:
        // truncate) -- fixes the cos ~0.92 @8K / ~0.49 @128K drift, see
        // ../../attention_prefill (and /tmp/attn_rne): cos > 0.998 through 8K keys
        aie::set_rounding(aie::rounding_mode::conv_even);
        alignas(aie::vector_decl_align) bf16 prev_m_local[4][lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) bf16 c[lq];

        // plain locals, not function statics: Peano's loader does not zero .bss,
        // so a static's init guard can read as already done
        const aie::vector<bf16, 64> neg_inf_64 = aie::broadcast<bf16, 64>(-0x1.FEp127f);
        bf16 *s_h[4] = {s0, s1, s2, s3};
        bf16 *m_h[4] = {m0, m1, m2, m3};
        float *y_h[4] = {y0, y1, y2, y3};

        int i = 0;
        int L_div_l;
        int pointer_block_q = 0;
        int pointer_block_inner_q = 0;
        int pointer_block_k = 0;
        int pointer_block_inner_k = 0;
        int block_location = 0;
        int pointer_block_inner_k_current = 0;
        do{
            // Pack all 4 Q heads into qb before touching y0/y1 (which alias q0/q1).
            // Release q_prod after heads 0..1 so S2MM 0 can load heads 2..3 into q0/q1,
            // then hold q_prod == 0 while y0/y1 are live until heads 0..1 emit output.
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
            for (int h = 0; h < 4; h++){
                _lock_acquire(q_cons_lock);
                is_q_ping = !is_q_ping;
                bf16 *q_ptr = is_q_ping ? q_ping : q_pong;
                pack_q_bfp16(qb + h * 2304, q_ptr + col * lq * dh);
                if (h < 2) _lock_release(q_prod_lock);
            }
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
            for (int h = 0; h < 4; h++){
                // learned sink (logit units, like the scaled scores): one more key whose
                // value is 0, so it only adds exp(sink - m) to l. The running max starts
                // at it, which also keeps a row whose keys are all masked finite.
#ifdef D1_SET_MASK
                aie::store_v(prev_m_local[h], aie::broadcast<bf16, lq>((bf16)(-0x1.FEp127f)));
#else
                aie::store_v(prev_m_local[h], aie::broadcast<bf16, lq>((bf16)sink_buffer[h]));
#endif
                zero_vectorized<float, lq>(l[h]);
                // Zero as bf16 (same type as q_ping/q_pong) so TBAA orders it after pack_q_bfp16.
                zero_vectorized<bf16, 2 * lq * dh>((bf16 *)y_h[h]);
            }
            // apply softmax
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;
            // determine lk
            int window_size = window_size_buffer[0];
#ifdef D1_SET_MASK
            const bool set_mode = window_size_buffer[1] != 0;
            int set_lo[lq], set_hi[lq];
            int set_S = 0;
            int kv_blocks = 0;
            if (set_mode) {
                const int n = window_size;
                const int ng = window_size_buffer[2];
                set_S = window_size_buffer[3];
                const int end = window_size_buffer[3 + ng];
                for (int r = 0; r < lq; r++) {
                    const int q = pointer_block_inner_q + r;
                    set_lo[r] = 0;
                    set_hi[r] = n;
                    if (q >= end || q < set_S) continue;
                    int a = set_S;
                    for (int g = 1; g <= ng; g++) {
                        const int b = window_size_buffer[3 + g];
                        if (q < b) { set_lo[r] = a; set_hi[r] = b; break; }
                        a = b;
                    }
                }
                pointer_block_k = 0;
                pointer_block_inner_k = -16;
                kv_blocks = ((n + 127) / 128) * 2;
            } else {
                pointer_block_k = pointer_block_q - window_size + 1;
                pointer_block_k = pointer_block_k > 0 ? pointer_block_k / 128 * 128 : 0;
                pointer_block_inner_k = pointer_block_inner_q - window_size;
                pointer_block_inner_k = pointer_block_inner_k > -16 ? pointer_block_inner_k : -16;
                kv_blocks = (((pointer_block_q + 128 + 128 - 1) - pointer_block_k) / 128) * 2;
            }
#else
            // the first key any of the block's rows sees (q - k < window), down to a
            // 128 boundary of the cache: a key block then holds the same keys whatever
            // row the chunk starts at, so a resumed prompt sums them as one prefilled
            // whole does (blocks no row sees are exact no-ops). For window 513 and a
            // chunk on a 128 boundary that is already one: 5 blocks, not 6
            pointer_block_k = pointer_block_q - window_size + 1;
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k / 128 * 128 : 0;
            // determine llk
            pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -16 ? pointer_block_inner_k : -16;
            // Host sends kv_length in 128-key chunks; memtile cuts each into two 64-key blocks.
            int kv_blocks = (((pointer_block_q + 128 + 128 - 1) - pointer_block_k) / 128) * 2;
#endif
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                // seed the running max with -inf, not prev_m: prev_m is folded
                // back in after the reduction, so the broadcast row fill goes away
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                for (int h = 0; h < 4; h++){
                    aie::store_v(m_h[h],       neg_inf_64);
                    aie::store_v(m_h[h] + 64,  neg_inf_64);
                    aie::store_v(m_h[h] + 128, neg_inf_64);
                    aie::store_v(m_h[h] + 192, neg_inf_64);
                }
                for (int j = 0; j < 4; j++){
                    block_location = block_idx * 4 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 16;
                    const int hi = pointer_block_inner_q - pointer_block_inner_k_current;
                    const int lo = pointer_block_inner_k - pointer_block_inner_k_current;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
#ifdef D1_SET_MASK
                    if (set_mode) {
                        pack_k_bfp16_inplace(k);
                        if (pointer_block_inner_k_current + 16 <= set_S) {
                            for (int h = 0; h < 4; h++)
                                _attn_qk_bfp16_unmasked(s_h[h] + j * lq * lk, qb + h * 2304, (const uint8 *)k, m_h[h]);
                        } else {
                            for (int h = 0; h < 4; h++)
                                _attn_qk_bfp16_set(s_h[h] + j * lq * lk, qb + h * 2304, (const uint8 *)k, m_h[h],
                                                   pointer_block_inner_k_current, set_S, set_lo, set_hi);
                        }
                    } else
#endif
                    if (hi < -15 || lo >= 15) {
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                        for (int h = 0; h < 4; h++){
                            bf16 *pS = s_h[h] + j * lq * lk;
                            aie::store_v(pS,       neg_inf_64);
                            aie::store_v(pS + 64,  neg_inf_64);
                            aie::store_v(pS + 128, neg_inf_64);
                            aie::store_v(pS + 192, neg_inf_64);
                        }
                    } else {
                        pack_k_bfp16_inplace(k);
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                        for (int h = 0; h < 4; h++){
                            _attn_qk_bfp16(s_h[h] + j * lq * lk, qb + h * 2304, (const uint8 *)k, m_h[h], hi, lo);
                        }
                    }
                    _lock_release(in_prod_lock);
                }
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                for (int h = 0; h < 4; h++){
                    const aie::vector<bf16, lq> pm = aie::load_v<lq>(prev_m_local[h]);
                    const aie::vector<bf16, lq> nm = aie::max(_block_row_max(m_h[h]), pm);
#ifdef D1_SET_MASK
                    // Lazy rescale (same as d1_set_attention): skip calculate_y when max grew by <= 8/ln2 (~5.545)
                    const bool lazy = (block_idx > 0) &&
                        aie::gt(nm, aie::add(pm, aie::broadcast<bf16, lq>((bf16)5.5451774f))).empty();
                    if (lazy) {
                        aie::store_v(new_m_local, pm);
                        aie::store_v(c, aie::broadcast<bf16, lq>((bf16)1.0f));
                        apply_softmax_reorder_and_l(s_h[h], new_m_local, l[h], c);
                    } else {
                        aie::store_v(new_m_local, nm);
                        calculate_c(c, prev_m_local[h], new_m_local);
                        aie::store_v(prev_m_local[h], nm);
                        apply_softmax_reorder_and_l(s_h[h], new_m_local, l[h], c);
                        if (block_idx > 0) calculate_y(y_h[h], c);
                    }
#else
                    aie::store_v(new_m_local, nm);
                    calculate_c(c, prev_m_local[h], new_m_local);
                    aie::store_v(prev_m_local[h], nm);
                    apply_softmax_reorder_and_l(s_h[h], new_m_local, l[h], c);
                    calculate_y(y_h[h], c);
#endif
                }
                for (int j = 0; j < 4; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
                    // keys k0..k0+15 hold some row's own 8-key group: rows from q & ~7 on
                    const int k0 = pointer_block_k + (block_idx * 4 + j) * 16;
                    const int hi = pointer_block_inner_q - k0;
                    const int lo = pointer_block_inner_k - k0;
#ifdef D1_SET_MASK
                    if (set_mode || (hi >= -15 && lo < 15)) {
#else
                    if (hi >= -15 && lo < 15) {
#endif
#ifdef LFM3_ATTN_FAST_OWN
                        const bool is_own = false;
#else
                        const bool is_own = (k0 + 15 >= (pointer_block_inner_q & ~7) && k0 <= pointer_block_inner_q + 15);
#endif
                        if (is_own) {
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                            for (int h = 0; h < 4; h++)
                                _attn_fv_own(y_h[h], s_h[h] + j * lq * lk, v, pointer_block_inner_q, k0);
                        } else {
                            pack_v_bfp16_inplace(v);
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
                            for (int h = 0; h < 4; h++)
                                _attn_fv_bfp16(y_h[h], s_h[h] + j * lq * lk, (const uint8 *)v);
                        }
                    }
                    _lock_release(in_prod_lock);
                }
            }
#ifndef MUSE_ATTN_ONLY
#pragma clang loop unroll(disable)
#endif
            for (int h = 0; h < 4; h++){
#ifdef D1_SET_MASK
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(aie::load_v<lq>(l[h]));
                aie::store_v(c, aie::inv(l_acc.template to_vector<bf16>()));
#else
                aie::vector<bf16, lq> sink_h = aie::broadcast<bf16, lq>((bf16)sink_buffer[h]);
                aie::accum<accfloat, lq> sink_acc = aie::mul(aie::sub(sink_h, aie::load_v<lq>(prev_m_local[h])), exp_scale);
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(aie::exp2<bf16>(sink_acc.template to_vector<float>()));
                l_acc = aie::add(l_acc, aie::load_v<lq>(l[h]));
                // 1 / l, into c (free after the last block)
                aie::store_v(c, aie::inv(l_acc.template to_vector<bf16>()));
#endif
                for (int o_row = 0; o_row < lq / 8; o_row++){
                    for (int o_col = 0; o_col < dh / 8; o_col++){
                        _lock_acquire(o_prod_lock);
                        is_o_ping = !is_o_ping;
                        bf16 *o = is_o_ping ? o_ping : o_pong;
                        scale_div_aie(o, c + o_row * 8, y_h[h] + o_row * 8 * dh + o_col * 64);
                        _lock_release(o_cons_lock);
                    }
                }
                // y0/y1 are done after h == 1: release q_prod so S2MM 0 overlaps next round's
                // heads 0..1 with heads 2..3 output emission from y2/y3.
                if (h == 1) {
                    _lock_release(q_prod_lock);
                    _lock_release(q_prod_lock);
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}