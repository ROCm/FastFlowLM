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
static bool is_in_ping = false;
static bool is_o_ping = false;
// the softmax sum, fp32 (as in decode): a bf16 one stops growing once a 128-key
// block adds less than half its ulp, after ~1000 blocks of diffuse attention
// (~0.5x at 128K keys, ~0.25x at 256K), so the output came out up to 4x too big.
// A static, not a local: the core's stack has no room left. Zeroed every q round
alignas(aie::vector_decl_align) static float l[lq];

extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        bf16 *__restrict in_ping,
        bf16 *__restrict in_pong,
        bf16 * s,
        bf16 * m,
        float * y,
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
        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) bf16 c[lq];

        // plain locals, not function statics: Peano's loader does not zero .bss,
        // so a static's init guard can read as already done
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<bf16, 64> neg_inf_64 = aie::broadcast<bf16, 64>(-0x1.FEp127f);
        const aie::vector<bf16, lq> one = aie::broadcast<bf16, lq>(1.0f);
        // learned sink (logit units, like the scaled scores): one more key whose
        // value is 0, so it only adds exp(sink - m) to l. The running max starts
        // at it, which also keeps a row whose keys are all masked finite.
        const aie::vector<bf16, lq> sink = aie::broadcast<bf16, lq>((bf16)sink_buffer[0]);

        int i = 0;
        int L_div_l;
        int pointer_block_q = 0;
        int pointer_block_inner_q = 0;
        int pointer_block_k = 0;
        int pointer_block_inner_k = 0;
        int block_location = 0;
        int pointer_block_inner_k_current = 0;
        do{
            aie::store_v(prev_m_local, sink);
            aie::store_v(new_m_local, neg_inf);
            aie::store_v(c, one);
            zero_vectorized<float, lq>(l);
            zero_vectorized<float, lq * dh>(y);

            _lock_acquire(q_cons_lock);
            // apply softmax
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;
            // determine lk
            int window_size = window_size_buffer[0];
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
            int kv_blocks = ((pointer_block_q + 128 + 128 - 1) - pointer_block_k) / 128;
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                // seed the running max with -inf, not prev_m: prev_m is folded
                // back in after the reduction, so the broadcast row fill goes away
                aie::store_v(m,       neg_inf_64);
                aie::store_v(m + 64,  neg_inf_64);
                aie::store_v(m + 128, neg_inf_64);
                aie::store_v(m + 192, neg_inf_64);
                for (int j = 0; j < 8; j++){
                    block_location = block_idx * 8 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 16;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
                    _attn_qk<bf16, bf16, lq/8, dh/8, lk/8, 8, 8, 8>(s + j * lq * lk, q + col * lq * dh, k,
                                                                    m, pointer_block_inner_k, pointer_block_inner_q,
                                                                    pointer_block_inner_k_current);
                    _lock_release(in_prod_lock);
                }
                aie::store_v(new_m_local, aie::max(_block_row_max(m),
                                                   aie::load_v<lq>(prev_m_local)));
                apply_softmax_reorder(s, new_m_local);
                calculate_c(c, prev_m_local, new_m_local);
                calculate_l(l, c, s);
                calculate_y(y, c);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
                    // keys k0..k0+15 hold some row's own 8-key group: rows from q & ~7 on
                    const int k0 = pointer_block_k + (block_idx * 8 + j) * 16;
                    if (k0 + 15 >= (pointer_block_inner_q & ~7) && k0 <= pointer_block_inner_q + 15)
                        _attn_fv_own(y, s + j * lq * lk, v, pointer_block_inner_q, k0);
                    else
                        _attn_fv<bf16, float, lq/8, lk/8, dh/8, 8, 8, 8>(y, s + j * lq * lk, v);
                    _lock_release(in_prod_lock);
                }
                aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                aie::store_v(prev_m_local, prev_m_local_vec);
            }
            _lock_release(q_prod_lock);
            aie::accum<accfloat, lq> sink_acc = aie::mul(aie::sub(sink, aie::load_v<lq>(prev_m_local)), exp_scale);
            aie::accum<accfloat, lq> l_acc;
            l_acc.from_vector(aie::exp2<bf16>(sink_acc.template to_vector<float>()));
            l_acc = aie::add(l_acc, aie::load_v<lq>(l));
            // 1 / l, into c (free after the last block)
            aie::store_v(c, aie::inv(l_acc.template to_vector<bf16>()));
            for (int o_row = 0; o_row < lq / 8; o_row++){
                for (int o_col = 0; o_col < dh / 8; o_col++){
                    _lock_acquire(o_prod_lock);
                    is_o_ping = !is_o_ping;
                    bf16 *o = is_o_ping ? o_ping : o_pong;
                    scale_div_aie(o, c + o_row * 8, y + o_row * 8 * dh + o_col * 64);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}