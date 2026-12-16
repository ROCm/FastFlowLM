// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>
#include "attn_kernel.h"

// Core rounding mode: its power-on default is floor (toward minus infinity), which biases every narrowing of an accumulator
// or fp32 value to bf16 / bfp16 downwards. Select round-to-nearest-even for the duration of the call, restore on return.
struct KernelRneScope {
    aie::rounding_mode saved;
    inline __attribute__((always_inline)) KernelRneScope() { saved = aie::swap_rounding(aie::rounding_mode::conv_even); }
    inline __attribute__((always_inline)) ~KernelRneScope() { aie::set_rounding(saved); }
};
#define KERNEL_RNE_SCOPE KernelRneScope _kernel_rne_scope;

// VA_PROF (profiling builds only; output is wrong): bit 0 skips QK, 1 the max / rescale step, 2 exp, 3 PV
#ifndef VA_PROF
#define VA_PROF 0
#endif

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int in_prod_lock = 2;
constexpr int in_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

constexpr int row_groups = rows_per_core / 8;


// mx is relative to the running max already: does any row's block max pass lazy_max_step
inline __attribute__((always_inline)) bool max_moves(const bf16 *__restrict mx) {
    aie::vector<bf16, 64> up = aie::load_v<64>(mx);
#pragma clang loop unroll(full)
    for (int g = 1; g < row_groups; g++)
        up = aie::max(up, aie::load_v<64>(mx + g * 64));
    return (float)aie::reduce_max(up) > (float)lazy_max_step;
}

extern "C" {
    // One call runs L_chunks rounds. A round: this core's 64 query rows (8 row groups of 8, bfp16, pre-scaled by
    // 1/sqrt(dh)) against kv_blocks blocks of 64 keys; per block one K buffer and one V^T buffer arrive on in.
    // Keys >= L_valid are masked. Output: per row group, per dh block, one 8 x 8 bf16 piece.
    // m (scratch): [0, 512) block max, [512, 1024) running max, [1024, 2048) the row sums as fp32, all [row group][64].
    void attn(
        bf16 *__restrict o,
        bf16 *__restrict q,
        bf16 *__restrict in_ping,
        bf16 *__restrict in_pong,
        bf16 * s,
        bf16 * m,
        float * y,
        int * kv_blocks_buffer,
        int * L_chunks_buffer,
        int * L_valid_buffer,
        const int row,
        const int col
    ){
        KERNEL_RNE_SCOPE
        static bool is_in_ping AIE_PERSIST_ZERO = false;
        bf16 *mx = m;
        bf16 *mrep = m + row_groups * 64;
        float *l = (float*)(m + 2 * row_groups * 64);
        const aie::vector<bf16, 64> neg_inf = aie::broadcast<bf16, 64>(-0x1.FEp127f);

        int i = 0;
        int L_div_l;
        do{
            for (int g = 0; g < row_groups; g++){
                aie::store_v(mrep + g * 64, aie::zeros<bf16, 64>());
                aie::store_v(l + g * 64, aie::zeros<float, 64>());
            }
            zero_vectorized<float, halves * lq * dh>(y);

            _lock_acquire(q_cons_lock);
            const int kv_blocks = kv_blocks_buffer[0];
            const int L_valid = L_valid_buffer[0];
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                const bf16 *k = is_in_ping ? in_ping : in_pong;
                const int k_block = block_idx * lk_block;
                if (!(VA_PROF & 1)){
                    if (k_block + lk_block <= L_valid){
                        _attn_qk_block<false>(s, mx, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    } else {
                        _attn_qk_block<true>(s, mx, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    }
                }
                _lock_release(in_prod_lock);
                // mrep holds -m (base 2). s and mx are relative to it, so the max moves only where a row's block max
                // passes lazy_max_step; block 0 always sets -m to minus its block max. A move shifts -m, the block's
                // scores and (after block 0) l and y; the shift is taken from the stored bf16 values, so it is exact.
                if (!(VA_PROF & 2) && (block_idx == 0 || max_moves(mx))){
                    const aie::vector<bf16, 64> one = aie::broadcast<bf16, 64>((bf16)1.0f);
                    for (int g = 0; g < row_groups; g++){
                        const aie::vector<bf16, 64> prev = aie::load_v<64>(mrep + g * 64);
                        const aie::vector<bf16, 64> cand = row_max_rep(aie::load_v<64>(mx + g * 64));
                        if (block_idx > 0 && (float)aie::reduce_max(cand) <= (float)lazy_max_step) continue;
                        aie::vector<bf16, 64> next = aie::sub(prev, cand);
                        if (block_idx > 0) next = aie::select(prev, next, aie::gt(cand, lazy_max_step));
                        aie::store_v(mrep + g * 64, next);
                        const aie::vector<float, 64> d = aie::msc(aie::mul(next, one), prev, one).template to_vector<float>();
                        if (block_idx > 0){
                            const aie::vector<bf16, 64> c = aie::exp2<bf16>(d);
                            aie::store_v(l + g * 64, scale_f32(aie::load_v<64>(l + g * 64), c));
                            float *y_g = y + (g / 2) * lq * dh + (g % 2) * dhb * 64;
                            for (int j = 0; j < dhb; j++)
                                aie::store_v(y_g + j * 64, scale_f32(aie::load_v<64>(y_g + j * 64), c));
                        }
                        // the group's 8 score tiles: half g / 2, rows (g % 2) * 8, two tiles per key tile
                        bf16 *s_g = s + (g / 2) * lq * lk_block + (g % 2) * 128;
                        for (int t = 0; t < 2 * nkt; t++){
                            bf16 *p = s_g + (t / 2) * lq * lk + (t % 2) * 64;
                            aie::store_v(p, aie::add(aie::accum<accfloat, 64>(aie::load_v<64>(p)), d).template to_vector<bf16>());
                        }
                    }
                }
                if (!(VA_PROF & 4)) exp_block(s, mrep, l);
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                const bf16 *v = is_in_ping ? in_ping : in_pong;
                if (!(VA_PROF & 8)) _attn_pv_block(y, (const bfp16ebs8*)s, (const bfp16ebs8*)v);
                _lock_release(in_prod_lock);
            }
            _lock_release(q_prod_lock);
            // the previous round's output has long been drained: one acquire per round
            _lock_acquire(o_prod_lock);
            for (int g = 0; g < row_groups; g++){
                const aie::vector<float, 64> inv_l = aie::inv(row_sum_rep(l + g * 64));
                aie::accum<accfloat, 64> inv_acc;
                inv_acc.from_vector(inv_l);
                const aie::vector<bf16, 64> inv_bf = inv_acc.template to_vector<bf16>();
                const float *y_g = y + (g / 2) * lq * dh + (g % 2) * dhb * 64;
                bf16 *o_g = o + g * dhb * 64;
                for (int j = 0; j < dhb; j++){
                    aie::accum<accfloat, 64> y_acc;
                    y_acc.from_vector(aie::load_v<64>(y_g + j * 64));
                    aie::store_v(o_g + j * 64, aie::mul(y_acc.template to_vector<bf16>(), inv_bf).template to_vector<bf16>());
                }
            }
            _lock_release(o_cons_lock);
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}
