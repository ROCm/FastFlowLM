// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>
#include "attn_kernel.h"
#if defined(VA_QK_OLD) || defined(VA_PV_OLD)
#include "attn_v2_old.h"
#endif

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

#ifdef VA_MAXCHK
// mx and mrep share the lane = row * 8 + col layout and mrep is replicated over a row's lanes, so whether any row max
// moves is a lane-wise test: no row reduction unless one does (block 0 always does: mrep starts at -max).
inline __attribute__((always_inline)) bool max_moves(const bf16 *__restrict mx, const bf16 *__restrict mrep) {
    aie::vector<bf16, 64> up = aie::sub(aie::load_v<64>(mx), aie::load_v<64>(mrep));
#pragma clang loop unroll(full)
    for (int g = 1; g < row_groups; g++)
        up = aie::max(up, aie::sub(aie::load_v<64>(mx + g * 64), aie::load_v<64>(mrep + g * 64)));
    return (float)aie::reduce_max(up) > (float)lazy_max_step;
}
#endif

#ifdef VA_MSUB
// mx is relative to the running max already: does any row's block max pass lazy_max_step
inline __attribute__((always_inline)) bool max_moves(const bf16 *__restrict mx) {
    aie::vector<bf16, 64> up = aie::load_v<64>(mx);
#pragma clang loop unroll(full)
    for (int g = 1; g < row_groups; g++)
        up = aie::max(up, aie::load_v<64>(mx + g * 64));
    return (float)aie::reduce_max(up) > (float)lazy_max_step;
}
#endif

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
#ifdef VA_MSUB
                aie::store_v(mrep + g * 64, aie::zeros<bf16, 64>());
#else
                aie::store_v(mrep + g * 64, neg_inf);
#endif
                aie::store_v(l + g * 64, aie::zeros<float, 64>());
            }
            zero_vectorized<float, halves * lq * dh>(y);

            _lock_acquire(q_cons_lock);
            const int kv_blocks = kv_blocks_buffer[0];
            const int L_valid = L_valid_buffer[0];
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
#ifdef VA_QK_OLD
                for (int g = 0; g < row_groups; g++){
                    aie::store_v(mx + g * 64, neg_inf);
                }
#endif
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                const bf16 *k = is_in_ping ? in_ping : in_pong;
                const int k_block = block_idx * lk_block;
#ifdef VA_QKEXP
                // after block 0 the running max rarely moves: scores and P in one pass, the block redone (K is still
                // held) only when it does move. lb: the block's row sums, after P in s.
                bool fast = false;
                float *lb = (float*)((uint8_t*)s + 5120);
                bf16 *tq = (bf16*)((uint8_t*)s + 7168);
                if (block_idx > 0 && !(VA_PROF & 1)){
                    if (k_block + lk_block <= L_valid){
                        fast = !_attn_qk_exp_block<false>(s, lb, tq, mx, mrep, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    } else {
                        fast = !_attn_qk_exp_block<true>(s, lb, tq, mx, mrep, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    }
                }
#ifdef VA_QKEXP_DBG
                fast = false;
#endif
                if (!fast)
#endif
                if (!(VA_PROF & 1)){
#ifdef VA_QK_OLD
                    for (int it = 0; it < nkt * halves; it++)
                        for (int kt = it / halves, h = it % halves, once = 0; once < 1; once++)
                            _attn_qk_bfp16<true>(s + h * lq * lk_block + kt * lq * lk, mx + 2 * h * 64,
                                                 (const bfp16ebs8*)((const uint8_t*)q + h * q_bfp_bytes),
                                                 (const bfp16ebs8*)((const uint8_t*)k + kt * k_tile_bytes), k_block + kt * lk, L_valid);
                    if (0)
#endif
#ifdef VA_QK_ALLMASK
                    _attn_qk_block<true>(s, mx, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    if (0)
#endif
                    if (k_block + lk_block <= L_valid){
                        _attn_qk_block<false>(s, mx, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    } else {
                        _attn_qk_block<true>(s, mx, (const bfp16ebs8*)q, (const bfp16ebs8*)k, k_block, L_valid, mrep);
                    }
                }
                _lock_release(in_prod_lock);
#ifdef VA_MSUB
                // mrep holds -m (base 2). s and mx are relative to it, so the max moves only where a row's block max
                // passes lazy_max_step; block 0 always sets -m to minus its block max. A move shifts -m, the block's
                // scores and (after block 0) l and y; the shift is taken from the stored bf16 values, so it is exact.
                if (block_idx == 0 || max_moves(mx)){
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
#elif defined(VA_MAX2)
                // running max: it only moves when the block max is lazy_max_step above it; then rescale l and y.
                // First every group's next max into mx (branch-free), then the rare rescale.
                bool moved = false;
                if (!(VA_PROF & 2)){
#ifdef VA_MAX3
                    // a mask's emptiness test is a branchy scalar loop: collect the moves as a vector, test once
                    aie::vector<bf16, 64> up = aie::zeros<bf16, 64>();
                    const aie::vector<bf16, 64> one = aie::broadcast<bf16, 64>((bf16)1.0f);
#pragma clang loop min_iteration_count(8)
                    for (int g = 0; g < row_groups; g++){
                        const aie::vector<bf16, 64> prev = aie::load_v<64>(mrep + g * 64);
                        const aie::vector<bf16, 64> cand = aie::max(prev, row_max_rep(aie::load_v<64>(mx + g * 64)));
                        const aie::mask<64> mv = aie::gt(cand, aie::add(prev, lazy_max_step));
                        aie::store_v(mx + g * 64, aie::select(prev, cand, mv));
                        up = aie::max(up, aie::select(aie::zeros<bf16, 64>(), one, mv));
                    }
                    moved = (float)aie::reduce_max(up) > 0.0f;
#else
                    for (int g = 0; g < row_groups; g++)
                    chess_prepare_for_pipelining chess_loop_range(row_groups, row_groups) {
                        const aie::vector<bf16, 64> prev = aie::load_v<64>(mrep + g * 64);
                        const aie::vector<bf16, 64> cand = aie::max(prev, row_max_rep(aie::load_v<64>(mx + g * 64)));
                        const aie::vector<bf16, 64> next = aie::select(prev, cand, aie::gt(cand, aie::add(prev, lazy_max_step)));
                        aie::store_v(mx + g * 64, next);
                        moved |= !aie::neq(next, prev).empty();
                    }
#endif
                }
                if (moved)
                for (int g = 0; g < row_groups; g++){
                    const aie::vector<bf16, 64> prev = aie::load_v<64>(mrep + g * 64);
                    const aie::vector<bf16, 64> next = aie::load_v<64>(mx + g * 64);
#else
                // running max: it only moves when the block max is lazy_max_step above it; then rescale l and y
#ifdef VA_MAXONCE
                if (block_idx == 0)
#endif
#ifdef VA_QKEXP
                if (fast){
                    for (int g = 0; g < row_groups; g++)
                        aie::store_v(l + g * 64, aie::add(aie::accum<accfloat, 64>(aie::load_v<64>(l + g * 64)),
                                                          aie::load_v<64>(lb + g * 64)).template to_vector<float>());
                } else
#endif
#ifdef VA_MAXCHK
                if (block_idx == 0 || max_moves(mx, mrep))
#endif
                if (!(VA_PROF & 2))
#endif
#ifndef VA_MSUB
#ifndef VA_MAX2
                for (int g = 0; g < row_groups; g++){
                    const aie::vector<bf16, 64> prev = aie::load_v<64>(mrep + g * 64);
                    const aie::vector<bf16, 64> cand = aie::max(prev, row_max_rep(aie::load_v<64>(mx + g * 64)));
                    const aie::vector<bf16, 64> next = aie::select(prev, cand, aie::gt(cand, aie::add(prev, lazy_max_step)));
#endif
                    if (aie::neq(next, prev).empty()) continue;
                    aie::store_v(mrep + g * 64, next);
                    aie::accum<accfloat, 64> diff = aie::mul(aie::sub(prev, next), exp_scale);
                    const aie::vector<bf16, 64> c = aie::exp2<bf16>(diff.template to_vector<float>());
                    aie::store_v(l + g * 64, scale_f32(aie::load_v<64>(l + g * 64), c));
                    if (block_idx > 0){
                        float *y_g = y + (g / 2) * lq * dh + (g % 2) * dhb * 64;
                        for (int j = 0; j < dhb; j++)
                        chess_prepare_for_pipelining {
                            aie::store_v(y_g + j * 64, scale_f32(aie::load_v<64>(y_g + j * 64), c));
                        }
                    }
                }
#endif
#ifdef VA_QKEXP
                if (!fast)
#endif
                if (!(VA_PROF & 4)) exp_block(s, mrep, l);
                _lock_acquire(in_cons_lock);
                is_in_ping = !is_in_ping;
                const bf16 *v = is_in_ping ? in_ping : in_pong;
#ifdef VA_PV_OLD
                if (!(VA_PROF & 8)) _attn_pv_block_old(y, (const bfp16ebs8*)s, (const bfp16ebs8*)v); else
#endif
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
