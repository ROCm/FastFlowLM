// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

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
        int * L_end_buffer,
        int * window_size_buffer,
        const int row, 
        const int col
    ){
        // Round to nearest even on every fp32 -> bf16 / bfp16 conversion (S, exp, P and V into the bfp16 mmul,
        // 1/l, the output). The hardware default truncates, which biases every stage downward: on the
        // 2976-patch vision attention the output came out ~0.6 % small, compounding over the tower. The
        // previous mode is restored on exit, since the mode is per-core state shared with the matmul app.
        const aie::rounding_mode prev_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
        // Force into .data (file-backed) rather than .bss: these persistent
        // ping-pong toggles must start false, but Peano's CDO loader does not
        // reliably zero a .bss tail (FileSiz<MemSiz PT_LOAD), which would leave
        // them garbage on load. Placing them in .data keeps the segment fully
        // file-backed so the initial values load correctly.
        AIE_PERSIST_ZERO static bool is_in_ping = false;
        AIE_PERSIST_ZERO static bool is_o_ping = false;

        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) float c[lq];
        alignas(aie::vector_decl_align) float l[lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[lq];
        int set_lo[lq], set_hi[lq];
        int set_S = 0, set_all = 0;

        // NOT static: a function-local `static` here is lazily initialized via a
        // guard byte in .bss. Under Peano (llvm-aie) the kernel's .bss lands in a
        // PT_LOAD with FileSiz<MemSiz that the aie-rt CDO loader does not zero
        // reliably; a non-zero guard byte skips initialization and leaves these
        // vectors holding garbage, corrupting the softmax max/normalization
        // (intermittent, depends on residual tile memory). Constructing them each
        // call is a cheap broadcast with no static-init dependency.
        AIE_TRANSIENT const aie::vector<bf16, lq> neg_inf = aie::broadcast<bf16, lq>(-0x1.FEp127f);
        AIE_TRANSIENT const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);

        int i = 0;
        int offset;
        int L_div_l;
        int pointer_block_q = 0;
        int pointer_block_inner_q = 0;
        int pointer_block_k = 0;
        int pointer_block_inner_k = 0;
        int block_location = 0;
        int pointer_block_inner_k_current = 0;
        do{
            aie::store_v(prev_m_local, neg_inf);
            aie::store_v(new_m_local, neg_inf);
            aie::store_v(c, one);
            zero_vectorized<float, lq>(l);
            zero_vectorized<float, lq * dh>(y);

            _lock_acquire(q_cons_lock);
            // bfp16 scratch in the q rows of the other core column, which this core never reads: the Q tiles,
            // then the S tiles of one K sub-chunk. K and V arrive in bfp16 already (the host packs them).
            uint8_t *qb = (uint8_t *)(q + (1 - col) * lq * dh);
            uint8_t *sb = qb + (lq / 8) * (dh / 8) * BFP_TILE;
            q_to_bfp(qb, q + col * lq * dh);
            // apply softmax
            offset = L_begin_buffer[0] / (8 * lq);
            // determine lq
            pointer_block_q = (L_begin_buffer[0]) + i * (8 * lq);
            pointer_block_inner_q = pointer_block_q + col * lq + row * 2 * lq;
            // window_size_buffer[1]: 0 causal (sliding window window_size_buffer[0]), 1 d1 set mask, 2 d1 tree mask
            const bool set_mode = window_size_buffer[1] != 0;
            int kv_blocks;
            if (set_mode) {
                // Keys [0, ceil128(n)) for every q chunk; this core's rows get their key range [lo, hi).
                const int n = window_size_buffer[0];
                pointer_block_k = 0;
                kv_blocks = (n + 128 - 1) / 128;
                set_row_ranges(set_lo, set_hi, pointer_block_inner_q, n, L_begin_buffer, L_end_buffer, window_size_buffer);
                set_S = window_size_buffer[3];
                set_all = window_size_buffer[1] == 2 ? (set_S < pointer_block_inner_q + 1 ? set_S : pointer_block_inner_q + 1) : set_S;
            } else {
                // determine lk
                int window_size = window_size_buffer[0];
                pointer_block_k = pointer_block_q - window_size;
                pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
                // determine llk
                pointer_block_inner_k = pointer_block_inner_q - window_size;
                // The mask encodes the window bound as `pbik + q_row`, so the clamp must
                // push it below zero for every one of the lq q rows this core owns.
                pointer_block_inner_k = pointer_block_inner_k > -lq ? pointer_block_inner_k : -lq;
                kv_blocks = (pointer_block_q - pointer_block_k) / 128 + (8 * lq) / 128;
            }

            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::broadcast<bf16, lk>(*(prev_m_local + j));
                    aie::store_v(m + j * lk, m_vec);
                }
                for (int j = 0; j < 8; j++){
                    block_location = block_idx * 8 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 16;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    const uint8_t *k = (const uint8_t *)(is_in_ping ? in_ping : in_pong);
                    qk_bfp(s + j * lq * lk, qb, k);
                    _lock_release(in_prod_lock);
                    if (set_mode)
                        apply_set_mask_and_get_max(s + j * lq * lk, m, set_S, set_all, set_lo, set_hi, pointer_block_inner_k_current);
                    else
                        apply_mask_and_get_max(s + j * lq * lk, m, pointer_block_inner_k, pointer_block_inner_q, pointer_block_inner_k_current);
                }
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m + j * lk);
                    bf16 vm = aie::reduce_max(m_vec);
                    *(new_m_local + j) = (bf16)vm;
                }
                // Lazy rescale: keep the running max while no row's max grows by more than 2^8 in exp2 terms
                // (lazy_thr score units). The probabilities then stay below 256, which bf16 / bfp16 hold at the
                // same relative precision, and l and y skip the correction (an emulated fp32 multiply of all of y).
                // The result is the same softmax; only the reference point of the exponent differs.
                const aie::vector<bf16, lq> pm_vec = aie::load_v<lq>(prev_m_local);
                const bool lazy = aie::gt(aie::load_v<lq>(new_m_local),
                                          aie::add(pm_vec, aie::broadcast<bf16, lq>(lazy_thr))).empty();
                if (lazy) {
                    aie::store_v(new_m_local, pm_vec);
                    aie::store_v(c, one);
                } else {
                    calculate_c(c, prev_m_local, new_m_local);
                }
                apply_softmax_and_reorder(s, new_m_local);
                calculate_l(l, c, s);
                // y is still zero in the first block
                if (!lazy && block_idx > 0)
                    calculate_y(y, c);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    const uint8_t *v = (const uint8_t *)(is_in_ping ? in_ping : in_pong);
                    s_to_bfp(sb, s + j * (lq / 16) * 256);
                    // fv_bfp covers 16 q rows (2 row-blocks) per call.
                    for (int g = 0; g < lq / 16; g++)
                        fv_bfp(y + g * 16 * dh, sb + g * 4 * BFP_TILE, v);
                    _lock_release(in_prod_lock);
                }
                aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                aie::store_v(prev_m_local, prev_m_local_vec);
            }
            _lock_release(q_prod_lock);
            aie::vector<float, lq> l_vec = aie::load_v<lq>(l);
            l_vec = aie::inv(l_vec);
            aie::accum<accfloat, lq> l_acc;
            l_acc.from_vector(l_vec);
            aie::store_v(l_bf16, l_acc.template to_vector<bf16>());
            for (int o_row = 0; o_row < lq / 8; o_row++){
                for (int o_col = 0; o_col < dh / 8; o_col++){
                    _lock_acquire(o_prod_lock);
                    is_o_ping = !is_o_ping;
                    bf16 *o = is_o_ping ? o_ping : o_pong;
                    scale_div_aie(o, l_bf16 + o_row * 8, y + o_row * 8 * dh + o_col * 64);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_end_buffer[0] / (8 * lq);
            L_div_l -= offset;
        } while (i < L_div_l);
        aie::set_rounding(prev_rnd);
    }
}