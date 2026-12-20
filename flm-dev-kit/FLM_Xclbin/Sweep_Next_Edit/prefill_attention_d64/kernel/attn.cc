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
        // Force into .data (file-backed) rather than .bss: these persistent
        // ping-pong toggles must start false, but Peano's CDO loader does not
        // reliably zero a .bss tail (FileSiz<MemSiz PT_LOAD), which would leave
        // them garbage on load. Placing them in .data keeps the segment fully
        // file-backed so the initial values load correctly.
        __attribute__((section(".data"))) static bool is_in_ping = false;
        __attribute__((section(".data"))) static bool is_o_ping = false;

        alignas(aie::vector_decl_align) float prev_m_local[lq];
        alignas(aie::vector_decl_align) float new_m_local[lq];
        alignas(aie::vector_decl_align) float c[lq];
        alignas(aie::vector_decl_align) float l[lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[lq];

        // NOT static: a function-local `static` here is lazily initialized via a
        // guard byte in .bss. Under Peano (llvm-aie) the kernel's .bss lands in a
        // PT_LOAD with FileSiz<MemSiz that the aie-rt CDO loader does not zero
        // reliably; a non-zero guard byte skips initialization and leaves these
        // vectors holding garbage, corrupting the softmax max/normalization
        // (intermittent, depends on residual tile memory). Constructing them each
        // call is a cheap broadcast with no static-init dependency.
        const aie::vector<float, lq> neg_inf = aie::broadcast<float, lq>(neg_big);
        float *msub = reinterpret_cast<float *>(m);
        bf16 *q_core = q + col * lq * dh;
        const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);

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
            transpose_q(q_core);
            // apply softmax
            offset = (L_begin_buffer[0] >> 8);
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 256;
            pointer_block_inner_q = pointer_block_q + col * 32 + row * 64;
            // determine lk
            int window_size = window_size_buffer[0];
            pointer_block_k = pointer_block_q - window_size;
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
            // determine llk
            pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -32 ? pointer_block_inner_k : -32;

            qk_mask mk;
            {
                alignas(aie::vector_decl_align) int idx_buf[32];
                for (int z = 0; z < 32; z++) idx_buf[z] = 31 - z;
                aie::vector<int, 32> idx_vec = aie::load_v<32>(idx_buf);
                mk.l_vec = aie::add(aie::broadcast<int, lk>(pointer_block_inner_k), idx_vec);
                mk.r_vec = aie::add(aie::broadcast<int, lk>(pointer_block_inner_q), idx_vec);
            }

            for (int block_idx = 0; block_idx < ((pointer_block_q - pointer_block_k) / 256 + 1); block_idx++){
                for (int j = 0; j < 8; j++){
                    block_location = block_idx * 8 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 32;
                    mk.k_cur = pointer_block_inner_k_current;
                    mk.on = !(pointer_block_inner_k_current + 31 <= pointer_block_inner_q &&
                              pointer_block_inner_k_current > pointer_block_inner_k + 31);
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
                    attn_qk_f32(s + j * lq * lk, msub + j * lq, q_core, k, mk);
                    _lock_release(in_prod_lock);
                }
                block_max_and_c(new_m_local, c, prev_m_local, msub);
                apply_softmax_f32(s, msub, new_m_local);
                reorder_s(s);
                calculate_l(l, c, s);
                calculate_y(y, c);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
                    _attn_fv<bf16, float, 8, 8, 8>(y, s + j * lq * lk, v);
                    _lock_release(in_prod_lock);
                }
                aie::vector<float, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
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
                    // passThrough_aie<bf16, bf16>(q + o_row * 8 * dh + o_col * 64 + col * lq * dh, o);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_end_buffer[0] >> 8;
            L_div_l -= offset;
        } while (i < L_div_l);
    }
}