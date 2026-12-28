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
        // Force into .data (file-backed) rather than .bss: under Peano (llvm-aie)
        // the aie-rt CDO loader does not reliably zero a .bss tail, leaving these
        // persistent ping-pong toggles as garbage on load. (chess is fine.)
        AIE_PERSIST_ZERO static bool is_in_ping = false;
        AIE_PERSIST_ZERO static bool is_o_ping = false;

        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) float c[lq];
        alignas(aie::vector_decl_align) float l[lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[lq];

        // NOT static: a function-local static is lazily initialized via a guard
        // byte in .bss, which Peano's CDO loader may not zero (leaving the guard
        // non-zero -> init skipped -> garbage vectors). Construct each call; it's
        // a cheap broadcast with no static-init dependency.
        AIE_TRANSIENT const aie::vector<bf16, 8> neg_inf = aie::broadcast<bf16, 8>(-0x1.FEp127f);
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
#ifdef GEMMA4_ATTN_2H
            // 2 Q heads per core in ONE KV pass (zero new buffers):
            //   q_ty (16384 B) holds q_bfp0 (0..4608), q_bfp1 (4608..9216), s1 (9216..11264), m1 (11264..11392)
            //   y_ty (16384 B) holds y0 bf16 (0..8192), y1 bf16 (8192..16384)
            aie::set_rounding(aie::rounding_mode::conv_even);
            alignas(aie::vector_decl_align) bf16 prev_m_h[2][lq];
            alignas(aie::vector_decl_align) float l_h[2][lq];
            bf16 *y_h[2] = {(bf16 *)y, (bf16 *)y + lq * dh};
            bf16 *s_h[2] = {s, (bf16 *)((uint8 *)q + 9216)};
            bf16 *m_h[2] = {m, (bf16 *)((uint8 *)q + 11264)};
            uint8 *qb0 = (uint8 *)q;
            uint8 *qb1 = (uint8 *)q + 4608;

            _lock_acquire(q_cons_lock);
            pack_q_bfp16_512((uint8 *)y_h[0], q + (col & 0x1) * lq * dh);
            _lock_release(q_prod_lock);

            _lock_acquire(q_cons_lock);
            pack_q_bfp16_512((uint8 *)y_h[1], q + (col & 0x1) * lq * dh);
            for (int z = 0; z < 4608 / 64; z++) {
                aie::store_v(qb0 + z * 64, aie::load_v<64>((uint8 *)y_h[0] + z * 64));
                aie::store_v(qb1 + z * 64, aie::load_v<64>((uint8 *)y_h[1] + z * 64));
            }
            for (int h = 0; h < 2; h++) {
                aie::store_v(prev_m_h[h], neg_inf);
                zero_vectorized<float, lq>(l_h[h]);
                zero_vectorized<bf16, lq * dh>(y_h[h]);
            }

#ifdef GEMMA4_ATTN_KV4
            constexpr int KV_STEP = 64;
            constexpr int KV_TILES = 8;
            offset = (L_begin_buffer[0] >> 6);
            pointer_block_q = L_begin_buffer[0] + i * 64;
            pointer_block_inner_q = pointer_block_q + (col & 0x1) * 8 + row * 16;
#else
            constexpr int KV_STEP = 128;
            constexpr int KV_TILES = 16;
            offset = (L_begin_buffer[0] >> 7);
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + (col >> 1) * 64 + (col & 0x1) * 8 + row * 16;
#endif
            int window_size = window_size_buffer[0];
            pointer_block_k = pointer_block_q - window_size;
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
            pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -8 ? pointer_block_inner_k : -8;

            // Build d_offset[64] = (p % 8) - (p / 8) once per Q-block (no static .data/.bss!)
            alignas(aie::vector_decl_align) int16 d_off_arr[64];
            for (int r = 0; r < 8; r++)
                for (int k = 0; k < 8; k++)
                    d_off_arr[r * 8 + k] = (int16)(k - r);
            const aie::vector<int16, 64> D_off = aie::load_v<64>(d_off_arr);

            for (int block_idx = 0; block_idx < ((pointer_block_q - pointer_block_k) / KV_STEP + 1); block_idx++){
                for (int h = 0; h < 2; h++)
                    for (int j = 0; j < lq; j++)
                        aie::store_v(m_h[h] + j * lk, aie::broadcast<bf16, lk>(prev_m_h[h][j]));
                for (int j = 0; j < KV_TILES; j++){
                    block_location = block_idx * KV_TILES + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 8;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
                    pack_k_bfp16_inplace_512(k);
                    _attn_qk_bfp16_512(s_h[0] + j * lq * lk, qb0, (const uint8 *)k);
                    _attn_qk_bfp16_512(s_h[1] + j * lq * lk, qb1, (const uint8 *)k);
                    _lock_release(in_prod_lock);
                    const int hi = pointer_block_inner_q - pointer_block_inner_k_current;
                    const int lo = pointer_block_inner_k - pointer_block_inner_k_current;
                    mask_max_fast_512(s_h[0] + j * lq * lk, m_h[0], D_off, hi, lo);
                    mask_max_fast_512(s_h[1] + j * lq * lk, m_h[1], D_off, hi, lo);
                }
                for (int h = 0; h < 2; h++) {
                    for (int j = 0; j < lq; j++)
                        new_m_local[j] = (bf16)aie::reduce_max(aie::load_v<lk>(m_h[h] + j * lk));
                    calculate_c_fast_512(c, prev_m_h[h], new_m_local);
                    softmax_l_fast_512(s_h[h], new_m_local, l_h[h], c);
                    calculate_y_bf16_512(y_h[h], c);
                    aie::store_v(prev_m_h[h], aie::load_v<lq>(new_m_local));
                }
                for (int j = 0; j < KV_TILES; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
                    pack_v_bfp16_inplace_512(v);
                    _attn_fv_bfp16_bf16_512(y_h[0], s_h[0] + j * lq * lk, (const uint8 *)v);
                    _attn_fv_bfp16_bf16_512(y_h[1], s_h[1] + j * lq * lk, (const uint8 *)v);
                    _lock_release(in_prod_lock);
                }
            }
            for (int h = 0; h < 2; h++) {
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(aie::inv(aie::load_v<lq>(l_h[h])));
                aie::store_v(l_bf16, l_acc.template to_vector<bf16>());
                for (int o_col = 0; o_col < dh / 8; o_col++){
                    _lock_acquire(o_prod_lock);
                    is_o_ping = !is_o_ping;
                    bf16 *o = is_o_ping ? o_ping : o_pong;
                    scale_div_bf16_512(o, l_bf16, y_h[h] + o_col * 64);
                    _lock_release(o_cons_lock);
                }
            }
            _lock_release(q_prod_lock);
#else
            aie::store_v(prev_m_local, neg_inf);
            aie::store_v(new_m_local, neg_inf);
            aie::store_v(c, one);
            zero_vectorized<float, lq>(l);
            zero_vectorized<float, lq * dh>(y);

            _lock_acquire(q_cons_lock);
#ifdef GEMMA4_ATTN_FAST
            aie::set_rounding(aie::rounding_mode::conv_even);
            // Pack this core's Q half into the unused partner half of q_ty (disjoint 8 KB scratch per core)
            uint8 *q_bfp = (uint8 *)(q + (1 - (col & 0x1)) * lq * dh);
            pack_q_bfp16_512(q_bfp, q + (col & 0x1) * lq * dh);
#endif
            // apply softmax
            offset = (L_begin_buffer[0] >> 7);
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + (col >> 1) * 64 + (col & 0x1) * 8 + row * 16;
            // determine lk
            int window_size = window_size_buffer[0];
            pointer_block_k = pointer_block_q - window_size;
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
            // determine llk
            pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -8 ? pointer_block_inner_k : -8;

            for (int block_idx = 0; block_idx < ((pointer_block_q - pointer_block_k) / 128 + 1); block_idx++){
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::broadcast<bf16, lk>(*(prev_m_local + j));
                    aie::store_v(m + j * lk, m_vec);
                }
                for (int j = 0; j < 16; j++){
                    block_location = block_idx * 16 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 8;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
#ifdef GEMMA4_ATTN_FAST
                    pack_k_bfp16_inplace_512(k);
                    _attn_qk_bfp16_512(s + j * lq * lk, q_bfp, (const uint8 *)k);
#else
                    _attn_qk<bf16, bf16, lq/8, dh/8, lk/8, 8, 8, 8>(s + j * lq * lk, q + (col & 0x1) * lq * dh, k);
#endif
                    _lock_release(in_prod_lock);
                    apply_mask_and_get_max(s + j * lq * lk, m, pointer_block_inner_k, pointer_block_inner_q, pointer_block_inner_k_current);
                }
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m + j * lk);
                    bf16 vm = aie::reduce_max(m_vec);
                    *(new_m_local + j) = (bf16)vm;
                }
#ifdef GEMMA4_ATTN_FAST
                apply_softmax_fast_512(s, new_m_local);
                calculate_c_fast_512(c, prev_m_local, new_m_local);
                calculate_l(l, c, s);
                calculate_y_fast_512(y, c);
#else
                apply_softmax(s, new_m_local);
                calculate_c(c, prev_m_local, new_m_local);
                calculate_l(l, c, s);
                calculate_y(y, c);
#endif
                for (int j = 0; j < 16; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
#ifdef GEMMA4_ATTN_FAST
                    pack_v_bfp16_inplace_512(v);
                    _attn_fv_bfp16_512(y, s + j * lq * lk, (const uint8 *)v);
#else
                    _attn_fv<bf16, float, lq/8, lk/8, dh/8, 8, 8, 8>(y, s + j * lq * lk, v);
#endif
                    _lock_release(in_prod_lock);
                }
                aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                aie::store_v(prev_m_local, prev_m_local_vec);
            }
            aie::vector<float, lq> l_vec = aie::load_v<lq>(l);
            l_vec = aie::inv(l_vec);
            aie::accum<accfloat, lq> l_acc;
            l_acc.from_vector(l_vec);
            aie::store_v(l_bf16, l_acc.template to_vector<bf16>());
            for (int o_col = 0; o_col < dh / 8; o_col++){
                _lock_acquire(o_prod_lock);
                is_o_ping = !is_o_ping;
                bf16 *o = is_o_ping ? o_ping : o_pong;
                scale_div_aie(o, l_bf16, y + o_col * 64);
                _lock_release(o_cons_lock);
            }
            _lock_release(q_prod_lock);
#endif
            i++;
#ifdef GEMMA4_ATTN_KV4
            L_div_l = L_end_buffer[0] >> 6;
#else
            L_div_l = L_end_buffer[0] >> 7;
#endif
            L_div_l -= offset;
        } while (i < L_div_l);
    }
}