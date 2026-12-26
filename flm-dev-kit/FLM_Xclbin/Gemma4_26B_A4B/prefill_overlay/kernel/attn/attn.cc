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

extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        uint8 *__restrict qb,     // this core's q rows as bfp16 (convert_q)
        uint8 *__restrict in_ping,
        uint8 *__restrict in_pong,
        bf16 * s,
        bf16 * m,
        float * y,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        const int row,
        const int col,
        const int dh    // head dim: 256 or 512; q = this core's lq rows, y = lq x dh fp32
    ){
        // round to nearest even on every fp32 <-> bf16/bfp16 conversion (default:
        // truncate) -- fixes the cos ~0.92 @8K / ~0.49 @128K drift, see
        // ../../attention_prefill (and /tmp/attn_rne): cos > 0.998 through 8K keys
        aie::set_rounding(aie::rounding_mode::conv_even);
        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) bf16 c[lq];
        alignas(aie::vector_decl_align) bf16 l[lq];

        // plain locals, not function statics: Peano's loader does not zero .bss,
        // so a static's init guard can read as already done
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<bf16, 64> neg_inf_64 = aie::broadcast<bf16, 64>(-0x1.FEp127f);
        const aie::vector<bf16, lq> one = aie::broadcast<bf16, lq>(1.0f);

        int i = 0;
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
            zero_vectorized<bf16, lq>(l);
            zero_vectorized_n<float>(y, lq * dh);

            _lock_acquire(q_cons_lock);
            // q as bfp16 once per block; the q buffer is free for the next block right away
            convert_q(qb, q, dh);
            _lock_release(q_prod_lock);
            // apply softmax
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;
            // determine lk
            int window_size = window_size_buffer[0];
            pointer_block_k = pointer_block_q - window_size;
            // from a whole tile of 16 keys (K / V come in bfp16 tiles); the keys before
            // the window are masked
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k & ~15 : 0;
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
                    const uint8 *k = is_in_ping ? in_ping : in_pong;
                    _attn_qk(s + j * lq * lk, qb, k, dh, m, pointer_block_inner_k, pointer_block_inner_q,
                             pointer_block_inner_k_current);
                    _lock_release(in_prod_lock);
                }
                aie::store_v(new_m_local, aie::max(_block_row_max(m),
                                                   aie::load_v<lq>(prev_m_local)));
                apply_softmax_reorder(s, new_m_local);
                calculate_c(c, prev_m_local, new_m_local);
                calculate_l(l, c, s);
                calculate_y(y, c, dh);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    const uint8 *v = is_in_ping ? in_ping : in_pong;
                    _attn_fv(y, s + j * lq * lk, v, dh);
                    _lock_release(in_prod_lock);
                }
                aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                aie::store_v(prev_m_local, prev_m_local_vec);
            }
            aie::vector<bf16, lq> l_vec = aie::load_v<lq>(l);
            l_vec = aie::inv(l_vec);
            aie::store_v(l, l_vec);
            for (int o_row = 0; o_row < lq / 8; o_row++){
                for (int o_col = 0; o_col < dh / 8; o_col++){
                    _lock_acquire(o_prod_lock);
                    is_o_ping = !is_o_ping;
                    bf16 *o = is_o_ping ? o_ping : o_pong;
                    scale_div_aie(o, l + o_row * 8, y + o_row * 8 * dh + o_col * 64);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}

// ---- global attention (dh 512) on a core pair --------------------------------------------
// The even core takes Q K^T and the online softmax of a 128-key block and leaves the
// block's probabilities (S, reordered as _attn_fv reads them), its 16 row corrections c
// and, after the last block of a query block, 1 / l in one of two slots of its arena;
// the north (odd) core rescales y by c, adds P V and sends o. The same arithmetic, in
// the same order, as attn() at dh 512.
constexpr int g_s_prod_lock = 6;   // even core's tile: free slots (init 2)
constexpr int g_s_cons_lock = 7;   // filled slots (init 0)
constexpr int g_dh = 512;
// the next slot of each core of the pair (both count the same blocks; back to slot 0
// after a switch, as the dispatcher's ping / pong flags)
static bool is_s_ping = false;

// the kernel's query / key block bookkeeping (attn()): first key of the round's blocks and
// the number of 128-key blocks, for the query block starting at pointer_block_q
static inline int g_kv_blocks(int pointer_block_q, int window_size, int &pointer_block_k) {
    pointer_block_k = pointer_block_q - window_size;
    pointer_block_k = pointer_block_k > 0 ? pointer_block_k & ~15 : 0;
    return ((pointer_block_q + 128 + 128 - 1) - pointer_block_k) / 128;
}

extern "C" {
    void attn_g_qk(
        bf16 *__restrict q,
        uint8 *__restrict qb,
        uint8 *__restrict in_ping,
        uint8 *__restrict in_pong,
        bf16 *__restrict s_ping,
        bf16 *__restrict s_pong,
        bf16 *__restrict ext,      // per slot: c[16], then 1 / l [16]
        bf16 *__restrict m,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        const int row,
        const int col
    ){
        aie::set_rounding(aie::rounding_mode::conv_even);
        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) bf16 l[lq];
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<bf16, 64> neg_inf_64 = aie::broadcast<bf16, 64>(-0x1.FEp127f);

        int i = 0;
        int L_div_l;
        do{
            aie::store_v(prev_m_local, neg_inf);
            zero_vectorized<bf16, lq>(l);

            _lock_acquire(q_cons_lock);
            convert_q(qb, q, g_dh);
            _lock_release(q_prod_lock);
            const int pointer_block_q = L_begin_buffer[0] + i * 128;
            const int pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;
            const int window_size = window_size_buffer[0];
            int pointer_block_k;
            const int kv_blocks = g_kv_blocks(pointer_block_q, window_size, pointer_block_k);
            int pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -16 ? pointer_block_inner_k : -16;
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                _lock_acquire(g_s_prod_lock);
                is_s_ping = !is_s_ping;
                bf16 *s = is_s_ping ? s_ping : s_pong;
                bf16 *c = ext + (is_s_ping ? 0 : AG_EXT_BYTES / 2);
                aie::store_v(m,       neg_inf_64);
                aie::store_v(m + 64,  neg_inf_64);
                aie::store_v(m + 128, neg_inf_64);
                aie::store_v(m + 192, neg_inf_64);
                // Rolled on purpose: a core has 16 KB of program memory, and the
                // even rows' program (dequant_mm_e + attn + this) is 336 B over
                // it when this loop is unrolled. The body is one _attn_qk call
                // over a 16 key tile, so the loop overhead is tiny beside it.
                // The odd rows run attn_g_pv instead, so only they had room.
                ATTN_NO_UNROLL
                for (int j = 0; j < 8; j++){
                    const int pointer_block_inner_k_current = pointer_block_k + (block_idx * 8 + j) * 16;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    const uint8 *k = is_in_ping ? in_ping : in_pong;
                    _attn_qk(s + j * lq * lk, qb, k, g_dh, m, pointer_block_inner_k, pointer_block_inner_q,
                             pointer_block_inner_k_current);
                    _lock_release(in_prod_lock);
                }
                aie::store_v(new_m_local, aie::max(_block_row_max(m),
                                                   aie::load_v<lq>(prev_m_local)));
                apply_softmax_reorder(s, new_m_local);
                calculate_c(c, prev_m_local, new_m_local);
                calculate_l(l, c, s);
                aie::store_v(prev_m_local, aie::load_v<lq>(new_m_local));
                if (block_idx == kv_blocks - 1)
                    aie::store_v(c + lq, aie::inv(aie::load_v<lq>(l)));
                _lock_release(g_s_cons_lock);
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }

    void attn_g_pv(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        uint8 *__restrict in_ping,
        uint8 *__restrict in_pong,
        const bf16 * s_ping,       // the even (south) core's slots
        const bf16 * s_pong,
        const bf16 * ext,
        float *__restrict y,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer
    ){
        aie::set_rounding(aie::rounding_mode::conv_even);
        alignas(aie::vector_decl_align) bf16 c[lq];
        alignas(aie::vector_decl_align) bf16 l[lq];

        int i = 0;
        int L_div_l;
        do{
            zero_vectorized_n<float>(y, lq * g_dh);
            int pointer_block_k;
            const int kv_blocks = g_kv_blocks(L_begin_buffer[0] + i * 128, window_size_buffer[0], pointer_block_k);
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                _down_lock_acquire(g_s_cons_lock);
                is_s_ping = !is_s_ping;
                const bf16 *s = is_s_ping ? s_ping : s_pong;
                const bf16 *e = ext + (is_s_ping ? 0 : AG_EXT_BYTES / 2);
                aie::store_v(c, aie::load_v<lq>(e));
                calculate_y(y, c, g_dh);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    const uint8 *v = is_in_ping ? in_ping : in_pong;
                    _attn_fv(y, s + j * lq * lk, v, g_dh);
                    _lock_release(in_prod_lock);
                }
                if (block_idx == kv_blocks - 1)
                    aie::store_v(l, aie::load_v<lq>(e + lq));
                _down_lock_release(g_s_prod_lock);
            }
            for (int o_row = 0; o_row < lq / 8; o_row++){
                for (int o_col = 0; o_col < g_dh / 8; o_col++){
                    _lock_acquire(o_prod_lock);
                    is_o_ping = !is_o_ping;
                    bf16 *o = is_o_ping ? o_ping : o_pong;
                    scale_div_aie(o, l + o_row * 8, y + o_row * 8 * g_dh + o_col * 64);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}
