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

constexpr int a_prod_lock = 0;
constexpr int a_cons_lock = 1;
constexpr int b_prod_lock = 2;
constexpr int b_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

// Port a (DMA S2MM 0) carries, per round, the q pieces of the group's cores 0-7 and then K; port b (S2MM 1) the q pieces
// of cores 8-15 and then V^T. The loop takes K pieces of block n + 1 and V^T pieces of block n in turn, so both ports
// stream at once.
extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        bf16 *__restrict a_ping,
        bf16 *__restrict a_pong,
        bf16 *__restrict b_ping,
        bf16 *__restrict b_pong,
        bf16 * s,
        bf16 * p,
        bf16 * m,
        float * y,
        float * acc,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        const int row,
        const int col
    ){
        KERNEL_RNE_SCOPE
        static bool is_a_ping AIE_PERSIST_ZERO = false;
        static bool is_b_ping AIE_PERSIST_ZERO = false;
        static bool is_o_ping AIE_PERSIST_ZERO = false;

        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) float c[lq];
        alignas(aie::vector_decl_align) float l[lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[lq];

#if defined(__chess__)
        static const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        static const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#else
        // Peano: a function-local static const with a constructor needs a guard variable in .bss, which Peano's
        // CDO loader does not zero, so the constructor can be skipped (the old NaN). Build them on every call.
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#endif

        // this core's place among the 16 cores its ports are shared with (columns 4 g .. 4 g + 3)
        const int member = (col & 3) * 4 + row;
        const int q_port_b = member >= 8;
        const int q_first = (member & 7) * k_pieces;

        auto take_a = [&]() -> bf16 * {
            _lock_acquire(a_cons_lock);
            is_a_ping = !is_a_ping;
            return is_a_ping ? a_ping : a_pong;
        };
        auto take_b = [&]() -> bf16 * {
            _lock_acquire(b_cons_lock);
            is_b_ping = !is_b_ping;
            return is_b_ping ? b_ping : b_pong;
        };
        // one K piece i (key tile i / 4, dh quarter i % 4) of the block at key k_block; the last piece of a tile masks it
        auto qk_step = [&](int i, int k_block, int L_valid) {
            const int kt = i / k_pieces, pc = i % k_pieces;
            bf16 *k = take_a();
            bf16 *pS = s + kt * lq * lk;
            _attn_qk_piece(acc, pS, (const bfp16ebs8*)((const uint8_t*)q + pc * piece_bytes), (const bfp16ebs8*)k,
                           pc == 0, pc == k_pieces - 1);
            _lock_release(a_prod_lock);
            if (pc == k_pieces - 1){
                apply_mask_and_get_max(pS, m, k_block + kt * lk, L_valid);
            }
        };
        auto pv_step = [&](int j) {
            bf16 *v = take_b();
            _attn_pv_pair(y, (const bfp16ebs8*)p, (const bfp16ebs8*)v, j);
            _lock_release(b_prod_lock);
        };
        // the block's running max seeds m (per lane)
        auto start_block = [&]() {
            for (int j = 0; j < lq; j++){
                aie::store_v(m + j * lk, aie::broadcast<bf16, lk>(prev_m_local[j]));
            }
        };
        // after the block's S: new max, P (into p as bfp16), l, and y rescaled to the new max
        auto finish_block = [&](bool first) {
            for (int j = 0; j < lq; j++){
                new_m_local[j] = (bf16)aie::reduce_max(aie::load_v<lk>(m + j * lk));
            }
            {
                aie::vector<bf16, lq> prev_m = aie::load_v<lq>(prev_m_local);
                aie::vector<bf16, lq> new_m = aie::load_v<lq>(new_m_local);
                aie::vector<bf16, lq> limit = aie::add(prev_m, lazy_max_step);
                aie::store_v(new_m_local, aie::select(prev_m, new_m, aie::gt(new_m, limit)));
            }
            apply_softmax(s, new_m_local);
            // y only needs rescaling when a row's running max moved (never in the first block)
            const bool rescale = calculate_c(c, prev_m_local, new_m_local) && !first;
            reorder_s(s);
            calculate_l(l, c, s);
            if (rescale){
                calculate_y(y, c);
            }
            convert_p_bfp16((bfp16ebs8*)p, s);
            aie::store_v(prev_m_local, aie::load_v<lq>(new_m_local));
        };

        // RTPs: L_begin_buffer[0] = L_valid (real rows; q / K / V rows past it are zero padding), L_chunks_buffer[0] =
        // rounds of rows_per_round positions (L_padded = rounds x 128 keys)
        int i = 0;
        int L_div_l;
        do{
            aie::store_v(prev_m_local, neg_inf);
            aie::store_v(new_m_local, neg_inf);
            aie::store_v(c, one);
            zero_vectorized<float, lq>(l);
            zero_vectorized<float, lq * dh>(y);

            // q: both ports carry 8 cores' 4 pieces each, in member order
            for (int pi = 0; pi < q_pieces_per_port; pi++){
                bf16 *qa = take_a();
                if (!q_port_b && pi - q_first >= 0 && pi - q_first < k_pieces){
                    copy_piece((uint8_t*)q + (pi - q_first) * piece_bytes, (const uint8_t*)qa);
                }
                _lock_release(a_prod_lock);
                bf16 *qb = take_b();
                if (q_port_b && pi - q_first >= 0 && pi - q_first < k_pieces){
                    copy_piece((uint8_t*)q + (pi - q_first) * piece_bytes, (const uint8_t*)qb);
                }
                _lock_release(b_prod_lock);
            }

            // the RTPs are read only once data has arrived: the host writes them before it streams, but the core may start
            // (and would see stale values) before then
            const int L_valid = L_begin_buffer[0];
            const int L_padded = L_chunks_buffer[0] * rows_per_round;
            const int kv_blocks = L_padded / lk_block;

            // block 0: S alone; then S of block n with P V of block n - 1, piece by piece; then P V of the last block
            start_block();
            for (int pi = 0; pi < 8 * k_pieces; pi++){
                qk_step(pi, 0, L_valid);
            }
            finish_block(true);
            for (int blk = 1; blk < kv_blocks; blk++){
                start_block();
                for (int pi = 0; pi < v_pieces; pi++){
                    qk_step(pi, blk * lk_block, L_valid);
                    pv_step(pi);
                }
                finish_block(false);
            }
            for (int pi = 0; pi < v_pieces; pi++){
                pv_step(pi);
            }

            {
                aie::vector<float, lq> l_vec = aie::inv(aie::load_v<lq>(l));
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(l_vec);
                aie::store_v(l_bf16, l_acc.template to_vector<bf16>());
            }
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
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}
