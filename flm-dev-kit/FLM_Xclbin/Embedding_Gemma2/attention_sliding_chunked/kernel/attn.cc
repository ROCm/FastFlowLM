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

// Port a (DMA S2MM 0) carries, per round, the q of the even head of the core's column group (8 cores x 4 pieces) and then
// the first dh half of every K tile and V^T block; port b the q of the odd head and the second dh halves. Every step takes
// one piece from each port, so both stream at once.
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
        bf16 * m,
        float * y,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        const int row,
        const int col
    ){
        KERNEL_RNE_SCOPE
        static bool is_a_ping AIE_PERSIST_ZERO = false;
        static bool is_b_ping AIE_PERSIST_ZERO = false;
        static bool is_o_ping AIE_PERSIST_ZERO = false;

        // each core takes 32 query rows as two 16-row halves h (own s, m, y, running max and sums)
        alignas(aie::vector_decl_align) bf16 prev_m_local[halves][lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[halves][lq];
        alignas(aie::vector_decl_align) float c[halves][lq];
        alignas(aie::vector_decl_align) float l[halves][lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[halves][lq];

#if defined(__chess__)
        static const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        static const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#else
        // Peano: a function-local static const with a constructor needs a guard variable in .bss, which Peano's
        // CDO loader does not zero, so the constructor can be skipped (the old NaN). Build them on every call.
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#endif

        // q head col / 2; the two heads of columns 4 g .. 4 g + 3 share the ports (the even head's q on port a). The core's
        // rows are slot 2 row + (col & 1) of its head's 8 x 32 rows of the round.
        const int slot = 2 * row + (col & 1);
        const int q_port_b = (col >> 1) & 1;
        const int q_first = slot * q_pieces;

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

        // RTPs: L_begin_buffer[0] = L_valid (real rows; q / K / V rows past it are zero padding), L_chunks_buffer[0] = rounds of
        // rows_per_round query rows, window_size_buffer[0] = W (query q sees keys k with |k - q| <= W and k < L_valid)
        int i = 0;
        int L_div_l;
        int pointer_block_inner_q[halves];
        // per lane r * 8 + z of an 8 x 8 S tile: z - r, then z (the mask's offsets)
        alignas(aie::vector_decl_align) int16 lanes[128];
        for (int r = 0; r < 8; r++){
            for (int z = 0; z < 8; z++){
                lanes[r * 8 + z] = z - r;
                lanes[64 + r * 8 + z] = z;
            }
        }
        do{
            for (int h = 0; h < halves; h++){
                aie::store_v(prev_m_local[h], neg_inf);
                aie::store_v(new_m_local[h], neg_inf);
                aie::store_v(c[h], one);
                zero_vectorized<float, lq>(l[h]);
            }
            zero_vectorized<float, halves * lq * dh>(y);

            // q: each port carries its head's 8 cores x 4 pieces, in slot order; keep this core's 4
            for (int pi = 0; pi < q_pieces_per_port; pi++){
                const bool mine = pi - q_first >= 0 && pi - q_first < q_pieces;
                bf16 *qa = take_a();
                if (mine && !q_port_b){
                    copy_piece((uint8_t*)q + (pi - q_first) * piece_bytes, (const uint8_t*)qa);
                }
                _lock_release(a_prod_lock);
                bf16 *qb = take_b();
                if (mine && q_port_b){
                    copy_piece((uint8_t*)q + (pi - q_first) * piece_bytes, (const uint8_t*)qb);
                }
                _lock_release(b_prod_lock);
            }

            // the RTPs are read only once data has arrived: the host writes them before it streams, but the core may start
            // (and would see stale values) before then
            const int L_valid = L_begin_buffer[0];
            const int L_padded = L_chunks_buffer[0] * rows_per_round;
            const int window_size = window_size_buffer[0];
            const int pointer_block_q = i * rows_per_round;
            // keys streamed for the round (seq_gen.hpp streams the same range): [floor128(q0 - W), ceil128(q0 + round + W))
            int pointer_block_k = pointer_block_q - window_size;
            pointer_block_k = pointer_block_k > 0 ? (pointer_block_k & ~127) : 0;
            int kv_end = (pointer_block_q + rows_per_round + window_size + 127) & ~127;
            kv_end = kv_end < L_padded ? kv_end : L_padded;
            for (int h = 0; h < halves; h++){
                pointer_block_inner_q[h] = pointer_block_q + slot * rows_per_core + h * lq;
            }
            // keys any of this core's rows can see
            const int core_k_lo = pointer_block_inner_q[0] - window_size;
            int core_k_hi = pointer_block_inner_q[0] + rows_per_core - 1 + window_size;
            core_k_hi = core_k_hi < L_valid - 1 ? core_k_hi : L_valid - 1;
            const int kv_blocks = (kv_end - pointer_block_k) / lk_block;
            bool first = true;
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                const int block_k = pointer_block_k + block_idx * lk_block;
                if (block_k + lk_block - 1 < core_k_lo || block_k > core_k_hi){
                    // no key of the block is visible to this core: take its K and V^T pieces without computing
                    for (int j = 0; j < 16; j++){
                        take_a();
                        _lock_release(a_prod_lock);
                        take_b();
                        _lock_release(b_prod_lock);
                    }
                    continue;
                }
                for (int h = 0; h < halves; h++){
                    aie::store_v(m + h * 128, rows8(prev_m_local[h]));
                    aie::store_v(m + h * 128 + 64, rows8(prev_m_local[h] + 8));
                }
                // K tile j: dh 0 .. 127 on port a, 128 .. 255 on port b
                for (int j = 0; j < 8; j++){
                    const int k_cur = block_k + j * lk;
                    bf16 *k0 = take_a();
                    bf16 *k1 = take_b();
                    for (int h = 0; h < halves; h++){
                        _attn_qk_bfp16(s + h * lq * lk_block + j * lq * lk, (const bfp16ebs8*)((const uint8_t*)q + h * q_bfp_bytes),
                                       (const bfp16ebs8*)k0, (const bfp16ebs8*)k1);
                    }
                    _lock_release(a_prod_lock);
                    _lock_release(b_prod_lock);
                    for (int h = 0; h < halves; h++){
                        apply_mask_and_get_max(s + h * lq * lk_block + j * lq * lk, m + h * 128, lanes, pointer_block_inner_q[h], window_size,
                                               k_cur, L_valid);
                    }
                }
                for (int h = 0; h < halves; h++){
                    aie::store_v(new_m_local[h], row_max(m + h * 128));
                    {
                        aie::vector<bf16, lq> prev_m = aie::load_v<lq>(prev_m_local[h]);
                        aie::vector<bf16, lq> new_m = aie::load_v<lq>(new_m_local[h]);
                        aie::vector<bf16, lq> limit = aie::add(prev_m, lazy_max_step);
                        aie::store_v(new_m_local[h], aie::select(prev_m, new_m, aie::gt(new_m, limit)));
                    }
                    // y only needs rescaling when a row's running max moved (never in the first block computed)
                    const bool rescale = calculate_c(c[h], prev_m_local[h], new_m_local[h]) && !first;
                    // P of half h as bfp16 at byte h x 2304 of s (half 0's S is used up by then)
                    softmax_p_l((bfp16ebs8*)((uint8_t*)s + h * 2304), s + h * lq * lk_block, new_m_local[h], l[h], c[h]);
                    if (rescale){
                        calculate_y(y + h * lq * dh, c[h]);
                    }
                }
                // V^T piece j: dh blocks 2 j, 2 j + 1 on port a, dh / 16 + 2 j, dh / 16 + 2 j + 1 on port b
                for (int j = 0; j < 8; j++){
                    bf16 *v0 = take_a();
                    _attn_pv_pair(y, (const bfp16ebs8*)s, (const bfp16ebs8*)v0, 2 * j);
                    _lock_release(a_prod_lock);
                    bf16 *v1 = take_b();
                    _attn_pv_pair(y, (const bfp16ebs8*)s, (const bfp16ebs8*)v1, dh / 16 + 2 * j);
                    _lock_release(b_prod_lock);
                }
                for (int h = 0; h < halves; h++){
                    aie::store_v(prev_m_local[h], aie::load_v<lq>(new_m_local[h]));
                }
                first = false;
            }
            for (int h = 0; h < halves; h++){
                aie::vector<float, lq> l_vec = aie::inv(aie::load_v<lq>(l[h]));
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(l_vec);
                aie::store_v(l_bf16[h], l_acc.template to_vector<bf16>());
            }
            for (int h = 0; h < halves; h++){
                for (int o_row = 0; o_row < lq / 8; o_row++){
                    for (int o_col = 0; o_col < dh / 8; o_col++){
                        _lock_acquire(o_prod_lock);
                        is_o_ping = !is_o_ping;
                        bf16 *o = is_o_ping ? o_ping : o_pong;
                        scale_div_aie(o, l_bf16[h] + o_row * 8, y + h * lq * dh + o_row * 8 * dh + o_col * 64);
                        _lock_release(o_cons_lock);
                    }
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}
