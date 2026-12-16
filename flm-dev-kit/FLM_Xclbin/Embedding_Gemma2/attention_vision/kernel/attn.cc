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

// Port a (DMA S2MM 0) carries, per round, the q of the group's members 0-7 and then K, one 64-key block a piece; port b
// (S2MM 1) the q of members 8-15 and then V^T. Each block takes its K piece (x, P = exp2 x) and then its V^T piece (P V); the
// ping-pong buffers let both ports run up to two blocks ahead. Blocks go in pairs: both K pieces (P into p and p2), then
// both V^T pieces in one pass over y.
extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        bf16 *__restrict a_ping,
        bf16 *__restrict a_pong,
        bf16 *__restrict b_ping,
        bf16 *__restrict b_pong,
        bf16 *__restrict p,
        bf16 *__restrict p2,
        bf16 *__restrict m,
        float *__restrict y,
        float *__restrict l,
        int *rtp,
        const int row,
        const int col
    ){
        KERNEL_RNE_SCOPE
        static bool is_a_ping AIE_PERSIST_ZERO = false;
        static bool is_b_ping AIE_PERSIST_ZERO = false;
        static bool is_o_ping AIE_PERSIST_ZERO = false;

        // this core's place among the 16 cores of its group (columns 4 g .. 4 g + 3): the 4 cores whose o go to one memtile
        // (2 (col / 2) + row / 2) are consecutive members, so each memtile returns 4 lq consecutive rows
        const int mt = (col & ~1) + (row >> 1);
        const int member = (mt & 3) * 4 + (row & 1) * 2 + (col & 1);
        const int q_port_b = member >= 8;
        const int q_begin = (member & 7) * q_bytes;

        auto take_a = [&]() -> uint8_t * {
            _lock_acquire(a_cons_lock);
            is_a_ping = !is_a_ping;
            return (uint8_t *)(is_a_ping ? a_ping : a_pong);
        };
        auto take_b = [&]() -> uint8_t * {
            _lock_acquire(b_cons_lock);
            is_b_ping = !is_b_ping;
            return (uint8_t *)(is_b_ping ? b_ping : b_pong);
        };
        uint8_t *const pa = (uint8_t *)p;
        uint8_t *const pb = (uint8_t *)p2;

        // RTPs: rtp[0] = L_valid (real keys; K / V rows past it are zero padding), rtp[1] = 64-key blocks, rtp[2] = this
        // core's rounds
        int i = 0;
        int rounds;
        do{
            // -m starts at 0: the first block seeds it from each row tile's first group
            zero_vectorized<bf16, row_tiles * 64>(m);
            zero_vectorized<float, row_tiles * 64>(l);
            zero_vectorized<float, lq * dh>(y);

            // q: both ports carry 8 members' q, in member order
            for (int pi = 0; pi < q_pieces_per_port; pi++){
                const int lo = pi * piece_bytes;
                const bool mine = q_begin >= lo && q_begin < lo + piece_bytes;
                uint8_t *qa = take_a();
                if (!q_port_b && mine) copy_bytes((uint8_t *)q, qa + (q_begin - lo), q_bytes);
                _lock_release(a_prod_lock);
                uint8_t *qb = take_b();
                if (q_port_b && mine) copy_bytes((uint8_t *)q, qb + (q_begin - lo), q_bytes);
                _lock_release(b_prod_lock);
            }

            // the RTPs are read only once data has arrived: the host writes them before it streams, but the core may start
            // (and would see stale values) before then
            const int L_valid = rtp[0];
            const int blocks = rtp[1];

            const uint8_t *qc = (const uint8_t *)q;
            // P of block blk into pp with the fast path; true when it needs the redo. The seed sets m from the first group
            // of each row tile; y and l are still 0, nothing to rescale.
            auto qk = [&](uint8_t *pp, const uint8_t *k, int blk) -> bool {
                const int lim = L_valid - blk * kblk;
                if (lim < kblk) {
                    if (blk == 0)
                        for (int r = 0; r < row_tiles; r++) move_max<true>(m, qc, k, r, 0, lim, true);
                    return qk_exp<true>(pp, m, qc, k, lim);
                }
                if (blk == 0)
                    for (int r = 0; r < row_tiles; r++) move_max<false>(m, qc, k, r, 0, lim, true);
                return qk_exp<false>(pp, m, qc, k, lim);
            };
            // the redo moves m and rescales y and l: every earlier block's P V must be in y by then
            auto redo = [&](uint8_t *pp, const uint8_t *k, int blk) {
                const int lim = L_valid - blk * kblk;
                if (lim < kblk) qk_exp_redo<true>(pp, m, y, l, qc, k, lim);
                else qk_exp_redo<false>(pp, m, y, l, qc, k, lim);
            };
            auto pv = [&](const uint8_t *pp) {
                const uint8_t *v = take_b();
                pv_block<1>(y, pp, v, pp, v);
                _lock_release(b_prod_lock);
            };

            for (int blk = 0; blk < blocks; blk += 2){
                const uint8_t *k = take_a();
                if (qk(pa, k, blk)) [[unlikely]] redo(pa, k, blk);
                _lock_release(a_prod_lock);
                l_block(l, pa);
                if (blk + 1 == blocks) {
                    pv(pa);
                    break;
                }
                k = take_a();
                if (qk(pb, k, blk + 1)) [[unlikely]] {
                    pv(pa);
                    redo(pb, k, blk + 1);
                    _lock_release(a_prod_lock);
                    l_block(l, pb);
                    pv(pb);
                    continue;
                }
                _lock_release(a_prod_lock);
                l_block(l, pb);
                const uint8_t *v0 = take_b();
                const uint8_t *v1 = take_b();
                pv_block<2>(y, pa, v0, pb, v1);
                _lock_release(b_prod_lock);
                _lock_release(b_prod_lock);
            }

            for (int r = 0; r < row_tiles; r++){
                _lock_acquire(o_prod_lock);
                is_o_ping = !is_o_ping;
                output_tile(is_o_ping ? o_ping : o_pong, y, l, r);
                _lock_release(o_cons_lock);
            }
            i++;
            rounds = rtp[2];
        } while (i < rounds);
    }
}
