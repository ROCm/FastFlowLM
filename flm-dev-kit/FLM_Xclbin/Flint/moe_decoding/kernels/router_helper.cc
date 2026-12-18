// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "model_spec.h"
#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "router_block.hpp"

// In the router CT (the tile above), reached with _up_lock_*.
constexpr int router_helper_x_ready_lock = 13;     // the router copied x
constexpr int router_helper_finished_lock = 14;    // set when this tile's logits are in

// This tile's weight blocks, two buffers shared by two streams:
//   S2MM 0 (IT5 channel 0 -> MT5 half 1): experts 64..127 (A, 16 blocks)
//   S2MM 1 (IT5 channel 1, direct):       experts 128..255 (B, 32 blocks)
// Both fill the buffers in turn and release w_cons_lock. S2MM 0 waits on
// w_prod_lock, S2MM 1 on b_prod_lock, so the order is fixed: the last two A
// blocks free their buffers to B, and the last two B blocks hand them back to
// the next call's A.
constexpr int w_prod_lock = 0;
constexpr int w_cons_lock = 1;
constexpr int b_prod_lock = 2;

constexpr int HELPER_FIRST_EXPERT = 64;     // MT5 half 0 is the router's
constexpr int MT5_EXPERTS = 128;            // MT5 holds 0..127, the rest come direct
constexpr int BLOCKS_PER_ROW = MODEL_DIM / router_weight_col_block;
constexpr int A_BLOCKS = (MT5_EXPERTS - HELPER_FIRST_EXPERT) / router_weight_row_block * BLOCKS_PER_ROW;
constexpr int B_BLOCKS = (NUM_EXPERTS - MT5_EXPERTS) / router_weight_row_block * BLOCKS_PER_ROW;
static_assert(A_BLOCKS % 2 == 0 && B_BLOCKS % 2 == 0 && B_BLOCKS >= 2, "ping/pong alignment");
static_assert((NUM_EXPERTS - MT5_EXPERTS) % router_weight_row_block == 0);

extern "C" {
// Router logits of experts 64 .. NUM_EXPERTS-1, written straight into the
// router CT's logit buffer. The router does 0..63 from its own stream at the
// same time.
void router_helper(
    bf16* AIE_DMA_RESTRICT x_in,                  // the router's copy of x (router memory)
    bfloat16* AIE_DMA_RESTRICT w_block_ping,      // this tile's weight blocks
    bfloat16* AIE_DMA_RESTRICT w_block_pong,
    float* logits                         // NUM_EXPERTS fp32 (router memory)
)
{
    static bool is_ping = true;

    _up_lock_acquire(router_helper_x_ready_lock);
    int n = 0;
    for (AIE_LOCK_LOOP_CTR i = HELPER_FIRST_EXPERT; i < NUM_EXPERTS; i += router_weight_row_block) {
        for (AIE_LOCK_LOOP_CTR j = 0; j < MODEL_DIM; j += router_weight_col_block) {
            _lock_acquire(w_cons_lock);
            router_block_matvec(is_ping ? w_block_ping : w_block_pong, x_in + j, logits + i);
            // A blocks 0 .. A-3 and the last 2 B blocks go back to S2MM 0, the
            // rest to S2MM 1
            const bool to_b = (n >= A_BLOCKS - 2) && (n < A_BLOCKS + B_BLOCKS - 2);
            _lock_release(to_b ? b_prod_lock : w_prod_lock);
            is_ping = !is_ping;
            n++;
        }
    }
    _up_lock_release(router_helper_finished_lock);
}
}
