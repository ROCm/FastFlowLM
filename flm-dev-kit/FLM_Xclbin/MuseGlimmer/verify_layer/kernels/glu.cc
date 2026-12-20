// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// ---------------------------------------------------------------------------
// SwiGLU, one projection *round* at a time.
//
// The engine emits its y a round at a time: 16 cores x QXNX_ROW_BLOCK_SIZE rows
// = M_PER_ROUND (512) output rows for all L_TOKENS tokens, laid out
// [row block][token][row] -- permuted, but the same way for every round.
//
// Muse's weight blob (the same one the 1-row decode layer reads) weaves up and
// gate 256 rows at a time: round p is [up rows 256p..256p+255 | gate rows
// 256p..256p+255], i.e. row blocks 0..7 of the round are up and 8..15 are gate.
// So one round in gives half a round out:
//
//   hid[rb][t][r] = silu(gate[rb][t][r]) * up[rb][t][r],  rb = 0..7
//
// up is the first half of the round buffer and gate the second. hid keeps the
// [row block][token][row] permutation; the down phase's landing BD in the
// replay memtile un-permutes it (row = (8p + rb) * 32 + r).
// ---------------------------------------------------------------------------

#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "lut_based_ops.h"

#ifndef L_TOKENS
#define L_TOKENS 8
#endif

constexpr int GLU_ROUND  = L_TOKENS * M_PER_ROUND;          // one round in
constexpr int GLU_HALF   = GLU_ROUND / 2;                   // half a round out
constexpr int GLU_ROUNDS = 2 * INTERMEDIATE_SIZE / M_PER_ROUND;

template<int N>
void swiglu_half(bf16 * y, const bf16 * up, const bf16 * gate) {
    for (int i = 0; i < N; i += 16) {
        aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate + i);
        aie::vector<bf16, 16> up_vec = aie::load_v<16>(up + i);
        gate_vec = getActivationBf16(gate_vec);

        aie::vector<bf16, 16> y_vec = aie::mul(gate_vec, up_vec);
        aie::store_v(y + i, y_vec);
    }
}

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int y_prod_lock = 2;
constexpr int y_cons_lock = 3;

extern "C" {
// Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
AIE_PERSIST_ZERO static bool is_x_ping = false;
AIE_PERSIST_ZERO static bool is_y_ping = false;
void glu(
    bf16 * y_ping,
    bf16 * y_pong,
    const bf16 * x_ping,
    const bf16 * x_pong
)
{
    static_assert((2 * INTERMEDIATE_SIZE) % M_PER_ROUND == 0,
                  "up|gate must be whole rounds");
    static_assert(GLU_ROUNDS == UP_GATE_REPEATS,
                  "the round loop must consume exactly the rounds the up|gate mvm emits");
    static_assert(GLU_ROUNDS % 2 == 0,
                  "the ping/pong selectors are static across calls, so the round count must be even");

    for (int p = 0; p < GLU_ROUNDS; p++) {
        is_x_ping = !is_x_ping;
        const bf16 * x = is_x_ping ? x_ping : x_pong;
        _lock_acquire(x_cons_lock);

        is_y_ping = !is_y_ping;
        bf16 * y = is_y_ping ? y_ping : y_pong;
        _lock_acquire(y_prod_lock);

#if !defined(SKIP_GLU)  // timing experiment: locks only
        swiglu_half<GLU_HALF>(y, x, x + GLU_HALF);
#else
        (void)y; (void)x;
#endif

        _lock_release(x_prod_lock);
        _lock_release(y_cons_lock);
    }
}

}
