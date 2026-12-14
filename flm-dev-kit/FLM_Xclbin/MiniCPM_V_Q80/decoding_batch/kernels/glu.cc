// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.


#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "lut_based_ops.h"


template<int L>
void glu_halves(bf16 * y, const bf16 * hid, const bf16 * gate) {
    bf16* gate_ptr = const_cast<bf16*>(gate);
    bf16* hid_ptr = const_cast<bf16*>(hid);
    bf16* y_ptr = y;
    for (int i = 0; i < L / 2; i += 16) {
        aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate_ptr + i);
        aie::vector<bf16, 16> hid_vec = aie::load_v<16>(hid_ptr + i);
        gate_vec = getActivationBf16(gate_vec);

        aie::vector<bf16, 16> y_vec = aie::mul(gate_vec, hid_vec);
        aie::store_v(y_ptr + i, y_vec);
    }
}

template<int L>
void pseduo_glu(bf16 * y, const bf16 * x) {
    glu_halves<L>(y, x, x + L / 2);
}

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int y_prod_lock = 2;
constexpr int y_cons_lock = 3;
// phase 1: qkv proj, D -> (D + D // 2) to RoPE
// phase 2: o_proj, D -> D to rms_residual
// phase 3: up/gate proj, D -> D * 8 to MT_GLU
// phase 4: down proj, D * 4 -> D, to rms_residual
// phase 4 is special, do not clear y to zero
extern "C" {
AIE_PERSIST_ZERO static bool is_x_ping = false;
void glu(
    bf16 * y,
    const bf16 * x_ping,
    const bf16 * x_pong
)
{
    FLM_SET_FLOOR_ROUNDING();
    KERNEL_RNE_SCOPE(5)
    static_assert((2 * INTERMEDIATE_SIZE) % GLU_SLICE == 0, "GLU_SLICE must divide 2 * INTERMEDIATE_SIZE");
    constexpr int chunks = 2 * INTERMEDIATE_SIZE / GLU_SLICE; // number of chunks in one GLU, each chunk is GLU_SLICE in size
    _lock_acquire(y_prod_lock, O_DOWN_REPEATS);

    bf16* y_it = y;

#if BATCH_B > 5
    // b2 with 6+ sequences: the input comes one sequence's round (GLU_SLICE / 2 values) per buffer, so the core keeps
    // B hidden rows and only two small buffers; the up round is copied into y, the gate round then makes y in place
    static_assert(GLU_SLICE / 2 == QXNX_ROW_BLOCK_SIZE * MVM_CORES, "a GLU slice must be one up round and one gate round");
    constexpr int half = GLU_SLICE / 2;
    for (int i = 0; i < chunks; i++) {
        for (int b = 0; b < BATCH_B; b++) {
            is_x_ping = !is_x_ping;
            const bf16* up = is_x_ping ? x_ping : x_pong;
            bf16* hid = y + b * INTERMEDIATE_SIZE + i * half;
            _lock_acquire(x_cons_lock);
            for (int k = 0; k < half; k += 32) {
                aie::store_v(hid + k, aie::load_v<32>(up + k));
            }
            _lock_release(x_prod_lock);
        }
        for (int b = 0; b < BATCH_B; b++) {
            is_x_ping = !is_x_ping;
            const bf16* gate = is_x_ping ? x_ping : x_pong;
            bf16* hid = y + b * INTERMEDIATE_SIZE + i * half;
            _lock_acquire(x_cons_lock);
            glu_halves<GLU_SLICE>(hid, hid, gate);
            _lock_release(x_prod_lock);
        }
    }
    (void)y_it;
#elif BATCH_B > 1
    // b2: a slice is [up round: sequence 0..B-1][gate round: sequence 0..B-1], GLU_SLICE / 2 values each
    static_assert(GLU_SLICE / 2 == QXNX_ROW_BLOCK_SIZE * MVM_CORES, "a GLU slice must be one up round and one gate round");
    constexpr int half = GLU_SLICE / 2;
    for (int i = 0; i < chunks; i++) {
        is_x_ping = !is_x_ping;
        const bf16* x_using = is_x_ping ? x_ping : x_pong;
        _lock_acquire(x_cons_lock);
        for (int b = 0; b < BATCH_B; b++) {
            glu_halves<GLU_SLICE>(y + b * INTERMEDIATE_SIZE + i * half, x_using + b * half, x_using + (BATCH_B + b) * half);
        }
        _lock_release(x_prod_lock);
    }
    (void)y_it;
#else
    for (int i = 0; i < chunks; i++) {
        is_x_ping = !is_x_ping;
        const bf16* x_using = is_x_ping ? x_ping : x_pong;
        _lock_acquire(x_cons_lock);
        pseduo_glu<GLU_SLICE>(y_it, x_using);
        y_it += GLU_SLICE / 2;
        _lock_release(x_prod_lock);
    }
#endif
    
    _lock_release(y_cons_lock, O_DOWN_REPEATS);
}


}