// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.


#include "aie_kernel_utils.h"
#include "aie_array_layout.h"
#include "lut_based_ops.h"

template<int L>
void activate_gate(bf16* gate){
    bf16* gate_ptr = gate;
    for (int i = 0; i < L; i += 16) {
        aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate_ptr);
        gate_vec = getSigmoidBf16_nonLUT<16>(gate_vec);

        aie::store_v(gate_ptr, gate_vec);
        gate_ptr += 16;
    }
}


template<int L>
void activate_gate_sliu(bf16* gate){
    bf16* gate_ptr = gate;
    for (int i = 0; i < L; i += 16) {
        aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate_ptr);
        gate_vec = getActivationBf16(gate_vec);
        aie::store_v(gate_ptr, gate_vec);
        gate_ptr += 16;
    }
}

template<int L>
void apply_gate(bf16 * y, const bf16 * gate, const bf16 * attn_out){
    bf16* gate_ptr_0 = const_cast<bf16*>(gate);
    bf16* gate_ptr_1 = const_cast<bf16*>(gate) + 16;
    bf16* attn_out_ptr_0 = const_cast<bf16*>(attn_out);
    bf16* attn_out_ptr_1 = const_cast<bf16*>(attn_out) + 16;
    bf16* y_ptr_0 = y;
    bf16* y_ptr_1 = y + 16;
    for (int i = 0; i < L; i += 32) {
        aie::vector<bf16, 16> gate_vec_0 = aie::load_v<16>(gate_ptr_0);
        aie::vector<bf16, 16> gate_vec_1 = aie::load_v<16>(gate_ptr_1);
        aie::vector<bf16, 16> attn_out_vec_0 = aie::load_v<16>(attn_out_ptr_0);
        aie::vector<bf16, 16> attn_out_vec_1 = aie::load_v<16>(attn_out_ptr_1);

        aie::vector<bf16, 16> y_vec_0 = aie::mul(gate_vec_0, attn_out_vec_0);
        aie::vector<bf16, 16> y_vec_1 = aie::mul(gate_vec_1, attn_out_vec_1);

        aie::store_v(y_ptr_0, y_vec_0);
        aie::store_v(y_ptr_1, y_vec_1);
        gate_ptr_0 += 32;
        gate_ptr_1 += 32;
        attn_out_ptr_0 += 32;
        attn_out_ptr_1 += 32;
        y_ptr_0 += 32;
        y_ptr_1 += 32;
    }
}

constexpr int gate_prod_lock = 0;
constexpr int gate_cons_lock = 1;
constexpr int attn_out_prod_lock = 2;
constexpr int attn_out_cons_lock = 3;
constexpr int gated_attn_out_prod_lock = 4;
constexpr int gated_attn_out_cons_lock = 5;
constexpr int rtp_available_lock = 6;
// phase 1: qkv proj, D -> (D + D // 2) to RoPE
// phase 2: o_proj, D -> D to rms_residual
// phase 3: up/gate proj, D -> D * 8 to MT_GLU
// phase 4: down proj, D * 4 -> D, to rms_residual
// phase 4 is special, do not clear y to zero
extern "C" {

void gate(
    bf16 * y,
    bf16 * gate,
    bf16 * attn_out
)
{
    // Stage 7b: one invocation is one token of the delta-net branch, and the
    // gated row leaves once, to DDR. Must stay in step with gate_tile.repeats
    // in iron/gate.py.
    //
    // Full attention's DQ-wide sigmoid gate lives in the gated_attention_verify
    // project; this one is the delta-net's silu gate and nothing else.
    const int repeats = 1;

    // z arrives from MT[2] well before o does, and the norm's y trails it by a
    // whole delta-rule scan. Acquiring the gate first is what lets the SiLU run
    // while the array is still busy; both are strictly in-order token streams,
    // so token t always meets token t.
    _lock_acquire(gate_cons_lock);
#if !defined(SKIP_GATE)  // timing experiment: locks only
    activate_gate_sliu<Linear_DV>(gate);
#endif

    _lock_acquire(attn_out_cons_lock);
    _lock_acquire(gated_attn_out_prod_lock, repeats);
#if !defined(SKIP_GATE)
    apply_gate<Linear_DV>(y, gate, attn_out);
#endif

    _lock_release(gate_prod_lock);
    _lock_release(attn_out_prod_lock);
    _lock_release(gated_attn_out_cons_lock, repeats);
}
}