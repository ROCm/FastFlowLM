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

#ifdef STATELESS_X
// One run = one layer. The kind of layer comes from the RTP the host writes (and releases with lock 6) at the start of every run, so the core keeps no
// count of where it is in the layer period: a firmware design reload between two runs (another process's command) cannot change what the next run does.
void gate(
    bf16 * y,
    bf16 * gate,
    bf16 * attn_out,
    int32_t * rtp
)
{
    FLM_SET_FLOOR_ROUNDING();
    KERNEL_RNE_SCOPE(6)
    const int repeats = MODEL_DIM / QXNX_ROW_BLOCK_SIZE / MVM_CORES;
    _lock_acquire(rtp_available_lock);
#if BATCH_B > 1
    // b2: one sequence at a time (gate values and attention output arrive per sequence); y holds every sequence's row
    const bool attn = rtp[0] == GATE_MODE_ATTN;
    _lock_acquire(gated_attn_out_prod_lock, repeats);
    for (int b = 0; b < BATCH_B; b++) {
        _lock_acquire(gate_cons_lock);
        if (attn) activate_gate<DQ>(gate); else activate_gate_sliu<Linear_DV>(gate);
        _lock_acquire(attn_out_cons_lock);
        if (attn) apply_gate<DQ>(y + b * DQ, gate, attn_out); else apply_gate<Linear_DV>(y + b * Linear_DV, gate, attn_out);
        _lock_release(gate_prod_lock);
        _lock_release(attn_out_prod_lock);
    }
    _lock_release(gated_attn_out_cons_lock, repeats);
    return;
#endif
    if (rtp[0] == GATE_MODE_ATTN){
        _lock_acquire(gate_cons_lock);
        activate_gate<DQ>(gate);

        _lock_acquire(attn_out_cons_lock);
        _lock_acquire(gated_attn_out_prod_lock, repeats);
        apply_gate<DQ>(y, gate, attn_out);

        _lock_release(gate_prod_lock);
        _lock_release(attn_out_prod_lock);
        _lock_release(gated_attn_out_cons_lock, repeats);
    }
    else {
        _lock_acquire(gate_cons_lock);
        activate_gate_sliu<Linear_DV>(gate);

        _lock_acquire(attn_out_cons_lock);
        _lock_acquire(gated_attn_out_prod_lock, repeats);
        apply_gate<Linear_DV>(y, gate, attn_out);

        _lock_release(gate_prod_lock);
        _lock_release(attn_out_prod_lock);
        _lock_release(gated_attn_out_cons_lock, repeats);
    }
}
#else
void gate(
    bf16 * y,
    bf16 * gate,
    bf16 * attn_out
)
{
    FLM_SET_FLOOR_ROUNDING();
    KERNEL_RNE_SCOPE(6)
    const int repeats = MODEL_DIM / QXNX_ROW_BLOCK_SIZE / MVM_CORES;
    // _lock_acquire(rtp_available_lock);
    // _lock_acquire(gate_cons_lock);
    // _lock_release(gate_cons_lock);

    for (int layer = 0; layer < LAYER_PERIOD; layer++)
    if (layer == LAYER_PERIOD - 1){
        _lock_acquire(gate_cons_lock);
        activate_gate<DQ>(gate);

        _lock_acquire(attn_out_cons_lock);
        _lock_acquire(gated_attn_out_prod_lock, repeats);
        apply_gate<DQ>(y, gate, attn_out);

        _lock_release(gate_prod_lock);
        _lock_release(attn_out_prod_lock);
        _lock_release(gated_attn_out_cons_lock, repeats);
    }
    else {
        _lock_acquire(gate_cons_lock);
        activate_gate_sliu<Linear_DV>(gate);

        _lock_acquire(attn_out_cons_lock);
        _lock_acquire(gated_attn_out_prod_lock, repeats);
        apply_gate<Linear_DV>(y, gate, attn_out);

        _lock_release(gate_prod_lock);
        _lock_release(attn_out_prod_lock);
        _lock_release(gated_attn_out_cons_lock, repeats);
    }
}
#endif
}