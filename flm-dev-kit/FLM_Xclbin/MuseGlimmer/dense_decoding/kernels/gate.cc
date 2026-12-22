// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

///@file gate.cc
///@brief Sigmoid output gate: y = attn * sigmoid(g), DG = DQ values per token.
///
/// g arrives from the projection engine (phase 1b), attn from the aux memtile
/// once per token; y goes to the o projection, PROJ_X_REPEATS times (one per
/// o-proj round, D / 512).

#include "aie_kernel_utils.h"
#include "aie_array_layout.h"

#ifndef HAS_ATTN_GATE
#error "gate.cc is the HAS_ATTN_GATE tile"
#endif

///@brief sigmoid(x) = (1 + tanh(x / 2)) / 2, in bf16
template<int VS>
inline aie::vector<bf16, VS> _sigmoid(aie::vector<bf16, VS> x){
    aie::accum<accfloat, VS> half_x = aie::mul(x, bf16(0.5f));
    aie::vector<bf16, VS> t = aie::tanh<bf16>(half_x.template to_vector<float>());
    aie::accum<accfloat, VS> ht = aie::mul(t, bf16(0.5f));
    aie::vector<float, VS> sf = aie::add(ht.template to_vector<float>(), 0.5f);
    aie::accum<accfloat, VS> acc;
    acc.from_vector(sf);
    return acc.template to_vector<bf16>();
}

template<int L>
inline void apply_gate(bf16 *restrict y, const bf16 *restrict g, const bf16 *restrict a){
    constexpr int VS = 16;
    static_assert(L % VS == 0);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(1)
    for (int i = 0; i < L; i += VS) {
        aie::vector<bf16, VS> sg = _sigmoid<VS>(aie::load_v<VS>(g + i));
        aie::accum<accfloat, VS> prod = aie::mul(aie::load_v<VS>(a + i), sg);
        aie::store_v(y + i, prod.template to_vector<bf16>());
    }
}

constexpr int gate_prod_lock           = 0;
constexpr int gate_cons_lock           = 1;
constexpr int attn_out_prod_lock       = 2;
constexpr int attn_out_cons_lock       = 3;
constexpr int gated_attn_out_prod_lock = 4;
constexpr int gated_attn_out_cons_lock = 5;

constexpr int PROJ_X_REPEATS = MODEL_DIM / Q4NX_ROW_BLOCK_SIZE / MVM_CORES;

extern "C" {

void gate(
    bf16 *restrict y,
    bf16 *restrict g,
    bf16 *restrict attn_out
)
{
    _lock_acquire(gate_cons_lock);
    _lock_acquire(attn_out_cons_lock);
    _lock_acquire(gated_attn_out_prod_lock, PROJ_X_REPEATS);
    apply_gate<DG>(y, g, attn_out);
    _lock_release(gate_prod_lock);
    _lock_release(attn_out_prod_lock);
    _lock_release(gated_attn_out_cons_lock, PROJ_X_REPEATS);
}

}
