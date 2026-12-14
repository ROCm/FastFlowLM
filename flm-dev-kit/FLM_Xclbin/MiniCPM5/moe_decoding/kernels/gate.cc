// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Attention output gate, adapted from Qwen3_6/qwen3_6_moe_decoding/kernels/gate.cc
// (sigmoid only): y = attn_out * sigmoid(gate), DQ values per token.

#include "aie_kernel_utils.h"
#include "aie_array_layout.h"

// sigmoid(x) = (tanh(x / 2) + 1) / 2
template<int vec_size>
aie::vector<bfloat16, vec_size> getSigmoidBf16_nonLUT(aie::vector<bfloat16, vec_size> x){
    const bfloat16 half = 0.5f;
    const bfloat16 one = 1.0f;
    aie::vector<bfloat16, vec_size> v_half = aie::broadcast<bfloat16, vec_size>(half);
    aie::vector<bfloat16, vec_size> v_one = aie::broadcast<bfloat16, vec_size>(one);
    aie::accum<accfloat, vec_size> x_mul_half = aie::mul(x, v_half);
    aie::vector<bfloat16, vec_size> tanh_x_half = aie::tanh<bfloat16>(x_mul_half.template to_vector<float>());
    aie::vector<bfloat16, vec_size> tanh_x_half_plus_one = aie::add(tanh_x_half, v_one);
    return aie::mul(tanh_x_half_plus_one, v_half);
}

// sigmoid(gate) * attn_out in one pass
template<int L>
void activate_and_apply_gate_sigmoid(bf16 * y, const bf16 * gate, const bf16 * attn_out){
    const bf16* gate_ptr_0 = gate;
    const bf16* gate_ptr_1 = gate + 16;
    const bf16* attn_out_ptr_0 = attn_out;
    const bf16* attn_out_ptr_1 = attn_out + 16;
    bf16* y_ptr_0 = y;
    bf16* y_ptr_1 = y + 16;
    for (int i = 0; i < L; i += 32) {
        aie::vector<bf16, 16> gate_vec_0 = aie::load_v<16>(gate_ptr_0);
        aie::vector<bf16, 16> gate_vec_1 = aie::load_v<16>(gate_ptr_1);
        aie::vector<bf16, 16> sig_vec_0 = getSigmoidBf16_nonLUT<16>(gate_vec_0);
        aie::vector<bf16, 16> sig_vec_1 = getSigmoidBf16_nonLUT<16>(gate_vec_1);
        aie::vector<bf16, 16> attn_out_vec_0 = aie::load_v<16>(attn_out_ptr_0);
        aie::vector<bf16, 16> attn_out_vec_1 = aie::load_v<16>(attn_out_ptr_1);
        aie::vector<bf16, 16> y_vec_0 = aie::mul(sig_vec_0, attn_out_vec_0);
        aie::vector<bf16, 16> y_vec_1 = aie::mul(sig_vec_1, attn_out_vec_1);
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

extern "C" {

// One decoder layer per call. The gated output goes to o_proj once per
// row-block round of the proj engine (O_DOWN_REPEATS sends).
void gate(
    bf16 * y,
    bf16 * gate,
    bf16 * attn_out
)
{
    _lock_acquire(gate_cons_lock);
    _lock_acquire(attn_out_cons_lock);
    _lock_acquire(gated_attn_out_prod_lock, O_DOWN_REPEATS);

    activate_and_apply_gate_sigmoid<DQ>(y, gate, attn_out);

    _lock_release(gate_prod_lock);
    _lock_release(attn_out_prod_lock);
    _lock_release(gated_attn_out_cons_lock, O_DOWN_REPEATS);
}

}
