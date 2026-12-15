// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "typedef.hpp"
#include "flm_rsqrt.h"

#include "passThroughCommon.hpp"

constexpr int VEC = 16;
// Two interleaved streams: a single accumulator serialises back-to-back
// mac_square on its own dependency, and a 16-wide vector is too narrow to
// cover the latency. Two of them halve the recurrence.
static_assert(MODEL_DIM % (2 * VEC) == 0, "MODEL_DIM must cover a whole number of interleaved pairs");

///@brief  rms norm: y = norm(x) * w
void rms_norm(
    bf16 *restrict y,
    const bf16 *restrict x,
    const bf16 *restrict w
){
    constexpr float one_over_D = 1.0f / (float)MODEL_DIM;
    const int F = MODEL_DIM / (2 * VEC);

    bf16 *it_y_0 = const_cast<bf16*>(y);
    bf16 *it_y_1 = const_cast<bf16*>(y) + VEC;
    bf16 *it_x_0 = const_cast<bf16*>(x);
    bf16 *it_x_1 = const_cast<bf16*>(x) + VEC;
    bf16 *it_w_0 = const_cast<bf16*>(w);
    bf16 *it_w_1 = const_cast<bf16*>(w) + VEC;

    aie::accum<accfloat, VEC> sum_squares_0 = aie::zeros<accfloat>();
    aie::accum<accfloat, VEC> sum_squares_1 = aie::zeros<accfloat>();

    for (int i = 0; i < F; i++){
        auto x_vec_0 = aie::load_v<VEC>(it_x_0);
        auto x_vec_1 = aie::load_v<VEC>(it_x_1);
        sum_squares_0 = aie::mac_square(sum_squares_0, x_vec_0);
        sum_squares_1 = aie::mac_square(sum_squares_1, x_vec_1);
        it_x_0 += 2 * VEC;
        it_x_1 += 2 * VEC;
    }

    it_x_0 = const_cast<bf16*>(x);
    it_x_1 = const_cast<bf16*>(x) + VEC;

    aie::vector<float, VEC> mx_vec = aie::add(sum_squares_0.template to_vector<float>(),
                                              sum_squares_1.template to_vector<float>());
    float sum = aie::reduce_add(mx_vec);
    sum = AIE_FADD(AIE_FMUL(sum, one_over_D), RMS_EPS);
    const float divrms = flm_rsqrt(sum);

    for (int i = 0; i < F; i++){
        aie::vector<bf16, VEC> x_vec_0 = aie::load_v<VEC>(it_x_0);
        aie::vector<bf16, VEC> x_vec_1 = aie::load_v<VEC>(it_x_1);
        aie::vector<bf16, VEC> w_vec_0 = aie::load_v<VEC>(it_w_0);
        aie::vector<bf16, VEC> w_vec_1 = aie::load_v<VEC>(it_w_1);
        aie::vector<float, VEC> wx_vec_0 = aie::mul(x_vec_0, w_vec_0);
        aie::vector<float, VEC> wx_vec_1 = aie::mul(x_vec_1, w_vec_1);
        aie::vector<bf16, VEC> o_vec_0 = aie::mul(wx_vec_0, divrms);
        aie::vector<bf16, VEC> o_vec_1 = aie::mul(wx_vec_1, divrms);
        aie::store_v(it_y_0, o_vec_0);
        aie::store_v(it_y_1, o_vec_1);
        it_x_0 += 2 * VEC;
        it_x_1 += 2 * VEC;
        it_y_0 += 2 * VEC;
        it_y_1 += 2 * VEC;
        it_w_0 += 2 * VEC;
        it_w_1 += 2 * VEC;
    }
}

///@brief y = (a + b) * s. y may alias a or b (the two streams never touch the
///       same offset), so none of them is restrict.
void add_scale(bf16 *y, const bf16 *a, const bf16 *b, bf16 s){
    aie::vector<bf16, VEC> ss = aie::broadcast<bf16, VEC>(s);
    for (int i = 0; i < MODEL_DIM / (2 * VEC); i++) {
        aie::vector<bf16, VEC> a0 = aie::load_v<VEC>(a);
        aie::vector<bf16, VEC> a1 = aie::load_v<VEC>(a + VEC);
        aie::vector<bf16, VEC> b0 = aie::load_v<VEC>(b);
        aie::vector<bf16, VEC> b1 = aie::load_v<VEC>(b + VEC);
        aie::vector<bf16, VEC> s0 = aie::add(a0, b0);
        aie::vector<bf16, VEC> s1 = aie::add(a1, b1);
        aie::store_v(y, aie::mul(s0, ss).template to_vector<bf16>());
        aie::store_v(y + VEC, aie::mul(s1, ss).template to_vector<bf16>());
        a += 2 * VEC;
        b += 2 * VEC;
        y += 2 * VEC;
    }
}

///@brief y = a + b. y may alias a or b.
void add(bf16 *y, const bf16 *a, const bf16 *b){
    for (int i = 0; i < MODEL_DIM / (2 * VEC); i++) {
        aie::vector<bf16, VEC> a0 = aie::load_v<VEC>(a);
        aie::vector<bf16, VEC> a1 = aie::load_v<VEC>(a + VEC);
        aie::vector<bf16, VEC> b0 = aie::load_v<VEC>(b);
        aie::vector<bf16, VEC> b1 = aie::load_v<VEC>(b + VEC);
        aie::store_v(y, aie::add(a0, b0));
        aie::store_v(y + VEC, aie::add(a1, b1));
        a += 2 * VEC;
        b += 2 * VEC;
        y += 2 * VEC;
    }
}


extern "C" {

// One decoder layer per call. y is the outgoing packet buffer: y + 14 holds the
// packet id, y + 16 the data, so every send first picks a destination.
// The norm weights arrive one vector per fill, in the order they are used:
//   input, post_attention, pre_feedforward_2 (MoE input), pre_feedforward (dense
//   input), post_feedforward_1 (dense out), post_feedforward_2 (MoE out),
//   post_feedforward.
// Every x fill is MODEL_DIM_PAD long (layer input, o_proj, dense down, MoE);
// only the first MODEL_DIM are read.
// IS_SWA[0]: 1 for a sliding layer, 0 for a global one; IS_SWA[1]: the layer
// scalar's bf16 bits.
void rms_residual(
    bf16 * AIE_DMA_RESTRICT y,
    bf16 * AIE_DMA_RESTRICT x_ping,
    bf16 * AIE_DMA_RESTRICT x_pong,
    bf16 * AIE_DMA_RESTRICT w,
    bf16 * AIE_DMA_RESTRICT x_temp_buf,
    int* IS_SWA
){
    constexpr int w_prod_lock = 0;
    constexpr int w_cons_lock = 1;
    constexpr int y_prod_lock = 2;
    constexpr int y_cons_lock = 3;
    constexpr int x_prod_lock = 4;
    constexpr int x_cons_lock = 5;
#if defined(__chess__)
    uint32_t* pkt_id_ptr = reinterpret_cast<uint32_t*>(y + 14);
#else
    // Peano may assume the lock calls cannot read the packet id and drop a
    // store that a later one overwrites; the packet then goes to the wrong
    // consumer and the layer hangs. volatile keeps every store.
    volatile uint32_t* pkt_id_ptr = reinterpret_cast<volatile uint32_t*>(y + 14);
#endif
    bf16* x;
    bf16* h = x_temp_buf;                 // the residual stream (x, then h1)
    bf16* t = x_temp_buf + MODEL_DIM;     // the feed-forward sum
    bf16* yd = y + 16;

    AIE_PERSIST_ZERO static bool is_x_ping = false;

    // 1. layer input: keep it for the residual, send input_layernorm(x) to
    //    the proj engine once per q/k/v round.
    _lock_acquire(x_cons_lock);
    // the host writes the RTP before it sends the layer input
    const int is_swa = IS_SWA[0];
    const bf16 layer_scalar = *((bf16*)(IS_SWA + 1));
    const int qkv_repeats = is_swa ? SWA_QKV_REPEATS : QK_REPEATS;
    is_x_ping = !is_x_ping;
    x = is_x_ping ? x_ping : x_pong;
    _memcpy<MODEL_DIM * 2>((uint8*)h, (uint8*)x);
    _lock_release(x_prod_lock);
    *pkt_id_ptr = pkt_id_rms_to_proj;
    _lock_acquire(w_cons_lock);
    rms_norm(yd, h, w);
    _lock_release(w_prod_lock);
    _lock_release(y_cons_lock, qkv_repeats);

    // 2. o_proj result: h1 = x + post_attention_layernorm(o)
    _lock_acquire(x_cons_lock);
    _lock_acquire(y_prod_lock, qkv_repeats);
    is_x_ping = !is_x_ping;
    x = is_x_ping ? x_ping : x_pong;
    _lock_acquire(w_cons_lock);
    rms_norm(t, x, w);
    _lock_release(w_prod_lock);
    _lock_release(x_prod_lock);
    add(h, h, t);

    // 3. pre_feedforward_layernorm_2(h1) to GLU (MoE input; the router reads
    //    it there) ...
    *pkt_id_ptr = pkt_id_rms_to_glu;
    _lock_acquire(w_cons_lock);
    rms_norm(yd, h, w);
    _lock_release(w_prod_lock);
    _lock_release(y_cons_lock, 1);
    _lock_acquire(y_prod_lock, 1);

    //    ... and pre_feedforward_layernorm(h1) to the proj engine for the
    //    dense MLP's up/gate.
    *pkt_id_ptr = pkt_id_rms_to_proj;
    _lock_acquire(w_cons_lock);
    rms_norm(yd, h, w);
    _lock_release(w_prod_lock);
    _lock_release(y_cons_lock, UP_GATE_REPEATS);

    // 4. dense down result: t = post_feedforward_layernorm_1(d)
    _lock_acquire(x_cons_lock);
    _lock_acquire(y_prod_lock, UP_GATE_REPEATS);
    is_x_ping = !is_x_ping;
    x = is_x_ping ? x_ping : x_pong;
    _lock_acquire(w_cons_lock);
    rms_norm(t, x, w);
    _lock_release(w_prod_lock);
    _lock_release(x_prod_lock);

    // 5. MoE output from GLU: t += post_feedforward_layernorm_2(m), then
    //    out = (h1 + post_feedforward_layernorm(t)) * layer_scalar.
    _lock_acquire(x_cons_lock);
    *pkt_id_ptr = pkt_id_rms_to_it;
    is_x_ping = !is_x_ping;
    x = is_x_ping ? x_ping : x_pong;
    _lock_acquire(w_cons_lock);
    rms_norm(yd, x, w);
    _lock_release(w_prod_lock);
    _lock_release(x_prod_lock);
    add(t, t, yd);
    _lock_acquire(w_cons_lock);
    rms_norm(yd, t, w);
    _lock_release(w_prod_lock);
    add_scale(yd, h, yd, layer_scalar);
    _lock_release(y_cons_lock, 1);
    _lock_acquire(y_prod_lock, 1);
}

}
