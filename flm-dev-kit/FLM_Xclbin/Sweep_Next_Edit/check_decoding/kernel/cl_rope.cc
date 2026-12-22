// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include "aie_array_layout.h"
#include "aie_kernel_utils.h"
#include "typedef.hpp"

#ifndef CL_ROWS
#define CL_ROWS 9
#endif

#if !defined(HAS_QKV_BIAS) || defined(HAS_QK_NORM)
#error "cl_rope.cc follows the decode's rope.cc for qkv bias and no qk norm"
#endif

// add_bias and apply_rope: the decode's rope.cc bodies, unchanged.
template <int N>
void add_bias(
    bf16 *restrict x,
    const bf16 *restrict bias
) {
    constexpr int vector_size = AIE_BF16_LANES;
    static_assert(N % vector_size == 0);
    AIE_PREPARE_FOR_PIPELINING AIE_LOOP_RANGE(N / vector_size, N / vector_size)
    for (int i = 0; i < N / vector_size; i++) {
        aie::vector<bf16, vector_size> x_vec = aie::load_v<vector_size>(x);
        aie::vector<bf16, vector_size> b_vec = aie::load_v<vector_size>(bias);
        aie::store_v(x, aie::add(x_vec, b_vec));
        x += vector_size;
        bias += vector_size;
    }
}

void apply_rope(
    bf16 *restrict y,
    bf16 *restrict x,
    bf16 *restrict cos_val,
    bf16 *restrict sin_val
) {
    constexpr int vector_size = _fit_lanes<DH / 2, AIE_BF16_LANES>();
    const int DH_2 = DH / 2;
    constexpr int F = DH_2 / vector_size;
    bf16 *it_y_p1 = y;
    bf16 *it_y_p2 = y + DH_2;
    bf16 *it_x_p1 = x;
    bf16 *it_x_p2 = x + DH_2;
    bf16 *it_cos = cos_val;
    bf16 *it_sin = sin_val;

    AIE_PREPARE_FOR_PIPELINING AIE_LOOP_RANGE(8)
    for (int i = 0; i < F; i++) {
        aie::vector<bf16, vector_size> x1_vec = aie::load_v<vector_size>(it_x_p1);
        aie::vector<bf16, vector_size> x2_vec = aie::load_v<vector_size>(it_x_p2);
        aie::vector<bf16, vector_size> cos_vec = aie::load_v<vector_size>(it_cos);
        aie::vector<bf16, vector_size> sin_vec = aie::load_v<vector_size>(it_sin);
        aie::accum<accfloat, vector_size> C = aie::mul(x1_vec, cos_vec);
        C = aie::msc(C, x2_vec, sin_vec);
        aie::accum<accfloat, vector_size> D = aie::mul(x1_vec, sin_vec);
        D = aie::mac(D, x2_vec, cos_vec);
        aie::store_v(it_y_p1, C.template to_vector<bf16>());
        aie::store_v(it_y_p2, D.template to_vector<bf16>());
        it_y_p1 += vector_size;
        it_y_p2 += vector_size;
        it_x_p1 += vector_size;
        it_x_p2 += vector_size;
        it_cos += vector_size;
        it_sin += vector_size;
    }
}

/// The decode's pseduo_rope_kv with the parts of its rope_w passed one by one:
/// cs = [cos | sin] (DH), k_shift (DK), bv (DV).
void rope_kv_row(bf16 *restrict k, bf16 *restrict v, bf16 *restrict kv, bf16 *cs, bf16 *k_shift, bf16 *bv) {
    bf16 *it_k = k;
    bf16 *it_v = v;
    bf16 *it_kv = kv;
    bf16 *cos_val = cs;
    bf16 *sin_val = cs + DH / 2;

    add_bias<DV>(kv + DK, bv);

    for (int h = 0; h < NUM_KV_HEADS; h++) {
        apply_rope(it_k, it_kv, cos_val, sin_val);
        it_k += DH;
        it_kv += DH;
    }

    add_bias<DK>(k, k_shift);

    for (int i = 0; i < DV / 32; i++) {
        aie::vector<bf16, 32> v_vec = aie::load_v<32>(it_kv);
        aie::store_v(it_v, v_vec);
        it_v += 32;
        it_kv += 32;
    }
}

/// The decode's pseduo_rope_q with cs and bq passed directly.
void rope_q_row(bf16 *restrict q, bf16 *restrict q_in, bf16 *cs, bf16 *bq) {
    bf16 *it_q = q;
    bf16 *it_q_in = q_in;
    const int DH_2 = DH / 2;
    bf16 *cos_val = cs;
    bf16 *sin_val = cs + DH_2;

    add_bias<DQ>(q_in, bq);

    for (int h = 0; h < NUM_KV_HEADS; h++) {
        for (int g = 0; g < Q_HEADS_PER_GROUP; g++) {
            apply_rope(it_q, it_q_in, cos_val, sin_val);
            it_q += DH;
            it_q_in += DH;
        }
        aie::vector<bf16, DH_2> zero = aie::zeros<bf16, DH_2>();
        for (int i = 0; i < ATTN_GROUPS_PADDING; i++) {
            aie::store_v(it_q, zero);
            it_q += DH_2;
            aie::store_v(it_q, zero);
            it_q += DH_2;
        }
    }
}

constexpr int b_prod_lock  = 0;
constexpr int b_cons_lock  = 1;
constexpr int r_prod_lock  = 2;
constexpr int r_cons_lock  = 3;
constexpr int kv_prod_lock = 4;
constexpr int kv_cons_lock = 5;
constexpr int q_prod_lock  = 6;
constexpr int q_cons_lock  = 7;

AIE_PERSIST_ZERO bool is_kv_ping = false;
AIE_PERSIST_ZERO bool is_q_ping = false;

extern "C" {

/// One dispatch: [bq | bv], then CL_ROWS rows [k | v | q | cos sin | k_shift] -> [k | v] and padded q per row.
void cl_rope(bf16* bias, bf16* r0, bf16* r1, bf16* kv0, bf16* kv1, bf16* q0, bf16* q1) {
    bf16* bq = bias;
    bf16* bv = bias + DQ;
    _lock_acquire(b_cons_lock);
    for (int t = 0; t < CL_ROWS; t++) {
        bf16* row = (t % 2 == 0) ? r0 : r1;
        bf16* kv_in = row;
        bf16* q_in = row + DK + DV;
        bf16* cs = q_in + DQ;
        bf16* k_shift = cs + DH;
        _lock_acquire(r_cons_lock);

        _lock_acquire(kv_prod_lock);
        is_kv_ping = !is_kv_ping;
        bf16* kv_out = is_kv_ping ? kv0 : kv1;
        rope_kv_row(kv_out, kv_out + DK, kv_in, cs, k_shift, bv);
        _lock_release(kv_cons_lock);

        _lock_acquire(q_prod_lock);
        is_q_ping = !is_q_ping;
        bf16* q_out = is_q_ping ? q0 : q1;
        rope_q_row(q_out, q_in, cs, bq);
        _lock_release(q_cons_lock);

        _lock_release(r_prod_lock);
    }
    _lock_release(b_prod_lock);
}

}
