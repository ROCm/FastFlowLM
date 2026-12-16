// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "aie_kernel_utils.h"
#include "q1_core.h"
#include "lut_based_ops.h"
#include "common.hpp"

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int qw_prod_lock = 2;
constexpr int qw_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;
constexpr int sync_lock = 6;

AIE_PING_FLAG is_y_ping = false;
AIE_PING_FLAG is_qw_ping = false;
AIE_PING_FLAG is_x_ping = false;


// y_acc layout: [m16 group][m8 row (2)][n8 tile (8)][64]; n slice s owns n8 tiles 4s..4s+3.
// A w slice buffer: two "n pairs" of bfp16 tiles region[pair][kt (32)][2 n blocks] (72 B each), then the two
// pairs' scale tables (q1_core.h), [pair][nb][g][hi, lo][64] bf16.
// x of one m16 group (host-packed bfp16): [k8 (32)][A0 (rows 0-7), A1 (rows 8-15)] tiles of 72 B, both 128 k chunks.
// t_buf: the raw 128 k sums of one n slice of one m16 group, [pair][nb][m8 row][g][64] fp32.
static constexpr int W_TILE_BYTES = 72;
static constexpr int W_REGION_BYTES = 32 * 2 * W_TILE_BYTES; // one n pair, all 32 k blocks of a 256 k slice
static constexpr int W_GROUP_BYTES = 16 * 2 * W_TILE_BYTES;  // one n pair, the 16 k blocks of one 128 k group
static constexpr int W_SCL_OFFSET = 2 * W_REGION_BYTES;
static constexpr int X_GROUP_BYTES = 16 * 2 * W_TILE_BYTES;  // one 128 k chunk of an m16 group

#ifndef Q1_SCALE_MACS
#define Q1_SCALE_MACS 5
#endif

// y += t * d for one 8 m x 8 n tile: t = a 128 k sum (fp32) split into three bf16 limbs, d = hi + lo exact (per n
// lane). 5 MACs: any fp16 d (the dropped l2 * lo is below fp32). 3 MACs: d must be a bf16 number (lo = 0), as every
// Bonsai-8B scale is; the result is the 5 MAC one minus its exact zero terms.
static inline __attribute__((always_inline)) aie::accum<accfloat, 64>
q1_scale_tile(aie::accum<accfloat, 64> y, aie::accum<accfloat, 64> t,
              aie::vector<bf16, 64> hi, aie::vector<bf16, 64> lo) {
    const aie::vector<bf16, 64> one = aie::broadcast<bf16, 64>((bf16)1.0f);
    aie::vector<bf16, 64> l0 = t.template to_vector<bf16>();
    t = aie::msc(t, l0, one);
    aie::vector<bf16, 64> l1 = t.template to_vector<bf16>();
    t = aie::msc(t, l1, one);
    aie::vector<bf16, 64> l2 = t.template to_vector<bf16>();
    y = aie::mac(y, l2, hi);
#if Q1_SCALE_MACS == 5
    y = aie::mac(y, l1, lo);
#endif
    y = aie::mac(y, l1, hi);
#if Q1_SCALE_MACS == 5
    y = aie::mac(y, l0, lo);
#endif
    y = aie::mac(y, l0, hi);
    return y;
}

// one n slice of an m16 group: 2 m8 x 2 n8 blocks per n pair, one 128 k group at a time (both operands bfp16,
// the weights exact +-1); the raw sums go to t_buf
static inline __attribute__((always_inline)) void
mm_slice_raw(float *__restrict t_buf, const uint8 *__restrict x, const uint8 *__restrict w_slice) {
    for (int pair = 0; pair < 2; pair++) {
        for (int g = 0; g < 2; g++) {
            aie::accum<accfloat, 64> c00, c01, c10, c11;
            c00 = aie::zeros<accfloat, 64>(); c01 = aie::zeros<accfloat, 64>();
            c10 = aie::zeros<accfloat, 64>(); c11 = aie::zeros<accfloat, 64>();
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)(x + g * X_GROUP_BYTES));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)(w_slice + pair * W_REGION_BYTES + g * W_GROUP_BYTES));
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(8, 8)
            for (int k = 0; k < 8; k++) {
#pragma clang loop unroll(full)
                for (int u = 0; u < 2; u++) {
                    auto a0 = xs.pop();
                    auto a1 = xs.pop();
                    auto b0 = ws.pop();
                    auto b1 = ws.pop();
                    c00 = mac_8x8_8x8T(a0, b0, c00);
                    c01 = mac_8x8_8x8T(a0, b1, c01);
                    c10 = mac_8x8_8x8T(a1, b0, c10);
                    c11 = mac_8x8_8x8T(a1, b1, c11);
                }
            }
            float *tp = t_buf + (pair * 8 + g) * 64;   // [pair][nb][mr][g]
            aie::store_v(tp,           c00.template to_vector<float>());
            aie::store_v(tp + 4 * 64,  c01.template to_vector<float>());
            aie::store_v(tp + 2 * 64,  c10.template to_vector<float>());
            aie::store_v(tp + 6 * 64,  c11.template to_vector<float>());
        }
    }
}

// y_acc (one n slice of an m16 group) += sum over g of t_buf * d; FIRST: the first k slice of a call starts from 0.
// Both m8 rows of an n8 tile share the scale vectors, so one iteration does both. y is read through y_in and written
// through y_out (the same memory): with one pointer Peano orders every y load after the previous y store.
template <bool FIRST>
static inline __attribute__((always_inline)) void
scale_slice(const float *__restrict y_in, float *__restrict y_out, const float *__restrict t_buf,
            const bf16 *__restrict scl) {
    for (int q = 0; q < 4; q++) {                     // q = pair * 2 + nb
        aie::accum<accfloat, 64> ya, yb, t;
        if constexpr (FIRST) {
            ya = aie::zeros<accfloat, 64>();
            yb = aie::zeros<accfloat, 64>();
        } else {
            ya.from_vector(aie::load_v<64>(y_in));
            yb.from_vector(aie::load_v<64>(y_in + 8 * 64));
        }
        y_in += 64;
        aie::vector<bf16, 64> hi0 = aie::load_v<64>(scl), lo0 = aie::load_v<64>(scl + 64);
        t.from_vector(aie::load_v<64>(t_buf));
        ya = q1_scale_tile(ya, t, hi0, lo0);
        t.from_vector(aie::load_v<64>(t_buf + 2 * 64));
        yb = q1_scale_tile(yb, t, hi0, lo0);
        aie::vector<bf16, 64> hi1 = aie::load_v<64>(scl + 128), lo1 = aie::load_v<64>(scl + 192);
        scl += 4 * 64;
        t.from_vector(aie::load_v<64>(t_buf + 64));
        ya = q1_scale_tile(ya, t, hi1, lo1);
        t.from_vector(aie::load_v<64>(t_buf + 3 * 64));
        yb = q1_scale_tile(yb, t, hi1, lo1);
        t_buf += 4 * 64;
        aie::store_v(y_out, ya.template to_vector<float>());
        aie::store_v(y_out + 8 * 64, yb.template to_vector<float>());
        y_out += 64;
    }
}

template <bool FIRST>
static inline __attribute__((always_inline)) void
mm_aie_bfp16(float *__restrict y_group, float *__restrict t_buf, const uint8 *__restrict x,
             const uint8 *__restrict w_slice0, const uint8 *__restrict w_slice1) {
    for (int s = 0; s < 2; s++) {
        const uint8 *w_slice = s == 0 ? w_slice0 : w_slice1;
        mm_slice_raw(t_buf, x, w_slice);
#ifndef DIAG_NO_SCALE
        scale_slice<FIRST>(y_group + 4 * s * 64, y_group + 4 * s * 64, t_buf, (const bf16 *)(w_slice + W_SCL_OFFSET));
#endif
    }
}

void silu_aie(bf16 *__restrict x, bf16 *__restrict o, int D){

    bf16 *x_it = x;

    constexpr int vector_size = 64;

    aie::vector<bf16, vector_size> x_vec;
    aie::vector<bf16, vector_size> o_vec;

    const int F = D / vector_size;

    for (int i = 0; i < F; i++){
        x_vec = aie::load_v<vector_size>(x_it);
        o_vec = getSiluBf16_nonLUT<vector_size>(x_vec);
        aie::store_v(o, o_vec);
        x_it += vector_size;
        o += vector_size;
    }
}

void gelu_aie(bf16 *__restrict x, bf16 *__restrict o, int D){

    bf16 *x_it = x;

    constexpr int vector_size = 64;

    aie::vector<bf16, vector_size> x_vec;
    aie::vector<bf16, vector_size> o_vec;

    const int F = D / vector_size;

    for (int i = 0; i < F; i++){
        x_vec = aie::load_v<vector_size>(x_it);
        o_vec = getGeluBf16_nonLUT<vector_size>(x_vec);
        aie::store_v(o, o_vec);
        x_it += vector_size;
        o += vector_size;
    }
}

// GLU epilogue (rtp_activate == 3): the two n slices of a core hold the up channels (slice 0, n8 tiles 0-3) and
// the matching gate channels (slice 1, n8 tiles 4-7) of the same 32 hidden channels, so one m8 row group of
// y_acc ([8 n8 tiles][64]) yields one 256-element output chunk: silu(gate) * up on 4 tiles.
// silu(g) = g * (1 + tanh(g / 2)) / 2 on the vector unit's tanh (an exp2 + reciprocal variant is no more accurate
// at the output's bf16 resolution and the reciprocal is a per-element scalar op: ~25 us per 512-row pass).
// The caller rounds to nearest even (see dequant_mm_e.cc).
static inline __attribute__((always_inline)) void
glu_chunk_aie(const float *__restrict acc, bf16 *__restrict out) {
    constexpr int V = 64;
    for (int t = 0; t < 4; t++) {
        aie::accum<accfloat, V> au, ag;
        au.from_vector(aie::load_v<V>(acc + t * V));
        ag.from_vector(aie::load_v<V>(acc + (t + 4) * V));
        aie::vector<bf16, V> up = au.template to_vector<bf16>();
        aie::vector<bf16, V> gate = ag.template to_vector<bf16>();
        aie::vector<bf16, V> sg = getSiluBf16_nonLUT<V>(gate);
        aie::accum<accfloat, V> prod = aie::mul(up, sg);
        aie::store_v(out + t * V, prod.template to_vector<bf16>());
    }
}

template <typename T_in, typename T_out>
void passThrough_aie(const T_in *restrict in, T_out *restrict out) {
    const int vec_factor = 64;
    for (int c = 0; c < y_slice; c += vec_factor) {
        aie::accum<accfloat, vec_factor> c_acc_in;
        c_acc_in.from_vector(aie::load_v<vec_factor>(in + c));
        aie::store_v(out + c, c_acc_in.template to_vector<T_out>());
    }
}

