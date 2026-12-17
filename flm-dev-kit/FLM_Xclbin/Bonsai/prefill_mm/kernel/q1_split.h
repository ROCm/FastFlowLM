// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "aie_kernel_utils.h"
#include "q1_core.h"
#include "common.hpp"

// Q1_SPLIT build: +-d = A + B, A = d with its last bf16 mantissa bit cleared (7-bit bfp16), B = that bit alone
// (+-2^(e-7) or 0). Needs every scale to be a bf16 number. Both tiles are exact, so the per-128 scale pass is gone.
// One w piece = one n slice, one n pair, one 128 k group: [k8 (16)][A nb0, A nb1, B nb0, B nb1] tiles of 72 B.
// Q1_W7 (prefill only): one tile per k block, lane value +-r(d), r = d rounded to 7 significant bits (to nearest,
// ties to even); a piece is [k8 (16)][R nb0, R nb1] (2304 B). Same host interface.
// Split: a core pair keeps 8 pieces: pair p's pieces i = 2 s + g at w3_p + 4608 i (i < 3) and w1_p (i = 3).
// W7: pair p's slice s pieces g = 0, 1 back to back at (s ? w1_p : w3_p), so one stream covers the whole 256 k slice.
static constexpr int W_PIECE_BYTES = 16 * 4 * W_TILE_BYTES;
static constexpr int W7_PIECE_BYTES = 16 * 2 * W_TILE_BYTES;
#ifndef Q1_SPLIT_UNROLL
#define Q1_SPLIT_UNROLL 4   // k blocks per loop step of the mmul (4: the loop software-pipelines; 16 overflows the stack)
#endif

// v = 16 values, each twice (lanes 2 i, 2 i + 1 = s[i]) -> lane 8 n + k = s[n] (n0) and s[8 + n] (n1): the n lanes of
// the two 8 n x 8 k mmul B tiles of a 16-row pair
static inline __attribute__((always_inline)) void
q1_spread16(aie::vector<int16, 32> v, aie::vector<int16, 64> &n0, aie::vector<int16, 64> &n1) {
    auto z = aie::interleave_zip(v, v, 1);
    auto z0 = aie::interleave_zip(z.first, z.first, 1);
    auto z1 = aie::interleave_zip(z.second, z.second, 1);
    n0 = aie::concat(z0.first, z0.second);
    n1 = aie::concat(z1.first, z1.second);
}

// the 32 fp16 scales of one 128 k group -> A and B bf16 lane vectors of this core's 16 rows (row 0 or 16)
static inline __attribute__((always_inline)) void
q1_split_parts(const int16 *sc_g, int row, aie::vector<bf16, 64> &a0, aie::vector<bf16, 64> &b0,
               aie::vector<bf16, 64> &a1, aie::vector<bf16, 64> &b1) {
    aie::vector<bf16, 32> hi, lo;
    q1_scale_parts<32>(aie::load_v<32>(sc_g), hi, lo);
    aie::vector<int16, 32> h = hi.template cast_to<int16>();
#if Q1_W7
    h = aie::bit_and((int16)~1, aie::add(h, aie::downshift(aie::bit_and((int16)2, h), 1)));
#endif
    aie::vector<int16, 32> odd = aie::neg(aie::bit_and((int16)1, h));
    aie::vector<int16, 32> a = aie::bit_and((int16)~1, h);
    aie::vector<int16, 32> b = aie::bit_and(aie::sub(aie::bit_and((int16)0xFF80, h), (int16)(7 << 7)), odd);
    auto za = aie::interleave_zip(a, a, 1);
    auto zb = aie::interleave_zip(b, b, 1);
    aie::vector<int16, 64> x0, x1, y0, y1;
    q1_spread16(row ? za.second : za.first, x0, x1);
    q1_spread16(row ? zb.second : zb.first, y0, y1);
    a0 = x0.template cast_to<bf16>(); a1 = x1.template cast_to<bf16>();
    b0 = y0.template cast_to<bf16>(); b1 = y1.template cast_to<bf16>();
}

/// @brief One core's half of a 1-bit block -> the A / B bfp16 tiles of its n pair, both 128 k groups.
/// @param piece0, piece1  the w pieces of groups 0 and 1
/// @param qw              the block; @param row first row this core owns (0 or 16)
static inline void _Q1_split(bfp16ebs8 *__restrict piece0, bfp16ebs8 *__restrict piece1, const uint8 *__restrict qw,
                             int row) {
    const int16 *sc = (const int16 *)qw;
    const aie::vector<bf16, 32> one  = aie::broadcast<bf16, 32>((bf16)1.0f);
    const aie::vector<bf16, 32> mone = aie::broadcast<bf16, 32>((bf16)-1.0f);
    const uint32 *bits = (const uint32 *)(qw + Q1_SCALE_BYTES) + row / 8;
    for (int g = 0; g < 2; g++) {
        aie::vector<bf16, 64> a0, b0, a1, b1;
        q1_split_parts(sc + 32 * g, row, a0, b0, a1, b1);
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> w_out(g == 0 ? piece0 : piece1);
        const uint32 *pb = bits + 4 * g;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(16, 16)
        for (int t = 0; t < 16; t++) {
            const uint32 w0 = pb[0], w1 = pb[1], v0 = pb[8], v1 = pb[9];
            pb += 16;
            auto z0 = aie::interleave_zip(aie::select(mone, one, aie::mask<32>::from_uint32(w0)),
                                          aie::select(mone, one, aie::mask<32>::from_uint32(v0)), 4);
            auto z1 = aie::interleave_zip(aie::select(mone, one, aie::mask<32>::from_uint32(w1)),
                                          aie::select(mone, one, aie::mask<32>::from_uint32(v1)), 4);
            aie::vector<bf16, 64> s0 = aie::concat(z0.first, z0.second);
            aie::vector<bf16, 64> s1 = aie::concat(z1.first, z1.second);
            w_out << ::to_v64bfp16ebs8(aie::mul(s0, a0));
            w_out << ::to_v64bfp16ebs8(aie::mul(s1, a1));
#if !Q1_W7
            w_out << ::to_v64bfp16ebs8(aie::mul(s0, b0));
            w_out << ::to_v64bfp16ebs8(aie::mul(s1, b1));
#endif
        }
    }
}

// one 128 k x chunk of an m16 group against both n slices: 4 blocks (s, p) of 2 m8 x 2 n8, each over 16 k blocks of
// A and B tiles, added straight into y_acc (zeroed at the start of the call by q1_zero_y).
// The odd core takes the pairs in the order p1, p0 (SWAP), so the two cores never read the same piece at once.
template <bool SWAP, int KB = 16>
static inline __attribute__((always_inline)) void
mm_chunk_split(float *y_base, const uint8 *__restrict x, const uint8 *w00, const uint8 *w01, const uint8 *w10, const uint8 *w11) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        const int q = SWAP ? r ^ 1 : r;               // q = 2 s + p; n8 tiles 4 s + 2 p + nb = 2 q + nb
        const uint8 *wp = q == 0 ? w00 : q == 1 ? w01 : q == 2 ? w10 : w11;
        const float *__restrict y_in = y_base + 2 * 64 * q;
        float *__restrict y_out = y_base + 2 * 64 * q;
        aie::accum<accfloat, 64> c00, c01, c10, c11;
        c00.from_vector(aie::load_v<64>(y_in));
        c01.from_vector(aie::load_v<64>(y_in + 64));
        c10.from_vector(aie::load_v<64>(y_in + 8 * 64));
        c11.from_vector(aie::load_v<64>(y_in + 9 * 64));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wp);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(KB / Q1_SPLIT_UNROLL, KB / Q1_SPLIT_UNROLL)
        for (int k = 0; k < KB / Q1_SPLIT_UNROLL; k++) {
#pragma clang loop unroll(full)
            for (int u = 0; u < Q1_SPLIT_UNROLL; u++) {
                auto a0 = xs.pop();
                auto a1 = xs.pop();
                auto p0 = ws.pop();
                auto p1 = ws.pop();
#if Q1_W7
                c00 = mac_8x8_8x8T(a0, p0, c00);
                c01 = mac_8x8_8x8T(a0, p1, c01);
                c10 = mac_8x8_8x8T(a1, p0, c10);
                c11 = mac_8x8_8x8T(a1, p1, c11);
#else
                auto r0 = ws.pop();
                auto r1 = ws.pop();
                c00 = mac_8x8_8x8T(a0, p0, c00);
                c01 = mac_8x8_8x8T(a0, p1, c01);
                c10 = mac_8x8_8x8T(a1, p0, c10);
                c11 = mac_8x8_8x8T(a1, p1, c11);
                c00 = mac_8x8_8x8T(a0, r0, c00);
                c01 = mac_8x8_8x8T(a0, r1, c01);
                c10 = mac_8x8_8x8T(a1, r0, c10);
                c11 = mac_8x8_8x8T(a1, r1, c11);
#endif
            }
        }
        aie::store_v(y_out,          c00.template to_vector<float>());
        aie::store_v(y_out + 64,     c01.template to_vector<float>());
        aie::store_v(y_out + 8 * 64, c10.template to_vector<float>());
        aie::store_v(y_out + 9 * 64, c11.template to_vector<float>());
    }
}

// the pieces of chunk g: (s 0, p 0/1) = w3 + 4608 g, (s 1, p 0/1) = g ? w1 : w3 + 9216
template <bool SWAP>
static inline __attribute__((always_inline)) void
mm_split(float *__restrict y_group, const uint8 *__restrict x, int g, const uint8 *w_e3, const uint8 *w_e1,
         const uint8 *w_o3, const uint8 *w_o1) {
    const uint8 *s0p0 = w_e3 + g * W_PIECE_BYTES, *s0p1 = w_o3 + g * W_PIECE_BYTES;
    const uint8 *s1p0 = g ? w_e1 : w_e3 + 2 * W_PIECE_BYTES, *s1p1 = g ? w_o1 : w_o3 + 2 * W_PIECE_BYTES;
    mm_chunk_split<SWAP>(y_group, x, s0p0, s0p1, s1p0, s1p1);
}

// W7: one m16 group, both 128 k chunks (the x buffer holds chunk 0 then chunk 1, the pieces g = 0, 1 are back to
// back): the accumulators are loaded and stored once per 256 k instead of once per 128 k. Same sums in the same order.
#ifndef Q1_W7_UNROLL
#define Q1_W7_UNROLL 4
#endif
template <bool SWAP>
static inline __attribute__((always_inline)) void
mm_w7(float *y_base, const uint8 *__restrict x, const uint8 *w_e3, const uint8 *w_e1,
      const uint8 *w_o3, const uint8 *w_o1) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        const int q = SWAP ? r ^ 1 : r;
        const uint8 *wp = q == 0 ? w_e3 : q == 1 ? w_o3 : q == 2 ? w_e1 : w_o1;
        const float *__restrict y_in = y_base + 2 * 64 * q;
        float *__restrict y_out = y_base + 2 * 64 * q;
        aie::accum<accfloat, 64> c00, c01, c10, c11;
        c00.from_vector(aie::load_v<64>(y_in));
        c01.from_vector(aie::load_v<64>(y_in + 64));
        c10.from_vector(aie::load_v<64>(y_in + 8 * 64));
        c11.from_vector(aie::load_v<64>(y_in + 9 * 64));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wp);
        auto a0 = xs.pop();
        auto a1 = xs.pop();
        auto p0 = ws.pop();
        auto p1 = ws.pop();
        AIE_LOOP_RANGE(32 / Q1_W7_UNROLL, 32 / Q1_W7_UNROLL)
        for (int k = 0; k < 32 / Q1_W7_UNROLL; k++) {
#pragma clang loop unroll(full)
            for (int u = 0; u < Q1_W7_UNROLL; u++) {
                auto na0 = xs.pop();
                auto na1 = xs.pop();
                auto np0 = ws.pop();
                auto np1 = ws.pop();
                c00 = mac_8x8_8x8T(a0, p0, c00);
                c01 = mac_8x8_8x8T(a0, p1, c01);
                c10 = mac_8x8_8x8T(a1, p0, c10);
                c11 = mac_8x8_8x8T(a1, p1, c11);
                a0 = na0;
                a1 = na1;
                p0 = np0;
                p1 = np1;
            }
        }
        aie::store_v(y_out,          c00.template to_vector<float>());
        aie::store_v(y_out + 64,     c01.template to_vector<float>());
        aie::store_v(y_out + 8 * 64, c10.template to_vector<float>());
        aie::store_v(y_out + 9 * 64, c11.template to_vector<float>());
    }
}

static inline void q1_zero_y(float *__restrict y) {
    const aie::vector<float, 64> z = aie::zeros<float, 64>();
    AIE_LOOP_RANGE(NPU_M_TILE * NPU_N_TILE / 64, NPU_M_TILE * NPU_N_TILE / 64)
    for (int i = 0; i < NPU_M_TILE * NPU_N_TILE / 64; i++) {
        aie::store_v(y, z);
        y += 64;
    }
}
