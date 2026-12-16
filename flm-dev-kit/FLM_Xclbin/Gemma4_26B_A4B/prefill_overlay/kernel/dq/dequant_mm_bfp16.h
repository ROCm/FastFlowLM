// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#pragma once
#include "aie_kernel_utils.h"
#include "q4_core.h"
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
// A w slice buffer is two "n pairs" of 4608 B: region[pair][kt (32)][2 n blocks] of 72 B tiles.
// X chunk layout (DMA re-tiled): [k8 (16)][row (16)][k % 8], i.e. x + 128 k holds the A0 (rows 0-7)
// and A1 (rows 8-15) 8x8 tiles of k block k.
static constexpr int W_TILE_BYTES = 72;
static constexpr int W_REGION_BYTES = 32 * 2 * W_TILE_BYTES; // one n pair, all 32 k blocks of a 256 k slice

static constexpr int XC_BYTES = 16 * 2 * W_TILE_BYTES; // one x chunk (16 rows x 128 k) as bfp16 A tiles
static constexpr int XC2_BYTES = 2 * XC_BYTES;         // both chunks of a 256 k slice
static constexpr int DQ_ACT_XB = 0x100;                // RTP act bit: x arrives as bfp16 A tiles
static constexpr int DQ_ACT_YB = 0x200;                // RTP act bit: the GLU output leaves as bfp16 A tiles
static constexpr int DQ_RTP_XB_PAR = 8;                // K_div_k[8] (RTP word 12): XB buffer parity
static constexpr int XB_Y_SHIFT = (2 * XC2_BYTES - 8192) / 4;   // y_acc floats under the second XB buffer

// bf16 x chunk -> bfp16 A tiles, [k8][A0, A1], converted once and then used by all four 2x2 blocks
static inline __attribute__((always_inline)) void
convert_x_chunk(const bf16 *__restrict px, uint8 *__restrict xc) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)xc);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(16, 16)
    for (int k = 0; k < 16; k++) {
        auto a0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(px)));
        auto a1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(px + 64)));
        px += 128;
        xo << a0;
        xo << a1;
    }
}

// 2 m8 x 2 n8 blocks over all 32 k blocks of the 256 k slice (both x chunks converted), both operands
// bfp16: one accumulator load/store per 128 MMULs instead of per 64
template <bool FIRST>
static inline __attribute__((always_inline)) void
mm_aie_bfp16(float *__restrict y_group, const uint8 *__restrict xc, const uint8 *__restrict w_slice0, const uint8 *__restrict w_slice1) {
    for (int s = 0; s < 2; s++) {
        const uint8 *w_slice = s == 0 ? w_slice0 : w_slice1;
        for (int pair = 0; pair < 2; pair++) {
            float *y0 = y_group + (4 * s + 2 * pair) * 64;     // m8 row 0
            float *y1 = y0 + 8 * 64;                           // m8 row 1
            // FIRST: the first k slice of a call starts from zero instead of a zeroed y_acc (no 32 KB zeroing pass)
            aie::accum<accfloat, 64> c00, c01, c10, c11;
            if constexpr (FIRST) {
                c00 = aie::zeros<accfloat, 64>(); c01 = aie::zeros<accfloat, 64>();
                c10 = aie::zeros<accfloat, 64>(); c11 = aie::zeros<accfloat, 64>();
            } else {
                c00 = aie::accum<accfloat, 64>(aie::load_v<64>(y0)); c01 = aie::accum<accfloat, 64>(aie::load_v<64>(y0 + 64));
                c10 = aie::accum<accfloat, 64>(aie::load_v<64>(y1)); c11 = aie::accum<accfloat, 64>(aie::load_v<64>(y1 + 64));
            }
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)xc);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)(w_slice + pair * W_REGION_BYTES));
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(16, 16)
            for (int k = 0; k < 16; k++) {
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
            aie::store_v(y0, c00.template to_vector<float>());
            aie::store_v(y0 + 64, c01.template to_vector<float>());
            aie::store_v(y1, c10.template to_vector<float>());
            aie::store_v(y1 + 64, c11.template to_vector<float>());
        }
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

// GLU epilogue (rtp_activate == 3, 4): the two n slices of a core hold the up channels (slice 0, n8 tiles 0-3)
// and the matching gate channels (slice 1, n8 tiles 4-7) of the same 32 hidden channels, so one m8 row group of
// y_acc ([8 n8 tiles][64]) yields one 256-element output chunk on 4 tiles: silu(gate) * up (act 3) or
// gelu_tanh(gate) * up (act 4, GELU). Both are up * gate * sigmoid(z) with z = gate (silu) or
// z = sqrt(8 / pi) (gate + 0.044715 gate^3) (gelu_pytorch_tanh: 0.5 (1 + tanh(z / 2)) = sigmoid(z)).
// sigmoid(g) = (g < 0 ? e : 1) / (1 + e), e = 2^(-|g| log2(e)) <= 1, so no 1 + tanh(g / 2) cancellation for g < 0
// (the vector unit's tanh is also ~2 % off). 1 / (1 + e) by two Newton steps from 16/17 - 8/17 e (|error| <= 1/17
// on [1, 2]), each r += r (1 - r (1 + e)) with the correction in fp32 accumulators: only r's own bf16 rounding is
// left. The caller rounds to nearest even (see dequant_mm_e.cc).
// GELU: -|z| log2(e) = -|gate| (c1 + c2 gate^2), c1 = sqrt(8 / pi) log2(e), c2 = 0.044715 c1, with gate^2, c2 and
// the polynomial each split into bf16 hi + lo so the exponent is fp32-exact like silu's. Gemma4 gates reach
// |gate| ~ 50, so the exponent is clamped at -126 before exp2 (e underflows to 0 either way).
// XB (act bit 0x200): each output tile (8 rows x 8 channels) leaves as one bfp16 A tile (72 B, one 9 B block per
// row), the conversion convert_x_chunk makes of the same bf16 values: 288 B per chunk.
template <bool GELU, bool XB = false>
static inline __attribute__((always_inline)) void
glu_chunk_aie(const float *__restrict acc, bf16 *__restrict out) {
    constexpr int V = 64;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)out);
    using vbf = aie::vector<bf16, V>;
    using vacc = aie::accum<accfloat, V>;
    const vbf zero = aie::zeros<bf16, V>();
    const vbf one = aie::broadcast<bf16, V>(1.0f);
    // log2(e) = hi + lo, both bf16, for an fp32-exact exponent; -|g| log2(e) = g (-/+ log2(e)) (no bf16 negate
    // in the backend)
    const vbf log2e_hi_p = aie::broadcast<bf16, V>(1.4453125f), log2e_hi_n = aie::broadcast<bf16, V>(-1.4453125f);
    const vbf log2e_lo_p = aie::broadcast<bf16, V>(-0.00261746f), log2e_lo_n = aie::broadcast<bf16, V>(0.00261746f);
    const vbf r0_slope = aie::broadcast<bf16, V>(-8.0f / 17.0f);
    const vbf minus_one = aie::broadcast<bf16, V>(-1.0f);
    const vbf c2_hi = aie::broadcast<bf16, V>(0.10302734f), c2_lo = aie::broadcast<bf16, V>(-0.00008392334f);
    const aie::vector<float, V> x_min = aie::broadcast<float, V>(-126.0f);
    vacc r0_base, ones, c1;
    r0_base.from_vector(aie::broadcast<float, V>(16.0f / 17.0f));
    ones.from_vector(aie::broadcast<float, V>(1.0f));
    c1.from_vector(aie::broadcast<float, V>(2.3022082f));
    for (int t = 0; t < 4; t++) {
        vacc au, ag;
        au.from_vector(aie::load_v<V>(acc + t * V));
        ag.from_vector(aie::load_v<V>(acc + (t + 4) * V));
        const vbf up = au.template to_vector<bf16>();
        const vbf gate = ag.template to_vector<bf16>();
        const auto neg = aie::lt(gate, zero);
        aie::vector<float, V> xf;
        if constexpr (GELU) {
            // -|gate| (exact)
            const vbf nabs = aie::mul(gate, aie::select(minus_one, one, neg)).template to_vector<bf16>();
            const vacc g2 = aie::mul(gate, gate);
            const vbf g2_hi = g2.template to_vector<bf16>();
            const vbf g2_lo = aie::msc(g2, g2_hi, one).template to_vector<bf16>();
            const vacc t = aie::mac(aie::mac(aie::mac(c1, g2_hi, c2_hi), g2_hi, c2_lo), g2_lo, c2_hi);
            const vbf t_hi = t.template to_vector<bf16>();
            const vbf t_lo = aie::msc(t, t_hi, one).template to_vector<bf16>();
            xf = aie::max(aie::mac(aie::mul(nabs, t_hi), nabs, t_lo).template to_vector<float>(), x_min);
        } else {
            const vbf c_hi = aie::select(log2e_hi_n, log2e_hi_p, neg);
            const vbf c_lo = aie::select(log2e_lo_n, log2e_lo_p, neg);
            xf = aie::mac(aie::mul(gate, c_hi), gate, c_lo).template to_vector<float>();
        }
        const vbf e = aie::exp2<bf16>(xf);
        vbf r = aie::mac(r0_base, e, r0_slope).template to_vector<bf16>();
        for (int it = 0; it < 2; it++) {
            // d = 1 - r - e r, then r + r d
            const vbf d = aie::msc(aie::msc(ones, r, one), e, r).template to_vector<bf16>();
            vacc rr;
            rr.from_vector(r);
            r = aie::mac(rr, r, d).template to_vector<bf16>();
        }
        const vbf num = aie::select(one, e, neg);
        const vbf sig = aie::mul(num, r).template to_vector<bf16>();
        const vbf ug = aie::mul(up, gate).template to_vector<bf16>();
        const vbf o = aie::mul(ug, sig).template to_vector<bf16>();
        if constexpr (XB) xo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(o));
        else aie::store_v(out + t * V, o);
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

