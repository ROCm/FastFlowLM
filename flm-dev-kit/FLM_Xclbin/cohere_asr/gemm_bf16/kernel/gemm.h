// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// bf16-in GEMM core: 64 rows x 128 columns of one round, k in chunks of 128 (see iron/gemm_bf16_aie.py).
// The MAC loop is ../../bfp16_gemm's; x arrives as bf16 and is converted to bfp16 here, once per strip.
// Include with GEMM_EVEN 1 (the pair's lower core, holds the lo weight halves) or 0 (upper core, hi halves).
#pragma once
#include "aie_kernel_utils.h"
#include "lut_based_ops.h"

using MMUL = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;

// core locks, as in iron/gemm_tile.py
constexpr int W_PROD0 = 0, W_CONS0 = 1, W_PROD1 = 2, W_CONS1 = 3;
constexpr int X_PROD = 4, X_CONS = 5, Y_PROD = 6, Y_CONS = 7;

constexpr unsigned KT = 16;          // 8-k tiles per 128 k chunk
constexpr unsigned UNR = 2, II = 8;
constexpr int W_TILES_BYTES = 9216;  // 64 columns x 128 k; the 64 bf16 biases of those columns follow
constexpr int STRIP_FLOATS = 2048;   // 16 rows x 128 columns

// parity of the next weight buffer; a call may take an odd number of chunks, so it carries over
AIE_PING_FLAG w_pong = false;
AIE_PING_FLAG x_pong = false;   // the x strip buffer the next strip lands in (strips < 4: a call may take an odd number)

// One 2x2 block of 8x8 tiles over the KT k tiles of a chunk; acc = 4 x 64 floats, contiguous.
// x: [KT][rows 0-7 | rows 8-15] tiles; w: [jp 4][KT][2 column tiles], w_tile0 selects jp.
// EXACT: a second pass over the rest of x (px_lo, same layout) into the same accumulators.
template <bool FIRST, bool EXACT>
static inline __attribute__((always_inline)) void pass2x2(float *__restrict acc, const bfp16ebs8 *__restrict px,
                                                          const bfp16ebs8 *__restrict px_lo, const bfp16ebs8 *__restrict pw,
                                                          unsigned w_tile0) {
    MMUL Y00, Y01, Y10, Y11;
    if constexpr (FIRST) {
        Y00 = MMUL(aie::zeros<accfloat, 64>()); Y01 = MMUL(aie::zeros<accfloat, 64>());
        Y10 = MMUL(aie::zeros<accfloat, 64>()); Y11 = MMUL(aie::zeros<accfloat, 64>());
    } else {
        Y00 = MMUL(aie::load_v<64>(acc));
        Y01 = MMUL(aie::load_v<64>(acc + 64));
        Y10 = MMUL(aie::load_v<64>(acc + 128));
        Y11 = MMUL(aie::load_v<64>(acc + 192));
    }
    {
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(px);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws(pw);
        ws.seek(w_tile0);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(KT / UNR, KT / UNR)
        AIE_TRY_INITIATION_INTERVAL(II)
        for (unsigned i = 0; i < KT / UNR; ++i) {
#pragma unroll
            for (unsigned u = 0; u < UNR; ++u) {
                auto X0 = xs.pop(); auto X1 = xs.pop();
                auto W0 = ws.pop(); auto W1 = ws.pop();
                Y00.mac(X0, aie::op_transpose(W0));
                Y01.mac(X0, aie::op_transpose(W1));
                Y10.mac(X1, aie::op_transpose(W0));
                Y11.mac(X1, aie::op_transpose(W1));
            }
        }
    }
    if constexpr (EXACT) {
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(px_lo);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws(pw);
        ws.seek(w_tile0);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(KT / UNR, KT / UNR)
        AIE_TRY_INITIATION_INTERVAL(II)
        for (unsigned i = 0; i < KT / UNR; ++i) {
#pragma unroll
            for (unsigned u = 0; u < UNR; ++u) {
                auto X0 = xs.pop(); auto X1 = xs.pop();
                auto W0 = ws.pop(); auto W1 = ws.pop();
                Y00.mac(X0, aie::op_transpose(W0));
                Y01.mac(X0, aie::op_transpose(W1));
                Y10.mac(X1, aie::op_transpose(W0));
                Y11.mac(X1, aie::op_transpose(W1));
            }
        }
    }
    aie::store_v(acc, Y00.template to_vector<float>());
    aie::store_v(acc + 64, Y01.template to_vector<float>());
    aie::store_v(acc + 128, Y10.template to_vector<float>());
    aie::store_v(acc + 192, Y11.template to_vector<float>());
}

// one 16-row strip against the 128 columns of the chunk: 8 blocks of 16 x 16 (4 lo, 4 hi), 256 floats each
template <bool FIRST, bool EXACT>
static inline void strip_pass(float *__restrict acc, const uint8 *__restrict x, const uint8 *__restrict x_lo, const uint8 *__restrict w_lo,
                              const uint8 *__restrict w_hi) {
    for (unsigned jp = 0; jp < 4; jp++)
        pass2x2<FIRST, EXACT>(acc + jp * 256, (const bfp16ebs8 *)x, (const bfp16ebs8 *)x_lo, (const bfp16ebs8 *)w_lo, jp * 2 * KT);
    for (unsigned jp = 0; jp < 4; jp++)
        pass2x2<FIRST, EXACT>(acc + (4 + jp) * 256, (const bfp16ebs8 *)x, (const bfp16ebs8 *)x_lo, (const bfp16ebs8 *)w_hi, jp * 2 * KT);
}

// x strip as the core's S2MM descriptor leaves it, bf16 [16 k tiles][16 rows][8 k] (so 64 values at 128 kt + 64 h are the
// row-major 8 x 8 tile of rows 8 h .. 8 h + 7), -> xc: bfp16 [16 k tiles][2 row halves][8 rows][9 B], the layout of
// ../../bfp16_gemm's x (each row's 8 k share an exponent). Rounding: the mode gemm_body sets (conv_even), which is what
// bfp16_gemm's host encoder (pack_bfp16.hpp encode_block) reproduces.
static inline void convert_strip(const bfloat16 *__restrict x, uint8 *__restrict xc) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)xc);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(KT, KT)
    for (unsigned k = 0; k < KT; k++) {
        const auto a0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(x)));
        const auto a1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(x + 64)));
        x += 128;
        xo << a0;
        xo << a1;
    }
}

// exact_a: as convert_strip, and the rest x - bfp16(x) (exact in fp32: x minus its block value times the identity) rounded
// to bfp16 again, written over the strip's own bf16 buffer: tile k's 144 B land at 144 k, behind the 256 B read at 256 k.
static inline void convert_strip_exact(bfloat16 *x, uint8 *__restrict xc) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)xc);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> lo((bfp16ebs8 *)x);
    // the identity as bfp16 (as aie::accum::from_vector does it): exponents 127, mantissa 64 on the diagonal, value 1.0
    v64bfp16ebs8 eye;
    eye = ::insert(eye, 0, 0x01010101 * 127);
    eye = ::insert(eye, 1, 0x01010101 * 127);
    eye = ::insert(eye, ::sel(::broadcast_zero_to_v64int8(), ::broadcast_to_v64int8(0x40), 0x8040201008040201ll));
    const bfloat16 *px = x;
    for (unsigned k = 0; k < KT; k++) {
        const v64accfloat x0 = aie::accum<accfloat, 64>(aie::load_v<64>(px));
        const v64accfloat x1 = aie::accum<accfloat, 64>(aie::load_v<64>(px + 64));
        px += 128;
        const v64bfp16ebs8 h0 = ::to_v64bfp16ebs8(x0), h1 = ::to_v64bfp16ebs8(x1);
        const v64bfp16ebs8 l0 = ::to_v64bfp16ebs8(::msc_8x8_8x8T(h0, eye, x0));
        const v64bfp16ebs8 l1 = ::to_v64bfp16ebs8(::msc_8x8_8x8T(h1, eye, x1));
        xo << aie::block_vector<bfp16ebs8, 64>(h0);
        xo << aie::block_vector<bfp16ebs8, 64>(h1);
        lo << aie::block_vector<bfp16ebs8, 64>(l0);
        lo << aie::block_vector<bfp16ebs8, 64>(l1);
    }
}

static inline __attribute__((always_inline)) aie::vector<bfloat16, 64> to_bf16(const aie::vector<float, 64> &v) {
    aie::accum<accfloat, 64> a;
    a.from_vector(v);
    return a.to_vector<bfloat16>();
}

// fp32 strip -> bf16, + bias, optional GELU, written in place as eight row-major 16 x 16 blocks at 512 B steps
// (block p of the strip's floats starts at 1024 p, so every block overwrites only blocks already done)
static inline void strip_epilogue(float *acc, const bfloat16 *bias_lo, const bfloat16 *bias_hi, int act) {
    bfloat16 *out = (bfloat16 *)acc;
    for (int p = 0; p < 8; p++) {
        const aie::vector<bfloat16, 16> b16 = aie::load_v<16>((p < 4 ? bias_lo : bias_hi) + 16 * (p & 3));
        const aie::vector<bfloat16, 8> b0 = b16.extract<8>(0), b1 = b16.extract<8>(1);
        // tile element (m, n) sits at 8 m + n, so the 8 column biases repeat 8 times
        const aie::vector<float, 64> bias0 = aie::accum<accfloat, 64>(aie::concat(b0, b0, b0, b0, b0, b0, b0, b0)).to_vector<float>();
        const aie::vector<float, 64> bias1 = aie::accum<accfloat, 64>(aie::concat(b1, b1, b1, b1, b1, b1, b1, b1)).to_vector<float>();
        const float *src = acc + 256 * p;
        aie::vector<bfloat16, 64> v00 = to_bf16(aie::add(aie::load_v<64>(src), bias0));
        aie::vector<bfloat16, 64> v01 = to_bf16(aie::add(aie::load_v<64>(src + 64), bias1));
        aie::vector<bfloat16, 64> v10 = to_bf16(aie::add(aie::load_v<64>(src + 128), bias0));
        aie::vector<bfloat16, 64> v11 = to_bf16(aie::add(aie::load_v<64>(src + 192), bias1));
        if (act == 1) {
            v00 = getGeluBf16_nonLUT<64>(v00); v01 = getGeluBf16_nonLUT<64>(v01);
            v10 = getGeluBf16_nonLUT<64>(v10); v11 = getGeluBf16_nonLUT<64>(v11);
        }
        // rows 0-7: [y00 row | y01 row], rows 8-15: [y10 row | y11 row]
        const auto [z0, z1] = aie::interleave_zip(v00, v01, 8);
        const auto [z2, z3] = aie::interleave_zip(v10, v11, 8);
        bfloat16 *o = out + 256 * p;
        aie::store_v(o, z0);
        aie::store_v(o + 64, z1);
        aie::store_v(o + 128, z2);
        aie::store_v(o + 192, z3);
    }
}

// weight buffer b of both halves: the lo half lives in the even core, the hi half in the odd core
static inline __attribute__((always_inline)) void w_acquire(bool b) {
#if GEMM_EVEN
    if (b) { _lock_acquire(W_CONS1); _up_lock_acquire(W_CONS1); } else { _lock_acquire(W_CONS0); _up_lock_acquire(W_CONS0); }
#else
    if (b) { _down_lock_acquire(W_CONS1); _lock_acquire(W_CONS1); } else { _down_lock_acquire(W_CONS0); _lock_acquire(W_CONS0); }
#endif
}

static inline __attribute__((always_inline)) void w_release(bool b) {
#if GEMM_EVEN
    if (b) { _lock_release(W_PROD1); _up_lock_release(W_PROD1); } else { _lock_release(W_PROD0); _up_lock_release(W_PROD0); }
#else
    if (b) { _down_lock_release(W_PROD1); _lock_release(W_PROD1); } else { _down_lock_release(W_PROD0); _lock_release(W_PROD0); }
#endif
}

// RTP: [0] k chunks of 128 (KC), [1] rounds of 256 rows in this call (all N blocks), [2] activation (0 none, 1 GELU),
// [3] bit 0: exact_a (also multiply the rest of x), bits 1-2: 4 - strips (0: all 4 strips of 16 rows per core and
// round; s < 4: only the first s, the host sends x for those only and the other rows of y are not computed), bit 3: drain (the
// core takes its x strips and the weight buffers, computes nothing and sends no y: a design whose y the host programs), [4] idle rounds: the last rounds of the call, in which this core's column
// is padding (past the call's valid columns). In them the core only takes its x strips; no weights come, no y goes.
// x0 / x1: bf16 strips (4096 B); xc: the strip in bfp16 (2304 B).
static inline void gemm_body(float *acc, bfloat16 *x0, bfloat16 *x1, uint8 *w_lo0, uint8 *w_lo1, uint8 *w_hi0, uint8 *w_hi1, uint8 *xc,
                             int *rtp) {
    const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    bool b = w_pong;
    bool xb = x_pong;
    // The RTPs are written by the host sequence before it starts any transfer. A core with weights waits for its first chunk,
    // which arrives only after them; an idle core (every round idle) waits for its first x strip instead.
    _lock_acquire(X_CONS);
    const int kc_n = ((volatile int *)rtp)[0];
    const int rounds = ((volatile int *)rtp)[1];
    const int act = ((volatile int *)rtp)[2];
    const int flags = ((volatile int *)rtp)[3];
    const int exact = flags & 1;
    const int strips = 4 - ((flags >> 1) & 3);   // of the 4 strips of 16 rows, the first `strips` are computed
    const int busy = rounds - ((volatile int *)rtp)[4];
    bool have_x = true;   // X_CONS of the first strip is already taken
    for (int t = 0; t < rounds; t++) {
        if (t >= busy) {   // padding column: drain this round's x
            for (int kc = 0; kc < kc_n; kc++)
                for (int s = 0; s < strips; s++) {
                    if (!have_x) _lock_acquire(X_CONS);
                    have_x = false;
                    xb = !xb;
                    _lock_release(X_PROD);
                }
            continue;
        }
        if (flags & 8) {   // drain: this core's x strips and weight buffers pass, nothing is computed, no y leaves
            for (int kc = 0; kc < kc_n; kc++) {
                w_acquire(b);
                for (int s = 0; s < strips; s++) {
                    if (!have_x) _lock_acquire(X_CONS);
                    have_x = false;
                    xb = !xb;
                    _lock_release(X_PROD);
                }
                w_release(b);
                b = !b;
            }
            continue;
        }
        for (int kc = 0; kc < kc_n; kc++) {
            w_acquire(b);
            const uint8 *w_lo = b ? w_lo1 : w_lo0;
            const uint8 *w_hi = b ? w_hi1 : w_hi0;
            for (int s = 0; s < 4; s++) {
                float *a = acc + STRIP_FLOATS * s;
                if (s >= strips) {   // no x comes for this strip: its rows of y leave as they are
                    if (kc == 0) _lock_acquire(Y_PROD);
                    if (kc == kc_n - 1) _lock_release(Y_CONS);
                    continue;
                }
                if (!have_x) _lock_acquire(X_CONS);
                have_x = false;
                bfloat16 *x = xb ? x1 : x0;
                xb = !xb;
                if (kc == 0) _lock_acquire(Y_PROD);
                if (exact) {
                    convert_strip_exact(x, xc);
                    if (kc == 0) strip_pass<true, true>(a, xc, (const uint8 *)x, w_lo, w_hi);
                    else strip_pass<false, true>(a, xc, (const uint8 *)x, w_lo, w_hi);
                    _lock_release(X_PROD);
                } else {
                    convert_strip(x, xc);
                    _lock_release(X_PROD);   // the bf16 strip is no longer needed: the DMA refills it during the MACs
                    if (kc == 0) strip_pass<true, false>(a, xc, xc, w_lo, w_hi);
                    else strip_pass<false, false>(a, xc, xc, w_lo, w_hi);
                }
                if (kc == kc_n - 1) {
                    strip_epilogue(a, (const bfloat16 *)(w_lo + W_TILES_BYTES), (const bfloat16 *)(w_hi + W_TILES_BYTES), act);
                    _lock_release(Y_CONS);
                }
            }
            w_release(b);
            b = !b;
        }
    }
    w_pong = b;
    x_pong = xb;
    aie::set_rounding(old_rnd);
}
