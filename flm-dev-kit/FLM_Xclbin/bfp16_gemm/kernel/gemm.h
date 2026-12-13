// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// bfp16 GEMM core: 64 rows x 128 columns of one round, k in chunks of 128 (see iron/gemm_aie.py).
// Include with GEMM_EVEN 1 (the pair's lower core, holds the lo weight halves) or 0 (upper core, hi halves).
// GEMM_GLU 1 (make GLU=1) adds act 2; that build's design leaves y out to the host sequence (iron/gemm_tile.py).
#pragma once
#include "aie_kernel_utils.h"
#include "lut_based_ops.h"

#ifndef GEMM_GLU
#define GEMM_GLU 0
#endif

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

// one 2x2 block of 8x8 tiles over the KT k tiles of a chunk; acc = 4 x 64 floats, contiguous.
// x: [KT][rows 0-7 | rows 8-15] tiles; w: [jp 4][KT][2 column tiles], w_tile0 selects jp.
template <bool FIRST>
static inline __attribute__((always_inline)) void pass2x2(float *__restrict acc, const bfp16ebs8 *__restrict px, const bfp16ebs8 *__restrict pw, unsigned w_tile0) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(px);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws(pw);
    ws.seek(w_tile0);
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
    aie::store_v(acc, Y00.template to_vector<float>());
    aie::store_v(acc + 64, Y01.template to_vector<float>());
    aie::store_v(acc + 128, Y10.template to_vector<float>());
    aie::store_v(acc + 192, Y11.template to_vector<float>());
}

// one 16-row strip against the 128 columns of the chunk: 8 blocks of 16 x 16 (4 lo, 4 hi), 256 floats each
template <bool FIRST>
static inline void strip_pass(float *__restrict acc, const uint8 *__restrict x, const uint8 *__restrict w_lo, const uint8 *__restrict w_hi) {
    for (unsigned jp = 0; jp < 4; jp++) pass2x2<FIRST>(acc + jp * 256, (const bfp16ebs8 *)x, (const bfp16ebs8 *)w_lo, jp * 2 * KT);
    for (unsigned jp = 0; jp < 4; jp++) pass2x2<FIRST>(acc + (4 + jp) * 256, (const bfp16ebs8 *)x, (const bfp16ebs8 *)w_hi, jp * 2 * KT);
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

#if GEMM_GLU
// Constants of exp2_bf16 / silu_exp2, broadcast where they are used: the callers' loop reads them through a volatile
// pointer, again each iteration, else it hoists all of them out of the loop and spills the 128 B fp32
// accumulators into the 2 KB stack.
alignas(16) static const float glu_kf[6] = {12582912.0f, 0.24941679f, 0.695156564f, 0.999048758f, 16.0f / 17.0f, 1.0f};
alignas(16) static const bfloat16 glu_kb[8] = {0.0538572323f, -1.4453125f, 1.4453125f, 0.00261746f, -0.00261746f,
                                               -8.0f / 17.0f, 1.0f, 0.0f};
static const float *volatile glu_kf_p = glu_kf;
static const bfloat16 *volatile glu_kb_p = glu_kb;

// 2^x in bf16. The vector unit's exp2 is exact at integers only: between them it returns 2^n (1 + f), up to 6 % high
// at f = 0.5, which biased every silu downwards. So 2^n comes from it at n = x rounded to an integer, and 2^f, f = x - n,
// from a cubic fitted on [-1, 1] (0.9 % worst case with bf16 operands, whichever way the addition rounds n).
static inline __attribute__((always_inline)) aie::vector<bfloat16, 32> exp2_bf16(aie::vector<float, 32> x,
                                                                                 const float *kf, const bfloat16 *kb) {
    using vbf = aie::vector<bfloat16, 32>;
    using vacc = aie::accum<accfloat, 32>;
    // n = x rounded to an integer: in x + 1.5 2^23 an ulp is 1 (to_fixed / to_float on fp32 vectors are long emulations)
    const aie::vector<float, 32> big = aie::broadcast<float, 32>(kf[0]);
    const aie::vector<float, 32> n = aie::sub(aie::add(x, big), big);
    vacc fa;
    fa.from_vector(aie::sub(x, n));
    const vbf f = fa.template to_vector<bfloat16>();
    vacc c;   // Horner, each step c + p f in fp32
    c.from_vector(aie::broadcast<float, 32>(kf[1]));
    vbf p = aie::mac(c, aie::broadcast<bfloat16, 32>(kb[0]), f).template to_vector<bfloat16>();
    c.from_vector(aie::broadcast<float, 32>(kf[2]));
    p = aie::mac(c, p, f).template to_vector<bfloat16>();
    c.from_vector(aie::broadcast<float, 32>(kf[3]));
    p = aie::mac(c, p, f).template to_vector<bfloat16>();
    return aie::mul(aie::exp2<bfloat16>(n), p).template to_vector<bfloat16>();
}

// silu(g) = g sigmoid(g), sigmoid(g) = (g < 0 ? e : 1) / (1 + e), e = 2^(-|g| log2(e)) <= 1, as the Qwen4 prefill
// kernel's GLU: getSiluBf16_nonLUT's 1 + tanh(g / 2) cancels for g < 0, where the vector unit's tanh is also a few %
// off (up to 8 % on silu near g = -1 in the act 2 test). 1 / (1 + e) by two Newton steps from 16/17 - 8/17 e (|error|
// <= 1/17 on [1, 2]), each r += r (1 - r (1 + e)) with the correction in fp32 accumulators.
static inline __attribute__((always_inline)) aie::vector<bfloat16, 32> silu_exp2(aie::vector<bfloat16, 32> g,
                                                                                 const float *kf, const bfloat16 *kb) {
    using vbf = aie::vector<bfloat16, 32>;
    using vacc = aie::accum<accfloat, 32>;
    const vbf one = aie::broadcast<bfloat16, 32>(kb[6]);
    const auto neg = aie::lt(g, aie::broadcast<bfloat16, 32>(kb[7]));
    // log2(e) = hi + lo, both bf16, for an fp32-exact exponent; -|g| log2(e) = g (+/- log2(e)) (no bf16 negate in the
    // backend)
    const vbf c_hi = aie::select(aie::broadcast<bfloat16, 32>(kb[1]), aie::broadcast<bfloat16, 32>(kb[2]), neg);
    const vbf c_lo = aie::select(aie::broadcast<bfloat16, 32>(kb[3]), aie::broadcast<bfloat16, 32>(kb[4]), neg);
    const vbf e = exp2_bf16(aie::mac(aie::mul(g, c_hi), g, c_lo).template to_vector<float>(), kf, kb);
    vacc acc;
    acc.from_vector(aie::broadcast<float, 32>(kf[4]));
    vbf r = aie::mac(acc, e, aie::broadcast<bfloat16, 32>(kb[5])).template to_vector<bfloat16>();
    for (int it = 0; it < 2; it++) {
        acc.from_vector(aie::broadcast<float, 32>(kf[5]));
        const vbf d = aie::msc(aie::msc(acc, r, one), e, r).template to_vector<bfloat16>();   // 1 - r - e r
        acc.from_vector(r);
        r = aie::mac(acc, r, d).template to_vector<bfloat16>();
    }
    const vbf sig = aie::mul(aie::select(one, e, neg), r).template to_vector<bfloat16>();
    return aie::mul(g, sig).template to_vector<bfloat16>();
}

// act 2 output of one strip before it moves into the strip (see strip_epilogue_glu)
alignas(32) static uint8 glu_out[1152];

// act 2, SwiGLU feeding the next product: the chunk's lo half holds 64 gate columns and its hi half the up columns of
// the same 64 hidden channels. silu(gate) * up of the strip's 16 rows x 64 channels leaves in bfp16 as half of the next
// product's x chunk: [8 k tiles][2 row halves][8 rows][9 B] = 1152 B, the first 1152 B of the strip's 4 KB on the DMA.
// The core DMA sends the strip as 16 rows of 128 bf16 (dimensions in iron/gemm_tile.py), so its 32 B unit u is read
// from byte 32 (u / 8) + 512 (u % 8); the bytes are written there. The host sequence sends only those 1152 B of each strip.
// Out of line and in two passes with few live vectors: the cores run with a 2 KB stack that gemm_body mostly fills, so
// inlined (or with 64-lane bias vectors) this epilogue's spills overflowed it into acc.
static __attribute__((noinline)) void strip_epilogue_glu(float *acc, const bfloat16 *bias_lo, const bfloat16 *bias_hi) {
    // 1. + bias, rounded to bf16 as act 0 leaves them, in place: float i becomes bf16 i, in ascending i, so each write
    // lands on floats already read. 16 floats are 2 rows of a tile's 8 columns, so the bias is 8 values twice.
    bfloat16 *yb = (bfloat16 *)acc;
    for (int p = 0; p < 8; p++) {
        const aie::vector<bfloat16, 16> b16 = aie::load_v<16>((p < 4 ? bias_lo : bias_hi) + 16 * (p & 3));
        const aie::vector<bfloat16, 8> b0 = b16.extract<8>(0), b1 = b16.extract<8>(1);
        const aie::vector<float, 16> bias0 = aie::accum<accfloat, 16>(aie::concat(b0, b0)).to_vector<float>();
        const aie::vector<float, 16> bias1 = aie::accum<accfloat, 16>(aie::concat(b1, b1)).to_vector<float>();
        for (int t = 0; t < 4; t++)   // tile 64 t: rows 8 (t / 2) .., columns 8 (t % 2) ..
            for (int q = 0; q < 4; q++) {
                const int i = 256 * p + 64 * t + 16 * q;
                aie::accum<accfloat, 16> a;
                a.from_vector(aie::add(aie::load_v<16>(acc + i), t % 2 ? bias1 : bias0));
                aie::store_v(yb + i, a.to_vector<bfloat16>());
            }
    }
    // 2. silu(gate) * up per tile, k tile 2 p + h (columns 8 h ..) and row half rh, in the x chunk's block order
    // (silu in place over the gates first, 2 independent 32-lane chains per iteration: each is a long serial chain of
    // multiply / convert steps, so the scheduler interleaves them to hide the latencies. The stores come last: kf / kb
    // may alias yb as far as the compiler knows, and a store between the chains would order them.)
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 1024; i += 64) {   // glu_kf: constants
        // a pointer pair per chain, all read first: volatile reads are ordered against every memory access, and
        // one shared pair would let the compiler merge the chains' constants and keep them live (spilled)
        const float *kf0 = glu_kf_p;
        const bfloat16 *kb0 = glu_kb_p;
        const float *kf1 = glu_kf_p;
        const bfloat16 *kb1 = glu_kb_p;
        const aie::vector<bfloat16, 32> s0 = silu_exp2(aie::load_v<32>(yb + i + 0), kf0, kb0);
        const aie::vector<bfloat16, 32> s1 = silu_exp2(aie::load_v<32>(yb + i + 32), kf1, kb1);
        aie::store_v(yb + i + 0, s0);
        aie::store_v(yb + i + 32, s1);
    }
    {
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)glu_out);
        for (int p = 0; p < 4; p++)
            for (int h = 0; h < 2; h++)
                for (int rh = 0; rh < 2; rh++) {
                    const int t = 256 * p + 64 * (2 * rh + h);
                    so << ::to_v64bfp16ebs8(aie::mul(aie::load_v<64>(yb + t), aie::load_v<64>(yb + 1024 + t)));
                }
    }
    uint8 *out = (uint8 *)acc;
    for (int u = 0; u < 36; u++) aie::store_v(out + 512 * (u % 8) + 32 * (u / 8), aie::load_v<32>(glu_out + 32 * u));
}
#endif   // GEMM_GLU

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

// RTP: [0] k chunks of 128 (KC), [1] rounds of 256 rows in this call (all N blocks), [2] activation (0 none, 1 GELU,
// 2 SwiGLU to bfp16)
static inline void gemm_body(float *acc, uint8 *x0, uint8 *x1, uint8 *w_lo0, uint8 *w_lo1, uint8 *w_hi0, uint8 *w_hi1, int *rtp) {
    const aie::rounding_mode old_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    bool b = w_pong;
    // the first weight chunk arrives only after the host sequence has written the RTPs
    w_acquire(b);
    const int kc_n = ((volatile int *)rtp)[0];
    const int rounds = ((volatile int *)rtp)[1];
    const int act = ((volatile int *)rtp)[2];
    for (int t = 0; t < rounds; t++) {
        for (int kc = 0; kc < kc_n; kc++) {
            if (t != 0 || kc != 0) w_acquire(b);
            const uint8 *w_lo = b ? w_lo1 : w_lo0;
            const uint8 *w_hi = b ? w_hi1 : w_hi0;
            for (int s = 0; s < 4; s++) {
                float *a = acc + STRIP_FLOATS * s;
                _lock_acquire(X_CONS);
                const uint8 *x = (s & 1) ? x1 : x0;
                if (kc == 0) {
                    _lock_acquire(Y_PROD);
                    strip_pass<true>(a, x, w_lo, w_hi);
                } else {
                    strip_pass<false>(a, x, w_lo, w_hi);
                }
                _lock_release(X_PROD);
                if (kc == kc_n - 1) {
#if GEMM_GLU
                    if (act == 2)
                        strip_epilogue_glu(a, (const bfloat16 *)(w_lo + W_TILES_BYTES), (const bfloat16 *)(w_hi + W_TILES_BYTES));
                    else
#endif
                        strip_epilogue(a, (const bfloat16 *)(w_lo + W_TILES_BYTES), (const bfloat16 *)(w_hi + W_TILES_BYTES), act);
                    _lock_release(Y_CONS);
                }
            }
            w_release(b);
            b = !b;
        }
    }
    w_pong = b;
    aie::set_rounding(old_rnd);
}
