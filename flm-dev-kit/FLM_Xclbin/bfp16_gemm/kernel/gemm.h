// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// bfp16 GEMM core: 64 rows x 128 columns of one round, k in chunks of 128 (see iron/gemm_aie.py).
// Include with GEMM_EVEN 1 (the pair's lower core, holds the lo weight halves) or 0 (upper core, hi halves).
// GEMM_GLU 1 (make GLU=1) adds acts 2 and 3; that build's design leaves y out to the host sequence (iron/gemm_tile.py).
// GEMM_GELU_X 1 (make GLU=1 GELUX=1) adds act 4, GELU to bfp16 in the next product's x layout.
#pragma once
#include "aie_kernel_utils.h"
#include "lut_based_ops.h"

#ifndef GEMM_GLU
#define GEMM_GLU 0
#endif
#ifndef GEMM_GELU_X
#define GEMM_GELU_X 0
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

#if GEMM_GLU
// GLU build: the strip's 8 blocks of 16 x 16 (4 lo, 4 hi, 256 floats each) in one rotated loop, so block blk's C store
// and block blk + 1's C load share one basic block and overlap; the MAC loop is unrolled 4 times. The last chunk adds
// the bias to the fp32 sums (tile element (m, n) at 8 m + n, so the 8 column biases repeat 8 times; same order as
// strip_epilogue, so the same bits) and leaves as bf16 in tile order, in place: block blk (floats 256 blk ..) becomes
// bf16 256 blk .., which only overlaps the floats of blocks <= blk, all read by then. The load after block 7 reads the
// next 1 KB of data memory (the next strip, or past the 4th strip, still inside the core's own memory) and is unused.
constexpr unsigned UNR_B = 4, II_B = 17;

template <bool FIRST, bool LAST>
static inline void strip_pass_b(float *__restrict acc, const uint8 *__restrict x, const uint8 *__restrict w_lo, const uint8 *__restrict w_hi) {
    const bfloat16 *bias_lo = (const bfloat16 *)(w_lo + W_TILES_BYTES), *bias_hi = (const bfloat16 *)(w_hi + W_TILES_BYTES);
    MMUL Y00, Y01, Y10, Y11;
    if constexpr (FIRST) {
        Y00 = MMUL(aie::zeros<accfloat, 64>()); Y01 = MMUL(aie::zeros<accfloat, 64>());
        Y10 = MMUL(aie::zeros<accfloat, 64>()); Y11 = MMUL(aie::zeros<accfloat, 64>());
    } else {
        Y00 = MMUL(aie::load_v<64>(acc)); Y01 = MMUL(aie::load_v<64>(acc + 64));
        Y10 = MMUL(aie::load_v<64>(acc + 128)); Y11 = MMUL(aie::load_v<64>(acc + 192));
    }
    AIE_LOOP_NO_UNROLL
    for (unsigned blk = 0; blk < 8; blk++) {
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)(blk < 4 ? w_lo : w_hi));
        ws.seek((blk & 3) * 2 * KT);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(KT / UNR_B, KT / UNR_B)
        AIE_TRY_INITIATION_INTERVAL(II_B)
        for (unsigned i = 0; i < KT / UNR_B; ++i) {
#pragma unroll
            for (unsigned u = 0; u < UNR_B; ++u) {
                auto X0 = xs.pop(); auto X1 = xs.pop();
                auto W0 = ws.pop(); auto W1 = ws.pop();
                Y00.mac(X0, aie::op_transpose(W0));
                Y01.mac(X0, aie::op_transpose(W1));
                Y10.mac(X1, aie::op_transpose(W0));
                Y11.mac(X1, aie::op_transpose(W1));
            }
        }
        float *c = acc + 256 * blk;
        if constexpr (LAST) {
            const bfloat16 *bias = (blk < 4 ? bias_lo : bias_hi) + 16 * (blk & 3);
            const aie::vector<bfloat16, 16> b16 = aie::load_v<16>(bias);
            const aie::vector<bfloat16, 8> b0 = b16.extract<8>(0), b1 = b16.extract<8>(1);
            const aie::accum<accfloat, 64> a0(aie::concat(b0, b0, b0, b0, b0, b0, b0, b0));
            const aie::accum<accfloat, 64> a1(aie::concat(b1, b1, b1, b1, b1, b1, b1, b1));
            bfloat16 *o = (bfloat16 *)acc + 256 * blk;
            aie::store_v(o, aie::add(Y00.to_accum(), a0).template to_vector<bfloat16>());
            aie::store_v(o + 64, aie::add(Y01.to_accum(), a1).template to_vector<bfloat16>());
            aie::store_v(o + 128, aie::add(Y10.to_accum(), a0).template to_vector<bfloat16>());
            aie::store_v(o + 192, aie::add(Y11.to_accum(), a1).template to_vector<bfloat16>());
        } else {
            aie::store_v(c, Y00.template to_vector<float>());
            aie::store_v(c + 64, Y01.template to_vector<float>());
            aie::store_v(c + 128, Y10.template to_vector<float>());
            aie::store_v(c + 192, Y11.template to_vector<float>());
        }
        if constexpr (FIRST) {
            Y00 = MMUL(aie::zeros<accfloat, 64>()); Y01 = MMUL(aie::zeros<accfloat, 64>());
            Y10 = MMUL(aie::zeros<accfloat, 64>()); Y11 = MMUL(aie::zeros<accfloat, 64>());
        } else {
            const float *n = c + 256;
            Y00 = MMUL(aie::load_v<64>(n)); Y01 = MMUL(aie::load_v<64>(n + 64));
            Y10 = MMUL(aie::load_v<64>(n + 128)); Y11 = MMUL(aie::load_v<64>(n + 192));
        }
    }
}

// GLU build, chunks other than the last: the strip's 8 blocks in one flat loop whose body is a whole 2 x 2 block (KT
// k tiles x 4 MACs unrolled, C in, C out), so the post-RA pipeliner overlaps block blk's C stores with block blk + 1's
// C loads and stream fill (needs -aie-postpipeliner-maxii above the body length, Makefile GLU=1). The operand streams
// are built once: x rewinds by its 2 KT tiles per block, w walks on and jumps from the lo to the hi half after block 3.
// C is read through ci and written through co, both the strip: block blk reads and writes only its own 256 floats,
// every read before the write it feeds, so the two never touch a word in conflicting order.
using XStreamF = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, aie_dm_resource::a>;
using WStreamF = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, aie_dm_resource::b>;

template <bool FIRST>
static inline __attribute__((always_inline)) void block_f(XStreamF &xs, WStreamF &ws, const float *__restrict ci, float *__restrict co) {
    MMUL Y00, Y01, Y10, Y11;
    if constexpr (FIRST) {
        Y00 = MMUL(aie::zeros<accfloat, 64>()); Y01 = MMUL(aie::zeros<accfloat, 64>());
        Y10 = MMUL(aie::zeros<accfloat, 64>()); Y11 = MMUL(aie::zeros<accfloat, 64>());
    } else {
        Y00 = MMUL(aie::load_v<64>(ci)); Y01 = MMUL(aie::load_v<64>(ci + 64));
        Y10 = MMUL(aie::load_v<64>(ci + 128)); Y11 = MMUL(aie::load_v<64>(ci + 192));
    }
#pragma unroll
    for (unsigned k = 0; k < KT; ++k) {
        auto W0 = ws.pop(); auto W1 = ws.pop();
        auto X0 = xs.pop(); auto X1 = xs.pop();
        Y00.mac(X0, aie::op_transpose(W0));
        Y01.mac(X0, aie::op_transpose(W1));
        Y10.mac(X1, aie::op_transpose(W0));
        Y11.mac(X1, aie::op_transpose(W1));
    }
    aie::store_v(co, Y00.template to_vector<float>());
    aie::store_v(co + 64, Y01.template to_vector<float>());
    aie::store_v(co + 128, Y10.template to_vector<float>());
    aie::store_v(co + 192, Y11.template to_vector<float>());
}

template <bool FIRST>
static inline __attribute__((always_inline)) void strip_flat(const float *__restrict ci, float *__restrict co, const uint8 *__restrict x,
                                                          const uint8 *__restrict w_lo, const uint8 *__restrict w_hi) {
    XStreamF xs((const bfp16ebs8 *)x);
    WStreamF ws((const bfp16ebs8 *)w_lo);
    const int jump = (int)(w_hi - (w_lo + W_TILES_BYTES));
    AIE_LOOP_RANGE(8, 8)
    for (unsigned blk = 0; blk < 8; blk++) {
        block_f<FIRST>(xs, ws, ci, co);
        xs.seek(-2 * (int)KT);
        ws.seek_byte(blk == 3 ? jump : 0);
        ci += 256;
        co += 256;
    }
}

template <bool FIRST>
static inline void strip_pass_f(float *__restrict acc, const uint8 *__restrict x, const uint8 *__restrict w_lo, const uint8 *__restrict w_hi) {
    strip_flat<FIRST>(acc, acc, x, w_lo, w_hi);
}

// act 0 / 1 after strip_pass_b<., true>: the strip's bf16 tile order -> eight row-major 16 x 16 blocks, as strip_epilogue
static inline void strip_epilogue_b(bfloat16 *yb, int act) {
    for (int p = 0; p < 8; p++) {
        bfloat16 *o = yb + 256 * p;
        aie::vector<bfloat16, 64> v00 = aie::load_v<64>(o), v01 = aie::load_v<64>(o + 64);
        aie::vector<bfloat16, 64> v10 = aie::load_v<64>(o + 128), v11 = aie::load_v<64>(o + 192);
        if (act == 1) {
            v00 = getGeluBf16_nonLUT<64>(v00); v01 = getGeluBf16_nonLUT<64>(v01);
            v10 = getGeluBf16_nonLUT<64>(v10); v11 = getGeluBf16_nonLUT<64>(v11);
        }
        const auto [z0, z1] = aie::interleave_zip(v00, v01, 8);
        const auto [z2, z3] = aie::interleave_zip(v10, v11, 8);
        aie::store_v(o, z0);
        aie::store_v(o + 64, z1);
        aie::store_v(o + 128, z2);
        aie::store_v(o + 192, z3);
    }
}
#endif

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
// pointer, again each iteration, else it hoists all of them out of the loop and spills the fp32 accumulators.
// kf: [0] 1.5 2^23, [1] [2] 2^f quadratic, [3] [4] 1 / (1 + e) quadratic, [5] 1 (Newton);
// kb: [0] 2^f lead, [1] - [4] -/+ log2(e) hi / lo, [5] 1 / (1 + e) lead, [6] 1, [7] 0
alignas(16) static const float glu_kf[6] = {12582912.0f, 0.703448057f, 1.0004431f, -0.808081031f, 0.989899099f, 1.0f};
alignas(16) static const bfloat16 glu_kb[8] = {0.23828125f, -1.4453125f, 1.4453125f, 0.00261746f, -0.00261746f,
                                               0.322265625f, 1.0f, 0.0f};
static const float *volatile glu_kf_p = glu_kf;
static const bfloat16 *volatile glu_kb_p = glu_kb;

// 2^x in bf16. The vector unit's exp2 is exact at integers only: between them it returns 2^n (1 + f), up to 6 % high
// at f = 0.5, which biased every silu downwards. So 2^n comes from it at n = x rounded to an integer, and 2^f, f = x - n,
// from a minimax quadratic on [-0.5, 0.5] (|f| <= 0.5 as n is rounded to nearest).
template <unsigned L>
static inline __attribute__((always_inline)) aie::vector<bfloat16, L> exp2_bf16(aie::vector<float, L> x,
                                                                                 const float *kf, const bfloat16 *kb) {
    using vbf = aie::vector<bfloat16, L>;
    using vacc = aie::accum<accfloat, L>;
    // n = x rounded to an integer: in x + 1.5 2^23 an ulp is 1 (to_fixed / to_float on fp32 vectors are long emulations)
    const aie::vector<float, L> big = aie::broadcast<float, L>(kf[0]);
    const aie::vector<float, L> n = aie::sub(aie::add(x, big), big);
    vacc fa;
    fa.from_vector(aie::sub(x, n));
    const vbf f = fa.template to_vector<bfloat16>();
    vacc c;   // Horner, each step c + p f in fp32
    c.from_vector(aie::broadcast<float, L>(kf[1]));
    vbf p = aie::mac(c, aie::broadcast<bfloat16, L>(kb[0]), f).template to_vector<bfloat16>();
    c.from_vector(aie::broadcast<float, L>(kf[2]));
    p = aie::mac(c, p, f).template to_vector<bfloat16>();
    return aie::mul(aie::exp2<bfloat16>(n), p).template to_vector<bfloat16>();
}

// silu(g) = g sigmoid(g), sigmoid(g) = (g < 0 ? e : 1) / (1 + e), e = 2^(-|g| log2(e)) <= 1, as the Qwen4 prefill
// kernel's GLU: getSiluBf16_nonLUT's 1 + tanh(g / 2) cancels for g < 0, where the vector unit's tanh is also a few %
// off (up to 8 % on silu near g = -1 in the act 2 test). 1 / (1 + e) by one Newton step, r += r (1 - r (1 + e)) with
// the correction in fp32 accumulators, from a minimax quadratic in e on [0, 1]: a shorter chain than two steps from a
// linear seed, and closer to correctly rounded silu over all bf16 inputs.
template <unsigned L>
static inline __attribute__((always_inline)) aie::vector<bfloat16, L> silu_exp2(aie::vector<bfloat16, L> g,
                                                                                 const float *kf, const bfloat16 *kb) {
    using vbf = aie::vector<bfloat16, L>;
    using vacc = aie::accum<accfloat, L>;
    const vbf one = aie::broadcast<bfloat16, L>(kb[6]);
    const auto neg = aie::lt(g, aie::broadcast<bfloat16, L>(kb[7]));
    // log2(e) = hi + lo, both bf16, for an fp32-exact exponent; -|g| log2(e) = g (+/- log2(e)) (no bf16 negate in the
    // backend)
    const vbf c_hi = aie::select(aie::broadcast<bfloat16, L>(kb[1]), aie::broadcast<bfloat16, L>(kb[2]), neg);
    const vbf c_lo = aie::select(aie::broadcast<bfloat16, L>(kb[3]), aie::broadcast<bfloat16, L>(kb[4]), neg);
    const vbf e = exp2_bf16<L>(aie::mac(aie::mul(g, c_hi), g, c_lo).template to_vector<float>(), kf, kb);
    vacc acc;
    acc.from_vector(aie::broadcast<float, L>(kf[3]));
    vbf r = aie::mac(acc, e, aie::broadcast<bfloat16, L>(kb[5])).template to_vector<bfloat16>();
    acc.from_vector(aie::broadcast<float, L>(kf[4]));
    r = aie::mac(acc, r, e).template to_vector<bfloat16>();
    acc.from_vector(aie::broadcast<float, L>(kf[5]));
    const vbf d = aie::msc(aie::msc(acc, r, one), e, r).template to_vector<bfloat16>();   // 1 - r - e r
    acc.from_vector(r);
    r = aie::mac(acc, r, d).template to_vector<bfloat16>();
    const vbf sig = aie::mul(aie::select(one, e, neg), r).template to_vector<bfloat16>();
    return aie::mul(g, sig).template to_vector<bfloat16>();
}

// act 2 / 3 output of one strip before it moves into the strip (see strip_epilogue_glu); act 4: a whole x chunk
alignas(32) static uint8 glu_out[GEMM_GELU_X ? 2304 : 1152];

// act 2, SwiGLU feeding the next product: the chunk's lo half holds 64 gate columns and its hi half the up columns of
// the same 64 hidden channels. silu(gate) * up of the strip's 16 rows x 64 channels leaves in bfp16 as half of the next
// product's x chunk: [8 k tiles][2 row halves][8 rows][9 B] = 1152 B, the first 1152 B of the strip's 4 KB on the DMA.
// The core DMA sends the strip as 16 rows of 128 bf16 (dimensions in iron/gemm_tile.py), so its 32 B unit u is read
// from byte 32 (u / 8) + 512 (u % 8); the bytes are written there. The host sequence sends only those 1152 B of each strip.
// act 3 (SILU false): the plain product lo * hi, the same way (a gated conv's b * x).
// Out of line: its frame and gemm_body's must fit the GLU build's 4 KB core stack (iron/gemm_tile.py core_layout); a
// stack overflow runs into acc and hangs the cores.
template <bool SILU>
static __attribute__((noinline)) void strip_epilogue_glu(float *acc) {
    // 1. the strip is bf16 in tile order (strip_pass_b), bias added
    bfloat16 *yb = (bfloat16 *)acc;
    // 2. silu(gate) * up per tile, k tile 2 p + h (columns 8 h ..) and row half rh, in the x chunk's block order
    // (one loop in the output's order p, h, rh: tile t = 256 p + 64 (2 rh + h), both row halves per iteration as 2
    // independent 64-lane chains: each is a long serial chain of multiply / convert steps, so the scheduler interleaves
    // them to hide the latencies. Wider or more chains spill, narrower ones halve the work per instruction.)
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)glu_out);
    AIE_LOOP_NO_UNROLL
    for (int m = 0; m < 8; m++) {   // p = m / 2, h = m % 2
        const int t = 256 * (m >> 1) + 64 * (m & 1);
        if constexpr (!SILU) {
            so << ::to_v64bfp16ebs8(aie::mul(aie::load_v<64>(yb + t), aie::load_v<64>(yb + 1024 + t)));
            so << ::to_v64bfp16ebs8(aie::mul(aie::load_v<64>(yb + t + 128), aie::load_v<64>(yb + 1024 + t + 128)));
            continue;
        }
        // a pointer pair per chain, all read first: volatile reads are ordered against every memory access, and
        // one shared pair would let the compiler merge the chains' constants and keep them live (spilled)
        const float *kf0 = glu_kf_p;
        const bfloat16 *kb0 = glu_kb_p;
        const float *kf1 = glu_kf_p;
        const bfloat16 *kb1 = glu_kb_p;
        const aie::vector<bfloat16, 64> s0 = silu_exp2<64>(aie::load_v<64>(yb + t), kf0, kb0);
        const aie::vector<bfloat16, 64> s1 = silu_exp2<64>(aie::load_v<64>(yb + t + 128), kf1, kb1);
        so << ::to_v64bfp16ebs8(aie::mul(s0, aie::load_v<64>(yb + 1024 + t)));
        so << ::to_v64bfp16ebs8(aie::mul(s1, aie::load_v<64>(yb + 1024 + t + 128)));
    }
    uint8 *out = (uint8 *)acc;
    for (int u = 0; u < 36; u++) aie::store_v(out + 512 * (u % 8) + 32 * (u / 8), aie::load_v<32>(glu_out + 32 * u));
}

#if GEMM_GELU_X
// Constants of gelu_exp2: glu_kf / glu_kb's (the same indices for exp2_bf16 and the Newton step), then
// kf [6] [7] +/- a, kb [8] [9] +/- b, with a + b x^2 = (z / x) log2(e), z = 2 sqrt(2 / pi) (x + 0.044715 x^3)
alignas(32) static const float gelu_kf[8] = {12582912.0f, 0.703448057f, 1.0004431f, -0.808081031f, 0.989899099f, 1.0f,
                                             2.30220819f, -2.30220819f};
alignas(32) static const bfloat16 gelu_kb[10] = {0.23828125f, -1.4453125f, 1.4453125f, 0.00261746f, -0.00261746f,
                                                 0.322265625f, 1.0f, 0.0f, 0.102943197f, -0.102943197f};
static const float *volatile gelu_kf_p = gelu_kf;
static const bfloat16 *volatile gelu_kb_p = gelu_kb;

// GELU (tanh form) = x sigmoid(z), z = 2 sqrt(2 / pi) (x + 0.044715 x^3): sigmoid as silu_exp2's, from
// e = 2^(-|z| log2(e)) = 2^(x c), c = -/+ (a + b x^2) for x >= 0 / x < 0 (both signs from the constants: no bf16
// negate in the backend). getGeluBf16_nonLUT's 0.5 x (1 + tanh) cancels for x < 0, as silu's does.
// The product x sigmoid stays in fp32 accumulators, for the bfp16 conversion (as act 2's).
template <unsigned L>
static inline __attribute__((always_inline)) aie::accum<accfloat, L> gelu_exp2(aie::vector<bfloat16, L> x,
                                                                               const float *kf, const bfloat16 *kb) {
    using vbf = aie::vector<bfloat16, L>;
    using vacc = aie::accum<accfloat, L>;
    const vbf one = aie::broadcast<bfloat16, L>(kb[6]);
    const auto neg = aie::lt(x, aie::broadcast<bfloat16, L>(kb[7]));
    const vbf x2 = aie::mul(x, x).template to_vector<bfloat16>();
    vacc acc;
    acc.from_vector(aie::broadcast<float, L>(kf[6]));
    const vbf cp = aie::mac(acc, x2, aie::broadcast<bfloat16, L>(kb[8])).template to_vector<bfloat16>();
    acc.from_vector(aie::broadcast<float, L>(kf[7]));
    const vbf cn = aie::mac(acc, x2, aie::broadcast<bfloat16, L>(kb[9])).template to_vector<bfloat16>();
    const vbf e = exp2_bf16<L>(aie::mul(x, aie::select(cn, cp, neg)).template to_vector<float>(), kf, kb);
    acc.from_vector(aie::broadcast<float, L>(kf[3]));
    vbf r = aie::mac(acc, e, aie::broadcast<bfloat16, L>(kb[5])).template to_vector<bfloat16>();
    acc.from_vector(aie::broadcast<float, L>(kf[4]));
    r = aie::mac(acc, r, e).template to_vector<bfloat16>();
    acc.from_vector(aie::broadcast<float, L>(kf[5]));
    const vbf d = aie::msc(aie::msc(acc, r, one), e, r).template to_vector<bfloat16>();   // 1 - r - e r
    acc.from_vector(r);
    r = aie::mac(acc, r, d).template to_vector<bfloat16>();
    const vbf sig = aie::mul(aie::select(one, e, neg), r).template to_vector<bfloat16>();
    return aie::mul(x, sig);
}

// act 4 (make GELUX=1), GELU feeding the next product: the strip's 16 rows x 128 columns leave as one whole bfp16 x
// chunk of the next product, [16 k tiles][2 row halves][8 rows][9 B] = 2304 B, k tile m = columns 8 m .. (block m / 2,
// tile m % 2), moved into the strip as strip_epilogue_glu's half chunk. Out of line, as that one.
static __attribute__((noinline)) void strip_epilogue_gelu(float *acc) {
    bfloat16 *yb = (bfloat16 *)acc;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)glu_out);
    AIE_LOOP_NO_UNROLL
    for (int m = 0; m < 16; m++) {
        const int t = 256 * (m >> 1) + 64 * (m & 1);
        const float *kf0 = gelu_kf_p;
        const bfloat16 *kb0 = gelu_kb_p;
        const float *kf1 = gelu_kf_p;
        const bfloat16 *kb1 = gelu_kb_p;
        const aie::accum<accfloat, 64> g0 = gelu_exp2<64>(aie::load_v<64>(yb + t), kf0, kb0);
        const aie::accum<accfloat, 64> g1 = gelu_exp2<64>(aie::load_v<64>(yb + t + 128), kf1, kb1);
        so << ::to_v64bfp16ebs8(g0);
        so << ::to_v64bfp16ebs8(g1);
    }
    uint8 *out = (uint8 *)acc;
    for (int u = 0; u < 72; u++) aie::store_v(out + 512 * (u % 8) + 32 * (u / 8), aie::load_v<32>(glu_out + 32 * u));
}
#endif   // GEMM_GELU_X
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
// 2 SwiGLU to bfp16, 3 lo * hi to bfp16; 2 and 3 in the GLU build only)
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
#if GEMM_GLU
                if (kc == 0) {
                    _lock_acquire(Y_PROD);
                    if (kc == kc_n - 1) strip_pass_b<true, true>(a, x, w_lo, w_hi);
                    else strip_pass_f<true>(a, x, w_lo, w_hi);
                } else if (kc == kc_n - 1) {
                    strip_pass_b<false, true>(a, x, w_lo, w_hi);
                } else {
                    strip_pass_f<false>(a, x, w_lo, w_hi);
                }
#else
                if (kc == 0) {
                    _lock_acquire(Y_PROD);
                    strip_pass<true>(a, x, w_lo, w_hi);
                } else {
                    strip_pass<false>(a, x, w_lo, w_hi);
                }
#endif
                _lock_release(X_PROD);
                if (kc == kc_n - 1) {
#if GEMM_GLU
                    if (act == 2)
                        strip_epilogue_glu<true>(a);
                    else if (act == 3)
                        strip_epilogue_glu<false>(a);
#if GEMM_GELU_X
                    else if (act == 4)
                        strip_epilogue_gelu(a);
#endif
                    else
                        strip_epilogue_b((bfloat16 *)a, act);
#else
                    strip_epilogue(a, (const bfloat16 *)(w_lo + W_TILES_BYTES), (const bfloat16 *)(w_hi + W_TILES_BYTES), act);
#endif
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
