// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// SiLU for the FFN up epilogue, in place on an fp32 accumulator slot: h = bf16(acc), acc = bf16(h sigmoid(h)).
// sigmul: the same with a separate multiplier, bf16(m sigmoid(h)) (the conv module's GLU).
// Default: accurate vector sigmoid: e = 2^(-|h| log2 e) from bits + polynomial, 1 / (1 + e) by a quadratic guess and
// one Newton step, hi / lo bf16 splits so y = bf16(h sigmoid(h)) is about exactly rounded.
// -DSILU_NATIVE_TANH: the native vector tanh form (faster, about 1e-2 error for |h| in 0.5-2).
#pragma once
#include "aie_kernel_utils.h"

namespace silu {

#if defined(SILU_NATIVE_TANH)
inline void silu_inplace(float *__restrict acc) {
    constexpr int n = 1024;
    const aie::accum<accfloat, 32> half_acc(aie::broadcast<float, 32>(0.5f));
    constexpr int U = 8;
    for (int i = 0; i < n; i += 32 * U) {
        aie::vector<bfloat16, 32> h[U], t[U];
#pragma unroll
        for (int u = 0; u < U; u++) {
            aie::accum<accfloat, 32> a;
            a.from_vector(aie::load_v<32>(acc + i + 32 * u));
            h[u] = a.to_vector<bfloat16>();
        }
#pragma unroll
        for (int u = 0; u < U; u++)
            t[u] = aie::tanh<bfloat16>(aie::mul(h[u], bfloat16(0.5f)).to_vector<float>());
#pragma unroll
        for (int u = 0; u < U; u++) {
            const aie::accum<accfloat, 32> sg = aie::mac(half_acc, t[u], bfloat16(0.5f));
            aie::accum<accfloat, 32> yb;
            yb.from_vector(aie::mul(h[u], sg.to_vector<bfloat16>()).to_vector<bfloat16>());
            aie::store_v(acc + i + 32 * u, yb.to_vector<float>());
        }
    }
}
#else
constexpr int L = 64;   // lanes per step: a 32-lane fp32 accumulator takes a whole 64-lane register anyway
using vbf = aie::vector<bfloat16, L>;
using acf = aie::accum<accfloat, L>;

static inline __attribute__((always_inline)) acf acc_of(float c) { return acf(aie::broadcast<float, L>(c)); }
static inline __attribute__((always_inline)) vbf rb(const acf &a) { return a.to_vector<bfloat16>(); }
static inline __attribute__((always_inline)) vbf lo_of(const acf &a, const vbf &hi) { return rb(aie::msc(a, hi, bfloat16(1.f))); }

constexpr float LOG2E_HI = 1.4453125f, LOG2E_LO = -0.0026174591f;      // bf16 hi / lo of log2(e)
constexpr float MAGIC = 12582912.f;                                     // 1.5 * 2^23
constexpr float C1 = 0.69312197f, C2 = 0.24023719f, C3 = 0.055916976f, C4 = 0.009600409f;   // 2^f - 1 on [-0.5, 0.5]
constexpr float Q0 = 2.0995536f, Q1 = -1.425064f, Q2 = 0.31445312f;     // 1 / d on [1, 2], about 1.2 %
constexpr float A_MAX = 80.f;

// dst = bf16(bf16(m) sigmoid(bf16(h))) over n floats (n: 256 ... 1024, multiple of 64); dst may be h or m
__attribute__((noinline)) void sigmul(float *dst, const float *src, const float *msrc, int n) {
    AIE_LOOP_RANGE(256 / L, 1024 / L)
    for (int i = 0; i < n; i += L) {
        const vbf h = rb(acf(aie::load_v<L>(src + i)));
        const vbf mv = rb(acf(aie::load_v<L>(msrc + i)));
        const vbf a = aie::min(aie::abs(h), bfloat16(A_MAX));
        // t = -a log2(e) = n + f, n = round(t) by the magic-number add, f in [-0.5, 0.5]
        const acf t = aie::mac(aie::mul(a, bfloat16(-LOG2E_HI)), a, bfloat16(-LOG2E_LO));
        const aie::vector<float, L> tm = aie::add(t, MAGIC).to_vector<float>();
        const vbf f = rb(aie::sub(t, aie::sub(acf(tm), MAGIC)));
        // 2^n: bf16 bits (n + 127) << 7 from the low 16 bits of the magic sum
        const aie::vector<int16, L> nl = aie::filter_even(aie::vector_cast<int16>(tm), 1);
        const vbf p2n = aie::vector_cast<bfloat16>(aie::mul(aie::add(nl, int16(127)), int16(128)).to_vector<int16>(0));
        // e = 2^n (1 + f (C1 + f (C2 + f (C3 + f C4))))
        const vbf q3 = rb(aie::mac(acc_of(C3), f, bfloat16(C4)));
        const vbf q2 = rb(aie::mac(acc_of(C2), f, q3));
        const vbf q1 = rb(aie::mac(acc_of(C1), f, q2));
        const acf e = aie::mac(acf(p2n), f, rb(aie::mul(q1, p2n)));
        // r = 1 / (1 + e): quadratic guess, one Newton step r0 + r0 (1 - d r0) with d = dh + dl
        const acf d = aie::add(e, 1.f);
        const vbf dh = rb(d), dl = lo_of(d, dh);
        const vbf r0 = rb(aie::mac(acc_of(Q0), dh, rb(aie::mac(acc_of(Q1), dh, bfloat16(Q2)))));
        const vbf del = rb(aie::msc(aie::msc(acc_of(1.f), dh, r0), dl, r0));
        const acf r = aie::mac(acf(r0), r0, del);
        const vbf rh = rb(r), rl = lo_of(r, rh);
        // sigmoid(h) = r (h >= 0) or e r (h < 0); y = (h N) r with N = 1 or e
        const vbf eh = rb(e), el = lo_of(e, eh);
        const auto neg = aie::lt(h, bfloat16(0.f));
        const vbf nh = aie::select(aie::broadcast<bfloat16, L>(1.f), eh, neg);
        const vbf nlo = aie::select(aie::zeros<bfloat16, L>(), el, neg);
        const acf hn = aie::mac(aie::mul(mv, nh), mv, nlo);
        const vbf hh = rb(hn), hl = lo_of(hn, hh);
        const acf y = aie::mac(aie::mac(aie::mul(hh, rh), hh, rl), hl, rh);
        aie::store_v(dst + i, acf(rb(y)).to_vector<float>());
    }
}
inline void silu_inplace(float *acc) { sigmul(acc, acc, acc, 1024); }
#endif

}  // namespace silu
