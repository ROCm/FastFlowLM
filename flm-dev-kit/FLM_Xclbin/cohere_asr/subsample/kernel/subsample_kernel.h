// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef SUBSAMPLE_KERNEL_H
#define SUBSAMPLE_KERNEL_H
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>

constexpr int CH = 64;     // channels per core
constexpr int VEC = 32;

// log2(e) = HI + MID + LO to 7e-9, each exact in bf16 (184 x 2^-7, 170 x 2^-15, 237 x 2^-25): x * log2(e) as three exact
// bf16 products summed in fp32. Two terms leave 1.5e-5 x |x| in the exponent, 1e-3 of the result at |x| = 87.
constexpr bf16 LOG2E_HI = 1.4375f;
constexpr bf16 LOG2E_MID = 0.00518798828125f;
constexpr bf16 LOG2E_LO = 7.063150405883789e-06f;

inline aie::vector<float, VEC> to_f32(aie::vector<bf16, VEC> v) {
    aie::accum<accfloat, VEC> a;
    a.from_vector(v);
    return a.template to_vector<float>();
}

inline aie::accum<accfloat, VEC> acc_f32(float c) {
    aie::accum<accfloat, VEC> a;
    a.from_vector(aie::broadcast<float, VEC>(c));
    return a;
}

/// a * b in fp32 to about 16 bits (each operand as two bf16 parts, three native products): a third of the cost of the
/// default fp32 product, which keeps all 24 bits (three parts, nine products).
inline aie::vector<float, VEC> mul16(const aie::vector<float, VEC>& a, const aie::vector<float, VEC>& b) {
    const aie::accum<accfloat, VEC> r = ::mul_elem_32_accuracy_low(a, b);
    return r.template to_vector<float>();
}

/// 2^z in fp32 for |z| <= 126, relative error about 3e-5. The native exp2 returns bf16 and is off by up to a percent,
/// even at integers: fine for a softmax, not for a sigmoid that gates activations. Here z = n + f with n an
/// integer-valued float (adding and removing 1.5 x 2^23 rounds to an integer, whichever way the adder rounds) and
/// |f| < 1; 2^f is a degree 5 polynomial (minimax of the relative error on [-1, 1], 6e-6) and 2^n is built from its bits.
inline aie::vector<float, VEC> exp2_f32(const aie::accum<accfloat, VEC>& z) {
    const aie::accum<accfloat, VEC> magic = acc_f32(12582912.0f);
    const aie::accum<accfloat, VEC> n = aie::sub(aie::add(z, magic), magic);
    const aie::vector<float, VEC> f = aie::sub(z, n).template to_vector<float>();
    constexpr float C[5] = {0.0013066170504316688f, 0.009828980080783367f, 0.05555452033877373f, 0.24016396701335907f,
                            0.693134605884552f};
    aie::vector<float, VEC> p = aie::broadcast<float, VEC>(C[0]);
    for (int i = 1; i < 5; i++) {
        aie::accum<accfloat, VEC> t;
        t.from_vector(mul16(p, f));
        p = aie::add(t, acc_f32(C[i])).template to_vector<float>();
    }
    aie::accum<accfloat, VEC> t;
    t.from_vector(mul16(p, f));
    p = aie::add(t, acc_f32(1.0f)).template to_vector<float>();
    // 2^n from its bits: (n + 127) << 7 is the bf16 pattern of 2^n
    const aie::vector<int16, VEC> ni = aie::to_fixed<int16>(n.template to_vector<bf16>(), 0);
    const aie::vector<bf16, VEC> s = aie::upshift(aie::add(ni, (int16)127), 7).template cast_to<bf16>();
    return mul16(p, to_f32(s));
}

/// sigmoid(x) in fp32 for bf16 x: 1 / (1 + 2^(-x log2 e)). x is clamped to +-87, where the result is 0 or 1 in bf16 anyway.
inline aie::vector<float, VEC> sigmoid_f32(aie::vector<bf16, VEC> x) {
    x = aie::max(aie::min(x, aie::broadcast<bf16, VEC>(87.0f)), aie::broadcast<bf16, VEC>(-87.0f));
    aie::accum<accfloat, VEC> z = aie::mul(x, aie::broadcast<bf16, VEC>(-LOG2E_HI));
    z = aie::mac(z, x, aie::broadcast<bf16, VEC>(-LOG2E_MID));
    z = aie::mac(z, x, aie::broadcast<bf16, VEC>(-LOG2E_LO));
    aie::accum<accfloat, VEC> den;
    den.from_vector(exp2_f32(z));
    den = aie::add(den, acc_f32(1.0f));
    return aie::inv(den.template to_vector<float>());
}

/// y = rbf(x * sigmoid(x)) for 32 values
inline aie::vector<bf16, VEC> silu(const aie::vector<bf16, VEC>& x) {
    const aie::accum<accfloat, VEC> r = aie::mul(sigmoid_f32(x), to_f32(x));
    return r.template to_vector<bf16>();
}

constexpr int C = 256;                // channels
constexpr int PAD_W = 66;             // pixels of a ring row: the widest input row (64) and a zero pixel on each side
constexpr int ROW = PAD_W * CH;       // bf16 elements of a ring row

/// One row of a depthwise 3x3 stride 2 convolution over this core's CH channels: pixels [w0, w0 + n) of the output row.
/// r[kh]: the three input rows (ring rows, pixel x at index x + 1); w: taps [9][C], b: bias [C]; c0: this core's first channel.
inline void dw_row(bf16 *__restrict out, const bf16 *const r[3], int w0, int n, const bf16 *__restrict w, const bf16 *__restrict b, int c0) {
    for (int i = 0; i < n; i++) {
        const int p = 2 * (w0 + i);   // tap kw reads pixel 2 wo - 1 + kw, ring index 2 wo + kw
        for (int v = 0; v < CH / VEC; v++) {
            const int c = c0 + v * VEC, o = v * VEC;
            aie::accum<accfloat, VEC> acc = aie::mul(aie::load_v<VEC>(r[0] + p * CH + o), aie::load_v<VEC>(w + c));
            for (int k = 1; k < 9; k++)
                acc = aie::mac(acc, aie::load_v<VEC>(r[k / 3] + (p + k % 3) * CH + o), aie::load_v<VEC>(w + k * C + c));
            acc = aie::add(acc, aie::load_v<VEC>(b + c));
            aie::store_v(out + i * CH + o, acc.template to_vector<bf16>());
        }
    }
}

/// One row of the stem convolution (1 -> C channels, 3x3 stride 2) with its SiLU, this core's CH channels of the 64 output
/// pixels, into a ring row. m[kh]: the three mel rows (bin x at index x + 1, zero at 0 and 129); w: taps [9][C], b: bias [C].
inline void stem_row(bf16 *__restrict out, const bf16 *const m[3], const bf16 *__restrict w, const bf16 *__restrict b, int c0) {
    for (int wo = 0; wo < 64; wo++) {
        bf16 x[9];
        for (int k = 0; k < 9; k++) x[k] = m[k / 3][2 * wo + k % 3];
        for (int v = 0; v < CH / VEC; v++) {
            const int c = c0 + v * VEC;
            aie::accum<accfloat, VEC> acc = aie::mul(aie::load_v<VEC>(w + c), x[0]);
            for (int k = 1; k < 9; k++) acc = aie::mac(acc, aie::load_v<VEC>(w + k * C + c), x[k]);
            acc = aie::add(acc, aie::load_v<VEC>(b + c));
            aie::store_v(out + (wo + 1) * CH + v * VEC, silu(acc.template to_vector<bf16>()));
        }
    }
}

inline void zero_elems(bf16 *__restrict p, int n) {
    const aie::vector<bf16, VEC> z = aie::zeros<bf16, VEC>();
    for (int i = 0; i < n / VEC; i++) aie::store_v(p + i * VEC, z);
}

inline void copy_elems(bf16 *__restrict d, const bf16 *__restrict s, int n) {
    for (int i = 0; i < n / VEC; i++) aie::store_v(d + i * VEC, aie::load_v<VEC>(s + i * VEC));
}

#endif
