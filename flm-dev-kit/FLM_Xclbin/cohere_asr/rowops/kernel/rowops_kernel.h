// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ROWOPS_KERNEL_H
#define ROWOPS_KERNEL_H
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>

constexpr int CH = 192;    // channels per core
constexpr int TAPS = 9;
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

/// g = rbf(a * sigmoid(b)) over CH channels
inline void glu_row(bf16 *__restrict g, const bf16 *__restrict a, const bf16 *__restrict b, int skip) {
    for (int i = 0; i < CH / VEC; i++) {
        if (skip & 1) { aie::store_v(g + i * VEC, aie::load_v<VEC>(a + i * VEC)); continue; }
        const aie::vector<float, VEC> s = sigmoid_f32(aie::load_v<VEC>(b + i * VEC));
        const aie::accum<accfloat, VEC> r = aie::mul(s, to_f32(aie::load_v<VEC>(a + i * VEC)));
        aie::store_v(g + i * VEC, r.template to_vector<bf16>());
    }
}

inline void zero_row(bf16 *__restrict g) {
    const aie::vector<bf16, VEC> z = aie::zeros<bf16, VEC>();
    for (int i = 0; i < CH / VEC; i++) aie::store_v(g + i * VEC, z);
}

/// One output row from the ring of TAPS rows whose newest is slot p: tap k meets the row TAPS - 1 - k slots back.
inline void conv_row(bf16 *__restrict y, const bf16 *__restrict ring, int p, const bf16 *__restrict taps,
                     const bf16 *__restrict bias, const float *__restrict bn_a, const float *__restrict bn_b, int skip) {
    const bf16* x[TAPS];
    int s = p;
    for (int k = 0; k < TAPS; k++) {
        s = s == TAPS - 1 ? 0 : s + 1;   // slot p + 1 holds the oldest row
        x[k] = ring + s * CH;
    }
    for (int i = 0; i < CH / VEC; i++) {
        aie::accum<accfloat, VEC> acc = aie::mul(aie::load_v<VEC>(x[0] + i * VEC), aie::load_v<VEC>(taps + i * VEC));
        for (int k = 1; k < TAPS; k++)
            acc = aie::mac(acc, aie::load_v<VEC>(x[k] + i * VEC), aie::load_v<VEC>(taps + k * 4 * CH + i * VEC));
        acc = aie::add(acc, aie::load_v<VEC>(bias + i * VEC));
        const aie::vector<bf16, VEC> c = acc.template to_vector<bf16>();
        // BatchNorm: rbf(c * a + b) with fp32 a, b
        aie::accum<accfloat, VEC> v = aie::mul(to_f32(c), aie::load_v<VEC>(bn_a + i * VEC));
        aie::accum<accfloat, VEC> shift;
        shift.from_vector(aie::load_v<VEC>(bn_b + i * VEC));
        v = aie::add(v, shift);
        const aie::vector<bf16, VEC> vb = (skip & 2) ? c : v.template to_vector<bf16>();
        if (skip & 4) { aie::store_v(y + i * VEC, vb); continue; }
        // SiLU
        const aie::accum<accfloat, VEC> r = aie::mul(sigmoid_f32(vb), to_f32(vb));
        aie::store_v(y + i * VEC, r.template to_vector<bf16>());
    }
}

// ---- gates (MODE_GATE) ----

/// y = rbf(rbf(g * sigmoid(g)) * u): the FFN's SwiGLU
inline void swiglu_row(bf16 *__restrict y, const bf16 *__restrict g, const bf16 *__restrict u) {
    for (int i = 0; i < CH / VEC; i++) {
        const aie::vector<bf16, VEC> gv = aie::load_v<VEC>(g + i * VEC);
        const aie::accum<accfloat, VEC> h = aie::mul(sigmoid_f32(gv), to_f32(gv));
        const aie::accum<accfloat, VEC> r = aie::mul(h.template to_vector<bf16>(), aie::load_v<VEC>(u + i * VEC));
        aie::store_v(y + i * VEC, r.template to_vector<bf16>());
    }
}

/// y = rbf(a * sigmoid(a))
inline void silu_row(bf16 *__restrict y, const bf16 *__restrict a) {
    for (int i = 0; i < CH / VEC; i++) {
        const aie::vector<bf16, VEC> av = aie::load_v<VEC>(a + i * VEC);
        const aie::accum<accfloat, VEC> r = aie::mul(sigmoid_f32(av), to_f32(av));
        aie::store_v(y + i * VEC, r.template to_vector<bf16>());
    }
}

// ---- RMSNorm pieces ----

/// 1 / sqrt(v) in fp32: the hardware invsqrt and one Newton step, r (1.5 - 0.5 v r r)
inline float rsqrt_f32(float v) {
    const float r = aie::invsqrt(v);
    return r * (1.5f - 0.5f * v * r * r);
}

/// r as three bf16 parts of 8 bits each, so that x * r is three exact native products
struct split3 {
    bf16 a, b, c;
    explicit split3(float r) {
        a = (bf16)r;
        const float e = r - (float)a;
        b = (bf16)e;
        c = (bf16)(e - (float)b);
    }
};

/// sum of x[i]^2 over n = VEC * k values, in fp32
template <int N>
inline float sum_squares(const bf16 *__restrict x) {
    aie::accum<accfloat, VEC> acc = aie::zeros<accfloat, VEC>();
    for (int i = 0; i < N / VEC; i++) {
        const aie::vector<bf16, VEC> v = aie::load_v<VEC>(x + i * VEC);
        acc = aie::mac(acc, v, v);
    }
    return aie::reduce_add(acc.template to_vector<float>());
}

/// y = rbf(rbf(x * r) * w) over N values (CohereAsrV2RMSNorm in bf16 once r = rsqrt(mean(x^2) + eps))
template <int N>
inline void norm_scale(bf16 *__restrict y, const bf16 *__restrict x, const bf16 *__restrict w, float r) {
    const split3 p(r);
    for (int i = 0; i < N / VEC; i++) {
        const aie::vector<bf16, VEC> v = aie::load_v<VEC>(x + i * VEC);
        aie::accum<accfloat, VEC> acc = aie::mul(v, p.a);
        acc = aie::mac(acc, v, p.b);
        acc = aie::mac(acc, v, p.c);
        const aie::accum<accfloat, VEC> o = aie::mul(acc.template to_vector<bf16>(), aie::load_v<VEC>(w + i * VEC));
        aie::store_v(y + i * VEC, o.template to_vector<bf16>());
    }
}

// ---- RoPE ----
constexpr int HD = 96;          // head_dim
constexpr int RV = 16;          // lanes of the RoPE vectors: a half head is 48

/// One head in place of y from x [HD]: y = rbf(rbf(x * cos) + rbf(rotate_half(x) * sin)), rotate_half(x) = [-x2, x1].
/// tab: [cos HD / 2 | sin HD / 2] of the row's position.
inline void rope_head(bf16 *__restrict y, const bf16 *__restrict x, const bf16 *__restrict tab) {
    for (int i = 0; i < HD / 2 / RV; i++) {
        const aie::vector<bf16, RV> x1 = aie::load_v<RV>(x + i * RV), x2 = aie::load_v<RV>(x + HD / 2 + i * RV);
        const aie::vector<bf16, RV> c = aie::load_v<RV>(tab + i * RV), s = aie::load_v<RV>(tab + HD / 2 + i * RV);
        const aie::accum<accfloat, RV> x1c = aie::mul(x1, c), x2s = aie::mul(x2, s), x2c = aie::mul(x2, c), x1s = aie::mul(x1, s);
        aie::accum<accfloat, RV> a, b;
        a.from_vector(x1c.template to_vector<bf16>());
        b.from_vector(x2s.template to_vector<bf16>());
        aie::store_v(y + i * RV, aie::sub(a, b).template to_vector<bf16>());
        a.from_vector(x2c.template to_vector<bf16>());
        b.from_vector(x1s.template to_vector<bf16>());
        aie::store_v(y + HD / 2 + i * RV, aie::add(a, b).template to_vector<bf16>());
    }
}

inline void copy_row(bf16 *__restrict y, const bf16 *__restrict x) {
    for (int i = 0; i < CH / VEC; i++) aie::store_v(y + i * VEC, aie::load_v<VEC>(x + i * VEC));
}

#endif
