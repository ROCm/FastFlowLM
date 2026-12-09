// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef DEC_ROWS_KERNEL_H
#define DEC_ROWS_KERNEL_H
#include <aie_api/aie.hpp>
#include "aie_kernel_utils.h"
#include <math.h>

constexpr int CH = 256;    // channels per core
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
// not inlined: its two users (the SwiGLU's sigmoid, the attention's weights) share one copy in the core's 16 KB of program
__attribute__((noinline)) static aie::vector<float, VEC> exp2_f32(const aie::accum<accfloat, VEC>& z) {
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
constexpr int HD = 128;         // head_dim

/// One head: y = rbf(rbf(x * cos) + rbf(rotate_half(x) * sin)), rotate_half(x) = [-x2, x1]. tab: [cos HD / 2 | sin HD / 2].
inline void rope_head(bf16 *__restrict y, const bf16 *__restrict x, const bf16 *__restrict tab) {
    for (int i = 0; i < HD / 2 / VEC; i++) {
        const aie::vector<bf16, VEC> x1 = aie::load_v<VEC>(x + i * VEC), x2 = aie::load_v<VEC>(x + HD / 2 + i * VEC);
        const aie::vector<bf16, VEC> c = aie::load_v<VEC>(tab + i * VEC), s = aie::load_v<VEC>(tab + HD / 2 + i * VEC);
        const aie::accum<accfloat, VEC> x1c = aie::mul(x1, c), x2s = aie::mul(x2, s), x2c = aie::mul(x2, c), x1s = aie::mul(x1, s);
        aie::accum<accfloat, VEC> a, b;
        a.from_vector(x1c.template to_vector<bf16>());
        b.from_vector(x2s.template to_vector<bf16>());
        aie::store_v(y + i * VEC, aie::sub(a, b).template to_vector<bf16>());
        a.from_vector(x2c.template to_vector<bf16>());
        b.from_vector(x1s.template to_vector<bf16>());
        aie::store_v(y + HD / 2 + i * VEC, aie::add(a, b).template to_vector<bf16>());
    }
}

template <int N>
inline void copy_n(bf16 *__restrict y, const bf16 *__restrict x) {
    for (int i = 0; i < N / VEC; i++) aie::store_v(y + i * VEC, aie::load_v<VEC>(x + i * VEC));
}

/// q . k over one head, fp32
inline float dot_head(const bf16 *__restrict q, const bf16 *__restrict k) {
    aie::accum<accfloat, VEC> acc = aie::mul(aie::load_v<VEC>(q), aie::load_v<VEC>(k));
    for (int i = 1; i < HD / VEC; i++) acc = aie::mac(acc, aie::load_v<VEC>(q + i * VEC), aie::load_v<VEC>(k + i * VEC));
    return aie::reduce_add(acc.template to_vector<float>());
}

/// y[HD] (fp32) += p * v
inline void axpy_head(float *__restrict y, const bf16 *__restrict v, bf16 p) {
    for (int i = 0; i < HD / VEC; i++) {
        aie::accum<accfloat, VEC> acc;
        acc.from_vector(aie::load_v<VEC>(y + i * VEC));
        acc = aie::mac(acc, aie::load_v<VEC>(v + i * VEC), p);
        aie::store_v(y + i * VEC, acc.template to_vector<float>());
    }
}

#endif
