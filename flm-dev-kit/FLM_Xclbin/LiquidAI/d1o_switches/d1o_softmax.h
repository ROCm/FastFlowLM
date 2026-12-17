// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// d1o_softmax.h : the online softmax of the d1-omni-600M attention in log2 units (attn_prep.py puts it in this build's
// copy of VisionAttention/kernel/attention and calls it from core_attention_flow_no_q_repeat).
//
// q is scaled by scale * log2e (two bf16 terms, fp32 sum), so the scores are log2 of the unnormalised probabilities and
// P = 2^(s - m) needs no multiply. aie::exp2 is linear between integers, y = 2^n (1 + f). For P and l the correction is
// c(mb) = 6.25 - mb (3 - mb), mb = 1 + f, which is 2^f / (1 + f) up to a constant to 0.54%; the constant scales P and l
// alike, so it cancels in O / l. 3 - mb = 2 - f is exact from the mantissa bits. exp_old, the rescale of the earlier
// blocks, multiplies sums that already carry the constant, so it gets the unit-normalised form 1 + k (mb - 1)(2 - mb).
// The P loop takes its input and output as two restrict pointers (the same buffer) so that the loads of later blocks can
// be scheduled ahead of this block's store: it pipelines at about 20 cycles per 8 x 8 block.
#pragma once
#include <aie_api/aie.hpp>

template <int m, int k>
void d1o_q_scale(bfloat16* __restrict q, float scale)
{
    constexpr int N = 64;
    const float sl = scale * 1.4426950408889634f;
    const bfloat16 c1 = (bfloat16)sl;
    const bfloat16 c2 = (bfloat16)(sl - (float)c1);
    for (int i = 0; i < m * k; i += N) {
        aie::vector<bfloat16, N> v = aie::load_v<N>(q + i);
        aie::accum<accfloat, N> a = aie::mul(v, c1);
        a = aie::mac(a, v, c2);
        aie::store_v(q + i, a.template to_vector<bfloat16>());
    }
}

// y c(mb), c up to a constant
template <int N>
inline aie::accum<accfloat, N> d1o_exp2_corr(aie::vector<bfloat16, N> y)
{
    aie::vector<int16, N> fb = aie::bit_and(y.template cast_to<int16>(), aie::broadcast<int16, N>((int16)0x007F));
    aie::vector<bfloat16, N> mb = aie::bit_or(fb, aie::broadcast<int16, N>((int16)0x3F80)).template cast_to<bfloat16>();
    aie::vector<bfloat16, N> m3 = aie::sub(aie::broadcast<int16, N>((int16)0x4000), fb).template cast_to<bfloat16>();
    aie::vector<bfloat16, N> ym = aie::mul(y, mb).template to_vector<bfloat16>();
    aie::accum<accfloat, N> yc = aie::mul(y, (bfloat16)6.25f);
    return aie::msc(yc, ym, m3);
}

// exp_old = 2^(m_old - m_new), the difference in fp32 (clamped at -126: m_old starts at -max), unit-normalised
template <int N>
inline aie::vector<bfloat16, N> d1o_exp_old(aie::vector<bfloat16, N> m_old, aie::vector<bfloat16, N> m_new)
{
    constexpr float K = 0.2355f;
    aie::accum<accfloat, N> a(m_old);
    a = aie::sub(a, aie::accum<accfloat, N>(m_new));
    aie::vector<float, N> d = aie::max(a.template to_vector<float>(), aie::broadcast<float, N>(-126.0f));
    aie::vector<bfloat16, N> y = aie::exp2<bfloat16>(d);
    aie::vector<bfloat16, N> mb = aie::bit_or(aie::bit_and(y.template cast_to<int16>(), aie::broadcast<int16, N>((int16)0x007F)),
                                              aie::broadcast<int16, N>((int16)0x3F80)).template cast_to<bfloat16>();
    // c = 1 + k (mb - 1)(2 - mb) = (1 + 2k) + mb (k mb - 3k)
    aie::accum<accfloat, N> h_acc(aie::broadcast<float, N>(-3.0f * K));
    aie::vector<bfloat16, N> h = aie::mac(h_acc, mb, (bfloat16)K).template to_vector<bfloat16>();
    aie::accum<accfloat, N> c_acc(aie::broadcast<float, N>(1.0f + 2.0f * K));
    aie::vector<bfloat16, N> c = aie::mac(c_acc, h, mb).template to_vector<bfloat16>();
    return aie::mul(y, c).template to_vector<bfloat16>();
}

template <int size>
void d1o_exp_diff(const bfloat16* __restrict m_old, const bfloat16* __restrict m_new, bfloat16* __restrict out)
{
    constexpr int N = 32;
    for (int i = 0; i < size; i += N)
        aie::store_v(out + i, d1o_exp_old<N>(aie::load_v<N>(m_old + i), aie::load_v<N>(m_new + i)));
}

// P = 2^(s - m_new) (S: m x k in r x t blocks, row block major; P may be S) and l += row sums of P
template <int m, int k, int r, int t>
void d1o_pij(const bfloat16* __restrict S, bfloat16* __restrict P, const bfloat16* __restrict m_new, float* __restrict l)
{
    constexpr int N = r * t;
    static_assert(r <= 16);
    for (int i = 0; i < m; i += r) {
        aie::vector<bfloat16, N> mv;
        for (int q = 0; q < r; q++) mv.insert(q, aie::broadcast<bfloat16, t>(m_new[i + q]));
        const aie::accum<accfloat, N> nm = aie::neg(aie::accum<accfloat, N>(mv));
        const aie::vector<bfloat16, N> one = aie::broadcast<bfloat16, N>(1.0f);
        const aie::vector<bfloat16, N> lo = aie::sub(mv, aie::broadcast<bfloat16, N>(126.0f));
        aie::accum<accfloat, N> sum = aie::zeros<accfloat, N>();
        const bfloat16* __restrict p = S + i * k;
        bfloat16* __restrict o = P + i * k;
        AIE_LOOP_RANGE(k / t, k / t)
        for (int j = 0; j < k / t; j++) {
            aie::vector<bfloat16, N> s = aie::max(aie::load_v<N>(p), lo);
            p += N;
            aie::accum<accfloat, N> a = aie::mac(nm, s, one);
            aie::accum<accfloat, N> yc = d1o_exp2_corr<N>(aie::exp2<bfloat16>(a.template to_vector<float>()));
            sum = aie::add(sum, yc);
            aie::store_v(o, yc.template to_vector<bfloat16>());
            o += N;
        }
        // row sums, added to l as one vector (scalar fp32 adds are soft-float)
        alignas(aie::vector_decl_align) float rs[N];
        aie::store_v(rs, sum.template to_vector<float>());
        alignas(aie::vector_decl_align) float rv[16] = {};
        for (int q = 0; q < r; q++) rv[q] = aie::reduce_add(aie::load_v<t>(rs + q * t));
        alignas(aie::vector_decl_align) float lt[16] = {};
        for (int q = 0; q < r; q++) lt[q] = l[i + q];
        aie::accum<accfloat, 16> la(aie::load_v<16>(lt));
        aie::store_v(lt, aie::add(la, aie::load_v<16>(rv)).template to_vector<float>());
        for (int q = 0; q < r; q++) l[i + q] = lt[q];
    }
}
