// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q1_CORE_H__
#define __Q1_CORE_H__
#include "aie_kernel_utils.h"
#include "model_spec.h"
#include "aie_array_layout.h"
#include "bf16_limb_math.hpp"

/// @brief y += W x for one Q1_0 block (q10_block_t), x bf16 / y float32.
///
/// Same four calls as q4_core.h / q8_core.h. The sign bits pick +1 or -1 per lane,
/// times a broadcast of 4 x values, into fp32 accumulators. Each 128-column sum then
/// meets the exact fp16 scale d as two bf16 parts (d = hi + lo), with the sum split
/// into three bf16 parts. Layout and tricks: Plans/bonsai_8b/tasks/S2/notes.md.

#if QUANT_TYPE == __Q1_0__

static constexpr int Q1_GROUP  = 128;
static constexpr int Q1_ROWS   = Q4NX_ROW_BLOCK_SIZE;
static constexpr int Q1_QUADS  = Q1_GROUP / 4;

static_assert(Q1_ROWS == 32, "one uint32 of sign bits per 8 rows x 4 columns");
static_assert(Q4NX_COL_BLOCK_SIZE == 2 * Q1_GROUP, "a block is two 128-column groups");

struct qmm_accum_t {
    aie::accum<accfloat, Q1_ROWS> c;
};

inline void _QMM_zero(qmm_accum_t & acc, float *) {
    acc.c.from_vector(aie::zeros<bf16, Q1_ROWS>());
}

inline void _QMM_finalize(float * c, const qmm_accum_t & acc) {
    aie::store_v(c, acc.c.template to_vector<float>());
}

/// fp16 bit patterns of 32 rows -> d = hi + lo, both exact in bf16; exponent field 0 (zero, subnormal) -> 0
inline void q1_scale_parts(const uint16 * s, aie::vector<bf16, Q1_ROWS> & hi, aie::vector<bf16, Q1_ROWS> & lo) {
    aie::vector<int16, Q1_ROWS> h = aie::load_v<Q1_ROWS>((const int16 *)s);
    aie::vector<int16, Q1_ROWS> sign = aie::bit_and((int16)-32768, h);
    aie::vector<int16, Q1_ROWS> em = aie::downshift(aie::bit_and((int16)0x7ff8, h), 3);
    aie::vector<int16, Q1_ROWS> e7 = aie::bit_and((int16)0x0f80, em);
    aie::vector<int16, Q1_ROWS> m3 = aie::bit_and((int16)7, h);

    aie::vector<int16, Q1_ROWS> hi_bits   = aie::bit_or(sign, aie::add(em, (int16)(112 << 7)));
    aie::vector<int16, Q1_ROWS> base_bits = aie::bit_or(sign, aie::add(e7, (int16)(109 << 7)));
    aie::vector<int16, Q1_ROWS> a_bits    = aie::bit_or(base_bits, m3);

    aie::vector<int16, Q1_ROWS> keep = aie::neg(aie::min(e7, (int16)1));

    hi = aie::bit_and(hi_bits, keep).template cast_to<bf16>();
    aie::accum<accfloat, Q1_ROWS> r;
    r.from_vector(a_bits.template cast_to<bf16>());
    r = aie::msc(r, base_bits.template cast_to<bf16>(), bf16_limb::ones<Q1_ROWS>());
    lo = aie::bit_and(r.template to_vector<bf16>().template cast_to<int16>(), keep).template cast_to<bf16>();
}

/// lane 4 i + j of lo / hi is row 8 q + i (q = 0..1 / 2..3), column phase j -> one sum per row, in row order
inline aie::accum<accfloat, Q1_ROWS> q1_fold(
    const aie::accum<accfloat, 2 * Q1_ROWS> & lo, const aie::accum<accfloat, 2 * Q1_ROWS> & hi
) {
    aie::vector<float, 2 * Q1_ROWS> vl = lo.template to_vector<float>();
    aie::vector<float, 2 * Q1_ROWS> vh = hi.template to_vector<float>();
    auto [e01, o01] = aie::interleave_unzip(vl.template extract<Q1_ROWS>(0), vl.template extract<Q1_ROWS>(1), 1);
    auto [e23, o23] = aie::interleave_unzip(vh.template extract<Q1_ROWS>(0), vh.template extract<Q1_ROWS>(1), 1);
    aie::accum<accfloat, Q1_ROWS> s01, s23;
    s01.from_vector(e01);
    s01 = aie::add(s01, o01);
    s23.from_vector(e23);
    s23 = aie::add(s23, o23);
    auto [e, o] = aie::interleave_unzip(s01.template to_vector<float>(), s23.template to_vector<float>(), 1);
    aie::accum<accfloat, Q1_ROWS> t;
    t.from_vector(e);
    return aie::add(t, o);
}

/// c += t * (hi + lo), t split into three bf16 parts; the dropped l2 * lo is below fp32
inline aie::accum<accfloat, Q1_ROWS> q1_scale_mac(
    aie::accum<accfloat, Q1_ROWS> c, const aie::accum<accfloat, Q1_ROWS> & t, const uint16 * scales
) {
    aie::vector<bf16, Q1_ROWS> d_hi, d_lo;
    q1_scale_parts(scales, d_hi, d_lo);
    bf16_limb::limbs3<Q1_ROWS> tl = bf16_limb::split_f32_3(t.template to_vector<float>());
    c = aie::mac(c, tl.l2, d_hi);
    c = aie::mac(c, tl.l1, d_lo);
    c = aie::mac(c, tl.l1, d_hi);
    c = aie::mac(c, tl.l0, d_lo);
    c = aie::mac(c, tl.l0, d_hi);
    return c;
}

/// @param acc  the running row, updated in place
/// @param x    activations, bf16, N of them
/// @param w    the weight block
template <int M, int N>
void _QMM_x_bf16(
    qmm_accum_t & acc,
    float *,
    const bf16 * x,
    const QUANT_BLOCK * w,
    const bf16 *
) {
    static_assert(M == Q4NX_ROW_BLOCK_SIZE, "one call is one weight block");
    static_assert(N == Q4NX_COL_BLOCK_SIZE, "one call is one weight block");

    const aie::vector<bf16, Q1_ROWS> one  = aie::broadcast<bf16, Q1_ROWS>((bf16)1.0f);
    const aie::vector<bf16, Q1_ROWS> mone = aie::broadcast<bf16, Q1_ROWS>((bf16)-1.0f);

    // acc[q]: lanes 0-31 = group a (columns 0-127) rows 8q..8q+7, lanes 32-63 = group b, same rows
    aie::accum<accfloat, 2 * Q1_ROWS> acc0, acc1, acc2, acc3;
    acc0.from_vector(aie::zeros<bf16, 2 * Q1_ROWS>());
    acc1 = acc0; acc2 = acc0; acc3 = acc0;

    const v2int32 * pxa = (const v2int32 *)x;
    const v2int32 * pxb = (const v2int32 *)(x + Q1_GROUP);
    const uint32 * pb = w->bits;

    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(Q1_QUADS, Q1_QUADS)
    for (int p = 0; p < Q1_QUADS; p++) {
        aie::vector<bf16, Q1_ROWS> xa =
            aie::vector<int32, 16>(::shuffle_v2s32(*pxa, T64_4x2)).template cast_to<bf16>();
        aie::vector<bf16, Q1_ROWS> xb =
            aie::vector<int32, 16>(::shuffle_v2s32(*pxb, T64_4x2)).template cast_to<bf16>();
        pxa++;
        pxb++;
        aie::vector<bf16, 2 * Q1_ROWS> xab = aie::concat(xa, xb);
        acc0 = aie::mac(acc0, aie::concat(aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[0])),
                                          aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[4]))), xab);
        acc1 = aie::mac(acc1, aie::concat(aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[1])),
                                          aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[5]))), xab);
        acc2 = aie::mac(acc2, aie::concat(aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[2])),
                                          aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[6]))), xab);
        acc3 = aie::mac(acc3, aie::concat(aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[3])),
                                          aie::select(mone, one, aie::mask<Q1_ROWS>::from_uint32(pb[7]))), xab);
        pb += 8;
    }

    aie::vector<float, 2 * Q1_ROWS> v0 = acc0.template to_vector<float>();
    aie::vector<float, 2 * Q1_ROWS> v1 = acc1.template to_vector<float>();
    aie::vector<float, 2 * Q1_ROWS> v2 = acc2.template to_vector<float>();
    aie::vector<float, 2 * Q1_ROWS> v3 = acc3.template to_vector<float>();
    aie::accum<accfloat, 2 * Q1_ROWS> aL, aH, bL, bH;
    aL.from_vector(aie::concat(v0.template extract<Q1_ROWS>(0), v1.template extract<Q1_ROWS>(0)));
    aH.from_vector(aie::concat(v2.template extract<Q1_ROWS>(0), v3.template extract<Q1_ROWS>(0)));
    bL.from_vector(aie::concat(v0.template extract<Q1_ROWS>(1), v1.template extract<Q1_ROWS>(1)));
    bH.from_vector(aie::concat(v2.template extract<Q1_ROWS>(1), v3.template extract<Q1_ROWS>(1)));

    aie::accum<accfloat, Q1_ROWS> c = acc.c;
    c = q1_scale_mac(c, q1_fold(aL, aH), w->scales);
    c = q1_scale_mac(c, q1_fold(bL, bH), w->scales + Q1_ROWS);
    acc.c = c;
}

#endif // QUANT_TYPE == __Q1_0__

#endif // __Q1_CORE_H__
