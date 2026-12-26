// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

// new_m_local[i0 .. i0+3], each broadcast across a row of lk, as one 64-lane
// vector -- the row-wise subtrahend for a 4-row group of S.
static inline aie::vector<bf16, 64> _row_broadcast(bf16*__restrict new_m_local, int i0) {
    return aie::concat(aie::broadcast<bf16, lk>(*(new_m_local + i0 + 0)),
                       aie::broadcast<bf16, lk>(*(new_m_local + i0 + 1)),
                       aie::broadcast<bf16, lk>(*(new_m_local + i0 + 2)),
                       aie::broadcast<bf16, lk>(*(new_m_local + i0 + 3)));
}

// Reduce 8 rows x 8 fp32 partial sums (row-major in a 64-lane vector) to 8 row sums.
static inline aie::vector<float, 8> _reduce_8x8_rows(const aie::vector<float, 64> &sv) {
    aie::vector<float, 32> lo = sv.extract<32>(0);
    aie::vector<float, 32> hi = sv.extract<32>(1);
    aie::vector<float, 16> lo4 = aie::add(aie::filter_even(lo, 1), aie::filter_odd(lo, 1));
    aie::vector<float, 16> hi4 = aie::add(aie::filter_even(hi, 1), aie::filter_odd(hi, 1));
    aie::vector<float, 32> v32 = aie::concat(lo4, hi4);
    aie::vector<float, 16> v16 = aie::add(aie::filter_even(v32, 1), aie::filter_odd(v32, 1));
    return aie::add(aie::filter_even(v16, 1), aie::filter_odd(v16, 1));
}

// f = exp(s - max), then the 16x16 -> 8x8x4 shuffle that _attn_fv expects, in one pass.
// Accumulates exact fp32 row sums of f into l = c * l + sum(f) while the reordered blocks
// are still in registers, avoiding both the 2 KB reload of pS and MMUL/Ones overhead.
void apply_softmax_reorder_and_l(
    bf16*__restrict pS,
    bf16*__restrict new_m_local,
    float*__restrict l,
    bf16*__restrict c
){
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    aie::vector<float, 8> rsum0, rsum1;

    // h = 0 (rows 0..7) -> rsum0, h = 1 (rows 8..15) -> rsum1
    for (int h = 0; h < 2; h++){
        const aie::vector<bf16, 64> MB_A = _row_broadcast(new_m_local, 8 * h + 0);
        const aie::vector<bf16, 64> MB_B = _row_broadcast(new_m_local, 8 * h + 4);
        aie::accum<accfloat, 64> sum_acc(aie::zeros<bf16, 64>());

        bf16 *pS1 = pS + h * 128;
        // Use msc(mul(X, 1), MB, 1) instead of sub(X, MB) so MB stays in a bf16 y-reg
        // (zero hoisted dm conversions -> <= 3 dm regs live, zero stack spills) while
        // producing bit-identical fp32 differences (no overflow on -0x1.FEp127f).
        auto sub_exp2 = [&](const aie::vector<bf16, 64> &x, const aie::vector<bf16, 64> &mb) {
            aie::vector<bf16, 64> diff = aie::msc(aie::mul(x, ones), mb, ones).template to_vector<bf16>();
            return aie::exp2<bf16>(aie::mul(diff, exp_scale).template to_vector<float>());
        };
#ifdef MUSE_ATTN_ONLY
        aie::vector<bf16, 64> A_cur = aie::load_v<64>(pS1);
        aie::vector<bf16, 64> B_cur = aie::load_v<64>(pS1 + 64);
        for (int b = 0; b < 3; b++)
        chess_prepare_for_pipelining chess_loop_range(3, 3) {
            aie::vector<bf16, 64> A = sub_exp2(A_cur, MB_A);
            A_cur = aie::load_v<64>(pS1 + 256);
            aie::vector<bf16, 64> B = sub_exp2(B_cur, MB_B);
            B_cur = aie::load_v<64>(pS1 + 320);

            aie::vector<bf16, 64> E0 = aie::concat(aie::filter_even(A, 8), aie::filter_even(B, 8));
            aie::vector<bf16, 64> E1 = aie::concat(aie::filter_odd(A, 8),  aie::filter_odd(B, 8));
            aie::store_v(pS1,      E0);
            aie::store_v(pS1 + 64, E1);
            sum_acc = aie::mac(sum_acc, E0, ones);
            sum_acc = aie::mac(sum_acc, E1, ones);
            pS1 += 256;
        }
        // Epilogue: block 3
        {
            aie::vector<bf16, 64> A = sub_exp2(A_cur, MB_A);
            aie::vector<bf16, 64> B = sub_exp2(B_cur, MB_B);

            aie::vector<bf16, 64> E0 = aie::concat(aie::filter_even(A, 8), aie::filter_even(B, 8));
            aie::vector<bf16, 64> E1 = aie::concat(aie::filter_odd(A, 8),  aie::filter_odd(B, 8));
            aie::store_v(pS1,      E0);
            aie::store_v(pS1 + 64, E1);
            sum_acc = aie::mac(sum_acc, E0, ones);
            sum_acc = aie::mac(sum_acc, E1, ones);
        }
#else
        for (int b = 0; b < 4; b++) {
            aie::vector<bf16, 64> A = sub_exp2(aie::load_v<64>(pS1),      MB_A);
            aie::vector<bf16, 64> B = sub_exp2(aie::load_v<64>(pS1 + 64), MB_B);

            aie::vector<bf16, 64> E0 = aie::concat(aie::filter_even(A, 8), aie::filter_even(B, 8));
            aie::vector<bf16, 64> E1 = aie::concat(aie::filter_odd(A, 8),  aie::filter_odd(B, 8));
            aie::store_v(pS1,      E0);
            aie::store_v(pS1 + 64, E1);
            sum_acc = aie::mac(sum_acc, E0, ones);
            sum_acc = aie::mac(sum_acc, E1, ones);
            pS1 += 256;
        }
#endif

        aie::vector<float, 8> rs = _reduce_8x8_rows(sum_acc.template to_vector<float>());
        if (h == 0) rsum0 = rs;
        else        rsum1 = rs;
    }

    // l = c * l + sum(f). c is bf16 (7 mantissa bits), so a 3-term bf16 split of fp32 l
    // gives full 24-bit fp32 accuracy in 3 macs instead of a 9-term fp32*fp32 emulation.
    aie::accum<accfloat, 16> sum;
    sum.from_vector(aie::concat(rsum0, rsum1));
    aie::accum<accfloat, 16> l_acc;
    l_acc.from_vector(aie::load_v<16>(l));
    const aie::vector<bf16, 16> c_v = aie::load_v<16>(c);
    const aie::vector<bf16, 16> l_hi = l_acc.template to_vector<bf16>();
    const aie::accum<accfloat, 16> l_r1 = aie::sub(l_acc, l_hi);
    const aie::vector<bf16, 16> l_mid = l_r1.template to_vector<bf16>();
    const aie::vector<bf16, 16> l_lo = aie::sub(l_r1, l_mid).template to_vector<bf16>();
    aie::accum<accfloat, 16> l_out = aie::mac(sum, l_hi, c_v);
    l_out = aie::mac(l_out, l_mid, c_v);
    l_out = aie::mac(l_out, l_lo, c_v);
    aie::store_v(l, l_out.template to_vector<float>());
}

// S is [query][key] row-major, and _attn_qk emits it four rows at a time.  Both
// the causal bound and the sliding window depend only on (key - query), so
// tabulate that offset for one 4-row x lk group: d_offset[p] = p % lk - p / lk.
// Row group g just shifts the row index by 4*g, so every group reuses this one
// table against thresholds moved by 4*g.
alignas(aie::vector_decl_align) int16 d_offset[64] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
    -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
    -2, -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13,
    -3, -2, -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12,
};

// Mask one 4-row group of S and fold it into the running elementwise max, with
// S still in registers from the mmul.  Keeps S[i][j] iff lo < (j - i) <= hi.
template <typename T_out>
static inline void _qk_mask_max(
    T_out *__restrict pS,
    T_out *__restrict pM,
    const aie::vector<int16, 64> &D,
    aie::vector<T_out, 64> S,
    int hi,
    int lo
){
    aie::mask<64> keep = aie::le(D, (int16)hi) & aie::gt(D, (int16)lo);
    S = aie::select((T_out)(-0x1.FEp127f), S, keep);
    aie::vector<T_out, 64> M = aie::load_v<64>(pM);
    aie::store_v(pM, aie::max(M, S));
    aie::store_v(pS, S);
}

// One 4-row x lk group of M reduced to 4 row maxima, held as 4 x 2 lanes so
// every intermediate stays at a native vector width.
static inline aie::vector<bf16, 8> _row_max_pairs(const bf16*__restrict pM) {
    aie::vector<bf16, 64> v0 = aie::load_v<64>(pM);
    aie::vector<bf16, 32> v1 = aie::max(aie::filter_even(v0, 8), aie::filter_odd(v0, 8));
    aie::vector<bf16, 16> v2 = aie::max(aie::filter_even(v1, 4), aie::filter_odd(v1, 4));
    return aie::max(aie::filter_even(v2, 2), aie::filter_odd(v2, 2));
}

// Row-wise max of the whole lq x lk block.  Four independent reduction trees
// instead of lq serial aie::reduce_max calls.
#ifdef MUSE_ATTN_ONLY
static inline aie::vector<bf16, lq> _block_row_max(const bf16*__restrict pM) {
#else
static __attribute__((noinline)) aie::vector<bf16, lq> _block_row_max(const bf16*__restrict pM) {
#endif
    aie::vector<bf16, 32> p = aie::concat(_row_max_pairs(pM),       _row_max_pairs(pM + 64),
                                          _row_max_pairs(pM + 128), _row_max_pairs(pM + 192));
    return aie::max(aie::filter_even(p, 1), aie::filter_odd(p, 1));
}

void calculate_c(bf16* c, bf16* prev_m_local, bf16* new_m_local) {
    // correct = exp(m_left - max), all lq rows in one pass
    aie::vector<bf16, lq> prev_m_vec = aie::load_v<lq>(prev_m_local);
    aie::vector<bf16, lq> new_m_vec = aie::load_v<lq>(new_m_local);
    aie::vector<bf16, lq> inner_correct = aie::sub(prev_m_vec, new_m_vec);
    aie::accum<accfloat, lq> correct_acc = aie::mul(inner_correct, exp_scale);
    aie::store_v(c, aie::exp2<bf16>(correct_acc.template to_vector<float>()));
}

void calculate_y(float*__restrict y, const bf16*__restrict c) {
    // calculate y
    for (int i = 0; i < lq / 8; i++) {
        // whole 8-row group unscaled -> nothing to do
        const aie::vector<bf16, 8> c8 = aie::load_v<8>(c + i * 8);
        if (aie::equal(c8, (bf16)1.0f))
            continue;
        const bool all_scaled = aie::eq(c8, (bf16)1.0f).empty();

        aie::vector<bf16, 8> c0 = aie::broadcast<bf16, 8>((bf16)c[i * 8]);
        aie::vector<bf16, 8> c1 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 1]);
        aie::vector<bf16, 8> c2 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 2]);
        aie::vector<bf16, 8> c3 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 3]);
        aie::vector<bf16, 8> c4 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 4]);
        aie::vector<bf16, 8> c5 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 5]);
        aie::vector<bf16, 8> c6 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 6]);
        aie::vector<bf16, 8> c7 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 7]);
        aie::vector<bf16, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

        auto scale_tile = [&](const aie::accum<accfloat, 64> &a) -> aie::accum<accfloat, 64> {
            aie::vector<bf16, 64> hi = a.template to_vector<bf16>();
            aie::vector<bf16, 64> lo = aie::sub(a, hi).template to_vector<bf16>();
            return aie::mac(aie::mul(hi, CORRECT), lo, CORRECT);
        };

        // 2-stage store-behind pipeline unrolled by 2: load tile j+1 (+128/+192),
        // scale tile j, and store tile j-1 (+0/+64) with zero register copies and
        // provably disjoint load/store offsets.
        float* pY = y + i * 8 * dh;
#ifdef MUSE_ATTN_ONLY
        if (all_scaled) {
            aie::accum<accfloat, 64> a0, a1;
            a0.from_vector(aie::load_v<64>(pY));
            a1.from_vector(aie::load_v<64>(pY + 64));
            aie::accum<accfloat, 64> out0 = scale_tile(a0);
            for (unsigned k = 0; k < (dh / 8 - 2) / 2; k++)
            chess_prepare_for_pipelining chess_loop_range(7, 7) {
                a0.from_vector(aie::load_v<64>(pY + 128));
                aie::accum<accfloat, 64> out1 = scale_tile(a1);
                aie::store_v(pY, out0.template to_vector<float>());

                a1.from_vector(aie::load_v<64>(pY + 192));
                out0 = scale_tile(a0);
                aie::store_v(pY + 64, out1.template to_vector<float>());
                pY += 128;
            }
            aie::store_v(pY, out0.template to_vector<float>());
            aie::accum<accfloat, 64> out1 = scale_tile(a1);
            aie::store_v(pY + 64, out1.template to_vector<float>());
        } else {
            // rows whose max did not move keep y as it is: the hi/lo split keeps
            // ~16 bits, and whether a row went through it must not depend on the other
            // rows of its group (they change with where a prompt chunk starts)
            const aie::mask<64> unscaled = aie::eq(CORRECT, (bf16)1.0f);
            aie::vector<float, 64> A_in = aie::load_v<64>(pY);
            for (unsigned j = 0; j < dh / 8 - 1; j++)
            chess_prepare_for_pipelining chess_loop_range(15, 15) {
                const aie::vector<float, 64> A_next = aie::load_v<64>(pY + 64);
                aie::accum<accfloat, 64> A_acc;
                A_acc.from_vector(A_in);
                aie::accum<accfloat, 64> A_out = scale_tile(A_acc);
                aie::store_v(pY, aie::select(A_out.template to_vector<float>(), A_in, unscaled));
                A_in = A_next;
                pY += 64;
            }
            {
                aie::accum<accfloat, 64> A_acc;
                A_acc.from_vector(A_in);
                aie::accum<accfloat, 64> A_out = scale_tile(A_acc);
                aie::store_v(pY, aie::select(A_out.template to_vector<float>(), A_in, unscaled));
            }
        }
#else
        (void)all_scaled;
        const aie::mask<64> unscaled = aie::eq(CORRECT, (bf16)1.0f);
        for (unsigned j = 0; j < dh / 8; j++) {
            const aie::vector<float, 64> A_in = aie::load_v<64>(pY);
            aie::accum<accfloat, 64> A_acc;
            A_acc.from_vector(A_in);
            aie::accum<accfloat, 64> A_out = scale_tile(A_acc);
            aie::store_v(pY, aie::select(A_out.template to_vector<float>(), A_in, unscaled));
            pY += 64;
        }
#endif
    }
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_fv(T_out *__restrict pY, T_in *__restrict pS, T_in *__restrict pV) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    // load S and reorder s from 16 x 16 to 8 x 8 x 4
    aie::vector<T_in, 64> S0 = aie::load_v<64>(pS);
    aie::vector<T_in, 64> S1 = aie::load_v<64>(pS + 64);
    aie::vector<T_in, 64> S2 = aie::load_v<64>(pS + 128);
    aie::vector<T_in, 64> S3 = aie::load_v<64>(pS + 192);

    T_out *__restrict pY1 = pY;
    T_out *__restrict pY2 = pY + colB * MMUL::size_C;

    for (unsigned j = 0; j < colB; j += 2)
    {
        T_in *__restrict pV1 = pV + j * MMUL::size_B * colA;
        T_in *__restrict pV2 = pV + (j + 1) * MMUL::size_B * colA;

        aie::vector<T_in, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;
        aie::vector<T_in, MMUL::size_B> V1 = aie::load_v<MMUL::size_B>(pV2);
        pV2 += MMUL::size_B;

        aie::vector<T_out, MMUL::size_C> acc_Y00 = aie::load_v<MMUL::size_C>(pY1);
        aie::vector<T_out, MMUL::size_C> acc_Y01 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C);
        aie::vector<T_out, MMUL::size_C> acc_Y10 = aie::load_v<MMUL::size_C>(pY2);
        aie::vector<T_out, MMUL::size_C> acc_Y11 = aie::load_v<MMUL::size_C>(pY2 + MMUL::size_C);

        MMUL Y00(acc_Y00);
        MMUL Y01(acc_Y01);
        MMUL Y10(acc_Y10);
        MMUL Y11(acc_Y11);

        Y00.mac(S0, V0);
        Y01.mac(S0, V1);
        Y10.mac(S2, V0);
        Y11.mac(S2, V1);

        V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;
        V1 = aie::load_v<MMUL::size_B>(pV2);
        pV2 += MMUL::size_B;

        Y00.mac(S1, V0);
        Y01.mac(S1, V1);
        Y10.mac(S3, V0);
        Y11.mac(S3, V1);

        aie::store_v(pY1, Y00.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y01.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY2, Y10.template to_vector<T_out>());
        pY2 += MMUL::size_C;
        aie::store_v(pY2, Y11.template to_vector<T_out>());
        pY2 += MMUL::size_C;
    }
}

// Row k of an 8x8 tile M repeated over all 8 rows (lane r*8+d = M[k][d]) for
// k = 0..7, each handed to f(k, row) as soon as it exists: three rounds of zips.
template <typename F>
static inline void _rows_x8(const aie::vector<bf16, 64> &M, F &&f) {
    const auto a = aie::interleave_zip(M, M, 8);                     // r0 r0 r1 r1 .. | r4 r4 ..
    for (int h = 0; h < 2; h++) {
        const aie::vector<bf16, 64> &A = h ? a.second : a.first;
        const auto b = aie::interleave_zip(A, A, 16);                // r0 x4 r1 x4 | r2 x4 r3 x4
        const auto c0 = aie::interleave_zip(b.first, b.first, 32);   // r0 x8 | r1 x8
        f(4 * h + 0, c0.first);
        f(4 * h + 1, c0.second);
        const auto c1 = aie::interleave_zip(b.second, b.second, 32);
        f(4 * h + 2, c1.first);
        f(4 * h + 3, c1.second);
    }
}

// y += P V for one 8x8 P tile, exactly (bf16 x bf16 into fp32). pY / pV point at
// the row tile's first dh tile / the key tile's first dh tile.
#ifdef MUSE_ATTN_ONLY
static inline void _fv_exact_tile(float *__restrict pY, const aie::vector<bf16, 64> &P, const bf16 *__restrict pV) {
#else
static __attribute__((noinline)) void _fv_exact_tile(float *__restrict pY, const aie::vector<bf16, 64> &P, const bf16 *__restrict pV) {
#endif
    // pk[k], lane r*8+d = P[r][k]: column k of P, each entry over its row's 8 lanes
    alignas(aie::vector_decl_align) bf16 pk[8 * 64];
    _rows_x8(aie::transpose(P, 8, 8), [&](int k, const aie::vector<bf16, 64> &R) {
        aie::store_v(pk + k * 64, aie::transpose(R, 8, 8));
    });
    for (int t = 0; t < dh / 8; t++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
        aie::accum<accfloat, 64> acc;
        acc.from_vector(aie::load_v<64>(pY + t * 64));
        _rows_x8(aie::load_v<64>(pV + t * 128), [&](int k, const aie::vector<bf16, 64> &Vk) {
            acc = aie::mac(acc, aie::load_v<64>(pk + k * 64), Vk);
        });
        aie::store_v(pY + t * 64, acc.template to_vector<float>());
    }
}

// _attn_fv for a 16-key sub-block (keys k0..k0+15) that holds the own 8-key group
// (keys r & ~7) of some of the 16 rows q0..q0+15. The emulated bf16 mmul shares one
// exponent per dh column across a V tile's 8 keys, so on its own group a row's
// result would depend on the V of keys after it -- real in a whole prompt, zero
// where a chunk or a cached prefix ends there. A row's own group goes through exact
// MACs instead and every other key tile through the mmul, as in _attn_fv: which
// one a row takes depends only on its position, so a prompt split anywhere, at any
// row alignment, sums every row the same way.
#ifdef MUSE_ATTN_ONLY
static inline void _attn_fv_own(float *__restrict pY, bf16 *__restrict pS, bf16 *__restrict pV, int q0, int k0) {
#else
static __attribute__((noinline)) void _attn_fv_own(float *__restrict pY, bf16 *__restrict pS, bf16 *__restrict pV, int q0, int k0) {
#endif
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;
    const aie::vector<bf16, 64> zero = aie::zeros<bf16, 64>();
    for (int h = 0; h < 2; h++) {
        float *__restrict pYh = pY + h * 8 * dh;
        for (int t = 0; t < 2; t++) {
            // lanes of the rows of tile h whose own group is key tile t
            uint64_t own = 0;
            for (int i = 0; i < 8; i++)
                if (((q0 + 8 * h + i) & ~7) == k0 + 8 * t) own |= 0xFFull << (8 * i);
            const aie::mask<64> own_m = aie::mask<64>::from_uint64(own);
            const aie::vector<bf16, 64> P = aie::load_v<64>(pS + (2 * h + t) * 64);
            const aie::vector<bf16, 64> Pm = aie::select(P, zero, own_m);
            // an all-zero tile (keys after every row) would only add zeros
            if (!aie::equal(Pm, zero)) {
                for (int d = 0; d < dh / 8; d++) {
                    MMUL Y(aie::load_v<64>(pYh + d * 64));
                    Y.mac(Pm, aie::load_v<64>(pV + d * 128 + t * 64));
                    aie::store_v(pYh + d * 64, Y.template to_vector<float>());
                }
            }
            if (own)
                _fv_exact_tile(pYh, aie::select(zero, P, own_m), pV + t * 64);
        }
    }
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_qk(T_out *__restrict pS, T_in *__restrict pQ, T_in *__restrict pK,
              T_out *__restrict pM, int l_base, int q_base, int k_base) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    // keep S[i][j] iff lo < (j - i) <= hi; (j - i) spans [-15, 15] over the tile
    int hi = q_base - k_base;
    int lo = l_base - k_base;
    if (hi < -15 || lo >= 15) {
        // no key in this block is visible to any query: skip the mmul entirely.
        // -inf (not zero) so the later exp2(s - m) still turns these into zeros.
        const aie::vector<T_out, 64> neg_inf = aie::broadcast<T_out, 64>((T_out)(-0x1.FEp127f));
        for (unsigned g = 0; g < rowA * colB; g++)
            aie::store_v(pS + g * 64, neg_inf);
        return;
    }
    hi = hi >  64 ?  64 : hi;   // clamp so hi/lo + 4*g stay in int16 range
    lo = lo < -64 ? -64 : lo;
    const aie::vector<int16, 64> D = aie::load_v<64>(d_offset);

    for (unsigned z = 0; z < rowA; z += 2){
        T_out *__restrict pS1 = pS + (z * colB + 0) * MMUL::size_C;
        T_out *__restrict pS2 = pS + ((z + 1) * colB + 0) * MMUL::size_C;

        for (unsigned j = 0; j < colB; j += 2){
            const T_in *__restrict pQ1 = pQ + (z * colA + 0) * MMUL::size_A;
            const T_in *__restrict pQ2 = pQ + ((z + 1) * colA + 0) * MMUL::size_A;
            const T_in *__restrict pK1 = pK + (0 * colB + j) * MMUL::size_B;
            const T_in *__restrict pK2 = pK + (0 * colB + (j + 1)) * MMUL::size_B;

            aie::vector<T_in, MMUL::size_A> Q0 = aie::load_v<MMUL::size_A>(pQ1);
            pQ1 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_A> Q1 = aie::load_v<MMUL::size_A>(pQ2);
            pQ2 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_B> K00 = aie::load_v<MMUL::size_B>(pK1);
            aie::vector<T_in, MMUL::size_B> K0 = aie::transpose(K00, 8, 8);
            pK1 += MMUL::size_B * colB;
            aie::vector<T_in, MMUL::size_B> K01 = aie::load_v<MMUL::size_B>(pK2);
            aie::vector<T_in, MMUL::size_B> K1 = aie::transpose(K01, 8, 8);
            pK2 += MMUL::size_B * colB;

            aie::vector<T_out, MMUL::size_C> acc_C00 = aie::zeros<T_out, MMUL::size_C>(); 
            aie::vector<T_out, MMUL::size_C> acc_C01 = aie::zeros<T_out, MMUL::size_C>();
            aie::vector<T_out, MMUL::size_C> acc_C10 = aie::zeros<T_out, MMUL::size_C>();
            aie::vector<T_out, MMUL::size_C> acc_C11 = aie::zeros<T_out, MMUL::size_C>();

            MMUL C00(acc_C00);
            MMUL C01(acc_C01);
            MMUL C10(acc_C10);
            MMUL C11(acc_C11);

            C00.mac(Q0, K0);
            C01.mac(Q0, K1);
            C10.mac(Q1, K0);
            C11.mac(Q1, K1);

            for (unsigned i = 1; i < colA; ++i){
                Q0 = aie::load_v<MMUL::size_A>(pQ1);
                pQ1 += MMUL::size_A;
                Q1 = aie::load_v<MMUL::size_A>(pQ2);
                pQ2 += MMUL::size_A;
                K00 = aie::load_v<MMUL::size_B>(pK1);
                K0 = aie::transpose(K00, 8, 8);
                pK1 += MMUL::size_B * colB;
                K01 = aie::load_v<MMUL::size_B>(pK2);
                K1 = aie::transpose(K01, 8, 8);
                pK2 += MMUL::size_B * colB;

                C00.mac(Q0, K0);
                C01.mac(Q0, K1);
                C10.mac(Q1, K0);
                C11.mac(Q1, K1);
            }
            auto mout0 = aie::interleave_zip(C00.template to_vector<T_out>(), C01.template to_vector<T_out>(), 8);
            auto mout1 = aie::interleave_zip(C10.template to_vector<T_out>(), C11.template to_vector<T_out>(), 8);

            auto mout2 = aie::mul(mout0.first, (T_out)scale).template to_vector<T_out>(0);
            auto mout3 = aie::mul(mout0.second, (T_out)scale).template to_vector<T_out>(0);
            auto mout4 = aie::mul(mout1.first, (T_out)scale).template to_vector<T_out>(0);
            auto mout5 = aie::mul(mout1.second, (T_out)scale).template to_vector<T_out>(0);

            const int g0 = z * 2;
            _qk_mask_max<T_out>(pS1, pM + (g0 + 0) * 64, D, mout2, hi + 4 * (g0 + 0), lo + 4 * (g0 + 0));
            pS1 += MMUL::size_C;
            _qk_mask_max<T_out>(pS1, pM + (g0 + 1) * 64, D, mout3, hi + 4 * (g0 + 1), lo + 4 * (g0 + 1));
            pS1 += MMUL::size_C;
            _qk_mask_max<T_out>(pS2, pM + (g0 + 2) * 64, D, mout4, hi + 4 * (g0 + 2), lo + 4 * (g0 + 2));
            pS2 += MMUL::size_C;
            _qk_mask_max<T_out>(pS2, pM + (g0 + 3) * 64, D, mout5, hi + 4 * (g0 + 3), lo + 4 * (g0 + 3));
            pS2 += MMUL::size_C;
        }
    }
}

static __attribute__((noinline)) void
pack_q_bfp16(uint8 *__restrict pQ_bfp, const bf16 *__restrict pQ) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)pQ_bfp);
    const bf16 s = (bf16)scale;
    for (int i = 0; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
        wo << ::to_v64bfp16ebs8(aie::mul(aie::load_v<64>(pQ + i * 64), s));
        wo << ::to_v64bfp16ebs8(aie::mul(aie::load_v<64>(pQ + (16 + i) * 64), s));
    }
}

static __attribute__((noinline)) void
pack_k_bfp16_inplace(bf16 *pK) {
    // 4 tiles per iteration: read 512 B before writing 288 B so reads are always ahead
    // of writes and Peano can pipeline the 4 loads and 4 stores without aliasing stalls.
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)pK);
    const bf16 *src = pK;
    for (int m = 0; m < 8; m++)
    chess_prepare_for_pipelining chess_loop_range(8, 8) {
        aie::accum<accfloat, 64> a0(aie::load_v<64>(src));
        aie::accum<accfloat, 64> a1(aie::load_v<64>(src + 64));
        aie::accum<accfloat, 64> a2(aie::load_v<64>(src + 128));
        aie::accum<accfloat, 64> a3(aie::load_v<64>(src + 192));
        src += 256;
        wo << ::to_v64bfp16ebs8(a0);
        wo << ::to_v64bfp16ebs8(a1);
        wo << ::to_v64bfp16ebs8(a2);
        wo << ::to_v64bfp16ebs8(a3);
    }
}

static __attribute__((noinline)) void
_attn_qk_bfp16(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK,
               bf16 *__restrict pM, int hi, int lo) {
    hi = hi >  64 ?  64 : hi;
    lo = lo < -64 ? -64 : lo;
    const aie::vector<int16, 64> D = aie::load_v<64>(d_offset);

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qst((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> kst((const bfp16ebs8 *)pK);
    v64bfp16ebs8 q0 = qst.pop();
    v64bfp16ebs8 q1 = qst.pop();
    v64bfp16ebs8 k0 = kst.pop();
    v64bfp16ebs8 k1 = kst.pop();
    v64accfloat c00 = ::mul_8x8_8x8T(q0, k0);
    v64accfloat c01 = ::mul_8x8_8x8T(q0, k1);
    v64accfloat c10 = ::mul_8x8_8x8T(q1, k0);
    v64accfloat c11 = ::mul_8x8_8x8T(q1, k1);
    for (int i = 1; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(15, 15) {
        q0 = qst.pop();
        q1 = qst.pop();
        k0 = kst.pop();
        k1 = kst.pop();
        c00 = ::mac_8x8_8x8T(q0, k0, c00);
        c01 = ::mac_8x8_8x8T(q0, k1, c01);
        c10 = ::mac_8x8_8x8T(q1, k0, c10);
        c11 = ::mac_8x8_8x8T(q1, k1, c11);
    }
    aie::accum<accfloat, 64> a00(c00), a01(c01), a10(c10), a11(c11);
    auto mout0 = aie::interleave_zip(a00.template to_vector<bf16>(), a01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(a10.template to_vector<bf16>(), a11.template to_vector<bf16>(), 8);
    _qk_mask_max<bf16>(pS,       pM,       D, mout0.first,  hi,      lo);
    _qk_mask_max<bf16>(pS + 64,  pM + 64,  D, mout0.second, hi + 4,  lo + 4);
    _qk_mask_max<bf16>(pS + 128, pM + 128, D, mout1.first,  hi + 8,  lo + 8);
    _qk_mask_max<bf16>(pS + 192, pM + 192, D, mout1.second, hi + 12, lo + 12);
}

#ifdef D1_SET_MASK
static __attribute__((noinline)) void
_attn_qk_bfp16_unmasked(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK,
                        bf16 *__restrict pM) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qst((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> kst((const bfp16ebs8 *)pK);
    v64bfp16ebs8 q0 = qst.pop();
    v64bfp16ebs8 q1 = qst.pop();
    v64bfp16ebs8 k0 = kst.pop();
    v64bfp16ebs8 k1 = kst.pop();
    v64accfloat c00 = ::mul_8x8_8x8T(q0, k0);
    v64accfloat c01 = ::mul_8x8_8x8T(q0, k1);
    v64accfloat c10 = ::mul_8x8_8x8T(q1, k0);
    v64accfloat c11 = ::mul_8x8_8x8T(q1, k1);
    for (int i = 1; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(15, 15) {
        q0 = qst.pop();
        q1 = qst.pop();
        k0 = kst.pop();
        k1 = kst.pop();
        c00 = ::mac_8x8_8x8T(q0, k0, c00);
        c01 = ::mac_8x8_8x8T(q0, k1, c01);
        c10 = ::mac_8x8_8x8T(q1, k0, c10);
        c11 = ::mac_8x8_8x8T(q1, k1, c11);
    }
    aie::accum<accfloat, 64> a00(c00), a01(c01), a10(c10), a11(c11);
    auto mout0 = aie::interleave_zip(a00.template to_vector<bf16>(), a01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(a10.template to_vector<bf16>(), a11.template to_vector<bf16>(), 8);
    aie::store_v(pS,       mout0.first);  aie::store_v(pM,       aie::max(aie::load_v<64>(pM),       mout0.first));
    aie::store_v(pS + 64,  mout0.second); aie::store_v(pM + 64,  aie::max(aie::load_v<64>(pM + 64),  mout0.second));
    aie::store_v(pS + 128, mout1.first);  aie::store_v(pM + 128, aie::max(aie::load_v<64>(pM + 128), mout1.first));
    aie::store_v(pS + 192, mout1.second); aie::store_v(pM + 192, aie::max(aie::load_v<64>(pM + 192), mout1.second));
}

static inline __attribute__((always_inline)) void
_qk_set_mask_max_4(bf16 *__restrict pS, bf16 *__restrict pM,
                   const aie::vector<bf16, 64> &v,
                   const aie::vector<int, 16> &key_vec, const aie::mask<16> &in_state,
                   const int *lo4, const int *hi4) {
    const bf16 neg_inf = bf16(-0x1.FEp127f);
    aie::vector<bf16, 16> r0 = v.extract<16>(0), r1 = v.extract<16>(1),
                          r2 = v.extract<16>(2), r3 = v.extract<16>(3);
    auto mrow = [&](const aie::vector<bf16, 16> &r, int lo_v, int hi_v) {
        aie::mask<16> valid = aie::lt(key_vec, aie::broadcast<int, 16>(hi_v)) &
                              (in_state | aie::ge(key_vec, aie::broadcast<int, 16>(lo_v)));
        return aie::select(neg_inf, r, valid);
    };
    aie::vector<bf16, 64> s = aie::concat(mrow(r0, lo4[0], hi4[0]), mrow(r1, lo4[1], hi4[1]),
                                          mrow(r2, lo4[2], hi4[2]), mrow(r3, lo4[3], hi4[3]));
    aie::store_v(pS, s);
    aie::store_v(pM, aie::max(aie::load_v<64>(pM), s));
}

static __attribute__((noinline)) void
_attn_qk_bfp16_set(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK,
                   bf16 *__restrict pM, int k_cur, int set_S, const int *lo, const int *hi) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qst((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> kst((const bfp16ebs8 *)pK);
    v64bfp16ebs8 q0 = qst.pop();
    v64bfp16ebs8 q1 = qst.pop();
    v64bfp16ebs8 k0 = kst.pop();
    v64bfp16ebs8 k1 = kst.pop();
    v64accfloat c00 = ::mul_8x8_8x8T(q0, k0);
    v64accfloat c01 = ::mul_8x8_8x8T(q0, k1);
    v64accfloat c10 = ::mul_8x8_8x8T(q1, k0);
    v64accfloat c11 = ::mul_8x8_8x8T(q1, k1);
    for (int i = 1; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(15, 15) {
        q0 = qst.pop();
        q1 = qst.pop();
        k0 = kst.pop();
        k1 = kst.pop();
        c00 = ::mac_8x8_8x8T(q0, k0, c00);
        c01 = ::mac_8x8_8x8T(q0, k1, c01);
        c10 = ::mac_8x8_8x8T(q1, k0, c10);
        c11 = ::mac_8x8_8x8T(q1, k1, c11);
    }
    aie::accum<accfloat, 64> a00(c00), a01(c01), a10(c10), a11(c11);
    auto mout0 = aie::interleave_zip(a00.template to_vector<bf16>(), a01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(a10.template to_vector<bf16>(), a11.template to_vector<bf16>(), 8);
    alignas(aie::vector_decl_align) int idx_buf[16];
    for (int z = 0; z < 16; z++) idx_buf[z] = z;
    const aie::vector<int, 16> key_vec = aie::add(aie::broadcast<int, 16>(k_cur), aie::load_v<16>(idx_buf));
    const aie::mask<16> in_state = aie::lt(key_vec, aie::broadcast<int, 16>(set_S));
    _qk_set_mask_max_4(pS,       pM,       mout0.first,  key_vec, in_state, lo + 0,  hi + 0);
    _qk_set_mask_max_4(pS + 64,  pM + 64,  mout0.second, key_vec, in_state, lo + 4,  hi + 4);
    _qk_set_mask_max_4(pS + 128, pM + 128, mout1.first,  key_vec, in_state, lo + 8,  hi + 8);
    _qk_set_mask_max_4(pS + 192, pM + 192, mout1.second, key_vec, in_state, lo + 12, hi + 12);
}
#endif

static __attribute__((noinline)) void
pack_v_bfp16_inplace(bf16 *pV) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)pV);
    const bf16 *src = pV;
    for (int m = 0; m < 8; m++)
    chess_prepare_for_pipelining chess_loop_range(8, 8) {
        aie::vector<bf16, 64> v0 = aie::load_v<64>(src);
        aie::vector<bf16, 64> v1 = aie::load_v<64>(src + 64);
        aie::vector<bf16, 64> v2 = aie::load_v<64>(src + 128);
        aie::vector<bf16, 64> v3 = aie::load_v<64>(src + 192);
        src += 256;
        aie::accum<accfloat, 64> a0(aie::transpose(v0, 8, 8));
        aie::accum<accfloat, 64> a1(aie::transpose(v1, 8, 8));
        aie::accum<accfloat, 64> a2(aie::transpose(v2, 8, 8));
        aie::accum<accfloat, 64> a3(aie::transpose(v3, 8, 8));
        wo << ::to_v64bfp16ebs8(a0);
        wo << ::to_v64bfp16ebs8(a1);
        wo << ::to_v64bfp16ebs8(a2);
        wo << ::to_v64bfp16ebs8(a3);
    }
}

static __attribute__((noinline)) void
_attn_fv_bfp16_impl(float *__restrict pY1, float *__restrict pY2,
                    const bf16 *__restrict pS, const uint8 *__restrict pV) {
    v64bfp16ebs8 S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    v64bfp16ebs8 S1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 64)));
    v64bfp16ebs8 S2 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 128)));
    v64bfp16ebs8 S3 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 192)));

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vst((const bfp16ebs8 *)pV);

    // In-place V-reload store-behind pipeline with advancing read/write pointers.
    float *__restrict pY1_w = pY1;
    float *__restrict pY2_w = pY2;
    float *__restrict pY1_r = pY1;
    float *__restrict pY2_r = pY2;
    v64bfp16ebs8 V0 = vst.pop();
    v64bfp16ebs8 V1 = vst.pop();
    aie::accum<accfloat, 64> a0, a1;
    a0.from_vector(aie::load_v<64>(pY1_r)); pY1_r += 64;
    a1.from_vector(aie::load_v<64>(pY2_r)); pY2_r += 64;
    v64accfloat c0 = ::mac_8x8_8x8T(S0, V0, a0);
    v64accfloat c1 = ::mac_8x8_8x8T(S2, V0, a1);
    V0 = vst.pop();
    c0 = ::mac_8x8_8x8T(S1, V1, c0);
    c1 = ::mac_8x8_8x8T(S3, V1, c1);
    V1 = vst.pop();
    a0.from_vector(aie::load_v<64>(pY1_r)); pY1_r += 64;
    a1.from_vector(aie::load_v<64>(pY2_r)); pY2_r += 64;

    for (unsigned k = 1; k < dh / 8 - 1; k++)
    chess_prepare_for_pipelining chess_loop_range(14, 14) {
        v64accfloat t0 = ::mac_8x8_8x8T(S0, V0, a0);
        v64accfloat t1 = ::mac_8x8_8x8T(S2, V0, a1);
        V0 = vst.pop();
        aie::store_v(pY1_w, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pY1_w += 64;
        a0.from_vector(aie::load_v<64>(pY1_r)); pY1_r += 64;
        aie::store_v(pY2_w, aie::accum<accfloat, 64>(c1).template to_vector<float>()); pY2_w += 64;
        a1.from_vector(aie::load_v<64>(pY2_r)); pY2_r += 64;
        c0 = ::mac_8x8_8x8T(S1, V1, t0);
        c1 = ::mac_8x8_8x8T(S3, V1, t1);
        V1 = vst.pop();
    }
    // Epilogue: store tile 14, MAC and store tile 15
    aie::store_v(pY1_w, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pY1_w += 64;
    aie::store_v(pY2_w, aie::accum<accfloat, 64>(c1).template to_vector<float>()); pY2_w += 64;
    c0 = ::mac_8x8_8x8T(S1, V1, ::mac_8x8_8x8T(S0, V0, a0));
    c1 = ::mac_8x8_8x8T(S3, V1, ::mac_8x8_8x8T(S2, V0, a1));
    aie::store_v(pY1_w, aie::accum<accfloat, 64>(c0).template to_vector<float>());
    aie::store_v(pY2_w, aie::accum<accfloat, 64>(c1).template to_vector<float>());
}

static inline void
_attn_fv_bfp16(float *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV) {
    _attn_fv_bfp16_impl(pY, pY + (dh / 8) * 64, pS, pV);
}

void scale_div_aie(bf16* o, bf16 *l, float *y) {
    constexpr int vec_factor = 64;

    // organize l
    aie::vector<bf16, 8> L0 = aie::broadcast<bf16, 8>(l[0]);
    aie::vector<bf16, 8> L1 = aie::broadcast<bf16, 8>(l[1]);
    aie::vector<bf16, 8> L2 = aie::broadcast<bf16, 8>(l[2]);
    aie::vector<bf16, 8> L3 = aie::broadcast<bf16, 8>(l[3]);
    aie::vector<bf16, 8> L4 = aie::broadcast<bf16, 8>(l[4]);
    aie::vector<bf16, 8> L5 = aie::broadcast<bf16, 8>(l[5]);
    aie::vector<bf16, 8> L6 = aie::broadcast<bf16, 8>(l[6]);
    aie::vector<bf16, 8> L7 = aie::broadcast<bf16, 8>(l[7]);

    auto LL00 = aie::concat(L0, L1, L2, L3, L4, L5, L6, L7);

    aie::vector<float, vec_factor> Y00 = aie::load_v<vec_factor>(y);
    aie::accum<accfloat, vec_factor> Y00_acc;
    Y00_acc.from_vector(Y00);
    aie::accum<accfloat, vec_factor> AL00 = aie::mul(Y00_acc.template to_vector<bf16>(), LL00);
    aie::store_v(o, AL00.template to_vector<bf16>());
}
#endif