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

// f = exp(s - max), then the 16x16 -> 8x8x4 shuffle that _attn_fv and
// calculate_l expect, in one pass.
//
// The row max used to be a scalar broadcast per row, which pinned the whole
// chain to 16 lanes and left it with no independent work to hide the load /
// sub / exp2 latencies.  Broadcasting it into a 4-row vector once instead lets
// four exp2 chains run in parallel per iteration, and the reorder's operands
// are already in registers by then, so its loads and stores disappear.
void apply_softmax_reorder(
    bf16*__restrict pS,
    bf16*__restrict new_m_local
){
    for (int h = 0; h < 2; h++){
        // rows 8h..8h+3 feed A, rows 8h+4..8h+7 feed B
        const aie::vector<bf16, 64> MB_A = _row_broadcast(new_m_local, 8 * h + 0);
        const aie::vector<bf16, 64> MB_B = _row_broadcast(new_m_local, 8 * h + 4);

        bf16 *pS1 = pS + h * 128;
        for (int b = 0; b < 8; b++)
        chess_prepare_for_pipelining chess_loop_range(8, 8) {
            aie::vector<bf16, 64> A = aie::sub(aie::load_v<64>(pS1), MB_A);
            aie::vector<bf16, 64> B = aie::sub(aie::load_v<64>(pS1 + 64), MB_B);
            aie::accum<accfloat, 64> A_acc = aie::mul(A, exp_scale);
            aie::accum<accfloat, 64> B_acc = aie::mul(B, exp_scale);
            A = aie::exp2<bf16>(A_acc.template to_vector<float>());
            B = aie::exp2<bf16>(B_acc.template to_vector<float>());

            aie::store_v(pS1,      aie::concat(aie::filter_even(A, 8), aie::filter_even(B, 8)));
            aie::store_v(pS1 + 64, aie::concat(aie::filter_odd(A, 8),  aie::filter_odd(B, 8)));
            pS1 += 256;
        }
    }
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
// (out of line, as calculate_c / calculate_l / convert_q: once per block, and both the
// sliding kernel and the global pair's even core call them -- program memory)
__attribute__((noinline)) static aie::vector<bf16, lq> _block_row_max(const bf16*__restrict pM) {
    aie::vector<bf16, 32> p = aie::concat(_row_max_pairs(pM),       _row_max_pairs(pM + 64),
                                          _row_max_pairs(pM + 128), _row_max_pairs(pM + 192));
    return aie::max(aie::filter_even(p, 1), aie::filter_odd(p, 1));
}

__attribute__((noinline)) void calculate_c(bf16* c, bf16* prev_m_local, bf16* new_m_local) {
    // correct = exp(m_left - max), all lq rows in one pass
    aie::vector<bf16, lq> prev_m_vec = aie::load_v<lq>(prev_m_local);
    aie::vector<bf16, lq> new_m_vec = aie::load_v<lq>(new_m_local);
    aie::vector<bf16, lq> inner_correct = aie::sub(prev_m_vec, new_m_vec);
    aie::accum<accfloat, lq> correct_acc = aie::mul(inner_correct, exp_scale);
    aie::store_v(c, aie::exp2<bf16>(correct_acc.template to_vector<float>()));
}

__attribute__((noinline)) void calculate_l(bf16* l, bf16*__restrict c, bf16*__restrict pS) {
    // calculate l
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;

    // calculte l = correct * l_left + sum(f)
    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);
    aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>(); 
    aie::vector<bf16, MMUL::size_C> acc_C1 = aie::zeros<bf16, MMUL::size_C>(); 
    MMUL C0(acc_C0);
    MMUL C1(acc_C1);

    for (int b = 0; b < 8; b++){
        bf16 *pS1 = pS + b * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);

        C0.mac(S0, Ones);
        C1.mac(S2, Ones);

        C0.mac(S1, Ones);
        C1.mac(S3, Ones);
    }

    auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
    auto sum00 = aie::filter_even(sum0, 2);
    auto sum01 = aie::filter_even(sum00, 1);
    auto sum1 = aie::filter_even(C1.template to_vector<float>(), 4);
    auto sum10 = aie::filter_even(sum1, 2);
    auto sum11 = aie::filter_even(sum10, 1);
    auto sum2 = aie::concat(sum01, sum11);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(sum2);

    aie::vector<bf16, 16> c_float32 = aie::load_v<16>(c);
    aie::vector<bf16, 16> l_float32 = aie::load_v<16>(l);

    aie::vector<bf16, 16> l_out;
    l_out = aie::mac(sum, l_float32, c_float32);
    aie::store_v(l, l_out);
}

void calculate_y(float* y, bf16* c, const int dh) {
    // calculate y
    for (int i = 0; i < lq / 8; i++) {
        // whole 8-row group unscaled -> nothing to do
        if (aie::equal(aie::load_v<8>(c + i * 8), (bf16)1.0f))
            continue;

        aie::vector<bf16, 8> c0 = aie::broadcast<bf16, 8>((bf16)c[i * 8]);
        aie::vector<bf16, 8> c1 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 1]);
        aie::vector<bf16, 8> c2 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 2]);
        aie::vector<bf16, 8> c3 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 3]);
        aie::vector<bf16, 8> c4 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 4]);
        aie::vector<bf16, 8> c5 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 5]);
        aie::vector<bf16, 8> c6 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 6]);
        aie::vector<bf16, 8> c7 = aie::broadcast<bf16, 8>((bf16)c[i * 8 + 7]);
        aie::vector<bf16, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

        // two 8x8 blocks per iteration: the hi/lo split is a long serial chain,
        // so a second independent copy fills the latency slots
        float* pY = y + i * 8 * dh;
        ATTN_MIN_ITERS(16)
        for (unsigned j = 0; j < dh / 16; j += 1)
        chess_prepare_for_pipelining chess_loop_range(16, ) {
            aie::accum<accfloat, 64> A_acc, B_acc;
            A_acc.from_vector(aie::load_v<64>(pY));
            B_acc.from_vector(aie::load_v<64>(pY + 64));
            aie::vector<bf16, 64> A_hi = A_acc.template to_vector<bf16>();
            aie::vector<bf16, 64> B_hi = B_acc.template to_vector<bf16>();
            aie::vector<bf16, 64> A_lo = aie::sub(A_acc, A_hi).template to_vector<bf16>();
            aie::vector<bf16, 64> B_lo = aie::sub(B_acc, B_hi).template to_vector<bf16>();
            aie::accum<accfloat, 64> A_out = aie::mul(A_hi, CORRECT);
            aie::accum<accfloat, 64> B_out = aie::mul(B_hi, CORRECT);
            A_out = aie::mac(A_out, A_lo, CORRECT);
            B_out = aie::mac(B_out, B_lo, CORRECT);
            aie::store_v(pY,      A_out.template to_vector<float>());
            aie::store_v(pY + 64, B_out.template to_vector<float>());
            pY += 128;
        }
    }
}

// K and V arrive as host-packed bfp16 tiles of 16 keys (72-byte 8 x 8 tiles: 8 blocks of a
// shared exponent byte and 8 int8 mantissas, one block per row), the operands the native
// bfp16 MAC takes: mac_8x8_8x8T(A, B) = A B^T with A and B both row-major 8 x 8. The same
// numbers the bf16 MAC (emulated with bfp16) got before, at 9 / 16 of the bytes on the stream.

// this core's 16 queries (bf16 tiles [q8 0, 1][d8]) -> bfp16 tiles [d8][q8 0, 1], once per q block
__attribute__((noinline)) static void convert_q(uint8 *__restrict pQb, const bf16 *__restrict pQ, const int dh) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> qo((bfp16ebs8 *)pQb);
    ATTN_MIN_ITERS(32)
    for (int i = 0; i < dh / 8; i++) {
        qo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pQ + i * 64)));
        qo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pQ + (dh / 8 + i) * 64)));
    }
}

// Y (16 q x dh, fp32 8 x 8 tiles [q8 0, 1][d8]) += P V; pS the reordered 8 x 8 tiles of P
// [q8][k8], pV one 16-key V tile, bfp16 V^T tiles [d8 pair][k8 0, 1][d8 of the pair] (one block per d)
static inline void _attn_fv(float *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV, const int dh) {
    const auto S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    const auto S1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 64)));
    const auto S2 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 128)));
    const auto S3 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 192)));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vs((const bfp16ebs8 *)pV);
    float *__restrict pY1 = pY;
    float *__restrict pY2 = pY + (dh / 8) * 64;
    ATTN_MIN_ITERS(16)
    for (int j = 0; j < dh / 8; j += 2)
    chess_prepare_for_pipelining {
        const auto v00 = vs.pop();   // d8 j, keys 0-7
        const auto v10 = vs.pop();   // d8 j + 1, keys 0-7
        const auto v01 = vs.pop();   // d8 j, keys 8-15
        const auto v11 = vs.pop();   // d8 j + 1, keys 8-15
        aie::accum<accfloat, 64> y00(aie::load_v<64>(pY1)), y01(aie::load_v<64>(pY1 + 64));
        aie::accum<accfloat, 64> y10(aie::load_v<64>(pY2)), y11(aie::load_v<64>(pY2 + 64));
        y00 = mac_8x8_8x8T(S0, v00, y00);
        y01 = mac_8x8_8x8T(S0, v10, y01);
        y10 = mac_8x8_8x8T(S2, v00, y10);
        y11 = mac_8x8_8x8T(S2, v10, y11);
        y00 = mac_8x8_8x8T(S1, v01, y00);
        y01 = mac_8x8_8x8T(S1, v11, y01);
        y10 = mac_8x8_8x8T(S3, v01, y10);
        y11 = mac_8x8_8x8T(S3, v11, y11);
        aie::store_v(pY1, y00.template to_vector<float>());
        aie::store_v(pY1 + 64, y01.template to_vector<float>());
        aie::store_v(pY2, y10.template to_vector<float>());
        aie::store_v(pY2 + 64, y11.template to_vector<float>());
        pY1 += 128;
        pY2 += 128;
    }
}

// S (16 q x 16 k, 4-row groups of 16 keys) = Q K^T, masked and folded into the running max M;
// pQ this core's queries as bfp16 [d8][q8 0, 1] (convert_q), pK one 16-key K tile, bfp16
// [d8][k8 0, 1] (K rows: one block per key)
static inline void _attn_qk(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK, const int dh,
                            bf16 *__restrict pM, int l_base, int q_base, int k_base) {
    // keep S[i][j] iff lo < (j - i) <= hi; (j - i) spans [-15, 15] over the tile
    int hi = q_base - k_base;
    int lo = l_base - k_base;
    if (hi < -15 || lo >= 15) {
        // no key in this tile is visible to any query: skip the mmul entirely.
        // -inf (not zero) so the later exp2(s - m) still turns these into zeros.
        const aie::vector<bf16, 64> neg_inf = aie::broadcast<bf16, 64>((bf16)(-0x1.FEp127f));
        for (unsigned g = 0; g < 4; g++)
            aie::store_v(pS + g * 64, neg_inf);
        return;
    }
    hi = hi >  64 ?  64 : hi;   // clamp so hi/lo + 4*g stay in int16 range
    lo = lo < -64 ? -64 : lo;
    const aie::vector<int16, 64> D = aie::load_v<64>(d_offset);

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qs((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ks((const bfp16ebs8 *)pK);
    aie::accum<accfloat, 64> c00 = aie::zeros<accfloat, 64>(), c01 = aie::zeros<accfloat, 64>();
    aie::accum<accfloat, 64> c10 = aie::zeros<accfloat, 64>(), c11 = aie::zeros<accfloat, 64>();
    ATTN_MIN_ITERS(32)
    for (int i = 0; i < dh / 8; i++)
    chess_prepare_for_pipelining {
        const auto a0 = qs.pop();
        const auto a1 = qs.pop();
        const auto b0 = ks.pop();
        const auto b1 = ks.pop();
        c00 = mac_8x8_8x8T(a0, b0, c00);
        c01 = mac_8x8_8x8T(a0, b1, c01);
        c10 = mac_8x8_8x8T(a1, b0, c10);
        c11 = mac_8x8_8x8T(a1, b1, c11);
    }
    // scale 1.0 (common.h): the scores go to the mask as they are
    auto mout0 = aie::interleave_zip(c00.template to_vector<bf16>(), c01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(c10.template to_vector<bf16>(), c11.template to_vector<bf16>(), 8);
    _qk_mask_max<bf16>(pS,       pM,       D, mout0.first,  hi,      lo);
    _qk_mask_max<bf16>(pS + 64,  pM + 64,  D, mout0.second, hi + 4,  lo + 4);
    _qk_mask_max<bf16>(pS + 128, pM + 128, D, mout1.first,  hi + 8,  lo + 8);
    _qk_mask_max<bf16>(pS + 192, pM + 192, D, mout1.second, hi + 12, lo + 12);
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