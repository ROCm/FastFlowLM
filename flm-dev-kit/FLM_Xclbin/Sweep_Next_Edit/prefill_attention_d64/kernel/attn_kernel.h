// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>


constexpr float neg_big = -0x1.FEp127f;
constexpr float qk_log2e = 0.1806640625f;
constexpr bf16 qk_log2e_bf16 = (bf16)qk_log2e;

void transpose_q(bf16 *__restrict pQ) {
    for (int t = 0; t < lq * dh / 32; t++) {
        aie::vector<bf16, 32> v = aie::load_v<32>(pQ);
        aie::store_v(pQ, aie::transpose(v, 4, 8));
        pQ += 32;
    }
}

struct qk_mask {
    bool on;
    int k_cur;
    aie::vector<int, lk> l_vec;
    aie::vector<int, lk> r_vec;
};

inline void score_row(bf16 *__restrict pS, float *__restrict msub, aie::vector<float, lk> s, const qk_mask &mk, int row) {
    if (mk.on) {
        int current_idx = mk.k_cur + 31 - row;
        aie::mask<lk> mask_l = aie::gt(current_idx, mk.l_vec);
        aie::mask<lk> mask_r = aie::le(current_idx, mk.r_vec);
        s = aie::select(neg_big, s, mask_r);
        s = aie::select(neg_big, s, mask_l);
    }
    float mx = aie::reduce_max(s);
    *msub = mx;
    aie::vector<float, lk> d = aie::sub(s, aie::broadcast<float, lk>(mx));
    aie::store_v(pS, aie::accum<accfloat, lk>(d).template to_vector<bf16>());
}

inline void score_quad(bf16 *__restrict pS, float *__restrict msub, aie::vector<float, 32> c0, aie::vector<float, 32> c1,
                       aie::vector<float, 32> c2, aie::vector<float, 32> c3, const qk_mask &mk, int row0) {
    auto a = aie::interleave_unzip(c0, c1, 1);
    auto a02 = aie::interleave_unzip(a.first.template extract<16>(0), a.first.template extract<16>(1), 1);
    auto a13 = aie::interleave_unzip(a.second.template extract<16>(0), a.second.template extract<16>(1), 1);
    auto b = aie::interleave_unzip(c2, c3, 1);
    auto b02 = aie::interleave_unzip(b.first.template extract<16>(0), b.first.template extract<16>(1), 1);
    auto b13 = aie::interleave_unzip(b.second.template extract<16>(0), b.second.template extract<16>(1), 1);
    score_row(pS, msub, aie::concat(a02.first, b02.first), mk, row0);
    score_row(pS + lk, msub + 1, aie::concat(a13.first, b13.first), mk, row0 + 1);
    score_row(pS + 2 * lk, msub + 2, aie::concat(a02.second, b02.second), mk, row0 + 2);
    score_row(pS + 3 * lk, msub + 3, aie::concat(a13.second, b13.second), mk, row0 + 3);
}

__attribute__((noinline)) void attn_qk_f32(bf16 *__restrict pS, float *__restrict msub, const bf16 *__restrict pQT,
                                           const bf16 *__restrict pK, const qk_mask &mk) {
    using MMUL = aie::mmul<8, 8, 4, bf16, bf16, accfloat>;
    for (int r = 0; r < lq / 4; r++) {
        const bf16 *__restrict pQr = pQT + (r / 2) * 8 * dh + (r % 2) * MMUL::size_B;
        const bf16 *__restrict pKi = pK;
        MMUL C0(aie::zeros<accfloat, MMUL::size_C>());
        MMUL C1(aie::zeros<accfloat, MMUL::size_C>());
        MMUL C2(aie::zeros<accfloat, MMUL::size_C>());
        MMUL C3(aie::zeros<accfloat, MMUL::size_C>());
        for (int i = 0; i < dh / 8; i++)
        chess_prepare_for_pipelining chess_loop_range(8, ) {
            aie::vector<bf16, MMUL::size_B> q = aie::load_v<MMUL::size_B>(pQr);
            pQr += 64;
            aie::vector<bf16, MMUL::size_A> k0 = aie::load_v<MMUL::size_A>(pKi);
            aie::vector<bf16, MMUL::size_A> k1 = aie::load_v<MMUL::size_A>(pKi + 64);
            aie::vector<bf16, MMUL::size_A> k2 = aie::load_v<MMUL::size_A>(pKi + 128);
            aie::vector<bf16, MMUL::size_A> k3 = aie::load_v<MMUL::size_A>(pKi + 192);
            pKi += 8 * lk;
            C0.mac(k0, q);
            C1.mac(k1, q);
            C2.mac(k2, q);
            C3.mac(k3, q);
        }
        int row0 = r * 4;
        score_quad(pS + row0 * lk, msub + row0, C0.template to_vector<float>(), C1.template to_vector<float>(),
                   C2.template to_vector<float>(), C3.template to_vector<float>(), mk, row0);
    }
}

__attribute__((noinline)) void block_max_and_c(float *__restrict new_m, float *__restrict c, const float *__restrict prev_m,
                                               const float *__restrict msub) {
    aie::vector<float, lq> pm = aie::load_v<lq>(prev_m);
    aie::vector<float, lq> nm = pm;
    for (int j = 0; j < 8; j++) {
        nm = aie::max(nm, aie::load_v<lq>(msub + j * lq));
    }
    aie::store_v(new_m, nm);
    aie::vector<float, lq> d = aie::mul(aie::sub(pm, nm), qk_log2e).template to_vector<float>();
    aie::accum<accfloat, lq> e;
    e.from_vector(aie::exp2<bf16>(d));
    aie::store_v(c, e.template to_vector<float>());
}

__attribute__((noinline)) void apply_softmax_f32(bf16 *__restrict pS, float *__restrict msub, const float *__restrict new_m) {
    aie::vector<float, lq> nm = aie::load_v<lq>(new_m);
    for (int j = 0; j < 8; j++) {
        aie::vector<float, lq> d = aie::sub(aie::load_v<lq>(msub + j * lq), nm);
        aie::store_v(msub + j * lq, aie::mul(d, qk_log2e).template to_vector<float>());
    }
    for (int j = 0; j < 8 * lq; j++) {
        aie::accum<accfloat, lk> t(aie::broadcast<float, lk>(msub[j]));
        aie::vector<bf16, lk> sv = aie::load_v<lk>(pS);
        t = aie::mac(t, sv, qk_log2e_bf16);
        aie::store_v(pS, aie::exp2<bf16>(t.template to_vector<float>()));
        pS += lk;
    }
}

void reorder_s(bf16*__restrict pS) {
    for (int b = 0; b < 8; b++){
        bf16 *pS1 = pS + b * 1024;

        for (int i = 0; i < lq / 8; i++){
            aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
            aie::vector<bf16, 32> S00 = aie::filter_even(S0, 16);
            aie::vector<bf16, 32> S01 = aie::filter_odd(S0, 16);
            aie::vector<bf16, 16> S000 = aie::filter_even(S00, 8);
            aie::vector<bf16, 16> S001 = aie::filter_odd(S00, 8);
            aie::vector<bf16, 16> S010 = aie::filter_even(S01, 8);
            aie::vector<bf16, 16> S011 = aie::filter_odd(S01, 8);
            
            aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
            aie::vector<bf16, 32> S10 = aie::filter_even(S1, 16);
            aie::vector<bf16, 32> S11 = aie::filter_odd(S1, 16);
            aie::vector<bf16, 16> S100 = aie::filter_even(S10, 8);
            aie::vector<bf16, 16> S101 = aie::filter_odd(S10, 8);
            aie::vector<bf16, 16> S110 = aie::filter_even(S11, 8);
            aie::vector<bf16, 16> S111 = aie::filter_odd(S11, 8);

            aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
            aie::vector<bf16, 32> S20 = aie::filter_even(S2, 16);
            aie::vector<bf16, 32> S21 = aie::filter_odd(S2, 16);
            aie::vector<bf16, 16> S200 = aie::filter_even(S20, 8);
            aie::vector<bf16, 16> S201 = aie::filter_odd(S20, 8);
            aie::vector<bf16, 16> S210 = aie::filter_even(S21, 8);
            aie::vector<bf16, 16> S211 = aie::filter_odd(S21, 8);

            aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);
            aie::vector<bf16, 32> S30 = aie::filter_even(S3, 16);
            aie::vector<bf16, 32> S31 = aie::filter_odd(S3, 16);
            aie::vector<bf16, 16> S300 = aie::filter_even(S30, 8);
            aie::vector<bf16, 16> S301 = aie::filter_odd(S30, 8);
            aie::vector<bf16, 16> S310 = aie::filter_even(S31, 8);
            aie::vector<bf16, 16> S311 = aie::filter_odd(S31, 8);

            S0 = aie::concat(S000, S100, S200, S300);
            S1 = aie::concat(S001, S101, S201, S301);
            S2 = aie::concat(S010, S110, S210, S310);
            S3 = aie::concat(S011, S111, S211, S311);

            aie::store_v(pS1, S0);
            pS1 += 64;
            aie::store_v(pS1, S1);
            pS1 += 64;
            aie::store_v(pS1, S2);
            pS1 += 64;
            aie::store_v(pS1, S3);
            pS1 += 64;
        }
    }
}

void calculate_l(float* l, float*__restrict c, bf16*__restrict pS) {
    // calculate l
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;

    // calculte l = correct * l_left + sum(f)
    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);
    aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>(); 
    aie::vector<bf16, MMUL::size_C> acc_C1 = aie::zeros<bf16, MMUL::size_C>(); 
    aie::vector<bf16, MMUL::size_C> acc_C2 = aie::zeros<bf16, MMUL::size_C>(); 
    aie::vector<bf16, MMUL::size_C> acc_C3 = aie::zeros<bf16, MMUL::size_C>(); 
    MMUL C0(acc_C0);
    MMUL C1(acc_C1);
    MMUL C2(acc_C2);
    MMUL C3(acc_C3);

    for (int b = 0; b < 8; b++){
        bf16 *pS0 = pS + b * 1024;
        bf16 *pS1 = pS0;
        bf16 *pS2 = pS0 + 8 * lk;
        bf16 *pS3 = pS0 + 16 * lk;
        bf16 *pS4 = pS0 + 24 * lk;
        for (int i = 0; i < lk / 8; i++){
            aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
            aie::vector<bf16, 64> S1 = aie::load_v<64>(pS2);
            aie::vector<bf16, 64> S2 = aie::load_v<64>(pS3);
            aie::vector<bf16, 64> S3 = aie::load_v<64>(pS4);

            C0.mac(S0, Ones);
            C1.mac(S1, Ones);
            C2.mac(S2, Ones);
            C3.mac(S3, Ones);

            pS1 += 64;
            pS2 += 64;
            pS3 += 64;
            pS4 += 64;
        }
    }

    auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
    auto sum00 = aie::filter_even(sum0, 2);
    auto sum01 = aie::filter_even(sum00, 1);
    auto sum1 = aie::filter_even(C1.template to_vector<float>(), 4);
    auto sum10 = aie::filter_even(sum1, 2);
    auto sum11 = aie::filter_even(sum10, 1);
    auto sums0 = aie::concat(sum01, sum11);
    auto sum2 = aie::filter_even(C2.template to_vector<float>(), 4);
    auto sum20 = aie::filter_even(sum2, 2);
    auto sum21 = aie::filter_even(sum20, 1);
    auto sum3 = aie::filter_even(C3.template to_vector<float>(), 4);
    auto sum30 = aie::filter_even(sum3, 2);
    auto sum31 = aie::filter_even(sum30, 1);
    auto sums1 = aie::concat(sum21, sum31);

    aie::accum<accfloat, 16> sum_acc0;
    sum_acc0.from_vector(sums0);
    aie::accum<accfloat, 16> sum_acc1;
    sum_acc1.from_vector(sums1);

    aie::vector<float, 16> c0 = aie::load_v<16>(c);
    aie::vector<float, 16> c1 = aie::load_v<16>(c + 16);
    aie::vector<float, 16> l0 = aie::load_v<16>(l);
    aie::vector<float, 16> l1 = aie::load_v<16>(l + 16);

    aie::accum<accfloat, 16> l_out0;
    aie::accum<accfloat, 16> l_out1;
    l_out0 = mac_elem_16_accuracy_safe(l0, c0, sum_acc0, 0, 0, 0);
    l_out1 = mac_elem_16_accuracy_safe(l1, c1, sum_acc1, 0, 0, 0);
    aie::store_v(l, l_out0.template to_vector<float>());
    aie::store_v(l + 16, l_out1.template to_vector<float>());
}

void calculate_y(float* y, float* c) {
    // calculate y
    for (int i = 0; i < lq / 8; i++)
    chess_prepare_for_pipelining chess_loop_range(4, ) {
        aie::vector<float, 8> c0 = aie::broadcast<float, 8>(c[i * 8]);
        aie::vector<float, 8> c1 = aie::broadcast<float, 8>(c[i * 8 + 1]);
        aie::vector<float, 8> c2 = aie::broadcast<float, 8>(c[i * 8 + 2]);
        aie::vector<float, 8> c3 = aie::broadcast<float, 8>(c[i * 8 + 3]);  
        aie::vector<float, 8> c4 = aie::broadcast<float, 8>(c[i * 8 + 4]);  
        aie::vector<float, 8> c5 = aie::broadcast<float, 8>(c[i * 8 + 5]);  
        aie::vector<float, 8> c6 = aie::broadcast<float, 8>(c[i * 8 + 6]);  
        aie::vector<float, 8> c7 = aie::broadcast<float, 8>(c[i * 8 + 7]);  
        aie::vector<float, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

        float* pY = y + i * 8 * dh;
        for (unsigned j = 0; j < dh / 8; j += 1){
            aie::vector<float, 64> Y = aie::load_v<64>(pY);
            aie::accum<accfloat, 64> ACC_Y = aie::mul(CORRECT, Y);
            aie::store_v(pY, ACC_Y.template to_vector<float>());
            pY += 64;
        }
    }
}

template <typename T_in, typename T_out, unsigned r, unsigned s, unsigned t>
void _attn_fv(T_out *__restrict pY, T_in *__restrict pS, T_in *__restrict pV) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    T_out *__restrict pY1 = pY;
    T_out *__restrict pY2 = pY + 8 * dh;
    T_out *__restrict pY3 = pY + 8 * dh * 2;
    T_out *__restrict pY4 = pY + 8 * dh * 3;


    for (unsigned j = 0; j < dh / 8; j += 2)
    {
        T_in *__restrict pS1 = pS;
        T_in *__restrict pS2 = pS + 8 * lk;
        T_in *__restrict pS3 = pS + 8 * lk * 2;
        T_in *__restrict pS4 = pS + 8 * lk * 3;
        T_in *__restrict pV1 = pV + j * 8 * lk;
        T_in *__restrict pV2 = pV + (j + 1) * 8 * lk;

        aie::vector<T_in, MMUL::size_A> S0 = aie::load_v<MMUL::size_A>(pS1);
        pS1 += MMUL::size_A;
        aie::vector<T_in, MMUL::size_A> S1 = aie::load_v<MMUL::size_A>(pS2);
        pS2 += MMUL::size_A;
        aie::vector<T_in, MMUL::size_A> S2 = aie::load_v<MMUL::size_A>(pS3);
        pS3 += MMUL::size_A;
        aie::vector<T_in, MMUL::size_A> S3 = aie::load_v<MMUL::size_A>(pS4);
        pS4 += MMUL::size_A;

        aie::vector<T_in, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;
        aie::vector<T_in, MMUL::size_B> V1 = aie::load_v<MMUL::size_B>(pV2);
        pV2 += MMUL::size_B;

        aie::vector<T_out, MMUL::size_C> acc_Y00 = aie::load_v<MMUL::size_C>(pY1);
        aie::vector<T_out, MMUL::size_C> acc_Y01 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C);
        aie::vector<T_out, MMUL::size_C> acc_Y10 = aie::load_v<MMUL::size_C>(pY2);
        aie::vector<T_out, MMUL::size_C> acc_Y11 = aie::load_v<MMUL::size_C>(pY2 + MMUL::size_C);
        aie::vector<T_out, MMUL::size_C> acc_Y20 = aie::load_v<MMUL::size_C>(pY3);
        aie::vector<T_out, MMUL::size_C> acc_Y21 = aie::load_v<MMUL::size_C>(pY3 + MMUL::size_C);
        aie::vector<T_out, MMUL::size_C> acc_Y30 = aie::load_v<MMUL::size_C>(pY4);
        aie::vector<T_out, MMUL::size_C> acc_Y31 = aie::load_v<MMUL::size_C>(pY4 + MMUL::size_C);

        MMUL Y00(acc_Y00);
        MMUL Y01(acc_Y01);
        MMUL Y10(acc_Y10);
        MMUL Y11(acc_Y11);
        MMUL Y20(acc_Y20);
        MMUL Y21(acc_Y21);
        MMUL Y30(acc_Y30);
        MMUL Y31(acc_Y31);

        Y00.mac(S0, V0);
        Y01.mac(S0, V1);
        Y10.mac(S1, V0);
        Y11.mac(S1, V1);
        Y20.mac(S2, V0);
        Y21.mac(S2, V1);
        Y30.mac(S3, V0);
        Y31.mac(S3, V1);

        for (unsigned i = 1; i < lk / 8; ++i){
            S0 = aie::load_v<MMUL::size_A>(pS1);
            pS1 += MMUL::size_A;
            S1 = aie::load_v<MMUL::size_A>(pS2);
            pS2 += MMUL::size_A;
            S2 = aie::load_v<MMUL::size_A>(pS3);
            pS3 += MMUL::size_A;
            S3 = aie::load_v<MMUL::size_A>(pS4);
            pS4 += MMUL::size_A;

            V0 = aie::load_v<MMUL::size_B>(pV1);
            pV1 += MMUL::size_B;
            V1 = aie::load_v<MMUL::size_B>(pV2);
            pV2 += MMUL::size_B;

            Y00.mac(S0, V0);
            Y01.mac(S0, V1);
            Y10.mac(S1, V0);
            Y11.mac(S1, V1);
            Y20.mac(S2, V0);
            Y21.mac(S2, V1);
            Y30.mac(S3, V0);
            Y31.mac(S3, V1);
        }

        aie::store_v(pY1, Y00.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y01.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY2, Y10.template to_vector<T_out>());
        pY2 += MMUL::size_C;
        aie::store_v(pY2, Y11.template to_vector<T_out>());
        pY2 += MMUL::size_C;
        aie::store_v(pY3, Y20.template to_vector<T_out>());
        pY3 += MMUL::size_C;
        aie::store_v(pY3, Y21.template to_vector<T_out>());
        pY3 += MMUL::size_C;
        aie::store_v(pY4, Y30.template to_vector<T_out>());
        pY4 += MMUL::size_C;
        aie::store_v(pY4, Y31.template to_vector<T_out>());
        pY4 += MMUL::size_C;
    }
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