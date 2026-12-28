// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

void apply_softmax(
    bf16*__restrict pS, 
    bf16*__restrict new_m_local
){
    for (int b = 0; b < 8; b++){
        for (int q = 0; q < lq; q++){
            aie::vector<bf16, 16> s_vec = aie::load_v<16>(pS);
            aie::vector<bf16, 16> Vec = aie::sub(s_vec, *(new_m_local + q));
            aie::accum<accfloat, 16> Vec_acc = aie::mul(Vec, exp_scale);
            Vec = aie::exp2<bf16>(Vec_acc.template to_vector<float>()); // f = exp(s - max)
            aie::store_v(pS, Vec);
            pS += 16;
        }
    }
}

#if defined(__chess__)
alignas(aie::vector_decl_align) int idx_array[16] = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
#endif
void apply_mask_and_get_max(
    bf16*__restrict pS,
    bf16*__restrict m,
    int pointer_block_inner_k,
    int pointer_block_inner_q,
    int pointer_block_inner_k_current
){
#ifndef __chess__
    // Build the descending index {15..0} at runtime instead of from a
    // statically-initialized global. Under Peano the global's init data lands in
    // a combined .data/.bss PT_LOAD (FileSiz<MemSiz) that the aie-rt CDO loader
    // does not initialize correctly (reads as garbage); a runtime-built index
    // has no static-init dependency. (chess loads the global fine.)
    alignas(aie::vector_decl_align) int idx_array[16];
    for (int z = 0; z < 16; z++) idx_array[z] = 15 - z;
#endif
    aie::vector<int, 16> idx_vec = aie::load_v<16>(idx_array);
    aie::vector<int, lk> l_vec = aie::broadcast<int, lk>(pointer_block_inner_k);
    l_vec = aie::add(l_vec, idx_vec);
    aie::vector<int, lk> r_vec = aie::broadcast<int, lk>(pointer_block_inner_q);
    r_vec = aie::add(r_vec, idx_vec);

    for (int i = 0; i < lq; i++){
        int current_idx = pointer_block_inner_k_current + 15 - i;
        aie::mask<lk> mask_l = aie::gt(current_idx, l_vec);
        aie::mask<lk> mask_r = aie::le(current_idx, r_vec);
        aie::vector<bf16, lk> In_vec = aie::load_v<lk>(pS);
        aie::vector<bf16, lk> s_vec = aie::select(bf16(-0x1.FEp127f), In_vec, mask_r);
        s_vec = aie::select(bf16(-0x1.FEp127f), s_vec, mask_l);

        aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m);
        aie::mask<lk> mask_m = aie::gt(s_vec, m_vec);
        aie::vector<bf16, lk> m_vec_new = aie::select(m_vec, s_vec, mask_m);
        aie::store_v(pS, s_vec);
        aie::store_v(m, m_vec_new);
        pS += lk;
        m += lk;
    }
}

void calculate_c(float* c, bf16* prev_m_local, bf16* new_m_local) {
    for (int i = 0; i < lq; i++){
        // correct = exp(m_left - max)
        bf16 inner_correct = aie::sub(*(prev_m_local + i), *(new_m_local + i)); // correct = exp(m_left - max)
        inner_correct = aie::mul(inner_correct, exp_scale);
        aie::vector<bf16, lk> correct_vec = aie::broadcast<bf16, lk>(inner_correct);
        aie::accum<accfloat, lk> correct_acc;
        correct_acc.from_vector(correct_vec);
        correct_vec = aie::exp2<bf16>(correct_acc.template to_vector<float>());
        *(c + i) = (float)correct_vec.get(0);
    }
}

void reorder_s(bf16*__restrict pS) {
    for (int b = 0; b < 8; b++){
        bf16 *pS1 = pS + b * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
        aie::vector<bf16, 32> S00 = aie::filter_even(S0, 8);
        aie::vector<bf16, 32> S01 = aie::filter_odd(S0, 8);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
        aie::vector<bf16, 32> S10 = aie::filter_even(S1, 8);
        aie::vector<bf16, 32> S11 = aie::filter_odd(S1, 8);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
        aie::vector<bf16, 32> S20 = aie::filter_even(S2, 8);
        aie::vector<bf16, 32> S21 = aie::filter_odd(S2, 8);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);
        aie::vector<bf16, 32> S30 = aie::filter_even(S3, 8);
        aie::vector<bf16, 32> S31 = aie::filter_odd(S3, 8);

        S0 = aie::concat(S00, S10);
        S1 = aie::concat(S01, S11);
        S2 = aie::concat(S20, S30);
        S3 = aie::concat(S21, S31);

        aie::store_v(pS1, S0);
        aie::store_v(pS1 + 64, S1);
        aie::store_v(pS1 + 128, S2);
        aie::store_v(pS1 + 192, S3);
    }
}

void calculate_l(float* l, float*__restrict c, bf16*__restrict pS) {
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

    aie::vector<float, 16> c_float32 = aie::load_v<16>(c);
    aie::vector<float, 16> l_float32 = aie::load_v<16>(l);

    aie::accum<accfloat, 16> l_out;
    l_out = mac_elem_16_accuracy_safe(l_float32, c_float32, sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

void calculate_y(float* y, float* c) {
    // calculate y
    for (int i = 0; i < lq / 8; i++)
    chess_prepare_for_pipelining chess_loop_range(2, ) {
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

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_qk(T_out *__restrict pS, T_in *__restrict pQ, T_in *__restrict pK) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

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

            auto mout2 = mout0.first;
            auto mout3 = mout0.second;
            auto mout4 = mout1.first;
            auto mout5 = mout1.second;

            aie::store_v(pS1, mout2);
            pS1 += MMUL::size_C;
            aie::store_v(pS1, mout3);
            pS1 += MMUL::size_C;
            aie::store_v(pS2, mout4);
            pS2 += MMUL::size_C;
            aie::store_v(pS2, mout5);
            pS2 += MMUL::size_C;
        }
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

#ifdef GEMMA4_ATTN_FAST
// ---- Fast native-bfp16 DH=256 attention helpers ----
static __attribute__((noinline)) void
pack_q_bfp16_256(uint8 *__restrict dst, const bf16 *__restrict src) {
    // Interleave [k_tile 32][row_tile 2] so _attn_qk_bfp16_256 pops q0, q1 linearly
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)dst);
    for (int i = 0; i < 32; i++)
    chess_prepare_for_pipelining chess_loop_range(32, 32) {
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src + i * 64)));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src + (32 + i) * 64)));
    }
}

static __attribute__((noinline)) void
pack_k_bfp16_inplace_256(bf16 *pK) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)pK);
    const bf16 *src = pK;
    for (int i = 0; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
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
pack_v_bfp16_inplace_256(bf16 *pV) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)pV);
    const bf16 *src = pV;
    for (int i = 0; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
        aie::vector<bf16, 64> v0 = aie::transpose(aie::load_v<64>(src), 8, 8);
        aie::vector<bf16, 64> v1 = aie::transpose(aie::load_v<64>(src + 64), 8, 8);
        aie::vector<bf16, 64> v2 = aie::transpose(aie::load_v<64>(src + 128), 8, 8);
        aie::vector<bf16, 64> v3 = aie::transpose(aie::load_v<64>(src + 192), 8, 8);
        src += 256;
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(v0));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(v1));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(v2));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(v3));
    }
}

static __attribute__((noinline)) void
_attn_qk_bfp16_256(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qst((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> kst((const bfp16ebs8 *)pK);
    v64bfp16ebs8 q0 = qst.pop(), q1 = qst.pop();
    v64bfp16ebs8 k0 = kst.pop(), k1 = kst.pop();
    v64accfloat c00 = ::mul_8x8_8x8T(q0, k0);
    v64accfloat c01 = ::mul_8x8_8x8T(q0, k1);
    v64accfloat c10 = ::mul_8x8_8x8T(q1, k0);
    v64accfloat c11 = ::mul_8x8_8x8T(q1, k1);
    for (int i = 1; i < 32; i++)
    chess_prepare_for_pipelining chess_loop_range(31, 31) {
        q0 = qst.pop(); q1 = qst.pop();
        k0 = kst.pop(); k1 = kst.pop();
        c00 = ::mac_8x8_8x8T(q0, k0, c00);
        c01 = ::mac_8x8_8x8T(q0, k1, c01);
        c10 = ::mac_8x8_8x8T(q1, k0, c10);
        c11 = ::mac_8x8_8x8T(q1, k1, c11);
    }
    aie::accum<accfloat, 64> a00(c00), a01(c01), a10(c10), a11(c11);
    auto mout0 = aie::interleave_zip(a00.template to_vector<bf16>(), a01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(a10.template to_vector<bf16>(), a11.template to_vector<bf16>(), 8);
    aie::store_v(pS,       mout0.first);
    aie::store_v(pS + 64,  mout0.second);
    aie::store_v(pS + 128, mout1.first);
    aie::store_v(pS + 192, mout1.second);
}

static __attribute__((noinline)) void
apply_softmax_fast_256(bf16 *__restrict pS, const bf16 *__restrict new_m_local) {
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    for (int h = 0; h < 4; h++) {
        const aie::vector<bf16, 64> MB = aie::concat(
            aie::broadcast<bf16, 16>(new_m_local[4 * h + 0]),
            aie::broadcast<bf16, 16>(new_m_local[4 * h + 1]),
            aie::broadcast<bf16, 16>(new_m_local[4 * h + 2]),
            aie::broadcast<bf16, 16>(new_m_local[4 * h + 3]));
        bf16 *p = pS + h * 64;
        for (int b = 0; b < 8; b++)
        chess_prepare_for_pipelining chess_loop_range(8, 8) {
            aie::vector<bf16, 64> x = aie::load_v<64>(p);
            aie::vector<bf16, 64> diff = aie::msc(aie::mul(x, ones), MB, ones).template to_vector<bf16>();
            aie::store_v(p, aie::exp2<bf16>(aie::mul(diff, exp_scale).template to_vector<float>()));
            p += 256;
        }
    }
}

static __attribute__((noinline)) void
calculate_c_fast_256(float *__restrict c, const bf16 *__restrict prev_m, const bf16 *__restrict new_m) {
    aie::vector<bf16, 16> d = aie::sub(aie::load_v<16>(prev_m), aie::load_v<16>(new_m));
    aie::vector<bf16, 16> ex = aie::exp2<bf16>(aie::mul(d, exp_scale).template to_vector<float>());
    aie::accum<accfloat, 16> a(ex);
    aie::store_v(c, a.template to_vector<float>());
}

static __attribute__((noinline)) void
_attn_fv_bfp16_256(float *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV) {
    const v64bfp16ebs8 S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    const v64bfp16ebs8 S1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 64)));
    const v64bfp16ebs8 S2 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 128)));
    const v64bfp16ebs8 S3 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 192)));

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vst((const bfp16ebs8 *)pV);
    float *__restrict pY1r = pY,            *__restrict pY1w = pY;
    float *__restrict pY2r = pY + 32 * 64,  *__restrict pY2w = pY + 32 * 64;
    v64bfp16ebs8 V0 = vst.pop(), V1 = vst.pop();
    aie::accum<accfloat, 64> a0, a1;
    a0.from_vector(aie::load_v<64>(pY1r)); pY1r += 64;
    a1.from_vector(aie::load_v<64>(pY2r)); pY2r += 64;
    v64accfloat c0 = ::mac_8x8_8x8T(S0, V0, a0);
    v64accfloat c1 = ::mac_8x8_8x8T(S2, V0, a1);
    V0 = vst.pop();
    c0 = ::mac_8x8_8x8T(S1, V1, c0);
    c1 = ::mac_8x8_8x8T(S3, V1, c1);
    V1 = vst.pop();
    a0.from_vector(aie::load_v<64>(pY1r)); pY1r += 64;
    a1.from_vector(aie::load_v<64>(pY2r)); pY2r += 64;

    for (int k = 1; k < 31; k++)
    chess_prepare_for_pipelining chess_loop_range(30, 30) {
        v64accfloat t0 = ::mac_8x8_8x8T(S0, V0, a0);
        v64accfloat t1 = ::mac_8x8_8x8T(S2, V0, a1);
        V0 = vst.pop();
        aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pY1w += 64;
        a0.from_vector(aie::load_v<64>(pY1r)); pY1r += 64;
        aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<float>()); pY2w += 64;
        a1.from_vector(aie::load_v<64>(pY2r)); pY2r += 64;
        c0 = ::mac_8x8_8x8T(S1, V1, t0);
        c1 = ::mac_8x8_8x8T(S3, V1, t1);
        V1 = vst.pop();
    }
    aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pY1w += 64;
    aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<float>()); pY2w += 64;
    c0 = ::mac_8x8_8x8T(S1, V1, ::mac_8x8_8x8T(S0, V0, a0));
    c1 = ::mac_8x8_8x8T(S3, V1, ::mac_8x8_8x8T(S2, V0, a1));
    aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<float>());
    aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<float>());
}

#ifdef GEMMA4_ATTN_2H
static __attribute__((noinline)) void
calculate_y_bf16_256(bf16 *__restrict y, const float *__restrict c) {
    for (int i = 0; i < 2; i++) {
        const aie::vector<bf16, 64> C = aie::concat(
            aie::broadcast<bf16, 8>((bf16)c[i * 8 + 0]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 1]),
            aie::broadcast<bf16, 8>((bf16)c[i * 8 + 2]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 3]),
            aie::broadcast<bf16, 8>((bf16)c[i * 8 + 4]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 5]),
            aie::broadcast<bf16, 8>((bf16)c[i * 8 + 6]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 7]));
        bf16 *pY = y + i * 8 * dh;
        for (int j = 0; j < 32; j++)
        chess_prepare_for_pipelining chess_loop_range(32, 32) {
            aie::store_v(pY, aie::mul(C, aie::load_v<64>(pY)).template to_vector<bf16>());
            pY += 64;
        }
    }
}

static __attribute__((noinline)) void
_attn_fv_bfp16_bf16_256(bf16 *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV) {
    const v64bfp16ebs8 S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    const v64bfp16ebs8 S1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 64)));
    const v64bfp16ebs8 S2 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 128)));
    const v64bfp16ebs8 S3 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS + 192)));

    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vst((const bfp16ebs8 *)pV);
    bf16 *__restrict pY1r = pY,            *__restrict pY1w = pY;
    bf16 *__restrict pY2r = pY + 32 * 64,  *__restrict pY2w = pY + 32 * 64;
    v64bfp16ebs8 V0 = vst.pop(), V1 = vst.pop();
    aie::accum<accfloat, 64> a0(aie::load_v<64>(pY1r)); pY1r += 64;
    aie::accum<accfloat, 64> a1(aie::load_v<64>(pY2r)); pY2r += 64;
    v64accfloat c0 = ::mac_8x8_8x8T(S0, V0, a0);
    v64accfloat c1 = ::mac_8x8_8x8T(S2, V0, a1);
    V0 = vst.pop();
    c0 = ::mac_8x8_8x8T(S1, V1, c0);
    c1 = ::mac_8x8_8x8T(S3, V1, c1);
    V1 = vst.pop();
    a0.from_vector(aie::load_v<64>(pY1r)); pY1r += 64;
    a1.from_vector(aie::load_v<64>(pY2r)); pY2r += 64;

    for (int k = 1; k < 31; k++)
    chess_prepare_for_pipelining chess_loop_range(30, 30) {
        v64accfloat t0 = ::mac_8x8_8x8T(S0, V0, a0);
        v64accfloat t1 = ::mac_8x8_8x8T(S2, V0, a1);
        V0 = vst.pop();
        aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<bf16>()); pY1w += 64;
        a0.from_vector(aie::load_v<64>(pY1r)); pY1r += 64;
        aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<bf16>()); pY2w += 64;
        a1.from_vector(aie::load_v<64>(pY2r)); pY2r += 64;
        c0 = ::mac_8x8_8x8T(S1, V1, t0);
        c1 = ::mac_8x8_8x8T(S3, V1, t1);
        V1 = vst.pop();
    }
    aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<bf16>()); pY1w += 64;
    aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<bf16>()); pY2w += 64;
    c0 = ::mac_8x8_8x8T(S1, V1, ::mac_8x8_8x8T(S0, V0, a0));
    c1 = ::mac_8x8_8x8T(S3, V1, ::mac_8x8_8x8T(S2, V0, a1));
    aie::store_v(pY1w, aie::accum<accfloat, 64>(c0).template to_vector<bf16>());
    aie::store_v(pY2w, aie::accum<accfloat, 64>(c1).template to_vector<bf16>());
}

static inline void scale_div_bf16_256(bf16 *__restrict o, const bf16 *__restrict l, const bf16 *__restrict y) {
    const aie::vector<bf16, 64> LL = aie::concat(
        aie::broadcast<bf16, 8>(l[0]), aie::broadcast<bf16, 8>(l[1]),
        aie::broadcast<bf16, 8>(l[2]), aie::broadcast<bf16, 8>(l[3]),
        aie::broadcast<bf16, 8>(l[4]), aie::broadcast<bf16, 8>(l[5]),
        aie::broadcast<bf16, 8>(l[6]), aie::broadcast<bf16, 8>(l[7]));
    aie::store_v(o, aie::mul(aie::load_v<64>(y), LL).template to_vector<bf16>());
}

// Fast 64-wide mask + max for 16x16 S tile (4 rows per iter, precomputed d_offset[64] in registers!)
static __attribute__((noinline)) void
mask_max_fast_256(bf16 *__restrict pS, bf16 *__restrict pM,
                  const aie::vector<int16, 64> &D, int hi, int lo) {
    if (hi >= 31 && lo <= -31) {
        // Completely unmasked interior block: just elementwise max!
        for (int g = 0; g < 4; g++) {
            aie::vector<bf16, 64> sv = aie::load_v<64>(pS + g * 64);
            aie::store_v(pM + g * 64, aie::max(aie::load_v<64>(pM + g * 64), sv));
        }
        return;
    }
    const bf16 ninf = bf16(-0x1.FEp127f);
    hi = hi > 64 ? 64 : (hi < -64 ? -64 : hi);
    lo = lo > 64 ? 64 : (lo < -64 ? -64 : lo);
    for (int g = 0; g < 4; g++) {
        aie::mask<64> keep = aie::le(D, (int16)(hi + 4 * g)) & aie::gt(D, (int16)(lo + 4 * g));
        aie::vector<bf16, 64> sv = aie::select(ninf, aie::load_v<64>(pS + g * 64), keep);
        aie::store_v(pS + g * 64, sv);
        aie::store_v(pM + g * 64, aie::max(aie::load_v<64>(pM + g * 64), sv));
    }
}

// Fused softmax + 16x16->8x8x4 reorder + fp32 row-sum l = c*l + sum(f) in ONE pass!
static __attribute__((noinline)) void
softmax_reorder_l_fast_256(bf16 *__restrict pS, const bf16 *__restrict new_m_local,
                           float *__restrict l, const float *__restrict c) {
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    aie::vector<float, 8> rsum0, rsum1;
    for (int h = 0; h < 2; h++) {
        const aie::vector<bf16, 64> MB_A = aie::concat(
            aie::broadcast<bf16, 16>(new_m_local[8 * h + 0]), aie::broadcast<bf16, 16>(new_m_local[8 * h + 1]),
            aie::broadcast<bf16, 16>(new_m_local[8 * h + 2]), aie::broadcast<bf16, 16>(new_m_local[8 * h + 3]));
        const aie::vector<bf16, 64> MB_B = aie::concat(
            aie::broadcast<bf16, 16>(new_m_local[8 * h + 4]), aie::broadcast<bf16, 16>(new_m_local[8 * h + 5]),
            aie::broadcast<bf16, 16>(new_m_local[8 * h + 6]), aie::broadcast<bf16, 16>(new_m_local[8 * h + 7]));
        aie::accum<accfloat, 64> sum_acc(aie::zeros<bf16, 64>());
        bf16 *p = pS + h * 128;
        for (int b = 0; b < 8; b++)
        chess_prepare_for_pipelining chess_loop_range(8, 8) {
            aie::vector<bf16, 64> dA = aie::msc(aie::mul(aie::load_v<64>(p),      ones), MB_A, ones).template to_vector<bf16>();
            aie::vector<bf16, 64> dB = aie::msc(aie::mul(aie::load_v<64>(p + 64), ones), MB_B, ones).template to_vector<bf16>();
            aie::vector<bf16, 64> A = aie::exp2<bf16>(aie::mul(dA, exp_scale).template to_vector<float>());
            aie::vector<bf16, 64> B = aie::exp2<bf16>(aie::mul(dB, exp_scale).template to_vector<float>());
            aie::vector<bf16, 64> E0 = aie::concat(aie::filter_even(A, 8), aie::filter_even(B, 8));
            aie::vector<bf16, 64> E1 = aie::concat(aie::filter_odd(A, 8),  aie::filter_odd(B, 8));
            aie::store_v(p,      E0);
            aie::store_v(p + 64, E1);
            sum_acc = aie::mac(sum_acc, E0, ones);
            sum_acc = aie::mac(sum_acc, E1, ones);
            p += 256;
        }
        aie::vector<float, 64> sv = sum_acc.template to_vector<float>();
        aie::vector<float, 32> v32 = aie::concat(
            aie::add(aie::filter_even(sv.extract<32>(0), 1), aie::filter_odd(sv.extract<32>(0), 1)),
            aie::add(aie::filter_even(sv.extract<32>(1), 1), aie::filter_odd(sv.extract<32>(1), 1)));
        aie::vector<float, 16> v16 = aie::add(aie::filter_even(v32, 1), aie::filter_odd(v32, 1));
        aie::vector<float, 8> rs = aie::add(aie::filter_even(v16, 1), aie::filter_odd(v16, 1));
        if (h == 0) rsum0 = rs; else rsum1 = rs;
    }
    aie::accum<accfloat, 16> sum;
    sum.from_vector(aie::concat(rsum0, rsum1));
    sum = aie::mac(sum, aie::load_v<16>(c), aie::load_v<16>(l));
    aie::store_v(l, sum.template to_vector<float>());
}
#endif
#endif
#endif