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
    for (int b = 0; b < 16; b++){
        for (int q = 0; q < lq; q++){
            aie::vector<bf16, 8> s_vec = aie::load_v<8>(pS);
            aie::vector<bf16, 8> Vec = aie::sub(s_vec, *(new_m_local + q));
            aie::accum<accfloat, 8> Vec_acc = aie::mul(Vec, exp_scale);
            Vec = aie::exp2<bf16>(Vec_acc.template to_vector<float>()); // f = exp(s - max)
            aie::store_v(pS, Vec);
            pS += 8;
        }
    }
}

#if defined(__chess__)
alignas(aie::vector_decl_align) int idx_array[8] = {7, 6, 5, 4, 3, 2, 1, 0};
#endif
void apply_mask_and_get_max(
    bf16*__restrict pS,
    bf16*__restrict m,
    int pointer_block_inner_k,
    int pointer_block_inner_q,
    int pointer_block_inner_k_current
){
#ifndef __chess__
    // Build the descending index {7..0} at runtime instead of from a
    // statically-initialized global. Under Peano the global's init data lands in
    // a combined .data/.bss PT_LOAD (FileSiz<MemSiz) that the aie-rt CDO loader
    // does not initialize correctly (reads as garbage); a runtime-built index
    // has no static-init dependency. (chess loads the global fine.)
    alignas(aie::vector_decl_align) int idx_array[8];
    for (int z = 0; z < 8; z++) idx_array[z] = 7 - z;
#endif
    aie::vector<int, 8> idx_vec = aie::load_v<8>(idx_array);
    aie::vector<int, lk> l_vec = aie::broadcast<int, lk>(pointer_block_inner_k);
    l_vec = aie::add(l_vec, idx_vec);
    aie::vector<int, lk> r_vec = aie::broadcast<int, lk>(pointer_block_inner_q);
    r_vec = aie::add(r_vec, idx_vec);

    for (int i = 0; i < lq; i++){
        int current_idx = pointer_block_inner_k_current + 7 - i;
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

void calculate_l(float* l, float*__restrict c, bf16*__restrict pS) {
    // calculate l
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;

    // calculte l = correct * l_left + sum(f)
    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);
    aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>(); 
    MMUL C0(acc_C0);

    for (int b = 0; b < 16; b++){
        bf16 *pS1 = pS + b * 64;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);

        C0.mac(S0, Ones);
    }

    auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
    auto sum00 = aie::filter_even(sum0, 2);
    auto sum01 = aie::filter_even(sum00, 1);
    aie::accum<accfloat, 8> sum;
    sum.from_vector(sum01);

    aie::vector<float, 8> c_float32 = aie::load_v<8>(c);
    aie::vector<float, 8> l_float32 = aie::load_v<8>(l);
    sum = aie::mac(sum, c_float32, l_float32);
    aie::store_v(l, sum.template to_vector<float>());
}

void calculate_y(float* y, float* c) {
    // calculate y
    aie::vector<float, 8> c0 = aie::broadcast<float, 8>(c[0]);
    aie::vector<float, 8> c1 = aie::broadcast<float, 8>(c[1]);
    aie::vector<float, 8> c2 = aie::broadcast<float, 8>(c[2]);
    aie::vector<float, 8> c3 = aie::broadcast<float, 8>(c[3]);  
    aie::vector<float, 8> c4 = aie::broadcast<float, 8>(c[4]);  
    aie::vector<float, 8> c5 = aie::broadcast<float, 8>(c[5]);  
    aie::vector<float, 8> c6 = aie::broadcast<float, 8>(c[6]);  
    aie::vector<float, 8> c7 = aie::broadcast<float, 8>(c[7]);  
    aie::vector<float, 64> CORRECT = aie::concat(c0, c1, c2, c3, c4, c5, c6, c7);

    float* pY = y;
    for (unsigned j = 0; j < dh / 8; j += 1){
        aie::vector<float, 64> Y = aie::load_v<64>(pY);
        aie::accum<accfloat, 64> ACC_Y = aie::mul(CORRECT, Y);
        aie::store_v(pY, ACC_Y.template to_vector<float>());
        pY += 64;
    }
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_fv(T_out *__restrict pY, T_in *__restrict pS, T_in *__restrict pV) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    // load S and reorder s from 16 x 16 to 8 x 8 x 4
    aie::vector<T_in, 64> S0 = aie::load_v<64>(pS);

    T_out *__restrict pY1 = pY;

    for (unsigned j = 0; j < colB; j += 2)
    {
        T_in *__restrict pV1 = pV + j * MMUL::size_B * colA;
        T_in *__restrict pV2 = pV + (j + 1) * MMUL::size_B * colA;

        aie::vector<T_in, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV1);
        aie::vector<T_in, MMUL::size_B> V1 = aie::load_v<MMUL::size_B>(pV2);

        aie::vector<T_out, MMUL::size_C> acc_Y00 = aie::load_v<MMUL::size_C>(pY1);
        aie::vector<T_out, MMUL::size_C> acc_Y01 = aie::load_v<MMUL::size_C>(pY1 + MMUL::size_C);

        MMUL Y00(acc_Y00);
        MMUL Y01(acc_Y01);

        Y00.mac(S0, V0);
        Y01.mac(S0, V1);

        aie::store_v(pY1, Y00.template to_vector<T_out>());
        pY1 += MMUL::size_C;
        aie::store_v(pY1, Y01.template to_vector<T_out>());
        pY1 += MMUL::size_C;
    }
}

template <typename T_in, typename T_out, unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
void _attn_qk(T_out *__restrict pS, T_in *__restrict pQ, T_in *__restrict pK) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    for (unsigned z = 0; z < rowA; z += 1){
        T_out *__restrict pS1 = pS + (z * colB + 0) * MMUL::size_C;

        for (unsigned j = 0; j < colB; j += 1){
            const T_in *__restrict pQ1 = pQ + (z * colA + 0) * MMUL::size_A;
            const T_in *__restrict pK1 = pK + (0 * colB + j) * MMUL::size_B;

            aie::vector<T_in, MMUL::size_A> Q0 = aie::load_v<MMUL::size_A>(pQ1);
            pQ1 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_B> K00 = aie::load_v<MMUL::size_B>(pK1);
            aie::vector<T_in, MMUL::size_B> K0 = aie::transpose(K00, 8, 8);
            pK1 += MMUL::size_B * colB;

            aie::vector<T_out, MMUL::size_C> acc_C00 = aie::zeros<T_out, MMUL::size_C>(); 

            MMUL C00(acc_C00);

            C00.mac(Q0, K0);

            for (unsigned i = 1; i < colA; ++i){
                Q0 = aie::load_v<MMUL::size_A>(pQ1);
                pQ1 += MMUL::size_A;
                K00 = aie::load_v<MMUL::size_B>(pK1);
                K0 = aie::transpose(K00, 8, 8);
                pK1 += MMUL::size_B * colB;

                C00.mac(Q0, K0);
            }

            aie::store_v(pS1, C00.template to_vector<T_out>());
            pS1 += MMUL::size_C;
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
// ---- Fast native-bfp16 DH=512 attention helpers ----
static __attribute__((noinline)) void
pack_q_bfp16_512(uint8 *__restrict dst, const bf16 *__restrict src) {
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)dst);
    for (int i = 0; i < 16; i++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src)));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src + 64)));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src + 128)));
        wo << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(src + 192)));
        src += 256;
    }
}

static __attribute__((noinline)) void
pack_k_bfp16_inplace_512(bf16 *pK) {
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
pack_v_bfp16_inplace_512(bf16 *pV) {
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
_attn_qk_bfp16_512(bf16 *__restrict pS, const uint8 *__restrict pQ, const uint8 *__restrict pK) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> qst((const bfp16ebs8 *)pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> kst((const bfp16ebs8 *)pK);
    // Two independent accumulators hide the MAC pipeline latency for 1x1 tiles
    v64accfloat c0 = ::mul_8x8_8x8T(qst.pop(), kst.pop());
    v64accfloat c1 = ::mul_8x8_8x8T(qst.pop(), kst.pop());
    for (int i = 1; i < 32; i++)
    chess_prepare_for_pipelining chess_loop_range(31, 31) {
        c0 = ::mac_8x8_8x8T(qst.pop(), kst.pop(), c0);
        c1 = ::mac_8x8_8x8T(qst.pop(), kst.pop(), c1);
    }
    aie::accum<accfloat, 64> a0(c0), a1(c1);
    aie::store_v(pS, aie::add(a0, a1).template to_vector<bf16>());
}

static __attribute__((noinline)) void
apply_softmax_fast_512(bf16 *__restrict pS, const bf16 *__restrict new_m_local) {
    const aie::vector<bf16, 64> MB = aie::concat(
        aie::broadcast<bf16, 8>(new_m_local[0]), aie::broadcast<bf16, 8>(new_m_local[1]),
        aie::broadcast<bf16, 8>(new_m_local[2]), aie::broadcast<bf16, 8>(new_m_local[3]),
        aie::broadcast<bf16, 8>(new_m_local[4]), aie::broadcast<bf16, 8>(new_m_local[5]),
        aie::broadcast<bf16, 8>(new_m_local[6]), aie::broadcast<bf16, 8>(new_m_local[7]));
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    for (int b = 0; b < 16; b++)
    chess_prepare_for_pipelining chess_loop_range(16, 16) {
        aie::vector<bf16, 64> x = aie::load_v<64>(pS);
        aie::vector<bf16, 64> diff = aie::msc(aie::mul(x, ones), MB, ones).template to_vector<bf16>();
        aie::vector<bf16, 64> ex = aie::exp2<bf16>(aie::mul(diff, exp_scale).template to_vector<float>());
        aie::store_v(pS, ex);
        pS += 64;
    }
}

static __attribute__((noinline)) void
calculate_c_fast_512(float *__restrict c, const bf16 *__restrict prev_m, const bf16 *__restrict new_m) {
    aie::vector<bf16, 8> d = aie::sub(aie::load_v<8>(prev_m), aie::load_v<8>(new_m));
    aie::vector<bf16, 8> ex = aie::exp2<bf16>(aie::mul(d, exp_scale).template to_vector<float>());
    aie::accum<accfloat, 8> a(ex);
    aie::store_v(c, a.template to_vector<float>());
}

static __attribute__((noinline)) void
calculate_y_fast_512(float *__restrict y, const float *__restrict c) {
    const aie::vector<float, 64> CORRECT = aie::concat(
        aie::broadcast<float, 8>(c[0]), aie::broadcast<float, 8>(c[1]),
        aie::broadcast<float, 8>(c[2]), aie::broadcast<float, 8>(c[3]),
        aie::broadcast<float, 8>(c[4]), aie::broadcast<float, 8>(c[5]),
        aie::broadcast<float, 8>(c[6]), aie::broadcast<float, 8>(c[7]));
    for (int j = 0; j < 64; j++)
    chess_prepare_for_pipelining chess_loop_range(64, 64) {
        aie::accum<accfloat, 64> acc = aie::mul(CORRECT, aie::load_v<64>(y));
        aie::store_v(y, acc.template to_vector<float>());
        y += 64;
    }
}

static __attribute__((noinline)) void
_attn_fv_bfp16_512(float *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV) {
    const v64bfp16ebs8 S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vst((const bfp16ebs8 *)pV);
    float *__restrict pYr = pY;
    float *__restrict pYw = pY;
    aie::accum<accfloat, 64> a0, a1;
    a0.from_vector(aie::load_v<64>(pYr)); pYr += 64;
    a1.from_vector(aie::load_v<64>(pYr)); pYr += 64;
    v64accfloat c0 = ::mac_8x8_8x8T(S0, vst.pop(), a0);
    v64accfloat c1 = ::mac_8x8_8x8T(S0, vst.pop(), a1);
    for (int j = 1; j < 32; j++)
    chess_prepare_for_pipelining chess_loop_range(31, 31) {
        a0.from_vector(aie::load_v<64>(pYr)); pYr += 64;
        a1.from_vector(aie::load_v<64>(pYr)); pYr += 64;
        v64accfloat n0 = ::mac_8x8_8x8T(S0, vst.pop(), a0);
        v64accfloat n1 = ::mac_8x8_8x8T(S0, vst.pop(), a1);
        aie::store_v(pYw, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pYw += 64;
        aie::store_v(pYw, aie::accum<accfloat, 64>(c1).template to_vector<float>()); pYw += 64;
        c0 = n0;
        c1 = n1;
    }
    aie::store_v(pYw, aie::accum<accfloat, 64>(c0).template to_vector<float>()); pYw += 64;
    aie::store_v(pYw, aie::accum<accfloat, 64>(c1).template to_vector<float>());
}

#ifdef GEMMA4_ATTN_2H
static __attribute__((noinline)) void
calculate_y_bf16_512(bf16 *__restrict y, const float *__restrict c) {
    const aie::vector<bf16, 64> C = aie::concat(
        aie::broadcast<bf16, 8>((bf16)c[0]), aie::broadcast<bf16, 8>((bf16)c[1]),
        aie::broadcast<bf16, 8>((bf16)c[2]), aie::broadcast<bf16, 8>((bf16)c[3]),
        aie::broadcast<bf16, 8>((bf16)c[4]), aie::broadcast<bf16, 8>((bf16)c[5]),
        aie::broadcast<bf16, 8>((bf16)c[6]), aie::broadcast<bf16, 8>((bf16)c[7]));
    for (int j = 0; j < 64; j++)
    chess_prepare_for_pipelining chess_loop_range(64, 64) {
        aie::store_v(y, aie::mul(C, aie::load_v<64>(y)).template to_vector<bf16>());
        y += 64;
    }
}

static __attribute__((noinline)) void
_attn_fv_bfp16_bf16_512(bf16 *__restrict pY, const bf16 *__restrict pS, const uint8 *__restrict pV) {
    const v64bfp16ebs8 S0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pS)));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vst((const bfp16ebs8 *)pV);
    bf16 *__restrict pYr = pY, *__restrict pYw = pY;
    aie::accum<accfloat, 64> a0(aie::load_v<64>(pYr)); pYr += 64;
    aie::accum<accfloat, 64> a1(aie::load_v<64>(pYr)); pYr += 64;
    v64accfloat c0 = ::mac_8x8_8x8T(S0, vst.pop(), a0);
    v64accfloat c1 = ::mac_8x8_8x8T(S0, vst.pop(), a1);
    for (int j = 1; j < 32; j++)
    chess_prepare_for_pipelining chess_loop_range(31, 31) {
        a0.from_vector(aie::load_v<64>(pYr)); pYr += 64;
        a1.from_vector(aie::load_v<64>(pYr)); pYr += 64;
        v64accfloat n0 = ::mac_8x8_8x8T(S0, vst.pop(), a0);
        v64accfloat n1 = ::mac_8x8_8x8T(S0, vst.pop(), a1);
        aie::store_v(pYw, aie::accum<accfloat, 64>(c0).template to_vector<bf16>()); pYw += 64;
        aie::store_v(pYw, aie::accum<accfloat, 64>(c1).template to_vector<bf16>()); pYw += 64;
        c0 = n0;
        c1 = n1;
    }
    aie::store_v(pYw, aie::accum<accfloat, 64>(c0).template to_vector<bf16>()); pYw += 64;
    aie::store_v(pYw, aie::accum<accfloat, 64>(c1).template to_vector<bf16>());
}

static inline void scale_div_bf16_512(bf16 *__restrict o, const bf16 *__restrict l, const bf16 *__restrict y) {
    const aie::vector<bf16, 64> LL = aie::concat(
        aie::broadcast<bf16, 8>(l[0]), aie::broadcast<bf16, 8>(l[1]),
        aie::broadcast<bf16, 8>(l[2]), aie::broadcast<bf16, 8>(l[3]),
        aie::broadcast<bf16, 8>(l[4]), aie::broadcast<bf16, 8>(l[5]),
        aie::broadcast<bf16, 8>(l[6]), aie::broadcast<bf16, 8>(l[7]));
    aie::store_v(o, aie::mul(aie::load_v<64>(y), LL).template to_vector<bf16>());
}

// Fast 64-wide mask + max for 8x8 S tile (all 64 elems in ONE vector op!)
static __attribute__((noinline)) void
mask_max_fast_512(bf16 *__restrict pS, bf16 *__restrict pM,
                  const aie::vector<int16, 64> &D, int hi, int lo) {
    aie::vector<bf16, 64> sv = aie::load_v<64>(pS);
    if (!(hi >= 15 && lo <= -15)) {
        hi = hi > 64 ? 64 : (hi < -64 ? -64 : hi);
        lo = lo > 64 ? 64 : (lo < -64 ? -64 : lo);
        aie::mask<64> keep = aie::le(D, (int16)hi) & aie::gt(D, (int16)lo);
        sv = aie::select(bf16(-0x1.FEp127f), sv, keep);
        aie::store_v(pS, sv);
    }
    aie::store_v(pM, aie::max(aie::load_v<64>(pM), sv));
}

// Fused softmax + fp32 row-sum l = c*l + sum(f) in ONE pass for 8x128 S (16 blocks of 64)
static __attribute__((noinline)) void
softmax_l_fast_512(bf16 *__restrict pS, const bf16 *__restrict new_m_local,
                   float *__restrict l, const float *__restrict c) {
    const aie::vector<bf16, 64> MB = aie::concat(
        aie::broadcast<bf16, 8>(new_m_local[0]), aie::broadcast<bf16, 8>(new_m_local[1]),
        aie::broadcast<bf16, 8>(new_m_local[2]), aie::broadcast<bf16, 8>(new_m_local[3]),
        aie::broadcast<bf16, 8>(new_m_local[4]), aie::broadcast<bf16, 8>(new_m_local[5]),
        aie::broadcast<bf16, 8>(new_m_local[6]), aie::broadcast<bf16, 8>(new_m_local[7]));
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    aie::accum<accfloat, 64> sum_acc(aie::zeros<bf16, 64>());
#ifdef GEMMA4_ATTN_KV4
    constexpr int N_BLK = 8;
#else
    constexpr int N_BLK = 16;
#endif
    for (int b = 0; b < N_BLK; b++)
    chess_prepare_for_pipelining chess_loop_range(N_BLK, N_BLK) {
        aie::vector<bf16, 64> x = aie::load_v<64>(pS);
        aie::vector<bf16, 64> diff = aie::msc(aie::mul(x, ones), MB, ones).template to_vector<bf16>();
        aie::vector<bf16, 64> ex = aie::exp2<bf16>(aie::mul(diff, exp_scale).template to_vector<float>());
        aie::store_v(pS, ex);
        sum_acc = aie::mac(sum_acc, ex, ones);
        pS += 64;
    }
    aie::vector<float, 64> sv = sum_acc.template to_vector<float>();
    aie::vector<float, 32> v32 = aie::concat(
        aie::add(aie::filter_even(sv.extract<32>(0), 1), aie::filter_odd(sv.extract<32>(0), 1)),
        aie::add(aie::filter_even(sv.extract<32>(1), 1), aie::filter_odd(sv.extract<32>(1), 1)));
    aie::vector<float, 16> v16 = aie::add(aie::filter_even(v32, 1), aie::filter_odd(v32, 1));
    aie::vector<float, 8> rs = aie::add(aie::filter_even(v16, 1), aie::filter_odd(v16, 1));
    aie::accum<accfloat, 8> sum;
    sum.from_vector(rs);
    sum = aie::mac(sum, aie::load_v<8>(c), aie::load_v<8>(l));
    aie::store_v(l, sum.template to_vector<float>());
}
#endif
#endif
#endif