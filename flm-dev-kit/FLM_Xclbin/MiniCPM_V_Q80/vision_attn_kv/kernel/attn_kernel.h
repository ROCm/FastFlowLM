// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

inline aie::vector<bf16, 16> update(bf16* new_m_local, aie::vector<bf16, 16>& out){
    // s = exp(s - max)
    aie::vector<bf16, 16> Vec = aie::sub(out, *new_m_local);
    //clamp vec to -87 , 88
    // Only the lower clamp: s - max(s) <= 0 always, so the upper bound (88) never bites.
    constexpr bf16 min_clamp = -87.0f;
    Vec = aie::max(Vec, aie::broadcast<bf16, 16>(min_clamp));
    // aie::accum<accfloat, 16> Vec_acc = getExpBf16(Vec);
    // Vec = Vec_acc.template to_vector<bf16>();
    aie::accum<accfloat, 16> Vec_acc = aie::mul(Vec, exp_scale);
    Vec = aie::exp2<bf16>(Vec_acc.template to_vector<float>());
    return Vec;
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
            const T_in *__restrict pK1 = pK + (j + 0) * MMUL::size_B;
            const T_in *__restrict pK2 = pK + (j + 1) * MMUL::size_B;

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

void get_max(bf16*__restrict pS, bf16* m) {

    for (int t = 0; t < 16; t++){
        aie::vector<bf16, 16> S0 = aie::load_v<16>(pS);

        bf16 vm0 = aie::reduce_max(S0);
        bf16 vmax0 = aie::max(vm0, *(m + t));

        *(m + t) = vmax0;
        pS += 16;
    }
}

alignas(aie::vector_decl_align) static const int lane_idx[16] =
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};

// Full (bidirectional) attention has no causal mask to hide the padded tail, so
// keys at or past L_valid must be driven to -inf explicitly: they would
// otherwise score q.0 == 0 and exp(0 - max) is not small.
//
// A 16x16 score block is [q][k] row major - get_max reduces 16 contiguous
// elements into one q row - so the mask is a lane mask, the same for every q.
void mask_tail_and_get_max(bf16*__restrict pS, bf16* m, int k_base, int L_valid) {
    aie::vector<int, 16> idx = aie::load_v<16>(lane_idx);
    aie::vector<int, 16> gidx = aie::add(idx, k_base);
    // keep lane j iff k_base + j < L_valid
    aie::mask<16> keep = aie::lt(gidx, L_valid);

    for (int t = 0; t < 16; t++){
        aie::vector<bf16, 16> S0 = aie::load_v<16>(pS);
        S0 = aie::select(aie::broadcast<bf16, 16>(neg_inf_bf16), S0, keep);
        aie::store_v(pS, S0);

        bf16 vm0 = aie::reduce_max(S0);
        *(m + t) = aie::max(vm0, *(m + t));
        pS += 16;
    }
}

// The tail block's lanes at or past L_valid set to -inf (see mask_tail_and_get_max), no max.
void mask_tail(bf16*__restrict pS, int k_base, int L_valid) {
    aie::vector<int, 16> idx = aie::load_v<16>(lane_idx);
    aie::vector<int, 16> gidx = aie::add(idx, k_base);
    aie::mask<16> keep = aie::lt(gidx, L_valid);
    for (int t = 0; t < 16; t++){
        aie::vector<bf16, 16> S0 = aie::load_v<16>(pS);
        aie::store_v(pS, aie::select(aie::broadcast<bf16, 16>(neg_inf_bf16), S0, keep));
        pS += 16;
    }
}

// Writes one 16x16 block (held as 8 vectors of two rows) back in the order PV wants: per 8-row half,
// [key group][row % 8][key % 8].
static inline void store_reordered(bf16*__restrict p, const aie::vector<bf16, 32> (&L)[8]) {
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; h++){
        const aie::vector<bf16, 64> S0 = aie::concat(L[4 * h], L[4 * h + 1]);
        const aie::vector<bf16, 64> S1 = aie::concat(L[4 * h + 2], L[4 * h + 3]);
        aie::store_v(p + 128 * h, aie::filter_even(S0, 8));
        aie::store_v(p + 128 * h + 32, aie::filter_even(S1, 8));
        aie::store_v(p + 128 * h + 64, aie::filter_odd(S0, 8));
        aie::store_v(p + 128 * h + 96, aie::filter_odd(S1, 8));
    }
}

// Row max over N 16x16 score blocks: an element-wise max across the blocks (two rows per 32-lane vector), then the
// 16 row reductions together by four fold steps (max of the even and odd chunks of 8, 4, 2, 1 lanes), all in
// registers, and one max with m. Max is exact, so only the sign of a zero max could depend on the reduction order.
// Each block is also written back reordered for PV (the old reorder_s pass); attn_softmax works in that order.
void rowmax_blocks(bf16*__restrict pS, bf16* m, int N) {
    aie::vector<bf16, 32> P[8];
    aie::vector<bf16, 32> L[8];
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < 8; k++){
        L[k] = aie::load_v<32>(pS + 32 * k);
        P[k] = L[k];
    }
    store_reordered(pS, L);
    bf16 *p = pS;
    for (int b = 1; b < N; b++){
        p += 256;
        _Pragma("clang loop unroll(full)")
        for (int k = 0; k < 8; k++){
            L[k] = aie::load_v<32>(p + 32 * k);
            P[k] = aie::max(P[k], L[k]);
        }
        store_reordered(p, L);
    }
    aie::vector<bf16, 16> A[8];
    _Pragma("clang loop unroll(full)")
    for (int k = 0; k < 8; k++)
        A[k] = aie::max(aie::filter_even(P[k], 8), aie::filter_odd(P[k], 8));
    aie::vector<bf16, 16> C[4];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; j++){
        const aie::vector<bf16, 32> B = aie::concat(A[2 * j], A[2 * j + 1]);
        C[j] = aie::max(aie::filter_even(B, 4), aie::filter_odd(B, 4));
    }
    aie::vector<bf16, 16> E[2];
    _Pragma("clang loop unroll(full)")
    for (int h = 0; h < 2; h++){
        const aie::vector<bf16, 32> D = aie::concat(C[2 * h], C[2 * h + 1]);
        E[h] = aie::max(aie::filter_even(D, 2), aie::filter_odd(D, 2));
    }
    const aie::vector<bf16, 32> F = aie::concat(E[0], E[1]);
    const aie::vector<bf16, 16> M = aie::max(aie::filter_even(F, 1), aie::filter_odd(F, 1));
    aie::store_v(m, aie::max(M, aie::load_v<16>(m)));
}

// c = exp(prev_m - new_m) for the 16 rows of a tile, as one 16-lane vector: per lane the same ops as the old
// row-by-row version (bf16 sub, clamp to [-87, 88], * log2 e, exp2), which broadcast each row and kept lane 0.
void calculate_c(float* c, bf16* prev_m_local, bf16* new_m_local) {
    constexpr bf16 min_clamp = -87.0f;
    constexpr bf16 max_clamp = 88.0f;
    aie::vector<bf16, 16> correct_vec = aie::sub(aie::load_v<16>(prev_m_local), aie::load_v<16>(new_m_local));
    correct_vec = aie::clamp(correct_vec, aie::broadcast<bf16, 16>(min_clamp), aie::broadcast<bf16, 16>(max_clamp));
    aie::accum<accfloat, 16> correct_acc = aie::mul(correct_vec, exp_scale);
    correct_vec = aie::exp2<bf16>(correct_acc.template to_vector<float>());
    aie::store_v(c, aie::accum<accfloat, 16>(correct_vec).template to_vector<float>());
}

// exp(s - m) in place over N 16x16 blocks: kernel/softmax.cc, its own object because the flag that pipelines it
// (-mllvm --aie-force-postpipeliner) slows the QK / FV mac loops here.
extern "C" void attn_softmax(bf16*__restrict pS, const bf16* new_m_local, int N);
inline void softmax(bf16* pS, bf16* new_m_local, int N) { attn_softmax(pS, new_m_local, N); }

void calculate_l_and_y(float* y, float* l, float* c, bf16*__restrict pS, int N, bool y_zero) {
    // calculate l
    using MMUL = aie::mmul<8, 8, 8, bf16, bf16, accauto>;

    aie::vector<bf16, 64> Ones = aie::broadcast<bf16, 64>(1.0f);
    aie::vector<bf16, MMUL::size_C> acc_C0 = aie::zeros<bf16, MMUL::size_C>(); 
    aie::vector<bf16, MMUL::size_C> acc_C1 = aie::zeros<bf16, MMUL::size_C>(); 
    MMUL C0(acc_C0);
    MMUL C1(acc_C1);

    for (int b = 0; b < N; b++){
        bf16 *pS0 = pS + b * 256;
        bf16 *pS1 = pS0;
        bf16 *pS2 = pS0 + 8 * lk;
        for (int i = 0; i < lk / 8; i++){
            aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
            aie::vector<bf16, 64> S1 = aie::load_v<64>(pS2);

            C0.mac(S0, Ones);
            C1.mac(S1, Ones);

            pS1 += 64;
            pS2 += 64;
        }
    }

    auto sum0 = aie::filter_even(C0.template to_vector<float>(), 4);
    auto sum00 = aie::filter_even(sum0, 2);
    auto sum01 = aie::filter_even(sum00, 1);
    auto sum1 = aie::filter_even(C1.template to_vector<float>(), 4);
    auto sum10 = aie::filter_even(sum1, 2);
    auto sum11 = aie::filter_even(sum10, 1);
    auto sums0 = aie::concat(sum01, sum11);
    aie::accum<accfloat, 16> sum_acc0;
    sum_acc0.from_vector(sums0);

    aie::vector<float, 16> c0_float32 = aie::load_v<16>(c); 
    aie::vector<float, 16> l0_float32 = aie::load_v<16>(l);
    aie::accum<accfloat, 16> l_out0;
    l_out0 = mac_elem_16_accuracy_safe(l0_float32, c0_float32, sum_acc0, 0, 0, 0);
    aie::store_v(l, l_out0.template to_vector<float>());

    // calculate y. y * 1.0 is y, and 0 * c is 0: skip the (emulated fp32) rescale when no row's max moved
    // or nothing has been accumulated yet.
    if (y_zero || aie::equal(c0_float32, aie::broadcast<float, 16>(1.0f))) return;
    for (int i = 0; i < 2; i++){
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
            aie::vector<float, MMUL::size_C> Y = aie::load_v<MMUL::size_C>(pY);
            aie::accum<accfloat, MMUL::size_C> ACC_Y = aie::mul(CORRECT, Y);
            aie::store_v(pY, ACC_Y.template to_vector<float>());
            pY += MMUL::size_C;
        }
    }
}

// Tail of _attn_fv: one d-block (8 columns) against both S row-blocks. head_dim
// 72 makes dh/8 = 9, so the 2-wide column loop below cannot cover the last
// block - stepping it there would read pV one whole block past the buffer.
template <typename T_in, typename T_out, unsigned r, unsigned s, unsigned t>
void _attn_fv_tail(T_out *__restrict pY, T_in *__restrict pS, T_in *__restrict pV, unsigned j) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    T_in *__restrict pV1 = pV + j * 8 * lk;
    T_in *__restrict pS1 = pS + 0 * 8 * lk;
    T_in *__restrict pS2 = pS + 1 * 8 * lk;
    T_out *__restrict pY1 = pY + 0 * 8 * dh + j * MMUL::size_C;
    T_out *__restrict pY2 = pY + 1 * 8 * dh + j * MMUL::size_C;

    aie::vector<T_in, MMUL::size_A> S0 = aie::load_v<MMUL::size_A>(pS1);
    pS1 += MMUL::size_A;
    aie::vector<T_in, MMUL::size_A> S1 = aie::load_v<MMUL::size_A>(pS2);
    pS2 += MMUL::size_A;
    aie::vector<T_in, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV1);
    pV1 += MMUL::size_B;

    MMUL Y00(aie::load_v<MMUL::size_C>(pY1));
    MMUL Y10(aie::load_v<MMUL::size_C>(pY2));

    Y00.mac(S0, V0);
    Y10.mac(S1, V0);

    for (int i = 1; i < lk / 8; i++){
        S0 = aie::load_v<MMUL::size_A>(pS1);
        pS1 += MMUL::size_A;
        S1 = aie::load_v<MMUL::size_A>(pS2);
        pS2 += MMUL::size_A;
        V0 = aie::load_v<MMUL::size_B>(pV1);
        pV1 += MMUL::size_B;

        Y00.mac(S0, V0);
        Y10.mac(S1, V0);
    }

    aie::store_v(pY1, Y00.template to_vector<T_out>());
    aie::store_v(pY2, Y10.template to_vector<T_out>());
}

template <typename T_in, typename T_out, unsigned r, unsigned s, unsigned t>
void _attn_fv(T_out *__restrict pY, T_in *__restrict pS, T_in *__restrict pV) {
    using MMUL = aie::mmul<r, s, t, T_in, T_in, accauto>;

    for (int it = 0; it < 2; it += 2){
        T_out *__restrict pY1 = pY + (it + 0) * 8 * dh;
        T_out *__restrict pY2 = pY + (it + 1) * 8 * dh;

        // pairs only: 0,2,4,6 for dh/8 == 9. the odd last block is the tail.
        for (unsigned j = 0; j + 1 < d_blocks; j += 2){
            T_in *__restrict pV1 = pV + (j + 0) * 8 * lk;
            T_in *__restrict pV2 = pV + (j + 1) * 8 * lk;
            T_in *__restrict pS1 = pS + (it + 0) * 8 * lk;
            T_in *__restrict pS2 = pS + (it + 1) * 8 * lk;

            aie::vector<T_in, MMUL::size_A> S0 = aie::load_v<MMUL::size_A>(pS1);
            pS1 += MMUL::size_A;
            aie::vector<T_in, MMUL::size_A> S1 = aie::load_v<MMUL::size_A>(pS2);
            pS2 += MMUL::size_A;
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
            Y10.mac(S1, V0);
            Y11.mac(S1, V1);

            for (int i = 1; i < lk / 8; i++){
                S0 = aie::load_v<MMUL::size_A>(pS1);
                pS1 += MMUL::size_A;
                S1 = aie::load_v<MMUL::size_A>(pS2);
                pS2 += MMUL::size_A;
                V0 = aie::load_v<MMUL::size_B>(pV1);
                pV1 += MMUL::size_B;
                V1 = aie::load_v<MMUL::size_B>(pV2);
                pV2 += MMUL::size_B;

                Y00.mac(S0, V0);    
                Y01.mac(S0, V1);
                Y10.mac(S1, V0);
                Y11.mac(S1, V1);
            }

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

    if constexpr (d_blocks & 1){
        _attn_fv_tail<T_in, T_out, r, s, t>(pY, pS, pV, d_blocks - 1);
    }
}

// 1 / l per row. aie::inv is a scalar instruction per element; a short rolled loop keeps the code small.
void calculate_l(float *l) {
    _Pragma("clang loop unroll(disable)")
    for (int i = 0; i < lq / 8; i++){
        aie::vector<float, 8> l_vec = aie::load_v<8>(l);
        l_vec = aie::inv(l_vec);
        aie::store_v(l, l_vec);
        l += 8;
    }
}

// o (8 rows x 8 columns, bf16) = y * (1 / l): each row's 1 / l repeated over its 8 columns, built by three
// self-interleaves of the 8 values instead of eight broadcasts and inserts.
void scale_div_aie(bf16* o, float *l, float *y) {
    constexpr int vec_factor = 64;
    const aie::vector<float, 8> L8 = aie::load_v<8>(l);
    const auto L16 = aie::interleave_zip(L8, L8, 1);
    const aie::vector<float, 16> L16v = aie::concat(L16.first, L16.second);
    const auto L32 = aie::interleave_zip(L16v, L16v, 2);
    const aie::vector<float, 32> L32v = aie::concat(L32.first, L32.second);
    const auto L64 = aie::interleave_zip(L32v, L32v, 4);
    const aie::vector<float, vec_factor> LL00 = aie::concat(L64.first, L64.second);

    aie::vector<float, vec_factor> Y00 = aie::load_v<vec_factor>(y);
    aie::accum<accfloat, vec_factor> Y00_acc;
    Y00_acc.from_vector(Y00);
    aie::accum<accfloat, vec_factor> AL00 = aie::mul(Y00_acc.template to_vector<float>(), LL00);
    aie::store_v(o, AL00.template to_vector<bf16>());
}
