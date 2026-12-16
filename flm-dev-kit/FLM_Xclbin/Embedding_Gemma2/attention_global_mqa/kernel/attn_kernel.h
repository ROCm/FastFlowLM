// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

void apply_softmax(
    bf16*__restrict pS,
    bf16*__restrict new_m_local
){
    const bf16*__restrict p_in = pS;
    bf16*__restrict p_out = pS;
#if !defined(__chess__)
    // Peano: a key block's 16 rows x 16 keys are 256 values in a row, so do 4 rows per 64-lane vector
    // (same per-lane math as the 16-lane loop below).
    for (int g = 0; g < lq / 4; g++){
        const aie::vector<bf16, 64> m4 = aie::concat(aie::broadcast<bf16, 16>(new_m_local[4 * g]),
                                                     aie::broadcast<bf16, 16>(new_m_local[4 * g + 1]),
                                                     aie::broadcast<bf16, 16>(new_m_local[4 * g + 2]),
                                                     aie::broadcast<bf16, 16>(new_m_local[4 * g + 3]));
        for (int b = 0; b < 8; b++){
            aie::vector<bf16, 64> s_vec = aie::load_v<64>(p_in + b * lq * lk + g * 4 * lk);
            aie::accum<accfloat, 64> x = aie::mac(aie::mul(m4, neg_exp_scale), s_vec, exp_scale);
            aie::store_v(p_out + b * lq * lk + g * 4 * lk, aie::exp2<bf16>(x.template to_vector<float>()));
        }
    }
    return;
#endif
    for (int q = 0; q < lq; q++){
        aie::accum<accfloat, 16> minus_m = aie::mul(aie::broadcast<bf16, 16>(new_m_local[q]), neg_exp_scale);
        for (int b = 0; b < 8; b++)
        chess_prepare_for_pipelining chess_loop_range(8, 8)
        {
            aie::vector<bf16, 16> s_vec = aie::load_v<16>(p_in + b * lq * lk + q * lk);
            aie::accum<accfloat, 16> x = aie::mac(minus_m, s_vec, exp_scale);
            aie::store_v(p_out + b * lq * lk + q * lk, aie::exp2<bf16>(x.template to_vector<float>()));
        }
    }
}

// c = exp(prev_m - new_m) per row; exactly 1 where the running max was kept.
// Returns true if any row needs the y / l rescale.
bool calculate_c(float* c, bf16* prev_m_local, bf16* new_m_local) {
    aie::vector<bf16, lq> prev_m = aie::load_v<lq>(prev_m_local);
    aie::vector<bf16, lq> new_m = aie::load_v<lq>(new_m_local);
    aie::mask<lq> moved = aie::neq(prev_m, new_m);
    aie::vector<bf16, lq> diff = aie::sub(prev_m, new_m);
    aie::accum<accfloat, lq> diff_acc = aie::mul(diff, exp_scale);
    aie::vector<bf16, lq> correct = aie::exp2<bf16>(diff_acc.template to_vector<float>());
    aie::accum<accfloat, lq> correct_acc;
    correct_acc.from_vector(correct);
    aie::vector<float, lq> c_vec = aie::select(aie::broadcast<float, lq>(1.0f), correct_acc.template to_vector<float>(), moved);
    aie::store_v(c, c_vec);
#if !defined(__chess__)
    // Peano: one vector compare instead of a scalar loop (same test: any c not exactly 1.0f)
    aie::vector<int32, lq> c_int = aie::load_v<lq>((const int32*)c);
    return !aie::eq(c_int, aie::broadcast<int32, lq>(0x3F800000)).full();
#else
    const int* c_bits = (const int*)c;
    int moved_rows = 0;
    for (int i = 0; i < lq; i++){
        moved_rows += (c_bits[i] != 0x3F800000);
    }
    return moved_rows > 0;
#endif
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

#if !defined(__chess__)
    // Peano: what the emulated mmul::mac does (A and transpose(B) to bfp16, native mac), with the constant B
    // converted once instead of on every mac
    using ACC = aie::accum<accfloat, 64>;
    const auto ones_bfp = ::to_v64bfp16ebs8(ACC(aie::transpose(Ones, 8, 8)));
    ACC acc0(acc_C0);
    ACC acc1(acc_C1);
    for (int b = 0; b < 8; b++){
        bf16 *pS1 = pS + b * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(pS1);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(pS1 + 64);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(pS1 + 128);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(pS1 + 192);

        acc0 = ::mac_8x8_8x8T_conf(::to_v64bfp16ebs8(ACC(S0)), ones_bfp, acc0, 0, 0, 0);
        acc1 = ::mac_8x8_8x8T_conf(::to_v64bfp16ebs8(ACC(S2)), ones_bfp, acc1, 0, 0, 0);

        acc0 = ::mac_8x8_8x8T_conf(::to_v64bfp16ebs8(ACC(S1)), ones_bfp, acc0, 0, 0, 0);
        acc1 = ::mac_8x8_8x8T_conf(::to_v64bfp16ebs8(ACC(S3)), ones_bfp, acc1, 0, 0, 0);
    }
    C0 = MMUL(acc0.template to_vector<float>());
    C1 = MMUL(acc1.template to_vector<float>());
#else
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
#endif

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

// Global: every query sees every key k < L_valid; keys at or past L_valid (padding) become the most negative bf16. Folds
// the kept scores of the 16 x 16 tile at key k_cur into the running max m.
void apply_mask_and_get_max(bf16*__restrict pS, bf16*__restrict m, int k_cur, int L_valid) {
    if (k_cur + lk <= L_valid){
        // the 16 x 16 tile and running max are 256 values in a row, 64 lanes at a time
        for (int i = 0; i < lq * lk / 64; i++){
            aie::vector<bf16, 64> s_vec = aie::load_v<64>(pS + i * 64);
            aie::vector<bf16, 64> m_vec = aie::load_v<64>(m + i * 64);
            aie::store_v(m + i * 64, aie::max(m_vec, s_vec));
        }
        return;
    }
    // Built on each call: Peano's loader does not initialize globals.
    alignas(aie::vector_decl_align) int idx_array[16];
    for (int z = 0; z < 16; z++) idx_array[z] = 15 - z;
    aie::vector<int, 16> idx_vec = aie::load_v<16>(idx_array);
    // k_cur + z < L_valid <=> 15 - z > k_cur + 15 - L_valid
    aie::mask<lk> keep = aie::lt(k_cur + 15 - L_valid, idx_vec);
    for (int i = 0; i < lq; i++){
        aie::vector<bf16, lk> s_vec = aie::select(bf16(-0x1.FEp127f), aie::load_v<lk>(pS), keep);
        aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m);
        aie::store_v(pS, s_vec);
        aie::store_v(m, aie::max(m_vec, s_vec));
        pS += lk;
        m += lk;
    }
}

// One piece of S = q K^T for a 16-key tile: dh blocks [16 pc, 16 pc + 16) of the 16 rows (pQ) and 16 keys (pK), both
// bfp16 tiles [16 dh blocks][2][72 B]. The partial tile carries over the 4 pieces in acc (fp32); the last piece writes
// the bf16 tile [16 rows][16 keys] to pS. Same math as aie::mmul<8, 8, 8, bf16, bf16> built with
// AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, minus its conversions.
void _attn_qk_piece(float *__restrict acc, bf16 *__restrict pS, const bfp16ebs8 *__restrict pQ, const bfp16ebs8 *__restrict pK,
                    bool first, bool last) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ(pQ);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK(pK);

    ACC C00, C01, C10, C11;
    if (first){
        C00 = ACC(aie::zeros<bf16, 64>());
        C01 = ACC(aie::zeros<bf16, 64>());
        C10 = ACC(aie::zeros<bf16, 64>());
        C11 = ACC(aie::zeros<bf16, 64>());
    } else {
        C00.from_vector(aie::load_v<64>(acc));
        C01.from_vector(aie::load_v<64>(acc + 64));
        C10.from_vector(aie::load_v<64>(acc + 128));
        C11.from_vector(aie::load_v<64>(acc + 192));
    }

    // two k steps per iteration: Peano emits 8 MMULs in 10 bundles this way (4 in 8 for one step)
    for (unsigned i = 0; i < 16; i += 2)
    chess_prepare_for_pipelining chess_loop_range(8, 8) {
        aie::block_vector<bfp16ebs8, 64> Q0a = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> Q1a = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> K0a = sK.pop();
        aie::block_vector<bfp16ebs8, 64> K1a = sK.pop();
        aie::block_vector<bfp16ebs8, 64> Q0b = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> Q1b = sQ.pop();
        aie::block_vector<bfp16ebs8, 64> K0b = sK.pop();
        aie::block_vector<bfp16ebs8, 64> K1b = sK.pop();

        C00 = mac_8x8_8x8T(Q0a, K0a, C00);
        C01 = mac_8x8_8x8T(Q0a, K1a, C01);
        C10 = mac_8x8_8x8T(Q1a, K0a, C10);
        C11 = mac_8x8_8x8T(Q1a, K1a, C11);
        C00 = mac_8x8_8x8T(Q0b, K0b, C00);
        C01 = mac_8x8_8x8T(Q0b, K1b, C01);
        C10 = mac_8x8_8x8T(Q1b, K0b, C10);
        C11 = mac_8x8_8x8T(Q1b, K1b, C11);
    }
    if (!last){
        aie::store_v(acc, C00.template to_vector<float>());
        aie::store_v(acc + 64, C01.template to_vector<float>());
        aie::store_v(acc + 128, C10.template to_vector<float>());
        aie::store_v(acc + 192, C11.template to_vector<float>());
        return;
    }
    auto mout0 = aie::interleave_zip(C00.template to_vector<bf16>(), C01.template to_vector<bf16>(), 8);
    auto mout1 = aie::interleave_zip(C10.template to_vector<bf16>(), C11.template to_vector<bf16>(), 8);

    aie::store_v(pS, mout0.first);
    aie::store_v(pS + 64, mout0.second);
    aie::store_v(pS + 128, mout1.first);
    aie::store_v(pS + 192, mout1.second);
}

// The softmax tiles of a 128-key block (after reorder_s) as bfp16 blocks into p: [key tile 0..7][P0 P1 P2 P3][72 B]
void convert_p_bfp16(bfp16ebs8 *__restrict p, const bf16 *__restrict s) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(p);
    for (int kt = 0; kt < 8; kt++){
        const bf16 *t = s + kt * 256;
        aie::block_vector<bfp16ebs8, 64> P0 = ACC(aie::load_v<64>(t)).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P1 = ACC(aie::load_v<64>(t + 64)).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P2 = ACC(aie::load_v<64>(t + 128)).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P3 = ACC(aie::load_v<64>(t + 192)).template to_vector<bfp16ebs8>();
        out << P0;
        out << P1;
        out << P2;
        out << P3;
    }
}

// y += P V for one piece of V^T: dh blocks 2 j and 2 j + 1 of all 128 keys of the block, [key tile 0..7][V00 V01 V10 V11]
// [72 B] (V00: dh block 2 j, keys 0-7 of the tile; V01: keys 8-15; V10 / V11: dh block 2 j + 1). The four y tiles stay in
// the accumulators over the 8 key tiles.
void _attn_pv_pair(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v, int j) {
    using ACC = aie::accum<accfloat, 64>;
    constexpr unsigned size_C = 64;
    float *__restrict pY1 = y + 2 * j * size_C;
    float *__restrict pY2 = pY1 + (dh / 8) * size_C;
    ACC Y00(aie::load_v<size_C>(pY1));
    ACC Y01(aie::load_v<size_C>(pY1 + size_C));
    ACC Y10(aie::load_v<size_C>(pY2));
    ACC Y11(aie::load_v<size_C>(pY2 + size_C));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV(v);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP(pb);
    for (int kt = 0; kt < 8; kt++)
    chess_prepare_for_pipelining chess_loop_range(8, 8) {
        aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
        aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
        aie::block_vector<bfp16ebs8, 64> V10 = sV.pop();
        aie::block_vector<bfp16ebs8, 64> V11 = sV.pop();
        aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
        aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
        aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
        aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();

        Y00 = mac_8x8_8x8T(P0, V00, Y00);
        Y01 = mac_8x8_8x8T(P0, V10, Y01);
        Y10 = mac_8x8_8x8T(P2, V00, Y10);
        Y11 = mac_8x8_8x8T(P2, V10, Y11);

        Y00 = mac_8x8_8x8T(P1, V01, Y00);
        Y01 = mac_8x8_8x8T(P1, V11, Y01);
        Y10 = mac_8x8_8x8T(P3, V01, Y10);
        Y11 = mac_8x8_8x8T(P3, V11, Y11);
    }
    aie::store_v(pY1, Y00.template to_vector<float>());
    aie::store_v(pY1 + size_C, Y01.template to_vector<float>());
    aie::store_v(pY2, Y10.template to_vector<float>());
    aie::store_v(pY2 + size_C, Y11.template to_vector<float>());
}

// one 2304-byte piece, 64 bytes at a time
void copy_piece(uint8_t *__restrict dst, const uint8_t *__restrict src) {
    for (int i = 0; i < piece_bytes / 64; i++){
        aie::store_v(dst + i * 64, aie::load_v<64>(src + i * 64));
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