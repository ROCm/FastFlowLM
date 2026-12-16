// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

// The S of a 16-key tile is four 8 x 8 tiles, [rows 0-7 keys 0-7][rows 0-7 keys 8-15][rows 8-15 keys 0-7][rows 8-15 keys
// 8-15], lane r * 8 + z (as the QK MMULs leave them). The running max m of the 16 rows is two such tiles (rows 0-7, rows
// 8-15): lane r * 8 + z holds the max of row r over the lanes z seen so far.

// lane r * 8 + z = v[r]
inline aie::vector<bf16, 64> rows8(const bf16 *v) {
    return aie::concat(aie::broadcast<bf16, 8>(v[0]), aie::broadcast<bf16, 8>(v[1]), aie::broadcast<bf16, 8>(v[2]),
                       aie::broadcast<bf16, 8>(v[3]), aie::broadcast<bf16, 8>(v[4]), aie::broadcast<bf16, 8>(v[5]),
                       aie::broadcast<bf16, 8>(v[6]), aie::broadcast<bf16, 8>(v[7]));
}

// the max of each of the 16 rows of m
inline aie::vector<bf16, lq> row_max(const bf16 *m) {
    aie::vector<bf16, 64> t0 = aie::transpose(aie::load_v<64>(m), 8, 8);        // lane z * 8 + r
    aie::vector<bf16, 64> t1 = aie::transpose(aie::load_v<64>(m + 64), 8, 8);
    aie::vector<bf16, 32> a0 = aie::max(t0.template extract<32>(0), t0.template extract<32>(1));
    aie::vector<bf16, 32> a1 = aie::max(t1.template extract<32>(0), t1.template extract<32>(1));
    aie::vector<bf16, 16> b0 = aie::max(a0.template extract<16>(0), a0.template extract<16>(1));
    aie::vector<bf16, 16> b1 = aie::max(a1.template extract<16>(0), a1.template extract<16>(1));
    return aie::max(aie::concat(b0.template extract<8>(0), b1.template extract<8>(0)),
                    aie::concat(b0.template extract<8>(1), b1.template extract<8>(1)));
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

// Two consecutive K pieces of a 16-key tile (dh quarters 2 h and 2 h + 1, one from each tile of the row pair): S += q K^T
// over dh blocks [32 h, 32 h + 32) of the 16 rows (pQ) and the 16 keys (pK0, then pK1), bfp16 tiles [16 dh blocks][2]
// [72 B] per piece. The partial tile carries from the first pair (h 0) to the second (h 1) in acc (fp32). The second
// pair writes the 16 x 16 tile to pS as four bf16 8 x 8 tiles, sets keys at or past L_valid (padding) to the most negative
// bf16 and folds the tile into the running max m. Same math as aie::mmul<8, 8, 8, bf16, bf16> built with
// AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, minus its conversions.
void _attn_qk_pair(float *__restrict acc, bf16 *__restrict pS, bf16 *__restrict m, const int16 *__restrict lanes,
                   const bfp16ebs8 *__restrict pQ, const bfp16ebs8 *__restrict pK0, const bfp16ebs8 *__restrict pK1,
                   bool last, int k_cur, int L_valid) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ(pQ);

    ACC C00, C01, C10, C11;
    if (!last){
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

    // one pipelined loop per piece; the accumulators stay live across both (full unrolling spills them)
#pragma clang loop unroll(full)
    for (int part = 0; part < 2; part++){
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK(part ? pK1 : pK0);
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
    }
    if (!last){
        aie::store_v(acc, C00.template to_vector<float>());
        aie::store_v(acc + 64, C01.template to_vector<float>());
        aie::store_v(acc + 128, C10.template to_vector<float>());
        aie::store_v(acc + 192, C11.template to_vector<float>());
        return;
    }
    aie::vector<bf16, 64> S00 = C00.template to_vector<bf16>();
    aie::vector<bf16, 64> S01 = C01.template to_vector<bf16>();
    aie::vector<bf16, 64> S10 = C10.template to_vector<bf16>();
    aie::vector<bf16, 64> S11 = C11.template to_vector<bf16>();
    if (k_cur + lk > L_valid){
        // key k_cur + 8 ct + z (lane r * 8 + z of tile ct) is kept while z < L_valid - k_cur - 8 ct
        const aie::vector<int16, 64> z = aie::load_v<64>(lanes);
        const aie::mask<64> keep0 = aie::lt(z, aie::broadcast<int16, 64>((int16)(L_valid - k_cur)));
        const aie::mask<64> keep1 = aie::lt(z, aie::broadcast<int16, 64>((int16)(L_valid - k_cur - 8)));
        S00 = aie::select(bf16(-0x1.FEp127f), S00, keep0);
        S01 = aie::select(bf16(-0x1.FEp127f), S01, keep1);
        S10 = aie::select(bf16(-0x1.FEp127f), S10, keep0);
        S11 = aie::select(bf16(-0x1.FEp127f), S11, keep1);
    }
    aie::store_v(pS, S00);
    aie::store_v(pS + 64, S01);
    aie::store_v(pS + 128, S10);
    aie::store_v(pS + 192, S11);
    aie::store_v(m, aie::max(aie::load_v<64>(m), aie::max(S00, S01)));
    aie::store_v(m + 64, aie::max(aie::load_v<64>(m + 64), aie::max(S10, S11)));
}

// A 128-key block: P = exp(S - m) of its 8 key tiles as bfp16 blocks [key tile 0..7][P0 P1 P2 P3][72 B] (P0 / P1: rows 0-7,
// keys 0-7 / 8-15 of the tile; P2 / P3: rows 8-15) into p, and l = c l + the row sums of that bfp16 P (what P V multiplies)
void softmax_p_l(bfp16ebs8 *__restrict p, const bf16 *__restrict s, const bf16 *new_m, float *l, const float *c) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> po(p);
    const ACC minus_m0 = aie::mul(rows8(new_m), neg_exp_scale);
    const ACC minus_m1 = aie::mul(rows8(new_m + 8), neg_exp_scale);
    const aie::block_vector<bfp16ebs8, 64> ones = ACC(aie::broadcast<bf16, 64>(1.0f)).template to_vector<bfp16ebs8>();
    ACC acc0(aie::zeros<bf16, 64>());
    ACC acc1(aie::zeros<bf16, 64>());
    for (int kt = 0; kt < 8; kt++){
        const bf16 *t = s + kt * 256;
        aie::vector<bf16, 64> S0 = aie::load_v<64>(t);
        aie::vector<bf16, 64> S1 = aie::load_v<64>(t + 64);
        aie::vector<bf16, 64> S2 = aie::load_v<64>(t + 128);
        aie::vector<bf16, 64> S3 = aie::load_v<64>(t + 192);
        aie::block_vector<bfp16ebs8, 64> P0 = ACC(aie::exp2<bf16>(aie::mac(minus_m0, S0, exp_scale).template to_vector<float>())).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P1 = ACC(aie::exp2<bf16>(aie::mac(minus_m0, S1, exp_scale).template to_vector<float>())).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P2 = ACC(aie::exp2<bf16>(aie::mac(minus_m1, S2, exp_scale).template to_vector<float>())).template to_vector<bfp16ebs8>();
        aie::block_vector<bfp16ebs8, 64> P3 = ACC(aie::exp2<bf16>(aie::mac(minus_m1, S3, exp_scale).template to_vector<float>())).template to_vector<bfp16ebs8>();
        po << P0;
        po << P1;
        po << P2;
        po << P3;
        acc0 = mac_8x8_8x8T(P0, ones, acc0);
        acc1 = mac_8x8_8x8T(P2, ones, acc1);
        acc0 = mac_8x8_8x8T(P1, ones, acc0);
        acc1 = mac_8x8_8x8T(P3, ones, acc1);
    }
    // every lane of row r holds its sum: take lane r * 8
    auto sum0 = aie::filter_even(aie::filter_even(aie::filter_even(acc0.template to_vector<float>(), 4), 2), 1);
    auto sum1 = aie::filter_even(aie::filter_even(aie::filter_even(acc1.template to_vector<float>(), 4), 2), 1);
    aie::accum<accfloat, 16> sum;
    sum.from_vector(aie::concat(sum0, sum1));
    aie::accum<accfloat, 16> l_out = mac_elem_16_accuracy_safe(aie::load_v<16>(l), aie::load_v<16>(c), sum, 0, 0, 0);
    aie::store_v(l, l_out.template to_vector<float>());
}

// y += P V for one piece of V^T: dh blocks 2 j and 2 j + 1 of all 128 keys of the block, [key tile 0..7][V00 V01 V10 V11]
// [72 B] (V00: dh block 2 j, keys 0-7 of the tile; V01: keys 8-15; V10 / V11: dh block 2 j + 1). The four y tiles stay in
// the accumulators over the 8 key tiles. Inlined into _attn_pv_two, so one piece's y stores and the next piece's y loads
// overlap instead of paying a call boundary each.
inline __attribute__((always_inline))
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
#pragma clang loop unroll_count(2)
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

// both V^T pieces of a step: j (the lower tile's, v0) and j + 1 (the upper tile's, v1)
void _attn_pv_two(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v0,
                  const bfp16ebs8 *__restrict v1, int j) {
    _attn_pv_pair(y, pb, v0, j);
    _attn_pv_pair(y, pb, v1, j + 1);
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