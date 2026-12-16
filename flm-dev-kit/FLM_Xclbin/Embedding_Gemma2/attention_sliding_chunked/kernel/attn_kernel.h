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

// Bidirectional sliding window: query q = inner_q + row keeps key k = k_cur + key when q - window <= k <= q + window and
// k < L_valid; the rest become the most negative bf16. Also folds the kept scores into the running max m. lanes: z - r
// (64 values) then z (64 values) of lane r * 8 + z.
void apply_mask_and_get_max(
    bf16*__restrict pS,
    bf16*__restrict m,
    const int16*__restrict lanes,
    int inner_q,
    int window,
    int k_cur,
    int L_valid
){
    const bool fully_visible = k_cur >= inner_q + lq - 1 - window && k_cur + lk - 1 <= inner_q + window && k_cur + lk <= L_valid;
    if (!fully_visible){
        const aie::vector<int16, 64> dzr = aie::load_v<64>(lanes);
        const aie::vector<int16, 64> z = aie::load_v<64>(lanes + 64);
        for (int t = 0; t < 4; t++){
            const int rt = t >> 1, ct = t & 1;
            // k - q = base + z - r
            const int base = k_cur + 8 * ct - inner_q - 8 * rt;
            aie::mask<64> keep = aie::ge(dzr, aie::broadcast<int16, 64>((int16)(-window - base))) &
                                 aie::le(dzr, aie::broadcast<int16, 64>((int16)(window - base))) &
                                 aie::lt(z, aie::broadcast<int16, 64>((int16)(L_valid - k_cur - 8 * ct)));
            aie::store_v(pS + t * 64, aie::select(bf16(-0x1.FEp127f), aie::load_v<64>(pS + t * 64), keep));
        }
    }
    aie::store_v(m, aie::max(aie::load_v<64>(m), aie::max(aie::load_v<64>(pS), aie::load_v<64>(pS + 64))));
    aie::store_v(m + 64, aie::max(aie::load_v<64>(m + 64), aie::max(aie::load_v<64>(pS + 128), aie::load_v<64>(pS + 192))));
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

// y = c y per row. c is a bf16 exp2 result, so it is exact in bf16, and y = hi + lo (two bf16) to 2^-16: two bf16 products
// per element instead of an fp32 x fp32 multiply (which aie2p emulates with many).
void calculate_y(float* y, float* c) {
    const aie::vector<bf16, 64> one = aie::broadcast<bf16, 64>((bf16)1.0f);
    for (int i = 0; i < lq / 8; i++){
        aie::vector<bf16, 64> C = aie::concat(aie::broadcast<bf16, 8>((bf16)c[i * 8]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 1]),
                                              aie::broadcast<bf16, 8>((bf16)c[i * 8 + 2]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 3]),
                                              aie::broadcast<bf16, 8>((bf16)c[i * 8 + 4]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 5]),
                                              aie::broadcast<bf16, 8>((bf16)c[i * 8 + 6]), aie::broadcast<bf16, 8>((bf16)c[i * 8 + 7]));
        float* pY = y + i * 8 * dh;
        for (unsigned j = 0; j < dh / 8; j += 1)
        chess_prepare_for_pipelining chess_loop_range(dh / 8, dh / 8) {
            aie::accum<accfloat, 64> Y;
            Y.from_vector(aie::load_v<64>(pY));
            aie::vector<bf16, 64> hi = Y.template to_vector<bf16>();
            aie::vector<bf16, 64> lo = aie::msc(Y, hi, one).template to_vector<bf16>();
            aie::accum<accfloat, 64> R = aie::mac(aie::mul(hi, C), lo, C);
            aie::store_v(pY, R.template to_vector<float>());
            pY += 64;
        }
    }
}

// Q (16 rows) and K (16 keys) arrive as bfp16 tiles [dh/8][2][72 B]: a tile is 8 rows (keys) x 8 dh, each row one
// block. K comes as its two dh halves, one per input port. Same math as aie::mmul<8, 8, 8, bf16, bf16> built with
// AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, minus its conversions.
void _attn_qk_bfp16(bf16 *__restrict pS, const bfp16ebs8 *__restrict pQ, const bfp16ebs8 *__restrict pK0,
                    const bfp16ebs8 *__restrict pK1) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ(pQ);

    ACC C00(aie::zeros<bf16, 64>());
    ACC C01(aie::zeros<bf16, 64>());
    ACC C10(aie::zeros<bf16, 64>());
    ACC C11(aie::zeros<bf16, 64>());

#pragma clang loop unroll(full)
    for (int part = 0; part < 2; part++){
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK(part ? pK1 : pK0);
    // straight-line code: the short pipelined loop spent ~40% of the call in its prologue / epilogue
#pragma clang loop unroll(full)
    for (unsigned i = 0; i < dh / 16; i += 2) {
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
    aie::store_v(pS, C00.template to_vector<bf16>());
    aie::store_v(pS + 64, C01.template to_vector<bf16>());
    aie::store_v(pS + 128, C10.template to_vector<bf16>());
    aie::store_v(pS + 192, C11.template to_vector<bf16>());
}

// One 16-row half of a 128-key block: P = exp(S - m) of its 8 key tiles as bfp16 blocks [key tile 0..7][P0 P1 P2 P3][72 B]
// (P0 / P1: rows 0-7, keys 0-7 / 8-15 of the tile; P2 / P3: rows 8-15) into out, and l = c l + the row sums of that
// bfp16 P (what P V multiplies). out may be s itself or lie before it: 288 B per tile out, 512 B per tile in.
void softmax_p_l(bfp16ebs8 *out, const bf16 *s, const bf16 *new_m, float *l, const float *c) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> po(out);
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

// y += P V for one piece of V^T: dh blocks jj, jj + 1 of all 128 keys of the block, laid out [key tile 0..7][V00 V01 V10
// V11][72 B] (V00: dh block jj, keys 0-7 of the tile; V01: dh block jj, keys 8-15; V10 / V11: dh block jj + 1). Per tile
// each half does 8 MMULs; the four y tiles of a half stay in the accumulators over the 8 key tiles,
// so y is loaded and stored once per block instead of once per key tile. Inlined into _attn_pv_quad with both halves
// unrolled, so one half's y stores and the next half's y loads overlap instead of paying a loop / call boundary each.
inline __attribute__((always_inline))
void _attn_pv_pair(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v, int jj) {
    using ACC = aie::accum<accfloat, 64>;
    constexpr unsigned size_C = 64;
#pragma clang loop unroll(full)
    for (int hh = 0; hh < halves; hh++){
        float *__restrict pY1 = y + hh * lq * dh + jj * size_C;
        float *__restrict pY2 = pY1 + (dh / 8) * size_C;
        ACC Y00(aie::load_v<size_C>(pY1));
        ACC Y01(aie::load_v<size_C>(pY1 + size_C));
        ACC Y10(aie::load_v<size_C>(pY2));
        ACC Y11(aie::load_v<size_C>(pY2 + size_C));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV(v);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)((const uint8_t*)pb + hh * 2304));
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
}

// both V^T pieces of a step: v0 (port a) holds dh blocks jj, jj + 1, v1 (port b) dh / 16 + jj, dh / 16 + jj + 1
void _attn_pv_quad(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v0,
                   const bfp16ebs8 *__restrict v1, int jj) {
    _attn_pv_pair(y, pb, v0, jj);
    _attn_pv_pair(y, pb, v1, dh / 16 + jj);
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

// scale_div_aie, then the bf16 tile as one bfp16 tile (72 B: a block of 8 dh values per row), as the host packs x for
// the o projection
void scale_div_bfp16(bfp16ebs8 *o, bf16 *l, float *y) {
    using ACC = aie::accum<accfloat, 64>;
    const auto LL = aie::concat(aie::broadcast<bf16, 8>(l[0]), aie::broadcast<bf16, 8>(l[1]), aie::broadcast<bf16, 8>(l[2]),
                                aie::broadcast<bf16, 8>(l[3]), aie::broadcast<bf16, 8>(l[4]), aie::broadcast<bf16, 8>(l[5]),
                                aie::broadcast<bf16, 8>(l[6]), aie::broadcast<bf16, 8>(l[7]));
    ACC Y;
    Y.from_vector(aie::load_v<64>(y));
    const ACC AL = aie::mul(Y.template to_vector<bf16>(), LL);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> po(o);
    po << ACC(AL.template to_vector<bf16>()).template to_vector<bfp16ebs8>();
}
#endif