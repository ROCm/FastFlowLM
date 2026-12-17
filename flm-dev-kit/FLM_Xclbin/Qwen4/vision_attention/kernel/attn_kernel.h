// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

// Every score, max, sum and y tile is 8 x 8 with lane = row * 8 + col: per-row reductions are elementwise across
// tiles, and only the last fold over a row's 8 lanes needs shuffles (once per row group and block).

// Max over the 8 lanes of each row, replicated over them.
inline __attribute__((always_inline)) aie::vector<bf16, 64> row_max_rep(aie::vector<bf16, 64> v) {
    aie::vector<bf16, 64> t = aie::transpose(v, 8, 8);    // lane = col * 8 + row
    t = aie::max(t, aie::shuffle_down_rotate(t, 32));
    t = aie::max(t, aie::shuffle_down_rotate(t, 16));
    t = aie::max(t, aie::shuffle_down_rotate(t, 8));
    return aie::transpose(t, 8, 8);
}

// Sum over the 8 lanes of each row, replicated over them (once per round, so scalar).
inline aie::vector<float, 64> row_sum_rep(const float *v) {
    float r[8];
    for (int i = 0; i < 8; i++){
        float t = 0.0f;
        for (int j = 0; j < 8; j++) t += v[i * 8 + j];
        r[i] = t;
    }
    return aie::concat(aie::broadcast<float, 8>(r[0]), aie::broadcast<float, 8>(r[1]), aie::broadcast<float, 8>(r[2]),
                       aie::broadcast<float, 8>(r[3]), aie::broadcast<float, 8>(r[4]), aie::broadcast<float, 8>(r[5]),
                       aie::broadcast<float, 8>(r[6]), aie::broadcast<float, 8>(r[7]));
}

alignas(aie::vector_decl_align) int16 key_lane[64] = {
    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

// x * c for fp32 x and bf16 c in two bf16 products (x = hi + lo); an fp32 x fp32 vector product is emulated and costs
// several times more. y and l are scaled by the same c, so its bf16 rounding cancels in y / l.
inline __attribute__((always_inline)) aie::vector<float, 64> scale_f32(aie::vector<float, 64> x, aie::vector<bf16, 64> c) {
    aie::accum<accfloat, 64> xa;
    xa.from_vector(x);
    const aie::vector<bf16, 64> hi = xa.template to_vector<bf16>();
    const aie::vector<bf16, 64> lo = aie::sub(xa, hi).template to_vector<bf16>();
    return aie::mac(aie::mul(hi, c), lo, c).template to_vector<float>();
}

// Scores of the block: 64 query rows (Q pre-scaled on the host) x 64 keys, one pipelined loop over the 16 (key tile, half)
// units of 16 rows x 16 keys. A unit writes four 8 x 8 tiles [rows 0-7 keys 0-7][rows 0-7 keys 8-15][rows 8-15 keys 0-7]
// [rows 8-15 keys 8-15] at s + h * lq * lk_block + kt * lq * lk (the PV order of P), and folds them into mx (two tiles
// per half, rows 0-7 then 8-15) by elementwise max. Masked: keys k_block + key >= L_valid get -inf.
template <bool Masked>
void _attn_qk_block(bf16 *__restrict s, bf16 *__restrict mx, const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k,
                    int k_block, int L_valid, const bf16 *__restrict mneg) {
    using ACC = aie::accum<accfloat, 64>;
    // not software-pipelined: overlapped iterations share the two stream states, and a new stream's fill corrupts the
    // previous iteration's pops
#pragma clang loop pipeline(disable)
    for (int it = 0; it < nkt * halves; it++){
        const int kt = it / halves;
        const int h = it % halves;
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ((const bfp16ebs8*)((const uint8_t*)q + h * q_bfp_bytes));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK((const bfp16ebs8*)((const uint8_t*)k + kt * k_tile_bytes));
        // scores relative to the running max: the accumulators start at -m of their rows
        const aie::vector<bf16, 64> n0 = aie::load_v<64>(mneg + 2 * h * 64);
        const aie::vector<bf16, 64> n1 = aie::load_v<64>(mneg + (2 * h + 1) * 64);
        ACC C00(n0);
        ACC C01(n0);
        ACC C10(n1);
        ACC C11(n1);
        v64bfp16ebs8_unaligned *pq = (v64bfp16ebs8_unaligned *)((const uint8_t*)q + h * q_bfp_bytes);
        v64bfp16ebs8_unaligned *pk = (v64bfp16ebs8_unaligned *)((const uint8_t*)k + kt * k_tile_bytes);
        fifo_state_t fq, fk;
        fq.pos = 0;
        fk.pos = 0;
#define VA_POP(p, f) aie::block_vector<bfp16ebs8, 64>((::fifo_ld_fill(p, f), ::fifo_ld_pop(p, f)))
#define VA_POP1(p, f) VA_POP(p, f)
#define VA_QK_STEP { \
            aie::block_vector<bfp16ebs8, 64> Q0 = VA_POP(pq, fq); \
            aie::block_vector<bfp16ebs8, 64> Q1 = VA_POP1(pq, fq); \
            aie::block_vector<bfp16ebs8, 64> K0 = VA_POP(pk, fk); \
            aie::block_vector<bfp16ebs8, 64> K1 = VA_POP1(pk, fk); \
            C00 = mac_8x8_8x8T(Q0, K0, C00); \
            C01 = mac_8x8_8x8T(Q0, K1, C01); \
            C10 = mac_8x8_8x8T(Q1, K0, C10); \
            C11 = mac_8x8_8x8T(Q1, K1, C11); }
        VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP
#undef VA_QK_STEP
#undef VA_POP
#undef VA_POP1
        aie::vector<bf16, 64> s00 = C00.template to_vector<bf16>();
        aie::vector<bf16, 64> s01 = C01.template to_vector<bf16>();
        aie::vector<bf16, 64> s10 = C10.template to_vector<bf16>();
        aie::vector<bf16, 64> s11 = C11.template to_vector<bf16>();
        if constexpr (Masked) {
            const int k0 = k_block + kt * lk;
            const aie::vector<int16, 64> lane = aie::load_v<64>(key_lane);
            const aie::mask<64> keep0 = aie::lt(aie::add(lane, (int16)k0), (int16)L_valid);
            const aie::mask<64> keep1 = aie::lt(aie::add(lane, (int16)(k0 + 8)), (int16)L_valid);
            const bf16 ninf = (bf16)-0x1.FEp127f;
            s00 = aie::select(ninf, s00, keep0);
            s10 = aie::select(ninf, s10, keep0);
            s01 = aie::select(ninf, s01, keep1);
            s11 = aie::select(ninf, s11, keep1);
        }
        bf16 *pS = s + h * lq * lk_block + kt * lq * lk;
        aie::store_v(pS, s00);
        aie::store_v(pS + 64, s01);
        aie::store_v(pS + 128, s10);
        aie::store_v(pS + 192, s11);
    }
    // the block max from the stored scores: a max carried through mx in the loop above is lost when it pipelines
    for (int h = 0; h < halves; h++)
    chess_prepare_for_pipelining chess_loop_range(halves, halves) {
        const bf16 *pS = s + h * lq * lk_block;
        aie::vector<bf16, 64> m0 = aie::max(aie::load_v<64>(pS), aie::load_v<64>(pS + 64));
        aie::vector<bf16, 64> m1 = aie::max(aie::load_v<64>(pS + 128), aie::load_v<64>(pS + 192));
#pragma clang loop unroll(full)
        for (int kt = 1; kt < nkt; kt++){
            const bf16 *p = pS + kt * lq * lk;
            m0 = aie::max(m0, aie::max(aie::load_v<64>(p), aie::load_v<64>(p + 64)));
            m1 = aie::max(m1, aie::max(aie::load_v<64>(p + 128), aie::load_v<64>(p + 192)));
        }
        aie::store_v(mx + 2 * h * 64, m0);
        aie::store_v(mx + 2 * h * 64 + 64, m1);
    }
}


// P = exp(s - m) of the whole block, written in place at the start of s as bfp16 tiles [half][key tile][P0..P3]
// (288 B out per 512 B in, so writes never pass the reads); the row sums of P are added to l.
// mrep: running max per row group, replicated over the row's lanes. l: [row group][64] fp32 partial sums.
// s already holds the scores minus the running max, in base 2 (q carries log2(e)): P = 2^s.
void exp_block(bf16 *__restrict s, const bf16 *__restrict, float *__restrict l) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)s);
    for (int hh = 0; hh < halves; hh++){
        ACC l0(aie::load_v<64>(l + (2 * hh) * 64));
        ACC l1(aie::load_v<64>(l + (2 * hh + 1) * 64));
        const bf16 *p = s + hh * lq * lk_block;
        for (int kt = 0; kt < nkt; kt++){
            aie::vector<bf16, 64> e0 = aie::exp2<bf16>(ACC(aie::load_v<64>(p)).template to_vector<float>());
            aie::vector<bf16, 64> e1 = aie::exp2<bf16>(ACC(aie::load_v<64>(p + 64)).template to_vector<float>());
            aie::vector<bf16, 64> e2 = aie::exp2<bf16>(ACC(aie::load_v<64>(p + 128)).template to_vector<float>());
            aie::vector<bf16, 64> e3 = aie::exp2<bf16>(ACC(aie::load_v<64>(p + 192)).template to_vector<float>());
            l0 = aie::add(aie::add(l0, e0), e1);
            l1 = aie::add(aie::add(l1, e2), e3);
            out << ACC(e0).template to_vector<bfp16ebs8>();
            out << ACC(e1).template to_vector<bfp16ebs8>();
            out << ACC(e2).template to_vector<bfp16ebs8>();
            out << ACC(e3).template to_vector<bfp16ebs8>();
            p += 256;
        }
        aie::store_v(l + (2 * hh) * 64, l0.template to_vector<float>());
        aie::store_v(l + (2 * hh + 1) * 64, l1.template to_vector<float>());
    }
}

// y += P V for one block. V^T of the block: [dh pair 0..3][key tile][V00 V01 V10 V11] then [dh block 8][key tile][V0 V1]
// (72 B tiles; V00: dh block 2p, keys 0-7 of the tile; V01: keys 8-15; V10 / V11: dh block 2p + 1). The y tiles of a
// (half, pair) stay in the accumulators over the block's key tiles. y: [row group][dh block][8 x 8 fp32].
void _attn_pv_block(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v) {
    using ACC = aie::accum<accfloat, 64>;
    constexpr unsigned size_C = 64;
    constexpr int pair_bytes = nkt * 4 * bfp16_tile_bytes;
    constexpr int half_p_bytes = nkt * 4 * bfp16_tile_bytes;
    // one pipelined loop over the 16 (half, dh pair) units, key tiles unrolled; then the odd dh block per half
    for (int it = 0; it < halves * (dhb / 2); it++)
    chess_prepare_for_pipelining chess_loop_range(halves * (dhb / 2), halves * (dhb / 2)) {
        const int hh = it / (dhb / 2);
        const int dp = it % (dhb / 2);
        const uint8_t *p_h = (const uint8_t*)pb + hh * half_p_bytes;
        {
            float *__restrict pY1 = y + hh * lq * dh + dp * 2 * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            // the block's products start from zero and y is added at the end: no y tile is live across the macs, and
            // the loop software-pipelines (it does not with y loaded into the accumulators first)
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + dp * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
            ACC Y00, Y01, Y10, Y11;
            {
                aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V10 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V11 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();
                Y00 = mul_8x8_8x8T(P0, V00);
                Y01 = mul_8x8_8x8T(P0, V10);
                Y10 = mul_8x8_8x8T(P2, V00);
                Y11 = mul_8x8_8x8T(P2, V10);
                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y01 = mac_8x8_8x8T(P1, V11, Y01);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
                Y11 = mac_8x8_8x8T(P3, V11, Y11);
            }
#pragma clang loop unroll(full)
            for (int kt = 1; kt < nkt; kt++){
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
            Y00 = aie::add(Y00, aie::load_v<size_C>(pY1));
            Y01 = aie::add(Y01, aie::load_v<size_C>(pY1 + size_C));
            Y10 = aie::add(Y10, aie::load_v<size_C>(pY2));
            Y11 = aie::add(Y11, aie::load_v<size_C>(pY2 + size_C));
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY1 + size_C, Y01.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
            aie::store_v(pY2 + size_C, Y11.template to_vector<float>());
        }
    }
    for (int hh = 0; hh < halves; hh++)
    chess_prepare_for_pipelining chess_loop_range(halves, halves) {
        const uint8_t *p_h = (const uint8_t*)pb + hh * half_p_bytes;
        {
            // the odd last dh block
            float *__restrict pY1 = y + hh * lq * dh + (dhb - 1) * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + (dhb / 2) * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
            ACC Y00, Y10;
            {
                aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();
                Y00 = mul_8x8_8x8T(P0, V00);
                Y10 = mul_8x8_8x8T(P2, V00);
                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
            }
#pragma clang loop unroll(full)
            for (int kt = 1; kt < nkt; kt++){
                aie::block_vector<bfp16ebs8, 64> V00 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> V01 = sV.pop();
                aie::block_vector<bfp16ebs8, 64> P0 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P1 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P2 = sP.pop();
                aie::block_vector<bfp16ebs8, 64> P3 = sP.pop();
                Y00 = mac_8x8_8x8T(P0, V00, Y00);
                Y10 = mac_8x8_8x8T(P2, V00, Y10);
                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
            }
            Y00 = aie::add(Y00, aie::load_v<size_C>(pY1));
            Y10 = aie::add(Y10, aie::load_v<size_C>(pY2));
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
        }
    }
}
#endif
