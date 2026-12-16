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
#ifdef VA_SCALE_OLD
    aie::accum<accfloat, 64> ca;
    ca.from_vector(c);
    return aie::mul(x, ca.template to_vector<float>()).template to_vector<float>();
#endif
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
#ifdef VA_QK_HOUTER
// Per half, its four key tiles in one straight-line body (so a unit's drain overlaps the next unit's stream start) with the
// block max kept in registers. The block_vector streams of the AIE API fill once per 8 pops; unrolled, that loses data,
// so the fifo is driven directly with a fill before every pop.
template <bool Masked>
void _attn_qk_block(bf16 *__restrict s, bf16 *__restrict mx, const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k,
                    int k_block, int L_valid, const bf16 *__restrict mneg) {
    using ACC = aie::accum<accfloat, 64>;
#pragma clang loop pipeline(disable)
    for (int h = 0; h < halves; h++){
        const aie::vector<bf16, 64> n0 = aie::load_v<64>(mneg + 2 * h * 64);
        const aie::vector<bf16, 64> n1 = aie::load_v<64>(mneg + (2 * h + 1) * 64);
        aie::vector<bf16, 64> m0, m1;
#pragma clang loop unroll_count(2)
        for (int kt = 0; kt < nkt; kt++){
            v64bfp16ebs8_unaligned *pq = (v64bfp16ebs8_unaligned *)((const uint8_t*)q + h * q_bfp_bytes);
            v64bfp16ebs8_unaligned *pk = (v64bfp16ebs8_unaligned *)((const uint8_t*)k + kt * k_tile_bytes);
            fifo_state_t fq, fk;
            fq.pos = 0;
            fk.pos = 0;
            ACC C00(n0);
            ACC C01(n0);
            ACC C10(n1);
            ACC C11(n1);
#define VA_POP(p, f) aie::block_vector<bfp16ebs8, 64>((::fifo_ld_fill(p, f), ::fifo_ld_pop(p, f)))
#define VA_QK_STEP { \
            aie::block_vector<bfp16ebs8, 64> Q0 = VA_POP(pq, fq); \
            aie::block_vector<bfp16ebs8, 64> Q1 = VA_POP(pq, fq); \
            aie::block_vector<bfp16ebs8, 64> K0 = VA_POP(pk, fk); \
            aie::block_vector<bfp16ebs8, 64> K1 = VA_POP(pk, fk); \
            C00 = mac_8x8_8x8T(Q0, K0, C00); \
            C01 = mac_8x8_8x8T(Q0, K1, C01); \
            C10 = mac_8x8_8x8T(Q1, K0, C10); \
            C11 = mac_8x8_8x8T(Q1, K1, C11); }
            VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP
#undef VA_QK_STEP
#undef VA_POP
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
            const aie::vector<bf16, 64> t0 = aie::max(s00, s01);
            const aie::vector<bf16, 64> t1 = aie::max(s10, s11);
            m0 = kt == 0 ? t0 : aie::max(m0, t0);
            m1 = kt == 0 ? t1 : aie::max(m1, t1);
        }
        aie::store_v(mx + 2 * h * 64, m0);
        aie::store_v(mx + 2 * h * 64 + 64, m1);
    }
}
#else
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
#ifdef VA_MSUB
        // scores relative to the running max: the accumulators start at -m of their rows
        const aie::vector<bf16, 64> n0 = aie::load_v<64>(mneg + 2 * h * 64);
        const aie::vector<bf16, 64> n1 = aie::load_v<64>(mneg + (2 * h + 1) * 64);
        ACC C00(n0);
        ACC C01(n0);
        ACC C10(n1);
        ACC C11(n1);
#else
        ACC C00(aie::zeros<bf16, 64>());
        ACC C01(aie::zeros<bf16, 64>());
        ACC C10(aie::zeros<bf16, 64>());
        ACC C11(aie::zeros<bf16, 64>());
#endif
#if defined(VA_QK_FLAT3)
        v64bfp16ebs8_unaligned *pq = (v64bfp16ebs8_unaligned *)((const uint8_t*)q + h * q_bfp_bytes);
        v64bfp16ebs8_unaligned *pk = (v64bfp16ebs8_unaligned *)((const uint8_t*)k + kt * k_tile_bytes);
        fifo_state_t fq, fk;
        fq.pos = 0;
        fk.pos = 0;
#define VA_POP(p, f) aie::block_vector<bfp16ebs8, 64>((::fifo_ld_fill(p, f), ::fifo_ld_pop(p, f)))
#ifdef VA_QK_FILL2
#define VA_POP1(p, f) aie::block_vector<bfp16ebs8, 64>(::fifo_ld_pop(p, f))
#else
#define VA_POP1(p, f) VA_POP(p, f)
#endif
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
#elif defined(VA_QK_FLAT2)
#define VA_QK_STEP { \
            aie::block_vector<bfp16ebs8, 64> Q0 = sQ.pop(); \
            aie::block_vector<bfp16ebs8, 64> Q1 = sQ.pop(); \
            aie::block_vector<bfp16ebs8, 64> K0 = sK.pop(); \
            aie::block_vector<bfp16ebs8, 64> K1 = sK.pop(); \
            C00 = mac_8x8_8x8T(Q0, K0, C00); \
            C01 = mac_8x8_8x8T(Q0, K1, C01); \
            C10 = mac_8x8_8x8T(Q1, K0, C10); \
            C11 = mac_8x8_8x8T(Q1, K1, C11); }
        VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP VA_QK_STEP
#undef VA_QK_STEP
#else
        // two dh steps per iteration, then the odd last one. Not fully unrolled: the unrolled pops lose their stream refills.
        for (unsigned i = 0; i < dhb - 1; i += 2)
        chess_prepare_for_pipelining chess_loop_range(dhb / 2, dhb / 2) {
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
        {
            aie::block_vector<bfp16ebs8, 64> Q0 = sQ.pop();
            aie::block_vector<bfp16ebs8, 64> Q1 = sQ.pop();
            aie::block_vector<bfp16ebs8, 64> K0 = sK.pop();
            aie::block_vector<bfp16ebs8, 64> K1 = sK.pop();
            C00 = mac_8x8_8x8T(Q0, K0, C00);
            C01 = mac_8x8_8x8T(Q0, K1, C01);
            C10 = mac_8x8_8x8T(Q1, K0, C10);
            C11 = mac_8x8_8x8T(Q1, K1, C11);
        }
#endif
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
#ifdef VA_QK_FUSEMAX
        aie::vector<bf16, 64> m0 = aie::max(s00, s01);
        aie::vector<bf16, 64> m1 = aie::max(s10, s11);
        bf16 *pM = mx + 2 * h * 64;
        if (kt > 0){
            m0 = aie::max(m0, aie::load_v<64>(pM));
            m1 = aie::max(m1, aie::load_v<64>(pM + 64));
        }
        aie::store_v(pM, m0);
        aie::store_v(pM + 64, m1);
#endif
    }
#ifdef VA_QK_FUSEMAX
    return;
#endif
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
#endif

#ifdef VA_QKEXP
// Scores and P = exp(s - m) of the block in one pass, for a block that does not move the running max: P goes to the start
// of s as bfp16 tiles [half][key tile][P0..P3] (the exp_block layout) and the block's row sums to lb ([row group][64]
// fp32), the raw scores are never stored. Returns whether some row's max moved (some score > mrep + lazy_max_step):
// then P and lb are wrong and the caller redoes the block with _attn_qk_block.
// One unit of 16 rows x 16 keys: its four 8 x 8 score tiles, masked, to t. Not inlined: with the input streams and the
// exp in one body, the register allocator parks a constant in a stream register that the pops overwrite.
template <bool Masked>
__attribute__((noinline)) void _qk_unit(bf16 *__restrict t, const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k,
                                        int k0, int L_valid) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ(q);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK(k);
    {
        {
            ACC C00(aie::zeros<bf16, 64>());
            ACC C01(aie::zeros<bf16, 64>());
            ACC C10(aie::zeros<bf16, 64>());
            ACC C11(aie::zeros<bf16, 64>());
            for (unsigned i = 0; i < dhb - 1; i += 2){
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
            {
                aie::block_vector<bfp16ebs8, 64> Q0 = sQ.pop();
                aie::block_vector<bfp16ebs8, 64> Q1 = sQ.pop();
                aie::block_vector<bfp16ebs8, 64> K0 = sK.pop();
                aie::block_vector<bfp16ebs8, 64> K1 = sK.pop();
                C00 = mac_8x8_8x8T(Q0, K0, C00);
                C01 = mac_8x8_8x8T(Q0, K1, C01);
                C10 = mac_8x8_8x8T(Q1, K0, C10);
                C11 = mac_8x8_8x8T(Q1, K1, C11);
            }
            aie::vector<bf16, 64> s00 = C00.template to_vector<bf16>();
            aie::vector<bf16, 64> s01 = C01.template to_vector<bf16>();
            aie::vector<bf16, 64> s10 = C10.template to_vector<bf16>();
            aie::vector<bf16, 64> s11 = C11.template to_vector<bf16>();
            if constexpr (Masked) {
                const aie::vector<int16, 64> lane = aie::load_v<64>(key_lane);
                const aie::mask<64> keep0 = aie::lt(aie::add(lane, (int16)k0), (int16)L_valid);
                const aie::mask<64> keep1 = aie::lt(aie::add(lane, (int16)(k0 + 8)), (int16)L_valid);
                const bf16 ninf = (bf16)-0x1.FEp127f;
                s00 = aie::select(ninf, s00, keep0);
                s10 = aie::select(ninf, s10, keep0);
                s01 = aie::select(ninf, s01, keep1);
                s11 = aie::select(ninf, s11, keep1);
            }
            aie::store_v(t, s00);
            aie::store_v(t + 64, s01);
            aie::store_v(t + 128, s10);
            aie::store_v(t + 192, s11);
        }
    }
}

template <bool Masked>
bool _attn_qk_exp_block(bf16 *__restrict s, float *__restrict lb, bf16 *__restrict t, bf16 *__restrict upm,
                        const bf16 *__restrict mrep, const bfp16ebs8 *__restrict q, const bfp16ebs8 *__restrict k,
                        int k_block, int L_valid) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)s);
    aie::vector<bf16, 64> up = aie::broadcast<bf16, 64>((bf16)-0x1.FEp127f);
#pragma clang loop pipeline(disable)
    for (int h = 0; h < halves; h++){
        const aie::vector<bf16, 64> m0 = aie::load_v<64>(mrep + (2 * h) * 64);
        const aie::vector<bf16, 64> m1 = aie::load_v<64>(mrep + (2 * h + 1) * 64);
        const ACC minus_m0 = aie::mul(m0, neg_exp_scale);
        const ACC minus_m1 = aie::mul(m1, neg_exp_scale);
        ACC l0(aie::zeros<float, 64>());
        ACC l1(aie::zeros<float, 64>());
        // not software-pipelined: the output stream
#pragma clang loop pipeline(disable)
        for (int kt = 0; kt < nkt; kt++){
            _qk_unit<Masked>(t, (const bfp16ebs8*)((const uint8_t*)q + h * q_bfp_bytes),
                             (const bfp16ebs8*)((const uint8_t*)k + kt * k_tile_bytes), k_block + kt * lk, L_valid);
            const aie::vector<bf16, 64> s00 = aie::load_v<64>(t);
            const aie::vector<bf16, 64> s01 = aie::load_v<64>(t + 64);
            const aie::vector<bf16, 64> s10 = aie::load_v<64>(t + 128);
            const aie::vector<bf16, 64> s11 = aie::load_v<64>(t + 192);
            up = aie::max(up, aie::sub(aie::max(s00, s01), m0));
            up = aie::max(up, aie::sub(aie::max(s10, s11), m1));
            const aie::vector<bf16, 64> e0 = aie::exp2<bf16>(aie::mac(minus_m0, s00, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e1 = aie::exp2<bf16>(aie::mac(minus_m0, s01, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e2 = aie::exp2<bf16>(aie::mac(minus_m1, s10, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e3 = aie::exp2<bf16>(aie::mac(minus_m1, s11, exp_scale).template to_vector<float>());
            l0 = aie::add(aie::add(l0, e0), e1);
            l1 = aie::add(aie::add(l1, e2), e3);
            out << ACC(e0).template to_vector<bfp16ebs8>();
            out << ACC(e1).template to_vector<bfp16ebs8>();
            out << ACC(e2).template to_vector<bfp16ebs8>();
            out << ACC(e3).template to_vector<bfp16ebs8>();
        }
        aie::store_v(lb + (2 * h) * 64, l0.template to_vector<float>());
        aie::store_v(lb + (2 * h + 1) * 64, l1.template to_vector<float>());
    }
    return (float)aie::reduce_max(up) > (float)lazy_max_step;
}
#if 0
{{{{
            const aie::vector<bf16, 64> m0 = aie::load_v<64>(mrep + (2 * h) * 64);
            const aie::vector<bf16, 64> m1 = aie::load_v<64>(mrep + (2 * h + 1) * 64);
            aie::vector<bf16, 64> up = aie::max(aie::load_v<64>(upm), aie::sub(aie::max(s00, s01), m0));
            aie::store_v(upm, aie::max(up, aie::sub(aie::max(s10, s11), m1)));
            const ACC minus_m0 = aie::mul(m0, neg_exp_scale);
            const ACC minus_m1 = aie::mul(m1, neg_exp_scale);
            const aie::vector<bf16, 64> e0 = aie::exp2<bf16>(aie::mac(minus_m0, s00, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e1 = aie::exp2<bf16>(aie::mac(minus_m0, s01, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e2 = aie::exp2<bf16>(aie::mac(minus_m1, s10, exp_scale).template to_vector<float>());
            const aie::vector<bf16, 64> e3 = aie::exp2<bf16>(aie::mac(minus_m1, s11, exp_scale).template to_vector<float>());
            float *pl = lb + (2 * h) * 64;
            aie::store_v(pl, aie::add(aie::add(ACC(aie::load_v<64>(pl)), e0), e1).template to_vector<float>());
            aie::store_v(pl + 64, aie::add(aie::add(ACC(aie::load_v<64>(pl + 64)), e2), e3).template to_vector<float>());
            out << ACC(e0).template to_vector<bfp16ebs8>();
            out << ACC(e1).template to_vector<bfp16ebs8>();
            out << ACC(e2).template to_vector<bfp16ebs8>();
            out << ACC(e3).template to_vector<bfp16ebs8>();
        }
    }
    return (float)aie::reduce_max(aie::load_v<64>(upm)) > (float)lazy_max_step;
}
#endif
#endif

// P = exp(s - m) of the whole block, written in place at the start of s as bfp16 tiles [half][key tile][P0..P3]
// (288 B out per 512 B in, so writes never pass the reads); the row sums of P are added to l.
// mrep: running max per row group, replicated over the row's lanes. l: [row group][64] fp32 partial sums.
#if defined(VA_MSUB)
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
#elif defined(VA_EXP4)
void exp_block(bf16 *__restrict s, const bf16 *__restrict mrep, float *__restrict l) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)s);
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
    // one (half, key tile) unit per iteration: its four tiles are contiguous at s + it * 256
#pragma clang loop min_iteration_count(16)
    for (int it = 0; it < halves * nkt; it++){
        const int hh = it / nkt;
        const bf16 *p = s + it * 256;
        const aie::vector<bf16, 64> m0 = aie::load_v<64>(mrep + (2 * hh) * 64);
        const aie::vector<bf16, 64> m1 = aie::load_v<64>(mrep + (2 * hh + 1) * 64);
        const aie::vector<bf16, 64> e0 = aie::exp2<bf16>(aie::msc(aie::mul(aie::load_v<64>(p), exp_scale), m0, exp_scale).template to_vector<float>());
        const aie::vector<bf16, 64> e1 = aie::exp2<bf16>(aie::msc(aie::mul(aie::load_v<64>(p + 64), exp_scale), m0, exp_scale).template to_vector<float>());
        const aie::vector<bf16, 64> e2 = aie::exp2<bf16>(aie::msc(aie::mul(aie::load_v<64>(p + 128), exp_scale), m1, exp_scale).template to_vector<float>());
        const aie::vector<bf16, 64> e3 = aie::exp2<bf16>(aie::msc(aie::mul(aie::load_v<64>(p + 192), exp_scale), m1, exp_scale).template to_vector<float>());
        out << aie::mul(e0, ones).template to_vector<bfp16ebs8>();
        out << aie::mul(e1, ones).template to_vector<bfp16ebs8>();
        out << aie::mul(e2, ones).template to_vector<bfp16ebs8>();
        out << aie::mul(e3, ones).template to_vector<bfp16ebs8>();
        float *pl = l + (2 * hh) * 64;
        aie::store_v(pl, aie::mac(aie::mac(ACC(aie::load_v<64>(pl)), e0, ones), e1, ones).template to_vector<float>());
        aie::store_v(pl + 64, aie::mac(aie::mac(ACC(aie::load_v<64>(pl + 64)), e2, ones), e3, ones).template to_vector<float>());
    }
}
#elif defined(VA_EXP2)
void exp_block(bf16 *__restrict s, const bf16 *__restrict mrep, float *__restrict l) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)s);
    const aie::vector<bf16, 64> ones = aie::broadcast<bf16, 64>((bf16)1.0f);
#ifdef VA_EXP_MIC
#pragma clang loop min_iteration_count(4)
#endif
    for (int hh = 0; hh < halves; hh++){
        const aie::vector<bf16, 64> m0 = aie::load_v<64>(mrep + (2 * hh) * 64);
        const aie::vector<bf16, 64> m1 = aie::load_v<64>(mrep + (2 * hh + 1) * 64);
        ACC l0(aie::load_v<64>(l + (2 * hh) * 64));
        ACC l1(aie::load_v<64>(l + (2 * hh + 1) * 64));
        const bf16 *p = s + hh * lq * lk_block;
#pragma clang loop unroll(full)
        for (int t = 0; t < 4 * nkt; t++){
            const aie::vector<bf16, 64> mt = (t & 2) ? m1 : m0;
            const aie::vector<bf16, 64> e = aie::exp2<bf16>(aie::msc(aie::mul(aie::load_v<64>(p + t * 64), exp_scale), mt, exp_scale).template to_vector<float>());
            const ACC ea = aie::mul(e, ones);
            if (t & 2) l1 = aie::mac(l1, e, ones); else l0 = aie::mac(l0, e, ones);
            out << ea.template to_vector<bfp16ebs8>();
        }
        aie::store_v(l + (2 * hh) * 64, l0.template to_vector<float>());
        aie::store_v(l + (2 * hh + 1) * 64, l1.template to_vector<float>());
    }
}
#else
void exp_block(bf16 *__restrict s, const bf16 *__restrict mrep, float *__restrict l) {
    using ACC = aie::accum<accfloat, 64>;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)s);
    for (int hh = 0; hh < halves; hh++){
        const ACC minus_m0 = aie::mul(aie::load_v<64>(mrep + (2 * hh) * 64), neg_exp_scale);
        const ACC minus_m1 = aie::mul(aie::load_v<64>(mrep + (2 * hh + 1) * 64), neg_exp_scale);
        ACC l0(aie::load_v<64>(l + (2 * hh) * 64));
        ACC l1(aie::load_v<64>(l + (2 * hh + 1) * 64));
        const bf16 *p = s + hh * lq * lk_block;
        for (int kt = 0; kt < nkt; kt++)
        chess_prepare_for_pipelining chess_loop_range(nkt, nkt) {
            aie::vector<bf16, 64> e0 = aie::exp2<bf16>(aie::mac(minus_m0, aie::load_v<64>(p), exp_scale).template to_vector<float>());
            aie::vector<bf16, 64> e1 = aie::exp2<bf16>(aie::mac(minus_m0, aie::load_v<64>(p + 64), exp_scale).template to_vector<float>());
            aie::vector<bf16, 64> e2 = aie::exp2<bf16>(aie::mac(minus_m1, aie::load_v<64>(p + 128), exp_scale).template to_vector<float>());
            aie::vector<bf16, 64> e3 = aie::exp2<bf16>(aie::mac(minus_m1, aie::load_v<64>(p + 192), exp_scale).template to_vector<float>());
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
#endif

// y += P V for one block. V^T of the block: [dh pair 0..3][key tile][V00 V01 V10 V11] then [dh block 8][key tile][V0 V1]
// (72 B tiles; V00: dh block 2p, keys 0-7 of the tile; V01: keys 8-15; V10 / V11: dh block 2p + 1). The y tiles of a
// (half, pair) stay in the accumulators over the block's key tiles. y: [row group][dh block][8 x 8 fp32].
void _attn_pv_block(float *__restrict y, const bfp16ebs8 *__restrict pb, const bfp16ebs8 *__restrict v) {
    using ACC = aie::accum<accfloat, 64>;
    constexpr unsigned size_C = 64;
    constexpr int pair_bytes = nkt * 4 * bfp16_tile_bytes;
    constexpr int half_p_bytes = nkt * 4 * bfp16_tile_bytes;
    // one pipelined loop over the 16 (half, dh pair) units, key tiles unrolled; then the odd dh block per half
#ifdef VA_PV_NOPIPE
#pragma clang loop pipeline(disable)
#endif
    for (int it = 0; it < halves * (dhb / 2); it++)
    chess_prepare_for_pipelining chess_loop_range(halves * (dhb / 2), halves * (dhb / 2)) {
        const int hh = it / (dhb / 2);
        const int dp = it % (dhb / 2);
        const uint8_t *p_h = (const uint8_t*)pb + hh * half_p_bytes;
        {
            float *__restrict pY1 = y + hh * lq * dh + dp * 2 * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            ACC Y00(aie::load_v<size_C>(pY1));
            ACC Y01(aie::load_v<size_C>(pY1 + size_C));
            ACC Y10(aie::load_v<size_C>(pY2));
            ACC Y11(aie::load_v<size_C>(pY2 + size_C));
#ifdef VA_PV_FLAT3
            v64bfp16ebs8_unaligned *pv_ = (v64bfp16ebs8_unaligned *)((const uint8_t*)v + dp * pair_bytes);
            v64bfp16ebs8_unaligned *pp_ = (v64bfp16ebs8_unaligned *)p_h;
            fifo_state_t fv, fp;
            fv.pos = 0;
            fp.pos = 0;
#define VA_POP(p, f) aie::block_vector<bfp16ebs8, 64>((::fifo_ld_fill(p, f), ::fifo_ld_pop(p, f)))
#pragma clang loop unroll(full)
            for (int kt = 0; kt < nkt; kt++){
                aie::block_vector<bfp16ebs8, 64> V00 = VA_POP(pv_, fv);
                aie::block_vector<bfp16ebs8, 64> V01 = VA_POP(pv_, fv);
                aie::block_vector<bfp16ebs8, 64> V10 = VA_POP(pv_, fv);
                aie::block_vector<bfp16ebs8, 64> V11 = VA_POP(pv_, fv);
                aie::block_vector<bfp16ebs8, 64> P0 = VA_POP(pp_, fp);
                aie::block_vector<bfp16ebs8, 64> P1 = VA_POP(pp_, fp);
                aie::block_vector<bfp16ebs8, 64> P2 = VA_POP(pp_, fp);
                aie::block_vector<bfp16ebs8, 64> P3 = VA_POP(pp_, fp);
                Y00 = mac_8x8_8x8T(P0, V00, Y00);
                Y01 = mac_8x8_8x8T(P0, V10, Y01);
                Y10 = mac_8x8_8x8T(P2, V00, Y10);
                Y11 = mac_8x8_8x8T(P2, V10, Y11);
                Y00 = mac_8x8_8x8T(P1, V01, Y00);
                Y01 = mac_8x8_8x8T(P1, V11, Y01);
                Y10 = mac_8x8_8x8T(P3, V01, Y10);
                Y11 = mac_8x8_8x8T(P3, V11, Y11);
            }
#undef VA_POP
#else
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + dp * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
#pragma clang loop unroll(full)
            for (int kt = 0; kt < nkt; kt++){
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
#endif
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY1 + size_C, Y01.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
            aie::store_v(pY2 + size_C, Y11.template to_vector<float>());
        }
    }
#ifdef VA_PV_NOPIPE
#pragma clang loop pipeline(disable)
#endif
    for (int hh = 0; hh < halves; hh++)
    chess_prepare_for_pipelining chess_loop_range(halves, halves) {
        const uint8_t *p_h = (const uint8_t*)pb + hh * half_p_bytes;
        {
            // the odd last dh block
            float *__restrict pY1 = y + hh * lq * dh + (dhb - 1) * size_C;
            float *__restrict pY2 = pY1 + dhb * size_C;
            ACC Y00(aie::load_v<size_C>(pY1));
            ACC Y10(aie::load_v<size_C>(pY2));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sV((const bfp16ebs8*)((const uint8_t*)v + (dhb / 2) * pair_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)p_h);
#pragma clang loop unroll(full)
            for (int kt = 0; kt < nkt; kt++){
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
            aie::store_v(pY1, Y00.template to_vector<float>());
            aie::store_v(pY2, Y10.template to_vector<float>());
        }
    }
}
#endif
