// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef ATTN_KERNEL_H
#define ATTN_KERNEL_H
#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>

// Every per-row quantity stays in the 8 x 8 tile form of the scores: tile (row tile r, key tile t) holds rows 8 r .. + 7
// and keys 8 t .. + 7 at lane 8 i + j. A row's running max m and its sum l are kept the same way, each row's value in all
// 8 lanes of its tile row, so they combine with the score and y tiles lane by lane. Scores are in log2 units: the host
// scales q by log2(e), so P = exp2(x) with x = q k - m.
//   p   bfp16 [row tile][key tile 8][72]         P of the block, the left side of P V
//   y   fp32 [row tile][dh tile 8][64]
//   l   fp32 [row tile][64]
//   nm  bf16 [row tile][64]                      -m
// The matrix loops work on groups of 4 accumulators: the core has 5 accumulator registers and 2 stream fill registers,
// and a group loop that is software-pipelined keeps two groups live and spills.

using ACC = aie::accum<accfloat, 64>;
using BFP = aie::block_vector<bfp16ebs8, 64>;

inline __attribute__((always_inline)) int16 clamp8(int v) { return (int16)(v < -8 ? -8 : (v > 8 ? 8 : v)); }

// x of group (row tile r, key quad kq) of a block: q [row tile][dh block 8][72] against K [key quad 2][dh block 8][4][72],
// the accumulators starting at -m. On the last block, keys at or past lim (L_valid - the block's first key) start at the
// most negative bf16 instead, so their exp2 is 0. Same math as aie::mmul<8, 8, 8, bf16, bf16> built with
// AIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16, minus its conversions.
template <bool TAIL>
inline __attribute__((always_inline)) void group_x(ACC &C0, ACC &C1, ACC &C2, ACC &C3, const uint8_t *__restrict q,
                                                   const uint8_t *__restrict k, const bf16 *__restrict nm, int r, int kq, int lim) {
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sQ((const bfp16ebs8*)(q + r * 8 * bfp16_tile_bytes));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sK((const bfp16ebs8*)(k + kq * 32 * bfp16_tile_bytes));
    const aie::vector<bf16, 64> neg_m = aie::load_v<64>(nm + r * 64);
    if constexpr (TAIL) {
        // Built on each call: Peano's loader does not initialize globals.
        alignas(aie::vector_decl_align) int16 col[64];
        for (int z = 0; z < 64; z++) col[z] = z & 7;
        const aie::vector<int16, 64> col_vec = aie::load_v<64>(col);
        const aie::vector<bf16, 64> lowest = aie::broadcast<bf16, 64>(-0x1.FEp127f);
        const int lim0 = lim - 32 * kq;
        C0.from_vector(aie::select(lowest, neg_m, aie::lt(col_vec, clamp8(lim0))));
        C1.from_vector(aie::select(lowest, neg_m, aie::lt(col_vec, clamp8(lim0 - 8))));
        C2.from_vector(aie::select(lowest, neg_m, aie::lt(col_vec, clamp8(lim0 - 16))));
        C3.from_vector(aie::select(lowest, neg_m, aie::lt(col_vec, clamp8(lim0 - 24))));
    } else {
        C0.from_vector(neg_m);
        C1 = C0;
        C2 = C0;
        C3 = C0;
    }
    AIE_LOOP_UNROLL_FULL
    for (int i = 0; i < dh / 8; i++) {
        const BFP Q = sQ.pop();
        C0 = mac_8x8_8x8T(Q, sK.pop(), C0);
        C1 = mac_8x8_8x8T(Q, sK.pop(), C1);
        C2 = mac_8x8_8x8T(Q, sK.pop(), C2);
        C3 = mac_8x8_8x8T(Q, sK.pop(), C3);
    }
}

// After move_max: y and l of row tile r times exp2(old m - new m) = exp2(new -m - old -m), the difference in fp32;
// exp2(0) = 1 in the rows whose m stayed.
__attribute__((noinline)) void rescale_row(float *__restrict y, float *__restrict l, const bf16 *__restrict nm,
                                           const bf16 *__restrict old, int r) {
    ACC a, b;
    a.from_vector(aie::load_v<64>(nm + r * 64));
    b.from_vector(aie::load_v<64>(old));
    ACC c_acc;
    c_acc.from_vector(aie::exp2<bf16>(aie::sub(a, b).template to_vector<float>()));
    const aie::vector<float, 64> cv = c_acc.template to_vector<float>();
    float *pY = y + r * 8 * 64;
    for (int d = 0; d < dh / 8; d++) {
        const ACC v = aie::mul(cv, aie::load_v<64>(pY + d * 64));
        aie::store_v(pY + d * 64, v.template to_vector<float>());
    }
    const ACC lv = aie::mul(cv, aie::load_v<64>(l + r * 64));
    aie::store_v(l + r * 64, lv.template to_vector<float>());
}

// The rare path, off the score loop: group (r, kq)'s P passed 2^lazy_max_step somewhere (seed: the row tile's first
// group of the call's first block, m not set yet). x again, then m of each row whose max x is above lazy_max_step - 1
// (every row when seeding) moves up to that row's max; the caller keeps the old -m row for rescale_row. (Any code after
// the m update in this function, even one more store, runs Peano out of registers, hence the split.)
template <bool TAIL>
__attribute__((noinline)) void move_max(bf16 *__restrict nm, const uint8_t *__restrict q,
                                        const uint8_t *__restrict k, int r, int kq, int lim, bool seed) {
    ACC C0, C1, C2, C3;
    group_x<TAIL>(C0, C1, C2, C3, q, k, nm, r, kq, lim);
    const aie::vector<bf16, 64> mx = aie::max(aie::max(C0.template to_vector<bf16>(), C1.template to_vector<bf16>()),
                                              aie::max(C2.template to_vector<bf16>(), C3.template to_vector<bf16>()));
    // the 8 lanes of each row: transpose, fold to 16 lanes (row i at lanes i and 8 + i), back to the tile form
    const aie::vector<bf16, 64> tr = aie::transpose(mx, 8, 8);
    const aie::vector<bf16, 32> h32 = aie::max(tr.template extract<32>(0), tr.template extract<32>(1));
    const aie::vector<bf16, 16> h16 = aie::max(h32.template extract<16>(0), h32.template extract<16>(1));
    const aie::vector<bf16, 16> r16 = aie::max(h16, aie::concat(h16.template extract<8>(1), h16.template extract<8>(0)));
    const aie::vector<bf16, 64> row_max = aie::transpose(aie::concat(r16, r16, r16, r16), 8, 8);

    const aie::vector<bf16, 64> prev = aie::load_v<64>(nm + r * 64);
    const bf16 bar = seed ? (bf16)-0x1.FEp127f : (bf16)((float)lazy_max_step - 1.0f);
    const aie::mask<64> moved = aie::gt(row_max, aie::broadcast<bf16, 64>(bar));
    const aie::vector<bf16, 64> next = aie::select(prev, aie::sub(prev, row_max), moved);
    aie::store_v(nm + r * 64, next);
}

// P = exp2(x) of one 64-key block, written [row tile][key tile 8]. A group whose P passes 2^lazy_max_step moves m
// (move_max) and its row tile starts over: the K piece is still in local memory, so the redo only costs time, and m only
// moves up, so it ends. The bar keeps P <= 2^32: P is bfp16 with per-block exponents and l / y accumulate in fp32.
template <bool TAIL>
__attribute__((noinline)) void qk_exp_redo(uint8_t *__restrict p, bf16 *__restrict nm, float *__restrict y, float *__restrict l,
                                           const uint8_t *__restrict q, const uint8_t *__restrict k, int lim) {
    const aie::vector<bf16, 64> bar = aie::broadcast<bf16, 64>((bf16)4294967296.0f);
    AIE_LOOP_NO_PIPELINE
    for (int g = 0; g < row_tiles * 2; g++) {
        const int r = g >> 1, kq = g & 1;
        ACC C0, C1, C2, C3;
        group_x<TAIL>(C0, C1, C2, C3, q, k, nm, r, kq, lim);
        const aie::vector<bf16, 64> E0 = aie::exp2<bf16>(C0.template to_vector<float>());
        const aie::vector<bf16, 64> E1 = aie::exp2<bf16>(C1.template to_vector<float>());
        const aie::vector<bf16, 64> E2 = aie::exp2<bf16>(C2.template to_vector<float>());
        const aie::vector<bf16, 64> E3 = aie::exp2<bf16>(C3.template to_vector<float>());
        if (!aie::gt(aie::max(aie::max(E0, E1), aie::max(E2, E3)), bar).empty()) [[unlikely]] {
            alignas(aie::vector_decl_align) bf16 old[64];
            aie::store_v(old, aie::load_v<64>(nm + r * 64));
            move_max<TAIL>(nm, q, k, r, kq, lim, false);
            rescale_row(y, l, nm, old, r);
            g = 2 * r - 1;
            continue;
        }
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)(p + g * 4 * bfp16_tile_bytes));
        out << ACC(E0).template to_vector<bfp16ebs8>();
        out << ACC(E1).template to_vector<bfp16ebs8>();
        out << ACC(E2).template to_vector<bfp16ebs8>();
        out << ACC(E3).template to_vector<bfp16ebs8>();
    }
}

// Fast path: the block's groups straight through with the m they start with, the max of every P kept on the side. Returns
// true when some P passed 2^lazy_max_step: the caller then runs the block again with qk_exp_redo. Row tiles are independent
// and the redo starts from the same m, so it leaves every row tile as if it had run alone.
template <bool TAIL>
bool qk_exp(uint8_t *__restrict p, const bf16 *__restrict nm, const uint8_t *__restrict q, const uint8_t *__restrict k, int lim) {
    aie::vector<bf16, 64> top = aie::zeros<bf16, 64>();
    for (int g = 0; g < row_tiles * 2; g++) {
        const int r = g >> 1, kq = g & 1;
        ACC C0, C1, C2, C3;
        group_x<TAIL>(C0, C1, C2, C3, q, k, nm, r, kq, lim);
        const aie::vector<bf16, 64> E0 = aie::exp2<bf16>(C0.template to_vector<float>());
        const aie::vector<bf16, 64> E1 = aie::exp2<bf16>(C1.template to_vector<float>());
        const aie::vector<bf16, 64> E2 = aie::exp2<bf16>(C2.template to_vector<float>());
        const aie::vector<bf16, 64> E3 = aie::exp2<bf16>(C3.template to_vector<float>());
        top = aie::max(top, aie::max(aie::max(E0, E1), aie::max(E2, E3)));
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out((bfp16ebs8*)(p + g * 4 * bfp16_tile_bytes));
        out << ACC(E0).template to_vector<bfp16ebs8>();
        out << ACC(E1).template to_vector<bfp16ebs8>();
        out << ACC(E2).template to_vector<bfp16ebs8>();
        out << ACC(E3).template to_vector<bfp16ebs8>();
    }
    return !aie::gt(top, aie::broadcast<bf16, 64>((bf16)4294967296.0f)).empty();
}

// y += P V of NB 64-key blocks (1 or 2): V^T [dh pair 4][key tile 8][2][72] (a tile row: 8 keys of one dh column). One
// row tile of P, held in registers, against 4 dh tiles at a time, 2 from each of two streams; the second block's P and
// V^T go into the same accumulators after the first's, so y passes through local memory once for both, and each y
// value gets the same fp32 additions in the same order as one block at a time.
template <int NB>
void pv_block(float *__restrict y, const uint8_t *__restrict p0, const uint8_t *__restrict v0, const uint8_t *__restrict p1,
              const uint8_t *__restrict v1) {
    AIE_LOOP_NO_PIPELINE
    for (int g = 0; g < row_tiles * 2; g++) {
        const int r = g >> 1, dq = g & 1;
        float *pY = y + (r * 8 + 4 * dq) * 64;
        ACC Y0, Y1, Y2, Y3;
        Y0.from_vector(aie::load_v<64>(pY));
        Y1.from_vector(aie::load_v<64>(pY + 64));
        Y2.from_vector(aie::load_v<64>(pY + 128));
        Y3.from_vector(aie::load_v<64>(pY + 192));
        AIE_LOOP_UNROLL_FULL
        for (int nb = 0; nb < NB; nb++) {
            const uint8_t *__restrict p = nb ? p1 : p0;
            const uint8_t *__restrict v = nb ? v1 : v0;
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sP((const bfp16ebs8*)(p + r * 8 * bfp16_tile_bytes));
            BFP P[key_tiles];
            AIE_LOOP_UNROLL_FULL
            for (int t = 0; t < key_tiles; t++) P[t] = sP.pop();
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA((const bfp16ebs8*)(v + (2 * dq) * 16 * bfp16_tile_bytes));
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sB((const bfp16ebs8*)(v + (2 * dq + 1) * 16 * bfp16_tile_bytes));
            AIE_LOOP_UNROLL_FULL
            for (int t = 0; t < key_tiles; t++) {
                Y0 = mac_8x8_8x8T(P[t], sA.pop(), Y0);
                Y1 = mac_8x8_8x8T(P[t], sA.pop(), Y1);
                Y2 = mac_8x8_8x8T(P[t], sB.pop(), Y2);
                Y3 = mac_8x8_8x8T(P[t], sB.pop(), Y3);
            }
        }
        aie::store_v(pY, Y0.template to_vector<float>());
        aie::store_v(pY + 64, Y1.template to_vector<float>());
        aie::store_v(pY + 128, Y2.template to_vector<float>());
        aie::store_v(pY + 192, Y3.template to_vector<float>());
    }
}

// l += the row sums of P: P times a tile of ones sums a P tile row into all 8 lanes of that row, from the same bfp16
// values P V takes. 4 row tiles at a time, 2 from each of two streams.
void l_block(float *__restrict l, const uint8_t *__restrict p) {
    const BFP ones = ACC(aie::broadcast<bf16, 64>(1.0f)).template to_vector<bfp16ebs8>();
    AIE_LOOP_NO_PIPELINE
    for (int rq = 0; rq < row_quads; rq++) {
        float *pL = l + rq * 4 * 64;
        ACC L0, L1, L2, L3;
        L0.from_vector(aie::load_v<64>(pL));
        L1.from_vector(aie::load_v<64>(pL + 64));
        L2.from_vector(aie::load_v<64>(pL + 128));
        L3.from_vector(aie::load_v<64>(pL + 192));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sA((const bfp16ebs8*)(p + rq * 32 * bfp16_tile_bytes));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sB((const bfp16ebs8*)(p + (rq * 32 + 16) * bfp16_tile_bytes));
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < key_tiles; t++) {
            L0 = mac_8x8_8x8T(sA.pop(), ones, L0);
            L2 = mac_8x8_8x8T(sB.pop(), ones, L2);
        }
        AIE_LOOP_UNROLL_FULL
        for (int t = 0; t < key_tiles; t++) {
            L1 = mac_8x8_8x8T(sA.pop(), ones, L1);
            L3 = mac_8x8_8x8T(sB.pop(), ones, L3);
        }
        aie::store_v(pL, L0.template to_vector<float>());
        aie::store_v(pL + 64, L1.template to_vector<float>());
        aie::store_v(pL + 128, L2.template to_vector<float>());
        aie::store_v(pL + 192, L3.template to_vector<float>());
    }
}

// o of row tile r: y / l, its 8 dh tiles [dh tile 8][64] (the memtile writes them row-major)
void output_tile(bf16 *__restrict o, const float *__restrict y, const float *__restrict l, int r) {
    alignas(aie::vector_decl_align) float inv[64];
    for (int i = 0; i < 64; i += 16) aie::store_v(inv + i, aie::inv(aie::load_v<16>(l + r * 64 + i)));
    const aie::vector<float, 64> iv = aie::load_v<64>(inv);
    const float *pY = y + r * 8 * 64;
    for (int d = 0; d < dh / 8; d++) {
        const ACC v = aie::mul(aie::load_v<64>(pY + d * 64), iv);
        aie::store_v(o + d * 64, v.template to_vector<bf16>());
    }
}

// one piece's bytes [from, to) to dst, 64 bytes at a time
void copy_bytes(uint8_t *__restrict dst, const uint8_t *__restrict src, int bytes) {
    for (int i = 0; i < bytes; i += 64) aie::store_v(dst + i, aie::load_v<64>(src + i));
}
#endif
