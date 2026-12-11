// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// SHARE build: the 4 cores of a column split n instead of k, so every Q4_K block of a k slice is dequantised once
// per column (the TEXT build dequantises each block in both row pairs).
//
// Core row R (tile row 2 + R) computes 256 m x 64 n of the 512 x 128 of its column: rows 256 (R / 2) .., blocks
// {0, 1} of the column (n 0-63) when R is even, blocks {2, 3} (n 64-127) when R is odd. The weights of
// blocks 0 / 1 (W_E) are kept in tiles 2 and 3, those of blocks 2 / 3 (W_O) in tiles 4 and 5, each copy as
// [block 2][k half 2][kt 16][n8 4] bfp16 tiles; row 2 reads tile 2, row 3 tile 4, row 4 tile 3, row 5 tile 5.
// Per k slice every core dequantises one whole block into both copies of its set:
//   R 0: block 0 -> slot 0 of tiles 2, 3   R 1: block 1 -> slot 1 of tiles 2, 3
//   R 2: block 2 -> slot 0 of tiles 4, 5   R 3: block 3 -> slot 1 of tiles 4, 5
// Block b arrives in tile 2 + b. GLU (act 3 / 5): the host's blocks are [up 0, up 1, gate 0, gate 1], and each
// core must hold up and gate of the same channels, so rows 3 and 4 swap sources (row 3 dequantises block 2 from
// tile 4, row 4 block 1 from tile 3): W_E = [up 0 | gate 0], W_O = [up 1 | gate 1]. Rows 3 and 4 take one qw credit
// of both tiles 3 and 4 every slice, whichever they read.
//
// x: the pair's 32 m8 groups of a slice arrive alternately in its two tiles (even groups in the even tile); both
// cores read both chunks of a step (tile x credits: 2 per chunk) and stay in step through the pair barrier.
// y_acc: bf16 [m8 32][n8 8][64]; the output DMA sends it in 4 chunks of 8 m8 groups.
#pragma once
#include "dequant_mm_acc16.h"

constexpr int bar_lock = 7;    // column barrier
constexpr int barx_lock = 8;   // column barrier, second phase of row 3

static constexpr int S_M8_GROUPS = 32;                  // 256 m rows per core
static constexpr int S_Y_ROW_GROUP = 8 * 64;            // one m8 group of y_acc: 8 n8 tiles (elements)
static constexpr int S_Y_CHUNK = 8 * S_Y_ROW_GROUP;     // one output DMA chunk: 8 m8 groups (elements)
static constexpr int S_BLOCK = 2 * HALF_REGION;         // one dequantised block in a copy (9216 B)

// one m8 x chunk ([kt 32] A tiles) against the 2 blocks of the copy into the y_acc group y8; the block b of a
// group is its n8 tiles 4 b .. 4 b + 3. One chunk per call: two chunks in one body (pointer selects per
// iteration) spilled (272 vs 180 bundles per 128 MMULs), and so did the k half bases derived from x0 / w inside
// the body; x1 = x0 + 16 tiles and wh[2 b + h] = half region h of block b come in as in mac14u.
static __attribute__((noinline)) void
mac_share(bf16 *__restrict y8, const uint8 *__restrict x0, const uint8 *__restrict x1, const uint8 *const *__restrict wh) {
    AIE_LOOP_RANGE(2, 2)
    for (int b = 0; b < 2; b++) {
        bf16 *y = y8 + b * 4 * 64;
        aie::accum<accfloat, 64> c0 = acc_ld(y), c1 = acc_ld(y + 64), c2 = acc_ld(y + 128), c3 = acc_ld(y + 192);
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x0);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        {
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs((const bfp16ebs8 *)x1);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> ws((const bfp16ebs8 *)wh[2 * b + 1]);
#pragma clang loop unroll(full)
            for (int k = 0; k < 16; k++) {
                auto a = xs.pop();
                auto b0 = ws.pop(); auto b1 = ws.pop(); auto b2 = ws.pop(); auto b3 = ws.pop();
                c0 = mac_8x8_8x8T(a, b0, c0); c1 = mac_8x8_8x8T(a, b1, c1);
                c2 = mac_8x8_8x8T(a, b2, c2); c3 = mac_8x8_8x8T(a, b3, c3);
            }
        }
        acc_st(y, c0); acc_st(y + 64, c1); acc_st(y + 128, c2); acc_st(y + 192, c3);
    }
}

// dq_q_g into two copies
static inline __attribute__((always_inline)) void
dq_q_g2(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo0, aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo1,
        const uint4 *qs, const bf16 *__restrict tab) {
    const aie::vector<uint8, 64> bias = aie::broadcast<uint8, 64>(0x43);
    const aie::vector<bf16, 64> c128 = aie::broadcast<bf16, 64>(bfloat16(128.0f));
    // not unrolled: the unrolled body's spills pushed the frame of dq_block2 past the 2 KB stack (into tab_a)
#pragma clang loop unroll(disable)
    for (int kt = 0; kt < 4; kt++) {
        aie::vector<uint8, 128> p = aie::vector_cast<uint8>(aie::load_v<256>(qs + kt * 128));
        auto e = aie::interleave_unzip(p.extract<64>(0), p.extract<64>(1), 4);
        auto f = aie::interleave_unzip(e.first, e.second, 4);
        aie::vector<uint4, 128> g01 = aie::vector_cast<uint4>(f.first), g23 = aie::vector_cast<uint4>(f.second);
        aie::vector<uint4, 64> pt[4] = {g01.extract<64>(0), g01.extract<64>(1), g23.extract<64>(0), g23.extract<64>(1)};
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; j++) {
            aie::vector<uint8, 64> tt = aie::transpose(aie::unpack(pt[j]), 8, 8);
            aie::vector<bf16, 64> q = aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(tt, bias, 1)));
            aie::vector<bf16, 64> sv = aie::load_v<64>(tab + j * 64);
            aie::accum<accfloat, 64> acc(aie::load_v<64>(tab + (4 + j) * 64));
            acc = aie::msc(acc, sv, c128);
            acc = aie::mac(acc, q, sv);
            auto v = ::to_v64bfp16ebs8(acc);
            wo0 << v;
            wo1 << v;
        }
    }
}

// a whole Q4_K block (both k halves, 8 groups of 32 k) -> [k half 2][kt 16][n8 4] in out0 and out1; the groups
// of the two halves are consecutive in the block (scales, mins, qs), so one pass over 8 groups
static __attribute__((noinline)) void
dq_block2(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk, bf16 *__restrict tA, bf16 *__restrict tB) {
    const uint8 *sc = blk;
    const uint8 *mn = blk + 256;
    const uint4 *qs = (const uint4 *)(blk + 512);
    const bf16 *pS = (const bf16 *)(blk + 512 + 4096);
    aie::vector<bf16, 32> S = aie::load_v<32>(pS), M = aie::load_v<32>(pS + 32);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo0((bfp16ebs8 *)out0), wo1((bfp16ebs8 *)out1);
    constexpr int QS_G = 4 * 128;

    dq_tab_g(tA, sc, mn, 0, S, M);
    bf16 *cur = tA, *nxt = tB;
    // the last pass builds a table from the mins (inside the block) that nobody reads
#pragma clang loop unroll(disable)
    for (int g = 0; g < 8; g++) {
        dq_tab_g(nxt, sc, mn, g + 1, S, M);
        dq_q_g2(wo0, wo1, qs + g * QS_G, cur);
        bf16 *t = cur; cur = nxt; nxt = t;
    }
}

#ifndef SHARE_DQCOPY
#define SHARE_DQCOPY 1
#endif
// the same through one stream: both k halves into out0 with dq_half2, then out0 copied to out1 (64 B vectors;
// both copies are 64 B aligned)
static __attribute__((noinline)) void
dq_block_copy(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk, bf16 *__restrict tA,
              bf16 *__restrict tB) {
    dq_half2(out0, blk, 0, tA, tB);
    dq_half2(out0 + HALF_REGION, blk, 1, tA, tB);
    AIE_LOOP_RANGE(S_BLOCK / 256, S_BLOCK / 256)
    for (int i = 0; i < S_BLOCK; i += 256) {
        aie::vector<uint8, 64> v0 = aie::load_v<64>(out0 + i), v1 = aie::load_v<64>(out0 + i + 64);
        aie::vector<uint8, 64> v2 = aie::load_v<64>(out0 + i + 128), v3 = aie::load_v<64>(out0 + i + 192);
        aie::store_v(out1 + i, v0); aie::store_v(out1 + i + 64, v1);
        aie::store_v(out1 + i + 128, v2); aie::store_v(out1 + i + 192, v3);
    }
}

// all 4 cores of the column: row 3 collects row 2, row 4 rows 3 and 5, then row 4 lets rows 3 and 5 go and row 3
// row 2 (locks 7 / 8 of rows 2-5)
template <int R>
static inline __attribute__((always_inline)) void column_barrier() {
    if constexpr (R == 0) {
        _up_lock_release(bar_lock, 1);
        _lock_acquire(bar_lock, 1);
    } else if constexpr (R == 1) {
        _lock_acquire(bar_lock, 1);
        _up_lock_release(bar_lock, 1);
        _lock_acquire(barx_lock, 1);
        _down_lock_release(bar_lock, 1);
    } else if constexpr (R == 2) {
        _lock_acquire(bar_lock, 2);
        _down_lock_release(barx_lock, 1);
        _up_lock_release(bar_lock, 1);
    } else {
        _down_lock_release(bar_lock, 1);
        _lock_acquire(bar_lock, 1);
    }
}

// x lock of the partner tile of the row pair (even core: above, odd core: below)
template <bool EVEN>
static inline __attribute__((always_inline)) void partner_acquire(int id) {
    if constexpr (EVEN) _up_lock_acquire(id, 1);
    else _down_lock_acquire(id, 1);
}
template <bool EVEN>
static inline __attribute__((always_inline)) void partner_release(int id) {
    if constexpr (EVEN) _up_lock_release(id, 1);
    else _down_lock_release(id, 1);
}

static inline __attribute__((always_inline)) void zero_group_s(bf16 *__restrict y) {
    const aie::vector<bf16, 64> z = aie::zeros<bf16, 64>();
    for (int i = 0; i < S_Y_ROW_GROUP; i += 64) aie::store_v(y + i, z);
}

// GLU: n8 tiles 0-3 of an m8 group hold 32 up channels, tiles 4-7 the gate channels of the same hidden channels;
// silu(gate) * up replaces the up tiles, the gate tiles go out unchanged and the host skips them
static __attribute__((noinline)) void glu_inplace_s(bf16 *__restrict y) {
    constexpr int V = 64;
    for (int g = 0; g < 8; g++) {
        bf16 *u = y + g * S_Y_ROW_GROUP;
        for (int t = 0; t < 4; t += 2) {
            aie::vector<bf16, V> g0 = aie::load_v<V>(u + (t + 4) * V), u0 = aie::load_v<V>(u + t * V);
            aie::vector<bf16, V> g1 = aie::load_v<V>(u + (t + 5) * V), u1 = aie::load_v<V>(u + (t + 1) * V);
            aie::vector<bf16, V> r0 = aie::mul(u0, getSiluBf16_nonLUT<V>(g0)).template to_vector<bf16>();
            aie::vector<bf16, V> r1 = aie::mul(u1, getSiluBf16_nonLUT<V>(g1)).template to_vector<bf16>();
            aie::store_v(u + t * V, r0);
            aie::store_v(u + (t + 1) * V, r1);
        }
    }
}

// act 5: the 32 hidden channels of every m8 group leave as 4 bfp16 x tiles (288 B = 18 units of 16 B). The memtile
// puts 16 B unit (n8 tile n, row t) of a group at row t, byte 16 n of the core's 128 B in that row, and the host
// writes the 8 rows' 128 B of a group contiguous; so unit u goes to tile u % 8, row u / 8 and the 4 tiles arrive
// at the start of the group's 1 KB. s = 288 B scratch (16 B aligned).
static __attribute__((noinline)) void glu_bfp_inplace_s(bf16 *__restrict y, uint8 *__restrict s) {
    constexpr int V = 64;
    for (int g = 0; g < 8; g++) {
        bf16 *u = y + g * S_Y_ROW_GROUP;
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
            aie::vector<bf16, V> g0 = aie::load_v<V>(u + 4 * V), u0 = aie::load_v<V>(u + 0 * V);
            aie::vector<bf16, V> g1 = aie::load_v<V>(u + 5 * V), u1 = aie::load_v<V>(u + 1 * V);
            aie::vector<bf16, V> g2 = aie::load_v<V>(u + 6 * V), u2 = aie::load_v<V>(u + 2 * V);
            aie::vector<bf16, V> g3 = aie::load_v<V>(u + 7 * V), u3 = aie::load_v<V>(u + 3 * V);
            aie::vector<bf16, V> s0 = getSiluBf16_nonLUT<V>(g0), s1 = getSiluBf16_nonLUT<V>(g1);
            aie::vector<bf16, V> s2 = getSiluBf16_nonLUT<V>(g2), s3 = getSiluBf16_nonLUT<V>(g3);
            so << ::to_v64bfp16ebs8(aie::mul(u0, s0));
            so << ::to_v64bfp16ebs8(aie::mul(u1, s1));
            so << ::to_v64bfp16ebs8(aie::mul(u2, s2));
            so << ::to_v64bfp16ebs8(aie::mul(u3, s3));
        }
        uint8 *yb = (uint8 *)u;
#pragma clang loop unroll(full)
        for (int m = 0; m < 18; m++) aie::store_v(yb + 128 * (m % 8) + 16 * (m / 8), aie::load_v<16>(s + 16 * m));
    }
}

static inline __attribute__((always_inline)) void act_inplace_s(bf16 *__restrict y, int act, uint8 *scratch) {
    constexpr int V = 64;
    if (act == 5) {
        glu_bfp_inplace_s(y, scratch);
    } else if (act == 3) {
        glu_inplace_s(y);
    } else if (act == 1) {
        silu_inplace(y);   // S_Y_CHUNK == Y_CHUNK
    } else if (act == 2) {
        for (int i = 0; i < S_Y_CHUNK; i += V) aie::store_v(y + i, getGeluBf16_nonLUT<V>(aie::load_v<V>(y + i)));
    } else if (act == 4) {
        gelu_s_inplace(y);
    }
}

// x0 / x1: this tile's x chunks, xp0 / xp1 the partner tile's; qw: this tile's block, qwp: the other tile of rows
// 3 / 4 (unused by rows 2 / 5); w: the copy this core reads; d0 / d1: the two copies it dequantises into
template <int R>
static inline __attribute__((always_inline)) void
dequant_mm_share(bf16 *y_acc, uint8 *x0, uint8 *x1, uint8 *xp0, uint8 *xp1, uint8 *qw, uint8 *qwp, uint8 *w,
                 uint8 *d0, uint8 *d1, int *K_div_k, int *rtp_act, bf16 *tab_a, bf16 *tab_b) {
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    constexpr bool EVEN = R % 2 == 0;
    constexpr bool MID = R == 1 || R == 2;        // rows 3 / 4: credits of both tiles 3 and 4
    constexpr int slot = R % 2;                   // the block's place in the copies
    bool is_x_ping = false;
    int k_slices = 1, act = 0;
    const uint8 *src = qw;
    const uint8 *wh[4] = {w, w + HALF_REGION, w + S_BLOCK, w + S_BLOCK + HALF_REGION};

    int k = 0;
    do {
        _lock_acquire(qw_cons_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_acquire(qw_cons_lock, 1);
            else _down_lock_acquire(qw_cons_lock, 1);
        }
        // the RTPs once the first weights of the dispatch have arrived (the host writes them while this core may
        // already wait in its next call)
        if (k == 0) {
            k_slices = ((volatile int *)K_div_k)[0];
            act = ((volatile int *)rtp_act)[0];
            if constexpr (MID) src = (act == 3 || act == 5) ? qwp : qw;
        }
#if SHARE_NODQ != 1
#if SHARE_DQCOPY
        dq_block_copy(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, tab_a, tab_b);
#else
        dq_block2(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, tab_a, tab_b);
#endif
#endif
        _lock_release(qw_prod_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
            else _down_lock_release(qw_prod_lock, 1);
        }
        // Barrier A: every block of the slice is in both copies
        column_barrier<R>();

        // step s: groups 2 s (even tile) and 2 s + 1 (odd tile), this tile's chunk first
        for (int s = 0; s < S_M8_GROUPS / 2; s++) {
            bf16 *y_own = y_acc + (2 * s + (EVEN ? 0 : 1)) * S_Y_ROW_GROUP;
            bf16 *y_par = y_acc + (2 * s + (EVEN ? 1 : 0)) * S_Y_ROW_GROUP;
            if (k == 0) {
                if ((s & 3) == 0) _lock_acquire(y_prod_lock, 1);
                zero_group_s(y_own);
                zero_group_s(y_par);
            }
            _lock_acquire(x_cons_lock, 1);
            partner_acquire<EVEN>(x_cons_lock);
            is_x_ping = !is_x_ping;
            const uint8 *xo = is_x_ping ? x0 : x1;
            const uint8 *xp = is_x_ping ? xp0 : xp1;
            // both cores hold their credits of this step's chunks before either takes one of the next
            pair_barrier<EVEN>();
#if SHARE_NOMAC != 1
            mac_share(y_own, xo, xo + 16 * TILE_BYTES, wh);
            mac_share(y_par, xp, xp + 16 * TILE_BYTES, wh);
#endif
            _lock_release(x_prod_lock, 1);
            partner_release<EVEN>(x_prod_lock);
        }
        // Barrier B: nobody reads the copies any more
        column_barrier<R>();
        k += 1;
    } while (k < k_slices);

#if SHARE_DBG == 1
    // layout probe: every y_acc element = its index | R << 14 (raw 16 bit)
    for (int i = 0; i < S_M8_GROUPS * S_Y_ROW_GROUP; i++) ((uint16 *)y_acc)[i] = (uint16)(i | (R << 14));
#endif
    for (int c = 0; c < S_M8_GROUPS / 8; c++) {
        act_inplace_s(y_acc + c * S_Y_CHUNK, act, (uint8 *)tab_a);
        _lock_release(y_cons_lock, 1);
    }
    aie::set_rounding(kernel_rnd);
}
