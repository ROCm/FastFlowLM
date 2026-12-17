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

// ---- act 6: the causal conv1d of the linear attention (4 taps) + silu, and the per-head l2 norm, on the output ----
// The host orders the rounds n outer, m inner (gen_dequant_mm_conv); a call counter in K_div_k[1] (reset by the
// sequence) gives the round. Per call one more qw slice follows the weights: core row R's block is its payload,
// taps [t 8][tap 4][n 8] bf16 (pre-scaled by 0.5: silu(y) = h + h tanh(h), h = y / 2), then the rows -3 .. -1 of
// the first m round [t 8][row 3][n 8]. Rows 0-2 of a core take the raw rows before them: from the payload (rows
// 0 / 1, first m round), from the lower core of the same channels in the call (rows 2 / 3: hU) or from the upper
// core in the previous call (rows 0 / 1: hL); hU / hL are [t 8][row 3][n 8] in the 768 B above tab_b of tiles 3 / 4.
// Expanded taps and scratch live in the core's own dequant slot, free after the last Barrier B; a column barrier
// at the end of the epilogue keeps it (and hL) until the partner and the upper core are done with them.
static constexpr int CV_WEXP = 0;          // [t 8][tap 4][64] bf16, the taps on every row
static constexpr int CV_HIST = 4096;       // raw previous m8 group [t 8][64] (rows 5-7 used)
static constexpr int CV_NH = 5120;         // raw last group of the current chunk
static constexpr int CV_SUMS = 6144;       // fp32 [256] per-row sum of squares (l2)
static constexpr int CV_SCALE = 7168;      // fp32 [256] per-row 1 / sqrt(sum + eps)
static constexpr int CV_RAW = 8192;        // raw rows kept for the conv state [3][t 8][8] bf16
static constexpr int CV_HX = S_BLOCK * 2 + 1024;   // hU / hL above tab_b, from the base of a w copy
static constexpr int CV_PAY_HIST = 512;    // payload: the history after the taps (bytes)

static __attribute__((noinline)) void conv_expand(bf16 *__restrict wexp, const bf16 *__restrict pay) {
    AIE_LOOP_RANGE(32, 32)
    for (int i = 0; i < 32; i++) {
        const aie::vector<bf16, 8> v = aie::load_v<8>(pay + 8 * i);
        const aie::vector<bf16, 16> v16 = aie::concat(v, v);
        const aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
        aie::store_v(wexp + 64 * i, aie::concat(v32, v32));
    }
}

// rows 5-7 of an m8 group [t 8][64] <-> [t 8][row 3][n 8]
static inline __attribute__((always_inline)) void hist_from3(bf16 *__restrict hist, const bf16 *__restrict h3) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 24; i++) aie::store_v(hist + 64 * (i / 3) + 40 + 8 * (i % 3), aie::load_v<8>(h3 + 8 * i));
}
static inline __attribute__((always_inline)) void hist_to3(bf16 *__restrict h3, const bf16 *__restrict grp) {
#pragma clang loop unroll(full)
    for (int i = 0; i < 24; i++) aie::store_v(h3 + 8 * i, aie::load_v<8>(grp + 64 * (i / 3) + 40 + 8 * (i % 3)));
}

// tiles 63..8 of a chunk, descending; src and dst are the same y (a tile is stored after its own and the next
// lower tiles' loads, and no later iteration reads it), so restrict holds for every access the loop makes
static __attribute__((noinline)) void conv_desc(const bf16 *__restrict src, bf16 *__restrict dst, const bf16 *__restrict wexp) {
    constexpr int V = 64;
    using v64 = aie::vector<bf16, 64>;
    using a64 = aie::accum<accfloat, 64>;
    AIE_LOOP_RANGE(56, 56)
    for (int i = 63; i >= 8; i--) {
        const bf16 *__restrict w = wexp + (i & 7) * 4 * V;
        const v64 cur = aie::load_v<V>(src), pv = aie::load_v<V>(src - 8 * V);
        a64 a = aie::mul(aie::shuffle_up_fill(cur, pv, 24), aie::load_v<V>(w));
        a = aie::mac(a, aie::shuffle_up_fill(cur, pv, 16), aie::load_v<V>(w + V));
        a = aie::mac(a, aie::shuffle_up_fill(cur, pv, 8), aie::load_v<V>(w + 2 * V));
        a = aie::mac(a, cur, aie::load_v<V>(w + 3 * V));
        const v64 th = aie::tanh<bf16>(a.template to_vector<float>());
        aie::store_v(dst, aie::mac(a, a.template to_vector<bf16>(), th).template to_vector<bf16>());
        src -= V;
        dst -= V;
    }
}

// one output chunk (8 m8 groups) in place: conv + silu; hist = the raw group before the chunk, then the chunk's
// last raw group (kept in nh as well)
static __attribute__((noinline)) void conv_chunk(bf16 *__restrict y, const bf16 *__restrict wexp, bf16 *__restrict hist,
                                                 bf16 *__restrict nh) {
    constexpr int V = 64;
    using v64 = aie::vector<bf16, 64>;
    using a64 = aie::accum<accfloat, 64>;
#pragma clang loop unroll(full)
    for (int t = 0; t < 8; t++) aie::store_v(nh + t * V, aie::load_v<V>(y + (56 + t) * V));
    conv_desc(y + 63 * V, y + 63 * V, wexp);
#pragma clang loop unroll(disable)
    for (int i = 7; i >= 0; i--) {
        const bf16 *w = wexp + i * 4 * V;
        const v64 cur = aie::load_v<V>(y + i * V), pv = aie::load_v<V>(hist + i * V);
        a64 a = aie::mul(aie::shuffle_up_fill(cur, pv, 24), aie::load_v<V>(w));
        a = aie::mac(a, aie::shuffle_up_fill(cur, pv, 16), aie::load_v<V>(w + V));
        a = aie::mac(a, aie::shuffle_up_fill(cur, pv, 8), aie::load_v<V>(w + 2 * V));
        a = aie::mac(a, cur, aie::load_v<V>(w + 3 * V));
        const v64 th = aie::tanh<bf16>(a.template to_vector<float>());
        aie::store_v(y + i * V, aie::mac(a, a.template to_vector<bf16>(), th).template to_vector<bf16>());
    }
#pragma clang loop unroll(full)
    for (int t = 0; t < 8; t++) aie::store_v(hist + t * V, aie::load_v<V>(nh + t * V));
}

// per-row sums of squares of a chunk's 8 groups over the core's 64 channels -> s[8 g + r]
static __attribute__((noinline)) void conv_sumsq(const bf16 *__restrict y, float *__restrict s) {
    constexpr int V = 64;
#pragma clang loop unroll(disable)
    for (int g = 0; g < 8; g++) {
        const bf16 *__restrict u = y + g * S_Y_ROW_GROUP;
        aie::accum<accfloat, V> ss = aie::zeros<accfloat, V>();
#pragma clang loop unroll(full)
        for (int t = 0; t < 8; t++) ss = aie::mac_square(ss, aie::load_v<V>(u + t * V));
        const aie::vector<float, 64> v = ss.template to_vector<float>();
        const aie::vector<float, 32> v32 = aie::add(aie::filter_even(v, 1), aie::filter_odd(v, 1));
        const aie::vector<float, 16> v16 = aie::add(aie::filter_even(v32, 1), aie::filter_odd(v32, 1));
        aie::store_v(s + 8 * g, aie::add(aie::filter_even(v16, 1), aie::filter_odd(v16, 1)));
    }
}

// scale = 1 / sqrt(own + partner + 1e-6) for the 256 rows
static __attribute__((noinline)) void conv_scale(float *__restrict sc, const float *__restrict own, const float *__restrict par) {
    const aie::vector<float, 16> eps = aie::broadcast<float, 16>(1e-6f);
    AIE_LOOP_RANGE(16, 16)
    for (int i = 0; i < 256; i += 16)
        aie::store_v(sc + i, aie::inv(aie::sqrt(aie::add(aie::add(aie::load_v<16>(own + i), aie::load_v<16>(par + i)), eps))));
}

// a chunk's rows times their scale (as a bf16 hi + lo pair)
static __attribute__((noinline)) void conv_apply_scale(bf16 *__restrict y, const float *__restrict sc) {
    constexpr int V = 64;
#pragma clang loop unroll(disable)
    for (int g = 0; g < 8; g++) {
        bf16 *__restrict u = y + g * S_Y_ROW_GROUP;
        aie::accum<accfloat, 16> a_s;
        a_s.from_vector(aie::concat(aie::load_v<8>(sc + 8 * g), aie::zeros<float, 8>()));
        const aie::vector<bf16, 16> hi = a_s.template to_vector<bf16>();
        const aie::vector<bf16, 16> lo = aie::sub(a_s, hi).template to_vector<bf16>();
        auto [h0, h1] = aie::interleave_zip(hi, hi, 1);
        auto [h2, h3] = aie::interleave_zip(h0, h0, 1);
        const aie::vector<bf16, 32> h32 = aie::concat(h2, h3);
        auto [h4, h5] = aie::interleave_zip(h32, h32, 1);
        const aie::vector<bf16, 64> H = aie::concat(h4, h5);
        auto [l0, l1] = aie::interleave_zip(lo, lo, 1);
        auto [l2, l3] = aie::interleave_zip(l0, l0, 1);
        const aie::vector<bf16, 32> l32 = aie::concat(l2, l3);
        auto [l4, l5] = aie::interleave_zip(l32, l32, 1);
        const aie::vector<bf16, 64> Lo = aie::concat(l4, l5);
#pragma clang loop unroll(full)
        for (int t = 0; t < 8; t++) {
            const aie::vector<bf16, V> o = aie::load_v<V>(u + t * V);
            aie::accum<accfloat, V> r = aie::mul(o, H);
            r = aie::mac(r, o, Lo);
            aie::store_v(u + t * V, r.template to_vector<bf16>());
        }
    }
}

// raw row lr (0..255 of the core) <-> raw [t 8][8]
static inline __attribute__((always_inline)) void row_copy(bf16 *__restrict dst, const bf16 *__restrict src, int lr, bool save) {
    bf16 *y = (bf16 *)(save ? src : dst) + (lr / 8) * S_Y_ROW_GROUP + (lr % 8) * 8;
    bf16 *r = save ? dst : (bf16 *)src;
#pragma clang loop unroll(full)
    for (int t = 0; t < 8; t++) {
        if (save) aie::store_v(r + 8 * t, aie::load_v<8>(y + 64 * t));
        else aie::store_v(y + 64 * t, aie::load_v<8>(r + 8 * t));
    }
}

// the epilogue of act 6, after the last Barrier B. lv: the core's first row past the valid rows (256: all valid);
// its rows lv .. lv + 2 leave raw (the conv state). slot: this core's dequant slot of d0, pslot the partner's.
template <int R>
static __attribute__((noinline)) void conv_epilogue(bf16 *__restrict y_acc, uint8 *qw, uint8 *qwp, uint8 *slot,
                                                    uint8 *pslot, uint8 *hx, int rm, bool l2, int lv) {
    constexpr bool EVEN = R % 2 == 0;
    constexpr bool MID = R == 1 || R == 2;
    constexpr bool LOW = R < 2;
    bf16 *wexp = (bf16 *)(slot + CV_WEXP), *hist = (bf16 *)(slot + CV_HIST), *nh = (bf16 *)(slot + CV_NH);
    bf16 *raw = (bf16 *)(slot + CV_RAW);
    bf16 *hU = (bf16 *)hx, *hL = (bf16 *)(hx + 384);
    _lock_acquire(qw_cons_lock, 1);
    if constexpr (MID) {
        if constexpr (R == 1) _up_lock_acquire(qw_cons_lock, 1);
        else _down_lock_acquire(qw_cons_lock, 1);
    }
    conv_expand(wexp, (const bf16 *)qw);
    if (LOW && rm == 0) hist_from3(hist, (const bf16 *)(qw + CV_PAY_HIST));
    _lock_release(qw_prod_lock, 1);
    if constexpr (MID) {
        if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
        else _down_lock_release(qw_prod_lock, 1);
    }
    if constexpr (LOW) {
        if (rm != 0) hist_from3(hist, hL);
    } else {
        hist_from3(hist, hU);
    }
    for (int j = 0; j < 3; j++)
        if (lv + j >= 0 && lv + j < 256) row_copy(raw + 64 * j, y_acc, lv + j, true);
    for (int c = 0; c < 4; c++) {
        conv_chunk(y_acc + c * S_Y_CHUNK, wexp, hist, nh);
        if (l2) conv_sumsq(y_acc + c * S_Y_CHUNK, (float *)(slot + CV_SUMS) + 64 * c);
        else {
            for (int j = 0; j < 3; j++)
                if (lv + j >= 64 * c && lv + j < 64 * c + 64) row_copy(y_acc, raw + 64 * j, lv + j, false);
            _lock_release(y_cons_lock, 1);
        }
    }
    if (l2) {
        pair_barrier<EVEN>();
        conv_scale((float *)(slot + CV_SCALE), (const float *)(slot + CV_SUMS), (const float *)(pslot + CV_SUMS));
        for (int c = 0; c < 4; c++) {
            conv_apply_scale(y_acc + c * S_Y_CHUNK, (const float *)(slot + CV_SCALE) + 64 * c);
            for (int j = 0; j < 3; j++)
                if (lv + j >= 64 * c && lv + j < 64 * c + 64) row_copy(y_acc, raw + 64 * j, lv + j, false);
            _lock_release(y_cons_lock, 1);
        }
    }
    // the partner has read the sums and the lower core hL
    column_barrier<R>();
    if constexpr (!LOW) hist_to3(hL, nh);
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
    int k_slices = 1, act = 0, cnt = 0;
    const uint8 *src = qw;
    const uint8 *wh[4] = {w, w + HALF_REGION, w + S_BLOCK, w + S_BLOCK + HALF_REGION};
    // act 6: hU / hL of this core's channels (tile 3 for rows 0 / 2, tile 4 for rows 1 / 3)
    uint8 *hx = (R == 0 ? d1 : R == 3 ? d0 : w) + CV_HX;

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
            if (act == 6) {
                cnt = ((volatile int *)K_div_k)[1];
                ((volatile int *)K_div_k)[1] = cnt + 1;
            }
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
        // act 6: the raw rows 253-255 for the upper core of these channels (read after this barrier)
        if constexpr (R < 2)
            if (act == 6 && k == k_slices - 1) hist_to3((bf16 *)hx, y_acc + (S_M8_GROUPS - 1) * S_Y_ROW_GROUP);
        // Barrier B: nobody reads the copies any more
        column_barrier<R>();
        k += 1;
    } while (k < k_slices);

    if (act == 6) {
        const int rounds_m = ((volatile int *)rtp_act)[1], valid = ((volatile int *)rtp_act)[2];
        const int l2_rounds = ((volatile int *)rtp_act)[3];
        const int rm = cnt % rounds_m, rn = cnt / rounds_m;
        const int v = rm == rounds_m - 1 ? valid : 512;
        conv_epilogue<R>(y_acc, qw, qwp, d0 + slot * S_BLOCK, d0 + (1 - slot) * S_BLOCK, hx, rm, rn < l2_rounds,
                         v - 256 * (R / 2));
        aie::set_rounding(kernel_rnd);
        return;
    }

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
