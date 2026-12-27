// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// The 4 cores of a column split n, so every Q8_0 weight block of a k slice is dequantised once per column.
//
// Core row R (tile row 2 + R) computes 256 m x 64 n of the 512 x 128 of its column: rows 256 (R / 2) .., blocks
// {0, 1} of the column (n 0-63) when R is even, blocks {2, 3} (n 64-127) when R is odd. The weights of
// blocks 0 / 1 (W_E) are kept in tiles 2 and 3, those of blocks 2 / 3 (W_O) in tiles 4 and 5, each copy as
// [block 2][kt 32][n8 4] bfp16 tiles (2 x 9216 B); row 2 reads tile 2, row 3 tile 4, row 4 tile 3, row 5 tile 5.
// Per k slice every core dequantises one whole block into both copies of its set:
//   R 0: block 0 -> slot 0 of tiles 2, 3   R 1: block 1 -> slot 1 of tiles 2, 3
//   R 2: block 2 -> slot 0 of tiles 4, 5   R 3: block 3 -> slot 1 of tiles 4, 5
// Block b arrives in tile 2 + b. GLU (act 3 / 5): the host's blocks are [up 0, up 1, gate 0, gate 1], and each
// core must hold up and gate of the same channels, so rows 3 and 4 swap sources (row 3 dequantises block 2 from
// tile 4, row 4 block 1 from tile 3): W_E = [up 0 | gate 0], W_O = [up 1 | gate 1]. Rows 3 and 4 take one qw credit
// of both tiles 3 and 4 every piece, whichever they read.
//
// A block is 32 n x 256 k in the decode kernel's layout, bf16 scale[8 groups of 32 k][32 n] then int8 [256 k][32 n],
// so prefill reads the weights the decode layers read. It arrives in two pieces: scales + k 0-127 (4608 B), then
// k 128-255 (4096 B).
//
// x: the pair's 32 m8 groups of a slice are split by k half (kh=0 in the even tile, kh=1 in the odd tile), sent as
// 16 m-pairs of 2304 B; each core reads its own k half first and partner's second (zero DM bank conflicts).
// y_acc: bf16 [m8 32][n8 8][64]; the output DMA sends it in 4 chunks of 8 m8 groups.
#pragma once
#include "dequant_mm_acc16.h"

constexpr int bar_lock = 7;      // column barrier
constexpr int barx_lock = 8;     // column barrier, second phase of row 3
constexpr int x1_prod_lock = 9;  // x_1 producer lock (x_0 uses x_prod_lock = 0)
constexpr int x1_cons_lock = 10; // x_1 consumer lock (x_0 uses x_cons_lock = 1)

static constexpr int S_M8_GROUPS = 32;                  // 256 m rows per core
static constexpr int S_Y_ROW_GROUP = 8 * 64;            // one m8 group of y_acc: 8 n8 tiles (elements)
static constexpr int S_Y_CHUNK = 8 * S_Y_ROW_GROUP;     // one output DMA chunk: 8 m8 groups (elements)
static constexpr int S_BLOCK = 2 * HALF_REGION;         // one dequantised block in a copy (9216 B)

#define SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, DO_FILL) \
    do {                                                              \
        if (DO_FILL) {                                                \
            ::fifo_ld_fill(px, sx);                                   \
            ::fifo_ld_fill(pw, sw);                                   \
        }                                                             \
        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);                      \
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);                      \
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);                      \
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);                      \
        c00 = ::mac_8x8_8x8T(a0, b0, c00);                            \
        c01 = ::mac_8x8_8x8T(a0, b1, c01);                            \
        c10 = ::mac_8x8_8x8T(a1, b0, c10);                            \
        c11 = ::mac_8x8_8x8T(a1, b1, c11);                            \
    } while (0)

#define SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11) \
    do {                                                      \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 1); \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0); \
    } while (0)

#define SHARE_MAC22_STEP4_NOFILL(px, sx, pw, sw, c00, c01, c10, c11) \
    do {                                                             \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);     \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);     \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);     \
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);     \
    } while (0)

#define SHARE_MUL22_STEP_NOFILL(px, sx, pw, sw, c00, c01, c10, c11) \
    do {                                                            \
        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);                    \
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);                    \
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);                    \
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);                    \
        c00 = ::mul_8x8_8x8T(a0, b0);                               \
        c01 = ::mul_8x8_8x8T(a0, b1);                               \
        c10 = ::mul_8x8_8x8T(a1, b0);                               \
        c11 = ::mul_8x8_8x8T(a1, b1);                               \
    } while (0)

// Full 32 kt (both k halves) of 2 m8 groups against all 4 n-halves (64 n = 2 blocks of 9216 B).
// Each n-half holds [kh_first, kh_second][kt 16][n2 2] = 4608 B in this core's read order (W_E: [kh0, kh1],
// W_O: [kh1, kh0]), so pw streams continuously across all 4 n-halves and both k halves without reset.
// Hardware FIFO invariant for v64bfp16ebs8 (72 B): exactly 1 vld.fill.512 per 8 vld.pop.576 (576 B);
// fifo_ld_reset already emits that 1 vld.fill.512 and sets pos=0.
// Software-pipelined j=0..2 + peeled j=3: in-place acc_st -> acc_ld -> kt=0 mac keeps only 4 dm regs live
// (zero dm spills / zero backedge permutation), while pre-popping kt=1 (4 ex regs) eliminates loop-top cold bubbles.
static __attribute__((noinline)) void
m32_4nh_peel(bf16 *__restrict ya,
             const uint8 *__restrict x_a, const uint8 *__restrict x_b,
             const uint8 *__restrict w) {
    bf16 *__restrict yaj = ya;
    bf16 *__restrict ybj = ya + S_Y_ROW_GROUP;

    aie::accum<accfloat, 64> c00 = acc_ld(yaj),
                             c01 = acc_ld(yaj + 64),
                             c10 = acc_ld(ybj),
                             c11 = acc_ld(ybj + 64);

    v64bfp16ebs8_unaligned *px = (v64bfp16ebs8_unaligned *)x_a;
    v64bfp16ebs8_unaligned *pw = (v64bfp16ebs8_unaligned *)w;
    fifo_state_t sx, sw;
    ::fifo_ld_reset(px, sx);
    ::fifo_ld_reset(pw, sw);

    v64bfp16ebs8 na0, nb0, na1, nb1;
    {
        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);
        c00 = ::mac_8x8_8x8T(a0, b0, c00);
        c01 = ::mac_8x8_8x8T(a0, b1, c01);
        c10 = ::mac_8x8_8x8T(a1, b0, c10);
        c11 = ::mac_8x8_8x8T(a1, b1, c11);
        na0 = ::fifo_ld_pop(px, sx); nb0 = ::fifo_ld_pop(pw, sw);
        na1 = ::fifo_ld_pop(px, sx); nb1 = ::fifo_ld_pop(pw, sw);
    }

    AIE_LOOP_RANGE(3, 3)
    for (int j = 0; j < 3; j++) {
        c00 = ::mac_8x8_8x8T(na0, nb0, c00);
        c01 = ::mac_8x8_8x8T(na0, nb1, c01);
        c10 = ::mac_8x8_8x8T(na1, nb0, c10);
        c11 = ::mac_8x8_8x8T(na1, nb1, c11);
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
        AIE_LOOP_RANGE(3, 3)
        for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

        px = (v64bfp16ebs8_unaligned *)x_b;
        ::fifo_ld_reset(px, sx);
        ::fifo_ld_fill(pw, sw);
        SHARE_MAC22_STEP4_NOFILL(px, sx, pw, sw, c00, c01, c10, c11);
        AIE_LOOP_RANGE(3, 3)
        for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

        bf16 *__restrict nyaj = yaj + 128;
        bf16 *__restrict nybj = ybj + 128;
        px = (v64bfp16ebs8_unaligned *)x_a;
        ::fifo_ld_reset(px, sx);
        ::fifo_ld_fill(pw, sw);

        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);

        acc_st(yaj, c00);      c00 = acc_ld(nyaj);
        acc_st(yaj + 64, c01); c01 = acc_ld(nyaj + 64);
        acc_st(ybj, c10);      c10 = acc_ld(nybj);
        acc_st(ybj + 64, c11); c11 = acc_ld(nybj + 64);

        c00 = ::mac_8x8_8x8T(a0, b0, c00);
        c01 = ::mac_8x8_8x8T(a0, b1, c01);
        c10 = ::mac_8x8_8x8T(a1, b0, c10);
        c11 = ::mac_8x8_8x8T(a1, b1, c11);

        na0 = ::fifo_ld_pop(px, sx); nb0 = ::fifo_ld_pop(pw, sw);
        na1 = ::fifo_ld_pop(px, sx); nb1 = ::fifo_ld_pop(pw, sw);

        yaj = nyaj;
        ybj = nybj;
    }

    c00 = ::mac_8x8_8x8T(na0, nb0, c00);
    c01 = ::mac_8x8_8x8T(na0, nb1, c01);
    c10 = ::mac_8x8_8x8T(na1, nb0, c10);
    c11 = ::mac_8x8_8x8T(na1, nb1, c11);
    SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
    SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
    AIE_LOOP_RANGE(3, 3)
    for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

    px = (v64bfp16ebs8_unaligned *)x_b;
    ::fifo_ld_reset(px, sx);
    ::fifo_ld_fill(pw, sw);
    SHARE_MAC22_STEP4_NOFILL(px, sx, pw, sw, c00, c01, c10, c11);
    AIE_LOOP_RANGE(3, 3)
    for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

    acc_st(yaj, c00);
    acc_st(yaj + 64, c01);
    acc_st(ybj, c10);
    acc_st(ybj + 64, c11);
}

// First k-slice variant: starts each n-half with mul_8x8_8x8T instead of loading y_acc (eliminates zero_group_s).
static __attribute__((noinline)) void
m32_4nh_first(bf16 *__restrict ya,
              const uint8 *__restrict x_a, const uint8 *__restrict x_b,
              const uint8 *__restrict w) {
    bf16 *__restrict yaj = ya;
    bf16 *__restrict ybj = ya + S_Y_ROW_GROUP;

    AIE_LOOP_RANGE(4, 4)
    for (int j = 0; j < 4; j++) {
        v64bfp16ebs8_unaligned *px = (v64bfp16ebs8_unaligned *)x_a;
        v64bfp16ebs8_unaligned *pw = (v64bfp16ebs8_unaligned *)(w + j * 4608);
        fifo_state_t sx, sw;
        ::fifo_ld_reset(px, sx);
        ::fifo_ld_reset(pw, sw);
        aie::accum<accfloat, 64> c00, c01, c10, c11;
        SHARE_MUL22_STEP_NOFILL(px, sx, pw, sw, c00, c01, c10, c11);
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
        SHARE_MAC22_STEP(px, sx, pw, sw, c00, c01, c10, c11, 0);
        AIE_LOOP_RANGE(3, 3)
        for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

        px = (v64bfp16ebs8_unaligned *)x_b;
        ::fifo_ld_reset(px, sx);
        ::fifo_ld_fill(pw, sw);
        SHARE_MAC22_STEP4_NOFILL(px, sx, pw, sw, c00, c01, c10, c11);
        AIE_LOOP_RANGE(3, 3)
        for (int k = 0; k < 3; k++) { SHARE_MAC22_STEP4(px, sx, pw, sw, c00, c01, c10, c11); }

        acc_st(yaj, c00);
        acc_st(yaj + 64, c01);
        acc_st(ybj, c10);
        acc_st(ybj + 64, c11);
        yaj += 128;
        ybj += 128;
    }
}

static inline __attribute__((always_inline)) aie::vector<bf16, 64> q8_splat8(aie::vector<bf16, 8> v) {
    auto [a, b] = aie::interleave_zip(v, v, 1);
    auto [c, d] = aie::interleave_zip(aie::concat(a, b), aie::concat(a, b), 2);
    auto [e, f] = aie::interleave_zip(aie::concat(c, d), aie::concat(c, d), 4);
    return aie::concat(e, f);
}

// One piece of a block -> its 4 k groups as [nh 2][kh 2][kt 16][n8 2] bfp16 tiles, one k half of each n half in
// out0 (local tile) and out1 (neighbour tile). W_O stores the k halves swapped, matching the odd cores' x order.
// scales: 512 B kept from piece 0 for piece 1; tiles: 1 KB scratch.
template <bool W_O, int PIECE>
static __attribute__((noinline)) void dq_q8(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict qa,
                                            bf16 *__restrict scales, int8 *__restrict tiles) {
    constexpr int KH_XOR = W_O ? 4 : 0;
    constexpr int KH_OUT = PIECE ^ (W_O ? 1 : 0);
    const int8 *pa = (const int8 *)(qa + (PIECE == 0 ? 512 : 0));
    if constexpr (PIECE == 0) {
        for (int i = 0; i < 8; i++) aie::store_v(scales + 32 * i, aie::load_v<32>((const bf16 *)qa + 32 * i));
    }
    for (int gp = 0; gp < 4; gp++) {
        const int g = 4 * PIECE + gp;
        // [k 8][n 32] -> [n8 4][n 8][k 8]: three perfect shuffles rotate the 8-bit byte index left by 3
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, 4)
        for (int j = 0; j < 4; j++) {
            const int8 *s = pa + 1024 * gp + 256 * j;
            aie::vector<int8, 64> v0 = aie::load_v<64>(s), v1 = aie::load_v<64>(s + 64);
            aie::vector<int8, 64> v2 = aie::load_v<64>(s + 128), v3 = aie::load_v<64>(s + 192);
            auto [a0, a1] = aie::interleave_zip(v0, v2, 1);
            auto [a2, a3] = aie::interleave_zip(v1, v3, 1);
            auto [b0, b1] = aie::interleave_zip(a0, a2, 1);
            auto [b2, b3] = aie::interleave_zip(a1, a3, 1);
            auto [c0, c1] = aie::interleave_zip(b0, b2, 1);
            auto [c2, c3] = aie::interleave_zip(b1, b3, 1);
            int8 *t = tiles + 256 * j;
            aie::store_v(t, c0);
            aie::store_v(t + 64, c1);
            aie::store_v(t + 128, c2);
            aie::store_v(t + 192, c3);
        }
        const int og = g ^ KH_XOR;
        for (int h = 0; h < 2; h++) {
            const aie::vector<bf16, 64> s0 = q8_splat8(aie::load_v<8>(scales + 32 * g + 16 * h));
            const aie::vector<bf16, 64> s1 = q8_splat8(aie::load_v<8>(scales + 32 * g + 16 * h + 8));
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)(out0 + 4608 * h + 576 * og));
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(4, 4)
            for (int j = 0; j < 4; j++) {
                const int8 *t = tiles + 256 * j + 128 * h;
                aie::accum<accfloat, 64> al, ah;
                al.from_vector(aie::to_float(aie::load_v<64>(t), 0));
                ah.from_vector(aie::to_float(aie::load_v<64>(t + 64), 0));
                wo << ::to_v64bfp16ebs8(aie::mul(al.template to_vector<bf16>(), s0));
                wo << ::to_v64bfp16ebs8(aie::mul(ah.template to_vector<bf16>(), s1));
            }
        }
    }
    for (int h = 0; h < 2; h++) {
        const uint8 *__restrict from = out0 + 4608 * h + 2304 * KH_OUT;
        uint8 *__restrict to = out1 + 4608 * h + 2304 * KH_OUT;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(36, 36)
        for (int i = 0; i < 36; i++) {
            aie::store_v(to, aie::load_v<64>(from));
            from += 64;
            to += 64;
        }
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
// puts 16 B unit (n8 tile n, row t) of group G at row 8 G + t, byte 16 n of the core's 128 B in that row, and the
// host reads the first 72 rows (9216 B = 32 groups x 288 B) per core into compact 72 KB regions (draining the
// remaining 184 unused rows to a 92 KB scratch tail). Linear unit q = 18 g + m (0 .. 575) maps to
// (G = q / 64, t = (q / 8) % 8, n = q % 8); since max G for g >= 1 is (18 g + 17) / 64 < g, packing all 32 groups
// in place is overwrite-safe. s = 288 B scratch (16 B aligned).
static __attribute__((noinline)) void glu_bfp_compact_s(bf16 *__restrict y0, bf16 *__restrict y1, uint8 *__restrict s) {
    constexpr int V = 64;
    uint8 *const yb = (uint8 *)y0;
    int q = 0;
#pragma clang loop unroll(disable)
    for (int g = 0; g < S_M8_GROUPS; g++) {
        bf16 *u = (g < 16 ? y0 : y1) + (g & 15) * S_Y_ROW_GROUP;
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
            for (int t = 0; t < 4; t += 2) {
                aie::vector<bf16, V> g0 = aie::load_v<V>(u + (t + 4) * V), u0 = aie::load_v<V>(u + t * V);
                aie::vector<bf16, V> g1 = aie::load_v<V>(u + (t + 5) * V), u1 = aie::load_v<V>(u + (t + 1) * V);
                so << ::to_v64bfp16ebs8(aie::mul(u0, getSiluBf16_nonLUT<V>(g0)));
                so << ::to_v64bfp16ebs8(aie::mul(u1, getSiluBf16_nonLUT<V>(g1)));
            }
        }
        // q = 18*g has q&7 in {0,2,4,6}; the 18 units span 3 contiguous rows (row, row+1, row+2) with stride +128 B.
        const int row = q >> 3;
        const int n0 = q & 7;
        const int c0 = 8 - n0;
        const int c2 = n0 + 2;
        const uint8 *__restrict ps = s;
        uint8 *__restrict d0 = yb + 1024 * (row >> 3) + 16 * (row & 7) + 128 * n0;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(2, 8)
        for (int m = 0; m < c0; m++) {
            aie::store_v(d0, aie::load_v<16>(ps));
            ps += 16;
            d0 += 128;
        }
        const int r1 = row + 1;
        uint8 *__restrict d1 = yb + 1024 * (r1 >> 3) + 16 * (r1 & 7);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(8, 8)
        for (int m = 0; m < 8; m++) {
            aie::store_v(d1, aie::load_v<16>(ps));
            ps += 16;
            d1 += 128;
        }
        const int r2 = row + 2;
        uint8 *__restrict d2 = yb + 1024 * (r2 >> 3) + 16 * (r2 & 7);
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(2, 8)
        for (int m = 0; m < c2; m++) {
            aie::store_v(d2, aie::load_v<16>(ps));
            ps += 16;
            d2 += 128;
        }
        q += 18;
    }
}

static inline __attribute__((always_inline)) void act_inplace_s(bf16 *__restrict y, int act) {
    constexpr int V = 64;
    if (act == 3) {
        glu_inplace_s(y);
    } else if (act == 1) {
        silu_inplace(y);   // S_Y_CHUNK == Y_CHUNK
    } else if (act == 2) {
        for (int i = 0; i < S_Y_CHUNK; i += V) aie::store_v(y + i, getGeluBf16_nonLUT<V>(aie::load_v<V>(y + i)));
    } else if (act == 4) {
        gelu_s_inplace(y);
    }
}

// one qw credit of this tile; rows 3 / 4 also one of each other's tile
template <int R>
static inline __attribute__((always_inline)) void qw_acquire() {
    _lock_acquire(qw_cons_lock, 1);
    if constexpr (R == 1) _up_lock_acquire(qw_cons_lock, 1);
    else if constexpr (R == 2) _down_lock_acquire(qw_cons_lock, 1);
}
template <int R>
static inline __attribute__((always_inline)) void qw_release() {
    _lock_release(qw_prod_lock, 1);
    if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
    else if constexpr (R == 2) _down_lock_release(qw_prod_lock, 1);
}

// x0 / x1: this tile's x chunks, xp0 / xp1 the partner tile's; qw: this tile's block piece, qwp: the other tile's of
// rows 3 / 4 (unused by rows 2 / 5); w: the copy this core reads; d0 / d1: the two copies it dequantises into
template <int R>
static inline __attribute__((always_inline)) void
dequant_mm_share(bf16 *y_acc0, bf16 *y_acc1, uint8 *x0, uint8 *x1, uint8 *xp0, uint8 *xp1, uint8 *qw, uint8 *qwp,
                 uint8 *w, uint8 *d0, uint8 *d1, int *K_div_k, int *rtp_act, bf16 *tab_a, bf16 *tab_b) {
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    constexpr bool EVEN = R % 2 == 0;
    constexpr bool MID = R == 1 || R == 2;
    constexpr int slot = R % 2;                   // the block's place in the copies
    int k_slices = 1, act = 0;
    const uint8 *src = qw;
    int k = 0;
    do {
        qw_acquire<R>();
        // the RTPs once the first weights of the dispatch have arrived (the host writes them while this core may
        // already wait in its next call)
        if (k == 0) {
            k_slices = ((volatile int *)K_div_k)[0];
            act = ((volatile int *)rtp_act)[0];
            if constexpr (MID) src = (act == 3 || act == 5) ? qwp : qw;
        }
        dq_q8<(R >= 2), 0>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, tab_a, (int8 *)tab_b);
        qw_release<R>();
        qw_acquire<R>();
        dq_q8<(R >= 2), 1>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, tab_a, (int8 *)tab_b);
        qw_release<R>();
        // Barrier A: every block of the slice is in both copies
        column_barrier<R>();

        // pair p computes m8 groups (2p, 2p+1) across both k halves (32 kt).
        // Own x holds kh=0 (EVEN) or kh=1 (ODD); partner x holds the other k half -> zero x/w bank conflicts.
        // Separate lock pairs for x0 (0/1) and x1 (9/10): each core acquires only its own x_cons, syncs via
        // pair_barrier, then releases the previous chunk's x_prod (both cores finished reading it before the barrier).
        bf16 *y_a = y_acc0;
#pragma clang loop unroll(disable)
        for (int p2 = 0; p2 < S_M8_GROUPS / 4; p2++) {
            if (p2 == 4) y_a = y_acc1;
            if (k == 0 && (p2 & 1) == 0) _lock_acquire(y_prod_lock, 1);
            _lock_acquire(x_cons_lock, 1);
            pair_barrier<EVEN>();
            if (p2 > 0) _lock_release(x1_prod_lock, 1);
            if (k == 0) m32_4nh_first(y_a, x0, xp0, w);
            else m32_4nh_peel(y_a, x0, xp0, w);

            _lock_acquire(x1_cons_lock, 1);
            pair_barrier<EVEN>();
            _lock_release(x_prod_lock, 1);
            if (k == 0) m32_4nh_first(y_a + 2 * S_Y_ROW_GROUP, x1, xp1, w);
            else m32_4nh_peel(y_a + 2 * S_Y_ROW_GROUP, x1, xp1, w);
            y_a += 4 * S_Y_ROW_GROUP;
        }
        // Barrier B: nobody reads the copies or chunk 15 (x1) any more
        column_barrier<R>();
        _lock_release(x1_prod_lock, 1);
        k += 1;
    } while (k < k_slices);

    if (act == 5) {
        glu_bfp_compact_s(y_acc0, y_acc1, (uint8 *)tab_a);
        _lock_release(y_cons_lock, S_M8_GROUPS / 8);
    } else {
        for (int c = 0; c < S_M8_GROUPS / 8; c++) {
            act_inplace_s((c < 2 ? y_acc0 : y_acc1) + (c & 1) * S_Y_CHUNK, act);
            _lock_release(y_cons_lock, 1);
        }
    }
    aie::set_rounding(kernel_rnd);
}
