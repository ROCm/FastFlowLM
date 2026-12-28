// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// SHARE build: the 4 cores of a column split n instead of k, so every Q4_K block of a k slice is dequantised once
// per column (the TEXT build dequantises each block in both row pairs).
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
// of both tiles 3 and 4 every slice, whichever they read.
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

#if ACC16_Q4_0
// First k-slice variant (peeled, zero stack spills): streams pw continuously across all 4 n-halves
// and starts each n-half with mul_8x8_8x8T instead of loading y_acc.
static __attribute__((noinline)) void
m32_4nh_first(bf16 *__restrict ya,
              const uint8 *__restrict x_a, const uint8 *__restrict x_b,
              const uint8 *__restrict w) {
    bf16 *__restrict yaj = ya;
    bf16 *__restrict ybj = ya + S_Y_ROW_GROUP;

    v64bfp16ebs8_unaligned *px = (v64bfp16ebs8_unaligned *)x_a;
    v64bfp16ebs8_unaligned *pw = (v64bfp16ebs8_unaligned *)w;
    fifo_state_t sx, sw;
    ::fifo_ld_reset(px, sx);
    ::fifo_ld_reset(pw, sw);

    aie::accum<accfloat, 64> c00, c01, c10, c11;
    v64bfp16ebs8 na0, nb0, na1, nb1;
    {
        SHARE_MUL22_STEP_NOFILL(px, sx, pw, sw, c00, c01, c10, c11);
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

        px = (v64bfp16ebs8_unaligned *)x_a;
        ::fifo_ld_reset(px, sx);
        ::fifo_ld_fill(pw, sw);

        v64bfp16ebs8 a0 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b0 = ::fifo_ld_pop(pw, sw);
        v64bfp16ebs8 a1 = ::fifo_ld_pop(px, sx);
        v64bfp16ebs8 b1 = ::fifo_ld_pop(pw, sw);

        acc_st(yaj, c00);
        acc_st(yaj + 64, c01);
        acc_st(ybj, c10);
        acc_st(ybj + 64, c11);

        c00 = ::mul_8x8_8x8T(a0, b0);
        c01 = ::mul_8x8_8x8T(a0, b1);
        c10 = ::mul_8x8_8x8T(a1, b0);
        c11 = ::mul_8x8_8x8T(a1, b1);

        na0 = ::fifo_ld_pop(px, sx); nb0 = ::fifo_ld_pop(pw, sw);
        na1 = ::fifo_ld_pop(px, sx); nb1 = ::fifo_ld_pop(pw, sw);

        yaj += 128;
        ybj += 128;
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
#else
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
#endif

static inline __attribute__((always_inline)) void
precompute_sm_fast(bf16 *__restrict sm_s, bf16 *__restrict sm_m,
                   const uint8 *__restrict sc, const uint8 *__restrict mn,
                   const bf16 *__restrict pS,
                   const v64bfp16ebs8 &unit, const v64bfp16ebs8 &eye8) {
    const aie::vector<bf16, 32> S32 = aie::load_v<32>(pS), M32 = aie::load_v<32>(pS + 32);
    const aie::vector<bf16, 64> S64 = aie::concat(S32, S32);
    const aie::vector<bf16, 64> M64 = aie::concat(M32, M32);
    const aie::vector<uint8, 64> add80 = aie::broadcast<uint8, 64>(0x80);
    const aie::accum<accfloat, 64> c128 = aie::accum<accfloat, 64>(aie::broadcast<bf16, 64>((bf16)128.0f));
    const uint8 *__restrict ps = sc;
    const uint8 *__restrict pm = mn;
    bf16 *__restrict pds = sm_s;
    bf16 *__restrict pdm = sm_m;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(4, 4)
    for (int g = 0; g < 4; g++) {
        aie::vector<uint8, 64> rs = aie::add(aie::load_v<64>(ps), add80);
        ps += 64;
        aie::accum<accfloat, 64> as = ::mac_8x8_8x8T(::insert(unit, (v64int8)rs), eye8, c128);
        aie::vector<bf16, 64> bfs = as.to_vector<bf16>();
        aie::store_v(pds, aie::mul(bfs, S64).to_vector<bf16>());
        pds += 64;

        aie::vector<uint8, 64> rm = aie::add(aie::load_v<64>(pm), add80);
        pm += 64;
        aie::accum<accfloat, 64> am = ::mac_8x8_8x8T(::insert(unit, (v64int8)rm), eye8, c128);
        aie::vector<bf16, 64> bfm = am.to_vector<bf16>();
        aie::store_v(pdm, aie::mul(bfm, M64).to_vector<bf16>());
        pdm += 64;
    }
}

static inline __attribute__((always_inline)) v64bfp16ebs8
make_diag_s_q(const aie::vector<bf16, 32> &s32, int q, const aie::vector<bf16, 64> &diag64) {
    aie::vector<bf16, 32> sq = (v32bfloat16)::broadcast_elem_128((v16int32)(v32bfloat16)s32, q);
    return ::to_v64bfp16ebs8(aie::mul(aie::concat(sq, sq), diag64));
}

static inline __attribute__((always_inline)) v64accfloat
expand_m_8x_q(const aie::vector<bf16, 32> &m32, int q) {
    v32bfloat16 mq = (v32bfloat16)::broadcast_elem_128((v16int32)(v32bfloat16)m32, q);
    aie::vector<bf16, 32> lo = ::shuffle(mq, mq, T16_8x8_lo);
    aie::vector<bf16, 32> hi = ::shuffle(mq, mq, T16_8x8_hi);
    return aie::accum<accfloat, 64>(aie::concat(lo, hi));
}

// One Q4_K block (8 groups of 32 k) -> [nh 2][kh 2][kt 16][n2 2] bfp16 tiles in out0 (9216 B, local tile)
// and out1 (neighbour tile, copied at 64 B/cycle).
// SWAP_KH=false (R<2 -> W_E): [kh0, kh1]; SWAP_KH=true (R>=2 -> W_O): [kh1, kh0], matching EVEN/ODD x order.
// Uses mac_8x8_8x8T(diag(s), u, m) to fuse 8x8 transpose and affine dequant without aie::transpose.
// tA (1024 B, bank 0) holds precomputed sm_s (512 B) + sm_m (512 B); tB unused.
template <bool SWAP_KH>
static __attribute__((noinline)) void
dq_block_way1(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk,
              bf16 *__restrict tA, bf16 *__restrict tB) {
    (void)tB;
    const uint8 *sc = blk;
    const uint8 *mn = blk + 256;
    const uint4 *qs = (const uint4 *)(blk + 512);
    const bf16 *pS = (const bf16 *)(blk + 512 + 4096);
    constexpr int QS_G = 4 * 128;
    constexpr int KH_XOR = SWAP_KH ? 4 : 0;

    v64bfp16ebs8 unit = {};
    unit = ::insert(unit, 0, (int)0x85858585u);
    unit = ::insert(unit, 1, (int)0x85858585u);
    const aie::vector<bf16, 32> zero32 = aie::zeros<bf16, 32>();
    const aie::vector<bf16, 32> ones32 = aie::broadcast<bf16, 32>((bf16)1.0f);
    const aie::mask<32> mask_lo = aie::mask<32>::from_uint32(0x08040201U);
    const aie::mask<32> mask_hi = aie::mask<32>::from_uint32(0x80402010U);
    const aie::vector<bf16, 32> diag_lo = aie::select(zero32, ones32, mask_lo);
    const aie::vector<bf16, 32> diag_hi = aie::select(zero32, ones32, mask_hi);
    const aie::vector<bf16, 64> diag64 = aie::concat(diag_lo, diag_hi);
    const v64bfp16ebs8 eye8 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(diag64));

    bf16 *__restrict sm_s = tA;
    bf16 *__restrict sm_m = tA + 256;
    precompute_sm_fast(sm_s, sm_m, sc, mn, pS, unit, eye8);

    v64bfp16ebs8_unaligned *p0 = (v64bfp16ebs8_unaligned *)out0;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sm_s + g * 32);
        const aie::vector<bf16, 32> m32 = aie::load_v<32>(sm_m + g * 32);
        const uint4 *qsg = qs + g * QS_G;

        const v64bfp16ebs8 A0 = make_diag_s_q(s32, 0, diag64);
        const v64bfp16ebs8 A1 = make_diag_s_q(s32, 1, diag64);
        const v64accfloat base0 = expand_m_8x_q(m32, 0);
        const v64accfloat base1 = expand_m_8x_q(m32, 1);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            v16int32 lo = *(const v16int32 *)(qsg + kt * 128);
            v16int32 hi = *(const v16int32 *)(qsg + kt * 128 + 64);
            v64int8 f = (v64int8)::shuffle(lo, hi, T32_8x4_lo);
            v128int8 h = ::unpack((v128int4)f, __SIGN_UNSIGNED);
            v64accfloat r0 = ::mac_8x8_8x8T(A0, ::insert(unit, ::extract_v64int8(h, 0)), base0);
            v64accfloat r1 = ::mac_8x8_8x8T(A1, ::insert(unit, ::extract_v64int8(h, 1)), base1);
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r0), st);
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r1), st);
        }
        ::fifo_st_flush(p0, st);
    }

    v64bfp16ebs8_unaligned *p1 = (v64bfp16ebs8_unaligned *)(out0 + 4608);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sm_s + g * 32);
        const aie::vector<bf16, 32> m32 = aie::load_v<32>(sm_m + g * 32);
        const uint4 *qsg = qs + g * QS_G;

        const v64bfp16ebs8 A2 = make_diag_s_q(s32, 2, diag64);
        const v64bfp16ebs8 A3 = make_diag_s_q(s32, 3, diag64);
        const v64accfloat base2 = expand_m_8x_q(m32, 2);
        const v64accfloat base3 = expand_m_8x_q(m32, 3);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            v16int32 lo = *(const v16int32 *)(qsg + kt * 128);
            v16int32 hi = *(const v16int32 *)(qsg + kt * 128 + 64);
            v64int8 f = (v64int8)::shuffle(lo, hi, T32_8x4_hi);
            v128int8 h = ::unpack((v128int4)f, __SIGN_UNSIGNED);
            v64accfloat r2 = ::mac_8x8_8x8T(A2, ::insert(unit, ::extract_v64int8(h, 0)), base2);
            v64accfloat r3 = ::mac_8x8_8x8T(A3, ::insert(unit, ::extract_v64int8(h, 1)), base3);
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r2), st);
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r3), st);
        }
        ::fifo_st_flush(p1, st);
    }

    const uint8 *__restrict src = out0;
    uint8 *__restrict dst = out1;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(144, 144)
    for (int i = 0; i < 144; i++) {
        aie::store_v(dst, aie::load_v<64>(src));
        src += 64;
        dst += 64;
    }
}

#if ACC16_Q4_1
// One Q4_1 block (5120 B: bf16 scale[8][32], bf16 min[8][32], uint4 q[2][256][8]) ->
// [nh 2][kh 2][kt 16][n2 2] bfp16 tiles in out0 (9216 B, local tile) and out1 (neighbour tile).
// `unit` and `diag64` are hoisted once per dispatch in dequant_mm_share to avoid per-K-slice setup.
template <bool SWAP_KH>
static __attribute__((noinline)) void
dq_block_q4_1(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk,
              const v64bfp16ebs8 &unit, const aie::vector<bf16, 64> &diag64) {
    const bf16 *sc = (const bf16 *)blk;
    const bf16 *mn = (const bf16 *)(blk + 512);
    const uint8 *q0 = blk + 1024;
    const uint8 *q1 = blk + 3072;
    constexpr int KH_XOR = SWAP_KH ? 4 : 0;

    v64bfp16ebs8_unaligned *p0 = (v64bfp16ebs8_unaligned *)out0;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sc + g * 32);
        const aie::vector<bf16, 32> m32 = aie::load_v<32>(mn + g * 32);
        const uint8 *qsg = q0 + g * 256;
        const v64bfp16ebs8 A0 = make_diag_s_q(s32, 0, diag64);
        const v64bfp16ebs8 A1 = make_diag_s_q(s32, 1, diag64);
        const v64accfloat base0 = expand_m_8x_q(m32, 0);
        const v64accfloat base1 = expand_m_8x_q(m32, 1);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            aie::vector<int32, 16> raw = aie::load_v<16>((const int32 *)(qsg + kt * 64));
            aie::vector<int32, 16> tr = aie::transpose(raw, 8, 2);
            v128int8 h = ::unpack((v128int4)(v64int8)tr, __SIGN_UNSIGNED);
            v64accfloat r0 = ::mac_8x8_8x8T(A0, ::insert(unit, ::extract_v64int8(h, 0)), base0);
            v64accfloat r1 = ::mac_8x8_8x8T(A1, ::insert(unit, ::extract_v64int8(h, 1)), base1);
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r0), st);
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r1), st);
        }
        ::fifo_st_flush(p0, st);
    }

    v64bfp16ebs8_unaligned *p1 = (v64bfp16ebs8_unaligned *)(out0 + 4608);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sc + g * 32);
        const aie::vector<bf16, 32> m32 = aie::load_v<32>(mn + g * 32);
        const uint8 *qsg = q1 + g * 256;
        const v64bfp16ebs8 A2 = make_diag_s_q(s32, 2, diag64);
        const v64bfp16ebs8 A3 = make_diag_s_q(s32, 3, diag64);
        const v64accfloat base2 = expand_m_8x_q(m32, 2);
        const v64accfloat base3 = expand_m_8x_q(m32, 3);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            aie::vector<int32, 16> raw = aie::load_v<16>((const int32 *)(qsg + kt * 64));
            aie::vector<int32, 16> tr = aie::transpose(raw, 8, 2);
            v128int8 h = ::unpack((v128int4)(v64int8)tr, __SIGN_UNSIGNED);
            v64accfloat r2 = ::mac_8x8_8x8T(A2, ::insert(unit, ::extract_v64int8(h, 0)), base2);
            v64accfloat r3 = ::mac_8x8_8x8T(A3, ::insert(unit, ::extract_v64int8(h, 1)), base3);
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r2), st);
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r3), st);
        }
        ::fifo_st_flush(p1, st);
    }

    const uint8 *__restrict src = out0;
    uint8 *__restrict dst = out1;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(144, 144)
    for (int i = 0; i < 144; i++) {
        aie::store_v(dst, aie::load_v<64>(src));
        src += 64;
        dst += 64;
    }
}
#elif ACC16_Q4_0
// One Q4_0 block (5120 B: bf16 scale[8][32], bf16 min[8][32] == 0, signed int4 q[2][256][8]) ->
// [nh 2][kh 2][kt 16][n2 2] bfp16 tiles in out0 (9216 B, local tile) and out1 (neighbour tile).
// `unit` and `diag64` are hoisted once per dispatch in dequant_mm_share to avoid per-K-slice setup.
template <bool SWAP_KH>
static __attribute__((noinline)) void
dq_block_q4_0(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk,
              const v64bfp16ebs8 &unit, const aie::vector<bf16, 64> &diag64) {
    const bf16 *sc = (const bf16 *)blk;
    const uint8 *q0 = blk + 1024;
    const uint8 *q1 = blk + 3072;
    constexpr int KH_XOR = SWAP_KH ? 4 : 0;

    v64bfp16ebs8_unaligned *p0 = (v64bfp16ebs8_unaligned *)out0;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sc + g * 32);
        const uint8 *qsg = q0 + g * 256;
        const v64bfp16ebs8 A0 = make_diag_s_q(s32, 0, diag64);
        const v64bfp16ebs8 A1 = make_diag_s_q(s32, 1, diag64);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            aie::vector<int32, 16> raw = aie::load_v<16>((const int32 *)(qsg + kt * 64));
            aie::vector<int32, 16> tr = aie::transpose(raw, 8, 2);
            v128int8 h = ::unpack((v128int4)(v64int8)tr, __SIGN_SIGNED);
            v64accfloat r0 = ::mul_8x8_8x8T(A0, ::insert(unit, ::extract_v64int8(h, 0)));
            v64accfloat r1 = ::mul_8x8_8x8T(A1, ::insert(unit, ::extract_v64int8(h, 1)));
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r0), st);
            ::fifo_st_push(p0, ::to_v64bfp16ebs8(r1), st);
        }
        ::fifo_st_flush(p0, st);
    }

    v64bfp16ebs8_unaligned *p1 = (v64bfp16ebs8_unaligned *)(out0 + 4608);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 32> s32 = aie::load_v<32>(sc + g * 32);
        const uint8 *qsg = q1 + g * 256;
        const v64bfp16ebs8 A2 = make_diag_s_q(s32, 2, diag64);
        const v64bfp16ebs8 A3 = make_diag_s_q(s32, 3, diag64);

        fifo_state_t st; st.pos = 0;
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            aie::vector<int32, 16> raw = aie::load_v<16>((const int32 *)(qsg + kt * 64));
            aie::vector<int32, 16> tr = aie::transpose(raw, 8, 2);
            v128int8 h = ::unpack((v128int4)(v64int8)tr, __SIGN_SIGNED);
            v64accfloat r2 = ::mul_8x8_8x8T(A2, ::insert(unit, ::extract_v64int8(h, 0)));
            v64accfloat r3 = ::mul_8x8_8x8T(A3, ::insert(unit, ::extract_v64int8(h, 1)));
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r2), st);
            ::fifo_st_push(p1, ::to_v64bfp16ebs8(r3), st);
        }
        ::fifo_st_flush(p1, st);
    }

    const uint8 *__restrict src = out0;
    uint8 *__restrict dst = out1;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(144, 144)
    for (int i = 0; i < 144; i++) {
        aie::store_v(dst, aie::load_v<64>(src));
        src += 64;
        dst += 64;
    }
}
#endif

#if ACC16_Q8_0
static inline __attribute__((always_inline)) aie::vector<bf16, 64> q8_splat8(aie::vector<bf16, 8> v) {
    auto [a, b] = aie::interleave_zip(v, v, 1);
    auto [c, d] = aie::interleave_zip(aie::concat(a, b), aie::concat(a, b), 2);
    auto [e, f] = aie::interleave_zip(aie::concat(c, d), aie::concat(c, d), 4);
    return aie::concat(e, f);
}

// One Qwen4 decode Q8_0 unit (4736 B: bf16 d[8][16] at 0, int8 q[2][32][8][8] at 256) -> 4608 B n-half
// [kh_first, kh_second][kt 16][n2 2] in Layout E read order, copied to both W_E/W_O slots.
template <bool W_O>
static __attribute__((noinline)) void dq_unit_q8_0(uint8 *__restrict out0, uint8 *__restrict out1,
                                                   const uint8 *__restrict qa) {
    constexpr int KH_XOR = W_O ? 4 : 0;
    const bf16 *da = (const bf16 *)qa;
    const int8 *pa = (const int8 *)(qa + 256);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)out0);
    for (int og = 0; og < 8; og++) {
        const int g = og ^ KH_XOR;
        const aie::vector<bf16, 64> sal = q8_splat8(aie::load_v<8>(da + 16 * g));
        const aie::vector<bf16, 64> sah = q8_splat8(aie::load_v<8>(da + 16 * g + 8));
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, 4)
        for (int kt = 4 * g; kt < 4 * g + 4; kt++) {
            aie::accum<accfloat, 64> al, ah;
            al.from_vector(aie::to_float(aie::load_v<64>(pa + 64 * kt), 0));
            ah.from_vector(aie::to_float(aie::load_v<64>(pa + 2048 + 64 * kt), 0));
            wo << ::to_v64bfp16ebs8(aie::mul(al.template to_vector<bf16>(), sal));
            wo << ::to_v64bfp16ebs8(aie::mul(ah.template to_vector<bf16>(), sah));
        }
    }
    const uint8 *__restrict src = out0;
    uint8 *__restrict dst = out1;
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(72, 72)
    for (int i = 0; i < 72; i++) {
        aie::store_v(dst, aie::load_v<64>(src));
        src += 64;
        dst += 64;
    }
}
#endif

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
#if ACC16_Q4_1
            aie::vector<bf16, V> r0 = aie::mul(u0, getGeluBf16_nonLUT<V>(g0)).template to_vector<bf16>();
            aie::vector<bf16, V> r1 = aie::mul(u1, getGeluBf16_nonLUT<V>(g1)).template to_vector<bf16>();
#else
            aie::vector<bf16, V> r0 = aie::mul(u0, getSiluBf16_nonLUT<V>(g0)).template to_vector<bf16>();
            aie::vector<bf16, V> r1 = aie::mul(u1, getSiluBf16_nonLUT<V>(g1)).template to_vector<bf16>();
#endif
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
#if ACC16_Q4_0
template <int N0>
static inline __attribute__((always_inline)) void
glu_bfp_scatter_18(uint8 *__restrict yb, const uint8 *__restrict ps, int row) {
    constexpr int C0 = 8 - N0;
    constexpr int C2 = N0 + 2;
    uint8 *__restrict d0 = yb + 1024 * (row >> 3) + 16 * (row & 7) + 128 * N0;
#pragma clang loop unroll(full)
    for (int m = 0; m < C0; m++) aie::store_v(d0 + 128 * m, aie::load_v<16>(ps + 16 * m));
    const int r1 = row + 1;
    uint8 *__restrict d1 = yb + 1024 * (r1 >> 3) + 16 * (r1 & 7);
#pragma clang loop unroll(full)
    for (int m = 0; m < 8; m++) aie::store_v(d1 + 128 * m, aie::load_v<16>(ps + 16 * (C0 + m)));
    const int r2 = row + 2;
    uint8 *__restrict d2 = yb + 1024 * (r2 >> 3) + 16 * (r2 & 7);
#pragma clang loop unroll(full)
    for (int m = 0; m < C2; m++) aie::store_v(d2 + 128 * m, aie::load_v<16>(ps + 16 * (C0 + 8 + m)));
}
static __attribute__((noinline)) void glu_bfp_pack4(bf16 *__restrict u, uint8 *__restrict s) {
    constexpr int V = 64;
    aie::vector<bf16, V> g0 = aie::load_v<V>(u + 4 * V), u0 = aie::load_v<V>(u + 0 * V);
    aie::vector<bf16, V> g1 = aie::load_v<V>(u + 5 * V), u1 = aie::load_v<V>(u + 1 * V);
    aie::vector<bf16, V> g2 = aie::load_v<V>(u + 6 * V), u2 = aie::load_v<V>(u + 2 * V);
    aie::vector<bf16, V> g3 = aie::load_v<V>(u + 7 * V), u3 = aie::load_v<V>(u + 3 * V);
#if ACC16_Q4_1
    aie::vector<bf16, V> s0 = getGeluBf16_nonLUT<V>(g0), s1 = getGeluBf16_nonLUT<V>(g1);
    aie::vector<bf16, V> s2 = getGeluBf16_nonLUT<V>(g2), s3 = getGeluBf16_nonLUT<V>(g3);
#else
    aie::vector<bf16, V> s0 = getSiluBf16_nonLUT<V>(g0), s1 = getSiluBf16_nonLUT<V>(g1);
    aie::vector<bf16, V> s2 = getSiluBf16_nonLUT<V>(g2), s3 = getSiluBf16_nonLUT<V>(g3);
#endif
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
    so << ::to_v64bfp16ebs8(aie::mul(u0, s0));
    so << ::to_v64bfp16ebs8(aie::mul(u1, s1));
    so << ::to_v64bfp16ebs8(aie::mul(u2, s2));
    so << ::to_v64bfp16ebs8(aie::mul(u3, s3));
}
static __attribute__((noinline)) void glu_bfp_compact_s(bf16 *__restrict y0, bf16 *__restrict y1, uint8 *__restrict s) {
    uint8 *const yb = (uint8 *)y0;
    int row = 0;
#pragma clang loop unroll(disable)
    for (int g4 = 0; g4 < S_M8_GROUPS; g4 += 4) {
        bf16 *base = (g4 < 16 ? y0 : y1) + (g4 & 15) * S_Y_ROW_GROUP;
        glu_bfp_pack4(base + 0 * S_Y_ROW_GROUP, s); glu_bfp_scatter_18<0>(yb, s, row);
        glu_bfp_pack4(base + 1 * S_Y_ROW_GROUP, s); glu_bfp_scatter_18<2>(yb, s, row + 2);
        glu_bfp_pack4(base + 2 * S_Y_ROW_GROUP, s); glu_bfp_scatter_18<4>(yb, s, row + 4);
        glu_bfp_pack4(base + 3 * S_Y_ROW_GROUP, s); glu_bfp_scatter_18<6>(yb, s, row + 6);
        row += 9;
    }
}
#else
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
#endif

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
static constexpr int CV_HX = -768;                 // hU / hL right below w (S_HX_ADDR = S_W_ADDR - 768)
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
static __attribute__((noinline)) void conv_epilogue(bf16 *__restrict y_acc0, bf16 *__restrict y_acc1, uint8 *qw,
                                                    uint8 *qwp, uint8 *slot, uint8 *pslot, uint8 *hx, int rm, bool l2,
                                                    int lv) {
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
    for (int j = 0; j < 3; j++) {
        const int lr = lv + j;
        if (lr >= 0 && lr < 256) row_copy(raw + 64 * j, lr < 128 ? y_acc0 : y_acc1, lr & 127, true);
    }
    for (int c = 0; c < 4; c++) {
        bf16 *yc = (c < 2 ? y_acc0 : y_acc1) + (c & 1) * S_Y_CHUNK;
        conv_chunk(yc, wexp, hist, nh);
        if (l2) conv_sumsq(yc, (float *)(slot + CV_SUMS) + 64 * c);
        else {
            for (int j = 0; j < 3; j++) {
                const int lr = lv + j;
                if (lr >= 64 * c && lr < 64 * c + 64) row_copy(lr < 128 ? y_acc0 : y_acc1, raw + 64 * j, lr & 127, false);
            }
            _lock_release(y_cons_lock, 1);
        }
    }
    if (l2) {
        pair_barrier<EVEN>();
        conv_scale((float *)(slot + CV_SCALE), (const float *)(slot + CV_SUMS), (const float *)(pslot + CV_SUMS));
        for (int c = 0; c < 4; c++) {
            bf16 *yc = (c < 2 ? y_acc0 : y_acc1) + (c & 1) * S_Y_CHUNK;
            conv_apply_scale(yc, (const float *)(slot + CV_SCALE) + 64 * c);
            for (int j = 0; j < 3; j++) {
                const int lr = lv + j;
                if (lr >= 64 * c && lr < 64 * c + 64) row_copy(lr < 128 ? y_acc0 : y_acc1, raw + 64 * j, lr & 127, false);
            }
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
dequant_mm_share(bf16 *y_acc0, bf16 *y_acc1, uint8 *x0, uint8 *x1, uint8 *xp0, uint8 *xp1, uint8 *qw, uint8 *qwp,
                 uint8 *w, uint8 *d0, uint8 *d1, int *K_div_k, int *rtp_act, bf16 *tab_a, bf16 *tab_b) {
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    constexpr bool EVEN = R % 2 == 0;
    constexpr bool MID = R == 1 || R == 2;        // rows 3 / 4: credits of both tiles 3 and 4
    constexpr int slot = R % 2;                   // the block's place in the copies
    int k_slices = 1, act = 0, cnt = 0;
    const uint8 *src = qw;
    // act 6: hU / hL of this core's channels (tile 3 for rows 0 / 2, tile 4 for rows 1 / 3)
    // With local-first DST ((0,1),(1,0),(2,3),(3,2)) and READ (0,2,1,3): R=0,3 reach it via d1; R=1,2 via w.
    uint8 *hx = (R == 0 || R == 3 ? d1 : w) + CV_HX;

#if ACC16_Q4_0
    v64bfp16ebs8 q40_unit = {};
    q40_unit = ::insert(q40_unit, 0, (int)0x85858585u);
    q40_unit = ::insert(q40_unit, 1, (int)0x85858585u);
    const aie::vector<bf16, 32> q40_zero32 = aie::zeros<bf16, 32>();
    const aie::vector<bf16, 32> q40_ones32 = aie::broadcast<bf16, 32>((bf16)1.0f);
    const aie::vector<bf16, 64> q40_diag64 = aie::concat(
        aie::select(q40_zero32, q40_ones32, aie::mask<32>::from_uint32(0x08040201U)),
        aie::select(q40_zero32, q40_ones32, aie::mask<32>::from_uint32(0x80402010U)));
#endif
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
            if constexpr (MID) src = (act == 3 || act == 5
#if !ACC16_Q8_0
                                      || act == 7
#endif
                                     ) ? qwp : qw;
            if (act == 6) {
                cnt = ((volatile int *)K_div_k)[1];
                ((volatile int *)K_div_k)[1] = cnt + 1;
            }
        }
#if SHARE_NODQ != 1
#if ACC16_Q8_0
        dq_unit_q8_0<(R >= 2)>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src);
#elif ACC16_Q4_1
        dq_block_q4_1<(R >= 2)>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, q40_unit, q40_diag64);
#elif ACC16_Q4_0
        dq_block_q4_0<(R >= 2)>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, q40_unit, q40_diag64);
#else
        dq_block_way1<(R >= 2)>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src, tab_a, tab_b);
#endif
#endif
        _lock_release(qw_prod_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
            else _down_lock_release(qw_prod_lock, 1);
        }
#if ACC16_Q8_0
        _lock_acquire(qw_cons_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_acquire(qw_cons_lock, 1);
            else _down_lock_acquire(qw_cons_lock, 1);
        }
#if SHARE_NODQ != 1
        dq_unit_q8_0<(R >= 2)>(d0 + slot * S_BLOCK + 4608, d1 + slot * S_BLOCK + 4608, src);
#endif
        _lock_release(qw_prod_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
            else _down_lock_release(qw_prod_lock, 1);
        }
#endif
        // Barrier A: every block of the slice is in both copies
        column_barrier<R>();

        // Way 1: pair p computes m8 groups (2p, 2p+1) across both k halves (32 kt).
        // Own x holds kh=0 (EVEN) or kh=1 (ODD); partner x holds the other k half -> zero x/w bank conflicts.
        // Separate lock pairs for x0 (0/1) and x1 (9/10): each core acquires only its own x_cons, syncs via
        // pair_barrier, then releases the previous chunk's x_prod (both cores finished reading it before the barrier).
        if (k == 0) {
            bf16 *y_a = y_acc0;
#pragma clang loop unroll(disable)
            for (int p2 = 0; p2 < S_M8_GROUPS / 4; p2++) {
                if (p2 == 4) y_a = y_acc1;
#if !ACC16_Q8_0
                if (act == 7 ? (p2 == 0) : ((p2 & 1) == 0)) _lock_acquire(y_prod_lock, 1);
#else
                if ((p2 & 1) == 0) _lock_acquire(y_prod_lock, 1);
#endif
                _lock_acquire(x_cons_lock, 1);
                pair_barrier<EVEN>();
                if (p2 > 0) _lock_release(x1_prod_lock, 1);
#if SHARE_NOMAC != 1
                m32_4nh_first(y_a, x0, xp0, w);
#endif

                _lock_acquire(x1_cons_lock, 1);
                pair_barrier<EVEN>();
                _lock_release(x_prod_lock, 1);
#if SHARE_NOMAC != 1
                m32_4nh_first(y_a + 2 * S_Y_ROW_GROUP, x1, xp1, w);
#endif
                y_a += 4 * S_Y_ROW_GROUP;
            }
        } else {
            bf16 *y_a = y_acc0;
#pragma clang loop unroll(disable)
            for (int p2 = 0; p2 < S_M8_GROUPS / 4; p2++) {
                if (p2 == 4) y_a = y_acc1;
                _lock_acquire(x_cons_lock, 1);
                pair_barrier<EVEN>();
                if (p2 > 0) _lock_release(x1_prod_lock, 1);
#if SHARE_NOMAC != 1
                m32_4nh_peel(y_a, x0, xp0, w);
#endif

                _lock_acquire(x1_cons_lock, 1);
                pair_barrier<EVEN>();
                _lock_release(x_prod_lock, 1);
#if SHARE_NOMAC != 1
                m32_4nh_peel(y_a + 2 * S_Y_ROW_GROUP, x1, xp1, w);
#endif
                y_a += 4 * S_Y_ROW_GROUP;
            }
        }
#if !ACC16_Q4_0 && !ACC16_Q8_0
        // act 6: the raw rows 253-255 for the upper core of these channels (read after this barrier)
        if constexpr (R < 2)
            if (act == 6 && k == k_slices - 1) hist_to3((bf16 *)hx, y_acc1 + (S_M8_GROUPS / 2 - 1) * S_Y_ROW_GROUP);
#endif
        // Barrier B: nobody reads the copies or chunk 15 (x1) any more
        column_barrier<R>();
        _lock_release(x1_prod_lock, 1);
        k += 1;
    } while (k < k_slices);

#if !ACC16_Q4_0 && !ACC16_Q8_0
    if (act == 6) {
        const int rounds_m = ((volatile int *)rtp_act)[1], valid = ((volatile int *)rtp_act)[2];
        const int l2_rounds = ((volatile int *)rtp_act)[3];
        const int rm = cnt % rounds_m, rn = cnt / rounds_m;
        const int v = rm == rounds_m - 1 ? valid : 512;
        uint8 *cv_buf = EVEN ? d0 : d1;
        conv_epilogue<R>(y_acc0, y_acc1, qw, qwp, cv_buf + slot * S_BLOCK, cv_buf + (1 - slot) * S_BLOCK, hx, rm,
                         rn < l2_rounds, v - 256 * (R / 2));
        aie::set_rounding(kernel_rnd);
        return;
    }
#else
    (void)cnt; (void)hx; (void)tab_b;
#endif

#if SHARE_DBG == 1
    // layout probe: every y_acc element = its index | R << 14 (raw 16 bit)
    constexpr int half_elems = S_M8_GROUPS * S_Y_ROW_GROUP / 2;
    for (int i = 0; i < half_elems; i++) {
        ((uint16 *)y_acc0)[i] = (uint16)(i | (R << 14));
        ((uint16 *)y_acc1)[i] = (uint16)((half_elems + i) | (R << 14));
    }
#endif
#if !ACC16_Q8_0
    if (act == 5 || act == 7) {
        glu_bfp_compact_s(y_acc0, y_acc1, (uint8 *)tab_a);
        _lock_release(y_cons_lock, (act == 7) ? 1 : (S_M8_GROUPS / 8));
    } else {
#else
    if (act == 5) {
        glu_bfp_compact_s(y_acc0, y_acc1, (uint8 *)tab_a);
        _lock_release(y_cons_lock, S_M8_GROUPS / 8);
    } else {
#endif
        for (int c = 0; c < S_M8_GROUPS / 8; c++) {
            act_inplace_s((c < 2 ? y_acc0 : y_acc1) + (c & 1) * S_Y_CHUNK, act);
            _lock_release(y_cons_lock, 1);
        }
    }
    aie::set_rounding(kernel_rnd);
}
