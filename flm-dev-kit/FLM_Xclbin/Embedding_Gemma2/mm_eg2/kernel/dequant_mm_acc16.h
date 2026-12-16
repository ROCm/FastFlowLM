// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// Q4_K x bfp16 matmul, one core = 128 m x 128 n of a 512 x 1024 round, y_acc in bf16 between k slices.
//
// A round row pair (even core below, odd core above) shares the 128 weight rows of its column: 4 Q4_K blocks
// (32 rows x 256 k each) per 256 k slice. Blocks 0 and 2 arrive in the even tile (qw_e), blocks 1 and 3 in the
// odd tile (qw_o), one block at a time. Each core dequantises its k half of every block (even: k 0-127, odd:
// k 128-255) into its own tile, as 4 half regions [kt 16][n8 4] of transposed bfp16 tiles, and both cores then
// multiply their own 128 x rows by all 128 n: kt 0-15 come from the even tile, kt 16-31 from the odd tile.
//
// x arrives already in bfp16: one chunk = one m8 row group x 256 k = [kt 32] A tiles of 72 B.
// y_acc: bf16 [m8 16][n8 16][64], lanes [r 8][n 8]; fp32 inside a k slice (the MMUL accumulators), bf16 between.
#pragma once
#include "aie_kernel_utils.h"
#include "lut_based_ops.h"
#include "common.hpp"

constexpr int x_prod_lock = 0;
constexpr int x_cons_lock = 1;
constexpr int qw_prod_lock = 2;
constexpr int qw_cons_lock = 3;
constexpr int y_prod_lock = 4;
constexpr int y_cons_lock = 5;
constexpr int sync_lock = 6;

static constexpr int TILE_BYTES = 72;                     // one bfp16 8x8 tile
static constexpr int HALF_REGION = 16 * 4 * TILE_BYTES;   // [kt 16][n8 4] = 4608 B
static constexpr int M8_GROUPS = 16;                      // 128 m rows per core
static constexpr int Y_ROW_GROUP = 16 * 64;               // one m8 group of y_acc: 16 n8 tiles (elements)
static constexpr int Y_CHUNK = 4 * Y_ROW_GROUP;           // one output DMA chunk: 4 m8 groups (elements)

// The lock intrinsics carry no memory attribute, so the compiler treats each acquire / release as touching
// all memory and does not move buffer loads or stores across it (this Peano cannot lower inline asm fences).

static inline __attribute__((always_inline)) aie::accum<accfloat, 64> acc_ld(const bf16 *p) {
    return aie::accum<accfloat, 64>(aie::load_v<64>(p));
}
static inline __attribute__((always_inline)) void acc_st(bf16 *p, const aie::accum<accfloat, 64> &c) {
    aie::store_v(p, c.template to_vector<bf16>());
}

// one m8 x chunk ([kt 32] A tiles) against the 4 blocks of the k slice; y8 = y_acc of the m8 group, the k
// halves in the order (x0, wh[2b]), (x1, wh[2b + 1]): x0 / x1 = the 16 A tiles of a k half, wh[2b + i] = the
// matching half region of block b. Out of line: inlined into the slice loop it spills (241 vs 172 bundles per
// 128 MMULs); a zero-initialised variant spills too, so the first k slice clears y8 in memory instead
// (zero_group). One body for both cores (a per-core template spilled on the odd core: 185 vs 172 bundles).
static __attribute__((noinline)) void
mac14u(bf16 *__restrict y8, const uint8 *__restrict x0, const uint8 *__restrict x1, const uint8 *const *__restrict wh) {
    AIE_LOOP_RANGE(4, 4)
    for (int b = 0; b < 4; b++) {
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

// k half kh of one Q4_K block (32 rows x 256 k, 4736 B: scales [8][32], mins [8][32], qs [256 k][16 B],
// S bf16[32], M bf16[32]) -> half region [kt 16][n8 4] of transposed bfp16 B tiles (lane n * 8 + k = row 8 j + n).
// Per group base = bf16(M m) - 128 bf16(S s) in fp32 as in q4_core.h; the nibble enters as bf16 0x43:q = 128 + q,
// then fp32 -> bfp16 directly.
// scale / min tables of group g: tab[j] = bf16(S s) of row 8 j + n, tab[4 + j] = bf16(M m), lane n * 8 + k
static inline __attribute__((always_inline)) void
dq_tab_g(bf16 *__restrict tab, const uint8 *sc, const uint8 *mn, int g, aie::vector<bf16, 32> S, aie::vector<bf16, 32> M) {
    aie::accum<accfloat, 32> sa, ma;
    sa.from_vector(aie::to_float(aie::load_v<32>(sc + g * 32), 0));
    ma.from_vector(aie::to_float(aie::load_v<32>(mn + g * 32), 0));
    aie::vector<bf16, 32> sm[2] = {aie::mul(sa.to_vector<bf16>(), S).to_vector<bf16>(),
                                   aie::mul(ma.to_vector<bf16>(), M).to_vector<bf16>()};
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
        auto v2 = aie::interleave_zip(sm[i], sm[i], 1);
        auto v4a = aie::interleave_zip(v2.first, v2.first, 1);
        auto v4b = aie::interleave_zip(v2.second, v2.second, 1);
        auto v8a = aie::interleave_zip(v4a.first, v4a.first, 1);
        auto v8b = aie::interleave_zip(v4a.second, v4a.second, 1);
        auto v8c = aie::interleave_zip(v4b.first, v4b.first, 1);
        auto v8d = aie::interleave_zip(v4b.second, v4b.second, 1);
        aie::store_v(tab + (4 * i + 0) * 64, aie::concat(v8a.first, v8a.second));
        aie::store_v(tab + (4 * i + 1) * 64, aie::concat(v8b.first, v8b.second));
        aie::store_v(tab + (4 * i + 2) * 64, aie::concat(v8c.first, v8c.second));
        aie::store_v(tab + (4 * i + 3) * 64, aie::concat(v8d.first, v8d.second));
    }
}

// the 4 kt of one group: qs of a kt = 128 B [k 8][16 B], 32-bit word 4 k + j = the 8 rows of tile j at k
static inline __attribute__((always_inline)) void
dq_q_g(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo, const uint4 *qs, const bf16 *__restrict tab) {
    const aie::vector<uint8, 64> bias = aie::broadcast<uint8, 64>(0x43);
    const aie::vector<bf16, 64> c128 = aie::broadcast<bf16, 64>(bfloat16(128.0f));
#pragma clang loop unroll(full)
    for (int kt = 0; kt < 4; kt++) {
        aie::vector<uint8, 128> p = aie::vector_cast<uint8>(aie::load_v<256>(qs + kt * 128));   // a uint4 pointer steps in bytes, as in qs += 128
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
            wo << ::to_v64bfp16ebs8(acc);
        }
    }
}

// group g from table cur while the table of group g + 1 goes to nxt (restrict: the two never alias)
static inline __attribute__((always_inline)) void
dq_step(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &wo, const uint4 *qs, const bf16 *__restrict cur,
        bf16 *__restrict nxt, const uint8 *sc, const uint8 *mn, int g, aie::vector<bf16, 32> S, aie::vector<bf16, 32> M) {
    dq_tab_g(nxt, sc, mn, g, S, M);
    dq_q_g(wo, qs, cur);
}

// Over the 4 groups with two tables, so that the tables of group g + 1 are built while group g
// is converted (one table, built and read in the same loop iteration, serialises the two).
static __attribute__((noinline)) void
dq_half2(uint8 *__restrict out, const uint8 *__restrict blk, int kh, bf16 *__restrict tA, bf16 *__restrict tB) {
    const uint8 *sc = blk + kh * 4 * 32;
    const uint8 *mn = blk + 256 + kh * 4 * 32;
    const uint4 *qs = (const uint4 *)(blk + 512 + kh * 128 * 16);
    const bf16 *pS = (const bf16 *)(blk + 512 + 4096);
    aie::vector<bf16, 32> S = aie::load_v<32>(pS), M = aie::load_v<32>(pS + 32);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)out);
    constexpr int QS_G = 4 * 128;   // one group's qs (512 B)

    dq_tab_g(tA, sc, mn, 0, S, M);
    bf16 *cur = tA, *nxt = tB;
    // the last pass builds a table of the next k half's scales that nobody reads (stays inside the block)
#pragma clang loop unroll(disable)
    for (int g = 0; g < 4; g++) {
        dq_step(wo, qs + g * QS_G, cur, nxt, sc, mn, g + 1, S, M);
        bf16 *t = cur; cur = nxt; nxt = t;
    }
}

// rendezvous of the two cores of the row pair (sync lock 6 of both tiles)
template <bool EVEN>
static inline __attribute__((always_inline)) void pair_barrier() {
    if constexpr (EVEN) _up_lock_release(sync_lock, 1);
    else _down_lock_release(sync_lock, 1);
    _lock_acquire(sync_lock, 1);
}

// qw buffer of block parity p (0: even tile, 1: odd tile), seen from this core
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_acquire() {
    if constexpr (EVEN == (P == 0)) _lock_acquire(qw_cons_lock, 1);
    else if constexpr (EVEN) _up_lock_acquire(qw_cons_lock, 1);
    else _down_lock_acquire(qw_cons_lock, 1);
}
template <bool EVEN, int P>
static inline __attribute__((always_inline)) void qw_release() {
    if constexpr (EVEN == (P == 0)) _lock_release(qw_prod_lock, 1);
    else if constexpr (EVEN) _up_lock_release(qw_prod_lock, 1);
    else _down_lock_release(qw_prod_lock, 1);
}

static inline __attribute__((always_inline)) void zero_group(bf16 *__restrict y) {
    const aie::vector<bf16, 64> z = aie::zeros<bf16, 64>();
    for (int i = 0; i < Y_ROW_GROUP; i += 64) aie::store_v(y + i, z);
}

// the GLU gate activation: silu, or tanh GELU in the TEXT_W16_GEGLU build (ACC16_GLU_GELU, Gemma's GeGLU)
#if ACC16_GLU_GELU
#define GLU_GATE getGeluBf16_nonLUT
#else
#define GLU_GATE getSiluBf16_nonLUT
#endif

// GLU: n8 tiles 0-7 of an m8 group hold 64 up channels, tiles 8-15 the gate channels of the same hidden channels;
// GLU_GATE(gate) * up replaces the up tiles (as in the stock kernel's glu_chunk_aie), the gate tiles go out unchanged
// and the host skips them. Out of line so that the other activations keep their code.
static __attribute__((noinline)) void glu_inplace(bf16 *__restrict y) {
    constexpr int V = 64;
    for (int g = 0; g < 4; g++) {
        bf16 *u = y + g * Y_ROW_GROUP;
        for (int t = 0; t < 8 / 2; t++, u += 2 * V) {
            aie::vector<bf16, V> g0 = aie::load_v<V>(u + (0 + 8) * V), u0 = aie::load_v<V>(u + 0 * V);
            aie::vector<bf16, V> g1 = aie::load_v<V>(u + (1 + 8) * V), u1 = aie::load_v<V>(u + 1 * V);
            aie::vector<bf16, V> r0 = aie::mul(u0, GLU_GATE<V>(g0)).template to_vector<bf16>();
            aie::vector<bf16, V> r1 = aie::mul(u1, GLU_GATE<V>(g1)).template to_vector<bf16>();
            aie::store_v(u + 0 * V, r0);
            aie::store_v(u + 1 * V, r1);
        }
    }
}

// act 5, GLU feeding a following mm: as glu_inplace, but the 64 hidden channels of every m8 group leave as the 8
// bfp16 x tiles (72 B, [r 8][k 8]) that mm reads. Unit m (16 B) of the 576 B goes to tile m % 9, row m / 9: the
// memtile join puts row t of n8 tile n of a group at row t, byte 16 n of the core's 256 B, so the 576 B lie as 4
// rows x 144 B, which the host's act 5 out BD (host/seq_gen.hpp) sends on as the core's 64 hidden channels of
// the m8 group in the x layout. s = 576 B scratch (16 B aligned).
static __attribute__((noinline)) void glu_bfp_inplace(bf16 *__restrict y, uint8 *__restrict s) {
    constexpr int V = 64;
    for (int g = 0; g < 4; g++) {
        bf16 *u = y + g * Y_ROW_GROUP;
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
            for (int t = 0; t < 8; t += 4) {
                aie::vector<bf16, V> g0 = aie::load_v<V>(u + (t + 8) * V), u0 = aie::load_v<V>(u + t * V);
                aie::vector<bf16, V> g1 = aie::load_v<V>(u + (t + 9) * V), u1 = aie::load_v<V>(u + (t + 1) * V);
                aie::vector<bf16, V> g2 = aie::load_v<V>(u + (t + 10) * V), u2 = aie::load_v<V>(u + (t + 2) * V);
                aie::vector<bf16, V> g3 = aie::load_v<V>(u + (t + 11) * V), u3 = aie::load_v<V>(u + (t + 3) * V);
                aie::vector<bf16, V> s0 = GLU_GATE<V>(g0), s1 = GLU_GATE<V>(g1);
                aie::vector<bf16, V> s2 = GLU_GATE<V>(g2), s3 = GLU_GATE<V>(g3);
                so << ::to_v64bfp16ebs8(aie::mul(u0, s0));
                so << ::to_v64bfp16ebs8(aie::mul(u1, s1));
                so << ::to_v64bfp16ebs8(aie::mul(u2, s2));
                so << ::to_v64bfp16ebs8(aie::mul(u3, s3));
            }
        }
        uint8 *yb = (uint8 *)u;
#pragma clang loop unroll(full)
        for (int m = 0; m < 36; m++) aie::store_v(yb + 128 * (m % 9) + 16 * (m / 9), aie::load_v<16>(s + 16 * m));
    }
}

// act 6, plain y in bfp16: the 16 n8 tiles (128 channels) of every m8 group leave as 16 bfp16 x tiles (1152 B, the
// [r 8][k 8] tiles mm reads). Unit m (16 B) of the 1152 B goes to tile m % 9, row m / 9 as in act 5, so the memtile
// join lays them out as 8 rows x 144 B. In place: tiles 8-15 go to s, then tiles 0-7 to the bytes of tiles 9-13
// (read already), then the 72 units move to their places (all below byte 1152). s = 576 B scratch (16 B aligned).
static __attribute__((noinline)) void bfp_inplace(bf16 *__restrict y, uint8 *__restrict s) {
    constexpr int V = 64, HALF = 8 * TILE_BYTES;
    for (int g = 0; g < 4; g++) {
        bf16 *u = y + g * Y_ROW_GROUP;
        uint8 *yb = (uint8 *)u;
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)s);
            for (int t = 8; t < 16; t++) so << ::to_v64bfp16ebs8(aie::accum<accfloat, V>(aie::load_v<V>(u + t * V)));
        }
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> so((bfp16ebs8 *)(yb + 2 * HALF));
            for (int t = 0; t < 8; t++) so << ::to_v64bfp16ebs8(aie::accum<accfloat, V>(aie::load_v<V>(u + t * V)));
        }
#pragma clang loop unroll(full)
        for (int m = 0; m < 36; m++) aie::store_v(yb + 128 * (m % 9) + 16 * (m / 9), aie::load_v<16>(yb + 2 * HALF + 16 * m));
#pragma clang loop unroll(full)
        for (int m = 36; m < 72; m++) aie::store_v(yb + 128 * (m % 9) + 16 * (m / 9), aie::load_v<16>(s + 16 * (m - 36)));
    }
}

// silu over one output chunk, two vectors per iteration (both loaded before either is stored: ~2x fewer bundles)
static __attribute__((noinline)) void silu_inplace(bf16 *__restrict y) {
    constexpr int V = 64;
    for (int i = 0; i < Y_CHUNK; i += 2 * V) {
        aie::vector<bf16, V> a = aie::load_v<V>(y + i), b = aie::load_v<V>(y + i + V);
        aie::vector<bf16, V> sa = getSiluBf16_nonLUT<V>(a), sb = getSiluBf16_nonLUT<V>(b);
        aie::store_v(y + i, sa);
        aie::store_v(y + i + V, sb);
    }
}

// GELU as x sigmoid(1.702 x) = x (0.5 + 0.5 tanh(0.851 x)) (the vision encoders' approximation), two vectors per
// iteration
static __attribute__((noinline)) void gelu_s_inplace(bf16 *__restrict y) {
    constexpr int V = 64;
    const aie::vector<bf16, V> vs = aie::broadcast<bf16, V>(bfloat16(0.851f)), vh = aie::broadcast<bf16, V>(bfloat16(0.5f));
    for (int i = 0; i < Y_CHUNK; i += 2 * V) {
        aie::vector<bf16, V> a = aie::load_v<V>(y + i), b = aie::load_v<V>(y + i + V);
        aie::vector<bf16, V> ta = aie::tanh<bf16>(aie::mul(a, vs).template to_vector<float>());
        aie::vector<bf16, V> tb = aie::tanh<bf16>(aie::mul(b, vs).template to_vector<float>());
        aie::vector<bf16, V> ha = aie::mac(aie::accum<accfloat, V>(vh), ta, vh).template to_vector<bf16>();
        aie::vector<bf16, V> hb = aie::mac(aie::accum<accfloat, V>(vh), tb, vh).template to_vector<bf16>();
        aie::store_v(y + i, aie::mul(a, ha).template to_vector<bf16>());
        aie::store_v(y + i + V, aie::mul(b, hb).template to_vector<bf16>());
    }
}

// act 7's first pass (the audio tower's clipped FFN): y = clamp(silu(clamp(y, b[0], b[1])), b[2], b[3]) over one
// output chunk, b = the bounds as bf16 (exact: the host passes bf16 values as floats)
static __attribute__((noinline)) void clamp_silu_clamp_inplace(bf16 *__restrict y, const bf16 *__restrict b) {
    constexpr int V = 64;
    const aie::vector<bf16, V> lo1 = aie::broadcast<bf16, V>(b[0]), hi1 = aie::broadcast<bf16, V>(b[1]);
    const aie::vector<bf16, V> lo2 = aie::broadcast<bf16, V>(b[2]), hi2 = aie::broadcast<bf16, V>(b[3]);
    for (int i = 0; i < Y_CHUNK; i += 2 * V) {
        aie::vector<bf16, V> a = aie::load_v<V>(y + i), c = aie::load_v<V>(y + i + V);
        a = aie::min(aie::max(a, lo1), hi1);
        c = aie::min(aie::max(c, lo1), hi1);
        aie::vector<bf16, V> sa = getSiluBf16_nonLUT<V>(a), sc = getSiluBf16_nonLUT<V>(c);
        aie::store_v(y + i, aie::min(aie::max(sa, lo2), hi2));
        aie::store_v(y + i + V, aie::min(aie::max(sc, lo2), hi2));
    }
}

// rtp_act[1 .. 4] = act 7's bounds as float bits -> bf16 b[4]
static inline __attribute__((always_inline)) void act_bounds(bf16 *b, const int *rtp_act) {
    for (int i = 0; i < 4; i++) b[i] = (bf16)__builtin_bit_cast(float, ((volatile int *)rtp_act)[1 + i]);
}

// scratch: 576 B for acts 5 / 6 / 7 (only the text builds, which pass a table that is free after the k loop);
// b: act 7's bounds
static inline __attribute__((always_inline)) void act_inplace(bf16 *__restrict y, int act, uint8 *scratch = nullptr,
                                                              const bf16 *b = nullptr) {
    constexpr int V = 64;
    if (act == 5) {
        glu_bfp_inplace(y, scratch);
    } else if (act == 6) {
        bfp_inplace(y, scratch);
    } else if (act == 7) {
        clamp_silu_clamp_inplace(y, b);
        bfp_inplace(y, scratch);
    } else if (act == 1) {
        silu_inplace(y);
    } else if (act == 2) {
        for (int i = 0; i < Y_CHUNK; i += V) aie::store_v(y + i, getGeluBf16_nonLUT<V>(aie::load_v<V>(y + i)));
    } else if (act == 3) {
        glu_inplace(y);
    } else if (act == 4) {
        gelu_s_inplace(y);
    }
}

#if ACC16_WBFP
// Vision build (bf16 weights): the host packs the weights into exactly the half regions dq_half2 writes, per k
// slice and core the 4 half regions of its k half followed by the column's 128 bf16 biases (W_BYTES + 256 B),
// and the tile DMA writes them straight into w (locks 2 / 3: one credit, this core's own region).
constexpr int w_prod_lock = 2;
constexpr int w_cons_lock = 3;
static constexpr int W_BYTES = 4 * HALF_REGION;

// TEXT_W16 build (ACC16_XBFP): the same weights, but x arrives in bfp16 as in the text build (no conversion), so
// act 5 / x_hid chains work.
// VISION: x arrives in bf16, one chunk = one m8 row group x 256 k as [kt 32][r 8][k 8] (the memtile reorders the rows);
// converted in place to the [kt 32] bfp16 A tiles (72 B) mac14u reads. Tile t is stored to 72 t .. 72 t + 71, below
// the bf16 tiles not read yet (128 t' for t' > t), so loading each tile before storing it is enough.
static __attribute__((noinline)) void x_to_bfp16(uint8 *xc) {
    const bf16 *src = (const bf16 *)xc;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8 *)xc);
    for (int t = 0; t < 32; t++) {
        aie::accum<accfloat, 64> a(aie::load_v<64>(src + t * 64));
        xo << ::to_v64bfp16ebs8(a);
    }
}

// btab[t] = the bias of n8 tile t in the y_acc lanes r * 8 + n (bias[8 t + n] for every r)
static __attribute__((noinline)) void bias_expand(bf16 *__restrict btab, const bf16 *__restrict bias) {
    for (int t = 0; t < 16; t += 2) {
        aie::vector<bf16, 16> b = aie::load_v<16>(bias + 8 * t);
        aie::vector<bf16, 8> b0 = b.extract<8>(0), b1 = b.extract<8>(1);
        aie::store_v(btab + t * 64, aie::concat(b0, b0, b0, b0, b0, b0, b0, b0));
        aie::store_v(btab + (t + 1) * 64, aie::concat(b1, b1, b1, b1, b1, b1, b1, b1));
    }
}

static inline __attribute__((always_inline)) void bias_group(bf16 *__restrict y, const bf16 *__restrict btab) {
    for (int i = 0; i < Y_ROW_GROUP; i += 64) aie::store_v(y + i, aie::load_v<64>(btab + i));
}

template <bool EVEN>
static inline __attribute__((always_inline)) void
mm_acc16_w16(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, bf16 *btab, uint8 *w_e, uint8 *w_o, int *K_div_k, int *rtp_act) {
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    const uint8 *w_first = EVEN ? w_e : w_o, *w_second = EVEN ? w_o : w_e;
    constexpr int x_first = EVEN ? 0 : 16 * TILE_BYTES, x_second = 16 * TILE_BYTES - x_first;
    const uint8 *wh[8];
    for (int b = 0; b < 4; b++) { wh[2 * b] = w_first + b * HALF_REGION; wh[2 * b + 1] = w_second + b * HALF_REGION; }
    const bf16 *bias = (const bf16 *)((EVEN ? w_e : w_o) + W_BYTES);
    bool is_x_ping = false;

    int k_slices = 1;
    int k = 0;
    do {
        _lock_acquire(w_cons_lock, 1);
        if (k == 0) {
            k_slices = ((volatile int *)K_div_k)[0];
            bias_expand(btab, bias);
        }
        // Barrier A: the weights of both k halves are in
        pair_barrier<EVEN>();

        for (int g = 0; g < M8_GROUPS; g++) {
            if (k == 0) {
                if ((g & 3) == 0) _lock_acquire(y_prod_lock, 1);
                bias_group(y_acc + g * Y_ROW_GROUP, btab);
            }
            _lock_acquire(x_cons_lock, 1);
            is_x_ping = !is_x_ping;
            uint8 *xc = is_x_ping ? x_ping : x_pong;
#if !ACC16_XBFP
            x_to_bfp16(xc);
#endif
            pair_barrier<EVEN>();
#if SHARE_NOMAC != 1
            mac14u(y_acc + g * Y_ROW_GROUP, xc + x_first, xc + x_second, wh);
#endif
            _lock_release(x_prod_lock, 1);
        }
        // Barrier B: neither core reads the w regions any more
        pair_barrier<EVEN>();
        _lock_release(w_prod_lock, 1);
        k += 1;
    } while (k < k_slices);

    // btab (2 KB) is free once the first k slice has written the biases: the act 5 scratch
    const int act = rtp_act[0];
    alignas(16) bf16 b[4];
    if (act == 7) act_bounds(b, rtp_act);
    for (int c = 0; c < M8_GROUPS / 4; c++) {
        act_inplace(y_acc + c * Y_CHUNK, act, (uint8 *)btab, b);
        _lock_release(y_cons_lock, 1);
    }
    aie::set_rounding(kernel_rnd);
}
#endif

template <bool EVEN>
static inline __attribute__((always_inline)) void
dequant_mm_acc16(bf16 *y_acc, uint8 *x_ping, uint8 *x_pong, uint8 *qw_e, uint8 *qw_o,
                 uint8 *w_e, uint8 *w_o, int *K_div_k, int *rtp_act, bf16 *tab_a, bf16 *tab_b) {
    // every conversion of the call (scale/min products, w and y narrowing) rounds to nearest even; the mode
    // is put back before returning
    const aie::rounding_mode kernel_rnd = aie::swap_rounding(aie::rounding_mode::conv_even);
    // The two cores of a pair run roughly in step: the even core takes the k halves in the order even tile, odd
    // tile, the odd core the other way round, so that mostly each core reads the w half region of a different tile
    // instead of both contending for the same memory.
    const uint8 *w_first = EVEN ? w_e : w_o, *w_second = EVEN ? w_o : w_e;
    constexpr int x_first = EVEN ? 0 : 16 * TILE_BYTES, x_second = 16 * TILE_BYTES - x_first;
    const uint8 *wh[8];
    for (int b = 0; b < 4; b++) { wh[2 * b] = w_first + b * HALF_REGION; wh[2 * b + 1] = w_second + b * HALF_REGION; }
    uint8 *w_mine = EVEN ? w_e : w_o;
    constexpr int kh = EVEN ? 0 : 1;
    bool is_x_ping = false;   // 16 chunks per k slice: false at every call start

    // the host writes the RTPs while this core may already wait in its next call, so K_div_k is read only
    // once the first weights of the dispatch have arrived
    int k_slices = 1;
    int k = 0;
    do {
        qw_acquire<EVEN, 0>();
        if (k == 0) k_slices = ((volatile int *)K_div_k)[0];
#if SHARE_NODQ != 1
        dq_half2(w_mine + 0 * HALF_REGION, qw_e, kh, tab_a, tab_b);
#endif
        qw_release<EVEN, 0>();
        qw_acquire<EVEN, 1>();
#if SHARE_NODQ != 1
        dq_half2(w_mine + 1 * HALF_REGION, qw_o, kh, tab_a, tab_b);
#endif
        qw_release<EVEN, 1>();
        // both cores hold their credit of blocks 0 / 1 before either takes one of blocks 2 / 3 (same buffers)
        pair_barrier<EVEN>();
        qw_acquire<EVEN, 0>();
#if SHARE_NODQ != 1
        dq_half2(w_mine + 2 * HALF_REGION, qw_e, kh, tab_a, tab_b);
#endif
        qw_release<EVEN, 0>();
        qw_acquire<EVEN, 1>();
#if SHARE_NODQ != 1
        dq_half2(w_mine + 3 * HALF_REGION, qw_o, kh, tab_a, tab_b);
#endif
        qw_release<EVEN, 1>();
        // Barrier A: both k halves of all 4 blocks are written
        pair_barrier<EVEN>();

        for (int g = 0; g < M8_GROUPS; g++) {
            // the previous call's output DMA has sent this chunk of y_acc before the first slice overwrites it
            if (k == 0) {
                if ((g & 3) == 0) _lock_acquire(y_prod_lock, 1);
                zero_group(y_acc + g * Y_ROW_GROUP);
            }
            _lock_acquire(x_cons_lock, 1);
            is_x_ping = !is_x_ping;
            const uint8 *xc = is_x_ping ? x_ping : x_pong;
            pair_barrier<EVEN>();
#if SHARE_NOMAC != 1
            mac14u(y_acc + g * Y_ROW_GROUP, xc + x_first, xc + x_second, wh);
#endif
            _lock_release(x_prod_lock, 1);
        }
        // Barrier B: neither core reads the w half regions any more
        pair_barrier<EVEN>();
        k += 1;
    } while (k < k_slices);

    const int act = rtp_act[0];
    alignas(16) bf16 b[4];
    if (act == 7) act_bounds(b, rtp_act);
    for (int c = 0; c < M8_GROUPS / 4; c++) {
        act_inplace(y_acc + c * Y_CHUNK, act, (uint8 *)tab_a, b);
        _lock_release(y_cons_lock, 1);
    }
    aie::set_rounding(kernel_rnd);
}
