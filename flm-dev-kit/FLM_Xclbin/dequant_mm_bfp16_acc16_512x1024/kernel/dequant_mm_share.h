// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

// SHARE build: the 4 cores of a column split n instead of k, so every Q4_K block of a k slice is dequantised once
// per column (the TEXT build dequantises each block in both row pairs).
//
// Core row R (tile row 2 + R) computes 256 m x 64 n of the 512 x 128 of its column: rows 256 (R / 2) .., blocks
// {0, 1} of the column (n 0-63) when R is even, blocks {2, 3} (n 64-127) when R is odd. The weights of
// blocks 0 / 1 (W_E) are kept in tiles 2 and 3, those of blocks 2 / 3 (W_O) in tiles 4 and 5, each copy as
// [block 2][np 2][kt 32][n 2] bfp16 tiles; row 2 reads tile 2, row 3 tile 4, row 4 tile 3, row 5 tile 5.
// Per k slice every core dequantises one whole block into both copies of its set:
//   R 0: block 0 -> slot 0 of tiles 2, 3   R 1: block 1 -> slot 1 of tiles 2, 3
//   R 2: block 2 -> slot 0 of tiles 4, 5   R 3: block 3 -> slot 1 of tiles 4, 5
// Block b arrives in tile 2 + b. GLU (act 3 / 5): the host's blocks are [up 0, up 1, gate 0, gate 1], and each
// core must hold up and gate of the same channels, so rows 3 and 4 swap sources (row 3 dequantises block 2 from
// tile 4, row 4 block 1 from tile 3): W_E = [up 0 | gate 0], W_O = [up 1 | gate 1]. Rows 3 and 4 take one qw credit
// of both tiles 3 and 4 every slice, whichever they read.
//
// x: the pair's 32 m8 groups of a slice are split by k-half across its two tiles (even tile: k = 0..15, odd tile:
// k = 16..31), each chunk carrying pair (2*s, 2*s+1) interleaved [kt 16][r 2]; both cores read own tile then partner
// tile (avoiding bank conflicts) with full-slice fp32 accumulation (tile x credits: 2 per chunk, synced via pair_barrier).
// y_acc: bf16 [m8 32][n8 8][64]; the output DMA sends it in 4 chunks of 8 m8 groups.
#pragma once
#include "dequant_mm_acc16.h"

constexpr int bar_lock = 7;    // column barrier
constexpr int barx_lock = 8;   // column barrier, second phase of row 3
constexpr int x1_prod_lock = 9;  // x1 ping-pong buffer producer lock
constexpr int x1_cons_lock = 10; // x1 ping-pong buffer consumer lock

static constexpr int S_M8_GROUPS = 32;                  // 256 m rows per core
static constexpr int S_Y_ROW_GROUP = 8 * 64;            // one m8 group of y_acc: 8 n8 tiles (elements)
static constexpr int S_Y_CHUNK = 8 * S_Y_ROW_GROUP;     // one output DMA chunk: 8 m8 groups (elements)
static constexpr int S_BLOCK = 2 * HALF_REGION;         // one dequantised block in a copy (9216 B)

// Full-slice (k = 0..31) 2x2 register-blocked MAC for m8-group pair (y0, y1).
// xf holds the first k-half (own tile: k=0..15 for EVEN, k=16..31 for ODD); xs holds the second k-half
// (partner tile). W_E stores k=0..15 then k=16..31; W_O stores k=16..31 then k=0..15, so w is one contiguous
// 18432 B stream across all 4 np and all 32 k steps for both EVEN and ODD cores.
// Separate __restrict y0/y1 pointers and a single hoisted wst stream eliminate the y0/y1 alias barrier
// and repeated wst vlda.fill.512 warmups across np = 0..3.
static __attribute__((noinline)) void
mac_share_2x2(bf16 *__restrict y_pair, const uint8 *__restrict xf, const uint8 *__restrict xs,
              const uint8 *__restrict w) {
    bf16 *__restrict y0 = y_pair;
    bf16 *__restrict y1 = y_pair + S_Y_ROW_GROUP;
    AIE_LOOP_RANGE(2, 2)
    for (int np = 0; np < 4; np += 2) {
#pragma clang loop unroll(full)
        for (int u = 0; u < 2; u++) {
            aie::accum<accfloat, 64> c00 = acc_ld(y0), c01 = acc_ld(y0 + 64);
            aie::accum<accfloat, 64> c10 = acc_ld(y1), c11 = acc_ld(y1 + 64);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> wst(
                (const bfp16ebs8 *)(w + (np + u) * HALF_REGION));
            {
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xst((const bfp16ebs8 *)xf);
#pragma clang loop unroll(full)
                for (int k = 0; k < 16; k++) {
                    auto a0 = xst.pop(), a1 = xst.pop();
                    auto b0 = wst.pop(), b1 = wst.pop();
                    c00 = mac_8x8_8x8T(a0, b0, c00);
                    c01 = mac_8x8_8x8T(a0, b1, c01);
                    c10 = mac_8x8_8x8T(a1, b0, c10);
                    c11 = mac_8x8_8x8T(a1, b1, c11);
                }
            }
            {
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xst((const bfp16ebs8 *)xs);
#pragma clang loop unroll(full)
                for (int k = 0; k < 16; k++) {
                    auto a0 = xst.pop(), a1 = xst.pop();
                    auto b0 = wst.pop(), b1 = wst.pop();
                    c00 = mac_8x8_8x8T(a0, b0, c00);
                    c01 = mac_8x8_8x8T(a0, b1, c01);
                    c10 = mac_8x8_8x8T(a1, b0, c10);
                    c11 = mac_8x8_8x8T(a1, b1, c11);
                }
            }
            acc_st(y0, c00); acc_st(y0 + 64, c01);
            acc_st(y1, c10); acc_st(y1 + 64, c11);
            y0 += 128;
            y1 += 128;
        }
    }
}

// Pipelined nibble unzip for 16 kt-tiles: np=0 nibbles are unpacked+transposed straight to uint8 (2048 B),
// np=1 nibbles stay packed (1024 B). Uses only crunpacksize=0 (uint4->uint8).
static inline __attribute__((always_inline)) void
dq_unzip_unpack_16(uint8 *__restrict d_lo_u8, uint8 *__restrict d_hi, const uint4 *__restrict src) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(16, 16)
    for (int t = 0; t < 16; t++) {
        aie::vector<uint8, 128> p = aie::vector_cast<uint8>(aie::load_v<256>(src));
        auto e = aie::interleave_unzip(p.extract<64>(0), p.extract<64>(1), 4);
        auto f = aie::interleave_unzip(e.first, e.second, 4);
        aie::store_v(d_hi, f.second);
        aie::vector<uint4, 128> q01 = aie::vector_cast<uint4>(f.first);
        aie::store_v(d_lo_u8,      aie::transpose(aie::unpack(q01.extract<64>(0)), 8, 8));
        aie::store_v(d_lo_u8 + 64, aie::transpose(aie::unpack(q01.extract<64>(1)), 8, 8));
        src += 128;
        d_lo_u8 += 128;
        d_hi += 64;
    }
}

// Unpack + 8x8-transpose 32 kt-tiles of packed nibbles (2048 B -> 4096 B uint8), crunpacksize=0 only.
static inline __attribute__((always_inline)) void
dq_unpack_32(uint8 *__restrict d_u8, const uint8 *__restrict src) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(32, 32)
    for (int t = 0; t < 32; t++) {
        aie::vector<uint4, 128> q01 = aie::vector_cast<uint4>(aie::load_v<64>(src));
        aie::store_v(d_u8,      aie::transpose(aie::unpack(q01.extract<64>(0)), 8, 8));
        aie::store_v(d_u8 + 64, aie::transpose(aie::unpack(q01.extract<64>(1)), 8, 8));
        src += 64;
        d_u8 += 128;
    }
}

static inline __attribute__((always_inline)) void
dq_sm_half(bf16 *__restrict dst_lo, bf16 *__restrict dst_hi, const uint8 *__restrict sc,
           const uint8 *__restrict mn, const aie::vector<bf16, 32> &S, const aie::vector<bf16, 32> &M) {
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(4, 4)
    for (int g = 0; g < 4; g++) {
        aie::accum<accfloat, 32> sa, ma;
        sa.from_vector(aie::to_float(aie::load_v<32>(sc), 0));
        ma.from_vector(aie::to_float(aie::load_v<32>(mn), 0));
        aie::vector<bf16, 32> ss = aie::mul(sa.to_vector<bf16>(), S).to_vector<bf16>();
        aie::vector<bf16, 32> mm = aie::mul(ma.to_vector<bf16>(), M).to_vector<bf16>();
        auto v2s = aie::interleave_zip(ss, ss, 1);
        auto v2m = aie::interleave_zip(mm, mm, 1);
        aie::store_v(dst_lo, v2s.first);
        aie::store_v(dst_lo + 32, v2m.first);
        aie::store_v(dst_hi, v2s.second);
        aie::store_v(dst_hi + 32, v2m.second);
        sc += 32;
        mn += 32;
        dst_lo += 64;
        dst_hi += 64;
    }
}

// Dequantize + bfp16-pack 8 groups (one np half: 32 kt-tiles -> 4608 B bfp16) from transposed uint8 tiles.
// Uses only crunpacksize=1 (uint8->uint16) + vbor(0x4300) so Peano software-pipelines cleanly.
static __attribute__((noinline)) void
dq_pack_8_u8(uint8 *__restrict out0, const bf16 *__restrict sm_tab, const uint8 *__restrict q_u8) {
    // bf16(128.0f) has exact bit pattern 0x4300, so c128 and c_4300 share one 64-lane vector register.
    const aie::vector<bf16, 64> c128 = aie::broadcast<bf16, 64>(bfloat16(128.0f));
    const aie::vector<uint16, 32> c_4300 = aie::vector_cast<uint16>(c128.extract<32>(0));
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo((bfp16ebs8 *)out0);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(8, 8)
    for (int ig = 0; ig < 8; ig++) {
        aie::vector<bf16, 32> v2s = aie::load_v<32>(sm_tab);
        aie::vector<bf16, 32> v2m = aie::load_v<32>(sm_tab + 32);
        auto v4s = aie::interleave_zip(v2s, v2s, 1);
        auto v4m = aie::interleave_zip(v2m, v2m, 1);
        auto v8s0 = aie::interleave_zip(v4s.first, v4s.first, 1);
        auto v8s1 = aie::interleave_zip(v4s.second, v4s.second, 1);
        auto v8m0 = aie::interleave_zip(v4m.first, v4m.first, 1);
        auto v8m1 = aie::interleave_zip(v4m.second, v4m.second, 1);
        aie::vector<bf16, 64> sv0 = aie::concat(v8s0.first, v8s0.second);
        aie::vector<bf16, 64> sv1 = aie::concat(v8s1.first, v8s1.second);
        aie::accum<accfloat, 64> b0(aie::concat(v8m0.first, v8m0.second));
        aie::accum<accfloat, 64> b1(aie::concat(v8m1.first, v8m1.second));
        b0 = aie::msc(b0, sv0, c128);
        b1 = aie::msc(b1, sv1, c128);
#pragma clang loop unroll(full)
        for (int kt = 0; kt < 4; kt++) {
            aie::vector<uint16, 64> u0 = aie::unpack(aie::load_v<64>(q_u8 + kt * 128));
            aie::vector<bf16, 64> q0 = aie::vector_cast<bf16>(
                aie::concat(aie::bit_or(u0.extract<32>(0), c_4300), aie::bit_or(u0.extract<32>(1), c_4300)));
            wo << ::to_v64bfp16ebs8(aie::mac(b0, q0, sv0));
            aie::vector<uint16, 64> u1 = aie::unpack(aie::load_v<64>(q_u8 + kt * 128 + 64));
            aie::vector<bf16, 64> q1 = aie::vector_cast<bf16>(
                aie::concat(aie::bit_or(u1.extract<32>(0), c_4300), aie::bit_or(u1.extract<32>(1), c_4300)));
            wo << ::to_v64bfp16ebs8(aie::mac(b1, q1, sv1));
        }
        sm_tab += 64;
        q_u8 += 512;
    }
}

// Dequantize one whole Q4_K block (8 groups, 256 k) into [np 2][kt 32][n 2] (9216 B) in both copies.
// When SWAP_KH is true (W_O, written by rows 2/3, read only by ODD cores), groups 4..7 (k=16..31) are emitted
// before groups 0..3 (k=0..15) in each np so ODD cores read w sequentially from one stream.
// out1 (9216 B) is unused until the final copy and holds all temporary buffers contiguously:
//   out1[0..2047]:    compact x2-duplicated (S*sc, M*mn) for [np 2][g 8] (128 B/group)
//   out1[2048..4095]: packed nibbles for np=1 (32 kt-tiles x 64 B)
//   out1[5120..9215]: unpacked+transposed uint8 for active np half (32 kt-tiles x 128 B)
template <bool SWAP_KH>
static __attribute__((noinline)) void
dq_block_copy_2x2(uint8 *__restrict out0, uint8 *__restrict out1, const uint8 *__restrict blk) {
    const uint4 *qs = (const uint4 *)(blk + 512);
    bf16 *sm_tab = (bf16 *)out1;                      // 2048 B: [np 2][g 8][v2s(32), v2m(32)]
    uint8 *q_hi  = out1 + 2048;                       // 2048 B: packed nibbles for np=1
    uint8 *q_u8  = out1 + (S_BLOCK - 64 * 64);        // 4096 B: out1 + 5120 (active np half uint8)

    // Phase 0: uint8->fp32->bf16 scale/min pre-pass
    {
        const uint8 *sc = blk;
        const uint8 *mn = blk + 256;
        const bf16 *pS = (const bf16 *)(blk + 512 + 4096);
        const aie::vector<bf16, 32> S = aie::load_v<32>(pS), M = aie::load_v<32>(pS + 32);
        if constexpr (SWAP_KH) {
            dq_sm_half(sm_tab, sm_tab + 8 * 64, sc + 4 * 32, mn + 4 * 32, S, M);
            dq_sm_half(sm_tab + 4 * 64, sm_tab + 12 * 64, sc, mn, S, M);
        } else {
            dq_sm_half(sm_tab, sm_tab + 8 * 64, sc, mn, S, M);
            dq_sm_half(sm_tab + 4 * 64, sm_tab + 12 * 64, sc + 4 * 32, mn + 4 * 32, S, M);
        }
    }

    // Phase 1: nibble unzip; np=0 goes straight to transposed uint8 in q_u8, np=1 stays packed in q_hi
    if constexpr (SWAP_KH) {
        dq_unzip_unpack_16(q_u8, q_hi, qs + 16 * 128);
        dq_unzip_unpack_16(q_u8 + 16 * 128, q_hi + 16 * 64, qs);
    } else {
        dq_unzip_unpack_16(q_u8, q_hi, qs);
        dq_unzip_unpack_16(q_u8 + 16 * 128, q_hi + 16 * 64, qs + 16 * 128);
    }

    // Phase 2a: dequantize + bfp16-pack np=0 (8 groups -> out0[0..4607])
    dq_pack_8_u8(out0, sm_tab, q_u8);
    // Phase 2b: unpack+transpose np=1 (q_hi -> q_u8), then pack np=1 (8 groups -> out0[4608..9215])
    dq_unpack_32(q_u8, q_hi);
    dq_pack_8_u8(out0 + HALF_REGION, sm_tab + 8 * 64, q_u8);

    // Phase 3: copy out0 -> out1 (144 aligned 64 B vectors, II=8)
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(S_BLOCK / 512, S_BLOCK / 512)
    for (int i = 0; i < S_BLOCK; i += 512) {
        auto v0 = aie::load_v<64>(out0 + i + 0 * 64);
        auto v1 = aie::load_v<64>(out0 + i + 1 * 64);
        auto v2 = aie::load_v<64>(out0 + i + 2 * 64);
        auto v3 = aie::load_v<64>(out0 + i + 3 * 64);
        auto v4 = aie::load_v<64>(out0 + i + 4 * 64);
        auto v5 = aie::load_v<64>(out0 + i + 5 * 64);
        auto v6 = aie::load_v<64>(out0 + i + 6 * 64);
        auto v7 = aie::load_v<64>(out0 + i + 7 * 64);
        aie::store_v(out1 + i + 0 * 64, v0);
        aie::store_v(out1 + i + 1 * 64, v1);
        aie::store_v(out1 + i + 2 * 64, v2);
        aie::store_v(out1 + i + 3 * 64, v3);
        aie::store_v(out1 + i + 4 * 64, v4);
        aie::store_v(out1 + i + 5 * 64, v5);
        aie::store_v(out1 + i + 6 * 64, v6);
        aie::store_v(out1 + i + 7 * 64, v7);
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
    int k_slices = 1, act = 0, cnt = 0;
    const uint8 *src = qw;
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
        dq_block_copy_2x2<(R >= 2)>(d0 + slot * S_BLOCK, d1 + slot * S_BLOCK, src);
#endif
        _lock_release(qw_prod_lock, 1);
        if constexpr (MID) {
            if constexpr (R == 1) _up_lock_release(qw_prod_lock, 1);
            else _down_lock_release(qw_prod_lock, 1);
        }
        // Barrier A: every block of the slice is in both copies
        column_barrier<R>();

        // steps s, s+1: m8-group pairs (2*s, 2*s+1) in x0/xp0 (locks 0/1) and (2*s+2, 2*s+3) in x1/xp1 (locks 9/10).
        // Separate x0/x1 locks need only one pair_barrier per 2 steps (7/slice; column_barrier follows s=14).
        for (int s = 0; s < S_M8_GROUPS / 2; s += 2) {
            bf16 *y_pair0 = y_acc + (2 * s) * S_Y_ROW_GROUP;
            bf16 *y_pair1 = y_pair0 + 2 * S_Y_ROW_GROUP;
            if (k == 0) {
                if ((s & 3) == 0) _lock_acquire(y_prod_lock, 1);
                zero_group_s(y_pair0);
                zero_group_s(y_pair0 + S_Y_ROW_GROUP);
                zero_group_s(y_pair1);
                zero_group_s(y_pair1 + S_Y_ROW_GROUP);
            }
            _lock_acquire(x_cons_lock, 1);
            partner_acquire<EVEN>(x_cons_lock);
#if SHARE_NOMAC != 1
            mac_share_2x2(y_pair0, x0, xp0, w);
#endif
            _lock_release(x_prod_lock, 1);
            partner_release<EVEN>(x_prod_lock);

            _lock_acquire(x1_cons_lock, 1);
            partner_acquire<EVEN>(x1_cons_lock);
#if SHARE_NOMAC != 1
            mac_share_2x2(y_pair1, x1, xp1, w);
#endif
            _lock_release(x1_prod_lock, 1);
            partner_release<EVEN>(x1_prod_lock);

            if (s < S_M8_GROUPS / 2 - 2) pair_barrier<EVEN>();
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
