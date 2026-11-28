//===- attn_core.hpp - GQA attention: the per-block math ---------*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The 8-row attention (the 8 q heads of one kv head, one token) on an MXINT8
// KV cache: QK on the MX MMAC (q in MXINT8), the online softmax in base 2, PV
// with V transposed by an identity MX MMAC, then a bf16 MMAC.
// The merge of two partials and the sigmoid-gated finalize are in attn_core_x.hpp.
//
// A K / V block in L1 is BLK cache rows in 2 halves (the core DMA splits each row):
// half h of row r (128 d, 4 blocks of 33 B [E][32 int8]) at h HALF_BYTES + r MX_POP_BYTES. Before you include this file, include the
// params header of the program and set the alias: namespace params = <program>;
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace attn_core {
using namespace params;
using bf16 = bfloat16;
constexpr int HALF_BYTES = BLK * MX_POP_BYTES;

static_assert((GROUP & (GROUP - 1)) == 0, "GROUP must be a power of 2");
static_assert(BLK == 64 && HEAD_DIM == 256 && MX_ROW_BYTES == 264 && MX_POP_BYTES == 132,
              "a block: 2 x 32 keys; a row: 2 halves of 128 d (4 MX blocks, one load pop each)");

/// The K / V block pair of a core. K always goes into one buffer and V into
/// the other. pp[PP_IDX_KV] is the buffer of the next block. prod and cons
/// are the lock values of the pair.
struct KvRing {
    int8_t *buf[2];
    int32_t *pp;
    int32_t prod, cons;
};

/// Wait for the next block. Returns its buffer.
static inline __attribute__((always_inline)) int8_t *kv_acquire(KvRing &kv) {
    const int i = kv.pp[PP_IDX_KV];
    kv.pp[PP_IDX_KV] = i ^ 1;
    acquire_greater_equal(kv.buf[i], kv.cons, 1);
    return kv.buf[i];
}

/// Give the block back to the DMA.
static inline __attribute__((always_inline)) void kv_release(KvRing &kv, int8_t *blk) {
    release(blk, kv.prod, 1);
}

/// The mask of 32 keys: bit k is 1 for key k < n. A scalar shift (Peano
/// crashes on a vector compare against a broadcast scalar, selectVADDInt).
static inline __attribute__((always_inline)) uint32_t keep_bits(int n) {
    return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u;
}

/// 1 / d for d >= 1, on the vector unit (aie::inv is a scalar loop). The
/// guess: 0x7EF311C7 minus the bits of d, read back as a float, is within
/// approximately 12 % of 1 / d. Each Newton step y = y (2 - d y) squares the
/// error: approximately 2e-4 relative after two steps.
template <unsigned N>
static inline __attribute__((always_inline)) aie::vector<float, N> recip(aie::vector<float, N> d) {
    const aie::vector<int32, N> magic = aie::broadcast<int32, N>(0x7EF311C7);
    const aie::vector<float, N> two = aie::broadcast<float, N>(2.0f);
    aie::vector<float, N> y = aie::sub(magic, d.template cast_to<int32>()).template cast_to<float>();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        aie::vector<float, N> t = aie::sub(two, aie::mul(d, y).template to_vector<float>());
        y = aie::mul(y, t).template to_vector<float>();
    }
    return y;
}

/// An empty partial: y = 0, m = NEG_INF, l = 0.
static inline void clear_partial(float *y) {
    for (int i = 0; i < Y_M / 32; i++)
        aie::store_v(y + i * 32, aie::zeros<float, 32>());
    aie::store_v(y + Y_M, aie::broadcast<float, GROUP>(NEG_INF));
    aie::store_v(y + Y_L, aie::zeros<float, GROUP>());
}

/// The 64 x 64 MX identity: row i (2 blocks, 66 B) has m = 64 at i and E = 127 in the block of i; the other
/// block is 0 (E = 0). The A operand of the identity MMAC that reads V^T out of an MX block.
static inline void make_eye_mx(int8_t *eye) {
#pragma clang loop unroll(disable) vectorize(disable)
    for (int i = 0; i < 64 * 2 * MX_BLOCK_BYTES / 4; i++)
        ((int32_t *)eye)[i] = 0;
#pragma clang loop unroll(disable)
    for (int i = 0; i < 64; i++) {
        int8_t *blk = eye + (i * 2 + (i >> 5)) * MX_BLOCK_BYTES;
        blk[0] = (int8_t)127;
        blk[1 + (i & 31)] = 64;
    }
}

/// 32 keys x 128 d of an MX block into the staging register (B operand). `at` is key k0, byte 132 m of its row.
/// Pop j (4 blocks) is key k0 + j: B column 2 j has the blocks 4 m, 4 m + 1, column 2 j + 1 the blocks 4 m + 2,
/// 4 m + 3 (each 64 d of the same key).
static __attribute__((noinline)) void load_tile_mx(const int8_t *at) {
    fifo_state_t f;
    v128mxint8_ebs32_unaligned *restrict p = (v128mxint8_ebs32_unaligned *)at;
    fifo_ld_reset(p, f);
    fifo_ld_fill(p, f);
#pragma clang loop unroll(full)
    for (unsigned j = 0; j < 32; j++) {
        fifo_ld_pop_1d_byte_staging(p, f, 0, j);
        if (j < 31)
            fifo_ld_fill(p, f);  // pop n needs ceil((n + 1) 132 / 128) fills: pops do not fill
    }
}

/// Copy one MX cache row (MX_ROW_BYTES, int32 aligned) to its 2 halves at dst, dst + HALF_BYTES.
static inline void copy_row_mx(int8_t *dst, const int8_t *src) {
    for (int i = 0; i < MX_ROW_WORDS; i++)
        ((int32_t *)(dst + (i >= MX_ROW_WORDS / 2) * (HALF_BYTES - MX_POP_BYTES)))[i] = ((const int32_t *)src)[i];
}

/// One row of s from its raw scores sc[BLK] (fp32): scale to base 2, mask,
/// take the max of the row, and store s - max in bf16. Returns the max.
///
/// bf16 keeps 8 bits of mantissa. As s - max, each value is <= 0, and the
/// values near the max (the large softmax weights) are near 0, where the
/// bf16 steps are smallest. The max stays fp32 (m_blk).
static inline __attribute__((always_inline)) float score_row(const float *__restrict sc, bf16 *__restrict out,
                                                             aie::mask<32> keep0, aie::mask<32> keep1) {
    aie::vector<float, 32> S0 = aie::mul(aie::load_v<32>(sc), SCORE_SCALE).to_vector<float>();
    aie::vector<float, 32> S1 = aie::mul(aie::load_v<32>(sc + 32), SCORE_SCALE).to_vector<float>();
    const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
    S0 = aie::select(ninf, S0, keep0);
    S1 = aie::select(ninf, S1, keep1);
    const float mb = aie::reduce_max(aie::max(S0, S1));
    aie::accum<accfloat, 32> R0, R1;
    R0.from_vector(aie::sub(S0, mb));
    R1.from_vector(aie::sub(S1, mb));
    aie::store_v(out, R0.to_vector<bf16>());
    aie::store_v(out + 32, R1.to_vector<bf16>());
    return mb;
}

/// s = q k^T for one block of BLK keys, into s (bf16 [GROUP][BLK]): scaled
/// to base 2, the keys at or past `lim` at NEG_INF, relative to the max of
/// each row. The max goes to m_blk. q is MXINT8 in the store layout (qmx:
/// [GROUP][4 x 64 d], MX_UNIT_BYTES each).
/// The MX MMAC: for 32 keys (half jh) and 128 d (half m) the B operand is
/// load_tile_mx(). A = q d 128 m .. + 63 gives the score part of key j in lane
/// 2 j of accE; A = q d 128 m + 64 .. + 127 gives it in lane 2 j + 1 of accO.
/// score = accE[2 j] + accO[2 j + 1] (fp32 add).
/// Patch (attn_fused): the block with the last key (lim <= BLK) gets key lim - 1 from `k_new` (MX row).
/// Hand asm leaf (kernel/asm/gen_qk_asm.py): eo[g] = E, O (fp32 64 lanes) of the 32 key rows at k (half m at
/// + m HALF_BYTES) against q (qmx, [2 halves][GROUP][2 units of MX_UNIT_BYTES]). Needs GROUP 8, HEAD_DIM 256.
extern "C" void qk_half(const int8_t *k, const int8_t *q, float *eo);
static_assert(GROUP != 8 || (HEAD_DIM == 256 && HALF_BYTES == 8448 && MX_UNIT_BYTES == 72), "qk_half sizes");

template <bool Patch = false>
static __attribute__((noinline)) void attn_qk(const int8_t *__restrict qmx, KvRing &kv, bf16 *__restrict s,
                                              float *__restrict m_blk, int lim, const int8_t *__restrict k_new = nullptr) {
    alignas(aie::vector_decl_align) float sc[GROUP * BLK];
    int8_t *k = kv_acquire(kv);
    if constexpr (Patch)
        if (lim <= BLK)
            copy_row_mx(k + (lim - 1) * MX_POP_BYTES, k_new);
    if constexpr (GROUP == 8) {  // the asm leaf (q in the qk_half layout)
#pragma clang loop unroll(disable)
        for (int jh = 0; jh < 2; jh++) {
            // eo[g] = E, O of the 32 keys of jh (asm leaf kernel/asm/qk_asm.s); score = E[2 j] + O[2 j + 1]
            alignas(128) float eo[GROUP * 128];
            qk_half(k + 32 * jh * MX_POP_BYTES, qmx, eo);
#pragma unroll
            for (int g = 0; g < GROUP; g++) {
                const aie::vector<float, 64> E = aie::load_v<64>(eo + g * 128);
                const aie::vector<float, 64> O = aie::load_v<64>(eo + g * 128 + 64);
                aie::store_v(sc + g * BLK + 32 * jh, aie::add(aie::filter_even(E, 1), aie::filter_odd(O, 1)));
            }
        }
    } else {  // the general path (q in the store layout)
#pragma clang loop unroll(disable)
        for (int jh = 0; jh < 2; jh++) {
            v64accfloat accE[GROUP], accO[GROUP];
#pragma clang loop unroll(disable)
            for (int m = 0; m < 2; m++) {
                load_tile_mx(k + m * HALF_BYTES + 32 * jh * MX_POP_BYTES);
                staging_to_matrix_m64x64mxint8();
                fifo_state_t f;
#pragma unroll
                for (int g = 0; g < GROUP; g++) {
                    v128mxint8_ebs8_unaligned *restrict p =
                        (v128mxint8_ebs8_unaligned *)(qmx + (g * (HEAD_DIM / 64) + 2 * m) * MX_UNIT_BYTES);
                    addr_t cnt = 0;
                    fifo_ld_reset(p, f);
                    v128mxint8_ebs8 a = fifo_ld_pop_2d_byte(p, f, 0, 0, cnt, 0);
                    accE[g] = mac_conf(extract_v64mxint8_ebs8(a, 0), accE[g], m == 0);
                    accO[g] = mac_conf(extract_v64mxint8_ebs8(a, 1), accO[g], m == 0);
                }
            }
#pragma unroll
            for (int g = 0; g < GROUP; g++) {
                const aie::vector<float, 64> E = aie::accum<accfloat, 64>(accE[g]).to_vector<float>();
                const aie::vector<float, 64> O = aie::accum<accfloat, 64>(accO[g]).to_vector<float>();
                aie::store_v(sc + g * BLK + 32 * jh, aie::add(aie::filter_even(E, 1), aie::filter_odd(O, 1)));
            }
        }
    }
    kv_release(kv, k);
    const aie::mask<32> keep0 = aie::mask<32>::from_uint32(keep_bits(lim));      // keys 0 .. 31
    const aie::mask<32> keep1 = aie::mask<32>::from_uint32(keep_bits(lim - 32)); // keys 32 .. 63
#pragma clang loop unroll(disable)
    for (int g = 0; g < GROUP; g++)
        m_blk[g] = score_row(sc + g * BLK, s + g * BLK, keep0, keep1);
}

/// The online softmax for one block:
///   m' = max(m, block max)   the new max
///   c  = 2^(m - m')          the scale of the old y and l
///   p  = 2^(s - m')          the weights of this block, in bf16
///   l' = c l + sum p
/// s comes in as s - (block max) (score_row). p goes out over s. s_in and
/// s_out are the same buffer.
static inline __attribute__((always_inline)) void update_softmax(const bf16 *__restrict s_in, bf16 *__restrict s_out,
                                                                 const float *__restrict m_blk, float *__restrict m,
                                                                 float *__restrict c, float *__restrict l) {
    alignas(aie::vector_decl_align) float l_blk[GROUP];
    alignas(aie::vector_decl_align) float shift[GROUP]; // block max - m'

    aie::vector<float, GROUP> m_old = aie::load_v<GROUP>(m);
    aie::vector<float, GROUP> mb = aie::load_v<GROUP>(m_blk);
    aie::vector<float, GROUP> m_new = aie::max(m_old, mb);
    aie::vector<float, GROUP> c_vec = aie::exp2<float>(aie::sub(m_old, m_new));
    aie::store_v(c, c_vec);
    aie::store_v(m, m_new);
    aie::store_v(shift, aie::sub(mb, m_new));

#pragma clang loop min_iteration_count(GROUP)
    for (int r = 0; r < GROUP; r++) {
        aie::accum<accfloat, 32> A0, A1;
        A0.from_vector(aie::load_v<32>(s_in + r * BLK));
        A1.from_vector(aie::load_v<32>(s_in + r * BLK + 32));
        // exp2 to fp32, then to bf16: the bf16-output exp2 has an error of
        // approximately 1e-2.
        aie::accum<accfloat, 32> E0, E1;
        E0.from_vector(aie::exp2<float>(aie::add(A0.to_vector<float>(), shift[r])));
        E1.from_vector(aie::exp2<float>(aie::add(A1.to_vector<float>(), shift[r])));
        aie::vector<bf16, 32> P0 = E0.to_vector<bf16>();
        aie::vector<bf16, 32> P1 = E1.to_vector<bf16>();
        aie::store_v(s_out + r * BLK, P0);
        aie::store_v(s_out + r * BLK + 32, P1);
        aie::accum<accfloat, 32> P_sum;
        P_sum.from_vector(P0);
        P_sum = aie::add(P_sum, P1);
        l_blk[r] = aie::reduce_add(P_sum.to_vector<float>());
    }
    aie::store_v(l, aie::add(aie::mul(aie::load_v<GROUP>(l), c_vec).to_vector<float>(), aie::load_v<GROUP>(l_blk)));
}

/// Set E = 0 in the V block in L1 for the rows of the keys at or past `v_lim`: their values become finite
/// (below the fp32 range: 0 after the MMAC). They are old cache data: p = 0 times a NaN (E = 255) is NaN.
static __attribute__((noinline)) void zero_stale_v(int8_t *v, int v_lim) {
    for (int r = v_lim; r < BLK; r++)
#pragma unroll
        for (int b = 0; b < HEAD_DIM / MX_BLOCK; b++)
            v[(b >> 2) * HALF_BYTES + r * MX_POP_BYTES + (b & 3) * MX_BLOCK_BYTES] = 0;
}

/// Hand asm leaf (kernel/asm/gen_fv_asm.py): t[g][64] = p[g][0..63] V^T for one d tile; v = the half m of the block
/// (64 key rows of 132 B), eye = identity rows 32 ih ... (33 x 66 B pairs). Needs GROUP 8 and BLK 64.
extern "C" void fv_tile(const int8_t *v, const int8_t *eye, const bf16 *p, float *t);
static_assert(GROUP != 8 || BLK == 64, "fv_tile: 8 groups of 64 keys");

/// y = c y + p v for one block (first: y = p v), one d tile T (64 d) at a time.
/// Tile T = 2 m + ih: lane 2 t of the tile is d = 128 m + 32 ih + t, lane
/// 2 t + 1 is d + 64 (gate_out_x puts them in order). For each tile and key half jh:
///   1. the MX V tile (32 keys x 128 d) into the matrix register;
///   2. identity rows 32 ih + i (i < 32): lane 2 j = V[key j][128 m + 32 ih + i],
///      lane 2 j + 1 = the same + 64 d; in bf16 (exact), unzipped, as staging row i;
///   3. that V^T into the matrix register; acc += p[keys of jh] V^T (bf16 MMAC).
/// y_in and y are the same buffer.
/// Patch (attn_fused): the block with the last key (v_lim <= BLK) gets row v_lim - 1 from `v_new` (MX row).
template <bool Patch = false>
static __attribute__((noinline)) void attn_fv(const float *__restrict y_in, float *__restrict y,
                                              const bf16 *__restrict p_buf, const int8_t *eye,
                                              const float *__restrict c, KvRing &kv, bool first, int v_lim,
                                              const int8_t *__restrict v_new = nullptr) {
    int8_t *v = kv_acquire(kv);
    if constexpr (Patch)
        if (v_lim <= BLK)
            copy_row_mx(v + (v_lim - 1) * MX_POP_BYTES, v_new);
    // Only the block with the last key has stale keys.
    if (v_lim < BLK)
        zero_stale_v(v, v_lim);
    if constexpr (GROUP == 8) {  // the asm leaf
#pragma clang loop unroll(disable)
        for (int T = 0; T < HEAD_DIM / 64; T++) {
            const int m = T >> 1, ih = T & 1;
            // t[g] = p[g] V^T for this tile (asm leaf kernel/asm/fv_asm.s: both key halves).
            alignas(64) float t[GROUP * 64];
            fv_tile(v + m * HALF_BYTES, eye + 32 * ih * 2 * MX_BLOCK_BYTES, p_buf, t);
            // y of tile T. The first block copies: 0 times an old NaN is NaN.
#pragma unroll
            for (int g = 0; g < GROUP; g++) {
                const int at = (T * GROUP + g) * 64;
                const aie::vector<float, 64> tv = aie::load_v<64>(t + g * 64);
                if (first) {
                    aie::store_v(y + at, tv);
                } else {
                    aie::accum<accfloat, 64> A;
                    A.from_vector(tv);
                    aie::store_v(y + at, aie::mac(A, aie::load_v<64>(y_in + at), c[g]).to_vector<float>());
                }
            }
        }
    } else {  // the general path
#pragma clang loop unroll(disable)
        for (int T = 0; T < HEAD_DIM / 64; T++) {
            const int m = T >> 1, ih = T & 1;
            v64accfloat acc[GROUP];
#pragma clang loop unroll(disable)
            for (int jh = 0; jh < 2; jh++) {
                load_tile_mx(v + m * HALF_BYTES + 32 * jh * MX_POP_BYTES);
                staging_to_matrix_m64x64mxint8();
                fifo_state_t f;
#pragma unroll
                for (int i = 0; i < 32; i += 2) {
                    v128mxint8_ebs32_unaligned *restrict p =
                        (v128mxint8_ebs32_unaligned *)(eye + (32 * ih + i) * 2 * MX_BLOCK_BYTES);
                    addr_t cnt = 0;
                    fifo_ld_reset(p, f);
                    v128mxint8 a = fifo_ld_pop_2d_byte(p, f, 0, 0, cnt, 0);
#pragma unroll
                    for (int u = 0; u < 2; u++) {
                        const v64accfloat t = mac_conf(extract_v64mxint8(a, u), v64accfloat{}, 1);
                        const aie::vector<bf16, 64> b = aie::accum<accfloat, 64>(t).to_vector<bf16>();
                        const auto [lo, hi] = aie::interleave_unzip(b.extract<32>(0), b.extract<32>(1), 1);
                        insert_staging(aie::concat(lo, hi), i + u);
                    }
                }
                staging_to_matrix_m32x64bfloat16();
#pragma unroll
                for (int g = 0; g < GROUP; g++)
                    acc[g] = mac_conf(*(const v32bfloat16 *)(p_buf + g * BLK + 32 * jh), acc[g], jh == 0);
            }
            // y of tile T. The first block copies: 0 times an old NaN is NaN.
#pragma unroll
            for (int g = 0; g < GROUP; g++) {
                const int at = (T * GROUP + g) * 64;
                const aie::accum<accfloat, 64> A(acc[g]);
                if (first)
                    aie::store_v(y + at, A.to_vector<float>());
                else
                    aie::store_v(y + at, aie::mac(A, aie::load_v<64>(y_in + at), c[g]).to_vector<float>());
            }
        }
    }
    kv_release(kv, v);
}

} // namespace attn_core
