//===- attn_core.hpp - Qwen3.6 attention: the per-block math -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The 8-row attention (the 8 q heads of one kv head, one token): QK on the
// MMAC, the online softmax in base 2, PV with V transposed on the MMAC.
// The merge of two partials and the sigmoid-gated finalize are in attn_core_x.hpp.
//
// The programs of attn_fused use this file. Before you include it,
// include the params header of the program and set the alias:
//   namespace params = <program>;
// The params header must have these numbers: HEAD_DIM, GROUP, BLK, Y_M,
// Y_L, IMAGE_ELEMS, SCORE_SCALE, NEG_INF and PP_IDX_KV.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>
#include <stdint.h>

namespace attn_core {
using namespace params;
using bf16 = bfloat16;

static_assert((GROUP & (GROUP - 1)) == 0, "GROUP must be a power of 2");
static_assert(IMAGE_ELEMS == BLK * 32, "a matrix image is BLK x 32 bf16");

/// The K / V block pair of a core. K always goes into one buffer and V into
/// the other. pp[PP_IDX_KV] is the buffer of the next block. prod and cons
/// are the lock values of the pair.
struct KvRing {
    bf16 *buf[2];
    int32_t *pp;
    int32_t prod, cons;
};

/// Wait for the next block. Returns its buffer.
static inline __attribute__((always_inline)) bf16 *kv_acquire(KvRing &kv) {
    const int i = kv.pp[PP_IDX_KV];
    kv.pp[PP_IDX_KV] = i ^ 1;
    acquire_greater_equal(kv.buf[i], kv.cons, 1);
    return kv.buf[i];
}

/// Give the block back to the DMA.
static inline __attribute__((always_inline)) void kv_release(KvRing &kv, bf16 *blk) {
    release(blk, kv.prod, 1);
}

/// The mask of 32 keys: bit k is 1 for key k < n. A scalar shift (Peano
/// crashes on a vector compare against a broadcast scalar, selectVADDInt).
static_assert(BLK == 64, "a block is two vectors of 32 keys");
static inline __attribute__((always_inline)) uint32_t keep_bits(int n) {
    return n <= 0 ? 0u : n >= 32 ? ~0u : (1u << n) - 1u;
}

/// Matrix image i of a block: BLK x 32 bf16, back to back.
/// K: image db = d 32 db ..; V: image 2 dt + jh = d tile dt, keys 32 jh ..
static inline __attribute__((always_inline)) bf16 *image(bf16 *blk, int i) {
    return blk + i * IMAGE_ELEMS;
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

/// The 32 x 32 identity matrix that transpose_v() multiplies by.
static inline void make_eye(bf16 *eye) {
    for (int r = 0; r < 32; r++) {
        aie::store_v(eye + r * 32, aie::zeros<bf16, 32>());
        eye[r * 32 + r] = bf16(1.0f);
    }
}

/// One row of s, from its MMAC accumulator: scale to base 2, mask, take the
/// max of the row, and store s - max in bf16. Returns the max.
///
/// bf16 keeps 8 bits of mantissa. As s - max, each value is <= 0, and the
/// values near the max (the large softmax weights) are near 0, where the
/// bf16 steps are smallest. The max stays fp32 (m_blk).
template <bool Mask>
static inline __attribute__((always_inline)) float score_row(v64accfloat acc, bf16 *__restrict out,
                                                             aie::mask<32> keep0, aie::mask<32> keep1) {
    const aie::vector<float, 64> S = aie::accum<accfloat, 64>(acc).to_vector<float>();
    aie::vector<float, 32> S0 = aie::mul(S.extract<32>(0), SCORE_SCALE).to_vector<float>();
    aie::vector<float, 32> S1 = aie::mul(S.extract<32>(1), SCORE_SCALE).to_vector<float>();
    if constexpr (Mask) {
        const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(NEG_INF);
        S0 = aie::select(ninf, S0, keep0);
        S1 = aie::select(ninf, S1, keep1);
    }
    const float mb = aie::reduce_max(aie::max(S0, S1));
    aie::accum<accfloat, 32> R0, R1;
    R0.from_vector(aie::sub(S0, mb));
    R1.from_vector(aie::sub(S1, mb));
    aie::store_v(out, R0.to_vector<bf16>());
    aie::store_v(out + 32, R1.to_vector<bf16>());
    return mb;
}

/// Put the key row `row` (HEAD_DIM bf16, the new key of the token) at key r of a K block in L1: image db
/// (d 32 db ..) is [BLK keys][32 d]. For attn_fused: the row is not in DDR yet when the block is read.
static inline __attribute__((always_inline)) void patch_k_row(bf16 *k, const bf16 *__restrict row, int r) {
#pragma unroll
    for (int db = 0; db < HEAD_DIM / 32; db++)
        aie::store_v(image(k, db) + r * 32, aie::load_v<32>(row + db * 32));
}

/// The same for a V block: image 2 dt + jh (d 64 dt .., keys 32 jh ..) is [2 hh][32 keys][32 d].
static inline __attribute__((always_inline)) void patch_v_row(bf16 *v, const bf16 *__restrict row, int r) {
    const int jh = r >> 5, kk = r & 31;
#pragma unroll
    for (int dt = 0; dt < HEAD_DIM / 64; dt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
            aie::store_v(image(v, 2 * dt + jh) + (hh * 32 + kk) * 32, aie::load_v<32>(row + dt * 64 + hh * 32));
}

/// s = q k^T for one block of BLK keys, into s (bf16 [GROUP][BLK]): scaled
/// to base 2, the keys at or past `lim` at NEG_INF, relative to the max of
/// each row. The max goes to m_blk.
/// Patch (attn_fused): the block with the last key (lim <= BLK) gets key lim - 1 from `k_new`.
template <bool Patch = false>
static __attribute__((noinline)) void attn_qk(const bf16 *__restrict q, KvRing &kv, bf16 *__restrict s,
                                              float *__restrict m_blk, int lim, const bf16 *__restrict k_new = nullptr) {
    // 1. The MMAC, over d in HEAD_DIM / 32 steps. K image db (K[BLK keys][32
    //    d]) is the B operand. Row r of q (the same 32 d) is the A operand of
    //    row r. The next image goes into the staging register while the
    //    MMAC uses this one. The block goes back when its last image is in
    //    the matrix register.
    v64accfloat acc[GROUP];
    bf16 *k = kv_acquire(kv);
    if constexpr (Patch)
        if (lim <= BLK)
            patch_k_row(k, k_new, lim - 1);
    load_staging((v64bfloat16 *)image(k, 0));
    // Not unrolled: the unrolled code does not fit in program memory.
#pragma clang loop unroll(disable)
    for (int db = 0; db < HEAD_DIM / 32; db++) {
        staging_to_matrix_m32x64bfloat16();
        if (db + 1 < HEAD_DIM / 32)
            load_staging((v64bfloat16 *)image(k, db + 1));
        else
            kv_release(kv, k);
        const bf16 *__restrict pQ1 = q + db * 32;
#pragma unroll
        for (int r = 0; r < GROUP; r++) {
            // db == 0: the accumulator starts from zero.
            acc[r] = mac_conf(*(const v32bfloat16 *)pQ1, acc[r], db == 0);
            pQ1 += HEAD_DIM;
        }
    }

    // 2. Each row from its accumulator (score_row). The fp32 scores do not
    //    go to memory. All rows are the same token: one limit.
    const aie::mask<32> keep0 = aie::mask<32>::from_uint32(keep_bits(lim));      // keys 0 .. 31
    const aie::mask<32> keep1 = aie::mask<32>::from_uint32(keep_bits(lim - 32)); // keys 32 .. 63
#pragma unroll
    for (int r = 0; r < GROUP; r++)
        m_blk[r] = score_row<true>(acc[r], s + r * BLK, keep0, keep1);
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

/// The V image in the matrix register, transposed on the MMAC into t. Row
/// r of the identity picks column r: t[r] is (V[j][r], j < 32 | V[j][32 +
/// r], j < 32). As row r of a staging image (insert_vt), the d order of the
/// product becomes (0, 32, 1, 33, ...); gate_out_x() puts it back.
static inline __attribute__((always_inline)) void transpose_v(v64accfloat *t, const bf16 *__restrict eye) {
#pragma unroll
    for (int r = 0; r < 32; r++)
        t[r] = mac_conf(*(const v32bfloat16 *)(eye + r * 32), t[r], 1);
}

/// A transpose from transpose_v() into the staging register: t[r], in bf16,
/// becomes staging row r. V^T does not go through L1.
static inline __attribute__((always_inline)) void insert_vt(const v64accfloat *t) {
#pragma unroll
    for (int r = 0; r < 32; r++)
        insert_staging(aie::accum<accfloat, 64>(t[r]).to_vector<bf16>(), r);
}

/// Set to zero, in the V block in L1, the rows of the keys at or past
/// `v_lim`. They are old cache data: p = 0 times a NaN is NaN. The images
/// are [2 h][32 keys][32 d]. Image (dt, jh) has keys 32 jh .. 32 jh + 31.
static __attribute__((noinline)) void zero_stale_v(bf16 *v, int v_lim) {
    const aie::vector<bf16, 32> zero = aie::zeros<bf16, 32>();
    // One key a trip: its 2 h rows in the HEAD_DIM / 64 images of its half jh (8 stores, no inner loop).
    for (int jh = 0; jh < 2; jh++) {
        int lim = v_lim - 32 * jh; // the first stale key of the half, 0 .. 32
        lim = lim < 0 ? 0 : (lim > 32 ? 32 : lim);
        bf16 *row = image(v, jh) + lim * 32;
        for (int j = lim; j < 32; j++) {
#pragma unroll
            for (int dt = 0; dt < HEAD_DIM / 64; dt++) {
                aie::store_v(row + 2 * dt * IMAGE_ELEMS, zero);
                aie::store_v(row + 2 * dt * IMAGE_ELEMS + 32 * 32, zero);
            }
            row += 32;
        }
    }
}

/// y = c y + tmp for the block (First: y = tmp), 32 values a trip. Trip i
/// is d tile i / (2 GROUP), row (i / 2) mod GROUP, half i mod 2.
template <bool First>
static __attribute__((noinline)) void join_y(const float *tmp, const float *__restrict y_in, float *__restrict y,
                                             const float *__restrict c) {
    constexpr int TRIPS = (HEAD_DIM / 64) * GROUP * 2;
#pragma clang loop min_iteration_count(TRIPS)
    for (int i = 0; i < TRIPS; i++) {
        const float *t = tmp + i * 32;
        if constexpr (First) {
            aie::store_v(y + i * 32, aie::load_v<32>(t));
        } else {
            aie::accum<accfloat, 32> T;
            T.from_vector(aie::load_v<32>(t));
            aie::store_v(y + i * 32,
                         aie::mac(T, aie::load_v<32>(y_in + i * 32), c[(i >> 1) & (GROUP - 1)]).to_vector<float>());
        }
    }
}

/// y = c y + p v for one block, one d tile (64 d) at a time. V image (dt, 0)
/// has keys 0..31 and image (dt, 1) keys 32..63. For each d tile:
///   1. transpose its two V images on the MMAC;
///   2. acc = p[keys 0..31] V^T(image 0) + p[keys 32..63] V^T(image 1);
///   3. acc to L1, in V images 0 and 1 (they are free);
/// then for the block: 4. y = acc on the first block, else y = c y + acc
/// (join_y). The staging register gets the next matrix while the MMAC works.
/// y_in and y are the same buffer.
/// Patch (attn_fused): the block with the last key (v_lim <= BLK) gets row v_lim - 1 from `v_new`.
template <bool Patch = false>
static __attribute__((noinline)) void attn_fv(const float *__restrict y_in, float *__restrict y,
                                              const bf16 *__restrict p_buf, const bf16 *eye,
                                              const float *__restrict c, KvRing &kv, bool first, int v_lim,
                                              const bf16 *__restrict v_new = nullptr) {
    bf16 *v = kv_acquire(kv);
    if constexpr (Patch)
        if (v_lim <= BLK)
            patch_v_row(v, v_new, v_lim - 1);
    // Only the block with the last key has stale keys.
    if (v_lim < BLK)
        zero_stale_v(v, v_lim);
    load_staging((v64bfloat16 *)image(v, 0));
    // Not unrolled: the unrolled code does not fit in program memory.
#pragma clang loop unroll(disable)
    for (int dt = 0; dt < HEAD_DIM / 64; dt++) {
        bf16 *v1 = image(v, 2 * dt + 1); // keys 32 .. 63

        // 1. V image (dt, 0) into the matrix register, (dt, 1) to staging;
        //    (dt, 0) transposed into t0. Then V image (dt, 1) into the
        //    matrix register, V^T (dt, 0) into staging; (dt, 1) into t1.
        v64accfloat t0[32], t1[32];
        staging_to_matrix_m32x64bfloat16();
        load_staging((v64bfloat16 *)v1);
        transpose_v(t0, eye);
        staging_to_matrix_m32x64bfloat16();
        insert_vt(t0);
        transpose_v(t1, eye);

        // 2. acc = p V^T: keys 0..31 (mac_conf 1: from zero), then keys
        //    32..63 (mac_conf 0).
        v64accfloat acc[GROUP];
        staging_to_matrix_m32x64bfloat16();
        insert_vt(t1);
        const bf16 *__restrict pP1 = p_buf;
#pragma unroll
        for (int r = 0; r < GROUP; r++) {
            acc[r] = mac_conf(*(const v32bfloat16 *)pP1, acc[r], 1);
            pP1 += BLK;
        }
        staging_to_matrix_m32x64bfloat16();
        if (dt + 1 < HEAD_DIM / 64)
            load_staging((v64bfloat16 *)image(v, 2 * dt + 2));
        pP1 = p_buf + 32;
#pragma unroll
        for (int r = 0; r < GROUP; r++) {
            acc[r] = mac_conf(*(const v32bfloat16 *)pP1, acc[r], 0);
            pP1 += BLK;
        }

        // 3. p v of this d tile to L1, at dt GROUP 64 floats of image 0.
        float *tmp = (float *)image(v, 0) + dt * GROUP * 64;
#pragma unroll
        for (int r = 0; r < GROUP; r++)
            aie::store_v(tmp + r * 64, aie::accum<accfloat, 64>(acc[r]).to_vector<float>());
    }

    // 4. Join y. The first block copies: 0 times an old NaN is NaN.
    const float *tmp0 = (const float *)image(v, 0);
    if (first)
        join_y<true>(tmp0, y_in, y, c);
    else
        join_y<false>(tmp0, y_in, y, c);
    kv_release(kv, v);
}

} // namespace attn_core
