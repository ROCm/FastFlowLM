//===- attn_core.hpp - Qwen3.6 attention: the per-block math -----*- C++ -*-===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// The 8-row (one token's 8 q heads of one kv head) attention of
// FLM_Xclbin_AIE4/qwen3_6_moe/gated_attention/kernels/attn.cc (2026-10-16
// version), unchanged: QK on the MMAC, the online softmax in base 2, PV with
// V transposed on the MMAC, the sigmoid-gated finalize. Its comments explain
// the choices. The including kernel defines ATTN_LK_KV_PROD / ATTN_LK_KV_CONS
// (its K / V block locks) before including this.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <aie_api/aie.hpp>

typedef bfloat16 bf16;

#define GA_HEAD_DIM 256
#define GA_GROUP 8
#define GA_BLK 64
// a partial: y fp32 [4 d tiles][8 rows][64], then its row max m[8], row sum l[8]
#define GA_Y_M 2048
#define GA_Y_L 2056
#define GA_SUB 8   // blocks summed from zero before they join the main partial

static __attribute__((noinline)) void
_attn_qk(const bf16 *__restrict q, bf16 *kv_ping, bf16 *kv_pong,
         bf16 *__restrict s, float *__restrict m_blk, int lim);
static inline __attribute__((always_inline)) void
update_softmax(const bf16 *__restrict s_in, bf16 *__restrict s_out,
               const float *__restrict m_blk, float *__restrict m,
               float *__restrict c, float *__restrict l);
static __attribute__((noinline)) void
attn_fv(const float *__restrict y_in, float *__restrict y,
        const bf16 *__restrict p_buf, const bf16 *eye,
        const float *__restrict c, bf16 *kv_ping, bf16 *kv_pong, bool first,
        int v_lim);
static inline __attribute__((always_inline)) void
transpose_v(v64accfloat *t, const bf16 *__restrict eye);
static inline __attribute__((always_inline)) void
insert_vt(const v64accfloat *t);
static __attribute__((noinline)) void zero_stale_v(bf16 *v, int v_lim);
template <bool First>
static __attribute__((noinline)) void
join_y(const float *tmp, const float *__restrict y_in, float *__restrict y,
       const float *__restrict c);
static __attribute__((noinline)) void
scale_div_gate(const bf16 *__restrict g_in, bf16 *__restrict g,
               const float *__restrict y, const float *__restrict l);
template <unsigned N>
static inline __attribute__((always_inline)) aie::vector<float, N>
recip(aie::vector<float, N> d);

// log2(e) / sqrt(256): the score scale, so that the softmax runs in base 2.
static constexpr float kScoreScale = 0.0901684400555602f;
static constexpr float kNegInf = -1.0e30f;

// Which buffer of the K / V pair comes next (K always lands in one, V in the
// other); DM is reloaded with every launch, so it starts at false.
static bool is_kv_ping = false;

// Key index of each lane, for the masks.
alignas(aie::vector_decl_align) static const int32 kIota32[32] = {
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

static inline __attribute__((always_inline)) bf16 *
kv_acquire(bf16 *kv_ping, bf16 *kv_pong) {
    is_kv_ping = !is_kv_ping;
    bf16 *kv = is_kv_ping ? kv_ping : kv_pong;
    acquire_greater_equal(48 + ATTN_LK_KV_CONS, 1);
    return kv;
}

static inline __attribute__((always_inline)) void kv_release() {
    release(48 + ATTN_LK_KV_PROD, 1);
}

/// Matrix image i of a block: 64 x 32 bf16 = 2048 elements, back to back.
/// K: image db = d 32 db ..; V: image 2 dt + jh = d tile dt, keys 32 jh ..
static inline __attribute__((always_inline)) bf16 *image(bf16 *blk, int i) {
    return blk + i * 2048;
}

/// y, m, l (a partial) merged with the partial `py`: the larger max wins,
/// each side scaled by 2^(its max - new max). An empty side (m = -1e30,
/// l = 0, y = 0) adds nothing. The AIE4's fp32 adds lose ~2^-12 each, biased,
/// so summing many blocks one join at a time drifts; partials of GA_SUB
/// blocks merged here drift GA_SUB times less. y_in and y are the same buffer,
/// passed twice so that the loop pipelines (as join_y).
static __attribute__((noinline)) void merge_partial(const float *__restrict y_in, float *__restrict y, float *m, float *l,
                                                   const float *__restrict py) {
    alignas(aie::vector_decl_align) float a[GA_GROUP];
    alignas(aie::vector_decl_align) float b[GA_GROUP];
    const aie::vector<float, GA_GROUP> m0 = aie::load_v<GA_GROUP>(m), m1 = aie::load_v<GA_GROUP>(py + GA_Y_M);
    const aie::vector<float, GA_GROUP> mx = aie::max(m0, m1);
    const aie::vector<float, GA_GROUP> av = aie::exp2<float>(aie::sub(m0, mx));
    const aie::vector<float, GA_GROUP> bv = aie::exp2<float>(aie::sub(m1, mx));
    aie::store_v(a, av);
    aie::store_v(b, bv);
    aie::store_v(m, mx);
    aie::accum<accfloat, GA_GROUP> L = aie::mul(aie::load_v<GA_GROUP>(l), av);
    L = aie::mac(L, aie::load_v<GA_GROUP>(py + GA_Y_L), bv);
    aie::store_v(l, L.to_vector<float>());
    for (int i = 0; i < GA_Y_M / 32; i++)
    chess_prepare_for_pipelining chess_loop_range(GA_Y_M / 32, GA_Y_M / 32) {
        aie::accum<accfloat, 32> T = aie::mul(aie::load_v<32>(y_in + i * 32), a[(i >> 1) & 7]);
        T = aie::mac(T, aie::load_v<32>(py + i * 32), b[(i >> 1) & 7]);
        aie::store_v(y + i * 32, T.to_vector<float>());
    }
}

/// An empty partial: y = 0, m = -1e30, l = 0.
static inline void clear_partial(float *y) {
    for (int i = 0; i < GA_Y_M / 32; i++)
        aie::store_v(y + i * 32, aie::zeros<float, 32>());
    aie::store_v(y + GA_Y_M, aie::broadcast<float, GA_GROUP>(kNegInf));
    aie::store_v(y + GA_Y_L, aie::zeros<float, GA_GROUP>());
}

/// The identity matrix transpose_v() multiplies by.
static inline void make_eye(bf16 *eye) {
    for (int r = 0; r < 32; r++) {
        aie::store_v(eye + r * 32, aie::zeros<bf16, 32>());
        eye[r * 32 + r] = bf16(1.0f);
    }
}

/// One row of s, straight from its MMAC accumulator: scale to base 2, mask
/// if asked, take the row's max, and store s - max in bf16.  Returns the max.
///
/// The trick: bf16 keeps 8 bits of mantissa, so it rounds big numbers
/// coarsely.  Stored as s - max, every value is <= 0 and the ones that
/// matter -- near the max, whose 2^x are the big softmax weights -- sit near
/// 0, where bf16's steps are finest.  Far-below-max values round coarsely,
/// but their 2^x is tiny anyway.  The max itself stays fp32 (m_blk).
template <bool Mask>
static inline __attribute__((always_inline)) float
score_row(v64accfloat acc, bf16 *__restrict out, aie::mask<32> keep0,
          aie::mask<32> keep1) {
    const aie::vector<float, 64> S = aie::accum<accfloat, 64>(acc).to_vector<float>();
    aie::vector<float, 32> S0 = aie::mul(S.extract<32>(0), kScoreScale).to_vector<float>();
    aie::vector<float, 32> S1 = aie::mul(S.extract<32>(1), kScoreScale).to_vector<float>();
    if constexpr (Mask) {
        const aie::vector<float, 32> ninf = aie::broadcast<float, 32>(kNegInf);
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

/// s = q k^T for one 64-key block (AIE2P: the attn_qk core), into s (bf16
/// [8][64]): scaled to base 2, masked keys at -inf, stored relative to each
/// row's max, which goes to m_blk.
static __attribute__((noinline)) void
_attn_qk(const bf16 *__restrict q, bf16 *kv_ping, bf16 *kv_pong,
         bf16 *__restrict s, float *__restrict m_blk, int lim) {
    // 1. The MMAC, over d in 8 steps of 32 (GA_HEAD_DIM / 32 K images).  K
    //    image db is K[64 keys][32 d] for d = 32 db .. 32 db + 31: the B
    //    operand.  Row r of q, the same 32 d, is the A operand of row r.  The
    //    next image goes into the staging register while the MMAC works on
    //    this one.  The block is given back as soon as its last image is in
    //    the matrix register, so the mem tile can start the next K block.
    v64accfloat acc[GA_GROUP];
    bf16 *k = kv_acquire(kv_ping, kv_pong);
    load_staging((v64bfloat16 *)image(k, 0));
    #pragma unroll
    for (int db = 0; db < GA_HEAD_DIM / 32; db++) {
        staging_to_matrix_m32x64bfloat16();
        if (db + 1 < GA_HEAD_DIM / 32)
            load_staging((v64bfloat16 *)image(k, db + 1));
        else
            kv_release();
        const bf16 *__restrict pQ1 = q + db * 32;
        #pragma unroll
        for (int r = 0; r < GA_GROUP; r++) {
            // db == 0: start the accumulator from zero.
            acc[r] = mac_conf(*(const v32bfloat16 *)pQ1, acc[r], db == 0);
            pQ1 += GA_HEAD_DIM;
        }
    }

    // 2. Each row from its accumulator: score_row() scales, masks where
    //    needed, takes the max, and stores s - max.  The fp32 scores never go
    //    to memory.  All 8 rows are the same token, so they share one limit.
    const aie::vector<int32, 32> iota = aie::load_v<32>(kIota32);
    const aie::mask<32> keep0 = aie::lt(iota, lim);        // keys 0 .. 31
    const aie::mask<32> keep1 = aie::lt(iota, lim - 32);   // keys 32 .. 63
    // Always masked (a full block keeps every lane): one unrolled copy of
    // the 8 rows instead of two keeps the program in its 16 KiB PM bank.
    #pragma unroll
    for (int r = 0; r < GA_GROUP; r++)
        m_blk[r] = score_row<true>(acc[r], s + r * GA_BLK, keep0, keep1);
}

/// The online softmax for one block (AIE2P: update() and calculate_l()):
///   m' = max(m, block max)   the new running max
///   c  = 2^(m - m')          how much the old y and l shrink
///   p  = 2^(s - m')          this block's weights, rounded to bf16
///   l' = c l + sum p         summed as the MMAC will see p (bf16)
/// s comes in as s - (block max) (see score_row), so
///   p = 2^(s_rel + block max - m'), and block max - m' <= 0 is one number
///   per row: `shift`.
/// p goes out over s.  s_in and s_out are the same buffer, passed twice so
/// that chess may reorder: each row is read before it is written, in the
/// same trip.
static inline __attribute__((always_inline)) void
update_softmax(const bf16 *__restrict s_in, bf16 *__restrict s_out,
               const float *__restrict m_blk, float *__restrict m,
               float *__restrict c, float *__restrict l) {
    alignas(aie::vector_decl_align) float l_blk[GA_GROUP];
    alignas(aie::vector_decl_align) float shift[GA_GROUP];   // block max - m'

    aie::vector<float, GA_GROUP> m_old = aie::load_v<GA_GROUP>(m);
    aie::vector<float, GA_GROUP> mb = aie::load_v<GA_GROUP>(m_blk);
    aie::vector<float, GA_GROUP> m_new = aie::max(m_old, mb);
    aie::vector<float, GA_GROUP> c_vec = aie::exp2<float>(aie::sub(m_old, m_new));
    aie::store_v(c, c_vec);
    aie::store_v(m, m_new);
    aie::store_v(shift, aie::sub(mb, m_new));

    for (int r = 0; r < GA_GROUP; r++)
    chess_prepare_for_pipelining {
        // s_rel back to fp32 (exact: bf16 -> fp32 only adds zero bits).
        aie::accum<accfloat, 32> A0, A1;
        A0.from_vector(aie::load_v<32>(s_in + r * GA_BLK));
        A1.from_vector(aie::load_v<32>(s_in + r * GA_BLK + 32));
        // exp2 to fp32, then rounded: the bf16-output exp2 is ~1e-2 off,
        // which shows once many keys share the weight.
        aie::accum<accfloat, 32> E0, E1;
        E0.from_vector(aie::exp2<float>(aie::add(A0.to_vector<float>(), shift[r])));
        E1.from_vector(aie::exp2<float>(aie::add(A1.to_vector<float>(), shift[r])));
        aie::vector<bf16, 32> P0 = E0.to_vector<bf16>();
        aie::vector<bf16, 32> P1 = E1.to_vector<bf16>();
        aie::store_v(s_out + r * GA_BLK, P0);
        aie::store_v(s_out + r * GA_BLK + 32, P1);
        aie::accum<accfloat, 32> P_sum;
        P_sum.from_vector(P0);
        P_sum = aie::add(P_sum, P1);
        l_blk[r] = aie::reduce_add(P_sum.to_vector<float>());
    }
    aie::store_v(l, aie::add(aie::mul(aie::load_v<GA_GROUP>(l), c_vec).to_vector<float>(),
                             aie::load_v<GA_GROUP>(l_blk)));
}

/// y = c y + p v for one block (AIE2P: attn_fv), one d tile (64 d) at a time,
/// GA_HEAD_DIM / 64 = 4 of them.  For d tile dt, V image (dt, 0) holds keys
/// 0..31 and image (dt, 1) keys 32..63, each V[2 h][32 keys][32 d].  Per d
/// tile:
///   1. transpose its two V images on the MMAC;
///   2. acc = p[keys 0..31] V^T(image 0) + p[keys 32..63] V^T(image 1);
///   3. acc out to L1, in V image (dt, 1);
/// then once for the block: 4. y = acc on the first block, else
/// y = c y + acc on the vector unit (join_y).
///
/// The staging register (the matrix register's next value) is filled four
/// times a d tile, and each fill overlaps the MMAC work on the matrix before
/// it:
///   V (dt, 0)     loaded from L1        (during the last d tile's PV)
///   V (dt, 1)     loaded from L1        while V (dt, 0) is transposed
///   V^T (dt, 0)   moved from registers  while V (dt, 1) is transposed
///   V^T (dt, 1)   moved from registers  during PV keys 0..31
/// A transpose comes out of the MMAC in accumulators; insert_staging() moves
/// each row from a vector register straight into the staging register (one
/// VMOV a row, beside the bf16 conversion), so V^T never goes to L1 and back:
/// that was 32 stores and 32 loads an image, the stores with nothing beside
/// them.
///
/// y_in and y are the same buffer, passed twice so that chess may reorder:
/// each row of y is read before it is written, in the same d tile.  With one
/// pointer, chess kept every row's store ahead of the next row's load and
/// ran the 8 rows of step 3 one at a time, ~20 cycles a row.
static __attribute__((noinline)) void
attn_fv(const float *__restrict y_in, float *__restrict y,
        const bf16 *__restrict p_buf, const bf16 *eye,
        const float *__restrict c, bf16 *kv_ping, bf16 *kv_pong, bool first,
        int v_lim) {
    bf16 *v = kv_acquire(kv_ping, kv_pong);
    // Only the block holding the last key has stale keys.  Handled here, out
    // of the d tile loop, so the loop has no branch in it (see insert_vt).
    if (v_lim < GA_BLK)
        zero_stale_v(v, v_lim);
    load_staging((v64bfloat16 *)image(v, 0));
    #pragma unroll
    for (int dt = 0; dt < GA_HEAD_DIM / 64; dt++) {
        bf16 *v1 = image(v, 2 * dt + 1);   // keys 32 .. 63

        // 1. V image (dt, 0) into the matrix register, (dt, 1) to staging;
        //    (dt, 0) transposed into t0.
        v64accfloat t0[32], t1[32];
        staging_to_matrix_m32x64bfloat16();
        load_staging((v64bfloat16 *)v1);
        transpose_v(t0, eye);

        //    V image (dt, 1) into the matrix register, V^T (dt, 0) from t0
        //    into staging; (dt, 1) transposed into t1.
        staging_to_matrix_m32x64bfloat16();
        insert_vt(t0);
        transpose_v(t1, eye);

        // 2. acc = p V^T: keys 0..31 (mac_conf 1: from zero), then keys
        //    32..63 added on (mac_conf 0).  Between them, V^T (dt, 1) from
        //    t1 into staging, then the next V image, unless this was the last
        //    d tile.
        v64accfloat acc[GA_GROUP];
        staging_to_matrix_m32x64bfloat16();
        insert_vt(t1);
        const bf16 *__restrict pP1 = p_buf;
        #pragma unroll
        for (int r = 0; r < GA_GROUP; r++) {
            acc[r] = mac_conf(*(const v32bfloat16 *)pP1, acc[r], 1);
            pP1 += GA_BLK;
        }
        staging_to_matrix_m32x64bfloat16();
        if (dt + 1 < GA_HEAD_DIM / 64)
            load_staging((v64bfloat16 *)image(v, 2 * dt + 2));
        pP1 = p_buf + 32;
        #pragma unroll
        for (int r = 0; r < GA_GROUP; r++) {
            acc[r] = mac_conf(*(const v32bfloat16 *)pP1, acc[r], 0);
            pP1 += GA_BLK;
        }

        // 3. This d tile's p v out to memory, as it is: one store a cycle,
        //    from the MMAC registers.  The place: V images 0 and 1, 8 KB
        //    side by side, both in the matrix register since d tile 0's step
        //    1, so free; tile dt takes its 2 KB at dt * 512 floats, and the
        //    four tiles are one run for join_y.  No branch here (first block
        //    or not), so the four d tiles are one straight stretch and these
        //    stores can overlap the next tile's transposes.
        float *tmp = (float *)image(v, 0) + dt * GA_GROUP * 64;
        #pragma unroll
        for (int r = 0; r < GA_GROUP; r++)
            aie::store_v(tmp + r * 64,
                         aie::accum<accfloat, 64>(acc[r]).to_vector<float>());
    }

    // 4. Join y, once for the block: tmp (V images 0, 1) is laid out as y.
    //    The block's p v starts from zero and joins y with one multiply-add
    //    on the vector unit.  Neither unit adds exactly in fp32 (~2^-12 an
    //    add, by measurement); this way loses less over thousands of keys
    //    than letting the MMAC accumulate onto y.  The first block copies:
    //    y holds nothing yet, and 0 times a stale NaN is NaN.
    //    (Not as one multiply-add straight from the MMAC registers: each
    //    would first move acc to a vector register, and the transposes leave
    //    almost none free -- the rows ran one at a time, ~150 cycles a tile.)
    const float *tmp0 = (const float *)image(v, 0);
    if (first)
        join_y<true>(tmp0, y_in, y, c);
    else
        join_y<false>(tmp0, y_in, y, c);
    // join_y was the last to read the block: give it back.
    kv_release();
}

/// y = c y + tmp for the whole block (First: y = tmp), 32 values a trip --
/// a load of each, one multiply-add, a store.  Trip i is d tile i / 16, row
/// (i / 2) % 8, half i % 2; tmp and y are both contiguous in i.  (With tmp
/// in 4 pieces 8 KB apart, the address arithmetic made it 4 cycles a trip.)
/// Its own function so that the loop gets the vector registers to itself:
/// inline in attn_fv, the identity rows that chess keeps for the transposes
/// left it two, and it ran 4 cycles a trip.
template <bool First>
static __attribute__((noinline)) void
join_y(const float *tmp, const float *__restrict y_in, float *__restrict y,
       const float *__restrict c) {
    constexpr int TRIPS = (GA_HEAD_DIM / 64) * GA_GROUP * 2;   // 64
    for (int i = 0; i < TRIPS; i++)
    chess_prepare_for_pipelining chess_loop_range(TRIPS, TRIPS) {
        const float *t = tmp + i * 32;
        if constexpr (First) {
            aie::store_v(y + i * 32, aie::load_v<32>(t));
        } else {
            aie::accum<accfloat, 32> T;
            T.from_vector(aie::load_v<32>(t));
            aie::store_v(y + i * 32,
                         aie::mac(T, aie::load_v<32>(y_in + i * 32), c[(i >> 1) & 7])
                             .to_vector<float>());
        }
    }
}

/// The V image in the matrix register, transposed on the MMAC into t.
/// With V [2 h][32 j][32 d] in the matrix register, row r of the identity
/// picks column r, so t[r] is (V[j][r], j < 32 | V[j][32 + r], j < 32):
/// rows r and 32 + r of V^T, side by side.  As row r of a staging image (see
/// insert_vt), the d order of everything multiplied by it becomes (0, 32, 1,
/// 33, ...); scale_div_gate() undoes it.
static inline __attribute__((always_inline)) void
transpose_v(v64accfloat *t, const bf16 *__restrict eye) {
    // 32, not GA_GROUP: r walks the 32 rows of the identity, which are the
    // 32 d values of this V image.  It has nothing to do with the 8 q rows.
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        t[r] = mac_conf(*(const v32bfloat16 *)(eye + r * 32), t[r], 1);
    }
}

/// A transpose from transpose_v() into the staging register: t[r], rounded
/// to bf16, becomes staging row r -- exactly what load_staging() of it
/// stored as an image would give, without the trip through L1.  One VMOV a
/// row, in the same cycle as the next row's conversion.
///
/// No masking here: a select per row cannot share a cycle with the move, so
/// it doubled the cost, and a branch around it split attn_fv's d tile in
/// two (chess does not overlap code across a branch).  Stale keys are zeroed
/// in V before the transposes instead -- see zero_stale_v().
static inline __attribute__((always_inline)) void
insert_vt(const v64accfloat *t) {
    #pragma unroll
    for (int r = 0; r < 32; r++) {
        insert_staging(aie::accum<accfloat, 64>(t[r]).to_vector<bf16>(), r);
    }
}

/// Zero, in the V block in L1, the rows of keys at or past `v_lim`: they are
/// stale cache, and p = 0 times a NaN there would still be NaN.  A zero V row
/// transposes to a zero V^T column, which is what masking V^T did.
/// The images are [2 h][32 keys][32 d] (iron/attn_aie.py, v_dims): key j of
/// half h is the 64 bytes at (h 32 + j) 32 bf16.  Image (dt, jh) holds keys
/// 32 jh .. 32 jh + 31.  Once per unit, at most 512 stores; not worth a
/// faster loop.
static __attribute__((noinline)) void zero_stale_v(bf16 *v, int v_lim) {
    const aie::vector<bf16, 32> zero = aie::zeros<bf16, 32>();
    for (int i = 0; i < 2 * (GA_HEAD_DIM / 64); i++) {
        // The first stale key of this image, 0 .. 32.
        int lim = v_lim - 32 * (i & 1);
        lim = lim < 0 ? 0 : (lim > 32 ? 32 : lim);
        for (int h = 0; h < 2; h++) {
            bf16 *row = image(v, i) + (h * 32 + lim) * 32;
            for (int j = lim; j < 32; j++) {
                aie::store_v(row, zero);
                row += 32;
            }
        }
    }
}

/// g = sigmoid(g), in place, 32 values a trip, all 8 rows:
///   sigmoid(x) = 1 / (1 + 2^(-x log2 e))
/// -log2(e) is split into two bf16 halves (hi + lo), so x hi + x lo in fp32
/// is close to x log2(e) exactly.  The exponent is capped at 64: past 2^64
/// sigmoid is 0 anyway.  (The native tanh is cheaper but takes the output to
/// ~1e-2 relative.)
///
/// 32 values a trip, and 1 and the cap as scalar operands, not vectors: the
/// core has 8 fp32 vector registers, and with 64 values a trip and the
/// constants in vectors only ~3 were left -- chess could not overlap one trip
/// with the next and each ran its whole chain, 47 cycles.
static inline __attribute__((always_inline)) void
gate_sigmoid(const bf16 *__restrict g_in, bf16 *__restrict g) {
    const bf16 nl2e_hi = bf16(-1.4453125f);
    const bf16 nl2e_lo = bf16(-1.4426950408889634f + 1.4453125f);
    for (int i = 0; i < GA_GROUP * GA_HEAD_DIM / 32; i++)
    chess_prepare_for_pipelining chess_loop_range(64, ) {
        aie::vector<bf16, 32> G = aie::load_v<32>(g_in + i * 32);
        aie::accum<accfloat, 32> Z = aie::mul(G, nl2e_hi);
        Z = aie::mac(Z, G, nl2e_lo);
        aie::vector<float, 32> E =
            aie::exp2<float>(aie::min(Z.to_vector<float>(), 64.0f));
        aie::accum<accfloat, 32> SIG;
        SIG.from_vector(recip(aie::add(E, 1.0f)));
        aie::store_v(g + i * 32, SIG.to_vector<bf16>());
    }
}

/// g = y / l * g, where g already holds sigmoid(gate).  y's lanes in a d
/// tile are in the order transpose_v() left them, (0, 32, 1, 33, ...):
/// interleave_unzip puts them back to 0..31 | 32..63.
///
/// Two plain loops, d tile outside, row inside, so that every address moves
/// by a fixed step: as one loop over (row, d tile), the i / 4 and i % 4
/// address arithmetic set the pace, 13 cycles a trip.
static inline __attribute__((always_inline)) void
gate_times_y(const bf16 *__restrict g_in, bf16 *__restrict g,
             const float *__restrict y, const float *__restrict inv_l) {
    #pragma unroll
    for (int dt = 0; dt < GA_HEAD_DIM / 64; dt++) {
        for (int r = 0; r < GA_GROUP; r++)
        chess_prepare_for_pipelining chess_loop_range(GA_GROUP, GA_GROUP) {
            aie::vector<float, 64> Y = aie::load_v<64>(y + (dt * GA_GROUP + r) * 64);
            auto [Y_lo, Y_hi] =
                aie::interleave_unzip(Y.extract<32>(0), Y.extract<32>(1), 1);
            bf16 *__restrict pG = g + r * GA_HEAD_DIM + dt * 64;
            const float il = inv_l[r];
            aie::accum<accfloat, 32> SIG0, SIG1;
            SIG0.from_vector(aie::load_v<32>(g_in + r * GA_HEAD_DIM + dt * 64));
            SIG1.from_vector(aie::load_v<32>(g_in + r * GA_HEAD_DIM + dt * 64 + 32));
            aie::accum<accfloat, 32> OUT0 =
                aie::mul(aie::mul(Y_lo, il).to_vector<float>(), SIG0.to_vector<float>());
            aie::accum<accfloat, 32> OUT1 =
                aie::mul(aie::mul(Y_hi, il).to_vector<float>(), SIG1.to_vector<float>());
            aie::store_v(pG, OUT0.to_vector<bf16>());
            aie::store_v(pG + 32, OUT1.to_vector<bf16>());
        }
    }
}

/// out = y / l * sigmoid(gate), over the gate (AIE2P: scale_div_aie, plus
/// the gate).  Two flat loops, so that each pipelines: the sigmoid in place,
/// then the product.  g_in and g are the same buffer, passed twice so that
/// chess may reorder: every element is read before it is written, in the same
/// trip.
static __attribute__((noinline)) void
scale_div_gate(const bf16 *__restrict g_in, bf16 *__restrict g,
               const float *__restrict y, const float *__restrict l) {
    alignas(aie::vector_decl_align) float inv_l[GA_GROUP];
    aie::store_v(inv_l, recip(aie::load_v<GA_GROUP>(l)));
    gate_sigmoid(g_in, g);
    gate_times_y(g_in, g, y, inv_l);
}

/// 1 / d for d >= 1, on the vector unit (aie::inv is a scalar loop).  The
/// guess: 0x7EF311C7 minus d's bits, read back as a float, is within ~12 %
/// of 1 / d (the exponent field flips sign).  Each Newton step
/// y = y (2 - d y) squares the error: ~2e-4 relative after two.
template <unsigned N>
static inline __attribute__((always_inline)) aie::vector<float, N>
recip(aie::vector<float, N> d) {
    const aie::vector<int32, N> magic = aie::broadcast<int32, N>(0x7EF311C7);
    const aie::vector<float, N> two = aie::broadcast<float, N>(2.0f);
    // `template` on each member call: now that the width is a parameter, the
    // vector type is dependent and these are dependent template names.
    aie::vector<float, N> y =
        aie::sub(magic, d.template cast_to<int32>()).template cast_to<float>();
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        aie::vector<float, N> t =
            aie::sub(two, aie::mul(d, y).template to_vector<float>());
        y = aie::mul(y, t).template to_vector<float>();
    }
    return y;
}
