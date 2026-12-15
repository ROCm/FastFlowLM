// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// d1o_bfpkv.h : the d1-omni-600M attention's two products on K and V in bfp16 (attn_prep.py puts it in this build's copy
// of VisionAttention/kernel/attention and calls it from core_attention_flow_no_q_repeat).
//
// The host sends K and V already in bfp16 (blocks of 8 values sharing an exponent, 9 B), as the emulated bf16 mmul made
// them on the core before: 9/16 of the bytes on the K/V stream, which bounds this kernel, and no conversion per mac.
// Each 64-key chunk is 64 tiles of 8 x 8 (72 B each, 4608 B), every block along the product's reduction dimension:
//   K chunk:   tile (key group g, dim block d) = 8 keys x 8 dims, at ((g / 2) * 8 + d) * 2 + g % 2
//   V^T chunk: tile (key group k, dim block j) = 8 dims x 8 keys, at (j / 2) * 16 + k * 2 + j % 2
// so each loop below reads its tiles in order. Q is converted once per q block into qb: tile (row group z, dim block i)
// at ((z / 2) * 8 + i) * 2 + z % 2. The conversions are those of the emulated mmul, so the results are the same.
// With one chunk per block (this build's tiling), S and P are in pair order: tile (row group z, key group g) at
// ((z / 2) * KG + g) * 2 + z % 2, KG = 8 key groups.
#pragma once
#include <aie_api/aie.hpp>

namespace d1o_bfp {
using MMUL = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8, accauto>;
using in_stream = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>;
using out_stream = aie::block_vector_output_buffer_stream<bfp16ebs8, 64>;
// the flat loops' two operand streams (restrict, in different data memory resources)
using a_stream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, aie_dm_resource::a>;
using b_stream = aie::block_vector_restrict_input_buffer_stream<bfp16ebs8, 64, aie_dm_resource::b>;
constexpr int TILE_BYTES = 72;
}   // namespace d1o_bfp

// q (LQ x DH bf16, tile (z, i) at (z * DH / 8 + i) * 64) -> qb (bfp16, the order above)
template <int LQ, int DH>
void d1o_q_to_bfp(const bfloat16* __restrict q, uint8_t* qb)
{
    constexpr int ZB = LQ / 8, DB = DH / 8;
    static_assert(ZB % 2 == 0);
    {
        d1o_bfp::out_stream so((bfp16ebs8*)qb);
        for (int zp = 0; zp < ZB; zp += 2)
            for (int i = 0; i < DB; ++i)
                for (int zz = 0; zz < 2; ++zz)
                    so << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(q + ((zp + zz) * DB + i) * 64)));
    }   // the stream writes its last block here
}

// S = Q K^T in 8 x 8 bf16 tiles, one chunk of lk_internal keys per lock: tile (z, key group) at (z * LK / 8 + key group)
// * 64, or in pair order when the block is one chunk
template <int LQ, int DH, int LK, int lk_internal>
void d1o_qk_bfp(const uint8_t* qb, bfloat16* k_ping, bfloat16* k_pong, bfloat16* __restrict S, int* ping_pong,
                int prod_lock, int con_lock)
{
    using namespace d1o_bfp;
    constexpr int ZB = LQ / 8, DB = DH / 8, GB = lk_internal / 8, colB = LK / 8;
    static_assert(ZB % 2 == 0 && GB % 2 == 0 && LK % lk_internal == 0);
    constexpr bool PAIR = LK == lk_internal;
    // the tiles (z, g + 1), (z + 1, g), (z + 1, g + 1) from (z, g)
    constexpr int O01 = PAIR ? 128 : 64, O10 = PAIR ? 64 : colB * 64, O11 = O01 + O10;
    if constexpr (PAIR) {
        // one chunk: its (ZB / 2) x (GB / 2) groups of 2 x 2 tiles in one flat loop (row pair outer, key pair inner)
        // whose body is a whole group, so the post-RA pipeliner overlaps a group's stores with the next one's MACs
        // (attn_prep.py's -aie-postpipeliner-maxii); in pair order the groups' tiles are consecutive in S
        constexpr int NJ = GB / 2, NT = (ZB / 2) * NJ;
        _lock_acquire(con_lock, 1);
        a_stream xs((const bfp16ebs8*)qb);
        b_stream ws((const bfp16ebs8*)retrive_ping_pong_buffer(k_ping, k_pong, ping_pong));
        bfloat16* __restrict p = S;
        AIE_LOOP_RANGE(NT, NT)
        for (int t = 0; t < NT; ++t) {
            MMUL C00(aie::zeros<accfloat, 64>()), C01(aie::zeros<accfloat, 64>());
            MMUL C10(aie::zeros<accfloat, 64>()), C11(aie::zeros<accfloat, 64>());
#pragma unroll
            for (int i = 0; i < DB; ++i) {
                auto X0 = xs.pop();
                auto X1 = xs.pop();
                auto W0 = ws.pop();
                auto W1 = ws.pop();
                C00.mac(X0, aie::op_transpose(W0));
                C01.mac(X0, aie::op_transpose(W1));
                C10.mac(X1, aie::op_transpose(W0));
                C11.mac(X1, aie::op_transpose(W1));
            }
            aie::store_v(p, C00.template to_vector<bfloat16>());
            aie::store_v(p + O01, C01.template to_vector<bfloat16>());
            aie::store_v(p + O10, C10.template to_vector<bfloat16>());
            aie::store_v(p + O11, C11.template to_vector<bfloat16>());
            p += 256;
            // q's row pair again for the next key pair, or the next row pair from the chunk's first key pair
            const bool last = t % NJ == NJ - 1;
            xs.seek(last ? 0 : -2 * DB);
            ws.seek(last ? -NJ * 2 * DB : 0);
        }
        _lock_release(prod_lock, 1);
        return;
    }
    for (int c = 0; c < LK / lk_internal; ++c) {
        _lock_acquire(con_lock, 1);
        const bfp16ebs8* kc = (const bfp16ebs8*)retrive_ping_pong_buffer(k_ping, k_pong, ping_pong);
        for (int jp = 0; jp < GB; jp += 2) {
            const int g = c * GB + jp;   // the key group of W0
            for (int zp = 0; zp < ZB; zp += 2) {
                in_stream xs((const bfp16ebs8*)qb);
                xs.seek(zp * DB);
                in_stream ws(kc);
                ws.seek(jp * DB);
                MMUL C00(aie::zeros<accfloat, 64>()), C01(aie::zeros<accfloat, 64>());
                MMUL C10(aie::zeros<accfloat, 64>()), C11(aie::zeros<accfloat, 64>());
                AIE_PREPARE_FOR_PIPELINING
                AIE_LOOP_RANGE(DB / 2, DB / 2)
                AIE_TRY_INITIATION_INTERVAL(8)
                for (int i = 0; i < DB / 2; ++i) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        auto X0 = xs.pop();
                        auto X1 = xs.pop();
                        auto W0 = ws.pop();
                        auto W1 = ws.pop();
                        C00.mac(X0, aie::op_transpose(W0));
                        C01.mac(X0, aie::op_transpose(W1));
                        C10.mac(X1, aie::op_transpose(W0));
                        C11.mac(X1, aie::op_transpose(W1));
                    }
                }
                bfloat16* p = S + (PAIR ? zp * colB + g * 2 : zp * colB + g) * 64;
                aie::store_v(p, C00.template to_vector<bfloat16>());
                aie::store_v(p + O01, C01.template to_vector<bfloat16>());
                aie::store_v(p + O10, C10.template to_vector<bfloat16>());
                aie::store_v(p + O11, C11.template to_vector<bfloat16>());
            }
        }
        _lock_release(prod_lock, 1);
    }
}

// O (LQ x DH fp32 tiles (z, j) at (z * DH / 8 + j) * 64) += P V, P in S (bf16, converted per tile as it is read)
template <int LQ, int DH, int LK, int lk_internal>
void d1o_pv_bfp(const bfloat16* __restrict P, bfloat16* v_ping, bfloat16* v_pong, float* __restrict O, int* ping_pong,
                int prod_lock, int con_lock)
{
    using namespace d1o_bfp;
    constexpr int ZB = LQ / 8, DB = DH / 8, KU = lk_internal / 8, colA = LK / 8;
    static_assert(ZB % 2 == 0 && LK % lk_internal == 0);
    for (int c = 0; c < LK / lk_internal; ++c) {
        _lock_acquire(con_lock, 1);
        const bfp16ebs8* vc = (const bfp16ebs8*)retrive_ping_pong_buffer(v_ping, v_pong, ping_pong);
        for (int zp = 0; zp < ZB; zp += 2) {
            aie::block_vector<bfp16ebs8, 64> A[2][KU];
            AIE_LOOP_UNROLL_FULL
            for (int k = 0; k < KU; ++k) {
                const bfloat16* p = P + (zp * colA + c * KU + k) * 64;
                A[0][k] = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(p)));
                A[1][k] = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(p + colA * 64)));
            }
            in_stream ws(vc);
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(DB, DB)
            for (int j = 0; j < DB; ++j) {
                float* p1 = O + (zp * DB + j) * 64;
                float* p2 = p1 + DB * 64;
                MMUL C0(aie::load_v<64>(p1));
                MMUL C1(aie::load_v<64>(p2));
                AIE_LOOP_UNROLL_FULL
                for (int k = 0; k < KU; ++k) {
                    auto B = ws.pop();
                    C0.mac(A[0][k], aie::op_transpose(B));
                    C1.mac(A[1][k], aie::op_transpose(B));
                }
                aie::store_v(p1, C0.template to_vector<float>());
                aie::store_v(p2, C1.template to_vector<float>());
            }
        }
        _lock_release(prod_lock, 1);
    }
}

// The flash step of one block of LK = lk_internal keys (one K chunk then one V^T chunk), after S = Q K^T (log2 units,
// pair order):
//   - each row's shift b, fixed for the q block: its max over the q block's first block. P = 2^(s - b) is the softmax
//     up to a factor per row whatever b is (bf16 and bfp16 P are relative, lsum and O fp32), so no running max and no
//     rescale; s is clamped to [b - 126, b + D1O_CEIL]: P stays a normal bf16 and lsum and O stay finite. A row's
//     result changes only where its scores reach more than D1O_CEIL above its first block's max (P then underweights
//     those keys) or fall more than 126 below it (P counts them as 2^-126); on the trunk's and the head's scores the
//     max over all blocks is at most ~60 above. b stays at the max, not above it: exp2 loses accuracy as s - b moves
//     away from 0 (b 48 above the max cost the text gate 3.4 points of agreement);
//   - P = 2^(s - b) straight to bfp16 in pb, in S's order, which is the order P V reads its A tiles;
//   - O += P V per pair of row groups and pair of dim blocks (2 x 2 tiles over all keys), and lsum += P times a tile of
//     ones: the row sums of the same bfp16 P, in every lane of the row (d1o_l_from_lsum).
constexpr float D1O_CEIL = 96.0f;

// S (pair order): the keys from valid on -> -inf
template <int LQ, int LK>
void d1o_mask(bfloat16* __restrict S, int valid)
{
    constexpr int ZB = LQ / 8, KG = LK / 8;
    const int gd = valid / 8, gm = valid % 8;
    const aie::vector<bfloat16, 64> ninf = aie::broadcast<bfloat16, 64>(bfloat16(NEG_INF_FP32));
    aie::mask<64> part(true);   // the partial key group: its valid keys clear
    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < gm; ++c) part.clear(r * 8 + c);
    for (int z = 0; z < ZB; ++z)
        for (int g = gd; g < KG; ++g) {
            bfloat16* p = S + (((z / 2) * KG + g) * 2 + z % 2) * 64;
            aie::store_v(p, g == gd && gm ? aie::select(aie::load_v<64>(p), ninf, part) : ninf);
        }
}

// a (8 values) -> the 8 x 8 tile of rows: lane r * 8 + c = a[r]
inline aie::vector<bfloat16, 64> d1o_rows(aie::vector<bfloat16, 8> a)
{
    return aie::transpose(a.template grow_replicate<64>(), 8, 8);
}

// the lane maxima of a pair of row groups (pair order, KG key groups from s): v0 group 0, v1 group 1, lane r * 8 + c
template <int KG>
inline void d1o_lanemax(const bfloat16* s, aie::vector<bfloat16, 64>& v0, aie::vector<bfloat16, 64>& v1)
{
    v0 = aie::load_v<64>(s);
    v1 = aie::load_v<64>(s + 64);
    for (int g = 1; g < KG; ++g) {
        v0 = aie::max(v0, aie::load_v<64>(s + g * 128));
        v1 = aie::max(v1, aie::load_v<64>(s + g * 128 + 64));
    }
}

// the row maxima of the pair from its lane maxima: lane zz * 8 + r
inline aie::vector<bfloat16, 16> d1o_rowmax16(aie::vector<bfloat16, 64> v0, aie::vector<bfloat16, 64> v1)
{
    // lane r * 8 + c -> c * 8 + r, then the max over c
    aie::vector<bfloat16, 64> t0 = aie::transpose(v0, 8, 8), t1 = aie::transpose(v1, 8, 8);
    aie::vector<bfloat16, 32> h0 = aie::max(t0.template extract<32>(0), t0.template extract<32>(1));
    aie::vector<bfloat16, 32> h1 = aie::max(t1.template extract<32>(0), t1.template extract<32>(1));
    // u: (group 0, c 0), (0, 1), (1, 0), (1, 1), 8 rows each
    aie::vector<bfloat16, 32> u = aie::max(aie::concat(h0.template extract<16>(0), h1.template extract<16>(0)),
                                           aie::concat(h0.template extract<16>(1), h1.template extract<16>(1)));
    return aie::max(aie::concat(u.template extract<8>(0), u.template extract<8>(2)),
                    aie::concat(u.template extract<8>(1), u.template extract<8>(3)));
}

// first: the q block's first block (O and lsum are zeros), which sets the rows' shifts
template <int LQ, int DH, int LK>
void d1o_block(const bfloat16* __restrict S, bfloat16* v_ping, bfloat16* v_pong, float* __restrict O,
               float* __restrict lsum, bool first, int* ping_pong, int prod_lock, int con_lock)
{
    using namespace d1o_bfp;
    constexpr int ZB = LQ / 8, DB = DH / 8, KG = LK / 8;
    static_assert(ZB % 2 == 0 && DB % 2 == 0);
    alignas(64) static uint8_t pb[ZB * KG * TILE_BYTES];
    alignas(64) static float nmb[ZB * 64];      // -b of each row group as its 8 x 8 tile
    alignas(64) static bfloat16 lob[ZB * 64];   // b - 126, the floor of s
    alignas(64) static bfloat16 hib[ZB * 64];   // b + D1O_CEIL, its ceiling
    alignas(64) static uint8_t ones[128];       // the 8 x 8 tile of ones
    {
        out_stream so((bfp16ebs8*)ones);
        so << ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::broadcast<bfloat16, 64>(1.0f)));
    }
    if (first)
        for (int zp = 0; zp < ZB; zp += 2) {
            aie::vector<bfloat16, 64> v0, v1;
            d1o_lanemax<KG>(S + zp * KG * 64, v0, v1);
            aie::vector<bfloat16, 16> b = d1o_rowmax16(v0, v1);
            // the tiles from the rows of b, then each from that tile (storing d1o_rows of an extract in this loop was
            // miscompiled once)
            for (int zz = 0; zz < 2; ++zz) {
                aie::vector<bfloat16, 64> bv = d1o_rows(b.template extract<8>(zz));
                aie::store_v(nmb + (zp + zz) * 64, aie::neg(aie::accum<accfloat, 64>(bv)).template to_vector<float>());
                aie::store_v(lob + (zp + zz) * 64, aie::sub(bv, aie::broadcast<bfloat16, 64>(126.0f)));
                aie::store_v(hib + (zp + zz) * 64, aie::add(bv, aie::broadcast<bfloat16, 64>(D1O_CEIL)));
            }
        }
    // P, the whole block in one pass over S, two tiles (the pair's two row groups) per step
    {
        out_stream so((bfp16ebs8*)pb);
        const bfloat16 one = 1.0f;   // a scalar operand: no vector register
        // all ZB x KG tiles in one flat loop (S's pair order is consecutive), the pair's two row groups unrolled
        const bfloat16* __restrict s = S;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(ZB * KG / 2, ZB * KG / 2)
        for (int i = 0; i < ZB * KG / 2; ++i) {
            const int zb = (i / KG) * 128;   // the row pair's lob / hib / nmb tiles
#pragma unroll
            for (int zz = 0; zz < 2; ++zz) {
                aie::vector<bfloat16, 64> x = aie::min(aie::max(aie::load_v<64>(s), aie::load_v<64>(lob + zb + zz * 64)),
                                                       aie::load_v<64>(hib + zb + zz * 64));
                aie::accum<accfloat, 64> e(aie::load_v<64>(nmb + zb + zz * 64));
                e = aie::mac(e, x, one);
                so << ::to_v64bfp16ebs8(d1o_exp2_corr<64>(aie::exp2<bfloat16>(e.template to_vector<float>())));
                s += 64;
            }
        }
    }   // the stream writes its last block here

    _lock_acquire(con_lock, 1);
    const bfp16ebs8* vc = (const bfp16ebs8*)retrive_ping_pong_buffer(v_ping, v_pong, ping_pong);
    {
        // the (ZB / 2) x (DB / 2) groups of 2 x 2 tiles in one flat loop (row pair outer, dim pair inner) whose body is a
        // whole group, C in and out, as in d1o_qk_bfp; C is read through ci and written through co (each group only its
        // own four tiles, every read before the write it feeds)
        constexpr int NJ = DB / 2, NT = (ZB / 2) * NJ;
        a_stream as((const bfp16ebs8*)pb);
        b_stream ws(vc);
        const float* __restrict ci = O;
        float* __restrict co = O;
        AIE_LOOP_RANGE(NT, NT)
        for (int t = 0; t < NT; ++t) {
            MMUL C00(aie::load_v<64>(ci)), C01(aie::load_v<64>(ci + 64));
            MMUL C10(aie::load_v<64>(ci + DB * 64)), C11(aie::load_v<64>(ci + DB * 64 + 64));
#pragma unroll
            for (int k = 0; k < KG; ++k) {
                auto A0 = as.pop();
                auto A1 = as.pop();
                auto B0 = ws.pop();
                auto B1 = ws.pop();
                C00.mac(A0, aie::op_transpose(B0));
                C01.mac(A0, aie::op_transpose(B1));
                C10.mac(A1, aie::op_transpose(B0));
                C11.mac(A1, aie::op_transpose(B1));
            }
            aie::store_v(co, C00.template to_vector<float>());
            aie::store_v(co + 64, C01.template to_vector<float>());
            aie::store_v(co + DB * 64, C10.template to_vector<float>());
            aie::store_v(co + DB * 64 + 64, C11.template to_vector<float>());
            // P's row pair again for the next dim pair, or the next row pair from V^T's first dim pair
            const bool last = t % NJ == NJ - 1;
            as.seek(last ? 0 : -2 * KG);
            ws.seek(last ? -NJ * 2 * KG : 0);
            const int step = last ? 128 + DB * 64 : 128;
            ci += step;
            co += step;
        }
    }
    {
        // lsum: P's tiles in order (each row pair's 2 KG tiles follow the last), one flat loop over the row pairs
        a_stream as((const bfp16ebs8*)pb);
        b_stream os((const bfp16ebs8*)ones);
        const auto B = os.pop();
        const float* __restrict li = lsum;
        float* __restrict lo = lsum;
        AIE_LOOP_RANGE(ZB / 2, ZB / 2)
        for (int zp = 0; zp < ZB; zp += 2) {
            MMUL L0(aie::load_v<64>(li)), L1(aie::load_v<64>(li + 64));
#pragma unroll
            for (int k = 0; k < KG; ++k) {
                auto A0 = as.pop();
                auto A1 = as.pop();
                L0.mac(A0, aie::op_transpose(B));
                L1.mac(A1, aie::op_transpose(B));
            }
            aie::store_v(lo, L0.template to_vector<float>());
            aie::store_v(lo + 64, L1.template to_vector<float>());
            li += 128;
            lo += 128;
        }
    }
    _lock_release(prod_lock, 1);
}

// l = the row sums of P (every lane of a row of lsum holds it)
template <int LQ>
void d1o_l_from_lsum(const float* __restrict lsum, float* __restrict l)
{
    for (int r = 0; r < LQ; ++r) l[r] = lsum[r * 8];
}
