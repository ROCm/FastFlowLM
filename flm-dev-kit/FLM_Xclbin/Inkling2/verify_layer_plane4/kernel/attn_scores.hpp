// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// OP_ATTN's scores, shared by glue_up (kernel/glue.hpp) and its partner stream core (kernel/decode_core.cc, row 3).
// The partner is idle on GL_DONE while glue_up runs OP_ATTN, so it scores the cache records into a mailbox slot of its
// scratch buffer sc (glue_up's b): per 8-key half unit, the rel bias, the invalid lanes (NEG) and q k of all 4 rows.
// Under PLANE4_KV it also scores the self-pass rows (the K chunk at b + S_SELF) into one slot; glue_up runs the softmax
// and P V. The base path keeps the hr split (rows < hr scored by glue_up, the rest by the partner).
//
// With the plane4 cache a 4736-B carrier holds 16 keys; it is processed as two 8-key halves to keep the KPU = 8
// softmax / mailbox layout. The partner takes W_CONS once per carrier, M_FREE / M_FULL per half; glue_up gives the
// carrier back once, after both halves.
//
// glue_up fills b before the scores start: the rel bias table, q, r (the same relative layout as its arena a). Then
//   glue_up: gives back the conv ring's unit; rl[2 ..] = P, nk, ring, hr, ring index of the first record unit; H_GO
//   partner: H_GO; per carrier: W_CONS (takes the ring unit); per 8-key half: M_FREE, scores into slot k, M_FULL
//   glue_up: per half: M_FULL, softmax / P V from slot k and the ring unit, M_FREE; per carrier: gives the unit back
// nk from the same rl word. At the task's end M_FULL = 0, M_FREE = 2, H_GO = 0.

#pragma once

#if defined(PLANE4_KV)
#include "tq4_aie.h"
#endif

namespace {
namespace attn_sc {
constexpr int OP_ATTN = 17;
constexpr int NR = 4, KPU = 8, HSZ = 4128, DH = 128, REL_EXT = 1024;
constexpr float NEG = -1e30f;
// b (floats): rel bias per half: 8 zero rows (distances >= 1024), then the 1024 rows (bf16 x 8), 16 floats in as in the
// arena (bias_win reads up to 12 floats before the table for discarded lanes); q as bf16 [NR][3][hi, lo][128]; r as bf16
// [NR][3][hi, lo][32] (16 used); the mailbox [2 slots][NR rows][8 records][4 (head, 0)]
constexpr int S_RB = 16, S_QB = S_RB + 2 * HSZ, S_RR = S_QB + NR * 384, S_MB = 10240, S_SLOT = NR * 32, S_END = S_MB + 2 * S_SLOT;
constexpr int S_SELF = S_END;
static_assert(S_RR + NR * 96 <= S_MB && S_MB % 32 == 0 && S_SELF * 4 + 2176 <= 44800, "attn_sc: the layout must fit the scratch (SC_BYTES)");
// locks of the partner's tile
constexpr int M_FULL = 10, M_FREE = 11, H_GO = 12;

// the dots of the 8 rows of n [8 rows][8 dims] bf16 tiles t (64 lanes each) with dims 8 n0 .. 8 (n0 + n) of the 3
// heads' q (bf16 hi at q + 2 qs c, lo qs after): native 64-lane bf16 macs on q chunks broadcast to every row, then the
// sums over each row's 8 lanes -> [8 rows][4 (head, 0)]
// q chunk ch of x (8 bf16) on every row of a [8][8] tile
__attribute__((always_inline)) aie::vector<bf16, 64> q_rows(const bf16* x, int ch) {
    const aie::vector<bf16, 32> h =
        aie::vector<int32, 16>(::broadcast_elem_128(aie::load_v<32>(x + 32 * (ch >> 2)).cast_to<int32>(), ch & 3)).cast_to<bf16>();
    return aie::concat(h, h);
}
// the sums over each row's 8 lanes of [8 rows][8 dims]
__attribute__((always_inline)) aie::vector<float, 8> row_sums(v64accfloat acc) {
    const aie::vector<float, 64> x = aie::accum<accfloat, 64>(acc).to_vector<float>();
    const auto [x0, x1] = aie::interleave_unzip(x.extract<32>(0), x.extract<32>(1), 4);
    const aie::vector<float, 32> y = aie::add(x0, x1);
    const auto [y0, y1] = aie::interleave_unzip(y.extract<16>(0), y.extract<16>(1), 2);
    const aie::vector<float, 16> z = aie::add(y0, y1);
    const auto [z0, z1] = aie::interleave_unzip(z.extract<8>(0), z.extract<8>(1), 1);
    return aie::add(z0, z1);
}
// the [8 rows][4 (head, 0)] dots out of the 3 heads' [8 rows][8 dims] accumulators
__attribute__((noinline)) aie::vector<float, 32> dots_out(v64accfloat s0, v64accfloat s1, v64accfloat s2) {
    const auto [a0, a1] = aie::interleave_zip(row_sums(s0), row_sums(s1), 1);
    const auto [b0, b1] = aie::interleave_zip(row_sums(s2), aie::zeros<float, 8>(), 1);
    const auto [c0, c1] = aie::interleave_zip(aie::concat(a0, a1), aie::concat(b0, b1), 2);
    return aie::concat(c0, c1);
}
#if defined(PLANE4_KV)
// ---------------------------------------------------------------------------
// Register-decoder QK for the 128x8 plane4 streamed cache unit.
//
// One 4736-B carrier per 16-key group = [K chunk 2176][V chunk 2176][384 pad].
// A 2176-B chunk is one column's plane: [16 keys][2 heads][64 B codes] then
// [2 heads][16 keys][4 B rms]. This core is KV head g: head half hi = g & 1,
// column g >> 1, key slot s of the carrier at codes s*128 + hi*64 and rms
// 2048 + hi*64 + s*4 (u16 LE in the low half).
//
// q is [3 heads][hi 128 | lo 128] bf16. decode16() turns 8 code bytes into 16
// centroids in a vector register; each 32-dim key chunk is decoded once and
// reused for all three query heads, and the hi and lo halves of q are both
// mac'ed so the bf16 score keeps the fp32 precision of the split. The record's
// key rms scales the decoded chunk before the dot.
// Output matches dots_out(): [8 records][4 (3 heads, 0)].
// ---------------------------------------------------------------------------
constexpr int P4_UNIT_K_OFF = 0;
constexpr int P4_UNIT_V_OFF = 2176;
constexpr int P4_UNIT_PAD = 384;

__attribute__((noinline, minsize)) aie::vector<float, 32> qk_dot_p4(const bf16* __restrict q,
                                                           const uint8_t* __restrict kchunk,
                                                           int head_hi, int slot0,
                                                           const uint16_t* lut_ab, const uint16_t* lut_cd) {
    alignas(aie::vector_decl_align) float out[32];
#pragma clang loop unroll(disable)
    for (int r = 0; r < KPU; r++) {
        out[4 * r + 3] = 0.0f;
        const uint8_t* codes = kchunk + inkling2_tq4::p4_code_off(slot0 + r, head_hi);
        uint16_t rq;
        __builtin_memcpy(&rq, kchunk + inkling2_tq4::p4_rms_off(slot0 + r, head_hi), sizeof(rq));
        // the key's rms as a bf16 scalar (folded into the decoded chunk: a
        // scalar float mul would be a libcall)
        const bf16 rms = aie::mul(
            aie::accum<accfloat, 8>(aie::to_float<float>(aie::broadcast<int32, 8>((int32)rq), 0)).to_vector<bf16>(),
            aie::broadcast<bf16, 8>((bf16)flm::tq4::RMS_STEP16)).to_vector<bf16>().get(0);
        // Decode each 32-dim key chunk once and reuse it for the three query
        // heads instead of re-decoding and rms-scaling it once per head.
        aie::accum<accfloat, 32> acc0 = aie::zeros<accfloat, 32>();
        aie::accum<accfloat, 32> acc1 = aie::zeros<accfloat, 32>();
        aie::accum<accfloat, 32> acc2 = aie::zeros<accfloat, 32>();
        const bf16* const q0 = q;
        const bf16* const q1 = q + 2 * DH;
        const bf16* const q2 = q + 4 * DH;
        const aie::vector<bf16, 32> rms32x2 = aie::broadcast<bf16, 32>(rms);
#pragma clang loop unroll(disable)
        for (int d = 0; d < inkling2_tq4::DIM; d += 32) {
            const uint8_t* const cp = codes + d / 2;
            const aie::vector<bf16, 32> kv = aie::mul(
                inkling2_tq4::decode32(cp, lut_ab, lut_cd),
                rms32x2).to_vector<bf16>();
            acc0 = aie::mac(acc0, kv, aie::load_v<32>(q0 + d));
            acc0 = aie::mac(acc0, kv, aie::load_v<32>(q0 + DH + d));
            acc1 = aie::mac(acc1, kv, aie::load_v<32>(q1 + d));
            acc1 = aie::mac(acc1, kv, aie::load_v<32>(q1 + DH + d));
            acc2 = aie::mac(acc2, kv, aie::load_v<32>(q2 + d));
            acc2 = aie::mac(acc2, kv, aie::load_v<32>(q2 + DH + d));
        }
        out[4 * r + 0] = aie::reduce_add(acc0.to_vector<float>());
        out[4 * r + 1] = aie::reduce_add(acc1.to_vector<float>());
        out[4 * r + 2] = aie::reduce_add(acc2.to_vector<float>());
    }
    return aie::load_v<32>(out);
}
#endif

__attribute__((noinline)) aie::vector<float, 32> rows_dot(const bf16* q, int qs, const bf16* t, int n0, int n, int ts) {   // U: t unaligned (rows of 16 B), the chunks one half (2 HSZ bf16) apart
    v64accfloat s0 = aie::zeros<accfloat, 64>(), s1 = s0, s2 = s0;
    AIE_LOOP_MIN_ITERATION_COUNT(2)
    for (int i = 0; i < n; i++) {
        const int ch = n0 + i;
        const aie::vector<bf16, 64> kk = aie::load_unaligned_v<64>(t + ts * i, 8);
        s0 = ::mac_elem_64(kk, q_rows(q, ch), s0);
        s1 = ::mac_elem_64(kk, q_rows(q + 2 * qs, ch), s1);
        s2 = ::mac_elem_64(kk, q_rows(q + 4 * qs, ch), s2);
        s0 = ::mac_elem_64(kk, q_rows(q + qs, ch), s0);
        s1 = ::mac_elem_64(kk, q_rows(q + 3 * qs, ch), s1);
        s2 = ::mac_elem_64(kk, q_rows(q + 5 * qs, ch), s2);
    }
    return dots_out(s0, s1, s2);
}
// rows_dot of a unit's K (aligned, the 16 chunks 64 bf16 apart) with q (hi, lo rows DH apart)
__attribute__((noinline)) aie::vector<float, 32> qk_dot(const bf16* __restrict q, const bf16* __restrict t) {
    v64accfloat s0 = aie::zeros<accfloat, 64>(), s1 = s0, s2 = s0;
    for (int h = 0; h < DH / 16; h++) {
        const bf16* qg = q + 32 * (h >> 1);
        const aie::vector<int32, 16> q0 = aie::load_v<32>(qg).cast_to<int32>(), q1 = aie::load_v<32>(qg + DH).cast_to<int32>(),
                                     q2 = aie::load_v<32>(qg + 2 * DH).cast_to<int32>(), q3 = aie::load_v<32>(qg + 3 * DH).cast_to<int32>(),
                                     q4 = aie::load_v<32>(qg + 4 * DH).cast_to<int32>(), q5 = aie::load_v<32>(qg + 5 * DH).cast_to<int32>();
        AIE_LOOP_UNROLL_FULL
        for (int c = 0; c < 2; c++) {
            const int e = 2 * (h & 1) + c;
            const aie::vector<bf16, 64> kk = aie::load_v<64>(t + 64 * (2 * h + c));
            auto qr = [&](aie::vector<int32, 16> x) __attribute__((always_inline)) {
                const aie::vector<bf16, 32> y = aie::vector<int32, 16>(::broadcast_elem_128(x, e)).cast_to<bf16>();
                return aie::concat(y, y);
            };
            s0 = ::mac_elem_64(kk, qr(q0), s0);
            s1 = ::mac_elem_64(kk, qr(q2), s1);
            s2 = ::mac_elem_64(kk, qr(q4), s2);
            s0 = ::mac_elem_64(kk, qr(q1), s0);
            s1 = ::mac_elem_64(kk, qr(q3), s1);
            s2 = ::mac_elem_64(kk, qr(q5), s2);
        }
    }
    return dots_out(s0, s1, s2);
}

// the rel bias (both halves) of the 8 records whose rows are row .. row + 7 of the table rt: [8 records][4 heads] (rb: the row's r)
inline aie::vector<float, 32> bias_win(const bf16* rt, const bf16* rb, int row) { return rows_dot(rb, 32, rt + 8 * (8 + row), 0, 2, 2 * HSZ); }

// the rel bias tv of the records s0 .. s0 + 7 of the cache for row u (position P + u, r at rb), and the mask of their invalid lanes
__attribute__((noinline)) uint32_t bias_lanes(const bf16* rt, const bf16* rb, int P, int u, int s0, int nk, int ring, aie::vector<float, 32>& tv) {
    const int a0 = ring ? ((P - 1 - s0) & (REL_EXT - 1)) + 1 : P - s0, d0 = a0 + u;
    uint32_t m = ~0u;   // a full unit, no ring wrap in it and every age (a0 - k) in the table: all lanes valid
    if (s0 + KPU > nk || (ring && (a0 < KPU || d0 >= REL_EXT))) {
        m = 0;
        for (int k = 0; k < KPU && s0 + k < nk; k++) {
            const int age = ring ? ((P - 1 - s0 - k) & (REL_EXT - 1)) + 1 : P - s0 - k;   // P - the key's position
            if (!ring || age + u < REL_EXT) m |= 15u << (4 * k);
        }
    }
    tv = d0 - (KPU - 1) >= REL_EXT ? aie::zeros<float, 32>() : bias_win(rt, rb, REL_EXT - 1 - d0);
    // the ring wraps in this unit: the records after it are the oldest, their distances start at 1024 + u
    if (ring && a0 < KPU) tv = aie::select(tv, bias_win(rt, rb, -1 - u - a0), aie::mask<32>::from_uint32(~0u << (4 * a0)));
    return ~m;
}

// the partner's part of one half unit (K chunk at kk, the 8 records s0 + slot0 .. of nk) into mailbox slot mb [NR][32]:
// per row u, the rel bias plus (u >= hr) q k, the invalid lanes NEG. head_hi: this core's KV head half; slot0: 0 or 8.
__attribute__((noinline)) void score_unit(float* mb, const float* b, const uint8_t* kk, int P, int s0, int nk, int ring, int hr,
                                          int head_hi, int slot0,
                                          const uint16_t* lut_ab, const uint16_t* lut_cd) {
    for (int u = 0; u < NR; u++) {
        aie::vector<float, 32> tv;
        const uint32_t im = bias_lanes((const bf16*)(b + S_RB), (const bf16*)(b + S_RR) + 192 * u, P, u, s0 + slot0, nk, ring, tv);
#if defined(PLANE4_KV)
        tv = aie::add(qk_dot_p4((const bf16*)(b + S_QB) + 768 * u, kk, head_hi, slot0, lut_ab, lut_cd), tv);
#else
        if (u >= hr) tv = aie::add(qk_dot((const bf16*)(b + S_QB) + 768 * u, (const bf16*)kk), tv);
#endif
        aie::store_v(mb + S_SLOT / NR * u, aie::select(tv, aie::broadcast<float, 32>(NEG), aie::mask<32>::from_uint32(im)));
    }
}
#if defined(PLANE4_KV)
// Self-attend scores for the 4 rows of this pass: Q (full hi + lo) of row u
// against the just-packed rows in the K chunk at b + S_SELF, plus the causal
// relative bias (distances u - v, NEG past row u). Written to one mailbox slot.
__attribute__((noinline, minsize)) void score_self_unit(float* mb, const float* b, int head_hi,
                                                       const uint16_t* lut_ab, const uint16_t* lut_cd) {
    const uint8_t* kk = (const uint8_t*)b + S_SELF * 4;
    for (int u = 0; u < NR; u++) {
        aie::vector<float, 32> tv = bias_win((const bf16*)(b + S_RB), (const bf16*)(b + S_RR) + 192 * u, REL_EXT - 1 - u);
        tv = aie::select(tv, aie::broadcast<float, 32>(NEG), aie::mask<32>::from_uint32(~((1u << (4 * (u + 1))) - 1)));
        tv = aie::add(qk_dot_p4((const bf16*)(b + S_QB) + 768 * u, kk, head_hi, 0, lut_ab, lut_cd), tv);
        aie::store_v(mb + S_SLOT / NR * u, tv);
    }
}
#endif
}  // namespace attn_sc
}  // namespace
