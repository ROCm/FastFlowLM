// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// OP_ATTN's cache scores, shared by glue_up (kernel/glue.hpp) and its partner stream core (kernel/decode_core.cc, row 3).
// The partner is idle on GL_DONE while glue_up runs OP_ATTN, so it scores the cache records: per unit of KPU records, the
// rel bias and the invalid lanes (NEG) of the 4 rows, plus q k of rows hr .. NR - 1, into a mailbox slot of its scratch
// buffer sc (glue_up's b). glue_up adds q k of rows < hr and runs the softmax and P V.
//
// glue_up fills b before the scores start: the rel bias table, q, r (the same relative layout as its arena a). Then
//   glue_up: gives back the conv ring's unit; rl[2 ..] = P, nk, ring, hr, ring index of the first record unit; H_GO
//   partner: H_GO; per unit: W_CONS (takes the ring unit), M_FREE, scores into slot k, M_FULL; then GL_DONE as before
//   glue_up: per unit: M_FULL, softmax / P V from slot k and the ring unit, M_FREE, gives the ring unit back (W_PROD)
// Both loops run over s0 = 0, KPU, .. < nk, nk from the same rl word. At the task's end M_FULL = 0, M_FREE = 2, H_GO = 0.

#pragma once

namespace {
namespace attn_sc {
constexpr int OP_ATTN = 17;
constexpr int NR = 4, KPU = 8, HSZ = 4128, DH = 128, REL_EXT = 1024;
constexpr float NEG = -1e30f;
// b (floats): rel bias per half: 8 zero rows (distances >= 1024), then the 1024 rows (bf16 x 8), 16 floats in as in the
// arena (bias_win reads up to 12 floats before the table for discarded lanes); q as bf16 [NR][3][hi, lo][128]; r as bf16
// [NR][3][hi, lo][32] (16 used); the mailbox [2 slots][NR rows][8 records][4 (head, 0)]
constexpr int S_RB = 16, S_QB = S_RB + 2 * HSZ, S_RR = S_QB + NR * 384, S_MB = 10240, S_SLOT = NR * 32, S_END = S_MB + 2 * S_SLOT;
static_assert(S_RR + NR * 96 <= S_MB && S_MB % 32 == 0 && S_END * 4 <= 44800, "attn_sc: the layout must fit the scratch (SC_BYTES)");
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

// the partner's part of one unit (K at kk, the records s0 .. s0 + 7 of nk) into mailbox slot mb [NR][32]: per row u, the rel
// bias plus (u >= hr) q k, the invalid lanes NEG
__attribute__((noinline)) void score_unit(float* mb, const float* b, const bf16* kk, int P, int s0, int nk, int ring, int hr) {
    for (int u = 0; u < NR; u++) {
        aie::vector<float, 32> tv;
        const uint32_t im = bias_lanes((const bf16*)(b + S_RB), (const bf16*)(b + S_RR) + 192 * u, P, u, s0, nk, ring, tv);
        if (u >= hr) tv = aie::add(qk_dot((const bf16*)(b + S_QB) + 768 * u, kk), tv);
        aie::store_v(mb + S_SLOT / NR * u, aie::select(tv, aie::broadcast<float, 32>(NEG), aie::mask<32>::from_uint32(im)));
    }
}
}  // namespace attn_sc
}  // namespace
