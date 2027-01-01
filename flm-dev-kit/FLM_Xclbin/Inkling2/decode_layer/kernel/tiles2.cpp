// 2-bit expert tiles for decode_core (IQ2_XXS gate_up, Q2_0 down), 32 rows x 256
// columns per tile, two tiles per 4736-byte unit. Compiled at -O2 on its own (decode_core itself is -Oz for program
// memory) and merged into decode_core.o with ld -r (makefiles/kernel.mk).
//
// Tile layouts (written by the host, FLM_DLL/detail/inkling2_npu/inkling2_prefill.cpp pack2_copy):
//   IQ2_XXS (2240 B): bf16 d/8 [32] | u32 sc[32] (8 4-bit sub-block scales per row) | grid indices [32 rows][32] |
//     u64 masks [32 rows][4]: mask k bit 32 h + 8 s + n = the sign of value 4 n + k of sub-block 4 h + s
//   Q2_0 (2304 B): bf16 d[32 rows][4] | qs[32 rows][4][16]
// x per column block of 256 (t2_perm, into xp): xp[64 k + m] = x[4 m + k] (IQ2: m = 32 h + 8 s + n; Q2_0: m = 16 t + j,
//   and x / 4^k, 1 / 16 for k = 3)
// Codes become bf16 as 0x43:b = 128 + b (b < 128); the bias (and Q2_0's -1) is the accumulator's start value
// (-sum of bias x, g_xneg), so the row loop is masks, selects and MACs. Fields are masked before any shift: a shift
// (SRS) obeys the rounding mode, decode_core runs conv_even. Row sums go to g_t6 in acc's slot order (store only, so
// the unrolled row loop schedules well), then one vector add into acc (decode_core's 12 x 64 floats per group:
// row R of tile b at acc[256 b + 64 (2 (R >> 4) + (R & 1)) + 8 ((R & 15) >> 1) .. + 8), reduced by group_rows).

#include "aie_kernel_utils.h"
#include "common.hpp"

namespace {
constexpr uint8 BIAS_BYTE = 0x43;
constexpr int FMT_IQ2 = 1;
#include "grid_lut.inc"   // the grid codes (8 2-bit codes, 0 / 1 / 2 -> 8 / 25 / 43, per entry) as a parallel LUT
using lut_t = aie::lut<4, int16, int16>;
alignas(64) bf16 g_scb[256];         // a tile's sub-block scales (2 s + 1) d / 8, [row][8]
alignas(64) float g_xneg[64];
alignas(64) float g_t6[256];
const bf16 t2_pk_sc[4] = {1.0f, 0.25f, 0.0625f, 0.0625f}, t2_pk_neg[4] = {-129.0f, -33.0f, -9.0f, -9.0f},
           t2_one4[4] = {1.0f, 1.0f, 1.0f, 1.0f}, t2_iq_neg[4] = {-192.0f, -192.0f, -192.0f, -192.0f};

inline aie::vector<bf16, 64> biased64(aie::vector<uint8, 64> b) {
    return aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(b, aie::broadcast<uint8, 64>(BIAS_BYTE), 1)));
}
inline aie::vector<bf16, 64> splat8(aie::vector<bf16, 8> v) {   // lane 8 r + k = v[r]
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}
inline bf16 ldbf(const uint16_t* p) { bf16 r; __builtin_memcpy(&r, p, 2); return r; }
inline int slot6(int R) { return 64 * (2 * (R >> 4) + (R & 1)) + 8 * ((R & 15) >> 1); }
inline aie::vector<float, 8> red8(aie::accum<accfloat, 64> a) {
    const aie::vector<float, 64> f = a.to_vector<float>();
    const aie::vector<float, 32> f32 = aie::add(f.extract<32>(0), f.extract<32>(1));
    const aie::vector<float, 16> f16 = aie::add(f32.extract<16>(0), f32.extract<16>(1));
    return aie::add(f16.extract<8>(0), f16.extract<8>(1));
}
__attribute__((noinline)) void acc_add6(float* __restrict acc) {   // out of line: program memory
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 256; i += 64) aie::store_v(acc + i, aie::add(aie::load_v<64>(acc + i), aie::load_v<64>(g_t6 + i)));
}
}  // namespace

extern "C" __attribute__((noinline)) void t2_perm(bf16* __restrict xp, const bf16* __restrict xc, int fmt) {
    // both layouts are x deinterleaved by 4 over the block: xp[64 k + m] = x[4 m + k] (two rounds of unzip)
    const auto [e01, o01] = aie::interleave_unzip(aie::load_v<64>(xc), aie::load_v<64>(xc + 64), 1);
    const auto [e23, o23] = aie::interleave_unzip(aie::load_v<64>(xc + 128), aie::load_v<64>(xc + 192), 1);
    const auto [c0, c2] = aie::interleave_unzip(e01, e23, 1);
    const auto [c1, c3] = aie::interleave_unzip(o01, o23, 1);
    aie::store_v(xp, c0); aie::store_v(xp + 64, c1); aie::store_v(xp + 128, c2); aie::store_v(xp + 192, c3);
    // per shift k: x times scale (IQ2 1; Q2_0 1 / 4^k, 1 / 16 for k = 3) and the accumulator's start, the sum of x times
    // -(bias scale + offset) (IQ2 -192; Q2_0 -(128 scale + 1)); bf16 constants (the scalar unit has no FPU)
    const bf16* sc = fmt == FMT_IQ2 ? t2_one4 : t2_pk_sc;
    const bf16* ng = fmt == FMT_IQ2 ? t2_iq_neg : t2_pk_neg;
    aie::accum<accfloat, 64> s = aie::zeros<accfloat, 64>();
    AIE_LOOP_NO_UNROLL
    for (int k = 0; k < 4; k++) {
        const aie::vector<bf16, 64> xk = aie::load_v<64>(xp + 64 * k);
        s = aie::mac(s, xk, ng[k]);
        aie::store_v(xp + 64 * k, aie::mul(xk, sc[k]).to_vector<bf16>());
    }
    aie::store_v(g_xneg, s.to_vector<float>());
}

extern "C" __attribute__((noinline)) void t2_q20(float* __restrict acc, const uint8* __restrict t, const bf16* __restrict xp) {
#ifdef T2_STUB   // timing experiment: no compute
    acc[0] += (float)t[0] * 0.0f; (void)xp; return;
#endif
    const uint16_t* d = (const uint16_t*)t;
    const uint8* qs = t + 256;
    const aie::vector<uint8, 64> m0 = aie::broadcast<uint8, 64>(3), m1 = aie::broadcast<uint8, 64>(12),
                                 m2 = aie::broadcast<uint8, 64>(48), m3 = aie::broadcast<uint8, 64>(192);
    const aie::vector<bf16, 64> x0 = aie::load_v<64>(xp), x1 = aie::load_v<64>(xp + 64), x2 = aie::load_v<64>(xp + 128), x3 = aie::load_v<64>(xp + 192);
    const aie::vector<float, 64> xn = aie::load_v<64>(g_xneg);
    float* __restrict o = g_t6;
    AIE_LOOP_MIN_ITERATION_COUNT(32)
#pragma clang loop unroll_count(T2_Q20_UNROLL)
    for (int r = 0; r < 32; r++) {
        const aie::vector<uint8, 64> v = aie::load_v<64>(qs + 64 * r);
        const aie::vector<bf16, 64> S = aie::concat(
            aie::concat(aie::broadcast<bf16, 16>(ldbf(d + 4 * r)), aie::broadcast<bf16, 16>(ldbf(d + 4 * r + 1))),
            aie::concat(aie::broadcast<bf16, 16>(ldbf(d + 4 * r + 2)), aie::broadcast<bf16, 16>(ldbf(d + 4 * r + 3))));
        aie::accum<accfloat, 64> p(xn);
        p = aie::mac(p, biased64(aie::bit_and(v, m0)), x0);
        p = aie::mac(p, biased64(aie::bit_and(v, m1)), x1);
        p = aie::mac(p, biased64(aie::bit_and(v, m2)), x2);
        p = aie::mac(p, biased64(aie::downshift(aie::bit_and(v, m3), 2)), x3);   // exact: the low bits are zero
        aie::store_v(o + slot6(r), red8(aie::mul(p.to_vector<bf16>(), S)));
    }
    acc_add6(acc);
}

extern "C" __attribute__((noinline)) void t2_iq2(float* __restrict acc, const uint8* __restrict t, const bf16* __restrict xp) {
#ifdef T2_STUB   // timing experiment: no compute
    acc[0] += (float)t[0] * 0.0f; (void)xp; return;
#endif
    const bf16* d = (const bf16*)t;
    const uint8* idx = t + 192;
    const uint64_t* mk = (const uint64_t*)(t + 1216);
    // sub-block scales, 8 rows per step: [row][ib] = (2 s + 1) d / 8, s = nibble ib of sc[row]
    AIE_LOOP_NO_UNROLL
    for (int q = 0; q < 4; q++) {
        const aie::vector<uint8, 32> v = aie::load_v<32>(t + 64 + 32 * q);
        const auto [z0, z1] = aie::interleave_zip(aie::bit_and(v, aie::broadcast<uint8, 32>(15)),
                                                  aie::downshift(aie::bit_and(v, aie::broadcast<uint8, 32>(240)), 4), 1);
        const aie::vector<uint8, 64> c = aie::add(aie::upshift(aie::concat(z0, z1), 1), aie::broadcast<uint8, 64>(1));
        aie::store_v(g_scb + 64 * q, aie::mul(aie::sub(biased64(c), aie::broadcast<bf16, 64>((bf16)128.0f)), splat8(aie::load_v<8>(d + 8 * q))).to_vector<bf16>());
    }
    // biased byte 64 +- m, m = 8 / 25 / 43 for code 0 / 1 / 2
    const aie::vector<uint8, 64> p0 = aie::broadcast<uint8, 64>(72), p1 = aie::broadcast<uint8, 64>(89), p2 = aie::broadcast<uint8, 64>(107),
                                 n0 = aie::broadcast<uint8, 64>(56), n1 = aie::broadcast<uint8, 64>(39), n2 = aie::broadcast<uint8, 64>(21);
    const aie::vector<float, 64> xn = aie::load_v<64>(g_xneg);
    float* __restrict o = g_t6;
    const lut_t L(256, t2_lut_ab, t2_lut_cd);
    aie::parallel_lookup<uint8, lut_t, aie::lut_oor_policy::truncate> lk(L, 0);
    AIE_LOOP_MIN_ITERATION_COUNT(32)
#pragma clang loop unroll_count(T2_IQ2_UNROLL)
    for (int r = 0; r < 32; r++) {
        const aie::vector<bf16, 64> S = splat8(aie::load_v<8>(g_scb + 8 * r));
        const aie::vector<uint8, 64> V = aie::vector_cast<uint8>(lk.fetch(aie::load_v<32>(idx + 32 * r)));   // 32 grid lookups
        aie::accum<accfloat, 64> p(xn);
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            const aie::vector<uint8, 64> f = aie::bit_and(V, aie::broadcast<uint8, 64>(3 << (2 * k)));
            const aie::mask<64> e1 = aie::eq(f, aie::broadcast<uint8, 64>(1 << (2 * k))), e2 = aie::eq(f, aie::broadcast<uint8, 64>(2 << (2 * k)));
            const aie::vector<uint8, 64> bp = aie::select(aie::select(p0, p1, e1), p2, e2), bn = aie::select(aie::select(n0, n1, e1), n2, e2);
            p = aie::mac(p, biased64(aie::select(bp, bn, aie::mask<64>::from_uint64(mk[4 * r + k]))), aie::load_v<64>(xp + 64 * k));
        }
        aie::store_v(o + slot6(r), red8(aie::mul(p.to_vector<bf16>(), S)));
    }
    acc_add6(acc);
}
