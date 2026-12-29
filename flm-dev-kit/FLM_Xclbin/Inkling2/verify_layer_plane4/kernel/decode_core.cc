// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stream core of the Inkling-2-Mini decode overlay. Everything arrives as a sequence of 4736-byte units (one Q4_K
// block each) on S2MM 1; a task starts with a header unit (int32 words, then the task's x at byte X_OFF), and its
// results leave as 96-float y units on MM2S 0. The core runs task after task and never returns.
//
// Tasks:
// (The verify overlay: only the ops below; the single-token ops of the decode overlay do not fit with OP_PROJ8.)
//   OP_GEMV_Q4K  [1] groups, [2] col blocks nc, x = nc * 256 bf16: y = W x for groups of 96 rows, the weights in the
//                NPU's block-triple order ([group][cb][3 row blocks], each block in q4k_to_npu order); one y unit
//                per group, row 32 b + i of the group at y[32 b + i]. fp32 accumulation of bf16 weights x bf16 x.
//   OP_EXPERT    x = 2304 bf16: one half of an expert (gate_up, situ, down), see below
//   OP_ROUTER    8 router rows (bf16 hi + lo, row-major: 2 units per row) times x hi + lo: one y unit of 8 logits
//   OP_TOPK      (core (0, 4)) the 128 logits to the hub, which routes; its ids and weights as one y unit
//   OP_PROJ      one header shared by all 16 channels: [1] nx, [2 + c] g0 | ng << 16 for channel c, [18 + m] end | xi
//                << 16 for matrix m (5 matrices; its end group, counted over all of them, and its x vector), int16
//                [46 + c] nd | xi << 8; then nx x vectors (2304 bf16 each) from X_OFF, padded to whole units. Channel
//                c runs groups g0 .. g0 + ng - 1 as OP_GEMV_Q4K (nc 9) with each group's x, then nd dense bf16 rows
//                (one unit each: 2304 bf16, then padding) times x vector xi as one more y unit (y[i] = row i); a
//                channel's groups and dense rows use at most 2 x vectors
//   OP_PROJ8     the 8-token Q4_K projection (verify): [1] ng groups, [2] ncb column blocks (K = 256 ncb), [3] reps (bench:
//                every weight block is computed reps times; 0 or 1: once); then the 8 tokens' x as 4 ncb chunks of
//                [token 8][64] bf16 from X_OFF. The channel runs ng groups of 96 rows over ncb column blocks (3 row
//                blocks each, the block-triple order of OP_GEMV_Q4K), and sends each group as 8 y units, one per token
//                (y[32 b + i] as OP_GEMV_Q4K). Weights stream once; the nibbles (q is exact) and the tokens' x are bfp16ebs8
//                (8 k per exponent), multiplied by mac_8x8_8x8T: C[row 8][token 8] per (hp, 32-column group), then
//                acc += bf16(C) S sc; the min term (M mn . the group sums of x) is one more 8 x 8 x 8 product per block
//   OP_UP        a loop controller's up projections: [1] nk controllers; the down projection's partials P[k][h][64]
//                (fp32, h: the x / message half) from X_OFF, padded to the unit; then channel c's units 9 nk c ..
//                9 nk c + 9 nk - 1, unit u = 16 rows of controller u / 144 as [64 ranks][16 forget | 16 gain] bf16
//                times g = bf16(P[k][0] + P[k][1]) (fp32 accumulation), out tanh of each; 3 units per y unit
//   op >= OP_GLUE the partner glue core runs the task (kernel/glue.hpp) on this core's ring and y buffers: the ring
//                and y indices go to rl, GL_GO starts it, GL_DONE gives the core back (OP_ATTN, row 3: meanwhile this core
//                scores the cache records for glue_up, kernel/attn_scores.hpp)

#include "aie_kernel_utils.h"
#include "common.hpp"
#include "attn_scores.hpp"

static constexpr int UNIT = 4736;
static constexpr int RING = 3;
static constexpr int X_OFF = 128;
static constexpr int OP_GEMV_Q4K = 2, OP_EXPERT = 3, OP_ROUTER = 4, OP_TOPK = 5, OP_PROJ = 6, OP_UP = 7, OP_PROJ8 = 8, OP_NOP = 9, OP_EXPERT8 = 10, OP_ROUTER8 = 11, OP_TOPK8 = 12, OP_GLUE = 16;
static constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;
static constexpr int HB_H2 = 4, HB_H3 = 5, HB_C2 = 6, HB_C3 = 7;   // the h exchange, locks of the row 3 tile
static constexpr int GL_GO = 8, GL_DONE = 9;                       // the glue core hand-off, own locks
static constexpr int TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;      // top-k with the hub, locks of the hub tile

// lane r * 8 + k = v[r]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> splat8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::transpose(aie::concat(v32, v32), 8, 8);
}

// lane r * 8 + k = v[k]
static inline __attribute__((always_inline)) aie::vector<bf16, 64> rep8(aie::vector<bf16, 8> v) {
    aie::vector<bf16, 16> v16 = aie::concat(v, v);
    aie::vector<bf16, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

// lane r * 8 + k = v[k], fp32
static inline __attribute__((always_inline)) aie::vector<float, 64> rep8f(aie::vector<float, 8> v) {
    aie::vector<float, 16> v16 = aie::concat(v, v);
    aie::vector<float, 32> v32 = aie::concat(v16, v16);
    return aie::concat(v32, v32);
}

using bfp_vec = aie::block_vector<bfp16ebs8, 64>;
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::accum<accfloat, 64> a) { return a.template to_vector<bfp16ebs8>(); }
static inline __attribute__((always_inline)) bfp_vec to_bfp(aie::vector<bf16, 64> v) { return aie::accum<accfloat, 64>(v).template to_vector<bfp16ebs8>(); }

// One Q4_K block times the 8 tokens' x of its column block (xt: its 32 bfp16 tiles [kt][token][k 8]; b2: the min
// tile [token][group 8] of the group sums), into acc[hp][row r 8][token 8] fp32 (hp as in gemv_block). ss: scratch
// for the scale splats (8 x 64 bf16).
static inline __attribute__((always_inline)) void gemv_block8(float* __restrict acc, const uint8* __restrict blk, const bfp16ebs8* __restrict xt, const bfp16ebs8* __restrict b2,
                               bf16* __restrict ss) {
    const bfp_vec bm = aie::block_vector_input_buffer_stream<bfp16ebs8, 64>(b2).pop();
    for (int hp = 0; hp < 4; hp++) {
        const int H = hp >> 1, par = hp & 1;
        const uint8* q = blk + 512 + 2048 * H + 1024 * par;
        aie::accum<accfloat, 64> t;
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 64 * hp), 0));
        const aie::vector<bf16, 64> a_sc = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4608) + 8 * hp))).to_vector<bf16>();
        for (int g = 0; g < 8; g++) aie::store_v(ss + 64 * g, splat8(aie::shuffle_down(a_sc, 8 * g).extract<8>(0)));
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        // min term: lane r * 8 + g = M[r] mn[r][g] (A [row][group]) times the group sums B [token][group]
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 256 + 64 * hp), 0));
        const aie::vector<bf16, 64> mn = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4672) + 8 * hp))).to_vector<bf16>();
        c = mac_8x8_8x8T(to_bfp(aie::transpose(mn, 8, 8)), bm, c);
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> xs(xt);
        for (int g = 0; g < 8; g++) {
            aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
            const uint8* qg = q + 128 * g;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j += 2) {
                const aie::vector<float, 128> f = aie::to_float(aie::vector_cast<uint4>(aie::load_v<64>(qg + 32 * j)), 0);
                aie::accum<accfloat, 64> a0, a1;
                a0.from_vector(f.extract<64>(0));
                a1.from_vector(f.extract<64>(1));
                const bfp_vec x0 = xs.pop();
                const bfp_vec x1 = xs.pop();
                p = mac_8x8_8x8T(to_bfp(a0), x0, p);
                p = mac_8x8_8x8T(to_bfp(a1), x1, p);
            }
            c = aie::mac(c, p.to_vector<bf16>(), aie::load_v<64>(ss + 64 * g));
        }
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// lane-wise fp32 of a bf16 vector
template <int N>
static inline __attribute__((always_inline)) aie::vector<float, N> to_f32(aie::vector<bf16, N> v) {
    aie::accum<accfloat, N> a(v);
    return a.template to_vector<float>();
}

// keeps the compiler from moving buffer accesses across a lock call (the other core writes those buffers)
static inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

using v16 = aie::vector<float, 16>;
static inline __attribute__((always_inline)) v16 fmul(v16 a, v16 b) { return aie::mul(a, b).to_vector<float>(); }
static inline __attribute__((always_inline)) v16 fmul(v16 a, float b) { return aie::mul(a, b).to_vector<float>(); }


// tanh in fp32: [7/6] Pade of x clamped to +-4.97 (abs error < 1e-4 everywhere, ~1e-7 for |x| < 2; the bf16 tanh
// of the AIE API is ~2 % off on small arguments, which situ hits through tanh(u / 25)); 1 / den is the API inverse
// with two Newton steps
static __attribute__((noinline)) v16 tanh_f32(v16 x) {
    x = aie::max(aie::min(x, 4.97f), -4.97f);
    const v16 x2 = fmul(x, x);
    const v16 num = fmul(x, aie::add(fmul(x2, aie::add(fmul(x2, aie::add(x2, 378.0f)), 17325.0f)), 135135.0f));
    const v16 den = aie::add(fmul(x2, aie::add(fmul(x2, aie::add(fmul(x2, 28.0f), 3150.0f)), 62370.0f)), 135135.0f);
    v16 r = aie::inv(den);
    r = fmul(r, aie::sub(aie::broadcast<float, 16>(2.0f), fmul(den, r)));
    r = fmul(r, aie::sub(aie::broadcast<float, 16>(2.0f), fmul(den, r)));
    return fmul(num, r);
}

// situ on 32 lanes: fp32 values as accum<accfloat, 32>; a product of two such values is 3 bf16 x bf16 -> fp32 products of
// the values' (hi, lo) bf16 splits (error ~ 2^-16), where the API's fp32 multiply is 9 products + 8 adds per 16 lanes.
using a32 = aie::accum<accfloat, 32>;
using b32 = aie::vector<bf16, 32>;
struct sp32 { b32 h, l; };
static inline __attribute__((always_inline)) sp32 split32(const a32& a) {
    sp32 s;
    s.h = a.to_vector<bf16>();
    s.l = aie::msc(a, s.h, aie::broadcast<bf16, 32>(1.0f)).to_vector<bf16>();
    return s;
}
static inline __attribute__((always_inline)) a32 cacc(float c) { a32 a; a.from_vector(aie::broadcast<float, 32>(c)); return a; }
static inline __attribute__((always_inline)) a32 mac3(a32 acc, const sp32& a, const sp32& b) {
    acc = aie::mac(acc, a.h, b.h);
    acc = aie::mac(acc, a.h, b.l);
    return aie::mac(acc, a.l, b.h);
}
static inline __attribute__((always_inline)) a32 mul3(const sp32& a, const sp32& b) {
    a32 acc = aie::mul(a.h, b.h);
    acc = aie::mac(acc, a.h, b.l);
    return aie::mac(acc, a.l, b.h);
}
struct pade { a32 num, den; };
// [7/6] Pade of tanh at x (|x| <= 4.97): num / den
static __attribute__((noinline)) pade pade_nd(const float* __restrict v, float sc, float lim) {
    aie::vector<float, 32> xv = aie::load_v<32>(v);
    xv = aie::max(aie::min(xv, lim), -lim);
    a32 xa; xa.from_vector(xv);
    sp32 x0 = split32(xa), x;
    {   // x = x0 * sc (sc = c_h + c_l)
        const bf16 ch = (bf16)sc, cl = (bf16)(sc - (float)ch);
        a32 t = aie::mul(x0.h, ch); t = aie::mac(t, x0.h, cl); t = aie::mac(t, x0.l, ch);
        x = split32(t);
    }
    const b32 one = aie::broadcast<bf16, 32>(1.0f);
    const sp32 x2 = split32(mul3(x, x));
    a32 t = cacc(378.0f);
    t = aie::mac(t, x2.h, one); t = aie::mac(t, x2.l, one);
    sp32 ts = split32(t);
    ts = split32(mac3(cacc(17325.0f), ts, x2));
    ts = split32(mac3(cacc(135135.0f), ts, x2));
    pade r;
    r.num = mul3(x, ts);
    const b32 c28 = aie::broadcast<bf16, 32>(28.0f);
    a32 d = cacc(3150.0f);
    d = aie::mac(d, x2.h, c28); d = aie::mac(d, x2.l, c28);
    ts = split32(d);
    ts = split32(mac3(cacc(62370.0f), ts, x2));
    r.den = mac3(cacc(135135.0f), ts, x2);
    return r;
}
// h[k] = situ(g[k], u[k]) = 50 tanh(g / 4) (1 + tanh(g / 2)) tanh(u / 25), n a multiple of 32; h rounded to bf16.
// The three [7/6] Pade tanh (num / den) share one reciprocal: 1 + tanh = (den + num) / den, so
// h = 50 num1 num3 (den2 + num2) / (den1 den2 den3) (the identity tanh(g / 2) from tanh(g / 4) costs accuracy: KLD x 4)
static __attribute__((noinline)) void situ(bf16* __restrict h, const float* __restrict g, const float* __restrict u, int n) {
    AIE_LOOP_NO_UNROLL
    for (int k = 0; k < n; k += 32) {
        const pade p1 = pade_nd(g + k, 0.25f, 19.88f), p2 = pade_nd(g + k, 0.5f, 9.94f), p3 = pade_nd(u + k, 0.04f, 124.25f);
        const sp32 d12 = split32(mul3(split32(p1.den), split32(p2.den)));
        const a32 den = mul3(d12, split32(p3.den));
        // 1 / den: the API inverse, one Newton step r += r (1 - den r)
        const aie::vector<float, 32> dv = den.to_vector<float>();
        aie::vector<float, 32> rv = aie::concat(aie::inv(dv.extract<16>(0)), aie::inv(dv.extract<16>(1)));
        a32 ra; ra.from_vector(rv);
        const sp32 rs = split32(ra), ds = split32(den);
        a32 e = cacc(1.0f);
        e = aie::msc(e, ds.h, rs.h); e = aie::msc(e, ds.h, rs.l); e = aie::msc(e, ds.l, rs.h);
        const sp32 es = split32(e);
        a32 rn = ra;
        rn = aie::mac(rn, rs.h, es.h); rn = aie::mac(rn, rs.h, es.l); rn = aie::mac(rn, rs.l, es.h);
        const sp32 r = split32(rn);
        // 50 (den2 + num2)
        const b32 one = aie::broadcast<bf16, 32>(1.0f), c50 = aie::broadcast<bf16, 32>(50.0f);
        a32 sum = p2.den;
        const sp32 n2 = split32(p2.num);
        sum = aie::mac(sum, n2.h, one); sum = aie::mac(sum, n2.l, one);
        const sp32 s0 = split32(sum);
        a32 s50 = aie::mul(s0.h, c50); s50 = aie::mac(s50, s0.l, c50);
        const sp32 a = split32(mul3(split32(p1.num), split32(p3.num)));
        const sp32 nn = split32(mul3(a, split32(s50)));
        aie::store_v(h + k, mul3(nn, r).to_vector<bf16>());
    }
}

// sc: one scratch buffer every op carves its work areas from (the ops never overlap in time on a core), bytes.
// OP_PROJ8: the 8 tokens' x as bfp16 tiles takes most of the tile (K up to 3072). OP_EXPERT8 (K 2304, then 1280):
// x tiles, the min tiles, the accumulators of two groups, the scale splats / h staging, and the landing zone L of h
// (all 8 tokens, bfp tiles [kt][token][k 8], K padded to 1280, then the group sums): both cores of a column write
// their half of h into both landing zones.
static constexpr int P8_X = 0, P8_B2 = 27648, P8_ACC = 28544, P8_SS = 31616, P8_STG = 33664;
static constexpr int E_X = 0, E_B2 = 20736, E_ACC = 21632, E_HB = 27776, E_L = 29568, E_GS = 41088, SC_BYTES = 44800;
static constexpr int P8_GS = P8_ACC;   // the group sums of x (fp32, [8][K / 32]) live in acc and ss until the min tiles are built
static constexpr int R_XH = 0, R_XL = 20736, R_STG = 41472;       // OP_ROUTER8: x hi / lo tiles, staging
static constexpr int T_RAW = 0, T_BIAS = 6144;                    // OP_TOPK8 staging
static constexpr int TK_IDS = 1152, TK_WTS = 1216, TK_UNION = 1280, TK_NU = 1344, TK_OVF = 1345;   // int32 words of the hub's tk buffer
static constexpr int L_TILES = 160;    // tiles of h (8 tokens x 8 k each): 1152 real + zero padding to 1280

extern "C" __attribute__((minsize)) void decode_core(uint8* w0, uint8* w1, uint8* w2, float* y0, float* y1, uint8* sc, uint8* scp,
                            int32_t* tkb, int32_t row, volatile int32_t* rl,
                            uint16_t* lut_ab, uint16_t* lut_cd) {
    aie::set_rounding(aie::rounding_mode::conv_even);
#if defined(PLANE4_KV)
    inkling2_tq4::init_lut(lut_ab, lut_cd);
#endif
    const int ch = row;   // the shim channel feeding this core: col + 8 row
    row >>= 3;
    uint8* const W[RING] = {w0, w1, w2};
    float* const Y[2] = {y0, y1};
    int wi = 0, yi = 0;
    auto take = [&]() -> const uint8* { _lock_acquire(W_CONS); return W[wi]; };
    auto give = [&]() { _lock_release(W_PROD); if (++wi == RING) wi = 0; };
    auto y_get = [&]() -> float* { _lock_acquire(Y_PROD); return Y[yi]; };
    auto y_put = [&]() { _lock_release(Y_CONS); yi ^= 1; };
    // the task's inputs after the header words: n bytes (multiples of 32) from X_OFF on, continuing into the
    // following units (d null: skip them); `cur` / `off` = where the next read starts
    const uint8* cur = nullptr;
    int off = 0;
    auto read = [&](uint8* d, int n) __attribute__((noinline)) {
        while (n > 0) {
            if (off == UNIT) { give(); cur = take(); off = 0; }
            const int k = n < UNIT - off ? n : UNIT - off;
            if (d) {
                for (int i = 0; i < k; i += 32) aie::store_v(d + i, aie::load_v<32>(cur + off + i));
                d += k;
            }
            n -= k; off += k;
        }
    };
    // the 8 tokens' x (ncb column blocks; host layout [64-column chunk][token 8][64] bf16) as bfp16 tiles xt, and the
    // min tiles b2 of their 32-column group sums; gs, stg: scratch (gs: 8 x 8 ncb floats, stg: 1024 bytes)
    auto load_x = [&](int ncb, bfp16ebs8* xt, float* gs, uint8* stg, bool fin) __attribute__((noinline)) {
        const bfloat16 one = bfloat16(1.0f);
        const int gpr = ncb * 8;
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo(xt);
        for (int c = 0; c < ncb * 4; c++) {
            read(stg, 1024);
            const bf16* sg = (const bf16*)stg;
            for (int s = 0; s < 8; s++) {
                aie::vector<bf16, 16> v0 = aie::concat(aie::load_v<8>(sg + 8 * s), aie::load_v<8>(sg + 64 + 8 * s));
                aie::vector<bf16, 16> v1 = aie::concat(aie::load_v<8>(sg + 128 + 8 * s), aie::load_v<8>(sg + 192 + 8 * s));
                aie::vector<bf16, 16> v2 = aie::concat(aie::load_v<8>(sg + 256 + 8 * s), aie::load_v<8>(sg + 320 + 8 * s));
                aie::vector<bf16, 16> v3 = aie::concat(aie::load_v<8>(sg + 384 + 8 * s), aie::load_v<8>(sg + 448 + 8 * s));
                xo << to_bfp(aie::concat(aie::concat(v0, v1), aie::concat(v2, v3)));
            }
            if (gs)
            for (int m = 0; m < 8; m++)
                for (int hh = 0; hh < 2; hh++)
                    gs[m * gpr + 2 * c + hh] = aie::reduce_add(aie::mul(aie::load_v<32>(sg + 64 * m + 32 * hh), one).to_vector<float>());
        }
        if (fin) give();
    };
    // the min tiles [token][group 8] per column block from the group sums gs [8][8 ncb]
    auto build_b2 = [&](int ncb, bfp16ebs8* b2, const float* gs) __attribute__((noinline)) {
        const int gpr = ncb * 8;
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> bo(b2);
        for (int cb = 0; cb < ncb; cb++) {
            aie::vector<float, 16> a0 = aie::concat(aie::load_v<8>(gs + 0 * gpr + 8 * cb), aie::load_v<8>(gs + 1 * gpr + 8 * cb));
            aie::vector<float, 16> a1 = aie::concat(aie::load_v<8>(gs + 2 * gpr + 8 * cb), aie::load_v<8>(gs + 3 * gpr + 8 * cb));
            aie::vector<float, 16> a2 = aie::concat(aie::load_v<8>(gs + 4 * gpr + 8 * cb), aie::load_v<8>(gs + 5 * gpr + 8 * cb));
            aie::vector<float, 16> a3 = aie::concat(aie::load_v<8>(gs + 6 * gpr + 8 * cb), aie::load_v<8>(gs + 7 * gpr + 8 * cb));
            aie::accum<accfloat, 64> a;
            a.from_vector(aie::concat(aie::concat(a0, a1), aie::concat(a2, a3)));
            bo << to_bfp(a);
        }
    };
    // one group (ncb column blocks of 3 row blocks) of weights times the 8 tokens' x tiles into acc [block 3][256], reps times (bench)
    auto group8 = [&](float* acc8, int ncb, const bfp16ebs8* xt, const bfp16ebs8* b2, bf16* ss8, int reps) __attribute__((noinline)) {
        for (int cb = 0; cb < ncb; cb++)
            for (int b = 0; b < 3; b++) {
                const uint8* blk = take();
                for (int r = 0; r < reps; r++) gemv_block8(acc8 + 256 * b, blk, (const bfp16ebs8*)((const uint8*)xt + 32 * 72 * cb), (const bfp16ebs8*)((const uint8*)b2 + 72 * cb), ss8);
                give();
            }
    };
    // a group's accumulators (3 blocks) as 8 y units, one per token (y[32 b + i] as OP_GEMV_Q4K)
    auto emit8 = [&](const float* acc8) __attribute__((noinline)) {
        for (int m = 0; m < 8; m++) {
            float* y = y_get();
            for (int s = 0; s < 12; s++) {
                const int b = s >> 2, H = (s >> 1) & 1, par = s & 1;
                for (int r = 0; r < 8; r++) y[32 * b + 16 * H + 2 * r + par] = acc8[64 * s + 8 * r + m];
            }
            y_put();
        }
    };
    for (;;) {
        cur = take();
        const volatile int* h = (const volatile int*)cur;
        const int op = h[0], a1 = h[1], a2 = h[2];
        off = X_OFF;
        if (op == OP_PROJ8) {
            const int ng = a1, ncb = a2, reps = h[3] > 1 ? h[3] : 1;
            bfp16ebs8* const xt = (bfp16ebs8*)(sc + P8_X);
            bfp16ebs8* const b2 = (bfp16ebs8*)(sc + P8_B2);
            bf16* const ss8 = (bf16*)(sc + P8_SS);
            float* const acc8 = (float*)(sc + P8_ACC);
            float* const gs = (float*)(sc + P8_GS);   // [token][group]
            load_x(ncb, xt, gs, sc + P8_STG, true);
            build_b2(ncb, b2, gs);
            for (int g = 0; g < ng; g++) {
                for (int i = 0; i < 12 * 64; i += 64) aie::store_v(acc8 + i, aie::zeros<float, 64>());
                group8(acc8, ncb, xt, b2, ss8, reps);
                emit8(acc8);
            }
        } else if (op == OP_EXPERT8) {
            // one half (row) of an expert for 8 tokens: x = 8 x 2304 bf16 after the header (OP_PROJ8's layout), then gate_up
            // groups 12 row .. 12 row + 11 (row blocks 2 j = gate, 2 j + 1 = up), situ per pair of groups (3 gate + 3 up
            // blocks = 96 values of h), the halves of h meet in the landing zones, then down groups 12 row .. 12 row + 11
            // over the whole h: 12 groups x 8 tokens = 96 y units
            bfp16ebs8* const xt = (bfp16ebs8*)(sc + E_X);
            bfp16ebs8* const b2 = (bfp16ebs8*)(sc + E_B2);
            float* const acc8 = (float*)(sc + E_ACC);
            bf16* const ss8 = (bf16*)(sc + E_HB);
            bf16* const hbf = (bf16*)(sc + E_HB);                  // h of a pair of groups [block 3][hp 4][r 8][token 8]
            uint8* const L = sc + E_L;
            uint8* const Lp = scp + E_L;
            float* const gsL = (float*)(sc + E_GS);                // [token][40 groups of 32 columns]
            float* const gsP = (float*)(scp + E_GS);
            load_x(9, xt, acc8, (uint8*)acc8 + 2304, true);
            build_b2(9, b2, acc8);
            // the peer finished reading the landing zones of the last round
            if (row == 0) _lock_acquire(HB_C3); else _down_lock_acquire(HB_C2);
            mem_barrier();
            for (int p = 0; p < 6; p++) {
                for (int i = 0; i < 24 * 64; i += 64) aie::store_v(acc8 + i, aie::zeros<float, 64>());
                for (int gi = 0; gi < 2; gi++) group8(acc8 + 768 * gi, 9, xt, b2, ss8, 1);
                for (int t = 0; t < 3; t++) situ(hbf + 256 * t, acc8 + 512 * t, acc8 + 512 * t + 256, 256);
                // group sums of h (the min terms of the down projection): block t = one group of 32 columns
                for (int t = 0; t < 3; t++) {
                    aie::vector<float, 16> sv = aie::zeros<float, 16>();
                    for (int q = 0; q < 16; q++) sv = aie::add(sv, to_f32<16>(aie::load_v<16>(hbf + 256 * t + 16 * q)));
                    alignas(32) float tmp[8];
                    aie::store_v(tmp, aie::add(sv.extract<8>(0), sv.extract<8>(1)));
                    const int gam = 18 * row + 3 * p + t;
                    for (int m = 0; m < 8; m++) { gsL[m * 40 + gam] = tmp[m]; gsP[m * 40 + gam] = tmp[m]; }
                }
                mem_barrier();
                {
                    const uint16_t* hu = (const uint16_t*)hbf;
                    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xo((bfp16ebs8*)(L + 72 * (72 * row + 12 * p)));
                    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> xp((bfp16ebs8*)(Lp + 72 * (72 * row + 12 * p)));
                    for (int kt = 0; kt < 12; kt++) {
                        // tile kt = 8 rows k (8 contiguous tokens m each) transposed to [token][k]
                        aie::vector<bf16, 64> tv;
                        {
                            const uint16_t* hb = hu + (kt >> 2) * 256 + 128 * ((kt >> 1) & 1) + 32 * (kt & 1);
                            for (int k = 0; k < 8; k++)
                                tv.insert(k, aie::load_v<8>((const bf16*)(hb + 64 * (k & 1) + 8 * (k >> 1))));
                        }
                        const bfp_vec bv = to_bfp(aie::transpose(tv, 8, 8));
                        xo << bv;
                        xp << bv;
                    }
                }
            }
            // zero padding of h: tiles 144 .. 159 and the group sums 36 .. 39
            for (int i = 0; i < 72 * 16; i += 32) aie::store_v(L + 72 * 144 + i, aie::zeros<uint8, 32>());
            for (int m = 0; m < 8; m++) for (int g = 36; g < 40; g++) gsL[m * 40 + g] = 0.0f;
            mem_barrier();
            if (row == 0) { _lock_release(HB_H2); _lock_acquire(HB_H3); } else { _down_lock_release(HB_H3); _down_lock_acquire(HB_H2); }
            mem_barrier();
            build_b2(5, b2, gsL);
            for (int g = 0; g < 12; g++) {
                for (int i = 0; i < 12 * 64; i += 64) aie::store_v(acc8 + i, aie::zeros<float, 64>());
                group8(acc8, 5, (const bfp16ebs8*)L, b2, ss8, 1);
                emit8(acc8);
            }
            mem_barrier();
            if (row == 0) _lock_release(HB_C2); else _down_lock_release(HB_C3);
        } else if (op == OP_ROUTER8) {
            // 8 router rows (all K = 2304) for the 8 tokens: x hi then x lo (bf16, OP_PROJ8's layout, after the header, padded
            // to whole units), then 9 units of weights: per k tile of 8 the bfp16ebs8 tiles [8 rows][8 k] of the
            // row's hi and then lo part (w = hi + lo, 32 tile pairs = 4608 bytes per unit). logit = Whi xhi + Whi xlo + Wlo xhi
            // by mac_8x8_8x8T into one accumulator; one y unit, y[8 row + token]
            bfp16ebs8* const xh = (bfp16ebs8*)(sc + R_XH);
            bfp16ebs8* const xl = (bfp16ebs8*)(sc + R_XL);
            load_x(18, xh, nullptr, sc + R_STG, true);
            aie::accum<accfloat, 64> c = aie::zeros<accfloat, 64>(), c1 = c, c2 = c;
            for (int u = 0; u < 9; u++) {
                const uint8* blk = take();
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sw((const bfp16ebs8*)blk);
                aie::block_vector_input_buffer_stream<bfp16ebs8, 64> sh((const bfp16ebs8*)((const uint8*)xh + 32 * 72 * u)), sl((const bfp16ebs8*)((const uint8*)xl + 32 * 72 * u));
                for (int i = 0; i < 32; i++) {
                    const bfp_vec ah = sw.pop(), al = sw.pop(), bh = sh.pop(), bl = sl.pop();
                    c = mac_8x8_8x8T(ah, bh, c);
                    c1 = mac_8x8_8x8T(ah, bl, c1);
                    c2 = mac_8x8_8x8T(al, bh, c2);
                }
                give();
            }
            float* y = y_get();
            aie::store_v(y, aie::add(aie::add(c.to_vector<float>(), c1.to_vector<float>()), c2.to_vector<float>()));
            y_put();
#ifdef HN
        } else if (op == OP_TOPK8) {
            // core (0, 4): bias (128 fp32) after the header, then the 16 router y units (96 floats each, logit of row r token
            // m of channel c at [8 r + m]) as 6144 contiguous bytes; the hub routes the 8 tokens (mode 2) and the ids,
            // weights and the union of the experts come back as 3 y units: [ids int32 8 x 8][nu][overflow], [weights 8 x 8],
            // [union int32 48]. tk = [logits 8 x 128][bias 128][ids 64][weights 64][union 64: 48 used][nu]
            // header word 2 = 1: the host routed, raw = [ids int32 64][weights 64][union int32 64: 48 used][nu][overflow],
            // taken as the routing as it is (the hub is not started)
            float* const raw = (float*)(sc + T_RAW);
            float* const bias = (float*)(sc + T_BIAS);
            read((uint8*)bias, 512);
            read((uint8*)raw, 6144);
            give();
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            if (a2 == 1) {
                const int32_t* const ri = (const int32_t*)raw;
                for (int i = 0; i < 64; i += 16) {
                    aie::store_v(tkb + TK_IDS + i, aie::load_v<16>(ri + i));
                    aie::store_v(tkb + TK_WTS + i, aie::load_v<16>(ri + 64 + i));
                    aie::store_v(tkb + TK_UNION + i, aie::load_v<16>(ri + 128 + i));
                }
                tkb[TK_NU] = ri[192];
                tkb[TK_OVF] = ri[193];
                mem_barrier();
            } else {
            float* const tk = (float*)tkb;
            for (int c = 0; c < 16; c++)
                for (int r = 0; r < 8; r++)
                    for (int m = 0; m < 8; m++) tk[128 * m + 8 * c + r] = raw[96 * c + 8 * r + m];
            for (int i = 0; i < 128; i += 16) aie::store_v(tk + 1024 + i, aie::load_v<16>(bias + i));
            mem_barrier();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            mem_barrier();
            }
            // header word 1 = copies of the 3 y units (one per row's A-mix stream; 0: one)
            for (int rp = 0, nrp = a1 > 0 ? a1 : 1; rp < nrp; rp++) {
            float* y = y_get();
            for (int i = 0; i < 64; i += 16) aie::store_v((int32_t*)y + i, aie::load_v<16>(tkb + TK_IDS + i));
            ((int32_t*)y)[64] = tkb[TK_NU];
            ((int32_t*)y)[65] = tkb[TK_OVF];
            y_put();
            y = y_get();
            for (int i = 0; i < 64; i += 16) aie::store_v(y + i, aie::load_v<16>((const float*)tkb + TK_WTS + i));
            y_put();
            y = y_get();
            for (int i = 0; i < 48; i += 16) aie::store_v((int32_t*)y + i, aie::load_v<16>(tkb + TK_UNION + i));
            y_put();
            }
            mem_barrier();
            _up_lock_release(TK_PROD);
#endif
        } else if (op == OP_NOP) {
            // an expert slot with no expert this round: 96 zero y units
            give();
            for (int u = 0; u < 96; u++) {
                float* y = y_get();
                for (int i = 0; i < 96; i += 16) aie::store_v(y + i, aie::zeros<float, 16>());
                y_put();
            }
        } else if (op >= OP_GLUE) {
            rl[0] = wi;
            rl[1] = yi;
            mem_barrier();
            _lock_release(GL_GO);
#ifndef HN
            if (op == attn_sc::OP_ATTN && row == 0) {
                // glue_up's OP_ATTN: score the cache records (kernel/attn_scores.hpp) once glue_up has filled sc and handed over
                // the parameters; each unit taken here (W_CONS) is given back by glue_up
                _lock_acquire(attn_sc::H_GO);
                mem_barrier();
                const int P = rl[2], nk = rl[3], ring = rl[4], hr = rl[5];
                int hw = rl[6], mk = 0;
                const float* const b = (const float*)sc;
#if defined(PLANE4_KV)
                // the plane4 carrier holds 16 keys; the KPU=8 softmax / mailbox
                // layout is kept by scoring it as two 8-key halves. W_CONS is
                // taken once per carrier, M_FREE / M_FULL per half.
                const int head_hi = ch & 1;   // this column's KV head half
                for (AIE_LOCK_LOOP_CTR s0 = 0; s0 < nk; s0 += 16) {
                    _lock_acquire(W_CONS);
                    for (int half = 0; half < 2 && s0 + attn_sc::KPU * half < nk; half++) {
                        _lock_acquire(attn_sc::M_FREE);
                        mem_barrier();
                        attn_sc::score_unit((float*)sc + attn_sc::S_MB + attn_sc::S_SLOT * mk, b, W[hw], P, s0, nk, ring, hr,
                                            head_hi, attn_sc::KPU * half, lut_ab, lut_cd);
                        mem_barrier();
                        _lock_release(attn_sc::M_FULL);
                        mk ^= 1;
                    }
                    if (++hw == RING) hw = 0;
                }
                // self-attend scores of the just-packed rows (K chunk at sc + S_SELF)
                _lock_acquire(attn_sc::M_FREE);
                mem_barrier();
                attn_sc::score_self_unit((float*)sc + attn_sc::S_MB + attn_sc::S_SLOT * mk, b, head_hi, lut_ab, lut_cd);
                mem_barrier();
                _lock_release(attn_sc::M_FULL);
                mk ^= 1;
#else
                for (AIE_LOCK_LOOP_CTR s0 = 0; s0 < nk; s0 += attn_sc::KPU) {
                    _lock_acquire(W_CONS);
                    _lock_acquire(attn_sc::M_FREE);
                    mem_barrier();
                    attn_sc::score_unit((float*)sc + attn_sc::S_MB + attn_sc::S_SLOT * mk, b, W[hw], P, s0, nk, ring, hr, 0, 0, lut_ab, lut_cd);
                    mem_barrier();
                    _lock_release(attn_sc::M_FULL);
                    if (++hw == RING) hw = 0;
                    mk ^= 1;
                }
#endif
            }
#endif
            _lock_acquire(GL_DONE);
            mem_barrier();
            wi = rl[0];
            yi = rl[1];
        }
    }
}
