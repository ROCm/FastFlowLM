// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Stream core of the Qwen4-35B-A3B decode overlay. Everything arrives as a sequence of 4736-byte units on S2MM 1;
// a task starts with a header unit (int32 words, then the task's x at byte X_OFF, continuing into the next units
// when it is longer), and its results leave as y units (up to 96 floats) on MM2S 0. The core runs task after task
// and never returns.
//
// Weight units: a Q4_K block of 32 rows x 256 columns (q4k_to_npu order, 4736 bytes), or a Q8_0 half block of
// 16 rows x 256 columns (q8_to_npu order: bf16 d[8 groups][16 rows] (256 bytes), int8 q[2 hp][32 kt][8 r][8 k]
// (row 8 hp + r, column 8 kt + k; 4096 bytes), 384 bytes padding).
//
// Tasks:
//   OP_SINK      [1] n units follow; y = (n, the sum of their first bytes): stream tests
//   OP_GEMV_Q4K  [1] groups, [2] col blocks nc, [3] row blocks per group nb (1-3), x = nc * 256 bf16: y = W x, the
//                weights as [group][cb][nb blocks]; one y unit per group, row 32 b + i of the group at y[32 b + i]
//   OP_GEMV_Q8   the same for Q8_0 half blocks, nb 1-6: row 16 b + i of the group at y[16 b + i]. Word 0 | PACKED
//                (also OP_YX): the half blocks come without their padding (4352 bytes each, back to back across
//                units), the last unit filled up to its end
//   OP_YX        OP_GEMV_Q8 ([1]-[3] as there) whose x is made here from the y units of an earlier Q8 round of the
//                same run, which follow the header unit: [4] its splits S, [5] its groups per channel Gd, [6] its nb,
//                [7] its y bytes (16 Gd 96 floats, <= 8 KB), [8] its rows R (<= 1024, n x a multiple of 256), [9] glu;
//                v = the R rows (splits summed): x = bf16(silu(v)) (R = 256 nc, the mHC down -> up; the host folds
//                the mHC scale into the down weights), glu: bf16(silu(v[:R/2]) v[R/2:]) (R = 512 nc, the shared
//                expert's gate | up -> down)
//   OP_DOT       [1] rows nd, [2] length n (a multiple of 64, <= 2304), [3] 1: x as bf16 hi then lo (2 n each),
//                0: hi only; then nd units, one bf16 row each: y[i] = row i . x, fp32 accumulation, 96 per y unit
//   OP_EXPERT    x = 2048 bf16: half `row` of one expert (Q4_K): gate / up, silu(gate) up, the halves of h meet in
//                hb, then the down rows of the half, see below
//   OP_TOPK      (core (0, 4)) [1] channels nc: 2 units of their y units (nc x 96 floats, 16 router logits at the
//                start of each); the hub routes (softmax top 8) and dispatches the experts; the ids (int32) and
//                weights come back as one y unit. [1] 0: a command poll of the hub's persistent decode: the header
//                unit's first 4608 bytes go to tk as they are, no y
//   op >= OP_GLUE the partner glue core runs the task (kernel/glue.hpp) on this core's ring and y buffers: the ring
//                and y indices go to rl, GL_GO starts it, GL_DONE gives the core back

#include "aie_kernel_utils.h"
#include "common.hpp"
#include "router_math.hpp"

static constexpr int UNIT = 4736;
static constexpr int RING = 4;
static constexpr int X_OFF = 128;
static constexpr int Q8_BYTES = 4352;   // a Q8_0 half block without its padding
static constexpr int PACKED = 0x100;    // header word 0: the op's Q8_0 weights come packed
static constexpr int OP_SINK = 1, OP_GEMV_Q4K = 2, OP_EXPERT = 3, OP_DOT = 4, OP_TOPK = 5, OP_GEMV_Q8 = 8, OP_YX = 9, OP_GLUE = 16;
static constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;
static constexpr int HB_H2 = 4, HB_H3 = 5, HB_C2 = 6, HB_C3 = 7;   // the h exchange, locks of the row 3 tile
static constexpr int GL_GO = 8, GL_DONE = 9;                       // the glue core hand-off, own locks
static constexpr int TK_PROD = 13, TK_CONS = 14, TK_DONE = 15;      // top-k with the hub, locks of the hub tile
static constexpr int FF = 512, HF = FF / 2;   // expert width, per half
static constexpr int NE = 256;                // experts
static constexpr uint8 Q4_BIASED_EXP_BYTE = 0x43;   // 0x43 << 8 | q is the bf16 128 + q
static constexpr int NIBBLE_BIAS = 128;

static inline __attribute__((always_inline)) aie::vector<bf16, 64> q4_biased(aie::vector<uint8, 64> nib, aie::vector<uint8, 64> hi) {
    return aie::vector_cast<bf16>(aie::concat(aie::interleave_zip(nib, hi, 1)));
}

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

// The column block's x laid out for the block kernels: xr[kt] = rep8(x[8 kt .. 8 kt + 8]) (32 x 64 bf16); for Q4_K
// (q4) also xnr[g] = rep8 of the 8 values -128 sum_{kt of group g} x[8 kt + k] (8 x 64 fp32) and xs[g] = the
// group's x sum.
static void prep_x(bf16* __restrict xr, float* __restrict xnr, bf16* __restrict xs, const bf16* __restrict xc, bool q4) {
    for (int kt = 0; kt < 32; kt++) aie::store_v(xr + 64 * kt, rep8(aie::load_v<8>(xc + 8 * kt)));
    if (!q4) return;
    const bfloat16 nb = bfloat16(-NIBBLE_BIAS), one = bfloat16(1.0f);
    aie::vector<float, 16> tot = aie::zeros<float, 16>();
    for (int g = 0; g < 8; g++) {
        const bf16* xg = xr + 256 * g;
        aie::accum<accfloat, 64> t = aie::mul(aie::load_v<64>(xg), nb);
        t = aie::mac(t, aie::load_v<64>(xg + 64), nb);
        t = aie::mac(t, aie::load_v<64>(xg + 128), nb);
        t = aie::mac(t, aie::load_v<64>(xg + 192), nb);
        aie::store_v(xnr + 64 * g, t.to_vector<float>());
        aie::accum<accfloat, 16> u = aie::mul(aie::load_v<16>(xg), one);
        u = aie::mac(u, aie::load_v<16>(xg + 64), one);
        u = aie::mac(u, aie::load_v<16>(xg + 128), one);
        u = aie::mac(u, aie::load_v<16>(xg + 192), one);
        tot[g] = aie::reduce_add(u.to_vector<float>().extract<8>(0));
    }
    aie::accum<accfloat, 16> ta;
    ta.from_vector(tot);
    aie::store_v(xs, rep8(ta.to_vector<bf16>().extract<8>(0)));   // lane r * 8 + g = the group sum
}

// One Q4_K block (q4k_to_npu order) times the 256 x of its column block, into acc[hp][r 8][k 8] (hp = 2 H + par,
// row 16 H + 2 r + par of the block), fp32. Per 32-column group g the nibbles are used as the exact bf16 128 + q:
// p = sum (128 + q) x over the group, started at -128 sum x (xnr, fp32) so p = sum q x, then acc += bf16(p) * S sc.
// The min term M mn sum x goes in once per block from the group sums xs (lane r * 8 + g; the final reduce adds
// over the 8 lanes of a row whatever their meaning). ss: scratch for the scale splats (16 x 64 bf16).
static inline void gemv_q4k(float* __restrict acc, const uint8* __restrict blk, const float* __restrict xnr,
                            const bf16* __restrict xs, const bf16* __restrict xr, bf16* __restrict ss) {
    const aie::vector<uint8, 64> hi = aie::broadcast<uint8, 64>(Q4_BIASED_EXP_BYTE);
    const aie::vector<bf16, 64> xs8 = aie::load_v<64>(xs);
    for (int hp = 0; hp < 4; hp++) {
        const int H = hp >> 1, par = hp & 1;
        const uint8* q = blk + 512 + 2048 * H + 1024 * par;
        aie::accum<accfloat, 64> t;
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 64 * hp), 0));
        const aie::vector<bf16, 64> a_sc = aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4608) + 8 * hp))).to_vector<bf16>();
        for (int g = 0; g < 8; g++) aie::store_v(ss + 64 * g, splat8(aie::shuffle_down(a_sc, 8 * g).extract<8>(0)));
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        // min term: lanes r * 8 + g
        t.from_vector(aie::to_float(aie::load_v<64>(blk + 256 + 64 * hp), 0));
        c = aie::mac(c, aie::transpose(aie::mul(t.to_vector<bf16>(), rep8(aie::load_v<8>((const bf16*)(blk + 4672) + 8 * hp))).to_vector<bf16>(), 8, 8), xs8);
        AIE_LOOP_RANGE(8, 8)
        for (int g = 0; g < 8; g++) {
            aie::accum<accfloat, 64> p(aie::load_v<64>(xnr + 64 * g));
            const bf16* xg = xr + 256 * g;
            const uint8* qg = q + 128 * g;
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j += 2) {
                aie::vector<uint8, 128> u = aie::unpack(aie::vector_cast<uint4>(aie::load_v<64>(qg + 32 * j)));
                p = aie::mac(p, q4_biased(u.extract<64>(0), hi), aie::load_v<64>(xg + 64 * j));
                p = aie::mac(p, q4_biased(u.extract<64>(1), hi), aie::load_v<64>(xg + 64 * j + 64));
            }
            c = aie::mac(c, p.to_vector<bf16>(), aie::load_v<64>(ss + 64 * g));
        }
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// One Q8_0 half block (q8_to_npu order) times the 256 x of its column block, into acc[hp][r 8][k 8] (row 8 hp + r),
// fp32. Per 32-column group g: p = sum q x (int8 as exact bf16, fp32 accumulation), then acc += p * d[g][row] with p
// as two bf16 limbs (~17 bits, the Q8 lm_head's precision).
static inline void gemv_q8(float* __restrict acc, const uint8* __restrict blk, const bf16* __restrict xr) {
    const bf16* d = (const bf16*)blk;
    for (int hp = 0; hp < 2; hp++) {
        const int8* q = (const int8*)(blk + 256 + 2048 * hp);
        aie::accum<accfloat, 64> c(aie::load_v<64>(acc + 64 * hp));
        AIE_LOOP_RANGE(8, 8)
        for (int g = 0; g < 8; g++) {
            aie::accum<accfloat, 64> p = aie::zeros<accfloat, 64>();
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                aie::accum<accfloat, 64> w;
                w.from_vector(aie::to_float(aie::load_v<64>(q + 256 * g + 64 * j), 0));
                p = aie::mac(p, w.to_vector<bf16>(), aie::load_v<64>(xr + 256 * g + 64 * j));
            }
            const aie::vector<float, 64> pf = p.to_vector<float>();
            const aie::vector<bf16, 64> p0 = aie::accum<accfloat, 64>(pf).to_vector<bf16>();
            const aie::vector<float, 64> r = aie::sub(pf, aie::accum<accfloat, 64>(p0).to_vector<float>());
            const aie::vector<bf16, 64> s = splat8(aie::load_v<8>(d + 16 * g + 8 * hp));
            c = aie::mac(c, p0, s);
            c = aie::mac(c, aie::accum<accfloat, 64>(r).to_vector<bf16>(), s);
        }
        aie::store_v(acc + 64 * hp, c.to_vector<float>());
    }
}

// keeps the compiler from moving buffer accesses across a lock call (the other core writes those buffers)
static inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

// h[k] = silu(g[k]) u[k] = g u / (1 + e^-g), n a multiple of 16; fp32 (router_math's exp), h rounded to bf16.
// t: scratch of n floats.
static void silu_glu(bf16* __restrict h, const float* __restrict g, const float* __restrict u, float* __restrict t, int n) {
    AIE_LOOP_NO_UNROLL
    for (int k = 0; k < n; k += 16) {
        const aie::vector<float, 16> gv = aie::load_v<16>(g + k);
        aie::store_v(t + k, aie::mul(gv, aie::load_v<16>(u + k)).to_vector<float>());
    }
    router_math::sigmoid_f32<HF>(t + HF, g);
    AIE_LOOP_NO_UNROLL
    for (int k = 0; k < n; k += 16)
        aie::store_v(h + k, aie::mul(aie::load_v<16>(t + k), aie::load_v<16>(t + HF + k)).to_vector<bf16>());
}

extern "C" __attribute__((minsize)) void decode_core(uint8* w0, uint8* w1, uint8* w2, uint8* w3, float* y0, float* y1, bf16* x, float* acc,
                            float* xnr, bf16* xs, bf16* xr, bf16* ss, float* gu, bf16* hb, int32_t* tk, int32_t row,
                            volatile int32_t* rl) {
    aie::set_rounding(aie::rounding_mode::conv_even);
    row >>= 3;   // the shim channel feeding this core is col + 8 row
    uint8* const W[RING] = {w0, w1, w2, w3};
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
    // y = W x for groups of nb row units (nc column blocks); each group's rows as a y unit, or (to_gu) into gu as
    // gate / up rows of the expert half (row block 2 j = gate j, 2 j + 1 = up j). pk: Q8_0 half blocks back to back
    // (no padding), the last unit filled up to its end
    auto gemv = [&](int groups, int nc, int nb, bool q4, bool to_gu, const bf16* xv, bool pk) __attribute__((noinline)) {
        const int rows = q4 ? 32 : 16, slices = rows / 8;
        if (pk) { cur = take(); off = 0; }
        for (int g = 0; g < groups; g++) {
            for (int i = 0; i < 12 * 64; i += 64) aie::store_v(acc + i, aie::zeros<float, 64>());
            for (int cb = 0; cb < nc; cb++) {
                prep_x(xr, xnr, xs, xv + 256 * cb, q4);
                for (int b = 0; b < nb; b++) {
                    // packed: the half block in place. Across two units it runs on into the next one, which follows
                    // in memory (the ring's units are back to back); after the last unit comes gu, where the
                    // first unit's head is copied
                    const uint8* u;
                    bool st = false;
                    if (!pk) u = take();
                    else {
                        u = cur + off;
                        off += Q8_BYTES;
                        if (off > UNIT) {
                            st = true;
                            off -= UNIT;
                            _lock_acquire(W_CONS);
                            if (wi == RING - 1)
                                for (int i = 0; i < off; i += 32) aie::store_v((uint8*)gu + i, aie::load_v<32>(W[0] + i));
                        }
                    }
                    if (q4) gemv_q4k(acc + 256 * b, u, xnr, xs, xr, ss);
                    else gemv_q8(acc + 128 * b, u, xr);
                    if (!pk || st) give();
                    if (st) cur = W[wi];
                }
            }
            // slice s of block b: q4 rows 16 H + 2 r + par (s = 2 H + par), q8 rows 8 s + r
            float* y = to_gu ? nullptr : y_get();
            for (int b = 0; b < nb; b++) {
                float* dst = to_gu ? gu + (b & 1) * HF + 32 * (nb * g + b >> 1) : y + rows * b;
                for (int s = 0; s < slices; s++) {
                    const float* a = acc + 64 * (slices * b + s);
                    for (int r = 0; r < 8; r++) {
                        const int i = q4 ? 16 * (s >> 1) + 2 * r + (s & 1) : 8 * s + r;
                        dst[i] = aie::reduce_add(aie::load_v<8>(a + 8 * r));
                    }
                }
            }
            if (!to_gu) y_put();
        }
        if (pk) give();
    };

    for (;;) {
        cur = take();
        const volatile int* h = (const volatile int*)cur;
        const int h0 = h[0], op = h0 & 0xFF, a1 = h[1], a2 = h[2], a3 = h[3];
        const bool pk = h0 & PACKED;
        off = X_OFF;
        if (op == OP_GEMV_Q4K || op == OP_GEMV_Q8) {
            read((uint8*)x, a2 * 512);
            give();
            gemv(a1, a2, a3, op == OP_GEMV_Q4K, false, x, pk);
        } else if (op == OP_YX) {
            const int S = h[4], Gd = h[5], nbd = h[6], ybytes = h[7], rows = h[8], glu = h[9];
            const int n = glu ? rows / 2 : rows;   // x
            float* yd = (float*)x;   // the earlier round's y, then x over it
            float* v = gu;           // its rows (splits summed); not glu: ones after them
            off = UNIT;
            read((uint8*)yd, ybytes);
            give();
            for (int i = 0; i < rows; i += 16) aie::store_v(v + i, aie::zeros<float, 16>());
            if (!glu)
                for (int i = 0; i < n; i += 16) aie::store_v(v + n + i, aie::broadcast<float, 16>(1.0f));
            // channel c's y unit g: rows 16 u + i, u = ((c % (16 / S)) Gd + g) nbd + b, at 16 b + i
            const int cm = (16 >> __builtin_ctz(S)) - 1;   // S divides 16 (no divide helpers on the core)
            for (int c = 0; c < 16; c++)
                for (int g = 0; g < Gd; g++)
                    for (int b = 0; b < nbd; b++) {
                        const int u = ((c & cm) * Gd + g) * nbd + b;
                        if (16 * u >= rows) continue;
                        const float* src = yd + (c * Gd + g) * 96 + 16 * b;
                        aie::store_v(v + 16 * u, aie::add(aie::load_v<16>(v + 16 * u), aie::load_v<16>(src)));
                    }
            for (int i = 0; i < n; i += HF) silu_glu(x + i, v + i, v + n + i, acc, HF);
            gemv(a1, a2, a3, false, false, x, pk);
        } else if (op == OP_SINK) {
            give();
            uint32_t s = 0;
            for (int i = 0; i < a1; i++) { s += *take(); give(); }
            float* y = y_get();
            ((int32_t*)y)[0] = a1;
            ((uint32_t*)y)[1] = s;
            y_put();
        } else if (op == OP_EXPERT) {
            // half `row` of one expert: gate_up groups of 2 blocks (gate j, up j; j = 8 row .. 8 row + 7 over the
            // whole expert), silu(gate) up, the two halves of h meet in hb (the row 3 tile), then 16 down groups of 2
            // blocks (rows 1024 row ..) over the whole h: 16 y units of 64 rows
            read((uint8*)x, 2048 * 2);
            give();
            gemv(8, 8, 2, true, true, x, false);
            if (row == 0) {
                _lock_acquire(HB_C3);
                mem_barrier();
                silu_glu(hb, gu, gu + HF, xnr, HF);
                mem_barrier();
                _lock_release(HB_H2);
                _lock_acquire(HB_H3);
                mem_barrier();
                for (int i = 0; i < FF; i += 32) aie::store_v(x + i, aie::load_v<32>(hb + i));
                mem_barrier();
                _lock_release(HB_C2);
            } else {
                _down_lock_acquire(HB_C2);
                mem_barrier();
                silu_glu(hb + HF, gu, gu + HF, xnr, HF);
                mem_barrier();
                _down_lock_release(HB_H3);
                _down_lock_acquire(HB_H2);
                mem_barrier();
                for (int i = 0; i < FF; i += 32) aie::store_v(x + i, aie::load_v<32>(hb + i));
                mem_barrier();
                _down_lock_release(HB_C3);
            }
            gemv(16, 2, 2, true, false, x, false);
        } else if (op == OP_DOT) {
            bf16* xlo = (bf16*)gu;
            read((uint8*)x, a2 * 2);
            if (a3) read((uint8*)xlo, a2 * 2);
            give();
            float* y = nullptr;
            for (int i = 0, j = 0; i < a1; i++, j = j == 95 ? 0 : j + 1) {
                const bf16* w = (const bf16*)take();
                aie::accum<accfloat, 64> c0 = aie::zeros<accfloat, 64>(), c1 = c0;
                for (int k = 0; k < a2; k += 64) {
                    const aie::vector<bf16, 64> wv = aie::load_v<64>(w + k);
                    c0 = aie::mac(c0, wv, aie::load_v<64>(x + k));
                    if (a3) c1 = aie::mac(c1, wv, aie::load_v<64>(xlo + k));
                }
                give();
                if (j == 0) y = y_get();
                y[j] = aie::reduce_add(aie::add(c0.to_vector<float>(), c1.to_vector<float>()));
                if (j == 95 || i == a1 - 1) y_put();
            }
        } else if (op == OP_TOPK && a1 == 0) {
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            for (int i = 0; i < 4608; i += 64) aie::store_v((uint8*)tk + i, aie::load_v<64>(cur + i));
            mem_barrier();
            give();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            _up_lock_release(TK_PROD);
        } else if (op == OP_TOPK) {
            // 2 units of the router's y units after the header: channel c's 16 logits at byte 384 c
            float* logits = gu;
            give();
            int c = 0, o = 0;
            for (int k = 0; k < 2; k++) {
                const uint8* u = take();
                for (; c < a1 && o + 64 <= UNIT; c++, o += 384)
                    aie::store_v(logits + 16 * c, aie::load_v<16>((const float*)(u + o)));
                o -= UNIT;
                give();
            }
            // the hub (tile above) routes: tk = [logits 256][ids 8][weights 8]
            _up_lock_acquire(TK_PROD);
            mem_barrier();
            for (int i = 0; i < NE; i += 16) aie::store_v((float*)tk + i, aie::load_v<16>(gu + i));
            mem_barrier();
            _up_lock_release(TK_CONS);
            _up_lock_acquire(TK_DONE);
            mem_barrier();
            float* y = y_get();
            aie::store_v(y, aie::load_v<16>((const float*)tk + NE));
            y_put();
            mem_barrier();
            _up_lock_release(TK_PROD);
        } else if (op >= OP_GLUE) {
            rl[0] = wi;   // the glue core reads the header unit itself
            rl[1] = yi;
            mem_barrier();
            _lock_release(GL_GO);
            _lock_acquire(GL_DONE);
            mem_barrier();
            wi = rl[0];
            yi = rl[1];
        }
    }
}
