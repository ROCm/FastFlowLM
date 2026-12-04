// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.
//
// Glue core of the Inkling-2-Mini decode overlay: the non-GEMV work of a layer (norms, mixes, convolutions, clips,
// attention over the cache, gates, residuals). It has no stream of its own: it runs the tasks its partner stream core
// (the tile above for glue_up.cc, below for glue_dn.cc) hands over (op >= OP_GLUE) on the partner's input ring and y
// buffers, with the partner's locks, then hands the partner back (see decode_core.cc).
//
// Tasks (header words after the op):
//   OP_ATTN  one KV head g of NR = 4 consecutive decode tokens at positions P .. P + 3 (glue_up of column g): [1] P,
//            [2] global layer, [3] rows (4), [4] cache records streamed (those before P), [5] ring (SWA: record s holds
//            the key with position = s mod 1024), [6] g, [8, 12) tau of the rows (fp32). Inputs: the rows' q_g, gate_g
//            (384 + 384 fp32 each); the rows' projections' A blocks (K 1056, V 1056, R 384 rows, then MISC: sinks 24 | pad |
//            k taps 32 | pad | v taps 32 | pad, 96 rows each; 12288 B each); the head's static block (q_clip 384,
//            rel_clip 48, k conv taps [4][128], v conv taps [4][128]); rel_bias 1024 x 16; the conv ring (4 rows of raw
//            [k 128 | v 128], row p mod 4); the cache records (K 128 | V 128 bf16). Every row attends the cache (read
//            once for all rows), then the rows of the pass before it and itself (their records built here). Out
//            (24 y units): the ring (4 rows, slot order), the 4 records' k (bf16 128 each), v, then O_g of each row
//            (384 bf16) = softmax(q k / sqrt(128) + rel bias, sink) v * sigmoid(gate)
//   OP_MIX   (glue_dn only) a layer's glue on D = 2304 fp32: [1] prefix, [2] flags, [3] p, [4] S states, [5] nq
//            queries, [6] out mode, [7] norm (1: one per query). Inputs in order: the S states; the prefix (0: cur;
//            1: the top-k y unit then the 16 x 12 expert y units, cur = sum_e w_e y_e; 2: two halves, cur = sum);
//            then the application's block: [flags 1] conv [24 chunks][taps 4 | ring 4][96] (ring row p mod 4 =
//            this token's), [flags 2] the residual; per query: q, [norm] g. Out (y units, in order): [flags 1] raw cur
//            (the ring row), conv cur = (x3 + sum_k w_k x_k) / sqrt(5); [flags 4] cur (+ residual); per query the
//            mix over {states, cur} (softmax of q . x_i / rms_i / 48, sum of w_i x_i / rms_i), [norm] times
//            g / rms: out 0 fp32, 1 bf16, 2 (nq 1) bf16 hi, lo, hi, 3 fp32 then
//            bf16 of the mix / rms (no g)

//   (OP_CTOUT, a loop controller's output, is not in the verify overlay: the verify's controllers run on the host;
//   dropped for program memory)

#include "aie_kernel_utils.h"
#include "common.hpp"
#include "router_math.hpp"
#include "attn_scores.hpp"

#ifndef GLUE_NAME
#error "define GLUE_NAME and GLUE_UP before including glue.hpp"
#endif

#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
namespace {
using namespace attn_sc;   // NR, KPU, HSZ, DH, REL_EXT, NEG, OP_ATTN, the partner's scratch layout and locks
constexpr int UNIT = 4736;
constexpr int RING = 3;
constexpr int X_OFF = 128;
constexpr int Y_UNIT = 96;
// OP_ATTN's stream: units 0 .. 12 header, the 4 rows' q / gate, the 4 rows' A blocks; then the slot's region: static (2 units),
// rel bias (bf16 [2 halves][1024 rows (distance 1023 - row)][8], 7 units of 37 tiles), the conv ring (1 unit), the cache
// records (KPU per unit: K as [16 chunks of 8 dims][KPU records][8] bf16, then V as [KPU records][128] bf16)
constexpr int U_ST = 13, U_RB = 15, U_RING = 22, U_REC = 23;
// OP_MIX scratch in a (floats)
constexpr int DM = 2304, M_T = 5 * DM, M_SC = M_T + 768;   // states + cur, a 768 chunk, scalars (64)
// OP_ATTN scratch in a (floats)
// (the rel bias, q and r are in b, kernel/attn_scores.hpp: their space here holds the setup temporaries and O)
constexpr int X_RB = 16;
constexpr int X_QB = X_RB + 2 * HSZ;
constexpr int X_RR = X_QB + NR * 384;
constexpr int X_GF = X_RR + NR * 96;              // sigmoid(gate) as bf16 [NR][384]
constexpr int X_ST = X_GF + NR * 192;             // per row: P V [3][128] | max [8][4] | sum [8][4]; before: raw k v rows, k taps, scratch
constexpr int ST_M = 384, ST_L = 416, ST_ROW = 448;
constexpr int X_RING = X_ST + NR * ST_ROW;        // the conv ring, 4 x 256
constexpr int X_KE = X_RING + 1024;               // the rows' k records, bf16 [NR][128] (r slices before)
constexpr int X_VE = X_KE + 256;                  // the rows' v records, bf16 [NR][128]
constexpr int X_INK = X_VE + 256 + 16;            // the rows' k records as a unit (K layout, 128 B aligned for qk_dot), v taps before
constexpr int X_SH = X_INK + 512;                 // rescale factors 32 | P as bf16 [8][4] 16 | misc [NR][48]: sinks (4 heads, 0 for the 4th, repeated 8 times) | k dyn 4 | v dyn 4
constexpr int SH_CV = 0, SH_P = 32, SH_MISC = 48, SH_TAU = 240, X_END = X_SH + 244;
constexpr int OP_RMS = 16, OP_MIX = 18, OP_CTOUT = 19;
// the opt-in ops this glue supports (bit 0: OP_MIX fl 32, nu-bounded expert-y gather; bit 1: OP_ATTN header [7] = 1 + the rows
// whose q k glue_up computes, the rest on the partner core (0: 1 row)); decode_switches/build.sh stamps it into
// verify.xclbin (key-value USER:I2V8_CAPS), the host (inkling2_caps.hpp) sends an opt-in op only when its bit is set
constexpr int VERIFY_CAPS = 3;
constexpr int W_PROD = 0, W_CONS = 1, Y_PROD = 2, Y_CONS = 3;   // the partner's locks
constexpr int GL_GO = 8, GL_DONE = 9;
constexpr float EPS = 1e-6f;
constexpr float QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f, LOG2E = 1.44269504088896341f;
constexpr int NREL = 16;

#if GLUE_UP
inline void p_acquire(int id) { _up_lock_acquire(id); }
inline void p_release(int id) { _up_lock_release(id); }
#else
inline void p_acquire(int id) { _down_lock_acquire(id); }
inline void p_release(int id) { _down_lock_release(id); }
#endif

inline __attribute__((always_inline)) void mem_barrier() { __builtin_aie2p_sched_barrier(); }

using v16 = aie::vector<float, 16>;
using v32 = aie::vector<float, 32>;
// fp32 products are emulated with bf16 ones; the low accuracy variant (3 products, ~2^-16 relative) is enough here
inline __attribute__((always_inline)) v16 fmul(v16 a, v16 b) { return v16(::mul_elem_16_accuracy_low(a, b)); }
inline __attribute__((always_inline)) v16 fmul(v16 a, float b) { return fmul(a, aie::broadcast<float, 16>(b)); }

// 1 / sqrt(ss inv_n + EPS) in fp32, all lanes (the API estimate, then two Newton steps)
__attribute__((noinline)) v16 rsqrt_mean(float ss, float inv_n) {
    v16 x = aie::add(fmul(aie::broadcast<float, 16>(ss), inv_n), EPS);
    v16 r = aie::invsqrt(x);
    const v16 h = fmul(x, 0.5f);
    for (int i = 0; i < 2; i++) r = fmul(r, aie::sub(aie::broadcast<float, 16>(1.5f), fmul(h, fmul(r, r))));
    return r;
}

// sum of a[i] b[i], n a multiple of 16
float dot_f32(const float* __restrict a, const float* __restrict b, int n) {
    aie::accum<accfloat, 16> acc = aie::zeros<accfloat, 16>();
    for (int i = 0; i < n; i += 16) acc = aie::mac(acc, aie::load_v<16>(a + i), aie::load_v<16>(b + i));
    return aie::reduce_add(acc.to_vector<float>());
}
// 2^t, t rounded to the nearest integer n, 2^(t - n) to degree 5 (|t - n| <= 1/2: error 3e-6)
__attribute__((noinline)) v16 exp2_v(v16 t) {
    t = aie::max(t, -125.0f);
    const aie::vector<int32, 16> n = aie::to_fixed<int32>(t, 0);
    const v16 f = aie::sub(t, aie::to_float<float>(n, 0));
    constexpr float c[6] = {1.0f, 0.69314718f, 0.24022651f, 0.055504109f, 0.0096181291f, 0.0013333558f};
    v16 q = aie::broadcast<float, 16>(c[5]);
    for (int k = 4; k >= 0; k--) q = aie::add(fmul(q, f), c[k]);
    return aie::add(q.cast_to<int32>(), aie::upshift(n, 23)).cast_to<float>();
}
// e^x
v16 exp_f32(v16 x) { return exp2_v(fmul(x, LOG2E)); }

// x *= min(thr / |x|, 1) scale, n a multiple of 16
__attribute__((noinline)) void l2_clip(float* x, int n, float thr, v16 scale) {
    const v16 f = fmul(aie::min(fmul(rsqrt_mean(dot_f32(x, x, n), 1.0f), thr), 1.0f), scale);
    for (int i = 0; i < n; i += 16) aie::store_v(x + i, fmul(aie::load_v<16>(x + i), f));
}

// x *= w elementwise
__attribute__((noinline)) void vmul(float* x, const float* w, int n) {
    for (int i = 0; i < n; i += 16) aie::store_v(x + i, fmul(aie::load_v<16>(x + i), aie::load_v<16>(w + i)));
}

// n floats as bf16 hi + lo (x - hi rounded), n a multiple of 16
__attribute__((noinline)) void split_bf16(bf16* hi, bf16* lo, const float* x, int n) {
    for (int i = 0; i < n; i += 16) {
        const v16 v = aie::load_v<16>(x + i);
        const aie::vector<bf16, 16> h = aie::accum<accfloat, 16>(v).to_vector<bf16>();
        aie::store_v(hi + i, h);
        aie::store_v(lo + i, aie::accum<accfloat, 16>(aie::sub(v, aie::accum<accfloat, 16>(h).to_vector<float>())).to_vector<bf16>());
    }
}

// the 3 heads' x (n floats each): l2 clip, then bf16 hi + lo into hi + 2 ls i, + ls
__attribute__((noinline)) void clip_split(float* x, int n, float thr, v16 scale, bf16* hi, int ls) {
    for (int i = 0; i < 3; i++) {
        l2_clip(x + n * i, n, thr, scale);
        split_bf16(hi + 2 * ls * i, hi + 2 * ls * i + ls, x + n * i, n);
    }
}
// n floats (a multiple of 16)
__attribute__((noinline)) void copyv(float* d, const float* s, int n) {
    for (int i = 0; i < n; i += 16) aie::store_v(d + i, aie::load_v<16>(s + i));
}
// n floats to bf16
__attribute__((noinline)) void to_bf16(bf16* d, const float* x, int n) {
    for (int i = 0; i < n; i += 16) aie::store_v(d + i, aie::accum<accfloat, 16>(aie::load_v<16>(x + i)).to_vector<bf16>());
}

// 1 / x, fp32 (the API estimate, then two Newton steps)
v16 inv_f32(v16 x) {
    v16 r = aie::inv(x);
    for (int i = 0; i < 2; i++) r = fmul(r, aie::sub(aie::broadcast<float, 16>(2.0f), fmul(x, r)));
    return r;
}

// one head's conv of this token (x3) with the 3 before it, then K: l2 clip / V: rms
//   out = (x3 + sum_k (w_k + dyn_{3 - k}) x_k) * inv   (w_k: tap k of [4][128], x_0 the oldest)
__attribute__((noinline)) void conv_head(float* out, const float* x0, const float* x1, const float* x2, const float* x3,
                                         const float* w, const float* dyn, float inv) {
    const float* const xs[4] = {x0, x1, x2, x3};
    for (int c = 0; c < DH; c += 16) {
        aie::accum<accfloat, 16> acc(aie::load_v<16>(x3 + c));
        for (int k = 0; k < 4; k++)
            acc = aie::mac(acc, aie::add(aie::load_v<16>(w + DH * k + c), aie::broadcast<float, 16>(dyn[3 - k])), aie::load_v<16>(xs[k] + c));
        aie::store_v(out + c, fmul(acc.to_vector<float>(), inv));
    }
}

// sum (add) or max over the 8 records of [8][4]: every lane gets its head's value
template <bool MAX> __attribute__((always_inline)) v32 over_records(v32 x) {
    v16 v = MAX ? aie::max(x.extract<16>(0), x.extract<16>(1)) : aie::add(x.extract<16>(0), x.extract<16>(1));
    AIE_LOOP_UNROLL_FULL
    for (int r = 8; r >= 4; r >>= 1) {
        const v16 w = aie::shuffle_down_rotate(v, r);
        v = MAX ? aie::max(v, w) : aie::add(v, w);
    }
    return aie::concat(v, v);
}

// the max grew by more than 8 (log2): rescale sum and P V of a row (state st) to m_new
__attribute__((noinline)) void rescale(float* st, float* sh, v32 m_new) {
    const v32 d = aie::sub(aie::load_v<32>(st + ST_M), m_new);
    const v32 corr = aie::concat(exp2_v(d.extract<16>(0)), exp2_v(d.extract<16>(1)));
    aie::store_v(sh + SH_CV, corr);
    const v32 l = aie::load_v<32>(st + ST_L);
    aie::store_v(st + ST_L, aie::concat(fmul(l.extract<16>(0), corr.extract<16>(0)), fmul(l.extract<16>(1), corr.extract<16>(1))));
    for (int c = 0; c < 3; c++) {
        const v16 f = aie::broadcast<float, 16>(sh[SH_CV + c]);
        for (int i = DH * c; i < DH * c + DH; i += 16) aie::store_v(st + i, fmul(aie::load_v<16>(st + i), f));
    }
    aie::store_v(st + ST_M, m_new);
}

#pragma clang attribute pop

#if !GLUE_UP
// OP_MIX's hot loops, pipelined (outside minsize)
// native bf16 path: an fp32 x as bf16 hi + lo, products hi hi + hi lo + lo hi into fp32 accumulators (the same 3
// products as fmul, without splitting both operands per product)
using b32 = aie::vector<bf16, 32>;
using a32 = aie::accum<accfloat, 32>;
inline __attribute__((always_inline)) void splitv(v32 f, b32& h, b32& l) {
    h = a32(f).to_vector<bf16>();
    l = a32(aie::sub(f, a32(h).to_vector<float>())).to_vector<bf16>();
}
inline __attribute__((always_inline)) void split32(const float* x, b32& h, b32& l) { splitv(aie::load_v<32>(x), h, l); }
inline __attribute__((always_inline)) v32accfloat mac3(v32accfloat acc, b32 ah, b32 al, b32 bh, b32 bl) {
    acc = ::mac_elem_32(ah, bh, acc);
    acc = ::mac_elem_32(ah, bl, acc);
    return ::mac_elem_32(al, bh, acc);
}
// rows x_i (i < n, DM floats each) in place as [24 chunks][hi 96 | lo 96] bf16
__attribute__((noinline)) void split_rows(float* x, int n) {
    for (int i = 0; i < n * DM; i += Y_UNIT) {
        b32 h0, l0, h1, l1, h2, l2;
        split32(x + i, h0, l0);
        split32(x + i + 32, h1, l1);
        split32(x + i + 64, h2, l2);
        bf16* o = (bf16*)(x + i);
        aie::store_v(o, h0); aie::store_v(o + 32, h1); aie::store_v(o + 64, h2);
        aie::store_v(o + 96, l0); aie::store_v(o + 128, l1); aie::store_v(o + 160, l2);
    }
}
// sum of a split row's squares
__attribute__((noinline)) float self_dot(const bf16* r) {
    v32accfloat a0 = a32(aie::zeros<float, 32>()), a1 = a0, a2 = a0;
    for (int c = 0; c < DM / Y_UNIT; c++, r += 2 * Y_UNIT) {
        const b32 h0 = aie::load_v<32>(r), h1 = aie::load_v<32>(r + 32), h2 = aie::load_v<32>(r + 64);
        const b32 l0 = aie::load_v<32>(r + 96), l1 = aie::load_v<32>(r + 128), l2 = aie::load_v<32>(r + 160);
        a0 = mac3(a0, h0, l0, h0, l0);
        a1 = mac3(a1, h1, l1, h1, l1);
        a2 = mac3(a2, h2, l2, h2, l2);
    }
    return aie::reduce_add(aie::add(aie::add(a32(a0).to_vector<float>(), a32(a1).to_vector<float>()), a32(a2).to_vector<float>()));
}
// pd[32 i, 32 i + 32) += lane partials of nch chunks t[96 k, 96 k + 96) . chunk c + k of split row i (xb: row 0, chunk c)
__attribute__((noinline)) void dots32(float* __restrict pd, const float* __restrict t, const bf16* __restrict xb, int ns, int nch) {
    for (int k = 0; k < nch; k++, t += Y_UNIT, xb += 2 * Y_UNIT) {
        b32 h0, l0, h1, l1, h2, l2;
        split32(t, h0, l0);
        split32(t + 32, h1, l1);
        split32(t + 64, h2, l2);
        const bf16* x = xb;
        for (int i = 0; i < ns; i++, x += 2 * DM) {
            v32accfloat acc = a32(aie::load_v<32>(pd + 32 * i));
            acc = mac3(acc, aie::load_v<32>(x), aie::load_v<32>(x + 96), h0, l0);
            acc = mac3(acc, aie::load_v<32>(x + 32), aie::load_v<32>(x + 128), h1, l1);
            acc = mac3(acc, aie::load_v<32>(x + 64), aie::load_v<32>(x + 160), h2, l2);
            aie::store_v(pd + 32 * i, a32(acc).to_vector<float>());
        }
    }
}
// one chunk of sum_i c_i x_i (c_i = ch[i] + cl[i]) as 3 x 32 lanes
inline __attribute__((always_inline)) void mix_c(v32accfloat* a, const bf16* xb, const bf16* ch, const bf16* cl, int ns) {
    a[0] = a32(aie::zeros<float, 32>()); a[1] = a[0]; a[2] = a[0];
    for (int i = 0; i < ns; i++, xb += 2 * DM) {
        const b32 h = aie::broadcast<bf16, 32>(ch[i]), l = aie::broadcast<bf16, 32>(cl[i]);
        a[0] = mac3(a[0], aie::load_v<32>(xb), aie::load_v<32>(xb + 96), h, l);
        a[1] = mac3(a[1], aie::load_v<32>(xb + 32), aie::load_v<32>(xb + 128), h, l);
        a[2] = mac3(a[2], aie::load_v<32>(xb + 64), aie::load_v<32>(xb + 160), h, l);
    }
}
// sum over all DM of (sum_i c_i x_i)^2
__attribute__((noinline)) float mix_ss(const bf16* __restrict xb, const bf16* __restrict ch, const bf16* __restrict cl, int ns) {
    v32accfloat s = a32(aie::zeros<float, 32>());
    for (int c = 0; c < DM / Y_UNIT; c++, xb += 2 * Y_UNIT) {
        v32accfloat a[3];
        mix_c(a, xb, ch, cl, ns);
        for (int k = 0; k < 3; k++) {
            b32 h, l;
            splitv(a32(a[k]).to_vector<float>(), h, l);
            s = mac3(s, h, l, h, l);
        }
    }
    return aie::reduce_add(a32(s).to_vector<float>());
}
// y[0, 192) = bf16 of 2 chunks of the mix (times g[0, 192) if g)
__attribute__((noinline)) void mix_bf16(bf16* __restrict y, const bf16* __restrict xb, const bf16* __restrict ch, const bf16* __restrict cl, int ns, const float* __restrict g) {
    for (int hh = 0; hh < 2; hh++, xb += 2 * Y_UNIT, y += Y_UNIT) {
        v32accfloat a[3];
        mix_c(a, xb, ch, cl, ns);
        for (int k = 0; k < 3; k++) {
            v32accfloat v = a[k];
            if (g) {
                b32 ah, al, bh, bl;
                splitv(a32(v).to_vector<float>(), ah, al);
                split32(g + Y_UNIT * hh + 32 * k, bh, bl);
                v = mac3(a32(aie::zeros<float, 32>()), ah, al, bh, bl);
            }
            aie::store_v(y + 32 * k, a32(v).to_vector<bf16>());
        }
    }
}
// o[0, 96) = sum_i c_i chunk of split row i, c_i = ch[i] + cl[i]
__attribute__((noinline)) void mix32(float* __restrict o, const bf16* __restrict xb, const bf16* __restrict ch, const bf16* __restrict cl, int ns) {
    v32accfloat a[3];
    mix_c(a, xb, ch, cl, ns);
    for (int k = 0; k < 3; k++) aie::store_v(o + 32 * k, a32(a[k]).to_vector<float>());
}
// o[0, n) += w t[0, n), w = wh + wl, n a multiple of 32
__attribute__((noinline)) void axpy32(float* __restrict o, const float* __restrict t, bf16 wh, bf16 wl, int n) {
    const b32 h = aie::broadcast<bf16, 32>(wh), l = aie::broadcast<bf16, 32>(wl);
    for (int k = 0; k < n; k += 32) {
        b32 th, tl;
        split32(t + k, th, tl);
        aie::store_v(o + k, a32(mac3(a32(aie::load_v<32>(o + k)), th, tl, h, l)).to_vector<float>());
    }
}
// x[0, 96) = (x + t0 t_r0 + t1 t_r1 + t2 t_r2 + t3 x) / sqrt(5): the conv taps t[0, 4 Y_UNIT), ring rows at t + r
__attribute__((noinline)) void conv32(float* __restrict x, const float* __restrict t, int r0, int r1, int r2) {
    b32 kh, kl;
    splitv(aie::broadcast<float, 32>(0.4472135954999579f), kh, kl);
    for (int k = 0; k < Y_UNIT; k += 32) {
        b32 ah, al, bh, bl;
        const v32 x3 = aie::load_v<32>(x + k);
        v32accfloat acc = a32(x3);
        split32(t + k, ah, al); split32(t + r0 + k, bh, bl); acc = mac3(acc, ah, al, bh, bl);
        split32(t + Y_UNIT + k, ah, al); split32(t + r1 + k, bh, bl); acc = mac3(acc, ah, al, bh, bl);
        split32(t + 2 * Y_UNIT + k, ah, al); split32(t + r2 + k, bh, bl); acc = mac3(acc, ah, al, bh, bl);
        split32(t + 3 * Y_UNIT + k, ah, al); splitv(x3, bh, bl); acc = mac3(acc, ah, al, bh, bl);
        splitv(a32(acc).to_vector<float>(), ah, al);
        aie::store_v(x + k, a32(mac3(a32(aie::zeros<float, 32>()), ah, al, kh, kl)).to_vector<float>());
    }
}
// o[0, 96) = t g elementwise (o may be t)
__attribute__((noinline)) void gmul32(float* o, const float* t, const float* g) {
    for (int k = 0; k < Y_UNIT; k += 32) {
        b32 ah, al, bh, bl;
        split32(t + k, ah, al);
        split32(g + k, bh, bl);
        aie::store_v(o + k, a32(mac3(a32(aie::zeros<float, 32>()), ah, al, bh, bl)).to_vector<float>());
    }
}
// x[0, n) (n <= 16) as bf16 hi, lo
__attribute__((noinline)) void split_scalars(bf16* h, bf16* l, const float* x) {
    const v16 f = aie::load_v<16>(x);
    const aie::vector<bf16, 16> hh = aie::accum<accfloat, 16>(f).to_vector<bf16>();
    aie::store_v(h, hh);
    aie::store_v(l, aie::accum<accfloat, 16>(aie::sub(f, aie::accum<accfloat, 16>(hh).to_vector<float>())).to_vector<bf16>());
}
// n bytes, a multiple of 32
__attribute__((noinline)) void copy32(uint8* __restrict d, const uint8* __restrict s, int n) {
    for (int i = 0; i < n; i += 32) aie::store_v(d + i, aie::load_v<32>(s + i));
}
#endif
// 2^t in bf16: n = t rounded, 2^(t - n) to degree 3 (error 1e-4) with bf16 products (t - n as hi + lo in the
// last), then n added to the exponent
__attribute__((always_inline)) aie::vector<bf16, 32> exp2_p(v32 t) {
    using acc32 = aie::accum<accfloat, 32>;
    using b32 = aie::vector<bf16, 32>;
    t = aie::max(t, -120.0f);
    const aie::vector<int32, 32> n = aie::to_fixed<int32>(t, 0);
    const v32 f = aie::sub(t, aie::to_float<float>(n, 0));
    const b32 fh = acc32(f).to_vector<bf16>();
    const b32 fl = acc32(aie::sub(f, acc32(fh).to_vector<float>())).to_vector<bf16>();
    acc32 q = aie::mac(acc32(aie::broadcast<float, 32>(0.242640083f)), fh, aie::broadcast<bf16, 32>(0.0559220356f));
    q = aie::mac(acc32(aie::broadcast<float, 32>(0.693121034f)), fh, q.to_vector<bf16>());
    const b32 qb = q.to_vector<bf16>();
    q = aie::mac(aie::mac(acc32(aie::broadcast<float, 32>(0.999924481f)), fh, qb), fl, qb);
    return acc32(aie::add(q.to_vector<float>().cast_to<int32>(), aie::upshift(n, 23)).cast_to<float>()).to_vector<bf16>();
}

// the tail of attn_unit (no calls, so its constants stay in registers): p = 2^(s - m) for the scores at sh + SH_CV, the sum,
// P V into the row's accumulators
__attribute__((noinline)) void attn_tail(float* st, float* sh, const bf16* v, int nrec) {
    const v32 sc = aie::load_v<32>(sh + SH_CV);
    // p = 2^(s - m) in bf16 (native exp2); the sum and P V use the same rounded p
    const aie::vector<bf16, 32> ph = aie::select(exp2_p(aie::sub(sc, aie::load_v<32>(st + ST_M))), aie::zeros<bf16, 32>(),
                                                 aie::lt(sc, 0.5f * NEG) | aie::mask<32>::from_uint32(0x88888888u));
    aie::store_v(st + ST_L, aie::add(aie::load_v<32>(st + ST_L), over_records<false>(aie::accum<accfloat, 32>(ph).to_vector<float>())));
    bf16* pp = (bf16*)(sh + SH_P);
    aie::store_v(pp, ph);
    // P V per half of the dims: the 3 heads' accumulators held, each V row loaded once (same per-lane order as head-major)
    for (int hf = 0; hf < DH; hf += 64) {
        v64accfloat o0 = aie::accum<accfloat, 64>(aie::load_v<64>(st + hf)), o1 = aie::accum<accfloat, 64>(aie::load_v<64>(st + DH + hf)),
                    o2 = aie::accum<accfloat, 64>(aie::load_v<64>(st + 2 * DH + hf));
        AIE_LOOP_MIN_ITERATION_COUNT(4)
        for (int k = 0; k < nrec; k++) {
            const aie::vector<bf16, 64> vv = aie::load_v<64>(v + DH * k + hf);
            o0 = ::mac_elem_64(vv, aie::broadcast<bf16, 64>(pp[4 * k]), o0);
            o1 = ::mac_elem_64(vv, aie::broadcast<bf16, 64>(pp[4 * k + 1]), o1);
            o2 = ::mac_elem_64(vv, aie::broadcast<bf16, 64>(pp[4 * k + 2]), o2);
        }
        aie::store_v(st + hf, aie::accum<accfloat, 64>(o0).to_vector<float>());
        aie::store_v(st + DH + hf, aie::accum<accfloat, 64>(o1).to_vector<float>());
        aie::store_v(st + 2 * DH + hf, aie::accum<accfloat, 64>(o2).to_vector<float>());
    }
}

// online softmax of a row (state st) over one unit of records (K in u, V in v, nrec of them), scores in log2 units: s0 the rel
// bias with the invalid lanes NEG, plus (own) q k (NEG + q k = NEG); P V into the row's accumulators
__attribute__((noinline)) void attn_unit(float* st, float* sh, const bf16* qb, const bf16* u, const bf16* v, v32 s0, int own, int nrec) {
    const v32 sc = own ? aie::add(qk_dot(qb, u), s0) : s0;
    const v32 mx = aie::max(over_records<true>(sc), aie::load_v<32>(st + ST_M));
    if (!aie::gt(mx, aie::add(aie::load_v<32>(st + ST_M), 8.0f)).empty()) rescale(st, sh, mx);
    aie::store_v(sh + SH_CV, sc);   // (rescale's factors are dead here)
    attn_tail(st, sh, v, nrec);
}
#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
}  // namespace

extern "C" void GLUE_NAME(uint8* w0, uint8* w1, uint8* w2, float* y0, float* y1, volatile int32_t* rl,
                          float* a, float* b) {
    uint8* const W[RING] = {w0, w1, w2};
    float* const Y[2] = {y0, y1};
    aie::set_rounding(aie::rounding_mode::conv_even);
    p_acquire(GL_GO);
    mem_barrier();
    int wi = rl[0], yi = rl[1];
    const uint8* cur = W[wi];   // the header, taken by the partner
    int off = X_OFF, ui = 0;    // ui: units of the task taken so far
    auto give = [&]() { p_release(W_PROD); if (++wi == RING) wi = 0; };
    auto take = [&]() -> const uint8* { p_acquire(W_CONS); return W[wi]; };
    auto y_get = [&]() -> float* { p_acquire(Y_PROD); return Y[yi]; };
    auto y_put = [&]() { p_release(Y_CONS); yi ^= 1; };
    // n bytes (a multiple of 32) of the task's inputs, continuing into the following units
    auto read = [&](uint8* d, int n) {
        while (n > 0) {
            if (off == UNIT) { give(); cur = take(); off = 0; ui++; }
            const int k = n < UNIT - off ? n : UNIT - off;
#if GLUE_UP
            for (int i = 0; i < k; i += 32) aie::store_v(d + i, aie::load_v<32>(cur + off + i));
#else
            copy32(d, cur + off, k);
#endif
            d += k; n -= k; off += k;
        }
    };
#if !GLUE_UP
    // the next n bytes in place when they lie in one ring unit (valid until the next read / view), else copied to tmp;
    // consumes exactly what read() would
    auto view = [&](float* tmp, int n) -> const float* {
        if (off == UNIT) { give(); cur = take(); off = 0; ui++; }
        if (off + n > UNIT || (off & 63)) { read((uint8*)tmp, n); return tmp; }
        const float* r = (const float*)(cur + off);
        off += n;
        return r;
    };
#endif
    // to the start of unit n of the task
    auto unit = [&](int n) { while (ui < n) { give(); cur = take(); ui++; } off = 0; };
    // n floats (a multiple of 96) as y units
    auto write = [&](const float* s, int n) {
        for (int i = 0; i < n; i += Y_UNIT) {
            float* y = y_get();
            for (int k = 0; k < Y_UNIT; k += 16) aie::store_v(y + k, aie::load_v<16>(s + i + k));
            y_put();
        }
    };

#if !GLUE_UP
    // DM floats s as 36 y units: bf16 hi, lo, hi (t: 2 y units of scratch)
    auto write_hlh = [&](const float* s, float* t) {
        for (int pass = 0; pass < 3; pass++)
            for (int c = 0; c < DM; c += 2 * Y_UNIT) {
                float* y = y_get();
                split_bf16((bf16*)t, (bf16*)t + 2 * Y_UNIT, s + c, 2 * Y_UNIT);
                const bf16* src = (const bf16*)t + (pass == 1 ? 2 * Y_UNIT : 0);
                for (int k = 0; k < 2 * Y_UNIT; k += 32) aie::store_v((bf16*)y + k, aie::load_v<32>(src + k));
                y_put();
            }
    };
#endif

    const volatile int* h = (const volatile int*)cur;
    const int op = h[0], a1 = h[1];
#if GLUE_UP
    if (op == OP_ATTN) {   // (OP_RMS is not used by the verify batch: dropped for program memory)

        const int P = a1, glob = h[2], nk = h[4], ring = h[5], g = h[6], hr = h[7] >= 1 && h[7] <= NR + 1 ? h[7] - 1 : 1;
        float* const sh = a + X_SH;
        aie::store_v(sh + SH_TAU, aie::load_v<4>((const float*)h + 8));   // the rows' log scales: the header is given back below
        float* const qt = a + X_RB;            // setup temporaries in the rel bias' place: q / gate rows, the A row, the static block
        float* const at = qt + NR * 768;
        float* const sw = at + 3072;
        float* const raw = a + X_ST;           // raw [k | v] of the rows, then the k taps (+ 1024), scratch (+ 1536)
        float* const tk = raw + 1024;
        float* const tvt = a + X_INK;          // v taps
        float* const rr = a + X_KE;            // the rows' R slices
        read((uint8*)qt, NR * 768 * 4);
        for (int u = 0; u < NR; u++) {
            read((uint8*)at, 12288);
            copyv(raw + 256 * u, at + 128 * g, DH);
            copyv(raw + 256 * u + DH, at + 1056 + 128 * g, DH);
            copyv(rr + 48 * u, at + 2112 + 48 * g, 48);
            float* misc = sh + SH_MISC + 48 * u;
            for (int j = 0; j < 40; j++) {   // [sinks 3 | 0] x 8, conv taps k 4, conv taps v 4; the taps only for the global layers
                const int k = j & 3, sg = j < 32 ? 0 : (j >> 2) - 7;
                misc[j] = (sg == 0 ? k < 3 : glob) ? at[2496 + (sg == 0 ? 3 * g : 96 * sg + 4 * g) + k] : 0.0f;
            }
        }
        unit(U_ST);
        read((uint8*)sw, 432 * 4);
        read((uint8*)tk, 512 * 4);
        read((uint8*)tvt, 512 * 4);
        // q: clip, log scale, 1 / sqrt(128), log2 e; r: clip, log scale, log2 e (bf16 hi + lo); sigmoid(gate) as bf16
        for (int u = 0; u < NR; u++) {
            float* q = qt + 768 * u;
            vmul(q, sw, 384);
            const v16 vtau = fmul(aie::broadcast<float, 16>(glob ? sh[SH_TAU + u] : 1.0f), LOG2E);
            clip_split(q, DH, QK_CLIP, fmul(vtau, 0.08838834764831845f), (bf16*)(b + S_QB) + 768 * u, DH);
            for (int c = 0; c < 384; c += 16) {
                const v16 e = exp_f32(aie::max(aie::min(aie::neg(aie::load_v<16>(q + 384 + c)), 80.0f), -80.0f));
                aie::store_v((bf16*)(a + X_GF + 192 * u) + c, aie::accum<accfloat, 16>(inv_f32(aie::add(e, 1.0f))).to_vector<bf16>());
            }
            float* r = rr + 48 * u;
            vmul(r, sw + 384, 48);
            clip_split(r, NREL, REL_CLIP, vtau, (bf16*)(b + S_RR) + 192 * u, 32);
        }
        // the rel bias, its pad rows zero
        {
            const v16 z = aie::zeros<float, 16>();
            aie::store_v(b + S_RB, z);
            aie::store_v(b + S_RB + 16, z);
            aie::store_v(b + S_RB + HSZ, z);
            aie::store_v(b + S_RB + HSZ + 16, z);
        }
        unit(U_RB);
        read((uint8*)(b + S_RB + 32), 16384);
        read((uint8*)(b + S_RB + HSZ + 32), 16384);
        // the conv: rows P + u - 3 .. P + u - 1 (the ring, or the rows of this pass), then row u's raw k, v
        unit(U_RING);
        read((uint8*)(a + X_RING), 1024 * 4);
        const float inv = glob ? 0.3333333333333333f : 0.4472135954999579f;
        float* const kvf = raw + 1536;
        for (int u = 0; u < NR; u++) {
            const float* x[3];
            for (int i = 0; i < 3; i++) x[i] = u - 3 + i >= 0 ? raw + 256 * (u - 3 + i) : a + X_RING + 256 * ((P + u - 3 + i) & 3);
            const float* x3 = raw + 256 * u;
            const float* misc = sh + SH_MISC + 48 * u;
            conv_head(kvf, x[0], x[1], x[2], x3, tk, misc + 32, inv);
            conv_head(kvf + DH, x[0] + DH, x[1] + DH, x[2] + DH, x3 + DH, tvt, misc + 36, inv);
            l2_clip(kvf, DH, QK_CLIP, aie::broadcast<float, 16>(1.0f));
            {
                const v16 s = rsqrt_mean(dot_f32(kvf + DH, kvf + DH, DH), 1.0f / DH);
                for (int c = DH; c < 2 * DH; c += 16) aie::store_v(kvf + c, fmul(aie::load_v<16>(kvf + c), s));
            }
            to_bf16((bf16*)(a + X_KE) + DH * u, kvf, DH);
            to_bf16((bf16*)(a + X_VE) + DH * u, kvf + DH, DH);
        }
        // the new ring; the rows' k records as a unit (K layout [16 chunks][8 slots][8]); the softmax states: the sinks (value 0) first
        for (int j = 0; j < 4 * 256; j += 16)
            aie::store_v(a + X_RING + ((j + 256 * (P & 3)) & 1023), aie::load_v<16>(raw + j));
        for (int u = 0; u < NR; u++)
            for (int n = 0; n < 16; n++)
                aie::store_v(a + X_INK + 32 * n + 4 * u, aie::load_v<4>(a + X_KE + 64 * u + 4 * n));
        for (int u = 0; u < NR; u++) {
            float* st = a + X_ST + ST_ROW * u;
            for (int c = 0; c < 3 * DH; c += 16) aie::store_v(st + c, aie::zeros<float, 16>());
            for (int c = 0; c < 32; c += 16) {
                aie::store_v(st + ST_M + c, fmul(aie::load_v<16>(sh + SH_MISC + 48 * u + c), LOG2E));
                aie::store_v(st + ST_L + c, aie::broadcast<float, 16>(1.0f));
            }
        }
        // the cache, once for the 4 rows (unit U_REC on): the partner core scores each unit into a mailbox slot (kernel/attn_scores.hpp)
        // and takes the unit (W_CONS); here q k of rows < hr, the softmax and P V, then the unit back (W_PROD)
        give();   // the conv ring's unit
        rl[2] = P; rl[3] = nk; rl[4] = ring; rl[5] = hr; rl[6] = wi;
        mem_barrier();
        p_release(H_GO);
        int mk = 0;
        for (AIE_LOCK_LOOP_CTR s0 = 0; s0 < nk; s0 += KPU) {
            p_acquire(M_FULL);
            mem_barrier();
            const bf16* const ku = (const bf16*)W[wi];
            const float* const mb = b + S_MB + S_SLOT * mk;
            for (int u = 0; u < NR; u++)
                attn_unit(a + X_ST + ST_ROW * u, sh, (const bf16*)(b + S_QB) + 768 * u, ku, ku + DH * KPU, aie::load_v<32>(mb + 32 * u), u < hr, KPU);
            mem_barrier();
            p_release(M_FREE);
            give();
            mk ^= 1;
        }
        // the rows of this pass
        for (int u = 0; u < NR; u++)
            attn_unit(a + X_ST + ST_ROW * u, sh, (const bf16*)(b + S_QB) + 768 * u, (const bf16*)(a + X_INK), (const bf16*)(a + X_VE),
                      aie::select(bias_win((const bf16*)(b + S_RB), (const bf16*)(b + S_RR) + 192 * u, REL_EXT - 1 - u), aie::broadcast<float, 32>(NEG),
                                  aie::mask<32>::from_uint32(~((1u << (4 * (u + 1))) - 1))), 1, NR);
        // O = acc / l * sigmoid(gate), bf16
        for (int u = 0; u < NR; u++) {
            float* st = a + X_ST + ST_ROW * u;
            const bf16* gf = (const bf16*)(a + X_GF + 192 * u);
            for (int i = 0; i < 3; i++) {
                const v16 rl = inv_f32(aie::broadcast<float, 16>(st[ST_L + i]));
                float* ap = st + DH * i;
                for (int c = 0; c < DH; c += 16)
                    aie::store_v(ap + c, fmul(fmul(aie::load_v<16>(ap + c), rl), aie::accum<accfloat, 16>(aie::load_v<16>(gf + DH * i + c)).to_vector<float>()));
            }
            to_bf16((bf16*)(a + X_RB) + 384 * u, st, 384);
        }
        write(a + X_RING, 1536);
        write(a + X_RB, 768);
    }
#else
    if (op == OP_MIX) {
        const int pre = a1, fl = h[2], p = h[3], S = h[4], nq = h[5], om = h[6], nn = h[7], row = h[8], rep = (fl & 8) ? h[9] : (fl & 16) ? 0 : 1, nh = h[10];
        float* const cu = a + S * DM;
        float* const t = a + M_T;
        float* const sc = a + M_SC;   // [0, 8) expert weights, [8, 13) 1 / rms, [16, 32) mix weights
        read((uint8*)a, 4 * S * DM);
        if (pre & 1) {   // 1: the top-k unit then 16 expert units; 3 (batched verify, row h[8]): ids, weights, union units then (half, union slot) experts
                         //    (fl 32: slots [0, h[10]) per half)
            float* const w = t + 384;   // units [0, 288), slot weights [288, 336), their bf16 hi, lo [336, 384)
            const int n3 = pre == 3 ? 48 : 8;
            read((uint8*)w, (pre == 3 ? 3 : 1) * 4 * Y_UNIT);
            float* const sw = w + 288;
            for (int s = 0; s < n3; s++) {
                float x = w[8 + s];
                if (pre == 3) {
                    const int* ids = (const int*)w;
                    x = 0.0f;
                    const int u = s < ids[64] ? ids[2 * Y_UNIT + s] : -1;
                    for (int k = 0; k < 8; k++) if (ids[8 * row + k] == u) x = w[Y_UNIT + 8 * row + k];
                }
                sw[s] = x;
            }
            bf16* const wh = (bf16*)(w + 336);
            for (int g = 0; g < 48; g += 16) split_scalars(wh + g, wh + 48 + g, sw + g);
            for (int c = 0; c < DM; c += 16) aie::store_v(cu + c, aie::zeros<float, 16>());
            const int ng = pre == 3 && (fl & 32) ? nh : n3;   // fl 32: the host streams only slots [0, h[10]) of each half
            for (int s = 0; s < 2 * ng; s++) {
                float* o = cu + (s >= ng) * 1152;
                const int sl = s >= ng ? s - ng : s;
                for (int u = 0; u < 12; u += 4, o += 4 * Y_UNIT) axpy32(o, view(t, 16 * Y_UNIT), wh[sl], wh[48 + sl], 4 * Y_UNIT);
            }
        } else {
            read((uint8*)cu, 4 * DM);
            if (pre == 2)
                for (int c = 0; c < DM; c += Y_UNIT) {
                    read((uint8*)t, 4 * Y_UNIT);
                    for (int k = 0; k < Y_UNIT; k += 16) aie::store_v(cu + c + k, aie::add(aie::load_v<16>(cu + c + k), aie::load_v<16>(t + k)));
                }
        }
        if (fl & 9) for (int r = 0; r < rep; r++) write(cu, DM);   // the ring row, rep times (the batched verify's pre-pass: fl 8; rep 0: none)
        if (fl & 1) {
            const int r0 = 4 * Y_UNIT + ((p - 3) & 3) * Y_UNIT, r1 = 4 * Y_UNIT + ((p - 2) & 3) * Y_UNIT, r2 = 4 * Y_UNIT + ((p - 1) & 3) * Y_UNIT;
            for (int c = 0; c < DM; c += Y_UNIT) {
                conv32(cu + c, view(t, 8 * 4 * Y_UNIT), r0, r1, r2);
            }
        }
        if (fl & 2)
            for (int c = 0; c < DM; c += Y_UNIT) {
                read((uint8*)t, 4 * Y_UNIT);
                for (int k = 0; k < Y_UNIT; k += 16) aie::store_v(cu + c + k, aie::add(aie::load_v<16>(cu + c + k), aie::load_v<16>(t + k)));
            }
        if (fl & 4) write(cu, DM);
        const int ns = S + 1;
        const bf16* const xb = (const bf16*)a;   // the rows split as [chunk][hi | lo] from here on (cur: until om 2 rewrites it)
        if (nq > 0) {
            split_rows(a, ns);
            for (int i = 0; i < ns; i++) sc[8 + i] = rsqrt_mean(self_dot(xb + 2 * i * DM), 1.0f / DM).get(0);
        }
        for (int j = 0; j < nq; j++) {
            // q . x_i over the streamed query
            alignas(aie::vector_decl_align) float d[16];
            alignas(64) float pd[5 * 32];
            for (int i = 0; i < 5 * 32; i += 16) aie::store_v(pd + i, aie::zeros<float, 16>());
            for (int c = 0; c < DM; c += 4 * Y_UNIT) {
                const float* q = view(t, 16 * Y_UNIT);
                dots32(pd, q, xb + 2 * c, ns, 4);
            }
            for (int i = 0; i < 16; i++) d[i] = i < ns ? aie::reduce_add(aie::load_v<32>(pd + 32 * i)) : 0.0f;
            // softmax over the live lanes (vector ops; no scalar float math)
            const auto live = aie::mask<16>::from_uint32((1u << ns) - 1);
            const v16 rs = aie::load_unaligned_v<16>(sc + 8);
            const v16 dv = aie::select(aie::broadcast<float, 16>(NEG), fmul(aie::load_v<16>(d), fmul(rs, 1.0f / 48)), live);
            const v16 e = exp_f32(aie::sub(dv, aie::broadcast<float, 16>(aie::reduce_max(dv))));
            const v16 r = inv_f32(aie::broadcast<float, 16>(aie::reduce_add(e)));
            float* cw = sc + 16;
            aie::store_v(cw, aie::select(aie::zeros<float, 16>(), fmul(fmul(e, r), rs), live));
            alignas(aie::vector_decl_align) bf16 ch[16], cl[16];
            split_scalars(ch, cl, cw);
            if (om == 0 || om == 3) {
                for (int c = 0; c < DM; c += Y_UNIT) { float* y = y_get(); mix32(y, xb + 2 * c, ch, cl, ns); y_put(); }
                if (om == 0) continue;
            }
            if (nn || om == 3) {   // 1 / rms of the mix, folded into its weights
                const float ss = mix_ss(xb, ch, cl, ns);
                aie::store_v(cw, fmul(aie::load_v<16>(cw), rsqrt_mean(ss, 1.0f / DM)));
                split_scalars(ch, cl, cw);
            }
            if (om != 2) {
                for (int c = 0; c < DM; c += 2 * Y_UNIT) {
                    float* y = y_get();
                    const float* g = nn ? view(t, 8 * Y_UNIT) : nullptr;
                    mix_bf16((bf16*)y, xb + 2 * c, ch, cl, ns, g);
                    y_put();
                }
            } else {   // in place into cur, then hi, lo, hi
                for (int c = 0; c < DM; c += Y_UNIT) {
                    mix32(t, xb + 2 * c, ch, cl, ns);
                    if (nn) gmul32(cu + c, t, view(t + Y_UNIT, 4 * Y_UNIT));
                    else copy32((uint8*)(cu + c), (const uint8*)t, 4 * Y_UNIT);
                }
                write_hlh(cu, t);
            }
        }
        give();
    }
#endif
    mem_barrier();
    rl[0] = wi;
    rl[1] = yi;
    mem_barrier();
    p_release(GL_DONE);
}
#pragma clang attribute pop
