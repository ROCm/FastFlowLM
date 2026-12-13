// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __GDN_CHUNKED_H__
#define __GDN_CHUNKED_H__

#include <bit>

// Chunked GateDeltaNet prefill: one CT block of C = 16 tokens at a time instead
// of one token at a time. Same unit as the per-token kernel (one v-head, one
// 32-wide V slice), same buffers, locks and DMA; only the core function differs.
//
// H = state^T (DK x 32, row c = S_in_chunk[c*32 .. c*32+31]). Per block, with
// D_ij = alpha_{j+1} .. alpha_i (j <= i), E_i = alpha_0 .. alpha_i,
// dC_i = D_{C-1,i}, eC = E_{C-1}:
//
//     A  = strict_lower(beta_i (K K^T)_ij D_ij)
//     Y  = beta V - (beta E) * (K H)
//     Vn = (I + A)^-1 Y                      forward substitution, in place on Y
//     O  = E * (Q H) + lower_incl(Q K^T o D) Vn
//     H <- eC H + K^T (dC * Vn)
//
// which is the per-token recurrence S_t = alpha_t S_{t-1} + beta_t (v_t -
// alpha_t S_{t-1} k_t) k_t^T, o_t = S_t q_t, regrouped. Decay factors are fp32
// running products of alpha, the same products the per-token kernel forms.
//
// Accuracy ("acc" mode, FAST = false): Q, K, V are exact bf16 operands; every
// fp32 operand (H, Vn, A, P and the per-token scalars) enters the bf16 MACs as a
// hi + lo bf16 pair, fp32 accumulate, lo*lo dropped. H is kept between blocks as
// hi/lo bf16 rows in place of the fp32 rows (same 128 B per row) and converted
// back to fp32 before S is sent out. Error ~1e-5 relative, ~200x below the bf16
// rounding of the output. FAST = true uses the hi parts only (one pass).
//
// aie2p has no exact dense bf16 mmul (only bfp16), so everything below runs on
// 32-lane elementwise MACs.

#include <aie_api/aie.hpp>
#include "bf16_limb_math.hpp"
#include "aie_kernel_utils.h"

// Buffers below are reused in place as float and as bf16 (state, Y/Vn, A, P), so
// this file is compiled with -fno-strict-aliasing (makefiles/kernel.mk). Peano
// cannot lower an asm memory barrier, so there is no other fence.

// Restructured sections, 1 = on, 0 = the previous form: the Gram rows (GDN_GRAM_V2, off: no gain measured), and the
// forward substitution plus pass 2's P Vn (GDN_TRI_V2). Same products; only the summation order differs.
#ifndef GDN_GRAM_V2
#define GDN_GRAM_V2 0
#endif
#ifndef GDN_TRI_V2
#define GDN_TRI_V2 1
#endif
// Timing experiments only (wrong output): 1 skips the block math, 2 also the state conversions and the S copy-out.
#ifndef GDN_SKIP_MATH
#define GDN_SKIP_MATH 0
#endif
// 1 = the products over DK or over the block (K K^T, Q K^T, K H, Q H and the state update) on the bfp16 matrix unit,
// operands as hi + lo bfp16 pairs; the state is then kept as fp32 H^T 8 x 8 tiles inside a head. 0 = the 32-lane MACs.
// Qwen3.5-4B prefill at 1k: conv1d + delta net 6.50 -> 4.62 ms per layer, top-100 KLD mean 0.00174 -> 0.00147.
#ifndef GDN_MMUL
#define GDN_MMUL 1
#endif
// GDN_MMUL: 1 = the Q tiles of Q H as hi + lo bfp16 (bf16-exact), 0 = hi only (the bfp16 block exponent costs the
// smaller elements of each 8-group their low bits; out relL2 2.5e-3 -> 2.9e-3 on the unit test). K H always takes K's
// hi part only: it reaches the output through the state update, where the difference does not show (S relL2 same).
#ifndef GDN_XLO
#define GDN_XLO 1
#endif
// 1 = the CT DMA writes Q and K as 8 x 8 tiles (iron --qk-tiles 1, the same value on both sides): per block, column
// group cb (8 elements of DK, the 17th holds alpha) at 128 cb, token t at 8 t inside it, so tile (token block tb,
// cb) is the 64 elements at 128 cb + 64 tb. One 64-lane load per tile instead of 8 strided ones. V stays in rows.
#ifndef GDN_QK_TILES
#define GDN_QK_TILES 0
#endif
#if GDN_QK_TILES && !GDN_MMUL
#error "GDN_QK_TILES needs GDN_MMUL"
#endif
// 1 = the decay rows D_i by a suffix-product scan over the lanes inside the A / P loop (rows independent, 4 products
// deep), 0 = the running product d_i = d_{i-1} alpha_i (16 products deep). Same products, other order.
#ifndef GDN_DSCAN
#define GDN_DSCAN 0
#endif
// row pairs per iteration of the A / P loop (the loop is not software-pipelined: unrolling gives the scheduler
// independent chains to interleave)
#ifndef GDN_AP_UNROLL
#define GDN_AP_UNROLL 1
#endif
// 1 = the A / P products (beta D, D / sqrt(DK), KK o ., QK o .) as 2-limb x 2-limb (3 MACs, ~16 bits: A and P are
// stored as hi + lo bf16 anyway), 0 = 3-limb triangular (6 MACs, fp32-exact). The running product D stays exact.
#ifndef GDN_AP_LOW
#define GDN_AP_LOW 0
#endif
#if GDN_AP_LOW && GDN_DSCAN
#error "GDN_AP_LOW needs GDN_DSCAN 0"
#endif

namespace gdn_chunk {

constexpr int C  = 16;   // tokens per block (= CT_L_size)
constexpr int VS = 32;   // V slice per core (= V_chunk)
constexpr int DK = 128;
constexpr int DV = 128;
// Token stride of the Q/K/V CT buffers (padded_QKV_size): DK + 2 (the alpha/beta
// float) rounded up to 32, a constant() in iron/GateDeltaNet_prefill_aie.py.
constexpr int ROW = 160;

// Scratch, 4.8 KB (the core has ~4.9 KB of data memory left).
// Y rows (fp32), then Vn / Vn' rows as [hi 32 | lo 32] bf16, in place.
alignas(64) float gdn_y[C * VS];
// K K^T -> A (fp32, 16 x 16), then split in place: per 32 floats [hi 32 | lo 32].
alignas(64) float gdn_a[C * C];
// Q K^T -> P, same layout as gdn_a.
alignas(64) float gdn_p[C * C];
// Per-token fp32 scalars, one 16-lane row each.
alignas(64) float gdn_sc[5 * C];
// Their bf16 limbs, one 16-lane row each.
constexpr int SC_ALPHA = 0, SC_BETA = 16, SC_E = 32, SC_BE = 48, SC_DC = 64;
// limb rows of gdn_lb
constexpr int LB_BETA = 0;   // 3 limbs
constexpr int LB_BE   = 3;   // 3 limbs
#if GDN_MMUL
// no E limbs: the MMUL pass 3 has no decay term (the data memory is full, these 96 bytes hold the scale s)
#ifdef GDN_DECAY_VENDOR
#error "GDN_MMUL needs the default decay section"
#endif
constexpr int LB_DC   = 6;   // 2 limbs
constexpr int LB_ES   = 8;   // 2 limbs, E / sqrt(DK)
alignas(64) bfloat16 gdn_lb[10 * C];
#else
constexpr int LB_E    = 6;   // 3 limbs (the 3rd only for eC)
constexpr int LB_DC   = 9;   // 2 limbs
constexpr int LB_ES   = 11;  // 2 limbs, E / sqrt(DK)
alignas(64) bfloat16 gdn_lb[13 * C];
#endif

using acc32 = aie::accum<accfloat, 32>;
using vbf   = aie::vector<bfloat16, 32>;
using vf    = aie::vector<float, 32>;

inline vbf bc(bfloat16 x) { return aie::broadcast<bfloat16, 32>(x); }

inline vbf limb(int row, int t) { return bc(gdn_lb[row * C + t]); }

// Pairwise sum of chunks: out = even chunks of [a | b] + odd chunks of [a | b].
// With chunk = 16, 8, 4, 2 in turn this folds 16 vectors into one, sums of
// vector j in lanes 2j, 2j+1; a last fold(r, r, 1) puts them in lanes 0..15.
inline vf fold(vf a, vf b, unsigned chunk)
{
    auto [x, y] = aie::interleave_unzip(a, b, chunk);
    return aie::add(x, y);
}

// hi/lo split of a 32-float vector, stored as [hi 32 | lo 32] at dst.
inline void store_hilo(bfloat16* dst, vf x)
{
    auto l = bf16_limb::split_f32(x);
    aie::store_v(dst, l.first);
    aie::store_v(dst + 32, l.second);
}

// A / P element (i, j) after the in-place split: hi at the returned index, lo 32 after.
inline int mat_hi(int i, int j) { return 64 * (i >> 1) + 16 * (i & 1) + j; }

// fp32 rows -> [hi | lo] bf16 rows, in place.
inline void state_to_hilo(float* S)
{
    bfloat16* Sb = reinterpret_cast<bfloat16*>(S);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(DK, DK)
    for (int c = 0; c < DK; c++) {
        vf x = aie::load_v<32>(S + c * VS);
        store_hilo(Sb + c * 64, x);
    }
}

inline void state_from_hilo(float* S)
{
    const bfloat16* Sb = reinterpret_cast<const bfloat16*>(S);
    const vbf one = bf16_limb::ones<32>();
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(DK, DK)
    for (int c = 0; c < DK; c++) {
        vbf h = aie::load_v<32>(Sb + c * 64);
        vbf l = aie::load_v<32>(Sb + c * 64 + 32);
        acc32 acc = aie::mul(l, one);
        acc = aie::mac(acc, h, one);
        aie::store_v(S + c * VS, acc.template to_vector<float>());
    }
}

#if GDN_MMUL
// mac_8x8_8x8T: C[m][n] += sum_k A[m][k] B[n][k], A and B 8 x 8 row-major tiles in bfp16 (one exponent per row of 8
// k values, int8 mantissas). An fp32 tile x enters as hi = bfp16(x) and lo = bfp16(x - hi), x - hi formed exactly as
// x minus hi times the identity; a product is lo*hi + hi*lo + hi*hi (~2^-14 of the largest element of each row).
using v64b  = aie::vector<bfloat16, 64>;
using v64f  = aie::vector<float, 64>;
using acc64 = aie::accum<accfloat, 64>;
struct bfp2 {
    v64bfp16ebs8 h, l;
};

alignas(64) bfloat16 gdn_eye[64] = {
    1, 0, 0, 0, 0, 0, 0, 0,  0, 1, 0, 0, 0, 0, 0, 0,  0, 0, 1, 0, 0, 0, 0, 0,  0, 0, 0, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 0, 0, 0,  0, 0, 0, 0, 0, 1, 0, 0,  0, 0, 0, 0, 0, 0, 1, 0,  0, 0, 0, 0, 0, 0, 0, 1};

// The state is kept scaled, H = s * Hs: a block multiplies s by its decay eC (the products with H take s as a factor
// of their per-token scalars, the update adds Vn'^T K / s), so H itself is never multiplied by eC. Once s falls below
// 2^-90, its power of two moves into Hs (pass 3 first subtracts it from the exponents) and s keeps the mantissa.
float gdn_s = 1.0f;     // s
int gdn_rd = 0;         // that power of two as an exponent-field difference, (-log2) << 23
bool gdn_renorm = false;

inline __attribute__((always_inline)) v64bfp16ebs8 eye_bfp() { return ::to_v64bfp16ebs8(acc64(aie::load_v<64>(gdn_eye))); }

inline __attribute__((always_inline)) bfp2 split64(acc64 x, v64bfp16ebs8 eye)
{
    bfp2 r;
    r.h = ::to_v64bfp16ebs8(x);
    acc64 d = ::msc_8x8_8x8T(r.h, eye, x);
    r.l = ::to_v64bfp16ebs8(d);
    return r;
}

inline __attribute__((always_inline)) acc64 mac3(const bfp2& a, const bfp2& b, acc64 c)
{
    c = ::mac_8x8_8x8T(a.l, b.h, c);
    c = ::mac_8x8_8x8T(a.h, b.l, c);
    return ::mac_8x8_8x8T(a.h, b.h, c);
}

// 8 x 8 tile at p, rows `stride` elements apart
template <typename T>
inline __attribute__((always_inline)) aie::vector<T, 64> ld_tile(const T* p, int stride)
{
    aie::vector<T, 64> t;
    AIE_LOOP_UNROLL_FULL
    for (int r = 0; r < 8; r++) t.insert(r, aie::load_v<8>(p + r * stride));
    return t;
}

template <typename T>
inline __attribute__((always_inline)) void st_tile(T* p, int stride, aie::vector<T, 64> t)
{
    AIE_LOOP_UNROLL_FULL
    for (int r = 0; r < 8; r++) aie::store_v(p + r * stride, t.template extract<8>(r));
}

// Exact 8 x 8 fp32 transpose: the low and the high 16 bits of each element transposed as two 16-bit planes.
inline __attribute__((always_inline)) v64f tr8f(v64f x)
{
    aie::vector<uint16, 128> u = x.template cast_to<uint16>();
    auto [lo, hi] = aie::interleave_unzip(u.template extract<64>(0), u.template extract<64>(1), 1);
    auto [a, b] = aie::interleave_zip(aie::transpose(lo, 8, 8), aie::transpose(hi, 8, 8), 1);
    return aie::concat(a, b).template cast_to<float>();
}

// Q or K tile (token block tb, column block cb) of the block at X
inline __attribute__((always_inline)) aie::vector<bfloat16, 64> qk_tile(const bfloat16* X, int row, int tb, int cb)
{
#if GDN_QK_TILES
    return aie::load_v<64>(X + 128 * cb + 64 * tb);
#else
    return ld_tile(X + 8 * tb * row + 8 * cb, row);
#endif
}

// a0, a1 = X H for token block tb of the block at X and the V blocks vb0, vb0 + 1 (H^T tiles), over the DK column
// blocks. Two accumulators leave three of the five 64-lane registers for the splits, so the iterations overlap.
template <bool XLO>
inline __attribute__((always_inline)) void xh_pair(const bfloat16* X, int tb, int row, const float* S, int vb0,
                                                   v64bfp16ebs8 eye, acc64& a0, acc64& a1)
{
    a0 = aie::zeros<accfloat, 64>();
    a1 = aie::zeros<accfloat, 64>();
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(DK / 8, DK / 8)
    for (int cb = 0; cb < DK / 8; cb++) {
        const float* h = S + 256 * cb + 64 * vb0;
        if constexpr (XLO) {
            const bfp2 x = split64(acc64(qk_tile(X, row, tb, cb)), eye);
            a0 = mac3(x, split64(acc64(aie::load_v<64>(h)), eye), a0);
            a1 = mac3(x, split64(acc64(aie::load_v<64>(h + 64)), eye), a1);
        } else {
            const v64bfp16ebs8 x = ::to_v64bfp16ebs8(acc64(qk_tile(X, row, tb, cb)));
            const bfp2 h0 = split64(acc64(aie::load_v<64>(h)), eye), h1 = split64(acc64(aie::load_v<64>(h + 64)), eye);
            a0 = ::mac_8x8_8x8T(x, h0.h, ::mac_8x8_8x8T(x, h0.l, a0));
            a1 = ::mac_8x8_8x8T(x, h1.h, ::mac_8x8_8x8T(x, h1.l, a1));
        }
    }
}

// out (8 rows, VS apart) = X H for token block tb of the block at X. Not inlined: inside block() the register
// allocation of the loop depends on the surrounding code (it spilled operands once the decay section changed).
template <bool XLO>
__attribute__((noinline)) void xh_tb(const bfloat16* X, int tb, int row, const float* S, float* out)
{
    const v64bfp16ebs8 eye = eye_bfp();
    for (int vp = 0; vp < 2; vp++) {
        acc64 a0, a1;
        xh_pair<XLO>(X, tb, row, S, 2 * vp, eye, a0, a1);
        st_tile(out + 16 * vp, VS, a0.template to_vector<float>());
        st_tile(out + 16 * vp + 8, VS, a1.template to_vector<float>());
    }
}

// S <- 2^-k S element-wise, rd = k << 23 > 0, by the exponent field; an element that would go subnormal becomes 0
__attribute__((noinline)) void scale_state_pow2(float* S, int rd)
{
    using vi = aie::vector<int32, 32>;
    const vi d = aie::broadcast<int32, 32>(rd), em = aie::broadcast<int32, 32>(0x7F800000);
    int32* p = reinterpret_cast<int32*>(S);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(VS * DK / 32, VS * DK / 32)
    for (int i = 0; i < VS * DK / 32; i++) {
        const vi h = aie::load_v<32>(p + 32 * i);
        aie::store_v(p + 32 * i, aie::select(aie::zeros<int32, 32>(), aie::sub(h, d), aie::gt(aie::bit_and(h, em), d)));
    }
}

// S <- f S element-wise, fp32 x fp32 as limb products
__attribute__((noinline)) void scale_state(float* S, float f)
{
    const bf16_limb::limbs3<32> fl = bf16_limb::split_f32_3(aie::broadcast<float, 32>(f));
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(VS * DK / 32, VS * DK / 32)
    for (int i = 0; i < VS * DK / 32; i++) {
        const vf h = aie::load_v<32>(S + 32 * i);
        aie::store_v(S + 32 * i, bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(), bf16_limb::split_f32_3(h), fl)
                                     .template to_vector<float>());
    }
}

// S rows (H, c-major, 32 floats each) <-> H^T tiles, in place: tile (vb, cb) = (H[8 cb .. +7][8 vb .. +7])^T at
// 256 cb + 64 vb, the same 1 KB as the 8 rows it comes from.
inline void state_to_tiles(float* S)
{
    for (int cb = 0; cb < DK / 8; cb++) {
        float* p = S + 256 * cb;
        v64f t0 = ld_tile(p, VS), t1 = ld_tile(p + 8, VS), t2 = ld_tile(p + 16, VS), t3 = ld_tile(p + 24, VS);
        aie::store_v(p, tr8f(t0));
        aie::store_v(p + 64, tr8f(t1));
        aie::store_v(p + 128, tr8f(t2));
        aie::store_v(p + 192, tr8f(t3));
    }
}

inline void state_from_tiles(float* S)
{
    for (int cb = 0; cb < DK / 8; cb++) {
        float* p = S + 256 * cb;
        v64f t0 = tr8f(aie::load_v<64>(p)), t1 = tr8f(aie::load_v<64>(p + 64));
        v64f t2 = tr8f(aie::load_v<64>(p + 128)), t3 = tr8f(aie::load_v<64>(p + 192));
        st_tile(p, VS, t0);
        st_tile(p + 8, VS, t1);
        st_tile(p + 16, VS, t2);
        st_tile(p + 24, VS, t3);
    }
}
#endif

// alpha of token t (the float after the DK elements of K)
inline float qk_alpha(const bfloat16* K, int row, int t)
{
#if GDN_QK_TILES
    return *reinterpret_cast<const float*>(K + DK * C + 8 * t);
#else
    return *reinterpret_cast<const float*>(K + t * row + DK);
#endif
}

// Rows n..C-1 of a partial block become no-op tokens: q = k = v = 0, alpha = 1,
// beta = 0. They then add nothing to O or H, and the decay products stop at n-1.
inline void pad_tail(bfloat16* Q, bfloat16* K, bfloat16* V, int row, int n)
{
    const vbf z = aie::zeros<bfloat16, 32>();
    for (int t = n; t < C; t++) {
        for (int k = 0; k < DK / 32; k++) {
#if !GDN_QK_TILES
            aie::store_v(Q + t * row + 32 * k, z);
            aie::store_v(K + t * row + 32 * k, z);
#endif
            aie::store_v(V + t * row + 32 * k, z);
        }
#if GDN_QK_TILES
        for (int cb = 0; cb < DK / 8; cb++) {
            aie::store_v(Q + 128 * cb + 8 * t, z.extract<8>(0));
            aie::store_v(K + 128 * cb + 8 * t, z.extract<8>(0));
        }
        *reinterpret_cast<float*>(K + DK * C + 8 * t) = 1.0f;
#else
        *reinterpret_cast<float*>(K + t * row + DK) = 1.0f;
#endif
        *reinterpret_cast<float*>(V + t * row + DV) = 0.0f;
    }
}

// One call site; inlined so no call/stack frame sits on the per-block path.
template <bool FAST>
inline __attribute__((always_inline)) void block(const bfloat16* __restrict Q, const bfloat16* __restrict K, const bfloat16* __restrict V,
                  int row, int v_off, float* S, bfloat16* __restrict out, float inv_sqrt_DH)
{
    bfloat16* Sb = reinterpret_cast<bfloat16*>(S);
    bfloat16* yb = reinterpret_cast<bfloat16*>(gdn_y);
    const bfloat16* Ab = reinterpret_cast<const bfloat16*>(gdn_a);
    const bfloat16* Pb = reinterpret_cast<const bfloat16*>(gdn_p);

    // q is not scaled in place (the Q buffer is left as the DMA wrote it): the
    // 1/sqrt(DK) factor goes into P and into the E limbs of pass 2 instead.

    // ---- alpha, beta ----
    for (int t = 0; t < C; t++) {
        gdn_sc[SC_ALPHA + t] = qk_alpha(K, row, t);
        gdn_sc[SC_BETA + t]  = *reinterpret_cast<const float*>(V + t * row + DV);
    }

    // ---- K K^T, Q K^T rows, exact bf16 products ----
    // Row i: the 16 dot products (32-lane partial sums each) are folded into one
    // 16-lane vector by a shuffle-add tree instead of 16 separate reductions.
    // Entries j > i come out 0 or are masked by the decay rows below.
#if GDN_MMUL
    // 8 x 8 tiles (token block i, token block j) over the 16 column blocks of DK; the tile above the diagonal is 0.
    {
        const v64bfp16ebs8 eye = eye_bfp();
        for (int m = 0; m < 2; m++) {
            const bfloat16* X = m ? Q : K;
            acc64 g00 = aie::zeros<accfloat, 64>(), g10 = aie::zeros<accfloat, 64>(), g11 = aie::zeros<accfloat, 64>();
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(DK / 8, DK / 8)
            for (int cb = 0; cb < DK / 8; cb++) {
                const bfp2 k0 = split64(acc64(qk_tile(K, row, 0, cb)), eye);
                const bfp2 k1 = split64(acc64(qk_tile(K, row, 1, cb)), eye);
                const bfp2 x0 = m ? split64(acc64(qk_tile(X, row, 0, cb)), eye) : k0;
                const bfp2 x1 = m ? split64(acc64(qk_tile(X, row, 1, cb)), eye) : k1;
                g00 = mac3(x0, k0, g00);
                g10 = mac3(x1, k0, g10);
                g11 = mac3(x1, k1, g11);
            }
            float* G = m ? gdn_p : gdn_a;
            st_tile(G, C, g00.template to_vector<float>());
            st_tile(G + 8, C, aie::zeros<float, 64>());
            st_tile(G + 8 * C, C, g10.template to_vector<float>());
            st_tile(G + 8 * C + 8, C, g11.template to_vector<float>());
        }
    }
#elif GDN_GRAM_V2
    // K K^T and Q K^T in two separate sweeps, each column group's partial fold parked in gdn_y (free until the decay
    // rows): with both matrices and all four groups live at once the row spilled most of its registers.
    for (int m = 0; m < 2; m++) {
        const bfloat16* X = m ? Q : K;
        float* G = m ? gdn_p : gdn_a;
        for (int i = 0; i < C; i++) {
            const bfloat16* xi = X + i * row;
            const vbf x0 = aie::load_v<32>(xi), x1 = aie::load_v<32>(xi + 32);
            const vbf x2 = aie::load_v<32>(xi + 64), x3 = aie::load_v<32>(xi + 96);
            const int ng = (i >> 2) + 1;
            AIE_LOOP_RANGE(1, 4)
            for (int jj = 0; jj < ng; jj++) {
                vf v[4];
                AIE_LOOP_UNROLL_FULL
                for (int u = 0; u < 4; u++) {
                    const bfloat16* kj = K + (4 * jj + u) * row;
                    acc32 a = aie::mul(x0, aie::load_v<32>(kj));
                    a = aie::mac(a, x1, aie::load_v<32>(kj + 32));
                    a = aie::mac(a, x2, aie::load_v<32>(kj + 64));
                    a = aie::mac(a, x3, aie::load_v<32>(kj + 96));
                    v[u] = a.template to_vector<float>();
                }
                aie::store_v(gdn_y + 32 * jj, fold(fold(v[0], v[1], 16), fold(v[2], v[3], 16), 8));
            }
            for (int jj = ng; jj < 4; jj++) aie::store_v(gdn_y + 32 * jj, aie::zeros<float, 32>());
            vf r = fold(fold(aie::load_v<32>(gdn_y), aie::load_v<32>(gdn_y + 32), 4),
                        fold(aie::load_v<32>(gdn_y + 64), aie::load_v<32>(gdn_y + 96), 4), 2);
            aie::store_v(G + 16 * i, fold(r, r, 1).template extract<16>(0));
        }
    }
#else
    for (int i = 0; i < C; i++) {
        const bfloat16* ki = K + i * row;
        const bfloat16* qi = Q + i * row;
        vf gk[4], gq[4];
        AIE_LOOP_UNROLL_FULL
        for (int jj = 0; jj < 4; jj++) {
            if (4 * jj > i) {
                gk[jj] = aie::zeros<float, 32>();
                gq[jj] = aie::zeros<float, 32>();
                continue;
            }
            vf vk[4], vq[4];
            AIE_LOOP_UNROLL_FULL
            for (int u = 0; u < 4; u++) {
                const bfloat16* kj = K + (4 * jj + u) * row;
                vbf kj0 = aie::load_v<32>(kj);
                acc32 ak = aie::mul(aie::load_v<32>(ki), kj0);
                acc32 aq = aie::mul(aie::load_v<32>(qi), kj0);
                AIE_LOOP_UNROLL_FULL
                for (int k = 1; k < DK / 32; k++) {
                    vbf kjk = aie::load_v<32>(kj + 32 * k);
                    ak = aie::mac(ak, aie::load_v<32>(ki + 32 * k), kjk);
                    aq = aie::mac(aq, aie::load_v<32>(qi + 32 * k), kjk);
                }
                vk[u] = ak.template to_vector<float>();
                vq[u] = aq.template to_vector<float>();
            }
            gk[jj] = fold(fold(vk[0], vk[1], 16), fold(vk[2], vk[3], 16), 8);
            gq[jj] = fold(fold(vq[0], vq[1], 16), fold(vq[2], vq[3], 16), 8);
        }
        vf rk = fold(fold(gk[0], gk[1], 4), fold(gk[2], gk[3], 4), 2);
        vf rq = fold(fold(gq[0], gq[1], 4), fold(gq[2], gq[3], 4), 2);
        aie::store_v(gdn_a + 16 * i, fold(rk, rk, 1).template extract<16>(0));
        aie::store_v(gdn_p + 16 * i, fold(rq, rq, 1).template extract<16>(0));
    }
#endif

#ifndef GDN_DECAY_VENDOR
    // ---- decay rows D_i, A = beta (KK o D), P = QK o D, E, dC, and the splits ----
    // Every fp32 x fp32 product is a 6-MAC triangular limb chain (bf16_limb::mac_limbs3_tri, fp32-exact in practice):
    // aie::mul on two fp32 vectors is the vendor's 9 products into a serial add tree, ~40 bundles each, which made
    // this section ~13% of the block. The serial part (the running product D_i) is one product per row; A and P are
    // then formed two rows per 32-lane op.
    {
        using v16 = aie::vector<float, 16>;
        using b16 = aie::vector<bfloat16, 16>;
        using acc16 = aie::accum<accfloat, 16>;
        auto bc16 = [](bfloat16 x) { return aie::broadcast<bfloat16, 16>(x); };
        // 2 rows of one limb row of gdn_lb, each broadcast over its 16 lanes
        auto bc2 = [&](int lrow, int t) { return aie::concat(bc16(gdn_lb[lrow * C + t]), bc16(gdn_lb[lrow * C + t + 1])); };
        auto l3 = [](int sc, int lb, int nl) {
            bf16_limb::limbs3<C> l = bf16_limb::split_f32_3(aie::load_v<C>(gdn_sc + sc));
            aie::store_v(gdn_lb + lb * C, l.l0);
            aie::store_v(gdn_lb + (lb + 1) * C, l.l1);
            if (nl > 2) aie::store_v(gdn_lb + (lb + 2) * C, l.l2);
        };
        // alpha limbs in the LB_DC/LB_ES rows (free until the end of this section)
        l3(SC_ALPHA, LB_DC, 3);
        l3(SC_BETA, LB_BETA, 3);

        const v16 one16 = aie::broadcast<float, 16>(1.0f);
#if GDN_DSCAN
        // alpha_{j+1} on lane j of both 16-lane halves (lane 15: 1)
        const vf a2 = [&] {
            const v16 a1 = aie::shuffle_down_fill(aie::load_v<16>(gdn_sc + SC_ALPHA), one16, 1);
            return aie::concat(a1, a1);
        }();
        const vbf b1 = aie::broadcast<bfloat16, 32>(1.0f), b0 = aie::zeros<bfloat16, 32>();
#else
        // D_i rows into gdn_y (free until pass 1): d_i = d_{i-1} alpha_i, lane i set to 1, lanes j > i stay 0
        v16 d = aie::zeros<float, 16>();
        for (int i = 0; i < C; i++) {
            const bf16_limb::limbs3<16> al{bc16(gdn_lb[LB_DC * C + i]), bc16(gdn_lb[(LB_DC + 1) * C + i]),
                                           bc16(gdn_lb[(LB_DC + 2) * C + i])};
            acc16 r = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 16>(), bf16_limb::split_f32_3(d), al);
            d = aie::select(r.template to_vector<float>(), one16, aie::mask<16>::from_uint32(1u << i));
            aie::store_v(gdn_y + 16 * i, d);
        }
        aie::store_v(gdn_sc + SC_DC, d);                       // dC_i = D_{C-1,i}
#endif

        // A = KK o (beta_i D_i), P = QK o (D_i / sqrt(DK)), two rows at a time, split in place as [hi | lo]
        const bf16_limb::limbs3<32> sl = bf16_limb::split_f32_3(aie::broadcast<float, 32>(inv_sqrt_DH));
        AIE_LOOP_RANGE(C / 2, C / 2)
        AIE_LOOP_UNROLL(GDN_AP_UNROLL)
        for (int p = 0; p < C / 2; p++) {
#if GDN_DSCAN
            // rows i = 2p, 2p + 1 (one per 16-lane half) into gdn_y (free until pass 1): row i starts as alpha_{j+1}
            // on lanes j < i and 1 elsewhere; r_j *= r_{j+s} (lanes past the half read 1) for s = 1, 2, 4, 8 leaves
            // D_{i,j} = alpha_{j+1} .. alpha_i, 1 on lane i; lanes j > i are then set to 0.
            const unsigned lo0 = (1u << (2 * p)) - 1, lo1 = (2u << (2 * p)) - 1;
            vf r = aie::select(aie::broadcast<float, 32>(1.0f), a2, aie::mask<32>::from_uint32(lo0 | (lo1 << 16)));
            AIE_LOOP_UNROLL_FULL
            for (int k = 0; k < 4; k++) {
                const int s = 1 << k;
                const aie::mask<32> top = aie::mask<32>::from_uint32(((1u << s) - 1) << (16 - s));
                auto sh = [&](vbf x, vbf fill) { return aie::select(aie::shuffle_down_fill(x, fill, s), fill, top); };
                const bf16_limb::limbs3<32> l = bf16_limb::split_f32_3(r);
                const bf16_limb::limbs3<32> h{sh(l.l0, b1), sh(l.l1, b0), sh(l.l2, b0)};
                r = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(), l, h).template to_vector<float>();
            }
            const unsigned le0 = (2u << (2 * p)) - 1, le1 = (4u << (2 * p)) - 1;
            r = aie::select(aie::zeros<float, 32>(), r, aie::mask<32>::from_uint32(le0 | (le1 << 16)));
            aie::store_v(gdn_y + 32 * p, r);
            const bf16_limb::limbs3<32> dl = bf16_limb::split_f32_3(r);
#elif GDN_AP_LOW
            const vf d2 = aie::load_v<32>(gdn_y + 32 * p);
#else
            const bf16_limb::limbs3<32> dl = bf16_limb::split_f32_3(aie::load_v<32>(gdn_y + 32 * p));
#endif
#if GDN_AP_LOW
            // x y ~ x0 y0 + x0 y1 + x1 y0 on 2-limb splits
            auto mul2 = [](std::pair<vbf, vbf> x, std::pair<vbf, vbf> y) {
                acc32 r = aie::mul(x.second, y.first);
                r = aie::mac(r, x.first, y.second);
                return aie::mac(r, x.first, y.first).template to_vector<float>();
            };
            const auto dp = bf16_limb::split_f32(d2);
            const vf db = mul2(dp, {bc2(LB_BETA, 2 * p), bc2(LB_BETA + 1, 2 * p)});
            const vf ds = mul2(dp, {sl.l0, sl.l1});
            const vf a = mul2(bf16_limb::split_f32(aie::load_v<32>(gdn_a + 32 * p)), bf16_limb::split_f32(db));
            const vf q = mul2(bf16_limb::split_f32(aie::load_v<32>(gdn_p + 32 * p)), bf16_limb::split_f32(ds));
#else
            const bf16_limb::limbs3<32> bl{bc2(LB_BETA, 2 * p), bc2(LB_BETA + 1, 2 * p), bc2(LB_BETA + 2, 2 * p)};
            vf db = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(), dl, bl).template to_vector<float>();
            vf ds = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(), dl, sl).template to_vector<float>();
            vf a = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(),
                                             bf16_limb::split_f32_3(aie::load_v<32>(gdn_a + 32 * p)),
                                             bf16_limb::split_f32_3(db)).template to_vector<float>();
            vf q = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 32>(),
                                             bf16_limb::split_f32_3(aie::load_v<32>(gdn_p + 32 * p)),
                                             bf16_limb::split_f32_3(ds)).template to_vector<float>();
#endif
            store_hilo(reinterpret_cast<bfloat16*>(gdn_a) + 64 * p, a);
            store_hilo(reinterpret_cast<bfloat16*>(gdn_p) + 64 * p, q);
        }
#if GDN_DSCAN
        aie::store_v(gdn_sc + SC_DC, aie::load_v<16>(gdn_y + 16 * (C - 1)));   // dC_i = D_{C-1,i}
#endif

        // E_i = alpha_0 .. alpha_i = alpha_0 D_{i,0}, beta E, E / sqrt(DK)
        alignas(64) float e_raw[16];
        for (int i = 0; i < C; i++) e_raw[i] = gdn_y[16 * i];
        const bf16_limb::limbs3<16> el = bf16_limb::split_f32_3(aie::load_v<16>(e_raw));
        const bf16_limb::limbs3<16> a0{bc16(gdn_lb[LB_DC * C]), bc16(gdn_lb[(LB_DC + 1) * C]), bc16(gdn_lb[(LB_DC + 2) * C])};
        v16 e = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 16>(), el, a0).template to_vector<float>();
        aie::store_v(gdn_sc + SC_E, e);
#if GDN_MMUL
        // H = s Hs: the products with H take E s (beta E s, E s / sqrt(DK)), the update dC / s_new, s_new = s eC
        // All in vector registers: scalar float math would link the soft-float routines (~2 KB of program memory).
        {
            auto mulf = [](v16 a, v16 b) {
                return bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 16>(), bf16_limb::split_f32_3(a), bf16_limb::split_f32_3(b))
                    .template to_vector<float>();
            };
            const v16 s = aie::broadcast<float, 16>(gdn_s);
            v16 sn = mulf(s, aie::broadcast<float, 16>(e[C - 1]));
            // s >= 0: on the bits, below 2^-90 (exponent field 37) s keeps its mantissa, its power of two goes to Hs
            const int sb = std::bit_cast<int>(float(sn[0]));
            gdn_renorm = sb < (37 << 23);
            if (gdn_renorm) {
                gdn_rd = (127 << 23) - (sb & 0x7F800000);
                sn = aie::broadcast<float, 16>(std::bit_cast<float>((sb & 0x007FFFFF) | (127 << 23)));
            }
            gdn_s = sn[0];
            // 1 / s_new: Newton y <- y (2 - s y) from the exponent-reflected seed (within 12%), 3 steps to ~1e-7
            v16 inv = aie::sub(aie::broadcast<int32, 16>(0x7EF311C3), sn.template cast_to<int32>()).template cast_to<float>();
            const v16 two = aie::broadcast<float, 16>(2.0f);
            for (int it = 0; it < 3; it++) inv = mulf(inv, aie::sub(two, mulf(sn, inv)));
            e = mulf(e, s);
            aie::store_v(gdn_sc + SC_DC, mulf(aie::load_v<16>(gdn_sc + SC_DC), inv));
        }
#endif
        const bf16_limb::limbs3<16> el2 = bf16_limb::split_f32_3(e);
        const bf16_limb::limbs3<16> bt{aie::load_v<16>(gdn_lb + LB_BETA * C), aie::load_v<16>(gdn_lb + (LB_BETA + 1) * C),
                                       aie::load_v<16>(gdn_lb + (LB_BETA + 2) * C)};
        aie::store_v(gdn_sc + SC_BE, bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 16>(), el2, bt).template to_vector<float>());
        const bf16_limb::limbs3<16> sl16{sl.l0.template extract<16>(0), sl.l1.template extract<16>(0), sl.l2.template extract<16>(0)};
        v16 es = bf16_limb::mac_limbs3_tri(aie::zeros<accfloat, 16>(), el2, sl16).template to_vector<float>();

        l3(SC_BE, LB_BE, 3);
#if !GDN_MMUL
        l3(SC_E, LB_E, 3);
#endif
        l3(SC_DC, LB_DC, 2);
        bf16_limb::limbs3<C> esl = bf16_limb::split_f32_3(es);
        aie::store_v(gdn_lb + LB_ES * C, esl.l0);
        aie::store_v(gdn_lb + (LB_ES + 1) * C, esl.l1);
    }
#else
    // ---- decay rows D_i, A = beta (KK o D), P = QK o D, E, dC ----
    {
        const aie::vector<float, 16> one16 = aie::broadcast<float, 16>(1.0f);
        aie::vector<float, 16> d = aie::zeros<float, 16>();
        alignas(64) float e_raw[16];
        for (int i = 0; i < C; i++) {
            d = aie::mul(d, gdn_sc[SC_ALPHA + i]).template to_vector<float>();
            d = aie::select(d, one16, aie::mask<16>::from_uint32(1u << i));
            e_raw[i] = d[0];                                   // alpha_1 .. alpha_i
            aie::vector<float, 16> kk = aie::load_v<16>(gdn_a + 16 * i);
            aie::vector<float, 16> qk = aie::load_v<16>(gdn_p + 16 * i);
            aie::vector<float, 16> kd = aie::mul(kk, d).template to_vector<float>();
            aie::store_v(gdn_a + 16 * i, aie::mul(kd, gdn_sc[SC_BETA + i]).template to_vector<float>());
            aie::store_v(gdn_p + 16 * i, aie::mul(aie::mul(qk, d).template to_vector<float>(), inv_sqrt_DH).template to_vector<float>());
        }
        aie::store_v(gdn_sc + SC_DC, d);                       // dC_i = D_{C-1,i}
        aie::vector<float, 16> e = aie::mul(aie::load_v<16>(e_raw), gdn_sc[SC_ALPHA]).template to_vector<float>();
        aie::store_v(gdn_sc + SC_E, e);
        aie::store_v(gdn_sc + SC_BE, aie::mul(e, aie::load_v<16>(gdn_sc + SC_BETA)).template to_vector<float>());
    }

    // ---- splits: A, P in place; scalar limbs ----
    {
        AIE_LOOP_UNROLL_FULL
        for (int k = 0; k < C * C / 32; k++) {
            vf a = aie::load_v<32>(gdn_a + 32 * k);
            store_hilo(reinterpret_cast<bfloat16*>(gdn_a) + 64 * k, a);
            vf p = aie::load_v<32>(gdn_p + 32 * k);
            store_hilo(reinterpret_cast<bfloat16*>(gdn_p) + 64 * k, p);
        }
        auto l3 = [](int sc, int lb, int nl) {
            bf16_limb::limbs3<C> l = bf16_limb::split_f32_3(aie::load_v<C>(gdn_sc + sc));
            aie::store_v(gdn_lb + lb * C, l.l0);
            aie::store_v(gdn_lb + (lb + 1) * C, l.l1);
            if (nl > 2) aie::store_v(gdn_lb + (lb + 2) * C, l.l2);
        };
        l3(SC_BETA, LB_BETA, 3);
        l3(SC_BE, LB_BE, 3);
        l3(SC_E, LB_E, 3);
        l3(SC_DC, LB_DC, 2);
        // E / sqrt(DK) for pass 2
        bf16_limb::limbs3<C> es = bf16_limb::split_f32_3(
            aie::mul(aie::load_v<C>(gdn_sc + SC_E), inv_sqrt_DH).template to_vector<float>());
        aie::store_v(gdn_lb + LB_ES * C, es.l0);
        aie::store_v(gdn_lb + (LB_ES + 1) * C, es.l1);
    }
#endif

    // ---- pass 1: K H, Y = beta V - (beta E) K H ----
#if GDN_MMUL
    // K H tiles (token block, V block) into gdn_y rows, then Y in place.
    {
        for (int tb = 0; tb < 2; tb++) xh_tb<false>(K, tb, row, S, gdn_y + 8 * tb * VS);
        for (int t = 0; t < C; t++) {
            vf kh = aie::load_v<32>(gdn_y + t * VS);
            vbf v = aie::load_v<32>(V + t * row + v_off);
            bf16_limb::limbs3<32> b{limb(LB_BETA, t), limb(LB_BETA + 1, t), limb(LB_BETA + 2, t)};
            bf16_limb::limbs3<32> be{limb(LB_BE, t), limb(LB_BE + 1, t), limb(LB_BE + 2, t)};
            acc32 y = aie::zeros<accfloat, 32>();
            y = bf16_limb::mac_limbs_bf16(y, b, v);
            y = bf16_limb::msc_limbs3_f32_tri(y, be, kh);
            aie::store_v(gdn_y + t * VS, y.template to_vector<float>());
        }
    }
#else
    // One accumulator per token (hi and lo products summed in it): 4 live
    // accumulators fit the register file, 8 spill.
    for (int tg = 0; tg < C; tg += 4) {
        acc32 ah[4];
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) ah[u] = aie::zeros<accfloat, 32>();
        const bfloat16* k0 = K + tg * row;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(DK, DK)
        for (int c = 0; c < DK; c++) {
            vbf hh = aie::load_v<32>(Sb + c * 64);
            vbf hl;
            if constexpr (!FAST) hl = aie::load_v<32>(Sb + c * 64 + 32);
            AIE_LOOP_UNROLL_FULL
            for (int u = 0; u < 4; u++) {
                vbf kb = bc(k0[u * row + c]);
                if constexpr (!FAST) ah[u] = aie::mac(ah[u], kb, hl);
                ah[u] = aie::mac(ah[u], kb, hh);
            }
        }
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) {
            const int t = tg + u;
            vbf v = aie::load_v<32>(V + t * row + v_off);
            acc32 y;
            if constexpr (FAST) {
                y = aie::mul(limb(LB_BETA, t), v);
                y = aie::msc(y, limb(LB_BE, t), ah[u].template to_vector<bfloat16>());
            } else {
                vf kh = ah[u].template to_vector<float>();
                bf16_limb::limbs3<32> b{limb(LB_BETA, t), limb(LB_BETA + 1, t), limb(LB_BETA + 2, t)};
                bf16_limb::limbs3<32> be{limb(LB_BE, t), limb(LB_BE + 1, t), limb(LB_BE + 2, t)};
                y = aie::zeros<accfloat, 32>();
                y = bf16_limb::mac_limbs_bf16(y, b, v);
                y = bf16_limb::msc_limbs3_f32_tri(y, be, kh);
            }
            aie::store_v(gdn_y + t * VS, y.template to_vector<float>());
        }
    }
#endif

    // ---- Vn = (I + A)^-1 Y, row by row, in place as [hi | lo] ----
#if GDN_TRI_V2
    // Four rows at a time: the terms from the earlier blocks run as four independent MAC chains (the row-by-row loop
    // was one serial chain of short, unpipelined trips), then the 4 x 4 triangle inside the block. hi and lo
    // products share one accumulator per row.
    for (int b = 0; b < C; b += 4) {
        acc32 acc[4];
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) acc[u].from_vector(aie::load_v<32>(gdn_y + (b + u) * VS));
        if (b > 0) {
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, C - 4)
        for (int j = 0; j < b; j++) {
            vbf vh = aie::load_v<32>(yb + j * 64);
            vbf vl;
            if constexpr (!FAST) vl = aie::load_v<32>(yb + j * 64 + 32);
            AIE_LOOP_UNROLL_FULL
            for (int u = 0; u < 4; u++) {
                const int f = mat_hi(b + u, j);
                vbf ah = bc(Ab[f]);
                if constexpr (!FAST) {
                    acc[u] = aie::msc(acc[u], bc(Ab[f + 32]), vh);
                    acc[u] = aie::msc(acc[u], ah, vl);
                }
                acc[u] = aie::msc(acc[u], ah, vh);
            }
        }
        }
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) {
            AIE_LOOP_UNROLL_FULL
            for (int w = 0; w < u; w++) {
                const int f = mat_hi(b + u, b + w);
                vbf ah = bc(Ab[f]);
                vbf vh = aie::load_v<32>(yb + (b + w) * 64);
                if constexpr (!FAST) {
                    acc[u] = aie::msc(acc[u], bc(Ab[f + 32]), vh);
                    acc[u] = aie::msc(acc[u], ah, aie::load_v<32>(yb + (b + w) * 64 + 32));
                }
                acc[u] = aie::msc(acc[u], ah, vh);
            }
            store_hilo(yb + (b + u) * 64, acc[u].template to_vector<float>());
        }
    }
#else
    for (int i = 0; i < C; i++) {
        acc32 acc;
        acc.from_vector(aie::load_v<32>(gdn_y + i * VS));
        acc32 acl = aie::zeros<accfloat, 32>();
        for (int j = 0; j < i; j++) {
            const int f = mat_hi(i, j);
            vbf ah = bc(Ab[f]);
            vbf vh = aie::load_v<32>(yb + j * 64);
            if constexpr (!FAST) {
                vbf al = bc(Ab[f + 32]);
                vbf vl = aie::load_v<32>(yb + j * 64 + 32);
                acl = aie::msc(acl, al, vh);
                acl = aie::msc(acl, ah, vl);
            }
            acc = aie::msc(acc, ah, vh);
        }
        vf x = acc.template to_vector<float>();
        if constexpr (!FAST) x = aie::add(acl.template to_vector<float>(), x);
        store_hilo(yb + i * 64, x);
    }
#endif

    // ---- pass 2: O = E (Q H) + P Vn ----
#if GDN_MMUL
    // Q H tiles of one token block into gdn_a rows (A is no longer needed), then P Vn as in the 32-lane form.
    {
        for (int tb = 0; tb < 2; tb++) {
            xh_tb<GDN_XLO>(Q, tb, row, S, gdn_a);
            for (int tg = 8 * tb; tg < 8 * tb + 8; tg += 4) {
                acc32 o[4];
                AIE_LOOP_UNROLL_FULL
                for (int u = 0; u < 4; u++) {
                    const int t = tg + u;
                    auto q = bf16_limb::split_f32(aie::load_v<32>(gdn_a + (t - 8 * tb) * VS));
                    o[u] = aie::mul(limb(LB_ES + 1, t), q.first);
                    o[u] = aie::mac(o[u], limb(LB_ES, t), q.second);
                    o[u] = aie::mac(o[u], limb(LB_ES, t), q.first);
                }
                AIE_PREPARE_FOR_PIPELINING
                AIE_LOOP_RANGE(4, C)
                for (int j = 0; j < tg + 4; j++) {
                    vbf vh = aie::load_v<32>(yb + j * 64);
                    vbf vl = aie::load_v<32>(yb + j * 64 + 32);
                    AIE_LOOP_UNROLL_FULL
                    for (int u = 0; u < 4; u++) {
                        const int f = mat_hi(tg + u, j);
                        vbf ph = bc(Pb[f]);
                        o[u] = aie::mac(o[u], bc(Pb[f + 32]), vh);
                        o[u] = aie::mac(o[u], ph, vl);
                        o[u] = aie::mac(o[u], ph, vh);
                    }
                }
                AIE_LOOP_UNROLL_FULL
                for (int u = 0; u < 4; u++) aie::store_v(out + (tg + u) * VS, o[u].template to_vector<bfloat16>());
            }
        }
    }
#else
    for (int tg = 0; tg < C; tg += 4) {
        acc32 ah[4];
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) ah[u] = aie::zeros<accfloat, 32>();
        const bfloat16* q0 = Q + tg * row;
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(DK, DK)
        for (int c = 0; c < DK; c++) {
            vbf hh = aie::load_v<32>(Sb + c * 64);
            vbf hl;
            if constexpr (!FAST) hl = aie::load_v<32>(Sb + c * 64 + 32);
            AIE_LOOP_UNROLL_FULL
            for (int u = 0; u < 4; u++) {
                vbf qb = bc(q0[u * row + c]);
                if constexpr (!FAST) ah[u] = aie::mac(ah[u], qb, hl);
                ah[u] = aie::mac(ah[u], qb, hh);
            }
        }
#if GDN_TRI_V2
        // P Vn for the group's four rows together over j <= tg + 3 (P is exactly 0 past the diagonal): four
        // independent chains, hi and lo products in one accumulator per row.
        acc32 o[4];
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) {
            const int t = tg + u;
            if constexpr (FAST) {
                o[u] = aie::mul(limb(LB_ES, t), ah[u].template to_vector<bfloat16>());
            } else {
                auto q = bf16_limb::split_f32(ah[u].template to_vector<float>());
                o[u] = aie::mul(limb(LB_ES + 1, t), q.first);
                o[u] = aie::mac(o[u], limb(LB_ES, t), q.second);
                o[u] = aie::mac(o[u], limb(LB_ES, t), q.first);
            }
        }
        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE(4, C)
        for (int j = 0; j < tg + 4; j++) {
            vbf vh = aie::load_v<32>(yb + j * 64);
            vbf vl;
            if constexpr (!FAST) vl = aie::load_v<32>(yb + j * 64 + 32);
            AIE_LOOP_UNROLL_FULL
            for (int u = 0; u < 4; u++) {
                const int f = mat_hi(tg + u, j);
                vbf ph = bc(Pb[f]);
                if constexpr (!FAST) {
                    o[u] = aie::mac(o[u], bc(Pb[f + 32]), vh);
                    o[u] = aie::mac(o[u], ph, vl);
                }
                o[u] = aie::mac(o[u], ph, vh);
            }
        }
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) aie::store_v(out + (tg + u) * VS, o[u].template to_vector<bfloat16>());
#else
        AIE_LOOP_UNROLL_FULL
        for (int u = 0; u < 4; u++) {
            const int t = tg + u;
            acc32 o, ol = aie::zeros<accfloat, 32>();
            if constexpr (FAST) {
                o = aie::mul(limb(LB_ES, t), ah[u].template to_vector<bfloat16>());
            } else {
                vf qh = ah[u].template to_vector<float>();
                auto q = bf16_limb::split_f32(qh);
                o = aie::mul(limb(LB_ES + 1, t), q.first);
                o = aie::mac(o, limb(LB_ES, t), q.second);
                o = aie::mac(o, limb(LB_ES, t), q.first);
            }
            for (int j = 0; j <= t; j++) {
                const int f = mat_hi(t, j);
                vbf ph = bc(Pb[f]);
                vbf vh = aie::load_v<32>(yb + j * 64);
                if constexpr (!FAST) {
                    vbf pl = bc(Pb[f + 32]);
                    vbf vl = aie::load_v<32>(yb + j * 64 + 32);
                    ol = aie::mac(ol, pl, vh);
                    ol = aie::mac(ol, ph, vl);
                }
                o = aie::mac(o, ph, vh);
            }
            vf of = o.template to_vector<float>();
            if constexpr (!FAST) of = aie::add(ol.template to_vector<float>(), of);
            acc32 oa;
            oa.from_vector(of);
            aie::store_v(out + t * VS, oa.template to_vector<bfloat16>());
        }
#endif
    }
#endif

#if GDN_MMUL
    // ---- Vn' = dC * Vn as fp32 rows, 0..7 in gdn_a and 8..15 in gdn_p (both free now) ----
    for (int t = 0; t < C; t++) {
        vbf vh = aie::load_v<32>(yb + t * 64);
        vbf vl = aie::load_v<32>(yb + t * 64 + 32);
        acc32 acc = aie::mul(limb(LB_DC + 1, t), vh);
        acc = aie::mac(acc, limb(LB_DC, t), vl);
        acc = aie::mac(acc, limb(LB_DC, t), vh);
        aie::store_v((t < 8 ? gdn_a : gdn_p) + (t & 7) * VS, acc.template to_vector<float>());
    }

    // ---- pass 3: Hs^T <- Hs^T + Vn'^T K, tile by tile (the decay lives in s, Vn' carries dC / s_new) ----
    {
        const v64bfp16ebs8 eye = eye_bfp();
        // Vn'^T tiles (V block, token block) as hi, lo bfp16 into gdn_y (Vn is no longer needed)
        {
            aie::block_vector_output_buffer_stream<bfp16ebs8, 64> wo(reinterpret_cast<bfp16ebs8*>(gdn_y));
            for (int vb = 0; vb < VS / 8; vb++) {
                AIE_LOOP_UNROLL_FULL
                for (int tb = 0; tb < 2; tb++) {
                    const bfp2 s = split64(acc64(tr8f(ld_tile((tb ? gdn_p : gdn_a) + 8 * vb, VS))), eye);
                    wo << s.h;
                    wo << s.l;
                }
            }
        }
        if (gdn_renorm) scale_state_pow2(S, gdn_rd);
        AIE_LOOP_RANGE(DK / 8, DK / 8)
        for (int cb = 0; cb < DK / 8; cb++) {
            const bfp2 k0 = split64(acc64(aie::transpose(qk_tile(K, row, 0, cb), 8, 8)), eye);
            const bfp2 k1 = split64(acc64(aie::transpose(qk_tile(K, row, 1, cb), 8, 8)), eye);
            aie::block_vector_input_buffer_stream<bfp16ebs8, 64> vs(reinterpret_cast<const bfp16ebs8*>(gdn_y));
            // all loads, then the MACs, then the stores: a store ahead of a pop would order the pops after it
            float* hp = S + 256 * cb;
            acc64 a[VS / 8];
            AIE_LOOP_UNROLL_FULL
            for (int vb = 0; vb < VS / 8; vb++) a[vb] = acc64(aie::load_v<64>(hp + 64 * vb));
            AIE_LOOP_UNROLL_FULL
            for (int vb = 0; vb < VS / 8; vb++) {
                bfp2 v0, v1;
                v0.h = vs.pop();
                v0.l = vs.pop();
                v1.h = vs.pop();
                v1.l = vs.pop();
                a[vb] = mac3(v1, k1, mac3(v0, k0, a[vb]));
            }
            AIE_LOOP_UNROLL_FULL
            for (int vb = 0; vb < VS / 8; vb++) aie::store_v(hp + 64 * vb, a[vb].template to_vector<float>());
        }
    }
#else
    // ---- Vn' = dC * Vn, in place ----
    for (int t = 0; t < C; t++) {
        vbf vh = aie::load_v<32>(yb + t * 64);
        acc32 acc;
        if constexpr (FAST) {
            acc = aie::mul(limb(LB_DC, t), vh);
        } else {
            vbf vl = aie::load_v<32>(yb + t * 64 + 32);
            acc = aie::mul(limb(LB_DC + 1, t), vh);
            acc = aie::mac(acc, limb(LB_DC, t), vl);
            acc = aie::mac(acc, limb(LB_DC, t), vh);
        }
        store_hilo(yb + t * 64, acc.template to_vector<float>());
    }

    // ---- pass 3: H <- eC H + K^T Vn', 4 rows at a time (4 independent MAC chains) ----
    {
        const vbf e0 = limb(LB_E, C - 1), e1 = limb(LB_E + 1, C - 1), e2 = limb(LB_E + 2, C - 1);
        AIE_LOOP_RANGE(DK / 4, DK / 4)
        for (int c = 0; c < DK; c += 4) {
            acc32 a[4];
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < 4; r++) {
                vbf hh = aie::load_v<32>(Sb + (c + r) * 64);
                if constexpr (FAST) {
                    a[r] = aie::mul(e0, hh);
                } else {
                    vbf hl = aie::load_v<32>(Sb + (c + r) * 64 + 32);
                    a[r] = aie::mul(e2, hh);
                    a[r] = aie::mac(a[r], e1, hl);
                    a[r] = aie::mac(a[r], e1, hh);
                    a[r] = aie::mac(a[r], e0, hl);
                    a[r] = aie::mac(a[r], e0, hh);
                }
            }
            const bfloat16* kc = K + c;
            AIE_PREPARE_FOR_PIPELINING
            AIE_LOOP_RANGE(C, C)
            for (int t = 0; t < C; t++) {
                vbf vh = aie::load_v<32>(yb + t * 64);
                vbf vl;
                if constexpr (!FAST) vl = aie::load_v<32>(yb + t * 64 + 32);
                AIE_LOOP_UNROLL_FULL
                for (int r = 0; r < 4; r++) {
                    vbf kb = bc(kc[t * row + r]);
                    if constexpr (!FAST) a[r] = aie::mac(a[r], kb, vl);
                    a[r] = aie::mac(a[r], kb, vh);
                }
            }
            AIE_LOOP_UNROLL_FULL
            for (int r = 0; r < 4; r++) store_hilo(Sb + (c + r) * 64, a[r].template to_vector<float>());
        }
    }
#endif
}

// Same as determine_ping_pong_buffer in the kernel .cc.
inline bfloat16* pick(bfloat16* ping, bfloat16* pong, int* flag)
{
    if (*flag == 0) {
        *flag = 1;
        return ping;
    }
    *flag = 0;
    return pong;
}

// Same contract as the per-token kernel body in
// gate_delta_net_prefill_128_128_128_32_16_128.cc.
template <bool FAST, int CT_L_size, int MT_L_size>
inline __attribute__((always_inline)) void run(float* S_in_chunk,
                bfloat16* Q_ping, bfloat16* Q_pong, bfloat16* K_ping, bfloat16* K_pong,
                bfloat16* V_ping, bfloat16* V_pong, bfloat16* out_ping, bfloat16* out_pong,
                int row, int chunk_idx, int* ping_pong_flag, int* rtp_buffer,
                int S_IN_prod, int S_IN_con, int Q_prod, int Q_con, int K_prod, int K_con,
                int V_prod, int V_con, int O_prod, int O_con,
                float inv_sqrt_DH)
{
    static_assert(CT_L_size == C, "block size must equal the CT buffer length");
    aie::rounding_mode saved = aie::swap_rounding(aie::rounding_mode::conv_even);

    constexpr int iter_for_send_S = (VS * DK * sizeof(float)) / (CT_L_size * VS * sizeof(bfloat16));
    constexpr int S_elements_per_iteration = (CT_L_size * VS * sizeof(bfloat16)) / sizeof(float);

    for (int head_idx = 0; head_idx < rtp_buffer[0]; head_idx++) {
        acquire_greater_equal(S_IN_con, 1);
#if GDN_MMUL
        if (GDN_SKIP_MATH < 2) state_to_tiles(S_in_chunk);
        gdn_s = 1.0f;
        gdn_renorm = false;
#else
        if (GDN_SKIP_MATH < 2) state_to_hilo(S_in_chunk);
#endif

        for (int MT_L_idx = 0; MT_L_idx < rtp_buffer[1]; MT_L_idx += MT_L_size) {
            for (int ct = 0; ct < MT_L_size; ct += CT_L_size) {
                const int L_idx = MT_L_idx + ct;
                bfloat16* q = pick(Q_ping, Q_pong, &ping_pong_flag[1]);
                bfloat16* k = pick(K_ping, K_pong, &ping_pong_flag[2]);
                bfloat16* v = pick(V_ping, V_pong, &ping_pong_flag[3]);
                bfloat16* o = pick(out_ping, out_pong, &ping_pong_flag[4]);
                const int n = (L_idx + CT_L_size <= rtp_buffer[1]) ? CT_L_size : (rtp_buffer[1] - L_idx);

                acquire_greater_equal(Q_con, 1);
                acquire_greater_equal(K_con, 1);
                acquire_greater_equal(V_con, 1);
                acquire_greater_equal(O_prod, 1);
                if (GDN_SKIP_MATH == 0 && n > 0) {
                    // ROW, not row: a constant stride turns the strided scalar loads into fixed offsets
                    if (n < C) pad_tail(q, k, v, ROW, n);
                    block<FAST>(q, k, v, ROW, chunk_idx * VS, S_in_chunk, o, inv_sqrt_DH);
                }
                release(O_con, 1);
                release(V_prod, 1);
                release(K_prod, 1);
                release(Q_prod, 1);
            }
        }

#if GDN_MMUL
        if (GDN_SKIP_MATH < 2) {
            scale_state(S_in_chunk, gdn_s);
            state_from_tiles(S_in_chunk);
        }
#else
        if (GDN_SKIP_MATH < 2) state_from_hilo(S_in_chunk);
#endif
        for (int i = 0; i < iter_for_send_S; i++) {
            bfloat16* o = pick(out_ping, out_pong, &ping_pong_flag[4]);
            acquire_greater_equal(O_prod, 1);
            if (GDN_SKIP_MATH < 2)
                copy_float_to_float<S_elements_per_iteration, 32>((float*)o, S_in_chunk + i * S_elements_per_iteration);
            release(O_con, 1);
        }
        release(S_IN_prod, 1);
    }

    aie::set_rounding(saved);
}

} // namespace gdn_chunk

#endif // __GDN_CHUNKED_H__
